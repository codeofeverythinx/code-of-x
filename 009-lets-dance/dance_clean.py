# the lifted dance (cikti/dance_lift.npz, MotionBERT, H36M-17) made whole and put on the
# dancer's bones: camera tilt and camera cuts taken out, hidden stretches filled from
# the same beat of another bar, every bone given its fixed length, the standing foot
# kept on the floor. Output: cikti/dance_clean.npz (joints per video frame, metres)
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

ROOT = Path(__file__).parent
FPS = 30.0
H = np.load(ROOT / "cikti/dance_lift.npz")["j3d"].astype(float)
F = len(H)
CUTS = [370, 372, 578, 606, 1087, 1088]
beats = json.loads((ROOT / "cikti/dance_beats.json").read_text())["vuruslar"]
BAR = 4 * float(np.median(np.diff(beats))) * FPS
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

# camera frame (x right, y down, z away) -> world (y up, the camera looks along -z)
P = np.stack([H[..., 0], -H[..., 1], -H[..., 2]], -1)
P -= P[:, :1]
up = unit((P[:, 8] - P[:, 0]).mean(0))                 # the camera's tilt, on average
ax = unit(np.cross(up, [0, 1, 0]))
ang = np.arccos(np.clip(up @ [0, 1, 0], -1, 1))
K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
Rt = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
P = P @ Rt.T


def facing(P):                                         # the hips' heading, radians
    side = P[:, 1] - P[:, 4]                           # right hip minus left hip
    return np.arctan2(-side[:, 2], side[:, 0])


def spin(P, a):                                        # turn about the vertical
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    Q = P.copy()
    Q[..., 0] = c * P[..., 0] + s * P[..., 2]
    Q[..., 2] = -s * P[..., 0] + c * P[..., 2]
    return Q


# a camera cut is the game camera jumping, not the dancer: keep the heading
head_ = np.unwrap(facing(P))
for c in CUTS:
    jump = head_[c] - head_[c - 1]
    P[c:] = spin(P[c:], np.full(F - c, jump))
    head_[c:] -= jump

# stretches where the dancer is hidden: the same beat of another bar
vp = np.load(ROOT / "cikti/dance_vitpose.npz")["kp"]
seen = median_filter(((vp[:, 5:17, 2] > 0.5).sum(1) >= 7).astype(float), 9) > 0.5
seen &= median_filter(seen.astype(float), 15) > 0.5
gaps, i = [], 0
while i < F:
    if not seen[i]:
        j = i
        while j < F and not seen[j]:
            j += 1
        a, b = max(0, i - 4), min(F, j + 4)
        if gaps and a <= gaps[-1][1] + 6:
            gaps[-1] = (gaps[-1][0], b)
        else:
            gaps.append((a, b))
        i = j
    i += 1
filled = np.zeros(F, bool)
for a, b in gaps:
    best = None
    for k in (-4, -3, -2, -1, 1, 2, 3, 4):
        s = int(round(k * BAR))
        if a + s < 0 or b + s > F or not seen[a + s:b + s].all():
            continue
        err = (np.abs(P[a + s] - P[a]).sum() + np.abs(P[b - 1 + s] - P[b - 1]).sum())
        if best is None or err < best[0]:
            best = (err, s)
    s = best[1]
    hs = np.unwrap(facing(P[a + s:b + s]))
    src = spin(P[a + s:b + s], np.full(b - a, head_[a] - hs[0]))
    blend = np.clip(np.minimum(np.arange(b - a) + 1, b - a - np.arange(b - a)) / 8, 0, 1)
    P[a:b] = P[a:b] * (1 - blend[:, None, None]) + src * blend[:, None, None]
    filled[a:b] = True
    print(f"  hidden {a / FPS:5.2f}-{b / FPS:5.2f} s, from {s / FPS:+.2f} s")
P = gaussian_filter1d(P, 1.3, axis=0, mode="nearest")

# our bones, fixed lengths, along the lifted directions (H36M: 0 hip, 1-3 right leg,
# 4-6 left leg, 7 spine, 8 thorax, 11-13 left arm, 14-16 right arm)
J = {"pelvis": np.zeros((F, 3)) + [0, 0.98, 0]}
d = lambda a, b: unit(P[:, b] - P[:, a])
J["waist"] = J["pelvis"] + 0.13 * d(0, 7)
J["chest"] = J["waist"] + 0.20 * d(7, 8)
J["neck"] = J["chest"] + 0.18 * d(7, 8)
for k, (h, kn, an, sh, el, wr) in {"r": (1, 2, 3, 14, 15, 16),
                                   "l": (4, 5, 6, 11, 12, 13)}.items():
    J["hip_" + k] = J["pelvis"] + 0.1 * d(0, h) + [0, -0.05, 0]
    J["knee_" + k] = J["hip_" + k] + 0.45 * d(h, kn)
    J["ankle_" + k] = J["knee_" + k] + 0.42 * d(kn, an)
    J["shoulder_" + k] = J["neck"] + 0.165 * d(8, sh) + [0, -0.07, 0]
    J["elbow_" + k] = J["shoulder_" + k] + 0.30 * d(sh, el)
    J["wrist_" + k] = J["elbow_" + k] + 0.27 * d(el, wr)

# feet on the floor: the lower foot stays where it stands, the body moves over it
fl, fr = J["ankle_l"], J["ankle_r"]
root = np.zeros((F, 3))
for f in range(1, F):
    a = fl if fl[f, 1] < fr[f, 1] else fr
    root[f, [0, 2]] = root[f - 1, [0, 2]] - (a[f] - a[f - 1])[[0, 2]]
root[:, [0, 2]] -= gaussian_filter1d(root[:, [0, 2]], 45, axis=0, mode="nearest")
low = np.minimum(fl[:, 1], fr[:, 1]) - 0.08          # ankle height over the sole
root[:, 1] = -gaussian_filter1d(low, 1.0)
NAMES = sorted(J)
np.savez(ROOT / "cikti/dance_clean.npz", joints=np.stack([J[n] for n in NAMES], 1)
         .astype(np.float32), names=np.array(NAMES), root=root.astype(np.float32),
         filled=filled, fps=FPS)
print("saved", len(NAMES), "joints; drift", np.round(np.ptp(root, 0), 2))
