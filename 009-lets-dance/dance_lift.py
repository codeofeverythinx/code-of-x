# 2D joints -> 3D with MotionBERT (mocap/motionbert, Apache-2.0; weights from
# huggingface.co/walterzhu/MotionBERT, FT_MB_release_MB_ft_h36m). A network trained on
# real motion capture lifts the whole sequence at once, so the 3D moves like a person.
# Left/right labels follow the facing chosen by dance_fit.py. Camera zoom and pan of
# the clip are taken out frame by frame. Output: cikti/dance_lift.npz (T, 17, 3), H36M.
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).parent
MB = ROOT / "mocap/motionbert"
sys.path.insert(0, str(MB))
from functools import partial                              # noqa: E402
from lib.model.DSTformer import DSTformer                 # noqa: E402


def flip_data(x):                                          # mirror left and right
    y = x.clone()
    y[..., 0] *= -1
    a, b = [4, 5, 6, 11, 12, 13], [1, 2, 3, 14, 15, 16]
    y[..., a + b, :] = y[..., b + a, :]
    return y


vp = np.load(ROOT / "cikti/dance_vitpose.npz")
kp, box = vp["kp"].copy(), vp["box"]
fitm = np.load(ROOT / "cikti/dance_motion.npz")
F = len(kp)

# left/right as the 3D fit saw them: pick the labelling closest to its projection
body = kp[:, 5:17].copy()                                  # COCO 5..16
proj = fitm["proj"][:, :12]
ARMS = [1, 0, 3, 2, 5, 4] + list(range(6, 12))
LEGS = list(range(6)) + [7, 6, 9, 8, 11, 10]
BOTH = [ARMS[i] if i < 6 else LEGS[i] for i in range(12)]
for f in range(F):
    best = min(([list(range(12)), ARMS, LEGS, BOTH]),
               key=lambda p: (np.linalg.norm(body[f, p, :2] - proj[f], axis=1)
                              * body[f, p, 2]).sum())
    body[f] = body[f, best]
kp[:, 5:17] = body

# COCO -> H36M-17 (as MotionBERT's halpe2h36m); the head is drawn from the trunk
L = lambda i: kp[:, i]
hip = (L(11) + L(12)) / 2
neck = (L(5) + L(6)) / 2
up = neck[:, :2] - hip[:, :2]
H = np.zeros((F, 17, 3))
H[:, 0], H[:, 1], H[:, 2], H[:, 3] = hip, L(12), L(14), L(16)
H[:, 4], H[:, 5], H[:, 6] = L(11), L(13), L(15)
H[:, 7] = (neck + hip) / 2
H[:, 8] = neck
H[:, 9, :2] = neck[:, :2] + 0.24 * up
H[:, 10, :2] = neck[:, :2] + 0.48 * up
H[:, 9, 2] = H[:, 10, 2] = 0.5
H[:, 11], H[:, 12], H[:, 13] = L(5), L(7), L(9)
H[:, 14], H[:, 15], H[:, 16] = L(6), L(8), L(10)
H[:, 0, 2] = np.minimum(L(11)[:, 2], L(12)[:, 2])

# the game camera's pan and zoom out: hip-centred, body about 1.2 of the [-1, 1] box
c = gaussian_filter1d(hip[:, :2], 2, axis=0)
s = gaussian_filter1d(box[:, 3], 5)
X = H.copy()
X[..., :2] = (H[..., :2] - c[:, None]) / s[:, None, None] * 1.2
X[..., 2] = np.clip(X[..., 2], 0, 1)

# configs/pose3d/MB_ft_h36m.yaml
model = DSTformer(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512, depth=5, num_heads=8,
                  mlp_ratio=2, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                  maxlen=243, num_joints=17).cuda().eval()
ck = torch.load(MB / "checkpoint/pose3d/FT_MB_release_MB_ft_h36m/best_epoch.bin",
                map_location="cpu", weights_only=True)      # tensors only, no code
model.load_state_dict({k.replace("module.", ""): v for k, v in ck["model_pos"].items()})

T, STEP = 243, 61
out = np.zeros((F, 17, 3))
wsum = np.zeros(F)
starts = list(range(0, max(1, F - T) + 1, STEP))
if starts[-1] + T < F:
    starts.append(F - T)
tri = np.minimum(np.arange(T) + 1, T - np.arange(T)).astype(float)
with torch.no_grad():
    for a in starts:
        x = torch.tensor(X[a:a + T][None], dtype=torch.float32).cuda()
        y = (model(x) + flip_data(model(flip_data(x)))) / 2
        y[:, :, 0, :] = 0
        n = y.shape[1]
        out[a:a + n] += y[0].cpu().numpy() * tri[:n, None, None]
        wsum[a:a + n] += tri[:n]
out /= wsum[:, None, None]
np.savez(ROOT / "cikti/dance_lift.npz", j3d=out.astype(np.float32), j2d=X.astype(np.float32))
print("lifted", out.shape)
