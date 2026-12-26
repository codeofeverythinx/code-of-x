# 2D joints -> a 3D skeleton's angles, every frame (GPU, all frames at once).
# body: ViTPose (cikti/dance_vitpose.npz), feet: RTMW (cikti/dance_wholebody.npz).
# The skeleton is dance.py's (angles, fixed bone lengths, the dancer's proportions shared
# by all frames); every frame has its own camera scale and shift. Left/right labels are
# not trusted (from behind they swap): the better labelling counts. Back or front to the
# camera: fitted twice, from behind and from the front, each stretch keeps the better.
# Output: cikti/dance_motion.npz
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).parent
dev = "cuda"
vp = np.load(ROOT / "cikti/dance_vitpose.npz")
wb = np.load(ROOT / "cikti/dance_wholebody.npz")["kp"]
box = vp["box"]
F = len(box)
CUTS = [370, 372, 578, 606, 1087, 1088]          # camera cuts in the clip (frames)
PITCH = 0.18                                     # the game camera looks a little down

ANG = ["turn", "lean", "side", "twist", "bend", "tilt"] + [
    f"{a}_{k}" for k in "rl" for a in ("out", "arm", "roll", "elbow", "spread", "thigh",
                                        "hroll", "knee", "ankle")]
A = {a: i for i, a in enumerate(ANG)}
PROP = ["shoulders", "hips", "torso", "upper_arm", "forearm", "thigh", "shin"]


def rot(axis, a):
    c, s, o, i = torch.cos(a), torch.sin(a), 0 * a, 1 + 0 * a
    m = {"x": [i, o, o, o, c, -s, o, s, c],
         "y": [c, o, s, o, i, o, -s, o, c],
         "z": [c, -s, o, s, c, o, o, o, i]}[axis]
    return torch.stack(m, -1).reshape(*a.shape, 3, 3)


def V(*v):
    return torch.tensor(v, dtype=torch.float32, device=dev)


def joints(q, prop=None):
    """dance.skeleton() in torch: forward is -z, right is +x, metres."""
    p = torch.ones(len(PROP), device=dev) if prop is None else prop.exp()
    g = lambda k: q[:, A[k]]
    mv = lambda R, v: (R @ v[:, None])[..., 0]
    Rh = rot("y", g("turn")) @ rot("x", -g("lean")) @ rot("z", g("side"))
    Rc = Rh @ rot("y", g("twist")) @ rot("x", -g("bend")) @ rot("z", g("tilt"))
    pel = torch.zeros(len(q), 3, device=dev) + V(0, 0.98, 0)
    waist = pel + mv(Rh, V(0, .13, 0)) * p[2]
    chest = waist + mv(Rc, V(0, .2, 0)) * p[2]
    J = {"pelvis": pel, "neck": chest + mv(Rc, V(0, .18, 0)) * p[2]}
    for s, k in ((1, "r"), (-1, "l")):
        arm = Rc @ rot("z", s * (0.08 + g("out_" + k))) @ rot("x", g("arm_" + k)) \
            @ rot("y", s * g("roll_" + k))
        fore = arm @ rot("x", g("elbow_" + k))
        leg = Rh @ rot("z", s * (0.03 + g("spread_" + k))) @ rot("x", g("thigh_" + k)) \
            @ rot("y", s * g("hroll_" + k))
        shin = leg @ rot("x", -g("knee_" + k))
        foot = shin @ rot("x", g("ankle_" + k))
        J["shoulder_" + k] = chest + mv(Rc, V(s * .18, 0, 0)) * p[0] \
            + mv(Rc, V(0, .11, .01)) * p[2]
        J["elbow_" + k] = J["shoulder_" + k] + mv(arm, V(0, -.28, 0)) * p[3]
        J["wrist_" + k] = J["elbow_" + k] + mv(fore, V(0, -.25, 0)) * p[4]
        J["hip_" + k] = pel + mv(Rh, V(s * .085, 0, 0)) * p[1] + mv(Rh, V(0, -.05, 0))
        J["knee_" + k] = J["hip_" + k] + mv(leg, V(0, -.45, 0)) * p[5]
        J["ankle_" + k] = J["knee_" + k] + mv(shin, V(0, -.42, 0)) * p[6]
        J["toe_" + k] = J["ankle_" + k] + mv(foot, V(0, -.05, -.16))
        J["heel_" + k] = J["ankle_" + k] + mv(foot, V(0, -.04, .05))
    return J


# observed points: ViTPose body (COCO 5-16), RTMW feet (big toe, heel)
NAMES = ["shoulder_l", "shoulder_r", "elbow_l", "elbow_r", "wrist_l", "wrist_r",
         "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r",
         "toe_l", "toe_r", "heel_l", "heel_r"]
obs_np = np.concatenate([vp["kp"][:, 5:17], wb[:, [17, 20, 19, 22]]], 1)
obs = torch.tensor(obs_np[..., :2], dtype=torch.float32, device=dev)
conf = torch.tensor(obs_np[..., 2], dtype=torch.float32, device=dev)
conf = torch.nan_to_num(conf)
obs = torch.nan_to_num(obs)
conf[:, 12:] = conf[:, 12:] * 0.45               # feet are a few pixels: a hint only
hgt = torch.tensor(box[:, 3], dtype=torch.float32, device=dev)
w = torch.where(conf > 0.35, conf, torch.zeros_like(conf)) ** 2
cp, sp = np.cos(PITCH), np.sin(PITCH)
ARMS = [1, 0, 3, 2, 5, 4] + list(range(6, 16))
LEGS = list(range(6)) + [7, 6, 9, 8, 11, 10, 13, 12, 15, 14]
BOTH = [ARMS[i] if i < 6 else LEGS[i] for i in range(16)]
PERM = [list(range(16)), ARMS, LEGS, BOTH]


def project(J, cam):
    P = torch.stack([J[n] for n in NAMES], 1)
    s, tx, ty = cam[:, 0:1].exp(), cam[:, 1:2], cam[:, 2:3]
    return torch.stack([s * P[..., 0] + tx, -s * (P[..., 1] * cp - P[..., 2] * sp) + ty], -1)


seg = torch.ones(F - 1, device=dev)                  # 0 at a camera cut
for c in CUTS:
    seg[c - 1] = 0
seg2 = seg[1:] * seg[:-1]
LIM = {"knee_": (0.0, 2.4), "elbow_": (0.0, 2.6), "out_": (-0.4, 3.0),
       "spread_": (-0.3, 1.0), "thigh_": (-0.6, 2.2), "arm_": (-1.2, 3.3),
       "roll_": (-1.6, 1.6), "hroll_": (-0.5, 0.9), "ankle_": (-0.6, 0.9)}
WREST = torch.full((len(ANG),), 0.02, device=dev)
for a in ("lean", "side", "twist", "bend", "tilt"):
    WREST[A[a]] = 0.4
WREST[A["turn"]] = 0
for k in "rl":
    WREST[A["roll_" + k]] = 0.2
    WREST[A["spread_" + k]] = 0.3
    WREST[A["hroll_" + k]] = 0.5
    WREST[A["ankle_" + k]] = 0.3


def terms(q, cam, prop):
    """Per-frame cost (data + pose terms) and the smoothness over time."""
    J = joints(q, prop)
    pr = project(J, cam)
    ec = []
    for p_ in PERM:
        e = ((pr - obs[:, p_]) / hgt[:, None, None] * 6).pow(2).sum(-1)
        ec.append((w[:, p_] * torch.sqrt(e + 1e-3)).sum(1))
    ec = torch.stack(ec, 1)
    data = -0.05 * torch.logsumexp(-ec / 0.05, 1)
    rest = (WREST * q.pow(2)).sum(1)
    lim = 0
    for p, (lo, hi) in LIM.items():
        for k in "rl":
            x = q[:, A[p + k]]
            lim = lim + torch.relu(lo - x).pow(2) + torch.relu(x - hi).pow(2)
    Rinv = rot("y", -q[:, A["turn"]])
    behind = 0
    for k in "rl":                                   # hands rather in front than behind
        rel = (Rinv @ (J["wrist_" + k] - J["neck"])[..., None])[..., 0]
        behind = behind + torch.relu(rel[:, 2] - 0.15).pow(2)
    face = 0.3 * (1 - torch.cos(2 * q[:, A["turn"]]))   # mostly back or front, not side
    # balance: the body stands over its feet (the depth of a leg is unseen in 2D)
    com = (J["pelvis"] + J["neck"]) / 2
    feet = (J["ankle_l"] + J["ankle_r"]) / 2
    off = com - feet
    balance = off[:, 0].pow(2) + off[:, 2].pow(2)
    frame_cost = data + rest + 10 * lim + 2 * behind + face + 25 * balance
    dq, ddq = q[1:] - q[:-1], q[2:] - 2 * q[1:-1] + q[:-2]
    sm = (seg2[:, None] * ddq.pow(2)).sum() * 30 + (seg[:, None] * dq.pow(2)).sum() * 2
    sm = sm + (seg * dq[:, A["turn"]].pow(2)).sum() * 60
    dc = cam[1:] - cam[:-1]
    sm = sm + (seg[:, None] * (dc / V(1.0, 30.0, 30.0)).pow(2)).sum() * 20
    return frame_cost, data, sm, pr


def fit(turn0, q0=None, cam0=None, prop0=None, iters=3000):
    q = torch.zeros(F, len(ANG), device=dev) if q0 is None else q0.clone()
    if q0 is None:
        q[:, A["turn"]] = turn0
        for k in "rl":
            q[:, A["knee_" + k]] = 0.1
            q[:, A["elbow_" + k]] = 0.3
    if cam0 is None:
        mid = obs[:, 6:10].mean(1)
        cam0 = torch.stack([torch.log(hgt / 1.6 * 0.8), mid[:, 0], mid[:, 1] + 0.2 * hgt], 1)
    cam = cam0.clone()
    prop = torch.zeros(len(PROP), device=dev) if prop0 is None else prop0.clone()
    for x in (q, cam, prop):
        x.requires_grad_(True)
    opt = torch.optim.Adam([q, cam, prop], lr=0.03)
    for it in range(iters):
        if it == int(iters * 0.65):
            for g_ in opt.param_groups:
                g_["lr"] = 0.01
        opt.zero_grad()
        fc, data, sm, _ = terms(q, cam, prop)
        L = (fc.sum() + sm) / F + 0.5 * prop.pow(2).sum()
        L.backward()
        opt.step()
    print(f"  fit: {float(L):.3f}  data {float(data.mean()):.3f}", flush=True)
    return q.detach(), cam.detach(), prop.detach()


def windows():
    """Stretches of ~1.5 s, never across a cut."""
    edges = sorted(set([0, F] + CUTS + list(range(0, F, 45))))
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def facing():
    """Back (0) or front (pi) to the camera, voted by both detectors: from behind the
    right shoulder, hip and ankle show on the right of the image."""
    from scipy.ndimage import median_filter
    v = vp["kp"]
    votes = 0
    for k in (v, wb):
        for a, b in ((5, 6), (11, 12), (15, 16)):
            d = (k[:, b, 0] - k[:, a, 0]) / box[:, 3]
            ok = (np.minimum(k[:, a, 2], k[:, b, 2]) > 0.35) & (np.abs(d) > 0.03)
            votes = votes + np.where(ok, np.sign(d), 0)
    back = median_filter(votes.astype(float), size=31, mode="nearest") >= 0
    return np.where(back, 0.0, np.pi), votes


if __name__ == "__main__":
    turn0, votes = facing()
    front = (turn0 > 1).astype(int)
    print("front-facing stretches (s):",
          [round(i / 30, 1) for i in np.flatnonzero(np.diff(np.r_[0, front, 0]))])
    q, cam, prop = fit(torch.tensor(turn0, dtype=torch.float32, device=dev), iters=4000)
    with torch.no_grad():
        fc, data, _, pr = terms(q, cam, prop)
        good = ((conf[:, :12] > 0.35).sum(1) >= 8) & (data < 1.5)
    np.savez(ROOT / "cikti/dance_motion.npz", q=q.cpu().numpy(), names=np.array(ANG),
             cam=cam.cpu().numpy(), prop=prop.cpu().numpy(), data=data.cpu().numpy(),
             good=good.cpu().numpy(), proj=pr.cpu().numpy(), front=front, votes=votes,
             cuts=np.array(CUTS), fps=30.0, pitch=PITCH)
    print("proportions", dict(zip(PROP, np.round(prop.exp().cpu().numpy(), 2))))
    print("good frames", int(good.sum()), "of", F)
