"""Code of the universe: Numb, the chorus.

Everything is 180,000 particles. Each shape function computes every
particle's position, brightness, color and the direction its surface
faces (the normal); light hits that direction and the shape gains volume.
Figures are built like an artist's wooden model: every part is an
ellipsoid stretched between two joints.

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started to form
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from parcacik_film4 import render

N = 180_000
PI = np.pi
ZERO = 0.0
TEMPO = 110.0                           # beats per minute, measured
BEAT = 60 / TEMPO
BEATS = 0.095 + BEAT * np.arange(72)    # every beat of the chorus
FLOOR = -2.0


def bar(k):                             # start of bar k, in seconds
    return float(BEATS[4 * k])


def gauss(a, b):                        # bell curve from two uniform numbers
    return np.sqrt(-2 * np.log(np.clip(a, 1e-9, 1))) * np.cos(2 * PI * b)


def rnd(a, n):                          # a new random number from the same one
    return (a * n) % 1


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def since_beat(T):                      # seconds since the last beat, its index
    k = int(np.searchsorted(BEATS, T, "right")) - 1
    return (T - BEATS[k], k) if k >= 0 else (9.0, -1)


def spring(dt):                         # snaps past the target, then settles
    return 1 - np.exp(-dt / 0.07) * np.cos(28 * dt)


def slam(q, T, power=1.0):
    """Every beat jolts the whole shape; the first beat of a bar hits hardest."""
    dt, k = since_beat(T)
    if k < 0:
        return q
    hard = (1.0 if k % 4 == 0 else 0.4) * power
    rattle = np.random.default_rng(k).normal(size=3) * 0.12 * hard
    d = rattle * np.exp(-dt / 0.1) * np.cos(2 * PI * dt / 0.09)
    s = 1 + 0.09 * hard * np.exp(-dt / 0.08)
    x, y, z, p, c, nx, ny, nz = q
    p = p * (1 + 0.7 * hard * np.exp(-dt / 0.1))
    return x * s + d[0], y * s + d[1], z * s + d[2], p, c, nx, ny, nz


# ── 3D helpers: q = (x, y, z, nx, ny, nz) ──
def rx(q, a):
    x, y, z, nx, ny, nz = q
    c, s = np.cos(a), np.sin(a)
    return x, y * c - z * s, y * s + z * c, nx, ny * c - nz * s, ny * s + nz * c


def ry(q, a):
    x, y, z, nx, ny, nz = q
    c, s = np.cos(a), np.sin(a)
    return x * c + z * s, y, -x * s + z * c, nx * c + nz * s, ny, -nx * s + nz * c


def rz(q, a):
    x, y, z, nx, ny, nz = q
    c, s = np.cos(a), np.sin(a)
    return x * c - y * s, x * s + y * c, z, nx * c - ny * s, nx * s + ny * c, nz


def move(q, dx, dy, dz):
    x, y, z, nx, ny, nz = q
    return x + dx, y + dy, z + dz, nx, ny, nz


def scale(q, s):
    x, y, z, nx, ny, nz = q
    return x * s, y * s, z * s, nx, ny, nz


def disc(a, s, R0, R1):                 # flat disc around the z axis
    r = np.sqrt(R0**2 + (R1**2 - R0**2) * s)
    x, y = r * np.cos(2 * PI * a), r * np.sin(2 * PI * a)
    return x, y, 0 * a, 0 * a, 0 * a, 1 + 0 * a


def surface(q, p, c):                   # position + facing -> film format
    x, y, z, nx, ny, nz = q
    return x, y, z, p, c, nx, ny, nz


def point(x, y, z, p, c):               # no surface, glows by itself
    return x, y, z, p, c, ZERO, ZERO, ZERO


def combine(part, *parts):              # deal particles out to their groups
    full = lambda a: np.broadcast_to(np.asarray(a, float), part.shape)
    return tuple(np.choose(part, [full(p[i]) for p in parts]) for i in range(8))


def floor(u, v, R=2.6, y=FLOOR):        # the ground: faint rings on a disc
    g = move(rx(disc(rnd(v, 3), u, 0.0, R), PI / 2), 0, y, 0)
    rings = 0.3 + np.abs(np.sin(9 * PI * np.sqrt(u))) ** 20
    return surface(g, 0.25 * rings * (1 - u), 0.0)


# ── parts: an ellipsoid stretched from a to b, with radius r ──
def blobs(A, B, R, k, ct, fi):
    a, b, r = A[k], B[k], R[k]
    h = np.linalg.norm(b - a, axis=1)
    L = np.maximum(h / 2 + 0.55 * r, r)             # half length, round ends
    ax = np.where(h[:, None] > 1e-6, (b - a) / (h[:, None] + 1e-9), [[0, 1.0, 0]])
    ref = np.where(np.abs(ax[:, 1:2]) < 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]])
    b1 = np.cross(ax, ref)
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    side = b1 * np.cos(fi)[:, None] + np.cross(ax, b1) * np.sin(fi)[:, None]
    st = np.sqrt(1 - ct**2)
    p = (a + b) / 2 + ax * (ct * L)[:, None] + side * (st * r)[:, None]
    n = ax * (ct / L)[:, None] + side * (st / r)[:, None]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return (*p.T, *n.T)


def weights(A, B, R):                   # how many particles each part gets
    L = np.linalg.norm(B - A, axis=1) / 2 + R
    w = L * R
    return np.cumsum(w) / w.sum()


def pick(W, u):
    return np.minimum(np.searchsorted(W, u), len(W) - 1)


def up(pitch, roll):                    # up, tipped forward (-z) and sideways
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array([c * np.sin(roll), c * np.cos(roll), -s])


def down(pitch, roll):                  # down, tipped forward and sideways
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array([c * np.sin(roll), -c * np.cos(roll), -s])


def body(pose, at=(0, 0, 0), size=1.0):
    """A wooden figure: joints from the pose, then the parts between them."""
    g = lambda k: pose.get(k, 0.0)
    sp = up(g("lean"), g("sway"))
    hd = up(g("lean") + g("nod"), g("sway") + g("tilt"))
    X = np.array([1.0, 0, 0])
    J = dict(hip=0 * X, waist=0.3 * sp, chest=0.62 * sp, neck=0.86 * sp)
    J["crown"] = J["neck"] + 0.5 * hd
    parts = [(J["waist"], J["waist"], 0.16), (J["waist"] + 0.1 * sp,
              J["chest"] + 0.04 * sp, 0.29), (J["chest"] + 0.14 * sp,
              J["neck"], 0.07), (J["neck"] + 0.14 * hd, J["neck"] + 0.4 * hd, 0.2)]
    for s, k in ((1, "r"), (-1, "l")):
        sho = J["chest"] + 0.34 * s * X + 0.1 * sp
        elb = sho + 0.58 * down(g("arm_" + k), s * (0.12 + g("out_" + k)))
        fd = down(g("fore_" + k), s * (0.08 + g("out_" + k)))
        wri = elb + 0.5 * fd
        hip = J["hip"] + 0.17 * s * X - np.array([0, 0.1, 0])
        kne = hip + 0.82 * down(g("thigh_" + k), s * 0.04)
        ank = kne + 0.8 * down(g("shin_" + k), s * 0.02)
        J["wrist_" + k], J["knee_" + k], J["hand_" + k] = wri, kne, wri + 0.12 * fd
        parts += [(sho, sho, 0.1), (sho, elb, 0.085), (elb, elb, 0.07),
                  (elb, wri, 0.07), (wri + 0.05 * fd, wri + 0.17 * fd, 0.055),
                  (hip, hip, 0.11), (hip, kne, 0.12), (kne, kne, 0.09),
                  (kne, ank, 0.09), (ank, ank + np.array([0, -0.06, -0.22]), 0.07)]
    parts.append((J["hip"] - 0.17 * X, J["hip"] + 0.17 * X, 0.2))     # pelvis
    A, B, R = (np.array([p[i] for p in parts]) for i in range(3))
    at = np.asarray(at, float)
    J = {k: at + size * j for k, j in J.items()}
    return A * size + at, B * size + at, R * size, J


def figure(u, v, w, pose, at=(0, 0, 0), size=1.0, shift=0.0):
    A, B, R, J = body(pose, at, size)
    A, B = A + shift, B + shift         # parts can come apart
    k = pick(FIG, u)
    q = blobs(A, B, R, k, 2 * rnd(v, 3) - 1, 2 * PI * rnd(w, 5))
    joint = np.isin(k, JOINTS)          # ball joints catch more light
    grain = 0.75 + 0.25 * np.abs(np.sin(60 * rnd(v, 3))) ** 4
    return surface(q, np.where(joint, 0.95, 0.6) * grain, 0.0), J, k


def strings(f, ends, top, fade=1.0):    # straight threads from a bar to joints
    j = np.minimum((rnd(f, 13) * len(ends)).astype(int), len(ends) - 1)
    a, b = np.array(top)[j], np.array(ends)[j]
    s = rnd(f, 7)
    p = a + (b - a) * s[:, None]
    return point(*p.T, (0.5 + 0.4 * rnd(f, 3) ** 8) * fade, 1.0)


def cross_bar(f, c, size=1.0, roll=0.0):   # the wooden cross that holds them
    s = (rnd(f, 3) * 2 - 1) * size
    long = rnd(f, 5) < 0.6
    x = np.where(long, 0.6 * s * np.cos(roll), 0)
    y = np.where(long, 0.6 * s * np.sin(roll), 0)
    z = np.where(long, 0, 0.4 * s)
    jit = 0.03 * size * gauss(rnd(f, 7), rnd(f, 11))
    return point(c[0] + x + jit, c[1] + y, c[2] + z + jit, 1.0, 1.0)


def bar_ends(c, size=1.0, roll=0.0):    # where each thread hangs from
    r = np.array([np.cos(roll), np.sin(roll), 0]) * 0.6 * size
    k = np.array([0, 0, -0.4 * size])
    c = np.asarray(c, float)
    return [c, c + r, c - r, c + 0.5 * r + k, c - 0.5 * r + k]


# rest pose: how many particles each part of a figure gets
_A, _B, _R, _ = body({})
FIG = weights(_A, _B, _R)
JOINTS = np.flatnonzero(np.linalg.norm(_B - _A, axis=1) < 1e-6)
STAND = dict(nod=0.35, arm_r=0.08, out_r=0.1, fore_r=0.12, arm_l=0.08,
             out_l=0.1, fore_l=0.12)
DANGLE = dict(nod=0.25, arm_r=0.15, out_r=0.15, fore_r=0.3, arm_l=0.15,
              out_l=0.15, fore_l=0.3, thigh_r=0.1, thigh_l=0.1)
JERKS = [                               # yanked into a new pose every beat
    dict(DANGLE, arm_r=2.8, out_r=0.6, fore_r=3.0, thigh_l=1.4, shin_l=0.3,
         nod=-0.45, lean=-0.2, tilt=0.3),                   # arm flung, kick
    dict(DANGLE, arm_r=0.3, arm_l=0.3, out_r=1.0, out_l=1.0, fore_r=0.3,
         fore_l=0.3, thigh_r=1.1, thigh_l=1.1, nod=0.9),     # spread, head down
    dict(DANGLE, arm_l=2.8, out_l=0.6, fore_l=3.0, thigh_r=1.4, shin_r=0.3,
         nod=-0.45, lean=-0.2, tilt=-0.3),                  # the other side
    dict(DANGLE, lean=0.6, nod=0.9, arm_r=0.8, arm_l=0.8, fore_r=0.5,
         fore_l=0.5, thigh_r=0.5, thigh_l=0.5, shin_r=-0.3, shin_l=-0.3),
    dict(DANGLE, arm_r=2.9, arm_l=2.9, fore_r=3.1, fore_l=3.1, out_r=0.3,
         out_l=0.3, nod=-0.5, thigh_r=0.3, thigh_l=0.3),     # both arms up
    dict(DANGLE, sway=0.3, tilt=-0.5, arm_r=1.5, fore_r=1.6, arm_l=-0.6,
         fore_l=-0.4, thigh_r=1.2, shin_r=0.9),              # twisted
]
SLUMP = dict(lean=0.8, nod=0.7, tilt=0.35, sway=0.1, arm_r=0.3, out_r=0.3,
             fore_r=0.15, arm_l=0.2, out_l=0.1, fore_l=0.1, thigh_r=1.5,
             shin_r=1.45, thigh_l=1.35, shin_l=1.2)
HOLD = dict(nod=0.6, tilt=-0.35, arm_r=1.1, out_r=0.85, fore_r=1.4, arm_l=0.15,
            out_l=0.08, fore_l=0.25)
HOLD_UP = dict(HOLD, nod=-0.3, lean=-0.15, arm_l=1.8, out_l=0.6, fore_l=2.4,
               thigh_l=0.6)            # the big one, yanked from above
BREAK = np.random.default_rng(17).normal(size=(len(_R), 3)) * [0.8, 0, 0.8]


def mix(p, q, a):                       # blend two poses
    return {k: (1 - a) * p.get(k, 0.0) + a * q.get(k, 0.0) for k in {*p, *q}}


def jerk(T):
    """Every beat the strings yank: a new pose, the body thrown up, the bar
    swung the other way. The first beat of a bar pulls hardest."""
    dt, k = since_beat(T)
    if k < 0:
        return DANGLE, 0.0, 0.0
    a = spring(dt)
    pose = mix(JERKS[(k - 1) % len(JERKS)], JERKS[k % len(JERKS)], a)
    hard = 1.0 if k % 4 == 0 else 0.6
    yank = 0.4 * hard * np.clip(dt / 0.04, 0, 1) * np.exp(-dt / 0.15)
    side = 1 if k % 2 else -1
    roll = 0.45 * side * (2 * a - 1)
    return pose, roll, yank


# ── a heart, sampled from its equation ──
def heart_points(n, seed=5):
    """(x² + 9/4 z² + y² - 1)³ = x² y³ + 9/80 z² y³, found along rays."""
    r = np.random.default_rng(seed)
    d = r.normal(size=(3 * n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    f = lambda p: ((p[:, 0]**2 + 2.25 * p[:, 2]**2 + p[:, 1]**2 - 1) ** 3
                   - p[:, 0]**2 * p[:, 1]**3 - 0.1125 * p[:, 2]**2 * p[:, 1]**3)
    lo, hi = np.full(3 * n, 0.05), np.full(3 * n, 1.8)
    for _ in range(36):                 # halve the gap until it sits on it
        mid = (lo + hi) / 2
        out = f(d * mid[:, None]) > 0
        lo, hi = np.where(out, lo, mid), np.where(out, mid, hi)
    p = d * lo[:, None]
    e = np.eye(3) * 1e-4
    g = np.stack([f(p + e[i]) - f(p - e[i]) for i in range(3)], 1)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
    area = lo**2 / np.clip(np.abs((g * d).sum(1)), 0.15, 1)
    i = r.choice(3 * n, n, p=area / area.sum())     # even spacing on the skin
    return p[i], g[i]


HEART = heart_points(N)
VESSELS = [                              # aorta, its three branches, pulmonary
    ((0.15, 0.75, 0.05), (0.2, 1.3, 0.0), 0.17), ((0.2, 1.3, 0.0), (-0.1, 1.6, 0.1),
    0.16), ((-0.1, 1.6, 0.1), (-0.45, 1.45, 0.2), 0.15), ((-0.45, 1.45, 0.2),
    (-0.55, 0.9, 0.3), 0.14), ((0.08, 1.55, 0.05), (0.12, 1.95, 0.0), 0.06),
    ((-0.12, 1.6, 0.1), (-0.16, 2.0, 0.1), 0.055), ((-0.3, 1.55, 0.15),
    (-0.42, 1.92, 0.15), 0.05), ((-0.25, 0.7, -0.25), (-0.3, 1.1, -0.3), 0.14),
    ((-0.3, 1.1, -0.3), (-0.75, 1.2, -0.1), 0.11), ((0.6, 0.55, 0.15),
    (0.62, 1.45, 0.12), 0.12)]
VA, VB, VR = (np.array([v[i] for v in VESSELS], float) for i in range(3))
VW = weights(VA, VB, VR)


# ── pickup & line 1: a heart beating slower as frost climbs over it ──
def heart(u, v, w, t):
    dt, _ = since_beat(t)
    freeze = smooth(t / 5.5)            # the frost line rises from the tip
    kick = np.exp(-dt / 0.12) + 0.6 * np.exp(-max(dt - 0.2, 0) / 0.12) * (dt > 0.2)
    s = 1.25 * (1 + 0.14 * (1 - 0.85 * freeze) * kick)   # it pounds
    i = np.minimum((u * N).astype(int), N - 1)
    p, n = HEART[0][i], HEART[1][i]
    front = -1.2 + 2.6 * freeze
    ice = p[:, 1] < front
    facet = np.abs(np.prod(np.sin(25 * p), axis=1))   # crystal facets
    glow = np.where(ice, 0.35 + 1.6 * facet ** 4, 0.55 + 0.35 * kick)
    skin = surface(scale((*p.T, *n.T), s), glow, 0.0)
    k = pick(VW, rnd(u, 7))
    vessel = surface(scale(blobs(VA, VB, VR, k, 2 * rnd(v, 3) - 1,
                                 2 * PI * rnd(w, 5)), s), 0.6, 0.0)
    # frost needles grow straight out of the frozen skin
    j = np.minimum((rnd(u, 11) * N).astype(int), N - 1)
    bp, bn = HEART[0][j], HEART[1][j]
    grow = np.clip((front - bp[:, 1]) / 0.4, 0, 1)
    f = rnd(w, 7)
    tip = bp * s + bn * ((0.08 + 0.45 * rnd(v, 5) ** 2) * grow * f)[:, None]
    needle = point(*tip.T, np.where(grow > 0, 1.3 * (1 - 0.6 * f), 0), 1.0)
    # a heart monitor circling it: its spikes fade as the frost climbs
    a = 2 * PI * rnd(v, 17)
    age = ((2 * PI * t / 3.0 - a) % (2 * PI)) / (2 * PI / 3.0)
    tau = t - age
    kb = np.clip(np.searchsorted(BEATS, tau, "right") - 1, 0, None)
    d = tau - BEATS[kb]
    qrs = (np.exp(-((d - 0.03) / 0.012) ** 2) - 0.3 * np.exp(-((d - 0.07) / 0.015)
           ** 2) + 0.15 * np.exp(-((d - 0.25) / 0.05) ** 2))
    amp = 0.5 * (1 - 0.95 * smooth(tau / 5.5)) * qrs
    ecg = (1.9 * np.cos(a), amp + 0.008 * gauss(u, w), 1.9 * np.sin(a), 0 * a,
           0 * a, 0 * a)
    ecg = rx(ecg, 0.25)
    trace = point(*ecg[:3], 0.15 + 1.4 * np.exp(-age / 0.7), 1.0)
    part = np.select([w < 0.6, w < 0.72, w < 0.9], [0, 1, 2], 3)
    x, y, z, pp, c, nx, ny, nz = combine(part, skin, vessel, needle, trace)
    q = rz((x, y, z, nx, ny, nz), np.where(part == 3, 0, 0.35))  # apex leans
    return slam((q[0], q[1] - 0.35, q[2], pp, c, q[3], q[4], q[5]), t)


def neck(y):                            # hourglass glass radius at height y
    return 0.07 + 0.88 * np.sin(PI * np.minimum(np.abs(y), 1.3) / 1.55) ** 0.85


# ── line 2: an hourglass running out, knocked on every beat ──
def hourglass(u, v, w, t):
    T = t + bar(3)
    dt, k = since_beat(T)
    run = smooth(t / 4.4)
    y = (u * 2 - 1) * 1.3
    a = 2 * PI * v
    r, dr = neck(y), (neck(y + 1e-3) - neck(y - 1e-3)) / 2e-3
    nn = np.sqrt(1 + dr**2)
    glass = (r * np.cos(a), y, r * np.sin(a),
             np.cos(a) / nn, -dr / nn, np.sin(a) / nn)
    rim = np.abs(np.sin(10 * PI * u)) ** 30
    glass = surface(glass, 0.25 + 0.6 * rim, 0.0)
    side = np.where(rnd(w, 3) < 0.5, 1.0, -1.0)     # two thick wooden caps
    face = rx(disc(rnd(u, 3), rnd(v, 5), 0.0, 0.85), PI / 2)
    lip = np.where(rnd(w, 7) < 0.5, 0.07, -0.07)
    face = move(face, 0, side * 1.45 + lip, 0)
    ring = (0.85 * np.cos(a), side * 1.45 + (rnd(u, 3) - 0.5) * 0.14,
            0.85 * np.sin(a), np.cos(a), 0 * a, np.sin(a))
    edge = rnd(v, 7) < 0.3
    cap = surface(tuple(np.where(edge, r_, f_) for r_, f_ in zip(ring, face)),
                  np.where(edge, 0.9, 0.5), 0.0)
    pa = 2 * PI * np.floor(rnd(u, 5) * 3) / 3 + 0.5     # three pillars
    pr = 0.035 * np.sqrt(rnd(v, 9))
    pillar = point(0.74 * np.cos(pa) + pr * np.cos(9 * a),
                   (rnd(w, 11) * 2 - 1) * 1.4,
                   0.74 * np.sin(pa) + pr * np.sin(9 * a), 0.8, 0.0)
    # sand: what is left on top, the heap below, the thread between them
    top, heap = 1.15 - 0.6 * run, 0.25 + 0.6 * run
    sy = 0.06 + (top - 0.06) * rnd(v, 13)
    rr = neck(sy) * 0.9 * np.sqrt(rnd(u, 17))
    sy = np.minimum(sy, top - 0.25 * (1 - rr / neck(top)))         # a funnel
    upper = point(rr * np.cos(a), sy, rr * np.sin(a), 0.6, 0.66)
    hy = -1.3 + heap * rnd(v, 19)
    hr = np.minimum(neck(hy) * 0.9, 1.3 * (-1.3 + heap - hy)) * np.sqrt(rnd(u, 23))
    lower = point(hr * np.cos(a), hy, hr * np.sin(a), 0.6, 0.66)
    fall = (rnd(u, 29) + 2.2 * t) % 1
    fy = 0.04 - fall * (1.34 - heap)
    gush = 0.012 + 0.05 * np.exp(-dt / 0.1)          # each hit shakes sand loose
    thread = point(gush * gauss(v, w), fy, gush * gauss(w, v), 1.3, 1.0)
    part = np.select([w < 0.36, w < 0.5, w < 0.56, w < 0.72, w < 0.92],
                     [0, 1, 2, 3, 4], 5)
    x, y, z, p, c, nx, ny, nz = combine(part, glass, cap, pillar, upper, lower,
                                        thread)
    hard = 1.0 if k % 4 == 0 else 0.5
    rock = 0.3 * hard * np.exp(-dt / 0.15) * np.sin(2 * PI * dt / 0.3) * (-1) ** k
    q = rz((x, y, z, nx, ny, nz), rock)             # it rocks on its base
    return slam((q[0], q[1] - 0.25, q[2], p, c, *q[3:]), T)


# ── line 3: a wooden figure hammered together, one beat per floor ──
def becoming(u, v, w, t):
    T = t + bar(5)
    dt, k = since_beat(T)
    body_, J, _ = figure(u, v, w, STAND, at=(0, -0.15, 0), size=0.95)
    x, y, z, p, c, nx, ny, nz = body_
    step = max(k - 20, 0) + spring(dt)              # 20 beats before this line
    h = FLOOR + 3.5 * min(step / 6, 1.05)           # the build line jumps
    loose = np.clip((y - h) / 0.7, 0, 1)
    spin = 2.5 * loose + 0.6 * t
    d = 1.4 * loose * np.sqrt(rnd(w, 13))
    x2 = x * np.cos(spin) - z * np.sin(spin) + d * gauss(rnd(u, 3), rnd(w, 7))
    z2 = x * np.sin(spin) + z * np.cos(spin) + d * gauss(rnd(v, 5), rnd(u, 11))
    shape = (x2, y + 0.5 * loose * gauss(rnd(w, 3), v), z2,
             p * (1 - 0.75 * loose) + 0.5 * np.exp(-((y - h) / 0.04) ** 2), c,
             nx, ny, nz)
    ra = 2 * PI * rnd(u, 19)                        # the ring that builds it
    ring = point(0.75 * np.cos(ra), h + 0.01 * gauss(v, w), 0.75 * np.sin(ra),
                 0.6, 1.0)
    part = np.select([w < 0.86, w < 0.93], [0, 1], 2)
    return slam(combine(part, shape, ring, floor(u, v)), T)


# ── line 4: the figure on strings, yanked hard on every beat ──
def puppet(u, v, w, t):
    T = t + bar(7)
    pose, roll, yank = jerk(T)
    body_, J, _ = figure(u, v, w, pose, at=(0, -0.35 + yank, 0), size=0.85)
    c = (0, 1.95 + 0.6 * yank, 0)
    ends = [J["crown"], J["wrist_r"], J["wrist_l"], J["knee_r"], J["knee_l"]]
    thread = strings(u, ends, bar_ends(c, 1.0, roll))
    stick = cross_bar(rnd(u, 41), c, 1.0, roll)
    part = np.select([w < 0.8, w < 0.88, w < 0.92], [0, 1, 2], 3)
    return slam(combine(part, body_, thread, stick, floor(u, v)), T)


# ── line 5: the strings snap, it slams down and breaks apart ──
def fall(u, v, w, t):
    T = t + bar(9)
    snap = smooth((t - 0.1) / 0.2)                   # threads whip back up
    drop = np.clip((t - 0.1) / 0.38, 0, 1) ** 2      # free fall
    pose = mix(DANGLE, SLUMP, smooth((t - 0.1) / 0.4))
    at = (0, -0.35 + (FLOOR + 0.16 + 0.35) * drop, 0)
    A, B, R, _ = body(pose, at, 0.85)
    hit = t - 0.48                                   # the moment it lands
    brk = smooth(hit / 0.45)
    fly = (A + B) / 2                                # every part slides away
    shift = BREAK * brk
    shift[:, 1] = (FLOOR + R - fly[:, 1]) * 0.85 * brk
    body_, J, _ = figure(u, v, w, pose, at, 0.85, shift)
    c = np.array([0, 1.95 + 2.5 * smooth((t - 0.1) / 1.2), 0])
    ends = [J["crown"], J["wrist_r"], J["wrist_l"], J["knee_r"], J["knee_l"]]
    top = bar_ends(c)
    ends = [a + (np.asarray(b) - a) * (1 - snap) for a, b in zip(top, ends)]
    thread = strings(u, ends, top, fade=1 - 0.7 * snap)
    stick = cross_bar(rnd(u, 41), c)
    ra = 2 * PI * rnd(u, 19)                         # dust thrown off the floor
    rr = 0.3 + 2.6 * np.sqrt(max(hit, 0)) * rnd(v, 23) ** 0.3
    up_ = 0.5 * rnd(w, 29) * np.exp(-max(hit, 0) / 0.3)
    dust = point(rr * np.cos(ra), FLOOR + up_, rr * np.sin(ra),
                 (hit > 0) * 1.6 * np.exp(-max(hit, 0) / 0.6), 1.0)
    part = np.select([w < 0.78, w < 0.84, w < 0.87, w < 0.93], [0, 1, 2, 3], 4)
    x, y, z, *rest = combine(part, body_, thread, stick, dust, floor(u, v))
    lift = smooth(t / 0.6)                           # keep it in the frame
    return slam((x, y + 0.6 * lift, z + 0.5 * lift, *rest), T, 1.4)


# ── lines 6-7: a figure on strings holds a smaller one on strings ──
def chain(u, v, w, t):
    T = t + bar(11)
    dt, k = since_beat(T)
    pose, roll, yank = jerk(T)
    pulled = (k % 2 == 0) * np.exp(-dt / 0.15)       # the big one is yanked too
    big, J, _ = figure(u, v, w, mix(HOLD, HOLD_UP, spring(dt) * pulled),
                       at=(-0.95, -0.15 + 0.5 * yank * (k % 2 == 0), 0.25),
                       size=0.95)
    c = J["hand_r"] + np.array([0.3, 0, -0.1])        # it holds the bar's end
    small, j, _ = figure(rnd(u, 31), v, w, pose, at=c - [0, 1.05 - 0.4 * yank, 0],
                         size=0.45)
    low = [j["crown"], j["wrist_r"], j["wrist_l"], j["knee_r"], j["knee_l"]]
    above = [J["crown"], J["wrist_r"], J["wrist_l"]]        # its own threads
    sky = [J["crown"] + [0, 4, 0], J["wrist_r"] + [0.2, 4.6, 0],
           J["wrist_l"] + [-0.2, 4.6, 0]]
    t_low = strings(u, low, bar_ends(c, 0.45, roll))
    t_up = strings(u, above, sky)
    stick = cross_bar(rnd(u, 41), c, 0.45, roll)
    part = np.select([w < 0.62, w < 0.8, w < 0.85, w < 0.89, w < 0.91],
                     [0, 1, 2, 3, 4], 5)
    return slam(combine(part, big, small, t_low, t_up, stick, floor(u, v)), T)


def title_points(n):
    font = lambda size, wght: ImageFont.truetype("bahnschrift.ttf", size)
    big_f, small_f = font(380, 700), font(130, 700)
    big_f.set_variation_by_axes([700, 75])          # bold, condensed
    small_f.set_variation_by_axes([700, 75])
    img = Image.new("L", (1300, 620))
    d = ImageDraw.Draw(img)
    d.text((650, 10), "NUMB", font=big_f, fill=255, anchor="ma")
    d.text((650, 470), "LINKIN PARK", font=small_f, fill=255, anchor="ma")
    a = np.asarray(img) > 127
    soft = np.asarray(img.filter(ImageFilter.GaussianBlur(3)), float)
    gy, gx = np.gradient(soft)
    edge = a & ~(np.roll(a, 3, 0) & np.roll(a, -3, 0) & np.roll(a, 3, 1)
                 & np.roll(a, -3, 1))
    r = np.random.default_rng(13)
    face = r.random(n) < 0.7            # front and back faces, then the sides
    fi, ei = np.flatnonzero(a), np.flatnonzero(edge)
    i = np.where(face, r.choice(fi, n), r.choice(ei, n))
    y, x = np.divmod(i, a.shape[1])
    x, y = x + r.random(n), y + r.random(n)
    front = r.random(n) < 0.5
    z = np.where(face, np.where(front, -1.0, 1.0), r.random(n) * 2 - 1)
    g = np.hypot(gx.ravel()[i], gy.ravel()[i]) + 1e-9
    nx = np.where(face, 0, -gx.ravel()[i] / g)
    ny = np.where(face, 0, gy.ravel()[i] / g)
    x0, y0, x1, y1 = img.getbbox()
    s = 4.4 / (x1 - x0)
    edges = [650 - big_f.getlength("NUMB") / 2 + big_f.getlength("NUMB"[:j])
             for j in range(5)]
    letter = np.where(y > 440, 4, np.clip(np.searchsorted(edges, x) - 1, 0, 3))
    z = z * np.where(y > 440, 0.1, 0.22)            # the small name is thinner
    return dict(x=(x - (x0 + x1) / 2) * s, y=((y0 + y1) / 2 - y) * s, z=z,
                nx=nx, ny=ny, nz=np.where(face, z, 0), letter=letter)


TITLE = title_points(N)


# ── the end: the song's name, cut deep, each letter slammed in on a beat ──
def title(u, v, w, t):
    T = t + bar(15)
    i = np.minimum((u * N).astype(int), N - 1)
    P = TITLE
    lit = 0.3 + BEAT * P["letter"][i]
    age = t - lit
    on = np.clip(age / 0.06, 0, 1)
    flash = np.where(age > 0, 1.6 * np.exp(-age / 0.25), 0)
    deep = np.where(age > 0, 4.0 * np.exp(-age / 0.06), 4.0)    # flies in from far
    face = P["nz"][i] != 0
    back = P["nz"][i] > 0                           # the far face stays dim
    p = 0.04 + on * np.where(face, np.where(back, 0.25, 0.8), 1.1) + flash
    q = (P["x"][i], P["y"][i] + 0.15, P["z"][i] + deep, P["nx"][i], P["ny"][i],
         P["nz"][i])
    return slam(surface(q, p, 0.33), T)


# figures turn slowly so their depth shows; the name faces us
for shape in (becoming, puppet, fall, chain):
    shape.steady = 0.35
title.steady = 0.45

# seconds into the chorus: (shape, start, form time, transition)
# "flow": morphs by flowing · "dive": camera dives in, shape bursts, pulls back
TIMELINE = [
    (heart, 0.0, 0.8, "flow"),          # pickup and line 1
    (hourglass, bar(3), 0.9, "dive"),   # line 2: every change lands on a bar
    (becoming, bar(5), 0.8, "dive"),    # line 3
    (puppet, bar(7), 0.5, "flow"),      # line 4: snaps straight into the pose
    (fall, bar(9), 0.4, "flow"),        # line 5
    (chain, bar(11), 0.9, "dive"),      # lines 6-7
    (title, bar(15), 0.9, "dive"),      # the end
]


def main():
    render(__file__, N, "numb_music.wav", "numb_beats.json", "numb.mp4",
           TIMELINE, seed=7, shake=True, halo=0.2, sizes=True, mono=True,
           clean_morph=True, sharp=True, final_note=f"tempo {TEMPO:.0f}",
           hud_color="blue_white", fps=60)


if __name__ == "__main__":
    main()
