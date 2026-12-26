"""Code of everything: a V8 engine.

Everything is 180,000 particles. Each grain belongs to a part, and every part
follows from one number, the angle of the crankshaft (v8_model, v8_time).

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started
"""

import numpy as np

import v8_time as C
from parcacik_film4 import render
from v8_model import Pool, apart, bank, pair, pose, turn

N = 180_000
PI = np.pi
GAIN = 3.2                              # overall brightness
SHUTTER = 0.55 / 60                     # motion blur: each grain has its own moment

AIM = np.array([-0.35, 1.45, -1.5])     # cylinder 1, seen from the front
HEART = np.array(bank(-1, 0, 1.45))     # the same place on the engine
_pools = {}


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease(T, a, b):
    return float(smooth((T - a) / (b - a)))


def lerp(a, b, k):
    return a + (b - a) * k


def grains(u):                          # which grain is which, the same every time
    if not _pools:
        wide = Pool(N)
        _pools.update(wide=wide, near=pair(Pool(N, focus=True), wide), drift=apart(wide))
        _pools["spin"] = np.random.default_rng(11).normal(size=(N, 3))
    if _pools.get("u") is not u:
        _pools.update(u=u, order=np.argsort(np.argsort(u)))
    return _pools["order"]


def close_up(T):                        # 0: the whole engine, 1: inside cylinder 1
    return ease(T, 2.7, 4.7) - ease(T, 13.9, 15.7)


def tilt_up(X, k):                      # stand the leaning cylinder upright
    x, y = turn(X[:, 0] - HEART[0], X[:, 1] - HEART[1], -PI / 4 * k)
    at = lerp(HEART, AIM[:2], k)
    return np.c_[x + at[0], y + at[1], X[:, 2]]


def engine(u, T):                       # the engine at time T, all grains
    o = grains(u)
    k = close_up(T)
    wide, near = _pools["wide"], _pools["near"]
    when = T + (wide.blur - 0.5) * SHUTTER
    angle = C.theta(np.clip(when, 0, C.END - 1e-4))
    speed = float(C.rpm(T)) if T < C.CUT else 0.0
    look = dict(power=1.0 if T < C.CUT else 0.0,
                hot=ease(speed, 3800, 7800) * (1 if T > 24 else 0.5))
    if k <= 0:
        X, B, colour, Q, solid = pose(wide, angle, T, **look)
    elif k >= 1:
        X, B, colour, Q, solid = pose(near, angle, T, cut=1.0, **look)
    else:                               # grains stream over to cylinder 1 and back
        a = pose(wide, angle, T, cut=k, **look)
        b = pose(near, angle, T, cut=k, **look)
        late = _pools["wide"].r[:, 7]
        e = smooth((k - 0.35 * late) / 0.65)
        fly = np.sin(PI * e)
        far = np.clip(np.linalg.norm(a[0] - b[0], axis=1), 0, 1.5)
        X = lerp(a[0], b[0], e[:, None])
        swirl = np.stack([np.sin(2.1 * X[:, 1] + X[:, 2]), np.sin(1.7 * X[:, 2] + X[:, 0]),
                          np.sin(1.9 * X[:, 0] + X[:, 1])], 1)
        X = X + swirl * (0.22 * fly * far)[:, None]
        B = lerp(a[1], b[1], e) * (1 - 0.75 * fly * np.clip(3 * far, 0, 1))
        colour = lerp(a[2], b[2], e[:, None])
        Q = lerp(a[3], b[3], e[:, None])
        solid = np.where(e < 0.5, a[4], b[4]) * (fly * far < 0.05)
    if k > 0:
        X = tilt_up(X, k)
        x, y = turn(Q[:, 0], Q[:, 1], -PI / 4 * k)
        Q = np.c_[x, y, Q[:, 2]]
    return X, B, colour, Q, solid, o


def shape(X, B, colour, Q, solid, o):
    return (*X[o].T, GAIN * B[o], colour[o], *Q[o].T, solid[o])


# ── 0-5 s: running flat out, then time slows down ──
def running(u, v, w, t):
    return shape(*engine(u, t + START[0]))


# ── 5-14 s: one cylinder: in, squeeze, fire, out ──
def four_strokes(u, v, w, t):
    return shape(*engine(u, t + START[1]))


# ── 14-31 s: eight cylinders take turns, faster and faster ──
def all_eight(u, v, w, t):
    return shape(*engine(u, t + START[2]))


# ── 31 s: ignition off; the parts let go, hang in the air, and come back ──
def let_go(u, v, w, t):
    T = t + START[3]
    X, B, colour, Q, solid, o = engine(u, T)
    s = max(T - C.CUT - 0.03, 0)
    k = (0.86 * (1 - np.exp(-s / 0.22)) + 0.04 * s) * (1 - ease(T, C.CLOSE, C.END - 0.02) ** 1.6)
    X = X + _pools["drift"] * k
    loose = np.exp(-s / 0.25) * (1 - np.exp(-s / 0.03))     # a puff of dust
    X = X + _pools["spin"] * 0.045 * loose
    flash = np.exp(-s / 0.12) * (s > 0)
    B = B * (1 + 1.6 * flash) * (1 + 1.0 * min(k, 1))       # further away, so brighter
    glowing = _pools["wide"].r[:, 6] < 0.9 * np.exp(-s / 0.3) * (s > 0)
    colour = np.where(glowing[:, None], np.array([1.0, 0.5, 0.12]), colour)
    back = ease(T, C.END - 0.35, C.END)     # the fire is on again for the first picture
    if back > 0:
        a = pose(_pools["wide"], C.theta(np.full(N, T)), T)
        X = lerp(X, a[0], (_pools["wide"].kind >= 9)[:, None] * 1.0)
        B, colour = lerp(B, a[1], back), lerp(colour, a[2], back)
    return shape(X, B, colour, Q, solid, o)


START = [-1.0, C.SLOW - 0.005, C.WIDE - 0.005, C.CUT - 0.005]


# ── the camera ──
VIEW = [                                # seconds: yaw, pitch, distance, target
    (0.0, 0.62, -0.50, 7.5, (-0.34, 1.02, 0.0)),
    (2.5, 0.50, -0.36, 6.9, (-0.30, 1.10, -0.2)),
    (4.8, -0.16, -0.10, 2.95, AIM),
    (7.6, -0.10, -0.12, 2.65, AIM + [0.03, 0.12, 0]),
    (9.9, -0.03, -0.06, 1.75, AIM + [0, 0.30, 0]),
    (10.2, -0.03, -0.06, 1.72, AIM + [0, 0.30, 0]),
    (10.75, -0.08, -0.10, 2.55, AIM + [0, 0.08, 0]),
    (13.6, -0.24, -0.14, 2.95, AIM + [-0.05, 0.08, 0]),
    (16.0, -0.52, -0.40, 6.9, (0.1, 1.15, -0.1)),
    (19.0, -0.05, -0.62, 6.6, (0.0, 1.10, -0.2)),
    (22.0, 0.60, -0.42, 6.5, (0.0, 1.05, 0.0)),
    (24.5, 1.35, -0.20, 6.3, (0.0, 1.05, 0.0)),
    (27.0, 2.75, -0.42, 6.9, (0.0, 1.00, 0.2)),
    (29.2, 4.70, -0.30, 6.5, (0.0, 1.05, 0.0)),
    (31.0, 5.75, -0.34, 6.3, (0.0, 1.10, -0.2)),
    (31.5, 6.00, -0.30, 10.2, (0.0, 1.05, 0.0)),
    (34.3, 6.62, -0.30, 10.8, (0.0, 1.05, 0.0)),
    (35.5, 0.62 + 2 * PI, -0.50, 7.5, (-0.34, 1.02, 0.0)),
]
_vt = np.array([q[0] for q in VIEW])
_vq = np.array([[*q[1:4], *q[4]] for q in VIEW], float)


def _path():                            # smooth between the views, never overshooting
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(_vt, _vq)


PATH = _path()


def camera(T):
    """yaw, pitch (below zero looks down), distance, target point."""
    yaw, pitch, d, *aim = PATH(np.clip(T, 0, C.END))
    push = min(float(C.rpm(T)) / 8000, 1.0) if T < C.CUT else 0.0
    jolt = sum(a * np.exp(-(T - t0) / 0.22) for t0, a in ((C.IGNITE, 0.030), (C.CUT + 0.03, 0.035))
               if T >= t0)
    amp = 0.0022 * push ** 2 + jolt
    yaw += amp * np.sin(2 * PI * 11.3 * T + 1)
    pitch += amp * np.sin(2 * PI * 13.7 * T)
    return float(yaw), float(pitch), float(d), np.array(aim)


def light(T):                           # a lamp that walks with the camera
    yaw, pitch, _, _ = camera(T)
    ahead = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    side = np.cross(ahead, [0, 1.0, 0])
    side /= np.linalg.norm(side)
    return -0.7 * ahead + 0.6 * np.cross(side, ahead) + 0.45 * side


for f in (running, four_strokes, all_eight, let_go):
    f.solid = True
    f.shake = f.pulse = 0.0             # machined parts: nothing trembles
    f.ambient = 0.25
    f.even = 0.85
    f.rim = 0.8
    f.halo_scale = 0.0
    f.carry = True

# seconds: (shape, start, form time, transition)
TIMELINE = [
    (running, START[0], 0.001, "flow"),
    (four_strokes, START[1], 0.001, "flow"),
    (all_eight, START[2], 0.001, "flow"),
    (let_go, START[3], 0.001, "flow"),
]


def counter(T):                         # the rev counter; it stops at the top
    if C.SLOW <= T < C.WIDE:            # slow motion: the crank barely turns
        r = float(C.theta(T + 0.02) - C.theta(T - 0.02)) / 0.04 / 6
    else:
        r = float(C.rpm(min(T, 29.6)))
    return f"rpm {round(r) if r < 100 else round(r, -1):,.0f}"


def main():
    render(__file__, N, "v8_music.wav", "v8_beats.json", "v8.mp4", TIMELINE, seed=7,
           shake=False, halo=0.0, sizes=True, mono=True, clean_morph=True, sharp=True,
           final_note=counter, hud_color="blue_white", fps=60, camera=camera,
           backface=0.06, light=light, near=0.03, glow=0.5, fullscreen=True)


if __name__ == "__main__":
    main()
