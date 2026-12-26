"""Code of everything: existence.

Everything is 180,000 particles. Each shape function gives every particle
its position, brightness and the direction its surface faces (the normal);
a fixed light hits that direction and the body gains volume.

The child is one distance field (fetus.py): soft balls and rods melted
into a single skin and carved like clay. Each grain sits on its own part
of that skin, so the body can grow and move and still stay in one piece.

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started
"""

import json
from pathlib import Path

import numpy as np

import fetus
from parcacik_film4 import render

N = 180_000
PI = np.pi
EV = json.loads((Path(__file__).parent / "cikti" / "birth_beats.json")
                .read_text(encoding="utf-8"))
BEATS = np.array(EV["vuruslar"])        # every heartbeat, in seconds
AT = EV["events"]
SPLITS = np.array(AT["divisions"])      # 1 -> 2 -> 4 -> 8 -> 16 cells
DAYS = 280                              # from one cell to a newborn
BACKFACE = 0.15
# from in front of the face, above, on our side
LIGHT = (0.75, 0.5, -0.45)


# ── small tools ──
def rnd(a, n):                          # a new random number from the same one
    return (a * n) % 1


def gauss(a, b):                        # bell curve from two uniform numbers
    return np.sqrt(-2 * np.log(np.clip(a, 1e-9, 1))) * np.cos(2 * PI * b)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease(T, t0, t1):
    return float(smooth((T - t0) / (t1 - t0)))


def lerp(a, b, k):
    a = np.asarray(a, float)
    return a + (np.asarray(b, float) - a) * k


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def sphere(a, b):                       # a direction on the unit sphere
    z = 2 * a - 1
    s = np.sqrt(1 - z * z)
    return np.stack([s * np.cos(2 * PI * b), z, s * np.sin(2 * PI * b)], -1)


def surface(P, p, n):                   # position, brightness, facing
    return P[:, 0], P[:, 1], P[:, 2], p, 0.0, n[:, 0], n[:, 1], n[:, 2]


def light(P, p):                        # no surface, glows by itself
    return P[:, 0], P[:, 1], P[:, 2], p, 0.0, 0.0, 0.0, 0.0


def deal(u, v, w, shares, makers):      # share the grains out between groups
    cut = np.r_[0, np.cumsum(shares)] / np.sum(shares)
    k = np.clip(np.searchsorted(cut, w, "right") - 1, 0, len(makers) - 1)
    out = np.zeros((9, len(w)))
    out[8] = k <= 1                     # only the skin hides what is behind it
    for j, make in enumerate(makers):
        m = k == j
        if m.any():
            wj = (w[m] - cut[j]) / (cut[j + 1] - cut[j])
            for i, a in enumerate(make(u[m], v[m], wj)):
                out[i, m] = a
    return tuple(out)


# ── the heartbeat ──
def since(T, n=3):                      # seconds since each of the last beats
    return T - BEATS[BEATS <= T][-n:]


def squeeze(T):                         # the muscle: a quick pull, a slow let-go
    dt = since(T, 1)
    if not len(dt):
        return 0.0
    x = dt[0] / 0.07
    return float(x * np.exp(1 - x))


def pulse(s, T, width=0.12, fade=1.3):  # light running out from the heart
    out = np.zeros_like(s)
    for dt in since(T):
        out += np.exp(-((s - 1.7 * dt) / width) ** 2) * np.exp(-dt / fade)
    return out


# ── 0-14 s: one cell falls down a tube, splits, and sinks into a soft wall ──
FLOOR = -0.30                           # the wall the cell lands on
REST = FLOOR + 0.36                     # the cell's centre once it lands
AXES = unit(np.array([(1, .2, 0), (0, 1, .3), (.3, 0, 1), (1, -1, 1)], float))
GAPS = np.array([0.115, 0.095, 0.075, 0.06])


def drift(T):                           # the cell's path: down, slower, rest
    k = (1 - smooth(T / 8.5)) ** 1.3
    y = REST + (7.0 - REST) * k - 0.22 * ease(T, 8.5, 11)
    x = 0.12 * np.sin(0.8 * T) * (1 - ease(T, 6, 8.5))
    return np.array([x, y, 0.0])


def cells(u, v, w, T):                  # every split doubles the cells
    leaf = np.minimum((w * 16).astype(int), 15)
    c, r, flash = drift(T) + 0 * u[:, None], 0.27, 0.0
    for g, t0 in enumerate(SPLITS):
        k = ease(T, t0, t0 + 0.7)
        side = np.where((leaf >> (3 - g)) & 1, 1.0, -1.0)
        c = c + side[:, None] * AXES[g] * GAPS[g] * k
        r = r * (1 - 0.21 * k)
        flash += 1.5 * np.exp(-max(T - t0, 0) / 0.25) * (T > t0)
    n = sphere(rnd(u, 3), rnd(v, 5))
    core = rnd(u, 7) < 0.1              # a bright nucleus inside each cell
    P = c + n * np.where(core, 0.28 * r, r)[:, None]
    p = (np.where(core, 2.2, 0.95) + flash) * (1 + 0.8 * ease(T, 11, 14))
    return surface(P, p, np.where(core[:, None], 0.0, n))


def shell(u, v, w, T):                  # the clear coat around the cells
    n = sphere(rnd(u, 11), rnd(v, 13))
    return surface(drift(T) + 0.36 * n, 0.32 + 0.3 * rnd(w, 17) ** 4, n)


def cloud(u, v, w, T):                  # bright dust around it, later a bubble
    n = sphere(rnd(u, 19), rnd(v, 23))
    r = (0.42 + 0.45 * rnd(w, 29) ** 2) * (1 + 1.4 * ease(T, 4, 8))
    trail = 0.7 * rnd(u, 31) ** 3 * (1 - ease(T, 5, 8))
    P = drift(T) + n * r[:, None] + np.outer(trail, [0, 1, 0])
    k = ease(T, 10.5, 12.5)
    bubble = drift(T) + [0, 0.15, 0] + n * (0.5 + 0.5 * ease(T, 11, 14))
    p = 0.55 * (1 - 0.6 * ease(T, 4, 8)) * (1 - k) + 0.3 * k
    return surface(lerp(P, bubble, k), p * (0.6 + 0.8 * rnd(w, 37)), n * k)


def tube(u, v, w, T):                   # a soft folded tube, wide at the bottom
    y = 1.0 + 8 * rnd(u, 41) ** 1.4
    a = 2 * PI * rnd(v, 43)
    fold = np.sin(7 * a + 1.3 * y)
    r = 2.4 + 0.18 * fold + 1.4 * smooth((2.4 - y) / 1.4)
    n = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
    P = n * r[:, None] + np.outer(y, [0, 1, 0])
    n = -n                              # seen from inside
    return surface(P, 0.8 + 1.4 * ((fold + 1) / 2) ** 3, n)


def lining(u, v, w, T):                 # the velvet wall; it closes around the cell
    rho, a = 2.6 * np.sqrt(rnd(u, 47)), 2 * PI * rnd(v, 53)
    x, z = rho * np.cos(a), rho * np.sin(a)
    villi = np.sin(9 * x + 2 * np.sin(5 * z)) * np.sin(9 * z + 2 * np.sin(4 * x))
    hug = ease(T, 8.5, 11)
    y = (FLOOR + 0.05 * rho ** 2 + 0.03 * villi
         + 0.3 * hug * np.exp(-((rho - 0.34) / 0.16) ** 2))
    p = (0.8 + 1.2 * np.clip(villi, 0, 1) ** 2) * np.clip((2.6 - rho) / 0.8, 0, 1)
    p = p + 0.9 * hug * np.exp(-rho ** 2 / 0.3)
    n = unit(np.stack([-0.1 * x, 1 + 0 * x, -0.1 * z], 1))
    return surface(np.stack([x, y, z], 1), p, n)


EARLY = (0.36, 0.08, 0.10, 0.26, 0.20)  # cells, coat, dust, tube, wall


def early(u, v, w, T):
    return deal(u, v, w, EARLY, [lambda a, b, c, f=f: f(a, b, c, T)
                                 for f in (cells, shell, cloud, tube, lining)])


def fall(u, v, w, t):
    """0-4 s: a single bright cell drifts down a dark tube."""
    return early(u, v, w, t)


def divide(u, v, w, t):
    """4-8 s: it splits in two, again and again: 2, 4, 8, 16 cells."""
    return early(u, v, w, 4.0 + t)


def nest(u, v, w, t):
    """8-14 s: the ball of cells lands; the soft wall closes around it."""
    return early(u, v, w, 8.0 + t)


# ── soft rods: the heart is built from them ──
def rods(P, A, B, RA, RB):              # distance from every grain to every part
    ba = B - A
    pa = P[:, None] - A
    h = np.clip((pa * ba).sum(-1) / ((ba * ba).sum(-1) + 1e-9), 0, 1)
    q = pa - ba * h[..., None]
    l = np.sqrt((q * q).sum(-1)) + 1e-9
    return l - (RA + (RB - RA) * h), q / l[..., None]


def melt(d, k):                         # soft minimum: parts flow into each other
    m = d.min(-1, keepdims=True)
    e = np.exp(-(d - m) / k)
    s = e.sum(-1, keepdims=True)
    return m[..., 0] - k * np.log(s[..., 0]), e / s


def skin(P, A, B, RA, RB, groups):      # distance to the skin and its facing
    d, g = rods(P, A, B, RA, RB)
    ds, ns = [], []
    for idx, k in groups:
        dg, wg = melt(d[:, idx], k)
        ds.append(dg)
        ns.append((wg[..., None] * g[:, idx]).sum(1))
    dd, wd = melt(np.stack(ds, 1), 0.022)
    return dd, unit((wd[..., None] * np.stack(ns, 1)).sum(1))


def picker(A, B, RA, RB, boost):        # more grains for bigger parts
    r = (RA + RB) / 2
    area = r * (np.linalg.norm(B - A, axis=1) + 2 * r) * boost
    return np.cumsum(area) / area.sum()


def neighbours(poses, groups, reach=0.3):
    """For every part, the parts whose skin can come near it in any pose."""
    near = None
    for A, B, RA, RB in poses:
        h = np.linspace(0, 1, 7)
        S = (A[:, None] + (B - A)[:, None] * h[:, None]).reshape(-1, 3)
        r = (RA[:, None] + (RB - RA)[:, None] * h).reshape(-1)
        d = rods(S, A, B, RA, RB)[0] - r[:, None]
        hit = (d.reshape(len(A), 7, -1).min(1) < reach)
        near = hit if near is None else near | hit
    out = []
    for j in range(len(near)):
        idx = np.flatnonzero(near[j] | (np.arange(len(near)) == j))
        local = {k: i for i, k in enumerate(idx)}
        sub = [([local[k] for k in g if k in local], kk) for g, kk in groups]
        out.append((idx, [s for s in sub if s[0]]))
    return out


def grains(u, v, w, parts, pick, near):
    """Each grain starts on its own part and slides onto the melted skin."""
    A, B, RA, RB = (np.asarray(a, np.float32) for a in parts)
    j = np.minimum(np.searchsorted(pick, w), len(A) - 1)
    L = np.linalg.norm(B - A, axis=1, keepdims=True)
    axis = np.where(L > 1e-6, (B - A) / np.maximum(L, 1e-9), [0.0, 1.0, 0.0])
    across = unit(np.cross(axis, [0.3, 0.1, 1.0]))
    up = np.cross(across, axis)
    c = sphere(rnd(v, 59), rnd(u, 61))  # a direction in the part's own frame
    s = c[:, :1] * axis[j] + c[:, 1:2] * across[j] + c[:, 2:] * up[j]
    h = np.clip(rnd(u, 53) * 1.2 - 0.1, 0, 1)
    P = A[j] + (B[j] - A[j]) * h[:, None]
    P = P + s * (RA[j] + (RB[j] - RA[j]) * h)[:, None]
    P, n = P.astype(np.float32), np.zeros((len(u), 3), np.float32)
    for k in np.unique(j):              # only the parts close enough to matter
        m = j == k
        idx, groups = near[k]
        Q = P[m]
        for _ in range(2):
            d, nk = skin(Q, A[idx], B[idx], RA[idx], RB[idx], groups)
            Q = Q - d[:, None] * nk
        P[m], n[m] = Q, nk
    return P, n


# ── the body: one child carved as a distance field (fetus.py), at any age g ──
# the skin is spread with points once; each point keeps to its own part
# (head, trunk, an arm, a hand, a leg, a foot), so it follows that part as
# the child grows, brings a thumb to its mouth and opens its eyes
POOL = fetus.grain_pool(600_000, Path(__file__).parent / "cikti" / "birth_skin.npz")
PART = POOL["part"]
SLIT, SLIT_X, SLIT_Y = POOL["eye"].T        # the points inside the open eye
HANDS, FEET = (4, 10), (7, 13)          # their places in fetus.PARTS


# how open the skin must be to take full light
CREASE = (0.5, 0.45)
# the near eyeball, in the head's frame
BALL = np.array(fetus.BALL[:2] + (-0.165,))
# where both eyes look: ahead, a little to us
GAZE = unit(np.array([0.9, 0.22, -0.40]))


def features():
    """1 where the child has its lines: eyes and lids, nose, lips, ears,
    fingers and toes; 0 on the plain skin."""
    q = POOL["face"]

    def blob(at, r):
        return np.exp(-0.5 * np.sum(((q - at) / r) ** 2, axis=1))

    f = np.maximum(blob([0.50, -0.19, 0.0], [0.05, 0.06, 0.05]),       # nose
                   blob([0.48, -0.32, 0.0], [0.04, 0.035, 0.07]))      # lips
    for s in (-1, 1):
        # eye
        f = np.maximum(f, blob([0.40, -0.07, 0.165 * s], [0.06, 0.045, 0.09]))
        # ear
        f = np.maximum(f, blob([-0.07, -0.12, 0.40 * s], [0.09, 0.11, 0.06]))
    f = np.where(PART == 0, np.clip(1.3 * f, 0, 1), 0.0)
    f[np.isin(PART, HANDS + FEET)] = 0.7
    return f


def fill():
    """How densely each point is chosen: the lines most, the inside of the
    eye even more. Each grain is dimmed in turn, so the skin stays even."""
    w = 1 + 6 * FEATURE
    w[SLIT > 0] = 25.0
    return w


# close on the face: the back of the head empties
def focus():
    q = POOL["face"]
    return np.where(q[:, 0] > 0.12, FILL, np.where(q[:, 0] > 0.0, 0.4, 0.03))


# diving into the near eye: almost all grains there
def near_eye():
    r = np.linalg.norm(POOL["face"] - BALL, axis=1)
    return 0.02 + 10 * np.exp(-0.5 * (r / 0.08) ** 2) + 60 * (SLIT > 0) * (r < 0.1)


FEATURE = features()
FILL = fill()
FOCUS, EYE_FILL = focus(), near_eye()


def choose(where, fills):
    """Chosen points, and for each fill: its running total and how dense it
    makes every point (1 = as dense as the plain skin)."""
    idx = np.flatnonzero(where)
    return idx, [(np.cumsum(f[idx]), f / f[idx].mean()) for f in fills]


SKIN, HEAD = choose(PART != 0, [FILL]), choose(PART == 0, [FILL, FOCUS, EYE_FILL])


def pose(T):
    """Age, thumb and eyes at time T: the same child the whole way through."""
    g = (0.22 * smooth((T - 14) / 8) + 0.2 * smooth((T - 22) / 8)
         + 0.58 * smooth((T - 30) / 10))
    return g, ease(T, 40.5, 44.5), ease(T, AT["eye"], AT["eye"] + 1.8)


# a grain fades out and back in as it changes place
def handover(x, mark, soft=0.03):
    return np.clip(np.abs(x - mark) / soft, 0, 1)


def view(T):                            # where the camera stands at time T
    yaw, pitch, d, aim = camera(T)
    ahead = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                      np.cos(yaw) * np.cos(pitch)])
    return np.asarray(aim, float) - ahead * d


def skin_points(u, v, w, chosen, T, mix=(1.0,)):
    """Grains on the skin. Each grain draws its point once, from one of the
    fills (mix: how many grains use each), and is dimmed by how densely the
    fills crowd that point. The child is drawn by its lines: where the skin
    turns away from us (its outline) and on the eyes, nose, lips, ears,
    fingers and toes; the plain skin in between keeps only a few dim grains."""
    idx, fills = chosen
    which = np.searchsorted(np.cumsum(mix)[:-1], rnd(u, 239), "right")
    k = np.zeros(len(u), int)
    for j, (run, _) in enumerate(fills[:len(mix)]):
        m = which == j
        at = np.searchsorted(run, rnd(u[m], 211) * run[-1])
        k[m] = idx[np.minimum(at, len(idx) - 1)]
    crowd = sum(c * fills[j][1][k] for j, c in enumerate(mix))
    crowd = crowd / crowd.mean()        # what is in view keeps its brightness
    g, suck, eyes = pose(T)
    size = 0.5 + 0.5 * g                # the embryo is half as big
    P, n, open_ = fetus.place(POOL, k, g, suck, eyes)
    side = unit(np.cross(n, sphere(rnd(u, 191), rnd(v, 193))))
    # no two grains on one spot
    P = (P + side * (0.003 * rnd(w, 197))[:, None]) * size
    crease = 0.3 + 0.7 * np.clip((open_ - CREASE[0]) / CREASE[1], 0, 1) ** 1.4
    edge = 1 - np.abs(np.sum(n * unit(P - view(T)), axis=1))   # 1 on the outline
    feat = FEATURE[k]
    keep = np.maximum(LINES[0] + (1 - LINES[0]) * edge ** 2, feat)
    # fades in and out, no pop
    seen = np.clip((keep - rnd(v, 241)) / 0.12, 0, 1)
    line = (LINES[1] + LINES[2] * edge ** 4 + LINES[3] * feat) * seen
    return k, P, n, np.minimum(crowd ** -0.7, 2.5) * line, crease


# plain skin kept, its light; outline, feature light
LINES = (0.3, 0.35, 2.2, 1.3)


def skin_layer(u, v, w, T, at, clear):
    k, P, n, flat, crease = skin_points(u, v, w, SKIN, T)
    p = (2.0 + 0.5 * rnd(u, 67)) * flat * crease * (1 - clear)
    if T >= BEATS[0]:                   # every beat, a wave of light over the skin
        p = p * (1 + 0.9 * pulse(np.linalg.norm(P - at, axis=1), T, 0.18, 1.2))
    return surface(P, p, n)


ACROSS = unit(np.cross(GAZE, [0, 1.0, 0]))   # across and up the iris
LIFT = np.cross(ACROSS, GAZE)


def eyeball(u, v):
    """Fixed points on the front of the eyeball, each grain its own, finer
    than the skin's points: where they lie, from the eyeball's middle."""
    cos_ = 1 - (1 - np.cos(np.radians(58))) * rnd(u, 433)
    sin_, phi = np.sqrt(1 - cos_ ** 2), 2 * PI * rnd(v, 439)
    return (cos_[:, None] * GAZE + (sin_ * np.cos(phi))[:, None] * ACROSS
            + (sin_ * np.sin(phi))[:, None] * LIFT)


# how wide the pupil is, in degrees: it opens like a gate
def pupil(T):
    return 9.5 + 12.0 * ease(T, AT["dive"] + 0.1, AT["dive"] + 0.8)


def iris(d, T):
    """The open eye, seen from the eyeball's middle: a dark pupil, a bright
    ring around it, fine streaks out to a dark rim, the white, one glint."""
    turn = np.degrees(np.arccos(np.clip(d @ GAZE, -1, 1)))
    phi = np.arctan2(d @ LIFT, d @ ACROSS)
    streak = 0.5 + 0.5 * np.sin(31 * phi + 3 * np.sin(7 * phi) + 0.4 * turn)
    gate = pupil(T)
    look = np.where(turn < gate, 0.05,                                  # pupil
           # bright ring
           np.where(turn < max(13.5, gate + 3.0), 2.2,
           np.where(turn < 22.0, 0.8 + 1.0 * streak,                    # streaks
           # dark rim, white
           np.where(turn < 25.5, 0.35, 0.6))))
    shine = unit(GAZE + 0.16 * LIFT - 0.12 * ACROSS)
    glint = np.degrees(np.arccos(np.clip(d @ shine, -1, 1))) < 2.8
    return look + 9.0 * glint


EYE_GAIN = 1.0


def head_layer(u, v, w, T, at, clear, close):
    """The head and face. Close up, the grains gather on the face, and as we
    dive, around the near eye; inside the open eye, the iris."""
    dive = 0.6 * ease(T, 55.8, 57.2)
    mix = ((1 - dive) * (1 - close), (1 - dive) * close, dive)
    k, P, n, flat, crease = skin_points(u, v, w, HEAD, T, mix)
    eyes = pose(T)[2]
    p = (2.0 + 0.5 * rnd(u, 67)) * flat * crease * (1 + 0.3 * ease(T, 53.5, 55.5))
    inside = SLIT[k] > 0
    # the open eye: its grains move onto the eyeball
    if inside.any() and eyes > 0:
        g = pose(T)[0]
        z0 = 0.165 * np.sign(POOL["face"][k[inside], 2])
        d = eyeball(u[inside], v[inside])
        q = np.c_[np.full(len(d), BALL[0]), np.full(len(d), BALL[1]), z0]
        q = q + fetus.BALL[2] * d
        # between the lids
        shown = np.clip(-fetus.slit(q, z0, eyes)[0] / 0.002, 0, 1)
        on = shown > 0
        at_eye = np.flatnonzero(inside)[on]
        P[at_eye] = fetus.from_head(q[on], g) * (0.5 + 0.5 * g)
        n[at_eye] = d[on] @ fetus.head_frame(g)[1]
        look = iris(d[on], T) * EYE_GAIN * flat[at_eye] * shown[on]
        # the wet eye takes light
        p[at_eye] = look * (2.0 + 0.5 * rnd(u[at_eye], 67)) * 0.5
        # the rest stay under the lids
        p[np.flatnonzero(inside)[~on]] *= 1 - eyes
    p = p * (1 - clear)
    x = rnd(u, 239)                     # the moments this grain changes fill
    p = p * handover(x, mix[0]) * handover(x, mix[0] + mix[1])
    if T >= BEATS[0]:
        p = p * (1 + 0.9 * pulse(np.linalg.norm(P - at, axis=1), T, 0.18, 1.2))
    return surface(P, p, n)


def joints(g, suck):
    """The body's main points at age g, for the vessels and the cord."""
    sk = fetus.skeleton(g, suck)
    size = 0.5 + 0.5 * g
    def W(x):
        return (fetus.NECK + (np.asarray(x, float) - fetus.NECK) * sk["k"]) * size
    J = {"neck": W((0.05, 0.40, 0)), "throat": W((-0.05, 0.18, 0)),
         "chest": W((-0.06, 0.08, 0)), "belly": W((0.04, -0.36, 0)),
         "hips": W(lerp((0.02, -0.66, 0), (-0.10, -0.76, 0), g)),
         "navel": W((0.36 + 0.1 * (1 - g) ** 2, -0.42, 0))}
    for s, side in ((-1, "R"), (1, "L")):
        j = sk[s]
        palm = j["wrist"] + unit(j["wrist"] - j["elbow"]) * 0.1 * sk["hk"]
        toe = j["ankle"] + unit(j["toward"]) * 0.25 * sk["fk"]
        for name, x in (("shoulder", j["sh"]), ("elbow", j["elbow"]),
                        ("wrist", j["wrist"]),
                        ("palm", palm), ("hip", j["hip"]), ("knee", j["knee"]),
                        ("ankle", j["ankle"]), ("toe", toe)):
            J[f"{name}_{side}"] = W(x)
    return J


# ── the heart: a straight tube that folds into four rooms ──
HEART = {                               # (tube, folded heart) around its centre
    "left": (((0, -.02, 0), (0, -.12, 0), .045, .04),
             ((0, .08, .03), (.12, -.16, -.04), .11, .035)),
    "right": (((0, .06, 0), (0, -.02, 0), .045, .045),
              ((-.03, .06, -.08), (.08, -.13, -.10), .10, .03)),
    "atrium_l": (((0, -.16, 0), (0, -.16, 0), .04, .04),
                 ((-.08, .13, .07), (-.08, .13, .07), .07, .07)),
    "atrium_r": (((0, -.20, 0), (0, -.20, 0), .04, .04),
                 ((-.08, .10, -.10), (-.08, .10, -.10), .075, .075)),
    "aorta": (((0, .06, 0), (0, .16, 0), .035, .035),
              ((0, .10, 0), (0, .26, .02), .035, .035)),
    "arch": (((0, .16, 0), (0, .22, 0), .03, .03),
             ((0, .26, .02), (-.13, .28, .03), .033, .033)),
    "descend": (((0, .22, 0), (0, .26, 0), .025, .025),
                ((-.13, .28, .03), (-.18, .08, .03), .03, .03)),
    "trunk": (((0, .10, 0), (0, .18, 0), .03, .03),
              ((-.01, .08, -.06), (.06, .22, -.05), .03, .03)),
}
HEART_AT = np.array([.08, -.05, -.03])
LIT = unit(np.array(LIGHT))
ONE = [(list(range(len(HEART))), 0.03)]
DONE = [np.array([h[1][i] for h in HEART.values()], float) for i in range(4)]
HEART_PICK = picker(*DONE, np.ones(len(HEART)))
TUBE = [np.array([h[0][i] for h in HEART.values()], float) for i in range(4)]
HEART_NEAR = neighbours([[lerp(a, b, f) for a, b in zip(TUBE, DONE)]
                         for f in (0, 0.5, 1)], ONE, reach=1.0)


def heart_layer(u, v, w, T, at, fold, size):
    beat = squeeze(T)
    pull = np.array([1 - 0.16 * beat * (k in ("left", "right")) for k in HEART])
    A, B, RA, RB = (lerp(np.array([h[0][i] for h in HEART.values()], float),
                         DONE[i], fold) for i in range(4))
    A, B = at + A * size, at + B * size
    P, n = grains(u, v, w, (A, B, RA * size * pull, RB * size * pull),
                  HEART_PICK, HEART_NEAR)
    p = 0.6 * ((0.5 + 0.8 * fold) * (1.2 + 0.4 * rnd(u, 71)) + 1.4 * beat)
    p = p * (1 - 0.65 * ease(T, 31, 34))        # later it only glows softly
    shade = 0.5 + 0.8 * np.clip(n @ LIT, 0, 1)    # it glows through the skin
    return light(P, p * shade)


# ── blood: light runs from the heart down every vessel ──
SAC_C = np.array([0.1, -0.1, 0.0])
R_SAC = 2.3
PLACE = unit(np.array([0.7, -0.45, 0.55]))     # where the placenta sits


def routes(J, at):                      # vessel lines: (points, distance at start)
    down = [at, J["chest"], J["belly"], J["hips"]]
    out = [([at, J["throat"], J["neck"]], 0.0), (down, 0.0)]
    start = sum(np.linalg.norm(np.diff(down, axis=0), axis=1))
    for s in "RL":
        arm = ("shoulder", "elbow", "wrist", "palm")
        out.append(([at] + [J[f"{n}_{s}"] for n in arm], 0.0))
        leg = ("hip", "knee", "ankle", "toe")
        out.append(([J["hips"]] + [J[f"{n}_{s}"] for n in leg],
                    start))
    return out


def along(pts, s):                      # a point at fraction s of a line's length
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    run = np.r_[0, np.cumsum(seg)]
    x = s * run[-1]
    k = np.clip(np.searchsorted(run, x, "right") - 1, 0, len(seg) - 1)
    f = ((x - run[k]) / np.maximum(seg[k], 1e-9))[:, None]
    return pts[k] + (pts[k + 1] - pts[k]) * f, x


def vessels(u, v, w, T, J, at, grow):
    size = 0.5 + 0.5 * grow
    lines = routes(J, at)
    k = np.minimum((w * len(lines)).astype(int), len(lines) - 1)
    P, dist = np.zeros((len(u), 3)), np.zeros(len(u))
    for j, (pts, s0) in enumerate(lines):
        m = k == j
        P[m], x = along(pts, rnd(u[m], 73))
        dist[m] = s0 + x
    P = P + 0.03 * size * np.stack([np.sin(17 * dist), np.sin(13 * dist + 1),
                                    np.cos(11 * dist)], 1)      # vessels wind
    fine = rnd(v, 79) < 0.4             # fine branches spread into the body
    reach = np.where(fine, (0.03 + 0.2 * rnd(u, 83) ** 1.5) * size, 0.008 * size)
    P = P + sphere(rnd(v, 89), rnd(w, 97)) * reach[:, None]
    if T < BEATS[0]:
        return light(P, 0.04 + 0 * u)
    wave = pulse(dist + np.where(fine, reach * 2, 0), T)
    p = np.where(fine, 0.06 + 1.3 * wave, 0.12 + 2.4 * wave)
    return light(P, p * (1 - 0.55 * ease(T, 31, 34)))


def cord_line(J, s, T):                 # the cord: belly button to the placenta
    a = J["navel"]
    d = SAC_C + PLACE * (R_SAC - 0.1)
    b = a + [0.5, -0.35, -0.25 + 0.06 * np.sin(0.6 * T)]
    c = d - PLACE * 0.8 + [0, -0.25, 0]
    s = s[:, None]
    P = ((1 - s) ** 3 * a + 3 * (1 - s) ** 2 * s * b
         + 3 * (1 - s) * s ** 2 * c + s ** 3 * d)
    D = (3 * (1 - s) ** 2 * (b - a) + 6 * (1 - s) * s * (c - b)
         + 3 * s ** 2 * (d - c))
    return P, unit(D), np.linalg.norm(a - J["chest"])


def cord(u, v, w, T, J, at, grow):   # a twisted tube with two bright vessels
    s = rnd(u, 101)
    P, D, s0 = cord_line(J, s, T)
    x = unit(np.cross(D, [0, 1, 0]))
    y = np.cross(D, x)
    vein = rnd(v, 103) < 0.3
    a = np.where(vein, 2 * PI * (9 * s + (rnd(w, 107) < 0.5) / 2),
                 2 * PI * rnd(w, 109))
    r = np.where(vein, 0.03, 0.055) * (0.6 + 0.4 * grow)
    n = x * np.cos(a)[:, None] + y * np.sin(a)[:, None]
    wave = pulse(s0 + s * 2.6, T) if T >= BEATS[0] else 0 * s
    p = np.where(vein, 0.6 + 2.0 * wave, 0.35 + 0.25 * np.sin(a * 2 + 40 * s) ** 2)
    return surface(P + n * r[:, None], p, np.where(vein[:, None], 0.0, n))


def placenta(u, v, w, T):               # a thick disc on the wall, full of vessels
    e1 = unit(np.cross(PLACE, [0, 1, 0]))
    e2 = np.cross(PLACE, e1)
    rho, a = 0.55 * np.sqrt(rnd(u, 113)), 2 * PI * rnd(v, 127)
    n = (np.cos(rho)[:, None] * PLACE + np.sin(rho)[:, None]
         * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2))
    lobes = 0.5 + 0.5 * np.sin(7 * a + 3 * np.sin(11 * rho))
    depth = (0.16 * (1 - (rho / 0.55) ** 2) * (0.7 + 0.3 * lobes)
             * rnd(w, 131) ** 0.3)
    vein = np.abs(np.sin(9 * a + 6 * rho)) < 0.12
    beat = pulse(2.8 + 0 * rho, T) if T >= BEATS[0] else 0 * rho
    p = (0.3 + 0.35 * lobes ** 2 + vein * (0.7 + 1.2 * beat))
    return surface(SAC_C + n * (R_SAC - depth)[:, None], p, -n)


def sac(u, v, w, T):                    # the thin clear sac around everything
    n = sphere(rnd(u, 137), rnd(v, 139))
    ripple = np.sin(5 * n[:, 0] + 0.4 * T) * np.sin(6 * n[:, 1] - 0.3 * T)
    return surface(SAC_C + n * R_SAC, 0.06 + 0.08 * ripple ** 2, n)


def motes(u, v, w, T):                  # specks floating in the water
    ph = 2 * PI * rnd(w, 149)
    reach = R_SAC * 0.92 * rnd(w, 163) ** 0.33
    P = SAC_C + sphere(rnd(u, 151), rnd(v, 157)) * reach[:, None]
    P = P + 0.08 * np.stack([np.sin(0.3 * T + ph), np.sin(0.23 * T + 2 * ph),
                             np.sin(0.27 * T + 3 * ph)], 1)
    glow = 0.6 + 0.4 * np.sin(2 * T + ph)
    return light(P, 0.12 + 0.7 * rnd(u, 167) ** 6 * glow)


# body, head, heart, vessels, cord, placenta, sac, specks
WOMB = (0.40, 0.24, 0.05, 0.07, 0.05, 0.05, 0.10, 0.04)
CLOSE = (0.09, 0.72, 0.02, 0.02, 0.02, 0.03, 0.06, 0.04)   # close on the face


# how many of each group go to the head
TO_HEAD = 1 - np.array(CLOSE) / np.array(WOMB)
TO_HEAD[1] = 0.0


def womb(u, v, w, T, fold=0.0, size=1.0, clear=0.0, close=0.0):
    g, suck, _ = pose(T)
    J = joints(g, suck)
    at = HEART_AT * (0.5 + 0.5 * g)
    edge = np.r_[0, np.cumsum(WOMB)] / np.sum(WOMB)
    k = np.clip(np.searchsorted(edge, w, "right") - 1, 0, len(WOMB) - 1)
    wk = (w - edge[k]) / (edge[k + 1] - edge[k])
    x, go = rnd(v, 229), close * TO_HEAD[k]
    k = np.where(x < go, 1, k)
    makers = [
        lambda a, b, c: skin_layer(a, b, c, T, at, clear),
        lambda a, b, c: head_layer(a, b, c, T, at, clear, close),
        lambda a, b, c: heart_layer(a, b, c, T, at, fold, size * (0.42 + 0.18 * g)),
        lambda a, b, c: vessels(a, b, c, T, J, at, g),
        lambda a, b, c: cord(a, b, c, T, J, at, g),
        lambda a, b, c: placenta(a, b, c, T),
        lambda a, b, c: sac(a, b, c, T),
        lambda a, b, c: motes(a, b, c, T)]
    out = np.zeros((9, len(w)))
    out[8] = k <= 1                     # only the skin hides what is behind it
    for j, make in enumerate(makers):
        m = k == j
        if m.any():
            for i, col in enumerate(make(u[m], v[m], wk[m])):
                out[i, m] = col
    out[3] *= np.where(TO_HEAD[k] > 0, handover(x, go), 1.0)
    return tuple(out)


def embryo(u, v, w, t):
    """14-22 s: a curled embryo, its head bowed; a knot of heart cells appears."""
    return womb(u, v, w, 14.0 + t, size=0.35 + 0.65 * smooth((t - 5) / 3),
                clear=0.55 * smooth((t - 6) / 2))


def heart(u, v, w, t):
    """22-30 s: the tube folds into a heart; every beat lights up the body."""
    return womb(u, v, w, 22.0 + t, fold=smooth(t / 3),
                clear=0.55 * (1 - smooth((t - 6) / 2)))


def growth(u, v, w, t):
    """30-40 s: arms and legs stretch, fingers part, a face takes shape."""
    return womb(u, v, w, 30.0 + t, fold=1.0)


def thumb(u, v, w, t):
    """40-48 s: one hand finds the mouth: the first suck of a thumb."""
    return womb(u, v, w, 40.0 + t, fold=1.0)


def cradle(u, v, w, t):
    """48-52.5 s: the whole child, floating, the heart still beating."""
    return womb(u, v, w, 48.0 + t, fold=1.0)


for f in (divide, nest, heart, growth, thumb, cradle):
    f.carry = True                      # same grains go on: no break between shapes
for f in (embryo, heart, growth, thumb, cradle):
    f.solid = True                      # a surface in front hides what is behind it
    f.halo_scale = 0.0                  # no halo: the child stays clear and still
    f.rim, f.even = 0.35, 1.0           # smooth skin: no sparkle


# ── 52.5-56.5 s: close on the face; the eyes open ──
def eye(u, v, w, t):
    """52.5-56.5 s: close on the face; for the first time, the eyes open."""
    T = 52.5 + t
    return womb(u, v, w, T, fold=1.0, close=ease(T, 53.5, 55.5))


eye.carry = eye.solid = True
eye.halo_scale, eye.rim, eye.even = 0.0, 0.35, 1.0

# the near eye, and the way it looks out: the camera comes in along it
_F, _U, _S = fetus.head_frame(1.0)[1]
EYE_AXIS = unit(GAZE[0] * _F + GAZE[1] * _U + GAZE[2] * _S)
EYE_C = fetus.from_head(BALL + fetus.BALL[2] * GAZE)     # the middle of the pupil
UP = unit(np.array([0, 1.0, 0]) - EYE_AXIS[1] * EYE_AXIS)
SIDE = np.cross(UP, EYE_AXIS)
DEEP = 2.6                              # how long the way through the pupil is


def galaxy(u, v, w, T):                 # three arms around a bright core
    mid = EYE_C - EYE_AXIS * 3.2
    kind = np.searchsorted([0.62, 0.75], w, "right")
    r = 1.1 * rnd(u, 269) ** 0.7
    arm = np.floor(rnd(v, 271) * 3)
    a = (2 * PI * arm / 3 + 2.2 * np.log(r + 0.05)
         + 0.3 * gauss(rnd(w, 277), rnd(u, 281)))
    a = a + 0.15 * T
    flat = (np.cos(a) * r)[:, None] * SIDE + (np.sin(a) * r)[:, None] * UP
    disk = mid + flat + EYE_AXIS * 0.03 * gauss(rnd(v, 283), rnd(w, 293))[:, None]
    bulge = 0.18 * rnd(w, 313) ** 0.5
    core = mid + sphere(rnd(u, 307), rnd(v, 311)) * bulge[:, None]
    stars = mid + sphere(rnd(u, 317), rnd(v, 331)) * (2 + 4 * rnd(w, 337))[:, None]
    P = np.choose(kind[:, None], [disk, core, stars])
    p = np.choose(kind, [0.5 + 1.4 * np.exp(-2 * r), 1.6 + 0 * r,
                         0.3 + 1.2 * rnd(u, 347) ** 8])
    return light(P, p)


def tunnel(u, v, w, T):
    """The gate: in the open pupil, a whirl of light; behind it, streams of
    light wind down a narrow throat that opens into the dark and rush past
    us as we go through."""
    # how deep, flowing to us
    s = DEEP * ((rnd(u, 401) - 0.4 * T) % 1)
    r = 0.012 + 0.33 * (s / DEEP) ** 1.4
    arm = np.floor(rnd(v, 403) * 7)
    a = (2 * PI * arm / 7 + 2.4 * s - 1.8 * T
         + 0.05 * gauss(rnd(w, 409), rnd(v, 411)))
    r = r * (1 + 0.04 * gauss(rnd(u, 419), rnd(w, 421)))
    P = (EYE_C - EYE_AXIS * s[:, None] + (np.cos(a) * r)[:, None] * SIDE
         + (np.sin(a) * r)[:, None] * UP)
    fade = np.clip(s / 0.08, 0, 1) * np.clip((DEEP - s) / 0.4, 0, 1)
    # far light shows too
    p = (1.0 + 2.5 * rnd(w, 431) ** 5) * fade * (1 + 2.0 * s / DEEP)
    eye_ = view(T)
    gate = fetus.BALL[2] * np.sin(np.radians(pupil(T)))
    outside = (eye_ - EYE_C) @ EYE_AXIS
    # until we are through, it shows only in the pupil
    if outside > 0:
        ray = P - eye_
        hit = eye_ + ray * (((EYE_C - eye_) @ EYE_AXIS) / (ray @ EYE_AXIS))[:, None]
        p = p * np.clip((gate - np.linalg.norm(hit - EYE_C, axis=1)) / 0.003, 0, 1)
    # the whirl, in the pupil itself: arms of light turning in toward its middle
    whirl = rnd(v, 443) < 0.4
    rr = gate * np.sqrt(rnd(u, 449))
    aa = (2 * PI * np.floor(rnd(w, 457) * 5) / 5 + 2.6 * np.log(rr / gate + 0.05)
          - 5.0 * T + 0.22 * gauss(rnd(u, 461), rnd(w, 463)))
    W = (EYE_C - EYE_AXIS * 0.004 + (np.cos(aa) * rr)[:, None] * SIDE
         + (np.sin(aa) * rr)[:, None] * UP)
    glow = (1.2 + 2.5 * (1 - rr / gate) ** 3) * (1 - ease(outside, 0.12, 0.02))
    P = np.where(whirl[:, None], W, P)
    p = np.where(whirl, glow, p)
    return P, p


def beyond(u, v, w, t):
    """56.5-60 s: into the pupil. It lights up, opens like a gate, and its
    streams of light carry us through; on the other side, a galaxy."""
    T = AT["dive"] + t
    out = np.array(eye(u, v, w, T - 52.5))
    edge = np.r_[0, np.cumsum(WOMB)] / np.sum(WOMB)
    k = np.clip(np.searchsorted(edge, w, "right") - 1, 0, len(WOMB) - 1)
    # the grains that are on the head now
    head = (k == 1) | (rnd(v, 229) < TO_HEAD[k])
    # the face slips past us; the rest go to the gate
    out[3] *= np.where(head, 1 - ease(T, 57.45, 57.85),
                       1 - ease(T, AT["dive"], 56.9))
    stars = galaxy(u, v, rnd(w, 499), T)
    sky = np.array([np.broadcast_to(x, w.shape) for x in stars])
    P, p = tunnel(u, v, w, T)
    # the pupil lights up
    on = ease(T, 56.9, 57.5)
    # the streams become stars
    go = ease(T, AT["pass"] - 0.1, AT["pass"] + 0.7)
    way = np.zeros_like(sky)
    way[:3] = (P * (1 - go) + sky[:3].T * go).T
    way[3] = p * on * (1 - go) + sky[3] * go
    # the face's grains, as stars
    sky[3] *= ease(T, 58.3, 59.1)
    late = T >= 57.85
    rest = T >= 56.9
    face = out[:8]
    out = np.where(head, sky if late else face, way if rest else face)
    ortu = head & (T < 57.85)           # only the face hides what is behind it
    return tuple(np.vstack([out, ortu[None].astype(float)]))


beyond.carry = beyond.solid = True
beyond.halo_scale, beyond.rim, beyond.even = 0.0, 0.35, 1.0


# ── the camera: always moving; close on the heart, the thumb, then the eye ──
EYE_YAW = float(np.arctan2(EYE_AXIS[0], -EYE_AXIS[2])) + 4 * PI
EYE_PITCH = float(np.arcsin(-EYE_AXIS[1]))
KEYS = [                                # seconds, yaw, pitch, distance
    (0.0, 0.0, -0.40, 2.3), (3.0, 0.7, -0.15, 2.0), (5.5, 1.4, -0.45, 1.7),
    (8.0, 2.1, -0.80, 2.3), (11.0, 2.6, -1.00, 2.8), (13.5, 3.1, -0.55, 2.4),
    (15.5, 5.2, -0.25, 3.4), (18.5, 6.2, 0.15, 2.6), (22.0, 6.7, -0.10, 2.0),
    (25.0, 7.0, 0.12, 1.45), (28.0, 7.5, -0.20, 2.2), (31.0, 8.0, -0.05, 4.2),
    (35.0, 9.0, -0.40, 4.8), (39.0, 10.6, 0.15, 3.6), (41.5, 13.3, 0.05, 2.9),
    (44.5, 13.12, 0.05, 2.4), (47.5, 12.97, 0.1, 1.9), (50.5, 15.0, -0.35, 5.0),
    (53.0, 13.6, -0.10, 1.9), (54.5, EYE_YAW + 0.04, EYE_PITCH, 1.0),
    (56.5, EYE_YAW, EYE_PITCH, 0.62),
]
AIMS = [                                # seconds, the point the camera looks at
    (15.5, 0.05, -0.05, 0), (18.5, 0, 0, 0), (22.0, 0.1, -0.02, -0.02),
    (25.0, 0.1, -0.01, -0.02), (28.0, 0.1, -0.01, -0.02), (31.0, 0.1, 0, 0),
    (35.0, 0.05, -0.05, 0), (39.0, 0.2, 0.15, -0.05), (41.5, 0.2, 0.2, -0.05),
    (44.5, 0.25, 0.28, -0.05), (47.5, 0.32, 0.38, -0.05), (50.5, 0.1, -0.05, 0),
    (53.0, 0.38, 0.48, -0.08), (54.5, *EYE_C), (56.5, *EYE_C),
]


def glide(keys, T):                     # a smooth curve through the key values
    ts = np.array([k[0] for k in keys])
    vs = np.array([k[1:] for k in keys], float)
    i = int(np.clip(np.searchsorted(ts, T) - 1, 0, len(ts) - 2))

    def slope(j):
        a, b = max(j - 1, 0), min(j + 1, len(ts) - 1)
        return (vs[b] - vs[a]) / (ts[b] - ts[a])

    h = ts[i + 1] - ts[i]
    s = float(np.clip((T - ts[i]) / h, 0, 1))
    return ((2 * s ** 3 - 3 * s ** 2 + 1) * vs[i]
            + (s ** 3 - 2 * s ** 2 + s) * h * slope(i)
            + (3 * s ** 2 - 2 * s ** 3) * vs[i + 1]
            + (s ** 3 - s ** 2) * h * slope(i + 1))


def camera(T):
    """yaw, pitch (below zero looks down), distance, target point."""
    if T >= AT["dive"]:                 # straight into the pupil, and through
        k = ease(T, AT["dive"], AT["pass"] + 0.1)
        out = 0.62 - 1.55 * k ** 1.6 - 0.06 * ease(T, AT["pass"] + 0.1, 60)
        return EYE_YAW, EYE_PITCH, out + 2.0, EYE_C - 2.0 * EYE_AXIS
    yaw, pitch, d = glide(KEYS, T)
    if T < 15.5:                        # follow the cell, then the embryo
        aim = lerp(drift(min(T, 11.0)), AIMS[0][1:], ease(T, 11, 15.5))
    else:
        aim = glide(AIMS, T)
    sway = min(1.0, d / 2.5) * (1 - ease(T, 53, 54.5))
    return (yaw + 0.07 * sway * np.sin(0.61 * T),
            pitch + 0.05 * sway * np.sin(0.47 * T + 1),
            d * (1 + 0.04 * sway * np.sin(0.83 * T)), aim)


# seconds: (shape, start, form time, transition)
TIMELINE = [
    (fall, 0.0, 1.2, "flow"),           # gathers out of the dust
    (divide, 4.0, 0.001, "flow"),
    (nest, 8.0, 0.001, "flow"),
    (embryo, 14.0, 1.6, "flow"),
    (heart, 22.0, 0.001, "flow"),
    (growth, 30.0, 0.001, "flow"),
    (thumb, 40.0, 0.001, "flow"),
    (cradle, 48.0, 0.001, "flow"),
    (eye, 52.5, 0.001, "flow"),
    (beyond, AT["dive"], 0.001, "flow"),
]


def main():
    render(__file__, N, "birth_music.wav", "birth_beats.json", "birth.mp4",
           TIMELINE, seed=7, shake=False, halo=0.2, sizes=True, mono=True,
           clean_morph=True, sharp=True, final_note=f"days {DAYS}",
           hud_color="blue_white", fps=60, camera=camera, backface=BACKFACE,
           light=LIGHT, near=0.03)


if __name__ == "__main__":
    main()
