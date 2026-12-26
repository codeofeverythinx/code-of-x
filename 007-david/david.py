"""Code of everything: DAVID.

Everything is 180,000 particles. A block of marble is struck, chip by chip,
until the figure inside is free. The camera walks around him, climbs from
his feet to his face, and looks him in the eye. He smiles, he winks, and
the camera goes through the iris.

The figure is a 3D scan of the statue (CC BY) and a finer scan of the
head laid over it; every grain sits on that surface. Each shape function
gives every grain its position, brightness, colour and facing (normal).

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started; T: seconds since the start
"""

import json
from pathlib import Path

import numpy as np

import david_model as model
from parcacik_film4 import render

N = 180_000
PI = np.pi
EV = json.loads((Path(__file__).parent / "cikti" / "david_beats.json")
                .read_text(encoding="utf-8"))
BEATS = np.array(EV["vuruslar"])
STRIKES = np.array(EV["events"]["strikes"])     # one chisel blow each
SMILE, PING = EV["events"]["smile"], EV["events"]["ping"]
METRES = 5.17                                   # the statue, base to curls
MARBLE = np.array([0.97, 0.95, 0.90])
LIGHT = (0.5, 0.62, -0.6)               # high, in front, to his left
BACKFACE = 0.15


# ── small tools ──
def rnd(a, n):                          # a new random number from the same one
    return (a * n) % 1


def gauss(a, n):                        # the same, bell-shaped
    return np.sqrt(-2 * np.log(rnd(a, n) + 1e-9)) * np.cos(2 * PI * rnd(a, n + 1))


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


def out(P, p, n, cover=1.0, tint=None):
    """position, brightness, marble colour, facing, does it hide what is behind"""
    k = len(P)
    one = MARBLE if tint is None else tint
    rgb = tint if np.ndim(tint) == 2 else np.tile(one, (k, 1))
    cov = np.broadcast_to(np.asarray(cover, float), (k,))
    return (P[:, 0], P[:, 1], P[:, 2], p, rgb, n[:, 0], n[:, 1], n[:, 2], cov)


def handover(x, mark, soft=0.04):       # a grain fades out and in as it moves
    return np.clip(np.abs(x - mark) / soft, 0, 1)


# ── the statue as points ──
g = np.random.default_rng(1501)
BODY = model.statue_surface()
SP, SN = BODY(*g.random((3, 2_400_000)))
order = np.argsort(SP[:, 1])                    # sorted from the feet up
SP, SN = SP[order], SN[order]
SY = SP[:, 1]
LO, HI = BODY.box
NECK = 3.55                                     # below it: the body scan only
BODY_END = int(np.searchsorted(SY, NECK))

HEAD = model.head_surface()
HP, HN = HEAD(*g.random((3, 1_600_000)))
keep = HP[:, 1] > 3.50
HP, HN = HP[keep], HN[keep]


def middle():
    """The body's centre line: the mean of each slice of the figure."""
    edges = np.linspace(0, HI[1], 45)
    at = np.searchsorted(SY, edges)
    mid = np.array([SP[i:j].mean(0) for i, j in zip(at[:-1], at[1:])])
    mid = np.array([mid[max(0, i - 2):i + 3].mean(0) for i in range(len(mid))])
    c = (edges[:-1] + edges[1:]) / 2
    return lambda y: np.array([np.interp(y, c, mid[:, 0]), y,
                               np.interp(y, c, mid[:, 2])])


SPINE = middle()

# the left eye and the mouth, measured on the fine scan
INNER = np.array([-0.1185, 4.0869, -0.0706])
OUTER = np.array([-0.0917, 4.0906, 0.0064])
PUPIL = np.array([-0.0914, 4.0944, -0.0228])
UPPER = np.array([[-0.114, 4.0955, -0.0616], [-0.097, 4.1033, -0.0526],
                  [-0.0862, 4.1057, -0.0398], [-0.0867, 4.1035, -0.0206],
                  [-0.0931, 4.0975, 0.0026]])
LOWER = np.array([[-0.1158, 4.0823, -0.061], [-0.1038, 4.0782, -0.0485],
                  [-0.0939, 4.0767, -0.035], [-0.0882, 4.0786, -0.0193],
                  [-0.088, 4.0839, -0.0018]])
MOUTH_R = np.array([-0.1799, 3.9287, -0.1123])  # his right corner
MOUTH_L = np.array([-0.1170, 3.9292, -0.0472])
MOUTH_M = np.array([-0.1187, 3.9323, -0.0978])


def eye_frame():
    """Across, up and out of the eye; the eyeball as a sphere."""
    out_ = unit(np.array([0.866, 0.0, -0.5]))
    across = unit(OUTER - INNER)
    across = unit(across - out_ * (across @ out_))
    up = np.cross(out_, across)
    up = up if up[1] > 0 else -up
    return across, up, out_


ACROSS, UP, OUT = eye_frame()


def flat(P):                            # (across, up) of points around the eye
    d = P - PUPIL
    return d @ ACROSS, d @ UP


def rims():
    s_i, h_i = flat(INNER[None])
    s_o, h_o = flat(OUTER[None])
    su, hu = flat(UPPER)
    sl, hl = flat(LOWER)
    U = (np.r_[s_i, su, s_o], np.r_[h_i, hu, h_o])
    L = (np.r_[s_i, sl, s_o], np.r_[h_i, hl, h_o])
    return U, L


RIM_UP, RIM_LOW = rims()


def rim(s, r):
    return np.interp(s, r[0], r[1])


def eyeball():
    s, h = flat(HP)
    near = np.linalg.norm(HP - PUPIL, axis=1) < 0.05
    inside = near & (s > RIM_UP[0][0] + 0.004) & (s < RIM_UP[0][-1] - 0.004)
    inside &= (h < rim(s, RIM_UP) - 0.002) & (h > rim(s, RIM_LOW) + 0.002)
    Q = HP[inside]
    A = np.c_[2 * Q, np.ones(len(Q))]   # |p|^2 = 2 c.p + (r^2 - |c|^2)
    c = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)[0]
    centre = c[:3]
    return centre, np.sqrt(c[3] + centre @ centre), inside


BALL, BALL_R, IN_EYE = eyeball()
GAZE = unit(PUPIL - BALL)               # out of the eye, toward us
EYE = PUPIL - GAZE * 0.004               # the camera's mark


# which part of the head each fine point belongs to
def fills():
    face_c = (PUPIL + MOUTH_M) / 2 + np.array([0.0, 0.0, 0.0])
    r = np.linalg.norm(HP - face_c, axis=1)
    front = np.clip(HN @ GAZE, 0, 1)
    face = 0.08 + 3.0 * np.exp(-0.5 * (r / 0.16) ** 2) * (0.3 + front)
    rm = np.linalg.norm(HP - MOUTH_M + np.array([0.0, 0.01, 0.0]), axis=1)
    face += 6.0 * np.exp(-0.5 * (rm / 0.05) ** 2) * front    # the mouth
    re = np.linalg.norm(EP - PUPIL, axis=1)
    eye = (0.12 + np.exp(-0.5 * (re / 0.035) ** 2)) * smooth((0.2 - re) / 0.07)
    d = EP - BALL
    along = d @ GAZE
    r = np.linalg.norm(d - np.outer(along, GAZE), axis=1)
    iris = 0.01 + np.exp(-0.5 * (r / 0.011) ** 2) * (along > 0) * (re < 0.03)
    return face, eye, iris


# close on the eye: a much finer patch of points of its own
EP, EN = model.patch(HEAD, PUPIL, 0.2, 2_000_000, seed=7)
FACE_FILL, EYE_FILL, IRIS_FILL = fills()
FACE_RUN, EYE_RUN, IRIS_RUN = (np.cumsum(f)
                               for f in (FACE_FILL, EYE_FILL, IRIS_FILL))


def from_fill(a, run, fill, even=0.25):
    """Points drawn by a fill; where it crowds them, each grain is a little
    dimmer (even = 0: no dimming)."""
    k = np.minimum(np.searchsorted(run, a * run[-1]), len(run) - 1)
    crowd = fill[k] / (run[-1] / len(run))
    return k, np.minimum(crowd ** -even, 2.2)


# ── 0-16 s: the block, struck on every eighth note ──
PAD = 0.07
B_LO = np.array([LO[0] - PAD, 0.0, LO[2] - PAD])
B_HI = np.array([HI[0] + PAD, HI[1] + 0.12, HI[2] + PAD])
AXIS = (B_LO + B_HI) / 2


def around(s):
    """A point on the block's outline (seen from above), s metres along it."""
    wx, wz = (B_HI - B_LO)[[0, 2]]
    s = s % (2 * (wx + wz))
    legs = [(wx, (1, 0), (0, -1)), (wz, (0, 1), (1, 0)),
            (wx, (-1, 0), (0, 1)), (wz, (0, -1), (-1, 0))]
    x, z = np.full(len(s), B_LO[0]), np.full(len(s), B_LO[2])
    n = np.zeros((len(s), 3))
    start = np.zeros(2)
    for size, step, face in legs:
        m = (s >= 0) & (s < size)
        x[m] = B_LO[0] + start[0] + step[0] * s[m]
        z[m] = B_LO[2] + start[1] + step[1] * s[m]
        n[m] = [face[0], 0, face[1]]
        start = start + np.array(step) * size
        s = np.where(s >= 0, s - size, s)
    return x, z, n


def to_block(P, jitter):
    """Each point of the figure, pushed out to the block's side at the same
    height (spread a little along it, so the stone looks even)."""
    d = P[:, [0, 2]] - AXIS[[0, 2]]
    half = (B_HI - B_LO)[[0, 2]] / 2
    k = 1 / np.max(np.abs(d) / half + 1e-9, axis=1)
    e = d * k[:, None] + half                   # on the outline, from the corner
    wx, wz = 2 * half
    s = np.select([e[:, 1] < 1e-6, e[:, 0] > wx - 1e-6, e[:, 1] > wz - 1e-6],
                  [e[:, 0], wx + e[:, 1], wx + wz + (wx - e[:, 0])],
                  2 * wx + wz + (wz - e[:, 1]))
    x, z, n = around(s + 0.5 * (jitter - 0.5))
    B = np.c_[x, P[:, 1], z]
    top = P[:, 1] > HI[1] - 0.12
    B[top, 1] = B_HI[1]
    j = jitter[top]                             # the top face: an even scatter
    B[top, 0] = B_LO[0] + rnd(j, 13) * (B_HI[0] - B_LO[0])
    B[top, 2] = B_LO[2] + rnd(j, 19) * (B_HI[2] - B_LO[2])
    n[top] = [0, 1, 0]
    return B, n


def block_face(a, b, c):                # an even spread over the block's skin
    size = B_HI - B_LO
    sides = [(0, B_LO[0], -1), (0, B_HI[0], 1), (2, B_LO[2], -1), (2, B_HI[2], 1),
             (1, B_HI[1], 1)]
    areas = np.array([size[1] * size[2]] * 2 + [size[0] * size[1]] * 2
                     + [size[0] * size[2]])
    f = np.minimum(np.searchsorted(np.cumsum(areas) / areas.sum(), a), 4)
    P = B_LO + np.c_[b, c, rnd(b + 7.31 * c, 3)] * size
    n = np.zeros((len(a), 3))
    for i, (ax, at, sign) in enumerate(sides):
        m = f == i
        P[m, ax] = at
        n[m, ax] = sign
    return P, n


def even_spread(n, seed=7):
    """n points of the figure, spaced evenly over its skin: one from each
    little cube the skin passes through (no clumps, no gaps)."""
    store = Path(__file__).parent / "cikti" / f"david_even_{n}.npy"
    if store.exists():
        return np.load(store)
    order = np.random.default_rng(seed).permutation(len(SP))
    lo, hi = 0.001, 0.1
    for _ in range(30):                 # the cube size that gives just enough
        size = (lo * hi) ** 0.5
        cell = np.floor(SP[order] / size).astype(np.int64)
        _, first = np.unique(cell, axis=0, return_index=True)
        lo, hi = (size, hi) if len(first) >= n else (lo, size)
        if len(first) >= n and len(first) < n * 1.02:
            break
    pick = order[first]
    pick = np.random.default_rng(seed + 1).permutation(pick)[:n]
    np.save(store, pick)
    return pick


EVEN = even_spread(N)


def grain(u):                           # each grain's own point on the figure
    rank = np.empty(len(u), int)
    rank[np.argsort(u)] = np.arange(len(u))
    return EVEN[rank * len(EVEN) // len(u)]


def strike_time(P):
    """The block is freed from the top down, a patch at each blow."""
    wave = (np.sin(7.1 * P[:, 0] + 3.3 * P[:, 1])
            + np.sin(5.3 * P[:, 2] - 6.1 * P[:, 1] + 1)
            + np.sin(4.7 * P[:, 0] + 8.2 * P[:, 2] + 2)) / 3
    key = 0.84 * (B_HI[1] - P[:, 1]) / B_HI[1] + 0.16 * (wave + 1) / 2
    return STRIKES[np.clip((key * len(STRIKES)).astype(int), 0, len(STRIKES) - 1)]


CHIPS = 0.5                             # this share of grains flies off as chips


def stone(u, v, w, T):
    k = grain(u)
    P, n = SP[k].copy(), SN[k].copy()
    B, bn = to_block(P, rnd(w, 37))
    chip = w < CHIPS
    if chip.any():
        B[chip], bn[chip] = block_face(rnd(u[chip], 3), rnd(v[chip], 5),
                                       rnd(w[chip], 11))
    B = B + bn * (0.012 * (rnd(v, 29) - 0.5))[:, None]   # a rough-hewn face
    hit = strike_time(np.where(chip[:, None], B, P))
    dt = T - hit
    go = smooth(dt / 0.35)[:, None]
    Q = B * (1 - go) + P * go + bn * (0.06 * np.sin(PI * go))
    m = unit(bn * (1 - go) + n * go)
    # still in the block: the chips carry the stone's face, the figure's own
    # grains wait there dimly; each blow flashes fresh marble
    p = (1.6 + 0.4 * rnd(v, 31)) * np.where(chip, 2.4, 0.5 + 0.5 * go[:, 0])
    p = p + 2.5 * np.exp(-np.clip(dt, 0, 9) / 0.15) * (dt > 0)
    cover = np.ones(len(u))
    # chips: thrown out, falling, fading; later they settle on the figure
    c = chip & (dt > 0)
    if c.any():
        tau = dt[c]
        kick = bn[c] * (0.6 + 1.4 * rnd(u[c], 41))[:, None] + np.c_[
            rnd(v[c], 43) - 0.5, 0.7 + rnd(w[c], 47), rnd(u[c], 53) - 0.5] * 0.9
        fly = B[c] + kick * tau[:, None] + np.c_[0 * tau, -4.5 * tau ** 2, 0 * tau]
        fly[:, 1] = np.maximum(fly[:, 1], 0.0)
        back = ease(T, 14.4, 15.9)
        settle = smooth((rnd(w[c], 59) * 1.2 + back * 2.2 - 1.2))
        Q[c] = fly * (1 - settle[:, None]) + P[c] * settle[:, None]
        m[c] = n[c] * settle[:, None] + bn[c] * (1 - settle[:, None])
        fade = np.exp(-tau / 0.9)
        p[c] = (1.8 * fade + 0.1) * (1 - settle) * handover(settle, 0.5, 0.5) + \
            (1.6 + 0.4 * rnd(v[c], 31)) * settle ** 2
        cover[c] = settle > 0.9
    return out(Q, p, m, cover)


def block(u, v, w, t):                  # a block of marble gathers out of the dust
    return stone(u, v, w, t)


def carve(u, v, w, t):                  # 32 blows, top to bottom
    return stone(u, v, w, t + 3.2)


# ── 16-25.6 s: the figure, free; the camera walks around him ──
def figure(u, v, w):
    k = grain(u)
    return SP[k], SN[k], 1.6 + 0.4 * rnd(v, 31)


def turn(u, v, w, t):
    P, n, p = figure(u, v, w)
    return out(P, p, n)


# ── 25.6-35.2 s: down to his feet, then up to his face ──
BAND = 1.9                              # height of the band the grains crowd into
STAY = 0.22                             # this share stays spread over the figure


def aim_height(T):
    return 0.55 + 3.5 * ease(T, 27.2, 35.0) ** 1.1


def crowd_band(u, v, w, T):
    """Grains crowd into a band around the camera's height. Each grain keeps
    its spot while the band slides over it; leaving at one edge it reappears
    at the other, faded out on the way."""
    yc = np.clip(aim_height(T), BAND / 2, HI[1] - BAND / 2 + 0.25)
    phase = rnd(u, 13)
    lap = np.ceil((yc - BAND / 2) / BAND - phase)
    y = BAND * (lap + phase)
    lo = np.searchsorted(SY, y)
    hi = np.maximum(np.searchsorted(SY, y + 0.002), lo + 1)
    k = np.minimum(lo + ((rnd(v, 19) + 0.618 * lap) % 1 * (hi - lo)).astype(int),
                   len(SY) - 1)
    edge = smooth((BAND / 2 - np.abs(y - yc)) / 0.3) * (y > 0) * (y < HI[1])
    wide = np.clip((hi - lo) / 1090.0, 0.4, 3.0) ** 0.5
    return k, edge * wide


def climb(u, v, w, t):
    T = t + 25.6
    P, n, p = figure(u, v, w)
    go = rnd(w, 61) * 1.4 + 26.0 > T            # each grain moves at its own time
    band = (w >= STAY) & ~go
    if band.any():
        k, light = crowd_band(u[band], v[band], w[band], T)
        P, n, p = P.copy(), n.copy(), p.copy()
        P[band], n[band] = SP[k], SN[k]
        p[band] = (2.4 + 0.6 * rnd(v[band], 31)) * light
    mark = rnd(w, 61) * 1.4 + 26.0
    p = p * np.where(w >= STAY, handover(T, mark, 0.12), 1.0)
    if T > 34.2:                                # grain by grain onto the face
        fp, fn, fb = face_grains(u, v, w, T)
        m = (w >= STAY) & (T > face_mark(w))
        P, n, p = P.copy(), n.copy(), p.copy()
        P[m], n[m], p[m] = fp[m], fn[m], fb[m]
    return out(P, p, n)


# ── 35.2-41 s: the face. He smiles, then winks ──
def smile_amount(T):
    return ease(T, SMILE, SMILE + 1.6)


def wink_amount(T):                     # the lid: down fast, a beat shut, up
    return ease(T, PING - 0.25, PING) - ease(T, PING + 0.25, PING + 0.85)


def smile(P, T):
    """The corners of the mouth lift and draw back; the cheeks rise."""
    k = smile_amount(T)
    if k <= 0:
        return P
    P = P.copy()
    for c in (MOUTH_R, MOUTH_L):
        side = unit((c - MOUTH_M) * [1, 0, 1])
        f = np.exp(-0.5 * (np.linalg.norm(P - c, axis=1) / 0.028) ** 2)[:, None]
        P += f * k * (np.array([0, 0.019, 0]) + side * 0.008 - GAZE * 0.006)
        cheek = c + np.array([0, 0.045, 0]) + side * 0.012
        f = np.exp(-0.5 * (np.linalg.norm(P - cheek, axis=1) / 0.04) ** 2)[:, None]
        P += f * k * (np.array([0, 0.011, 0]) + GAZE * 0.005)
    return P


def wink(P, n, p, T):
    """The upper lid slides down over the eye, the lower lid rises to meet
    it. What the lids cover (the ball, the carved iris and pupil) becomes
    lid: laid on a shell just over the ball, lit like skin, with a bright
    seam where the lids meet."""
    a = wink_amount(T)
    if a <= 0:
        return P, n, p
    s, h = flat(P)
    up, low = rim(s, RIM_UP), rim(s, RIM_LOW)
    gap = np.maximum(up - low, 0)
    top = up - 0.78 * a * gap               # where the lids now reach
    bottom = low + 0.22 * a * gap
    near = np.linalg.norm(P - BALL, axis=1) < BALL_R + 0.012
    span = (s > RIM_UP[0][0] - 0.002) & (s < RIM_UP[0][-1] + 0.002) & near
    opening = span & (h < up + 0.0015) & (h > low - 0.0015)
    under = opening & ((h > top) | (h < bottom))
    P, n, p = P.copy(), n.copy(), p.copy()
    # each covered grain moves to an even spot on the lid (the walls of the
    # carved pupil would otherwise draw their outline on it)
    k = np.flatnonzero(under)
    ds = 0.008 * (rnd(P[k, 0] * 997, 1) - 0.5)
    dh = 0.008 * (rnd(P[k, 1] * 991, 1) - 0.5)
    sk, hk = s[k] + ds, np.clip(h[k] + dh, low[k], up[k])
    f = np.clip((hk - low[k]) / (gap[k] + 1e-6), 0, 1)
    shell = BALL_R + 0.0045 * np.sin(PI * f) ** 0.6
    c = PUPIL + np.outer(sk, ACROSS) + np.outer(hk, UP) - BALL
    co = c @ OUT                            # the spot on the shell seen at (s, h)
    z = -co + np.sqrt(np.maximum(co ** 2 - (c * c).sum(1) + shell ** 2, 0))
    r = unit(c + np.outer(z, OUT))
    P[under] = BALL + r * shell[:, None]
    n[under] = unit(r + UP * (0.5 - f)[:, None] * 0.6)
    # the lower lid and the cheek under it rise a little
    cheek = span & ~opening & (h < low) & (h > low - 0.015)
    rise = 0.22 * a * gap[cheek] * (1 - (low[cheek] - h[cheek]) / 0.015)
    P[cheek] += UP * rise[:, None]
    # the moving edge of the lid catches the light; shut, it is a dark crease
    hn = h.copy()
    hn[k] = hk
    seam = under & (np.abs(hn - top) < 0.0024)
    p[seam] *= 1.8 - 1.6 * a
    edge = under & (hn - top > 0.0024) & (hn - top < 0.005)
    p[edge] *= 1 + 0.5 * a                       # the lid's rim just above
    return P, n, p


def mouth_line(P):
    """The parting of the lips, drawn dark, the lips a little lighter: the
    mouth reads from afar, and so does its smile."""
    d = np.full(len(P), 9.0)
    for a, b in ((MOUTH_R, MOUTH_M), (MOUTH_M, MOUTH_L)):
        ab = b - a
        k = np.clip((P - a) @ ab / (ab @ ab), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - a - np.outer(k, ab), axis=1))
    return (1 - 0.75 * np.exp(-0.5 * (d / 0.0025) ** 2)
            + 0.3 * np.exp(-0.5 * (d / 0.01) ** 2))


def head_points(u, v, w, T, eye_mix, iris_mix=0.0):
    """Grains on the fine head: around the face, later crowding into the eye,
    last into the iris."""
    a = rnd(u, 23)
    k, dim = from_fill(a, FACE_RUN, FACE_FILL)
    P, n = HP[k], HN[k]
    pick = rnd(v, 67)
    if eye_mix > 0:
        to_eye = pick < eye_mix * 0.92
        ke, de = from_fill(a[to_eye], EYE_RUN, EYE_FILL, 0.3)
        if iris_mix > 0:
            to_iris = pick[to_eye] < iris_mix * 0.55
            ki, di = from_fill(a[to_eye][to_iris], IRIS_RUN, IRIS_FILL, 0.7)
            ke[to_iris], de[to_iris] = ki, di
        P, n = P.copy(), n.copy()
        P[to_eye], n[to_eye], dim[to_eye] = EP[ke], EN[ke], de
    p = (1.6 + 0.4 * rnd(v, 31)) * dim * mouth_line(P)
    P, n = smile(P, T), n.copy()
    return wink(P, n, p, T)


def face_mark(w):                       # when each grain goes to the face
    return 34.2 + 1.2 * rnd(w, 71)


def face_grains(u, v, w, T):
    P, n, p = figure(u, v, w)
    P, n, p = P.copy(), n.copy(), p.copy()
    mark = face_mark(w)
    eye_mix = ease(T, 37.4, 39.2)
    iris_mix = ease(T, 40.9, 41.8)
    on_head = w >= STAY
    if (T > mark).any():
        hp, hn, hb = head_points(u, v, w, T, eye_mix, iris_mix)
        m = on_head & (T > mark)
        P[m], n[m], p[m] = hp[m], hn[m], hb[m]
    # grains left on the body move below the neck
    body = ~on_head
    k = np.minimum((rnd(u[body], 17) * BODY_END).astype(int), BODY_END - 1)
    P[body], n[body] = SP[k], SN[k]
    p = p * np.where(on_head, handover(T, mark, 0.15), 1.0)
    return P, n, p


def gaze(u, v, w, t):
    P, n, p = face_grains(u, v, w, t + 35.2)
    return out(P, p, n)


# ── 41 s: through the iris ──
def iris(u, v, w, t):
    T = t + 41.0
    P, n, p = face_grains(u, v, w, T)
    # a ring of light along the carved edge of the iris: the camera falls
    # into it and through the pupil
    k = ease(T, 41.0, 41.8)
    ring = rnd(w, 103) < 0.08 * k
    a = 2 * PI * rnd(u[ring], 107)
    e1 = unit(np.cross(GAZE, [0, 1.0, 0]))
    e2 = np.cross(GAZE, e1)
    r = 0.0105 + 0.0006 * (rnd(v[ring], 109) - 0.5)
    tilt = np.arcsin(r / BALL_R)
    round_ = np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2
    q = np.cos(tilt)[:, None] * GAZE + np.sin(tilt)[:, None] * round_
    P[ring], n[ring] = BALL + q * BALL_R, q
    p[ring] = 1.5 + 0.9 * rnd(v[ring], 113)
    # past the pupil, the stone lets go of its light
    p = p * (1 - ease(T, 42.45, 43.1))
    return out(P, p, n)


ECHOES = np.array(EV["events"]["echoes"])        # the ping's repeats
ECHO_FALL = EV["events"]["echo_fall"]


def echo(u, v, w, t):
    """Behind the pupil, dark; each repeat of the ping a ring of light that
    spreads and fades, the next one fainter."""
    T = t + 42.5
    yaw, pitch, d, aim = camera(44.0)
    ahead = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                      np.cos(yaw) * np.cos(pitch)])
    side = unit(np.cross(ahead, [0, 1.0, 0]))
    lift = np.cross(side, ahead)
    centre = np.asarray(aim) - ahead * d + ahead * 2.0
    k = np.minimum((rnd(u, 113) * len(ECHOES)).astype(int), len(ECHOES) - 1)
    age = T - ECHOES[k]
    loud = ECHO_FALL ** (k + 1)
    a = np.maximum(age, 0)
    r = 1.3 * (1 - np.exp(-a / 1.1)) + (0.004 + 0.025 * a) * gauss(v, 127)
    ang = 2 * PI * rnd(w, 131)
    depth = 0.03 * gauss(u, 137)
    ring = (centre + np.outer(r * np.cos(ang), side)
            + np.outer(r * np.sin(ang), lift)
            + np.outer(depth, ahead))
    p = (age > 0) * (0.3 + 2.2 * loud) * np.exp(-a / 1.4) * np.clip(a / 0.06, 0, 1)
    # the pupil's dark heart gives a small flash with every repeat
    core = rnd(v, 139) < 0.05
    blob = np.stack([gauss(x[core], m)
                     for x, m in ((u, 149), (v, 157), (w, 163))], 1)
    ring[core] = centre + 0.012 * blob
    p[core] = (age[core] > 0) * 2.5 * loud[core] * np.exp(-a[core] / 0.3)
    # and a little marble dust in the dark
    dust = rnd(u, 97) > 0.92
    z = 0.3 + 3.0 * rnd(w[dust], 89) - 0.05 * T
    ring[dust] = (centre - ahead * 2.0 + np.outer(z, ahead)
                  + np.outer((rnd(u[dust], 79) - 0.5) * 1.4 * z, side)
                  + np.outer((rnd(v[dust], 83) - 0.5) * 1.5 * z, lift))
    p[dust] = 0.3 + 0.6 * rnd(v[dust], 101) ** 2
    p = p * ease(T, 42.5, 43.0) * (1 - ease(T, 47.6, 48.7))
    return out(ring, p, np.zeros_like(ring), 0.0)


# ── the camera ──
def gaze_angles():
    yaw = np.arctan2(GAZE[0], -GAZE[2])
    pitch = np.arcsin(-GAZE[1])
    return yaw, pitch


EYE_YAW, EYE_PITCH = gaze_angles()
FACE_YAW = np.radians(68)       # the face turned to us; the eyes look further
FACE = (PUPIL + MOUTH_M) / 2 + np.array([-0.02, 0.03, 0.0])
SMILE_AT = 0.35 * PUPIL + 0.65 * MOUTH_M        # mouth and cheek in the frame
TURN_END = -1.25


def camera(T):
    """yaw, pitch (below zero looks down), distance, target point."""
    if T < 16.0:                            # the block, the blows
        return 0.45 - 0.07 * T, 0.08, 7.6 - 0.05 * T, (0.0, 2.3, 0.0)
    if T < 25.6:                            # once round him
        k = ease(T, 16.0, 25.6)
        yaw = (0.45 - 0.07 * 16.0) + (TURN_END - 2 * PI - (0.45 - 1.12)) * k
        return yaw, 0.08 + 0.04 * k, 6.8, (0.0, 2.3, 0.0)
    if T < 35.2:                            # down to the feet, up to the face
        down = ease(T, 25.6, 27.4)
        y = aim_height(T)
        aim = lerp((0.0, 2.3, 0.0), SPINE(y), down)
        aim = lerp(aim, FACE, ease(T, 33.0, 35.2))
        d = lerp(6.8, 1.7, down) - 0.45 * ease(T, 29.0, 35.2)
        pitch = lerp(0.12, -0.22, down) + 0.2 * ease(T, 28.0, 33.0)
        pitch = lerp(pitch, EYE_PITCH, ease(T, 32.5, 35.2))
        yaw = lerp(TURN_END, FACE_YAW, ease(T, 29.6, 35.0))
        return float(yaw), float(pitch), float(d), aim
    # the face, then the near eye, then through it
    d = (1.25 - 0.67 * ease(T, 35.2, 36.4) - 0.25 * ease(T, 37.3, 39.4)
         - 0.03 * ease(T, 39.6, 41.0) - 0.30 * ease(T, 41.0, 42.45) ** 1.5
         - 0.6 * ease(T, 42.45, 43.8))
    aim = lerp(FACE, SMILE_AT, ease(T, 35.2, 36.4))
    aim = lerp(aim, EYE, ease(T, 37.3, 39.4))
    yaw = lerp(FACE_YAW, (FACE_YAW + EYE_YAW) / 2, ease(T, 40.9, 42.4))
    return float(yaw), float(EYE_PITCH), float(d), aim


def light(T):
    """A key light that walks with the camera, high and to one side, so the
    stone keeps its shading from every side; on the face it settles where
    the face reads best."""
    yaw, pitch, d, aim = camera(T)
    ahead = np.array([-np.sin(yaw) * np.cos(pitch), np.sin(pitch),
                      np.cos(yaw) * np.cos(pitch)])
    side = unit(np.cross(ahead, [0, 1.0, 0]))
    up = np.cross(side, ahead)
    key = unit(-ahead * 0.7 + up * 0.6 + side * 0.45)
    return lerp(key, unit(np.array(LIGHT)), ease(T, 33.8, 35.4))


# shape-specific settings
for f in (block, carve, turn, climb, gaze, iris):
    f.solid = True
    f.shake = 0.0                               # still as stone: no shaking,
    f.pulse = 0.0                               # no beat
    f.ambient = 0.22                            # the shadow side still shows
    f.even = 0.85                               # even grains: no sparkle
gaze.ambient = iris.ambient = 0.3
for f in (carve, turn, climb, gaze, iris, echo):
    f.carry = True
climb.halo_scale = 0.25
gaze.halo_scale = iris.halo_scale = 0.03       # close on the face: no loose dust
gaze.even = iris.even = 0.8                     # smooth stone, no big specks
gaze.steady = iris.steady = 1.0
echo.halo_scale = 0.0
echo.shake = echo.pulse = 0.0                   # the rings keep still

# seconds: (shape, start, form time, transition)
TIMELINE = [
    (block, 0.0, 2.6, "flow"),          # gathers out of the dust
    (carve, 3.2, 0.001, "flow"),
    (turn, 16.0, 0.001, "flow"),
    (climb, 25.6, 0.001, "flow"),
    (gaze, 35.2, 0.001, "flow"),
    (iris, 41.0, 0.001, "flow"),
    (echo, 42.5, 0.001, "flow"),
]


def main():
    render(__file__, N, "david_music.wav", "david_beats.json", "david.mp4",
           TIMELINE, seed=7, shake=True, halo=0.0, sizes=False, mono=True,
           clean_morph=True, sharp=True, final_note=f"height {METRES} m",
           hud_color="white", fps=60, camera=camera, backface=BACKFACE,
           light=light, near=0.03, handle_color="white", tint=MARBLE, glow=0.3)


if __name__ == "__main__":
    main()
