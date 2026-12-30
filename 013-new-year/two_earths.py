"""Code of everything: two Earths meet.

Every picture is 225,000 particles. A grain sits on one of the two worlds, or
it has been thrown off: ejecta, cloud, glowing disc, and then two worlds again.

    T : seconds of video
    s : seconds of the story (0 = the crusts touch); the opening runs it backwards
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

from parcacik_film4 import render

N = 225_000
W, H = 1080, 1920
PI = np.pi
END, HIT = 16.5, 7.3                    # length; the moment of contact
SPARKS = 95_000                         # grains squeezed out along the contact line
MID = np.array([540.0, 897.0])
AXIS = np.array([230.0, -415.0, 0.0])   # from the blue world to the green one (y up)
AXIS /= np.linalg.norm(AXIS)
SIDE = np.array([-AXIS[1], AXIS[0], 0.0])
DEEP = np.array([0.0, 0.0, 1.0])        # towards us
LAMP = np.array([-0.55, 0.5, 0.62]) / np.linalg.norm([-0.55, 0.5, 0.62])

# ── coast outlines, typed in by hand: longitude, latitude ──
LAND = [
    [(-168, 66), (-156, 71), (-128, 70), (-95, 72), (-82, 68), (-94, 60), (-82, 54), (-78, 62),
     (-65, 59), (-56, 52), (-66, 45), (-70, 42), (-76, 35), (-81, 31), (-80, 25), (-84, 30),
     (-97, 28), (-97, 20), (-90, 21), (-87, 16), (-83, 10), (-78, 8), (-86, 12), (-95, 16),
     (-105, 20), (-112, 30), (-117, 33), (-124, 42), (-125, 50), (-135, 58), (-150, 60), (-162, 56)],
    [(-78, 8), (-72, 12), (-60, 9), (-50, 1), (-35, -6), (-39, -16), (-48, -27), (-57, -37),
     (-65, -43), (-69, -54), (-74, -50), (-72, -30), (-71, -18), (-81, -5)],
    [(-17, 15), (-16, 24), (-8, 33), (0, 36), (10, 37), (20, 31), (33, 31), (37, 21), (43, 12),
     (51, 12), (40, -3), (40, -16), (33, -26), (26, -34), (18, -34), (12, -18), (13, -6), (9, 4),
     (-5, 5), (-12, 8)],
    [(-9, 37), (-9, 43), (-1, 45), (-4, 48), (5, 52), (9, 57), (12, 54), (21, 55), (24, 59),
     (30, 60), (22, 61), (24, 66), (17, 60), (12, 56), (6, 59), (14, 67), (28, 71), (45, 67),
     (70, 72), (105, 77), (140, 72), (178, 68), (162, 60), (155, 52), (140, 54), (134, 43),
     (127, 36), (121, 39), (121, 30), (110, 20), (107, 11), (101, 13), (103, 2), (98, 10),
     (94, 17), (88, 21), (80, 14), (77, 8), (72, 20), (62, 25), (56, 26), (50, 30), (57, 24),
     (59, 21), (45, 13), (39, 21), (35, 30), (36, 36), (27, 37), (27, 41), (22, 37), (19, 42),
     (13, 46), (18, 40), (16, 38), (9, 44), (3, 42), (-2, 37)],
    [(114, -22), (122, -17), (131, -12), (137, -16), (142, -11), (146, -19), (153, -28),
     (149, -38), (140, -38), (131, -32), (115, -34)],
    [(-55, 60), (-44, 60), (-22, 70), (-20, 81), (-45, 83), (-68, 77), (-54, 70)],
    [(44, -25), (50, -15), (47, -25)], [(96, 5), (105, -6), (103, 0)],
    [(109, 1), (117, 6), (116, -4)], [(131, -1), (147, -6), (150, -10), (138, -8)],
    [(130, 32), (140, 36), (142, 44), (141, 36)], [(-6, 50), (1, 52), (-3, 58)],
    [(-24, 64), (-14, 65), (-22, 66)], [(172, -41), (178, -38), (168, -46)],
    [(-180, -90), (-180, -72), (-60, -74), (-60, -66), (-55, -75), (0, -70), (90, -66),
     (150, -68), (180, -74), (180, -90)],
]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease(t, a, b):
    return smooth((t - a) / (b - a))


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def fbm(p, seed, octaves=5):            # soft random hills in space
    out = 0
    for k in range(octaves):
        g = np.random.default_rng(seed + k).random((32, 32, 32))
        out = out + map_coordinates(g, (p * 2 ** k + 7 * k).T % 32, order=1, mode="grid-wrap") / 2 ** k
    return out / 2


def turn(a, b, c=0.0):
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    return (np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
            @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]))


def chart():
    img = Image.new("L", (2048, 1024))
    d = ImageDraw.Draw(img)
    for shore in LAND:
        d.polygon([((a + 180) / 360 * 2048, (90 - b) / 180 * 1024) for a, b in shore], fill=255)
    return gaussian_filter(np.asarray(img, float) / 255, 5)


POSE = [turn(-0.25, 0.35, -0.2), turn(1.55, 0.25, 0.35)]
SPIN = 0.05
SEA = np.array([(0.10, 0.38, 1.0), (0.03, 0.62, 0.38)], np.float32)
GROUND = np.array([(0.50, 0.78, 1.0), (0.50, 1.0, 0.66)], np.float32)


def globe(k):
    """Places for grains on world k: a fine even net, with everything that stays true of it."""
    m = 1_250_000
    i = np.arange(m) + 0.5
    y, a = 1 - 2 * i / m, i * PI * (1 + 5 ** 0.5)
    n = np.stack([np.sqrt(1 - y * y) * np.sin(a), y, np.sqrt(1 - y * y) * np.cos(a)], 1)
    n = n[(n @ POSE[k].T)[:, 2] > -0.42]          # the far side never turns to us
    q = unit(n + 0.05 * (np.stack([fbm(n * 9 + 5 * j, 40 + j) for j in range(3)], 1) - 0.5))
    lon, lat = np.arctan2(q[:, 0], q[:, 2]), np.arcsin(np.clip(q[:, 1], -1, 1))
    c = map_coordinates(chart(), [(0.5 - lat / PI) * 1023, (lon / (2 * PI) + 0.5) * 2048 % 2047], order=1)
    land = smooth((c - 0.42) / 0.16)
    cloud = smooth((fbm(n * [4, 9, 4], 90) - 0.55) / 0.17)
    colour = SEA[k] * (1 - land[:, None]) + GROUND[k] * land[:, None]
    colour = colour + (np.array([0.9, 0.97, 1]) - colour) * 0.6 * cloud[:, None]
    v = n @ POSE[k].T                   # the web of cracks
    wide = np.exp(-((fbm(v * 5 + 9 * k, 200) - 0.5) / 0.012) ** 2)
    fine = np.exp(-((fbm(v * 9, 300) - 0.5) / 0.012) ** 2)
    r = np.random.default_rng(20 + k)
    f = lambda x: np.asarray(x, np.float32)
    return dict(n=f(n), land=f(land), shore=f(0.95 * np.exp(-((c - 0.5) / 0.17) ** 2)), cloud=f(cloud),
                colour=f(colour), wide=f(wide), fine=f(fine), pick=f(r.random(len(n)) + 1e-4),
                glint=f(r.uniform(0.55, 1.1, len(n))), size=f(r.random(len(n))), late=f(r.random(len(n))))


# ── the story clock ──
GAP = PchipInterpolator(*np.array([
    (-5, 2.44), (-3, 2.36), (-1, 2.17), (0, 2.0), (0.4, 1.76), (1, 1.46), (1.7, 1.265), (2.6, 1.13),
    (3.6, 0.98), (5, 0.85), (6, 0.8)]).T)
ZOOM = PchipInterpolator(*np.array([
    (-5, 286), (-1, 318), (0, 336), (1, 370), (1.7, 375), (2.6, 362), (4.4, 282), (6.4, 330),
    (7.8, 292), (8.5, 290), (9.2, 352)]).T)


def story(T):
    if T < 1.5:                         # the opening: the collision, in slow motion
        return 1.45 + 0.30 * T
    if T < 2.7:                         # and time runs back
        k = (T - 1.5) / 1.2
        return 1.90 - 6.50 * float(smooth(k) * 0.75 + 0.25 * k)
    return T - HIT


def gap(s):
    return float(GAP(s)) if s < 6 else 2.44 - 0.44 * float(np.clip((s - 8.3) / 0.9, 0, 1)) ** 2.4


def spin(s):
    return SPIN * (s - 1.7) if s < 6 else SPIN * (s - 9.2 - 0.25)


_g = {}


def flat(X, R):                         # from space to the picture
    return MID[0] + R * X[:, 0], MID[1] - R * X[:, 1]


def view(k, s, sel=None):
    n = _g["globe"][k]["n"] if sel is None else _g["globe"][k]["n"][sel]
    a = spin(s)
    m = (POSE[k] @ turn(a, 0)).astype(np.float32)
    return n @ m.T


def hidden(X, g, skip=None):            # is a world in front of this point?
    out = np.zeros(len(X), bool)
    for k in (0, 1):
        if k == skip:
            continue
        c = AXIS * (g / 2 * (1 if k else -1))
        r2 = (X[:, 0] - c[0]) ** 2 + (X[:, 1] - c[1]) ** 2
        out |= (r2 < 1) & (X[:, 2] < np.sqrt(np.clip(1 - r2, 0, 1)))
    return out


def light_on(k, q, sel=None):           # sunlit ground, sea, coasts and the thin air at the rim
    w = _g["globe"][k]
    land, shore, cloud = (w[j] if sel is None else w[j][sel] for j in ("land", "shore", "cloud"))
    lit = np.clip(q @ LAMP.astype(np.float32), 0, 1)
    rim = (1 - np.clip(q[:, 2], 0, 1)) ** 3
    return (0.05 + 0.10 * lit + land * (0.075 + 0.56 * lit) + shore * (0.35 + lit) + 0.28 * cloud * lit
            + rim * (0.18 + 0.9 * lit))


def on_worlds(s, budget):
    """The grains still sitting on the two worlds: more of them wherever it is bright."""
    g, parts = gap(s), []
    seam = float(ease(s, -0.35, 0.7)) if s < 6 else 0.0
    web = float(0.55 * ease(s, -2.2, -0.1) + 0.45 * ease(s, -0.1, 0.8)) if s < 6 else 0.0
    reach = 1 + 0.9 * float(ease(s, 1.9, 3.6))
    for k in (0, 1):
        w, sgn = _g["globe"][k], 1 if k else -1
        q = view(k, s)
        X = q + (AXIS * (sgn * g / 2)).astype(np.float32)
        d = np.abs(X @ AXIS.astype(np.float32))        # distance from the contact plane
        ok = (q[:, 2] > 0) & (sgn * (X @ AXIS.astype(np.float32)) > -0.01)
        front = BREAK + SLOPE * d + 0.22 * w["late"]
        if s < 6:
            ok &= front > s
        ok = np.nonzero(ok)[0]
        ok = ok[~hidden(X[ok], g, skip=k)]
        q, X, d, front = q[ok], X[ok], d[ok], front[ok]
        I = light_on(k, q, ok)
        near = np.exp(-d / 0.253)
        crack = (w["wide"][ok] * np.exp(-d / (0.613 * reach)) + w["fine"][ok] * np.exp(-d / (0.347 * reach)))
        heat = np.clip(1.3 * seam * near ** 1.6 + 1.2 * web * crack, 0, 1.6)
        if 1.5 < s < 6:                 # the shock runs over the globe
            heat = np.maximum(heat, 1.25 * np.exp(-np.clip(front - s, 0, 9) / 0.13) * (s > BREAK - 0.4))
        h = np.stack([np.ones_like(heat), 0.28 + 0.55 * np.clip(heat - 0.35, 0, 1),
                      0.05 + 0.65 * np.clip(heat - 0.8, 0, 1)], 1)
        t = np.clip(1.6 * heat, 0, 1)[:, None]
        C = w["colour"][ok] * (1 - t) + h * t
        I = np.maximum(I * (1 - 0.5 * near * seam), heat)
        parts.append((X, I, C, w["pick"][ok], w["glint"][ok], w["size"][ok], np.full(len(ok), k), ok))
    X, I, C, pick, glint, size, k, ok = (np.concatenate(j) for j in zip(*parts))
    score = np.where(I > 0.0055, I, 0) ** 0.85 / pick
    if budget < len(score):
        sel = np.argpartition(-score, budget)[:budget]
        X, I, C, glint, size, k, ok = (j[sel] for j in (X, I, C, glint, size, k, ok))
    return X, C * (np.clip(0.30 + 0.85 * I, 0, 1.25) * glint)[:, None], size, k, ok


BREAK, SLOPE = 2.45, 1.05               # when the shock starts, and how slowly it runs


def fates():                            # what happens to every grain once it is loose
    r = np.random.default_rng(12)
    _g["globe"] = [globe(0), globe(1)]
    m = N - SPARKS
    # sparks: pressed out sideways along the ring where the worlds touch
    born = np.where(r.random(SPARKS) < 0.20, 0.10 * r.random(SPARKS), 0.05 + 2.6 * r.random(SPARKS))
    burst = born < 0.10
    th = np.where(r.random(SPARKS) < 0.5, np.floor(r.random(SPARKS) * 46) / 46 * 2 * PI
                  + 0.05 * r.normal(size=SPARKS), 2 * PI * r.random(SPARKS))
    out = np.cos(th)[:, None] * SIDE + np.sin(th)[:, None] * (DEEP * 0.92 + AXIS * 0.40)
    rim = np.sqrt(np.clip(1 - (GAP(born) / 2) ** 2, 0.0, 1))
    v = np.where(burst, 0.5 + 2.6 * r.random(SPARKS) ** 1.3, 0.05 + r.exponential(0.40, SPARKS))
    p1 = out * rim[:, None]
    v1 = out * v[:, None] + AXIS * (r.normal(size=SPARKS) * (0.02 + 0.20 * v))[:, None]
    # shards: the globes themselves, let go as the shock passes
    q = unit(r.normal(size=(m, 3)))
    k = np.where(np.arange(m) % 2, 1.0, -1.0)
    for _ in range(12):                 # none inside the other world
        bad = (q @ AXIS) * k < -0.55
        q[bad] = unit(r.normal(size=(int(bad.sum()), 3)))
    d0 = np.abs(q @ AXIS * k + 0.55)
    b2 = BREAK + SLOPE * d0 + 0.22 * r.random(m)
    p2 = q + AXIS * (k * GAP(b2) / 2)[:, None]
    v2 = unit(p2) * (0.30 + 1.7 * r.random(m) ** 2.0)[:, None] + 0.24 * r.normal(size=(m, 3))
    # and the melt of the two cores, which wells up through the opening seam
    c = r.random(m) < 0.26
    n, a, d = int(c.sum()), 2 * PI * r.random(m)[c], np.sqrt(r.random(m)[c])
    b2[c] = BREAK - 0.15 + 0.9 * r.random(n)
    p2[c] = (np.cos(a) * d)[:, None] * SIDE * 0.85 + (np.sin(a) * d)[:, None] * DEEP * 0.85
    p2[c] += AXIS * (0.07 * r.normal(size=n))[:, None]
    v2[c] = 0.16 * unit(p2[c]) + 0.30 * r.normal(size=(n, 3))
    born = np.concatenate([born, b2])
    o = np.argsort(born)
    _g["born"], _g["p"], _g["v"] = born[o], np.concatenate([p1, p2])[o], np.concatenate([v1, v2])[o]
    _g["spark"] = (np.arange(N) < SPARKS)[o]
    _g["r"] = r.random((N, 6)).astype(np.float32)
    _g["ring"], _g["angle"] = 0.36 + 1.12 * _g["r"][:, 3] ** 0.62, 2 * PI * _g["r"][:, 4]
    _g["thin"] = 0.03 * r.normal(size=N)
    # where each grain lands when the new worlds are made: exactly the places of the last act
    _, c, size, k, ok = on_worlds(8.4, N)
    mix = r.permutation(N)
    _g["to"], _g["to_k"], _g["to_c"], _g["to_size"] = ok[mix], k[mix], c[mix], size[mix]


LEAN = turn(0.0, 0.42, -0.38)


def disc(s):
    r = _g["ring"]
    a = _g["angle"] + 1.5 / r ** 1.3 * (s - 5)
    wave = 1 + 0.05 * np.sin(2 * a - 5 * np.log(r))
    return np.stack([r * wave * np.cos(a), _g["thin"] * (0.5 + r), r * wave * np.sin(a)], 1) @ LEAN.T


def loose(s):
    m = int(np.searchsorted(_g["born"], s))
    if m == 0:
        return None
    r, spark = _g["r"][:m], _g["spark"][:m]
    age = s - _g["born"][:m]
    fly = _g["v"][:m] * (1.5 * (1 - np.exp(-age / 1.5)))[:, None]
    X = _g["p"][:m] + fly
    f = np.exp(-np.linalg.norm(fly, axis=1) / 0.60) * np.where(spark, 1, np.exp(-age / 1.3))
    f = f * np.exp(-np.clip(s - 3.4, 0, 9) / 2.2)
    C = np.stack([np.ones(m), 0.22 + 0.60 * f, 0.04 + 0.50 * f ** 3], 1) * (0.50 + 0.95 * f)[:, None]
    size = r[:, 5] * 0.72
    show = np.ones(m, bool)
    if s < 4.6:
        show = np.where(spark, ~hidden(X, gap(s)) | (s > 3.0 + 1.0 * r[:, 0]), X[:, 2] > -0.25 - 2 * age)
    if s > 4.4:                         # the cloud falls back and spins into a disc
        k = ease(s, 4.4 + 0.7 * r[:, 1], 5.9 + 0.5 * r[:, 1])[:, None]
        h = np.clip(1.25 - 0.62 * _g["ring"][:m], 0.05, 1)
        E = np.stack([np.ones(m), 0.22 + 0.58 * h, 0.04 + 0.45 * h ** 2.5], 1) * (0.30 + 0.75 * h)[:, None]
        X, C = X + (disc(s)[:m] - X) * k, C * (1 - k) + E * k
    if s > 6.3:                         # and the disc gathers into two worlds
        late = 0.35 * _g["to_k"] + 0.75 * r[:, 0]
        k = ease(s, 6.3 + late, 7.25 + late)
        Y = np.empty((N, 3), np.float32)
        for j in (0, 1):
            on = _g["to_k"] == j
            Y[on] = view(j, s, _g["to"][on]) + AXIS * (gap(s) / 2 * (1 if j else -1))
        X = X + (Y - X) * k[:, None]
        c = ease(k, 0.55, 1.0)[:, None]
        C, size = C * (1 - c) + _g["to_c"] * c, np.where(k > 0.8, _g["to_size"], size)
    return X[show], C[show], size[show]


# ── drawing ──
def splat(img, x, y, c, size):
    ix, iy = x.astype(np.int64), y.astype(np.int64)
    ok = (ix >= 1) & (ix < W - 1) & (iy >= 1) & (iy < H - 1)
    ix, iy, c, size = ix[ok], iy[ok], c[ok].astype(np.float32), size[ok]
    b, big = size < 0.30, size < 0.035
    at, val = [iy * W + ix], [c]
    for dx, dy, m in ((1, 0, 0.75), (0, 1, 0.75), (1, 1, 0.55)):
        at.append((iy[b] + dy) * W + ix[b] + dx)
        val.append(c[b] * m)
    for dx, dy in ((-1, 0), (0, -1), (1, -1), (-1, 1)):
        at.append((iy[big] + dy) * W + ix[big] + dx)
        val.append(c[big] * 0.8)
    at, val = np.concatenate(at), np.concatenate(val)
    for j in range(3):
        np.maximum.at(img[..., j].reshape(-1), at, val[:, j])


def glow(img):
    out = 0.5 * gaussian_filter(img, (3, 3, 0), truncate=3)
    small = img.reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3))
    soft = 0.5 * gaussian_filter(small, (3.5, 3.5, 0)) + 0.45 * gaussian_filter(small, (11.2, 11.2, 0))
    return out + zoom(soft, (4, 4, 1), order=1, grid_mode=True, mode="nearest")


def stars():
    r = np.random.default_rng(7)
    c = np.array([0.45, 0.65, 1.0]) * r.random(2600)[:, None] ** 3 * 0.8
    img = np.zeros((H, W, 3), np.float32)
    splat(img, r.random(2600) * W, r.random(2600) * H, c, r.random(2600))
    return img


def frame(T):                           # one picture, without the data row
    if not _g:
        fates()
        _g["stars"], _g["title"] = stars(), _title()
    s, after = story(T), T - HIT
    R = float(ZOOM(s))
    img = _g["stars"].copy()
    jolt = 15 * np.exp(-after / 0.40) if after >= 0 else 0.0
    jolt += 9 * np.exp(-abs(after - BREAK) / 0.35) * (after > 0) + 7 * np.exp(-T / 0.35)
    jx, jy = jolt * np.sin(2 * PI * 11.3 * T + 1), jolt * np.sin(2 * PI * 13.7 * T)
    free = loose(s) if s < 8.4 else None
    count = 0 if s >= 8.4 else int(np.searchsorted(_g["born"], s))
    if N - count > 0:
        X, C, size, _, _ = on_worlds(s, N - count)
        x, y = flat(X, R)
        splat(img, x + jx, y + jy, C, size)
    if free is not None:
        x, y = flat(free[0], R)
        splat(img, x + jx, y + jy, free[1], free[2])
    # the flash of the first touch, of the break-up, and of the cut back to the start
    f = 1.0 * np.exp(-after / 0.13) * (after >= 0) + 0.8 * np.exp(-T / 0.12)
    f += 0.35 * np.exp(-((after - BREAK) / 0.15) ** 2) + float(np.clip((T - END + 0.12) / 0.12, 0, 1)) ** 2
    out = img + glow(img) * (0.6 + 1.5 * f)
    if f > 0.01:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dx, dy = xx - MID[0], MID[1] - yy
        a, b = (dx * AXIS[0] + dy * AXIS[1]) / 150, (dx * SIDE[0] + dy * SIDE[1]) / 420
        out += (f * 1.5 * np.exp(-np.sqrt(a * a + b * b) * 1.6))[..., None] * np.array([1.0, 0.72, 0.35], np.float32)
    out = np.clip(1.15 * (1 - np.exp(-1.5 * np.clip(out, 0, None))), 0, 1)
    _g["airborne"] = count
    return title((out * 255).astype(np.uint8), T)


def _title():
    f = ImageFont.truetype("bahnschrift.ttf", 170)
    f.set_variation_by_axes([700, 75])
    img = Image.new("L", (W, 420))
    ImageDraw.Draw(img).text((540, 205), "DOOMSDAY", font=f, fill=255, anchor="mm")
    face = np.asarray(img, np.float32)
    r = np.random.default_rng(5)
    y, x = np.nonzero(face > 128)
    k = r.choice(len(x), 26_000)
    push = np.stack([(x[k] - 540) * 1.1, (y[k] - 420) * 0.9], 1) + r.normal(size=(len(k), 2)) * 170
    return face, gaussian_filter(face, 14) * 0.55, x[k], y[k], push, r.random(len(k))


def title(out, T):                      # the impact blows the word to dust
    face, halo, x, y, push, r = _g["title"]
    y0 = np.arange(1455, 1600)          # a dim strip, so the data row stays readable
    dim = 1 - 0.60 * smooth((y0 - 1455) / 35) * smooth((1600 - y0) / 35)
    out[1455:1600] = (out[1455:1600] * dim[:, None, None]).astype(np.uint8)
    k = 1.0 if T < HIT else float(ease(T, 15.5, 16.0))
    if k > 0:
        top = out[:420].astype(np.float32)
        a = (face / 255 * k)[..., None]
        out[:420] = np.clip((top + (halo * k)[..., None]) * (1 - a) + 255 * a, 0, 255).astype(np.uint8)
    dt = T - HIT
    if 0 <= dt < 1.6:
        go = 1.5 * (1 - np.exp(-dt / 0.6))
        px, py = (x + push[:, 0] * go).astype(int), (y + push[:, 1] * go + 60 * dt ** 2).astype(int)
        b = np.clip(1 - dt / (0.5 + 1.1 * r), 0, 1)[:, None] * [255, 225 - 60 * dt, 190 - 100 * dt]
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            m = (px >= 0) & (px < W - 1) & (py >= 0) & (py < 1500)
            np.maximum.at(out, (py[m] + dy, px[m] + dx), b[m].astype(np.uint8))
    return out


def counter(T):                         # seconds left; then the speed they met at
    if T >= HIT:
        return "impact 11.2 km/s"
    left = int(np.ceil(max(-story(T), 0) - 1e-6))
    return f"impact in 00:{left:02d}"


def airborne(T):                        # grains that belong to no world right now
    return _g.get("airborne", 0)


def two_earths(u, v, w, t):             # the engine only writes the data row; frame() draws
    return u, v, w, u


def main():
    render(__file__, N, "two_earths_music.wav", "two_earths_beats.json", "two_earths.mp4",
           [(two_earths, 0.0, 0.001, "flow")], seed=7, halo=0.0, sizes=True, mono=True,
           clean_morph=True, sharp=True, final_note=counter, hud_color="blue_white", fps=60, fullscreen=True)


if __name__ == "__main__":
    main()
