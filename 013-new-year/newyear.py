"""Code of everything: one lap around the Sun.

The old year is made of sparks. While the Earth runs its lap they fall, one by
one, onto the day they belong to. At midnight the lap is closed, the whole orbit
catches fire, and the same sparks rise as the new year.

Every planet keeps its true pace: while the Earth goes round once, Mercury does it
four times. Sizes and distances are squeezed so that all eight fit in the picture.

    T : seconds of video;  space: the Sun at the centre, y up, orbits in the x-z plane
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates, zoom

from parcacik_film4 import render
from two_earths import chart, fbm

W, H = 1080, 1920
PI = np.pi
END, MIDNIGHT = 15.0, 7.2             # length; the moment the lap is closed
F = 1480.0                              # focal length in pixels
RING = 0.78                             # the size of the Earth's orbit in this model
TEXT_Y = 350
#        orbit  radius  years   where it stands at midnight (x, z)
PLANETS = dict(
    mercury=(0.36, 0.026, 0.241, (0.5, -0.4)), venus=(0.54, 0.046, 0.615, (-1.0, 0.25)),
    earth=(RING, 0.066, 1.0, (0.0, 1.0)), mars=(1.0, 0.038, 1.881, (0.66, 0.75)),
    jupiter=(1.35, 0.150, 11.86, (-0.76, -0.68)), saturn=(1.66, 0.110, 29.46, (0.52, -0.80)),
    uranus=(1.90, 0.070, 84.0, (0.12, -1.0)), neptune=(2.08, 0.064, 164.8, (-0.40, -0.90)))
LAP = PchipInterpolator(*np.array([(-1, -0.012), (0, 0.0), (1.1, 0.02), (2.3, 0.14), (5.3, 0.86), (6.5, 0.978),
                                   (MIDNIGHT, 1.0), (9, 1.012), (16, 1.05)]).T)
_q = np.linspace(0, MIDNIGHT, 2000)
WHEN = lambda q: np.interp(q, LAP(_q), _q)      # the moment the Earth reaches a point of its lap
ICE = np.array([0.30, 0.62, 1.00], np.float32)
PALE = np.array([0.72, 0.88, 1.00], np.float32)
GOLD = np.array([1.00, 0.62, 0.20], np.float32)
ROSE = np.array([1.00, 0.26, 0.34], np.float32)
MINT = np.array([0.25, 1.00, 0.66], np.float32)
VIOLET = np.array([0.66, 0.38, 1.00], np.float32)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease(t, a, b):
    return smooth((t - a) / (b - a))


# ── light on the picture ──
class Later:
    """Collects grains and draws them all in one go (much faster than many small calls)."""

    def __init__(self, img):
        self.img, self.shape, self.todo = img, img.shape, []

    def flush(self):
        if self.todo:
            put(self.img, *(np.concatenate(a) for a in zip(*self.todo)))
            self.todo = []


def put(img, x, y, c, light):
    """Add grains of light at exact places: each one is shared by its four nearest pixels."""
    h, w = img.shape[:2]
    ok = (x >= 0) & (x < w - 1.01) & (y >= 0) & (y < h - 1.01) & (light > 0.004)
    x, y, light = x[ok], y[ok], light[ok]
    c = np.broadcast_to(c, (len(ok), 3))[ok].astype(np.float32)
    if isinstance(img, Later):
        img.todo.append((x, y, c, light))
        return
    ix, iy = x.astype(np.int64), y.astype(np.int64)
    fx, fy = x - ix, y - iy
    at = np.concatenate([iy * w + ix, iy * w + ix + 1, (iy + 1) * w + ix, (iy + 1) * w + ix + 1])
    part = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]) * np.tile(light, 4)
    for j in range(3):
        img[..., j] += np.bincount(at, part * np.tile(c[:, j], 4), w * h).reshape(h, w)


def glow(img, near=0.75, far=0.75):
    small = img.reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3))
    soft = near * gaussian_filter(small, (2.2, 2.2, 0)) + far * gaussian_filter(small, (9, 9, 0))
    tiny = small.reshape(H // 40, 10, W // 40, 10, 3).mean((1, 3))
    soft = soft + 0.45 * zoom(gaussian_filter(tiny, (3.6, 3.6, 0)), (10, 10, 1), order=1, grid_mode=True, mode="nearest")
    return zoom(soft, (4, 4, 1), order=1, grid_mode=True, mode="nearest")


def develop(img, power=1.35):
    return (np.clip(1.06 * (1 - np.exp(-power * np.clip(img, 0, None))), 0, 1) * 255).astype(np.uint8)


def write(text, width, cx, cy, n, seed=1, axes=(700, 85)):
    """Even places for n grains inside a word, a third of them along its edge."""
    f = ImageFont.truetype("bahnschrift.ttf", 400)
    f.set_variation_by_axes(list(axes))
    a, b, c, d = f.getbbox(text)
    img = Image.new("L", (c - a + 40, d - b + 40))
    ImageDraw.Draw(img).text((20 - a, 20 - b), text, font=f, fill=255)
    ink = np.asarray(img) > 128
    r = np.random.default_rng(seed)
    parts = []
    for m, k in ((ink, n * 2 // 3), (ink & ~binary_erosion(ink, iterations=5), n - n * 2 // 3)):
        s = np.sqrt(m.sum() / k)        # a jittered grid: no clumps, no holes
        gy, gx = np.mgrid[0:ink.shape[0]:s, 0:ink.shape[1]:s]
        p = np.stack([gx.ravel(), gy.ravel()], 1) + r.uniform(0, s, (gx.size, 2))
        q = np.minimum(p.astype(int), [ink.shape[1] - 1, ink.shape[0] - 1])
        parts.append(p[m[q[:, 1], q[:, 0]]])
    p = np.concatenate(parts)
    edge = np.arange(len(p)) >= len(parts[0])
    k = width / (c - a)
    p = (p - [ink.shape[1] / 2, ink.shape[0] / 2]) * k + [cx, cy]
    o = r.permutation(len(p))
    return p[o].astype(np.float32), edge[o]


class Shell:
    """One firework in empty space: a ball of sparks opens and slows down, nothing pulls it."""

    def __init__(self, t0, x, y, size, colour, tip, seed, n=1000):
        r = np.random.default_rng(seed + 900)
        self.t0, self.x, self.y, self.size, self.colour, self.tip = t0, x, y, size, colour, tip
        i = np.arange(n) + 0.5
        z, a = 1 - 2 * i / n, i * PI * (1 + 5 ** 0.5)
        d = np.stack([np.sqrt(1 - z * z) * np.cos(a), z, np.sqrt(1 - z * z) * np.sin(a)], 1)
        d = (d + r.normal(size=(n, 3)) * 0.035) * r.uniform(0.93, 1.05, n)[:, None]
        d[::4] *= 0.5                   # a smaller ball of another colour inside
        self.d, self.inner = d, np.arange(n) % 4 == 0
        self.life, self.b = r.uniform(1.25, 2.05, n), r.uniform(0.5, 1, n)
        self.f, self.jit, self.q = r.uniform(0, 2 * PI, n), r.random(n), r.normal(size=(900, 2))

    def draw(self, img, t):
        a = t - self.t0
        if not 0 <= a < 2.1:
            return
        left = np.clip(1 - a / self.life, 0, 1)
        flick = np.where(left < 0.45, 0.35 + 1.1 * (np.sin(38 * t + 9 * self.f) > 0.3), 1)
        light = self.b * left ** 0.7 * flick * 2.3 * (1 - 0.75 * np.exp(-a / 0.13))
        c = np.where(self.inner[:, None], self.tip, self.colour)
        c = c + (np.array([1, 0.95, 0.85]) - c) * min(np.exp(-a / 0.22) + 0.15, 1)
        for j in range(24):             # the streak behind every spark
            b = a - 0.013 * (j + self.jit * (j > 0))
            if np.max(b) < 0:
                break
            e = 1 - np.exp(-2.3 * b)
            s = self.size * e * (1 + 0.18 * self.d[:, 2] * e)
            put(img, self.x + self.d[:, 0] * s, self.y - self.d[:, 1] * s, c,
                np.where(b > 0, light * (1 - j / 24) ** 1.6 * (0.8 if j else 1.8), 0))
        if a < 0.35:                    # the crack of light
            q = self.q * self.size * (0.03 + 0.10 * a)
            put(img, self.x + q[:, 0], self.y + q[:, 1], np.array([1, 0.92, 0.8]), np.full(900, 3 * np.exp(-a / 0.07)))


def bursts():
    """When, where and how big: the picture and the sound both read this list."""
    r = np.random.default_rng(3)
    pairs = [(ICE, PALE), (ROSE, GOLD), (GOLD, PALE), (VIOLET, ICE), (MINT, PALE), (ICE, GOLD)]
    spots = [(400, 770), (800, 830), (150, 1230), (930, 1500), (560, 700), (240, 1660), (960, 960), (130, 980),
             (850, 1700), (330, 1400), (760, 1260), (60, 640), (1010, 640)]
    out, t = [], MIDNIGHT + 0.75
    while t < END - 2.2:
        x, y = spots[len(out) % len(spots)]
        out.append((t, x + r.uniform(-40, 40), y + r.uniform(-40, 40), r.uniform(200, 340), *pairs[len(out) % 6]))
        t += r.uniform(0.18, 0.36)
    for j, (x, y) in enumerate([(540, 760), (150, 900), (930, 880), (200, 1400), (880, 1420), (540, 1720)]):
        out.append((END - 2.0 + 0.09 * j, x, y, 360, *pairs[(2, 0, 1, 3, 4, 2)[j]]))      # the last salute
    return out


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def ball(n):
    i = np.arange(n) + 0.5
    y, a = 1 - 2 * i / n, i * PI * (1 + 5 ** 0.5)
    return np.stack([np.sqrt(1 - y * y) * np.sin(a), y, np.sqrt(1 - y * y) * np.cos(a)], 1).astype(np.float32)


def place(name, q):                     # where a planet is after q laps of the Earth
    R, _, years, (x, z) = PLANETS[name]
    a = np.arctan2(x, z) + 2 * PI * (q - 1) / years
    return np.stack([R * np.sin(a), np.zeros_like(a), R * np.cos(a)], -1)


# ── the camera ──
def camera(T):
    """Starts just behind the Earth, looking at the sunrise; then rises until every planet is in view."""
    q = float(LAP(T))
    e = place("earth", np.float64(q))
    a = 2 * PI * (q - 0.0)
    out, side = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
    near = e + out * 0.335 + side * (-0.085 - 0.01 * T) + np.array([0, 0.075, 0])
    k = float(ease(T, 0.9, 3.5)) ** 1.2
    yaw = 0.10 * np.sin(0.35 * (T - MIDNIGHT))
    d = 2.95 - 0.30 * float(ease(T, 5.0, MIDNIGHT)) + 0.42 * float(ease(T, MIDNIGHT, MIDNIGHT + 1.8))
    up = 0.80
    far = d * np.array([np.sin(yaw) * np.cos(up), np.sin(up), np.cos(yaw) * np.cos(up)])
    pos = near + (far - near) * k
    aim = (e + (np.zeros(3) - e) * 0.10) * (1 - k)
    cy = 1140 + (1050 - 1140) * k
    f = unit(aim - pos)
    r = unit(np.cross(f, [0, 1, 0]))
    return pos, np.stack([r, np.cross(r, f), f]), cy


def see(X, cam):
    pos, M, cy = cam
    v = (X - pos) @ M.T
    z = np.maximum(v[..., 2], 1e-3)
    return W / 2 + F * v[..., 0] / z, cy - F * v[..., 1] / z, v[..., 2]


# ── the worlds ──
def skins():
    out = {}
    r = np.random.default_rng(2)

    def add(name, n, colour, **k):
        out[name] = dict(n=n, c=np.asarray(colour, np.float32), g=r.uniform(0.35, 1.65, len(n)).astype(np.float32), **k)

    n = ball(300_000)
    q = unit(n + 0.05 * (np.stack([fbm(n * 9 + 5 * j, 40 + j) for j in range(3)], 1) - 0.5))
    lon, lat = np.arctan2(q[:, 0], q[:, 2]), np.arcsin(np.clip(q[:, 1], -1, 1))
    c = map_coordinates(chart(), [(0.5 - lat / PI) * 1023, (lon / (2 * PI) + 0.5) * 2048 % 2047], order=1)
    land = smooth((c - 0.42) / 0.16)[:, None]
    cloud = smooth((fbm(n * [4, 9, 4], 90) - 0.55) / 0.17)[:, None]
    dry = smooth((fbm(n * 6, 11) - 0.42) / 0.2)[:, None]
    ice = smooth((np.abs(n[:, 1:2]) - 0.90) / 0.05)
    col = np.array([0.03, 0.17, 0.55]) * (1 - land) + land * (np.array([0.16, 0.42, 0.16]) * (1 - dry) + np.array([0.55, 0.42, 0.22]) * dry)
    col = col + (np.array([0.95, 0.98, 1.0]) - col) * np.maximum(0.85 * cloud, ice)
    town = (land[:, 0] > 0.6) * (fbm(n * 13, 60) > 0.52) * (np.abs(lat) < 1.05) * (r.random(len(n)) < 0.45)
    add("earth", n, col, town=town.astype(np.float32) * r.uniform(0.4, 1.6, len(n)))

    n = ball(120_000)
    gran = fbm(n * 11, 5)
    h = smooth((gran - 0.36) / 0.3)[:, None]
    add("sun", n, np.array([1.0, 0.36, 0.06]) * (1 - h) + np.array([1.0, 0.80, 0.38]) * h)
    n = ball(90_000)
    b = n[:, 1] + 0.035 * (fbm(n * [3, 9, 3], 21) - 0.5) * 2
    band = 0.5 + 0.5 * np.sin(b * 21 + 1.2 * np.sin(b * 9))
    col = np.array([0.55, 0.33, 0.20]) * (1 - band[:, None]) + np.array([0.98, 0.86, 0.70]) * band[:, None]
    spot = np.exp(-(((np.arctan2(n[:, 0], n[:, 2]) - 0.3) / 0.26) ** 2 + ((n[:, 1] + 0.36) / 0.10) ** 2))[:, None]
    add("jupiter", n, col + (np.array([0.95, 0.28, 0.14]) - col) * spot)
    n = ball(70_000)
    band = (0.5 + 0.5 * np.sin(n[:, 1] * 16))[:, None]
    add("saturn", n, np.array([0.80, 0.62, 0.36]) * (1 - band) + np.array([1.0, 0.88, 0.62]) * band)
    for name, m, c0, c1, s in (("mercury", 12_000, (0.45, 0.42, 0.40), (0.75, 0.70, 0.66), 7),
                               ("venus", 25_000, (0.85, 0.62, 0.30), (1.0, 0.90, 0.66), 4),
                               ("mars", 20_000, (0.55, 0.18, 0.08), (0.98, 0.46, 0.22), 6),
                               ("uranus", 25_000, (0.45, 0.82, 0.88), (0.62, 0.94, 0.96), 2),
                               ("neptune", 25_000, (0.12, 0.26, 0.85), (0.30, 0.50, 1.0), 3)):
        n = ball(m)
        h = smooth((fbm(n * s, 31 + s) - 0.35) / 0.3)[:, None]
        add(name, n, np.array(c0) * (1 - h) + np.array(c1) * h)
    return out


def body(img, name, X, R, cam, T):
    """One world as a net of grains: near side only, lit by the Sun, hiding what is behind it."""
    pos, M, _ = cam
    x0, y0, z0 = (float(v) for v in see(X, cam))
    if z0 < 0.02:
        return
    px = F * R / np.sqrt(max(z0 * z0 - R * R, 1e-4))
    if x0 + 3 * px < 0 or x0 - 3 * px > W or y0 - 3 * px > H or y0 + 3 * px < 0:
        return
    s = _g["skin"][name]
    lo, hi = max(int(y0 - px) - 1, 0), min(int(y0 + px) + 2, H)
    le, ri = max(int(x0 - px) - 1, 0), min(int(x0 + px) + 2, W)
    if hi > lo and ri > le:
        yy, xx = np.mgrid[lo:hi, le:ri]
        d = np.hypot(xx - x0, yy - y0)
        img[lo:hi, le:ri] *= np.clip(d - px + 1, 0, 1)[..., None].astype(np.float32)
    turn = {"earth": 0.35 * T - 0.55, "sun": 0.10 * T, "jupiter": 0.5 * T}.get(name, 0.25 * T)
    tilt = {"earth": 0.41, "saturn": 0.47, "uranus": 1.4}.get(name, 0.05)
    ca, sa, ct, st = np.cos(turn), np.sin(turn), np.cos(tilt), np.sin(tilt)
    A = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]]) @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    n = s["n"] @ A.T.astype(np.float32)
    P = X + R * n
    view = unit(pos - P)
    face = np.sum(n * view, 1)
    ok = face > 0.0
    n, P, face, c, g = n[ok], P[ok], face[ok], s["c"][ok], s["g"][ok]
    even = np.clip(4 * PI * px * px / len(s["n"]), 0, 7) * face * g     # the same light per pixel at any distance
    x, y, _ = see(P, cam)
    gain = {"earth": 1.7, "mars": 1.3, "mercury": 1.1}.get(name, 0.72)
    if name == "sun":
        put(img, x, y, c, even * (1.1 + 1.2 * face))
        return
    lit = np.clip(n @ unit(-X).astype(np.float32) * 1.15 + 0.06, 0, 1)
    put(img, x, y, c, even * (gain * lit + (0.045 if name == "earth" else 0.012)))
    rim = (1 - face) ** 3.0
    if name in ("earth", "venus", "uranus", "neptune"):
        air = {"earth": ICE, "venus": np.array([1, 0.85, 0.55])}.get(name, np.array([0.4, 0.7, 1.0]))
        put(img, x, y, air, even / np.maximum(face, 0.15) * rim * (0.05 + 1.5 * np.clip(lit + 0.10, 0, 1)) * 0.8)
    if name == "earth":                 # towns on the night side
        t = s["town"][ok] * np.clip(1 - 7 * lit, 0, 1) * np.minimum(face * 2, 1)
        on = t > 0
        put(img, x[on], y[on], np.array([1.0, 0.70, 0.32]), t[on] * np.clip(px / 180, 0.1, 1.6))
    if name == "saturn":
        r0 = _g["rings"]
        rr = X + R * (r0[:, :3] @ A.T)
        x, y, z = see(rr, cam)
        behind = (np.hypot(x - x0, y - y0) < px) & (z > z0)
        put(img, x, y, np.array([0.95, 0.80, 0.58]), np.where(behind, 0, r0[:, 3] * np.clip(px * px / 2200, 0.05, 2.0)))


# ── the year ──
def year():
    r = np.random.default_rng(6)
    p, edge = write("2026", 860, W / 2, TEXT_Y, 56_000, 1)
    m = len(p)
    day = np.clip((p[:, 0] - p[:, 0].min()) / np.ptp(p[:, 0]) + r.normal(size=m) * 0.035, 0, 1)
    day = np.argsort(np.argsort(day)) / m                       # every day gets its share
    day = (np.floor(day * 365) + 0.5 + r.normal(size=m) * 0.17) / 365
    q, edge2 = write("2027", 920, W / 2, TEXT_Y + 20, m, 9)
    # sparks from the left of the orbit rise into the left of the word: curtains, not a tangle
    o = np.resize(r.permutation(len(q)), m)
    o = o[np.argsort(q[o, 0])]
    rank = np.empty(m, int)
    rank[np.argsort(np.sin(2 * PI * day) + r.normal(size=m) * 0.10)] = np.arange(m)
    o = o[rank]
    to = q[o] + r.normal(size=(m, 2)) * 0.6
    _g["year"] = dict(p=p, edge=edge, day=day, to=to, edge2=edge2[o],
                      off=r.normal(size=(m, 2)) * 0.0045, w=r.uniform(5, 17, m), f=r.uniform(0, 2 * PI, m),
                      b=r.uniform(0.35, 1, m), leave=WHEN(np.clip(day, 0, 1)) + r.uniform(-0.75, -0.15, m) * 1.0,
                      fly=r.uniform(0.75, 1.15, m), bend=r.normal(size=(m, 2)),
                      go=MIDNIGHT + 0.85 * np.abs(((day + 0.5) % 1) - 0.5) * 2 + r.uniform(0, 0.12, m),
                      up=r.uniform(0.95, 1.45, m))
    m = 26_000                          # sparks thrown up by the burning orbit
    u = r.random(m)
    v = np.stack([r.normal(size=m) * 0.16, r.uniform(0.15, 1.15, m) ** 1.2, r.normal(size=m) * 0.16], 1)
    a = 2 * PI * u
    v += np.stack([np.sin(a), np.zeros(m), np.cos(a)], 1) * r.uniform(-0.1, 0.45, m)[:, None]
    _g["fire"] = dict(u=u, v=v, go=MIDNIGHT + 0.85 * np.abs(((u + 0.5) % 1) - 0.5) * 2 + r.exponential(0.25, m),
                      life=r.uniform(0.7, 1.9, m), b=r.uniform(0.4, 1, m))


def sparks(T, cam):
    """Where every spark of the year is now, on the picture."""
    y = _g["year"]
    a = 2 * PI * y["day"]
    R = RING + y["off"][:, 0]
    at = np.stack([R * np.sin(a), y["off"][:, 1], R * np.cos(a)], 1)
    ox, oy, _ = see(at, cam)
    k = np.clip((T - y["leave"]) / y["fly"], 0, 1)
    k = k * k * (3 - 2 * k)
    hump = k * (1 - k) * 4
    x = y["p"][:, 0] * (1 - k) + ox * k + hump * y["bend"][:, 0] * 26
    yy = y["p"][:, 1] * (1 - k) + oy * k + hump * (y["bend"][:, 1] * 26 - 40)
    k2 = np.clip((T - y["go"]) / y["up"], 0, 1)
    s = 1 - (1 - k2) ** 3.2             # a rocket start, a soft landing in the word
    hx = ox + (ox - W / 2) * 0.25 + y["bend"][:, 0] * 30
    hy = oy * 0.35 + y["to"][:, 1] * 0.65 - 120 + y["bend"][:, 1] * 60
    x = np.where(k2 > 0, (1 - s) ** 2 * ox + 2 * s * (1 - s) * hx + s * s * y["to"][:, 0], x)
    yy = np.where(k2 > 0, (1 - s) ** 2 * oy + 2 * s * (1 - s) * hy + s * s * y["to"][:, 1], yy)
    return x, yy, k, k2


def draw_year(img, T, cam):
    y, img = _g["year"], Later(img)
    x, yy, k, k2 = sparks(T, cam)
    tw = 0.62 + 0.38 * np.sin(y["w"] * T + y["f"])
    word = y["b"] * tw * (2.0 + 0.8 * np.where(k2 > 0, y["edge2"], y["edge"]))
    word = word + 1.8 * (np.sin(y["w"] * 0.61 * T + 3 * y["f"]) > 0.988)
    lane = 0.55 * y["b"] * tw
    light = np.where(k2 > 0, word * (0.45 + 0.55 * k2), word * (1 - k) + lane * k)
    heat = np.clip(y["b"] * 0.35 + 0.5 * np.where(k2 > 0, y["edge2"], y["edge"]), 0, 1)[:, None]
    blue, gold = ICE * (1 - heat) + PALE * heat, GOLD * (1 - heat) + np.array([1, 0.90, 0.66]) * heat
    c = np.where((T > y["go"])[:, None], gold, blue).astype(np.float32)
    put(img, x, yy, c, light)
    move = ((k > 0) & (k < 1)) | ((k2 > 0) & (k2 < 1))
    if move.any():
        for j in range(1, 8):
            xx, yb, _, kb = sparks(T - 0.010 * j, cam)
            ok = move & ((k2 == 0) | (kb > 0))
            put(img, xx[ok], yb[ok], c[ok], light[ok] * 0.42 * (1 - j / 8))
    img.flush()


def draw_fire(img, T, cam):
    s = _g["fire"]
    a = T - s["go"]
    ok = (a > 0) & (a < s["life"])
    if not ok.any():
        return
    ang, a, v = 2 * PI * s["u"][ok], a[ok], s["v"][ok]
    p = np.stack([RING * np.sin(ang), 0 * ang, RING * np.cos(ang)], 1)
    light = s["b"][ok] * (1 - a / s["life"][ok]) * 1.3
    heat = np.exp(-a / 0.4)[:, None]
    c = GOLD * (1 - heat) + np.array([1, 0.93, 0.8]) * heat
    for j in range(9):
        b = np.maximum(a - 0.014 * j, 0)[:, None]
        e = v * (1 - np.exp(-2.0 * b)) / 2.0
        x, y, _ = see(p + e - np.array([0, 0.10, 0]) * b * b, cam)
        put(img, x, y, c, light * (1 - j / 9) ** 1.4)


def cast():
    r = np.random.default_rng(3)
    _g["skin"] = skins()
    year()
    a, d = 2 * PI * r.random(26_000), r.random(26_000)
    rad = 1.28 + 0.95 * d
    dens = np.where((d > 0.62) & (d < 0.70), 0.05, 1) * np.where(d < 0.2, 0.4, 1) * r.uniform(0.3, 1.1, len(d))
    _g["rings"] = np.stack([rad * np.cos(a), 0 * a, rad * np.sin(a), dens], 1)
    s = unit(r.normal(size=(9000, 3)))
    band = np.exp(-((s @ unit(np.array([0.5, 0.75, 0.35]))) / 0.16) ** 2)
    _g["stars"] = s * 60, (r.random(9000) ** 5 * 0.9 + 0.05) * (0.25 + 1.2 * band), np.where(
        r.random(9000)[:, None] < 0.75, PALE, GOLD * 0.6 + 0.4)
    lanes = []
    for name, (R, *_ ) in PLANETS.items():
        a = np.linspace(0, 2 * PI, 2600 if name != "earth" else 365 * 3, endpoint=False)
        lanes.append((np.stack([R * np.sin(a), 0 * a, R * np.cos(a)], 1), 0.30 if name != "earth" else 0.35))
    a, q = 2 * PI * r.random(5000), 1.16 + r.normal(size=5000) * 0.035
    _g["belt"] = a, q, r.normal(size=5000) * 0.012, r.random(5000) ** 2
    _g["lanes"] = lanes
    _g["shells"] = [Shell(*b, seed=300 + j) for j, b in enumerate(bursts())]
    y, veil = _g["year"], []
    for p in (y["p"], y["to"]):         # behind the digits the sky is darker, so they always read
        m = np.zeros((H, W, 3), np.float32)
        put(m, p[:, 0], p[:, 1], np.ones(3), np.ones(len(p)))
        veil.append(1 - 0.85 * np.clip(gaussian_filter(m[..., :1], (5, 5, 0)) * 6, 0, 1))
    _g["veil"], _g["columns"] = veil, np.sort(y["p"][:, 0])


_g = {}


def frame(T):
    if not _g:
        cast()
    cam, q = camera(T), float(LAP(T))
    pos, M, cy = cam
    img = np.zeros((H, W, 3), np.float32)
    s, b, c = _g["stars"]
    x, y, z = see(s + pos, cam)
    put(img, x, y, c, np.where(z > 0, b, 0))
    a, R, h, b = _g["belt"]
    a = a + 2 * PI * q / 4.6
    x, y, z = see(np.stack([R * np.sin(a), h, R * np.cos(a)], 1), cam)
    put(img, x, y, np.array([0.75, 0.68, 0.60]), np.where(z > 0.1, 0.8 * b, 0))
    for p, k in _g["lanes"]:
        x, y, z = see(p, cam)
        put(img, x, y, ICE * 0.7 + 0.1, np.where(z > 0.15, k, 0))
    x0, y0, z0 = (float(v) for v in see(np.zeros(3), cam))       # the Sun's own light around it
    px = F * 0.13 / z0
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    d = np.hypot(xx - x0, yy - y0) / px
    halo = 0.55 * np.exp(-np.maximum(d - 1, 0) / 0.35) + 0.16 / (1 + (d / 1.5) ** 2)
    img += np.repeat(np.repeat(halo, 4, 0), 4, 1)[..., None] * np.array([1.0, 0.50, 0.16], np.float32)
    late = Later(img)                   # fireworks far behind the planets
    for shell in _g["shells"]:
        shell.draw(late, T)
    late.flush()
    near = [("sun", np.zeros(3), 0.13)] + [(n, place(n, np.float64(q)), v[1]) for n, v in PLANETS.items()]
    near.sort(key=lambda b: -np.linalg.norm(b[1] - pos))
    if T < MIDNIGHT:                    # the sky is dark behind the digits that are still there
        x = _g["columns"][min(int(np.clip(LAP(T + 0.45), 0, 1) * len(_g["columns"])), len(_g["columns"]) - 1)]
        gone = np.clip((x - np.arange(W)) / 60 + 1, 0, 1)[None, :, None] if T > 0.6 else 0.0
        under = _g["veil"][0] + (1 - _g["veil"][0]) * gone
    else:
        under = 1 - (1 - _g["veil"][1]) * float(ease(T, MIDNIGHT + 0.9, MIDNIGHT + 1.8))
    if T > 3.0:                         # once we are high above, the orbit lies under the Earth
        img *= under
        draw_year(img, T, cam)
    for n, X, R in near:
        body(img, n, X, R, cam, T)
    if T <= 3.0:
        img *= under
        draw_year(img, T, cam)
    draw_fire(img, T, cam)
    a = T - MIDNIGHT
    flash = float(np.exp(-a / 0.18)) if a >= 0 else 0.0
    if flash > 0.02:                    # the instant the lap closes
        x0, y0, _ = (float(v) for v in see(place("earth", np.float64(q)), cam))
        d = np.hypot((xx - x0) / 230, (yy - y0) / 90)
        img += np.repeat(np.repeat(2.2 * flash * np.exp(-d * 1.8), 4, 0), 4, 1)[..., None] * np.array([1, 0.85, 0.6], np.float32)
    img += glow(img) * (1 + flash)
    return develop(img)


def newyear(u, v, w, t):                # the engine only writes the channel name; frame() draws
    return u, v, w, u


def main():
    render(__file__, 180_000, "newyear_music.wav", "newyear_beats.json", "newyear.mp4",
           [(newyear, 0.0, 0.001, "flow")], seed=7, halo=0.0, sizes=True, mono=True, clean_morph=True,
           sharp=True, hud="handle", hud_color="blue_white", fps=60, fullscreen=True)


if __name__ == "__main__":
    main()
