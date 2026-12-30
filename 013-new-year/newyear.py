"""Code of everything: one lap around the Sun, seen from the street.

The old year falls onto the Earth's orbit. Five seconds before the lap is closed we leave
the planets, dive through the air, fly over a city of lamps and land among the people.

    T : seconds of video;  t : seconds after midnight
"""
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

import newyear_city as city
import newyear_crowd as crowd
import newyear_space as space
from newyear_space import (F, GOLD, H, ICE, MINT, PALE, PI, RING, ROSE, VIOLET, W, Later, Shell, develop, ease, glow, place,
                     put, smooth, unit, write)
from parcacik_film4 import render
from two_earths import chart, fbm

f32 = np.float32
END, MIDNIGHT = 19.0, 11.6
DIVE, CLOUDS, LAND = 6.1, 7.95, 10.0    # we leave the planets; we cross the clouds; we stand in the square
R_EARTH = space.PLANETS["earth"][1]

# the lap: quick in the summer, slower and slower towards the last night
space.MIDNIGHT = MIDNIGHT
space.LAP = PchipInterpolator(*np.array([(-1, -0.012), (0, 0.0), (1.1, 0.02), (2.2, 0.14), (4.6, 0.80), (5.6, 0.93), (6.6, 0.965),
                                         (8.0, 0.985), (MIDNIGHT, 1.0), (30, 1.05)]).T)
_q = np.linspace(0, MIDNIGHT, 3000)
space.WHEN = lambda q: np.interp(q, space.LAP(_q), _q)
_far = space.camera


def near(T):                            # how far we are above the Earth, in its own radii
    return float(np.exp(PchipInterpolator([DIVE, 6.6, 7.0, 7.4, 7.75, 8.2], np.log([36, 13, 3.4, 0.75, 0.13, 0.02]))(np.clip(T, DIVE, 8.2))))


def space_camera(T):
    pos, M, cy = _far(min(T, 7.2))
    if T <= 5.2:
        return pos, M, cy
    e = place("earth", np.float64(space.LAP(T)))
    k = float(ease(T, 5.2, 6.9))
    d0 = unit(pos - e)
    d = unit(d0 * (1 - k) + unit(np.array([0.10, 0.50, 1.0])) * k)
    base = np.linalg.norm(pos - e)
    r = R_EARTH * (1 + near(T)) if T > DIVE else base
    q = float(ease(T, 5.5, 6.7))
    r = np.exp(np.log(base) * (1 - q) + np.log(R_EARTH * (1 + near(T))) * q)
    p = e + d * r
    aim = np.zeros(3) * (1 - k) + e * k
    f = unit(aim - p)
    s = unit(np.cross(f, [0, 1, 0]))
    return p, np.stack([s, np.cross(s, f), f]), cy + (1060 - cy) * k


space.camera = space_camera


# ── the Earth from close by ──
def globe_maps():
    h = 1400
    lat, lon = np.meshgrid(np.linspace(PI / 2, -PI / 2, h), np.linspace(-PI, PI, 2 * h, endpoint=False), indexing="ij")
    n = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1).reshape(-1, 3).astype(f32)
    c = map_coordinates(chart(), [(0.5 - lat.ravel() / PI) * 1023, (lon.ravel() / (2 * PI) + 0.5) * 2048 % 2047], order=1)
    c = c + 0.10 * (fbm(n * 16, 70) - 0.5)
    land = smooth((c - 0.45) / 0.08)
    cloud = smooth((fbm(n * [5, 11, 5], 90) - 0.53) / 0.20)
    return land.reshape(h, 2 * h).astype(f32), cloud.reshape(h, 2 * h).astype(f32)


def axes(T):                            # the same turn and tilt as in newyear_space.body()
    a, b = 0.35 * T - 0.55, 0.41
    return (np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]]) @
            np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]))


def globe(img, T, cam, k):
    """The night side as a real ball: seas, coasts, cloud, a thin blue air; towns as grains of light."""
    pos, M, cy = cam
    e = place("earth", np.float64(space.LAP(T)))
    A = axes(T)
    yy, xx = np.mgrid[0:H:2, 0:W:2].astype(f32)
    d = unit(M[2] + ((xx - W / 2) / F)[..., None] * M[0] + ((cy - yy) / F)[..., None] * M[1])
    o = pos - e
    b = d @ o
    miss = np.sqrt(np.maximum(o @ o - b * b, 0)) / R_EARTH
    disc = b * b - (o @ o - R_EARTH ** 2)
    hit = (disc > 0) & (b < 0)
    x = o + d * (-b - np.sqrt(np.maximum(disc, 0)))[..., None]
    n = x / R_EARTH
    q = n @ A                           # back to the map
    land, cloud = _g["globe"]
    h = land.shape[0]
    at = [(0.5 - np.arcsin(np.clip(q[..., 1], -1, 1)) / PI) * (h - 1), (np.arctan2(q[..., 0], q[..., 2]) / (2 * PI) + 0.5) * (2 * h) % (2 * h - 1)]
    a, c = map_coordinates(land, at, order=1), map_coordinates(cloud, at, order=1)
    sun = np.clip(n @ unit(-e) * 1.2 + 0.05, 0, 1)
    face = np.clip(-np.sum(n * d, -1), 0, 1)
    ground = np.array([0.010, 0.022, 0.060]) * (1 - a[..., None]) + np.array([0.030, 0.040, 0.052]) * a[..., None]
    ground = ground + (np.array([0.095, 0.115, 0.16]) - ground) * (c * 0.75)[..., None]
    day = np.array([0.05, 0.22, 0.70]) * (1 - a[..., None]) + np.array([0.30, 0.44, 0.22]) * a[..., None]
    day = day + (1 - day) * (0.85 * c)[..., None]
    rim = (1 - face) ** 3.2
    col = ground * (0.35 + 0.65 * face)[..., None] + day * sun[..., None] * 1.5 + ICE * (rim * (0.30 + 1.6 * sun))[..., None]
    out = np.exp(-np.maximum(miss - 1, 0) / 0.022) * (~hit) * (b < 0)
    col = np.where(hit[..., None], col, 0)
    big = lambda z: np.repeat(np.repeat(z, 2, 0), 2, 1)
    m = big(hit.astype(f32))[..., None] * k
    img *= 1 - m
    img += (big(col.astype(f32)) + big((out * 0.55)[..., None] * ICE).astype(f32)) * k
    t, light, tint = _g["towns"]
    X = (e + R_EARTH * (t @ A.T.astype(f32))).astype(f32)
    to = unit(pos - X)
    face = np.sum((X - e) / R_EARTH * to, 1)
    ok = face > 0.03
    x, y, _ = space.see(X[ok], cam)
    dark = np.clip(1 - 7 * ((X[ok] - e) / R_EARTH @ unit(-e)), 0, 1)
    far = np.linalg.norm(pos - e) / R_EARTH - 1
    put(img, x, y, tint[ok], light[ok] * dark * np.clip(face[ok] * 2, 0, 1) * k * np.clip(0.55 / far ** 0.55, 0.10, 2.6))


def ground(n):                          # 1 on land
    lat, lon = np.arcsin(np.clip(n[:, 1], -1, 1)), np.arctan2(n[:, 0], n[:, 2])
    return (map_coordinates(chart(), [(0.5 - lat / PI) * 1023, (lon / (2 * PI) + 0.5) * 2048 % 2047], order=1) > 0.55).astype(float)


def towns():
    """Lights of the cities, thickest around the one we are going to."""
    r = np.random.default_rng(31)
    A = axes(7.8)
    p, _, _ = space_camera(7.8)
    c = unit(p - place("earth", np.float64(space.LAP(7.8)))) @ A       # the place on the map under us
    s = unit(np.cross(c, [0, 1, 0]))
    u = np.cross(s, c)
    L = []
    m = 2600                            # towns joined by roads
    a, q = r.uniform(0, 2 * PI, m), 1.25 * r.random(m) ** 0.8
    T = np.stack([q * np.cos(a), q * np.sin(a)], 1)
    n = unit(c + T[:, :1] * s + T[:, 1:] * u)
    T = T[np.hypot(*T.T) < 0.05 + 2 * ground(n) * r.random(m)]      # towns stand on land
    T[0], m = 0, len(T)
    big = r.pareto(1.3, m).clip(0, 6) + 0.12
    big[0] = 13
    for (x, y), b in zip(T, big):
        n = int(260 * b)
        w = 0.0042 * b ** 0.55
        z = r.normal(size=(n, 2)) * w * r.random((n, 1)) ** 0.5
        z = np.round(z / 0.0011) * 0.0011 * (r.random((n, 1)) < 0.6) + z * 0.45
        L.append(np.column_stack([x + z[:, 0], y + z[:, 1], r.uniform(0.3, 1.2, n)]))
    from scipy.spatial import cKDTree
    _, near_ = cKDTree(T).query(T, 4)
    for i in range(m):
        for j in near_[i, 1:3]:
            n = int(np.hypot(*(T[i] - T[j])) / 0.0011)
            f = np.linspace(0, 1, max(n, 2))[:, None]
            z = T[i] * (1 - f) + T[j] * f + np.sin(f * PI) * r.normal(size=2) * 0.004
            L.append(np.column_stack([z, 0.13 * r.random(len(z))]))
    L = np.concatenate(L)
    n = unit(c + L[:, :1] * s + L[:, 1:2] * u)
    # beyond our own country: simple dots on the land of the chart
    far = unit(r.normal(size=(260_000, 3)))
    lat, lon = np.arcsin(far[:, 1]), np.arctan2(far[:, 0], far[:, 2])
    ok = (map_coordinates(chart(), [(0.5 - lat / PI) * 1023, (lon / (2 * PI) + 0.5) * 2048 % 2047], order=1) > 0.55)
    ok &= (fbm(far * 13, 60) > 0.52) & (far @ c < 0.66)
    n = np.concatenate([n, far[ok]])
    light = np.concatenate([L[:, 2], r.uniform(0.2, 0.9, ok.sum())])
    tint = np.where(r.random(len(n))[:, None] < 0.8, np.array([1.0, 0.68, 0.32]), np.array([1.0, 0.88, 0.68]))
    return n.astype(f32), light.astype(f32), tint.astype(f32)


# ── the air ──
def cloud_layer(img, T):
    """Banks of cloud rush past while we fall through them."""
    a = float(np.exp(-((T - CLOUDS) / 0.24) ** 2))
    if a < 0.02:
        return
    yy, xx = np.mgrid[0:H:4, 0:W:4].astype(f32)
    x, y = (xx - W / 2) / W, (yy - 1000) / W
    total, light = 0, 0
    tex = _g["cloud"]
    for j in range(5):
        s = (T - CLOUDS) * 1.9 + j / 5
        k = s % 1.0
        z = 2.6 * 0.10 ** k             # every bank grows from far to near
        q = map_coordinates(tex, [(y * z * 420 + 311 * j + 97 * np.floor(s)) % 1023, (x * z * 420 + 173 * j) % 1023], order=1)
        m = smooth((q - 0.50) / 0.26) * np.sin(PI * k)
        light = light * (1 - m) + m * (0.35 + 0.9 * q)
        total = 1 - (1 - total) * (1 - m)
    total = np.clip(total * a * 1.15, 0, 0.97)
    up = np.clip(0.5 - y * 0.5, 0, 1)[..., None]
    col = light[..., None] * (np.array([0.20, 0.27, 0.42]) * up + np.array([0.52, 0.36, 0.22]) * (1 - up)) * 1.15
    big = lambda q: np.asarray(np.repeat(np.repeat(q, 4, 0), 4, 1), f32)
    m = gaussian_filter(big(total), 2)[..., None]
    img *= 1 - m
    img += m * np.stack([gaussian_filter(big(col[..., c]), 2) for c in range(3)], -1)


def wind(img, T):                       # streaks of hot air at the edge of the picture
    a = float(np.exp(-((T - 7.62) / 0.26) ** 2))
    if a < 0.03:
        return
    q = _g["wind"]
    k = (q[:, 1] + 2.4 * T * q[:, 2]) % 1
    r0 = 260 + 1150 * k ** 1.6
    late = Later(img)
    for j in range(26):
        r = r0 + j * 4.5 * (0.4 + 1.6 * k)
        put(late, W / 2 + r * np.cos(q[:, 0]), 1000 + r * np.sin(q[:, 0]) * 1.25, np.array([1.0, 0.72, 0.45]), a * 0.55 * q[:, 3] * np.sin(PI * k) * (1 - j / 26))
    late.flush()


# ── the city ──
_T = np.array([7.6, 8.0, 8.4, 8.8, 9.2, 9.6, LAND, 10.6, MIDNIGHT, END])
_X = PchipInterpolator(_T, [1500, 1050, 560, 210, 40, 4, 0, 0, 0, 0])
_Y = PchipInterpolator(_T, np.log([13500, 9200, 5000, 2150, 720, 120, 10, 5.4, 4.8, 5.6]))
_Z = PchipInterpolator(_T, [14500, 9800, 5900, 3150, 1450, 420, 92, 72, 70, 66])
_AY = PchipInterpolator(_T, [0, 0, 0, 5, 15, 22, 21, 18, 17.5, 18.5])
_CY = PchipInterpolator(_T, [1000, 1000, 1000, 1010, 1040, 1090, 1190, 1240, 1250, 1270])


def city_camera(T):
    pos = np.array([_X(T), np.exp(_Y(T)), _Z(T)], float)
    aim = np.array([0, _AY(T), -138.0])
    t = T - MIDNIGHT
    if t > 0:                           # the ground shakes a little when ten thousand people jump
        pos[1] += 0.05 * np.sin(2 * PI * t / 0.70) * np.exp(-t / 6)
    f = unit(aim - pos)
    r = unit(np.cross(f, [0, 1, 0]))
    u = np.cross(r, f)
    b = 0.16 * float(ease(T, 8.1, 8.6) * (1 - ease(T, 8.9, 9.6)))      # the plane banks
    return pos, np.stack([r * np.cos(b) + u * np.sin(b), u * np.cos(b) - r * np.sin(b), f]), float(_CY(T))


# ── fireworks, numbers, confetti ──
def bursts():
    r = np.random.default_rng(8)
    pairs = [(GOLD, PALE), (ICE, PALE), (ROSE, GOLD), (VIOLET, ICE), (MINT, PALE), (GOLD, ROSE)]
    out = [(MIDNIGHT + 0.02 + 0.05 * j, x, y, s, *pairs[c]) for j, (x, y, s, c) in enumerate(
        [(540, 640, 420, 0), (170, 760, 340, 1), (915, 780, 340, 2), (330, 480, 300, 3), (770, 460, 300, 4), (60, 420, 300, 5), (1020, 430, 300, 1)])]
    spots = [(180, 700), (900, 640), (520, 760), (80, 900), (1000, 880), (330, 620), (760, 740), (640, 560), (240, 860), (860, 900), (450, 660)]
    t = MIDNIGHT + 0.75
    while t < END - 2.0:
        x, y = spots[len(out) % len(spots)]
        out.append((t, x + r.uniform(-60, 60), y + r.uniform(-70, 50), r.uniform(210, 370), *pairs[r.integers(0, 6)]))
        t += r.uniform(0.10, 0.24)
    for j, (x, y) in enumerate([(540, 700), (140, 640), (940, 660), (320, 820), (780, 840), (540, 420)]):
        out.append((END - 1.75 + 0.07 * j, x, y, 400, *pairs[j]))
    return out


def sky_light(T):                       # the colour all fireworks together throw down
    s = np.zeros(3)
    for t0, x, y, size, colour, tip in _g["bursts"]:
        a = T - t0
        if 0 <= a < 1.6:
            s += (colour * 0.7 + 0.3) * size / 330 * np.exp(-a / 0.32)
    s *= 0.34
    if T >= MIDNIGHT:
        s += np.array([1.0, 0.72, 0.42]) * (0.10 + 1.0 * np.exp(-(T - MIDNIGHT) / 0.35))
    return (s / (1 + 0.45 * s.max())).astype(f32)


def digits():
    r = np.random.default_rng(6)
    m = 30_000
    out = {}
    for d in "54321":
        p, edge = write(d, {"1": 150}.get(d, 270), W / 2, 400, m, int(d))
        o = np.resize(r.permutation(len(p)), m)
        out[int(d)] = p[o], edge[o]
    q, e = write("2027", 900, W / 2, 440, 44_000, 9)
    h, eh = write("HAPPY NEW YEAR", 900, W / 2, 186, 15_000, 4)
    to = np.concatenate([q, h])
    n = len(to)
    _g["digits"] = out
    _g["last"] = dict(to=to, edge=np.concatenate([e, eh]), a=r.normal(size=(n, 2)), b=r.uniform(0.35, 1, n), f=r.uniform(0, 2 * PI, n),
                      w=r.uniform(5, 17, n), go=r.uniform(0, 0.22, n) + 0.12 * (np.arange(n) >= len(q)), up=r.uniform(0.6, 1.0, n))
    _g["loose"] = dict(v=r.normal(size=(m, 2)), b=r.uniform(0.35, 1, m), f=r.uniform(0, 2 * PI, m), w=r.uniform(5, 17, m))
    veil = {}
    for k, p in [(k, v[0]) for k, v in out.items()] + [(0, to)]:
        a = np.zeros((H, W, 3), f32)
        put(a, p[:, 0], p[:, 1], np.ones(3), np.ones(len(p)))
        veil[k] = 0.80 * np.clip(gaussian_filter(a[..., :1], (7, 7, 0)) * 6, 0, 1)
    _g["veil"] = veil


def count(img, T):
    """The last five seconds: the same sparks fall apart and become the next number."""
    left = MIDNIGHT - T
    if not 0 < left <= 5.25:
        return
    k = int(np.ceil(left))
    s = _g["loose"]
    tw = 0.62 + 0.38 * np.sin(s["w"] * T + s["f"])
    a = 1 - (left - (k - 1)) if k <= 5 else -(left - 5)          # time since this number struck
    if k > 5:                           # gathering for the first one
        k, p = 5, None
    q, edge = _g["digits"][k]
    grow = 1 + 0.16 * np.exp(-max(a, 0) / 0.09)
    centre = np.array([W / 2, 400])
    come = float(smooth((a + 0.25) / 0.25)) if a < 0 else 1.0
    go = max(a - 0.80, 0) / 0.20        # falling apart
    X = centre + (q - centre) * grow + s["v"] * (240 * (1 - come) ** 2 + 150 * go ** 2)
    light = s["b"] * tw * (1.9 + 1.0 * edge) * come * (1 - go) ** 0.8 * (1 + 1.6 * np.exp(-max(a, 0) / 0.07))
    img *= 1 - _g["veil"][k] * come * (1 - go)
    heat = np.clip(s["b"] * 0.35 + 0.55 * edge, 0, 1)[:, None]
    put(img, X[:, 0], X[:, 1], (GOLD * (1 - heat) + np.array([1, 0.92, 0.72]) * heat).astype(f32), light)


def last_word(img, T):                  # sparks leave the top of the tower and write the new year
    t = T - MIDNIGHT
    if t <= 0:
        return
    s = _g["last"]
    img *= 1 - _g["veil"][0] * float(ease(t, 0.35, 0.95))
    x0, y0, _ = (float(v[0]) for v in city.view(np.array([[0, 108.0, _g["city"]["zc"]]], f32), city_camera(T)))
    tw = 0.62 + 0.38 * np.sin(s["w"] * T + s["f"])
    heat = np.clip(s["b"] * 0.35 + 0.55 * s["edge"], 0, 1)[:, None]
    c = (GOLD * (1 - heat) + np.array([1, 0.92, 0.70]) * heat).astype(f32)
    word = s["b"] * tw * (3.0 + 1.3 * s["edge"]) + 1.8 * (np.sin(s["w"] * 0.61 * T + 3 * s["f"]) > 0.988)
    late = Later(img)
    for j in range(7 if t < 1.4 else 1):
        k = np.clip((t - 0.011 * j - s["go"]) / s["up"], 0, 1)
        q = 1 - (1 - k) ** 3
        hx, hy = x0 + (s["to"][:, 0] - x0) * 0.9 + s["a"][:, 0] * 90, y0 - 330 + s["a"][:, 1] * 110
        x = (1 - q) ** 2 * x0 + 2 * q * (1 - q) * hx + q * q * s["to"][:, 0]
        y = (1 - q) ** 2 * y0 + 2 * q * (1 - q) * hy + q * q * s["to"][:, 1]
        on = (k > 0) & ((j == 0) | (k < 1))
        put(late, x[on], y[on], c[on], (word * (0.35 + 0.65 * k) * (1 if j == 0 else 0.35 * (1 - j / 7)))[on])
    late.flush()


def confetti(img, T, cam, depth):
    t = T - MIDNIGHT
    if t <= 0.05:
        return
    q = _g["confetti"]
    a = np.maximum(t - q["go"], 0)
    up = q["v"] * (1 - np.exp(-1.6 * a))[:, None] / 1.6
    X = q["at"] + up
    X[:, 1] -= 1.15 * q["slow"] * np.maximum(a - 0.3, 0) ** 1.05
    m = q["rain"]                       # and paper that keeps raining on the front rows
    X[m, 1] = 0.5 + (q["at"][m, 1] - 1.5 * q["slow"][m] * t) % 17 + 30 * np.maximum(0.9 - t, 0)
    X[:, 0] += 0.5 * np.sin(1.7 * a + q["f"])
    x, y, z = city.view(X.astype(f32), cam)
    ok = (a > 0) & (z > 1.6) & (X[:, 1] > 0.2) & (x > 6) & (x < W - 7) & (y > 6) & (y < H - 7)
    ok[ok] &= z[ok] < depth[y[ok].astype(int), x[ok].astype(int)]
    i = np.flatnonzero(ok)
    s = 0.055 * F / z[i]                # a small paper that tumbles
    turn, flip = 7 * T * q["slow"][i] + q["f"][i], np.sin(9 * T * q["slow"][i] + 3 * q["f"][i])
    m = np.clip((s * s * 1.5).astype(int), 1, 420)
    k = np.repeat(np.arange(len(i)), m)
    o = np.arange(len(k)) - np.repeat(np.cumsum(m) - m, m)
    u, v = ((o * 0.754877666) % 1 - 0.5) * s[k], ((o * 0.569840291) % 1 - 0.5) * 0.65 * s[k] * flip[k]
    ca, sa = np.cos(turn)[k], np.sin(turn)[k]
    lit = (0.35 + 0.65 * np.abs(flip)) * np.clip(1.4 - z[i] / 90, 0.3, 1)
    put(img, x[i][k] + u * ca - v * sa, y[i][k] + u * sa + v * ca, city.PARTY[q["c"][i]][k], lit[k])


def cast():
    space.cast()
    space._g["year"]["leave"] = np.minimum(space._g["year"]["leave"], 6.0 - space._g["year"]["fly"] * 0.4)
    space._g["shells"] = []
    _g["globe"], _g["towns"] = globe_maps(), towns()
    r = np.random.default_rng(9)
    t = sum(gaussian_filter(r.normal(size=(1024, 1024)), s, mode="wrap") * s ** 1.55 for s in (3, 6, 12, 24, 48, 90))
    _g["cloud"] = np.clip(0.5 + 0.20 * t / t.std(), 0, 1).astype(f32)
    _g["wind"] = np.stack([r.uniform(0, 2 * PI, 420), r.random(420), r.uniform(0.6, 1.4, 420), r.random(420) ** 2], 1)
    _g["city"], _g["crowd"] = city.build(), crowd.people()
    _g["bursts"] = bursts()
    _g["shells"] = [Shell(*b, seed=500 + j) for j, b in enumerate(_g["bursts"])]
    digits()
    n = 14_000
    side = np.where(r.random(n) < 0.5, -1, 1)
    at = np.stack([side * r.uniform(8, 37, n), r.uniform(2, 30, n), r.uniform(-105, 62, n)], 1)
    v = np.stack([-side * r.uniform(2, 16, n), r.uniform(8, 34, n), r.uniform(-6, 6, n)], 1)
    k = np.arange(n) < 6500
    at[k] = np.stack([r.uniform(-15, 15, n), r.uniform(0, 17, n), 67 - 45 * r.random(n) ** 0.8], 1)[k]
    v[k] = 0
    _g["confetti"] = dict(at=at, rain=k, v=v, go=np.where(k, 0, 1) *(r.uniform(0.0, 0.5, n) + (r.random(n) < 0.5) * r.uniform(0, 5, n)), slow=r.uniform(0.7, 1.4, n),
                          f=r.uniform(0, 2 * PI, n), c=r.integers(0, 6, n))


_g = {}


def frame_space(T):
    """The planets and the falling year, then the night side of the Earth coming up."""
    cam, q = space_camera(T), float(space.LAP(T))
    pos = cam[0]
    img = np.zeros((H, W, 3), f32)
    s, b, c = space._g["stars"]
    x, y, z = space.see(s + pos, cam)
    put(img, x, y, c, np.where(z > 0, b, 0))
    a, R, h, b = space._g["belt"]
    a = a + 2 * PI * q / 4.6
    x, y, z = space.see(np.stack([R * np.sin(a), h, R * np.cos(a)], 1), cam)
    put(img, x, y, np.array([0.75, 0.68, 0.60]), np.where(z > 0.1, 0.8 * b, 0))
    gone = 1 - float(ease(T, 6.7, 7.2))
    for p, k in space._g["lanes"]:
        x, y, z = space.see(p, cam)
        put(img, x, y, ICE * 0.7 + 0.1, np.where(z > 0.15, k * gone, 0))
    x0, y0, z0 = (float(v) for v in space.see(np.zeros(3), cam))
    if z0 > 0.05:
        px = F * 0.13 / z0
        yy, xx = np.mgrid[0:H:4, 0:W:4]
        d = np.hypot(xx - x0, yy - y0) / px
        halo = 0.55 * np.exp(-np.maximum(d - 1, 0) / 0.35) + 0.16 / (1 + (d / 1.5) ** 2)
        img += np.repeat(np.repeat(halo, 4, 0), 4, 1)[..., None] * np.array([1.0, 0.50, 0.16], f32)
    bodies = [("sun", np.zeros(3), 0.13)] + [(n, place(n, np.float64(q)), v[1]) for n, v in space.PLANETS.items()]
    bodies.sort(key=lambda b: -np.linalg.norm(b[1] - pos))
    x = space._g["columns"][min(int(np.clip(space.LAP(T + 0.45), 0, 1) * len(space._g["columns"])), len(space._g["columns"]) - 1)]
    k = np.clip((x - np.arange(W)) / 60 + 1, 0, 1)[None, :, None] if T > 0.6 else 0.0
    under = space._g["veil"][0] + (1 - space._g["veil"][0]) * np.maximum(k, float(ease(T, 5.6, 6.2)))
    close = float(ease(T, 6.55, 6.85))
    if T > 3.0:
        img *= under
        if gone > 0:
            layer = np.zeros_like(img)
            space.draw_year(layer, T, cam)
            img += layer * gone
    for n, X, R in bodies:
        if n == "earth" and close >= 1:
            continue
        space.body(img, n, X, R, cam, T)
    if T <= 3.0:
        img *= under
        space.draw_year(img, T, cam)
    if close > 0:
        globe(img, T, cam, close)
    return img


def frame_city(T):
    cam, t = city_camera(T), T - MIDNIGHT
    c = _g["city"]
    c["left"] = max(-t, 0)
    img = np.zeros((H, W, 3), f32)
    s, b, col = space._g["stars"]
    x, y, z = space.see(s + cam[0], cam)
    put(img, x, y, col, np.where(z > 0, 0.6 * b, 0))
    up = cam[2] - np.arange(0, H)       # the glow of the city on the night sky
    img += (np.exp(-np.maximum(up, 0) / 260) * 0.075)[:, None, None].astype(f32) * np.array([1.0, 0.60, 0.34], f32) + np.array([0.006, 0.010, 0.026], f32)
    sky = sky_light(T)
    if t >= 0:
        fire = np.zeros_like(img)
        late = Later(fire)
        for shell in _g["shells"]:
            shell.draw(late, T)
        late.flush()
        img += 2.1 * fire
        img += (sky * 0.022)[None, None]
    depth = city.draw_city(img, c, cam, T, float(ease(t, 0, 0.3)), sky if t >= 0 else None)
    if cam[0][1] < 1500:
        crowd.draw(img, depth, _g["crowd"], cam, t, sky, c["disc"])
    confetti(img, T, cam, depth)
    return img


def frame(T):
    if not _g:
        cast()
    k = float(ease(T, CLOUDS - 0.16, CLOUDS + 0.10))                 # the clouds hide the change
    img = frame_space(T) if k <= 0 else frame_city(T) if k >= 1 else frame_space(T) * (1 - k) + frame_city(T) * k
    wind(img, T)
    cloud_layer(img, T)
    count(img, T)
    last_word(img, T)
    flash = float(np.exp(-(T - MIDNIGHT) / 0.13)) if T >= MIDNIGHT else 0.0
    img += glow(img) * (1 + 0.9 * flash) + 0.22 * flash * np.array([1.0, 0.85, 0.62], f32)
    return develop(img)


def newyear(u, v, w, t):          # the engine only writes the channel name; frame() draws
    return u, v, w, u


def main():
    render(__file__, 180_000, "newyear_music.wav", "newyear_beats.json", "newyear.mp4",
           [(newyear, 0.0, 0.001, "flow")], seed=7, halo=0.0, sizes=True, mono=True, clean_morph=True,
           sharp=True, hud="handle", hud_color="blue_white", fps=60, fullscreen=True)


if __name__ == "__main__":
    main()
