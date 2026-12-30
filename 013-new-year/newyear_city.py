"""The city that waits for midnight, built from numbers alone.

Streets, river, bridges, cars, towers with lit windows, and a square full of people.
Seen from a plane it is a carpet of lamps; at the end we stand in the crowd.

    metres; the middle of the square is (0, 0, 0), y up; we arrive along +z and look to -z
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from newyear_space import F, GOLD, H, ICE, MINT, PALE, PI, ROSE, VIOLET, W, Later, put, smooth, unit

f32 = np.float32
LAMP = np.array([1.00, 0.60, 0.24], f32)
WARM = np.array([1.00, 0.76, 0.44], f32)
COOL = np.array([0.72, 0.86, 1.00], f32)
SQUARE = (-37.0, 37.0, -112.0, 62.0)    # x0, x1, z0, z1
CORE = 1500.0                           # buildings stand as solids inside this radius
PLAIN, PALACE, TOWER, SCREEN, SPIRE = range(5)
PARTY = np.array([GOLD, ROSE, ICE, MINT, VIOLET, [1.0, 0.85, 0.5]], f32)


def river(z):                           # its middle, and half its width
    return 1900 + 700 * np.sin(z / 2600 + 0.4) + 260 * np.sin(z / 900), 230 + 60 * np.sin(z / 1700)


def wet(x, z):
    c, w = river(z)
    return np.abs(x - c) < w


# ── building it ──
def solids(r):
    """Every building as one or more boxes: x0 x1 y0 y1 z0 z1, kind, colours, windows."""
    B = []

    def box(x0, x1, y0, y1, z0, z1, kind=PLAIN, **k):
        d = dict(lit=r.uniform(0.22, 0.62), pu=r.uniform(2.4, 4.2), pv=r.uniform(3.2, 3.9),
                 fill=r.uniform(0.45, 0.85), warm=r.random() < 0.68, crown=-1, glow=0.10, k=len(B))
        d.update(k)
        B.append(((x0, x1, y0, y1, z0, z1), kind, d))

    px, pz, road = 112.0, 96.0, 18.0
    for i in range(-14, 14):
        for j in range(-16, 16):
            bx0, bz0 = i * px + 22 if i >= 0 else (i + 1) * px - 22 - (px - road), j * pz + 9
            bx1, bz1 = bx0 + px - road, bz0 + pz - road
            cx, cz = (bx0 + bx1) / 2, (bz0 + bz1) / 2
            d = np.hypot(cx, cz)
            if d > CORE * (0.62 + 0.38 * r.random() ** 0.6) and abs(cx) > 90 or d > CORE or wet(cx, cz) or wet(bx1, cz):
                continue
            if bx1 > SQUARE[0] - 34 and bx0 < SQUARE[1] + 34 and bz1 > SQUARE[2] - 95 and bz0 < SQUARE[3] + 4:
                continue                # the square and what stands around it
            nx, nz = r.integers(1, 4), r.integers(1, 3)
            for a in range(nx):
                for b in range(nz):
                    x0 = bx0 + (bx1 - bx0) * a / nx + 1.5
                    x1 = bx0 + (bx1 - bx0) * (a + 1) / nx - 1.5
                    z0 = bz0 + (bz1 - bz0) * b / nz + 1.5
                    z1 = bz0 + (bz1 - bz0) * (b + 1) / nz - 1.5
                    tall = 22 + 165 * np.exp(-(np.hypot(cx * 0.8, cz + 380) / 560) ** 2) * r.uniform(0.25, 1.35)
                    h = tall + r.uniform(0, 22)
                    if abs(cx) < 130 and cz > -100:     # low along the avenue we fly down
                        h = min(h, r.uniform(26, 58))
                    look = dict(warm=r.random() < 0.62, lit=r.uniform(0.25, 0.65), pu=r.uniform(2.4, 4.2),
                                pv=r.uniform(3.2, 3.9), fill=r.uniform(0.45, 0.9),
                                crown=r.integers(0, 6) if h > 85 and r.random() < 0.6 else -1)
                    if h > 75 and r.random() < 0.7:     # steps back towards the top
                        s1, s2 = r.uniform(0.5, 0.68), r.uniform(0.78, 0.9)
                        w, e = x1 - x0, z1 - z0
                        box(x0, x1, 0, h * s1, z0, z1, **{**look, "crown": -1})
                        box(x0 + 0.13 * w, x1 - 0.13 * w, h * s1, h * s2, z0 + 0.13 * e, z1 - 0.13 * e, **{**look, "crown": -1})
                        box(x0 + 0.27 * w, x1 - 0.27 * w, h * s2, h, z0 + 0.27 * e, z1 - 0.27 * e, **look)
                    else:
                        box(x0, x1, 0, h, z0, z1, **look)
    x0, x1, z0, z1 = SQUARE
    for side in (-1, 1):                # the old houses around the square, lit from below
        z = z1
        while z > z0 + 6:
            w = r.uniform(21, 31)
            a, b = max(z - w, z0), z - 0.6
            h = r.uniform(27, 39)
            xa, xb = sorted((side * x1, side * (x1 + 26)))
            box(xa, xb, 0, h, a, b, PALACE, lit=0.62, pu=3.3, pv=4.3, fill=0.5, warm=True, glow=0.9)
            if b - a > 17 and r.random() < 0.62:
                xs = sorted((side * (x1 - 0.7), side * x1))
                box(*xs, 9, h - 5, a + 4, b - 4, SCREEN)
            z -= w
    for side in (-1, 1):
        xa, xb = sorted((side * 17.0, side * (x1 + 26)))
        box(xa, xb, 0, 36, z0 - 28, z0 - 2, PALACE, lit=0.62, pu=3.3, pv=4.3, fill=0.5, warm=True, glow=0.9)
        xa, xb = sorted((side * 19.5, side * 34.5))
        box(xa, xb, 10, 31, z0 - 2, z0 - 1.4, SCREEN)
    zc = z0 - 26.0                      # the clock tower
    for half, a, b, kind in ((13, 0, 26, PALACE), (8.5, 26, 66, TOWER), (9.6, 66, 82, SPIRE), (7.2, 82, 92, TOWER)):
        box(-half, half, a, b, zc - half, zc + half, kind, lit=0.8, pu=4.25, pv=5.0, fill=0.4, warm=True, glow=1.0)
    return B, zc


def far_lamps(r):
    """Street lamps of the wide city: every district has its own grid of streets."""
    n = 340
    a, d = r.uniform(0, 2 * PI, n), 27_000 * r.random(n) ** 0.85
    C = np.stack([d * np.cos(a), d * np.sin(a)], 1)
    C[0] = 0
    tree, P, I, K = cKDTree(C), [], [], []
    for i, c in enumerate(C):
        R = np.hypot(*c)
        busy = np.exp(-R / 11_000) * r.uniform(0.45, 1.0) if i else 1.0
        if r.random() < 0.12 and R > 3000:
            busy *= 0.22                # a park, a hill with a few houses
        tint = LAMP if r.random() < 0.72 else WARM * 0.6 + COOL * 0.4
        th, reach = r.uniform(0, PI / 2), 2600
        for way, pitch in ((0, r.uniform(95, 190) / busy ** 0.4), (1, r.uniform(80, 150) / busy ** 0.4)):
            lines = np.arange(-reach, reach, pitch)
            s = np.arange(-reach, reach, 27.0 if R < 9000 else 46.0)
            u, v = np.meshgrid(lines + r.uniform(-20, 20, len(lines)), s)
            big = np.where(np.arange(len(lines)) % 5 == 0, 1.9, 0.75)
            u, v, big = u.ravel(), v.ravel(), np.broadcast_to(big, (len(s), len(lines))).ravel()
            if way:
                u, v = v, u
            p = c + np.stack([u * np.cos(th) - v * np.sin(th), u * np.sin(th) + v * np.cos(th)], 1)
            ok = (tree.query(p)[1] == i) & (r.random(len(p)) < 0.35 + 0.65 * busy) & ~wet(p[:, 0], p[:, 1])
            ok &= np.hypot(p[:, 0], p[:, 1]) > CORE * r.uniform(0.86, 1, len(p))
            P.append(p[ok])
            K.append(np.tile(tint, (ok.sum(), 1)))
            I.append(big[ok] * r.uniform(0.5, 1.2, ok.sum()) * (0.4 + 0.6 * busy))
    P, I, K = np.concatenate(P), np.concatenate(I), np.concatenate(K)
    m = 700_000                         # windows and shops between the streets
    w = np.exp(-np.hypot(*P.T) / 7000)
    q = P[r.choice(len(P), m, p=w / w.sum())] + r.normal(size=(m, 2)) * 13
    ok = ~wet(q[:, 0], q[:, 1]) & (np.hypot(*q.T) > CORE * r.uniform(0.7, 1, m))
    q = q[ok]
    X = np.concatenate([np.stack([P[:, 0], np.full(len(P), 9.0), P[:, 1]], 1),
                        np.stack([q[:, 0], r.uniform(2, 24, len(q)), q[:, 1]], 1)])
    col = np.concatenate([np.where(r.random(len(P))[:, None] < 0.92, K, WARM * 0.5 + COOL * 0.5),
                          np.where(r.random(len(q))[:, None] < 0.75, WARM * [1.0, 0.92, 0.8], COOL)])
    some = r.random(len(col)) < 0.02
    col[some] = PARTY[r.integers(0, 6, some.sum())]
    return X.astype(f32), col.astype(f32), np.concatenate([I, 0.55 * r.random(len(q)) ** 3 + 0.05]).astype(f32)


def roads(r):
    """Cars: each one runs along a line; (start, direction, length, speed, offset, red or white)."""
    A = []

    def lane(a, b, n, speed):
        a, b = np.array(a, float), np.array(b, float)
        L = np.hypot(*(b - a))
        d = (b - a) / L
        side = np.array([-d[1], d[0]])
        for way in (1, -1):
            for off in (3.2, 6.8):
                k = max(int(n / 4), 1)
                o = np.tile(np.concatenate([a + side * off * way, d, [L, speed * way]]), (k, 1))
                A.append(np.column_stack([o, r.random(k) * L, r.uniform(0.75, 1.25, k)]))

    for i in range(-13, 14):
        x = i * 112.0 + (13 if i > 0 else -13 if i < 0 else 0)
        if i:
            lane((x, -1500), (x, 1500), 110, 13)
    lane((0, 72), (0, 9000), 620, 15)
    lane((0, 72), (0, 1500), 300, 9)
    for j in range(-15, 16):
        z = j * 96.0
        if not SQUARE[2] - 60 < z < SQUARE[3]:
            lane((-1500, z), (1500, z), 100, 12)
    for th in np.linspace(0, 2 * PI, 9, endpoint=False) + 0.21:       # motorways out of town
        e = np.array([np.cos(th), np.sin(th)])
        p = e * 1500
        for s in range(1, 9):
            th += r.normal() * 0.12
            q = p + 3000 * np.array([np.cos(th), np.sin(th)])
            lane(p, q, 330, 26)
            p = q
    for z in (-3800, -1100, 900, 3300, 6400):                       # the bridges
        c, w = river(np.float64(z))
        lane((c - w - 500, z), (c + w + 500, z), 130, 16)
    return np.concatenate(A)


def ground_map(r):                      # the light that lies on the streets, 1.5 m per cell
    n, s = 2048, 1.5
    g = np.zeros((n, n), f32)
    X = (np.arange(n) - n / 2) * s
    lamps = []
    for i in range(-13, 14):
        x = i * 112.0 + (13 if i > 0 else -13 if i < 0 else 0)
        z = np.arange(-1500, 1500, 24.0)
        for o in (-8, 8) if i else (-17, 17):
            lamps.append(np.stack([np.full(len(z), x + o), z], 1))
    for j in range(-15, 16):
        x = np.arange(-1500, 1500, 24.0) + 7
        for o in (-8, 8):
            lamps.append(np.stack([x, np.full(len(x), j * 96.0 + o)], 1))
    L = np.concatenate(lamps)
    x0, x1, z0, z1 = SQUARE
    ok = ~((L[:, 0] > x0 - 27) & (L[:, 0] < x1 + 27) & (L[:, 1] > z0 - 60) & (L[:, 1] < z1 + 1))
    ok &= (np.hypot(*L.T) < CORE) & ~wet(L[:, 0], L[:, 1])
    L = L[ok]
    i, j = ((L[:, 1] / s) + n / 2).astype(int), ((L[:, 0] / s) + n / 2).astype(int)
    np.add.at(g, (i, j), 1.0)
    g = gaussian_filter(g, 3.2) * 16 + gaussian_filter(g, 9) * 45
    a = (X[None] > x0) & (X[None] < x1) & (X[:, None] > z0) & (X[:, None] < z1)
    g = g + gaussian_filter(a.astype(f32), 5) * 0.55
    X3 = np.stack([L[:, 0], np.full(len(L), 8.5), L[:, 1]], 1)
    return g, X3.astype(f32)


def build():
    r = np.random.default_rng(27)
    B, zc = solids(r)
    c = dict(zc=zc)
    c["box"] = np.array([b[0] for b in B], f32)
    c["kind"] = np.array([b[1] for b in B])
    for k in ("lit", "pu", "pv", "fill", "warm", "crown", "glow"):
        c[k] = np.array([float(b[2][k]) for b in B], f32)
    c["lamps"], c["lampc"], c["lampi"] = far_lamps(r)
    c["cars"] = roads(r)
    c["map"], near = ground_map(r)
    # lit windows as grains: what a building is when it is too far for its windows
    X, C, I, N = [], [], [], []
    for (x0, x1, y0, y1, z0, z1), kind, d in B:
        if kind == SCREEN:
            continue
        area = 2 * ((x1 - x0) + (z1 - z0)) * (y1 - y0)
        n = int(np.clip(area / 34 * d["lit"], 12, 420))
        s, u = r.integers(0, 4, n), r.random(n)
        y = y0 + (np.floor(r.random(n) * (y1 - y0) / d["pv"]) + 0.5) * d["pv"]
        x = np.where(s < 2, x0 + u * (x1 - x0), np.where(s == 2, x0, x1))
        z = np.where(s >= 2, z0 + u * (z1 - z0), np.where(s == 0, z0, z1))
        X.append(np.stack([x, np.minimum(y, y1 - 1), z], 1))
        N.append(np.select([s == 0, s == 1, s == 2], [(0, 0, -1), (0, 0, 1), (-1, 0, 0)], (1, 0, 0)) if False else
                 np.array([(0, 0, -1), (0, 0, 1), (-1, 0, 0), (1, 0, 0)])[s])
        mix = r.random(n)[:, None] < (0.8 if d["warm"] else 0.25)
        C.append(np.where(mix, WARM, COOL))
        I.append(np.clip(area * d["lit"] / n / 34, 0.4, 3) * r.uniform(0.3, 1.2, n))
    c["win"] = tuple(np.concatenate(a).astype(f32) for a in (X, N, C, I))
    # edges of light: crowns of the towers, cornices of the old houses
    X, C, I = [], [], []
    for (x0, x1, y0, y1, z0, z1), kind, d in B:
        old = kind in (PALACE, TOWER, SPIRE)
        if d["crown"] < 0 and not old and kind != SCREEN:       # roofs seen from above: a rim of lamps, a few lit terraces
            L = 2 * ((x1 - x0) + (z1 - z0))
            n = int(L / 2.6)
            u = r.random(n) * 4
            s, q = u.astype(int), u % 1
            x = np.select([s == 0, s == 1, s == 2], [x0 + q * (x1 - x0), np.full(n, x1), x1 - q * (x1 - x0)], x0)
            z = np.select([s == 0, s == 1, s == 2], [np.full(n, z0), z0 + q * (z1 - z0), np.full(n, z1)], z1 - q * (z1 - z0))
            m = r.integers(5, 26) if r.random() < 0.6 else 3
            X.append(np.concatenate([np.stack([x, np.full(n, y1 + 0.2), z], 1),
                                     np.stack([r.uniform(x0 + 2, x1 - 2, m), np.full(m, y1 + 1.5), r.uniform(z0 + 2, z1 - 2, m)], 1)]))
            C.append(np.concatenate([np.tile(LAMP if d["warm"] else COOL, (n, 1)),
                                     np.tile(PARTY[r.integers(0, 6)] if r.random() < 0.35 else WARM, (m, 1))]))
            I.append(np.concatenate([np.full(n, 0.9), r.uniform(1.2, 3.0, m)]))
            continue
        for y, g in ((y1, 1.0), (y0 + 5.2, 0.5)) if old else ((y1, 1.0), (y1 - 4, 0.6)):
            n = int(2 * ((x1 - x0) + (z1 - z0)) / (0.5 if old else 0.9))
            u = np.linspace(0, 4, n, endpoint=False)
            s, q = u.astype(int), u % 1
            x = np.select([s == 0, s == 1, s == 2], [x0 + q * (x1 - x0), np.full(n, x1), x1 - q * (x1 - x0)], x0)
            z = np.select([s == 0, s == 1, s == 2], [np.full(n, z0), z0 + q * (z1 - z0), np.full(n, z1)], z1 - q * (z1 - z0))
            X.append(np.stack([x, np.full(n, y + 0.1), z], 1))
            C.append(np.tile(WARM if old else PARTY[int(d["crown"])], (n, 1)))
            I.append(np.full(n, g * (0.6 if old else 1.0)))
    for y0, y1, h0 in ((92, 112, 7.2),):                              # the spire of the tower
        for a in np.linspace(0, 2 * PI, 8, endpoint=False) + PI / 8:
            q = np.linspace(0, 1, 260)
            w = h0 * 1.1 * (1 - q) ** 1.15
            X.append(np.stack([w * np.cos(a), y0 + q * (y1 - y0), zc + w * np.sin(a)], 1))
            C.append(np.tile(GOLD * 0.5 + WARM * 0.5, (260, 1)))
            I.append(np.full(260, 0.9))
    c["edge"] = tuple(np.concatenate(a).astype(f32) for a in (X, C, I))
    # the great tree in the square, garlands above the people
    n = 9000
    q = np.sqrt(r.random(n))
    a = r.uniform(0, 2 * PI, n)
    R = 8.2 * q * (0.72 + 0.28 * ((1 - q) * 9 % 1)) * r.uniform(0.86, 1.0, n)
    tree = np.stack([R * np.cos(a), 3 + 23 * (1 - q), -58 + R * np.sin(a)], 1)
    col = np.array([0.05, 0.62, 0.16], f32) * np.ones((n, 1))
    ball = r.random(n) < 0.22
    col[ball] = PARTY[r.integers(0, 6, ball.sum())]
    c["tree"] = tree.astype(f32), col.astype(f32), np.where(ball, 1.9, 0.8).astype(f32), r.uniform(0, 2 * PI, n)
    q = np.linspace(0, 1, 2600)         # its spiral of lamps
    c["spiral"] = np.stack([7.7 * (1 - q) * np.cos(44 * q), 3 + 23 * q, -58 + 7.7 * (1 - q) * np.sin(44 * q)], 1).astype(f32)
    X, C = [], []
    for k, z in enumerate(np.arange(-12, -106, -9.5)):
        q = np.linspace(-1, 1, 56)
        X.append(np.stack([q * x1, 17 + 5.5 * q * q + 1.0 * np.sin(k * 1.7), z + 6 * np.sin(k * 2.1) * q], 1))
        C.append(np.where((np.arange(56) % 3 == 0)[:, None], PARTY[(np.arange(56) // 3 + k) % 6], WARM))
    c["strings"] = np.concatenate(X).astype(f32), np.concatenate(C).astype(f32)
    c["near"] = near
    e = np.random.default_rng(4)
    c["disc"] = e.normal(size=(64, 2)) * 0.5
    return c


# ── the picture ──
def view(X, cam):
    pos, M, cy = cam
    v = (X - pos.astype(f32)) @ M.T.astype(f32)
    z = v[:, 2]
    q = F / np.maximum(z, 1e-2)
    return W / 2 + v[:, 0] * q, cy - v[:, 1] * q, z


def clip(P, near=0.4):                  # a polygon cut at the picture plane
    out = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        if a[2] >= near:
            out.append(a)
        if (a[2] >= near) != (b[2] >= near):
            k = (near - a[2]) / (b[2] - a[2])
            out.append(a + (b - a) * k)
    return np.array(out)


SIDES = np.array([[0, 2, 4, 1, 2, 4, 1, 3, 4, 0, 3, 4], [0, 2, 5, 1, 2, 5, 1, 3, 5, 0, 3, 5],
                  [0, 2, 4, 0, 2, 5, 0, 3, 5, 0, 3, 4], [1, 2, 4, 1, 2, 5, 1, 3, 5, 1, 3, 4],
                  [0, 3, 4, 1, 3, 4, 1, 3, 5, 0, 3, 5]]).reshape(5, 4, 3)     # -z +z -x +x top


def shape(c, cam):
    """Which wall is seen at every pixel, painted from far to near."""
    pos, M, cy = cam
    B = c["box"]
    p = pos.astype(f32)
    near = np.stack([np.clip(p[0], B[:, 0], B[:, 1]), np.clip(p[1], B[:, 2], B[:, 3]), np.clip(p[2], B[:, 4], B[:, 5])], 1)
    d = np.linalg.norm(near - p, axis=1)
    seen = np.stack([p[2] < B[:, 4], p[2] > B[:, 5], p[0] < B[:, 0], p[0] > B[:, 1], p[1] > B[:, 3]], 1)
    V = B[:, SIDES]                     # box, side, corner, xyz
    v = (V - p) @ M.T.astype(f32)
    q = F / np.maximum(v[..., 2], 0.4)
    x, y = W / 2 + v[..., 0] * q, cy - v[..., 1] * q
    front = v[..., 2] > 0.4
    ok = seen & front.any(2) & (x.max(2) > 0) & (x.min(2) < W) & (y.max(2) > 0) & (y.min(2) < H) | (seen & front.any(2) & ~front.all(2))
    img = Image.new("I", (W, H), 0)
    draw = ImageDraw.Draw(img)
    whole = front.all(2)
    for b in np.argsort(-d):
        for s in np.flatnonzero(ok[b]):
            if whole[b, s]:
                P = np.stack([x[b, s], y[b, s]], 1)
            else:
                P = clip(v[b, s])
                if len(P) < 3:
                    continue
                P = np.stack([W / 2 + F * P[:, 0] / P[:, 2], cy - F * P[:, 1] / P[:, 2]], 1)
            draw.polygon([tuple(a) for a in np.clip(P, -2e4, 2e4).tolist()], fill=int(b * 5 + s + 1))
    return np.asarray(img)


def rnd(*k):                            # the same random number for the same window, always
    h = np.uint32(2166136261)
    for a in k:
        h = (h ^ a.astype(np.int64).astype(np.uint32)) * np.uint32(16777619)
        h = h ^ (h >> np.uint32(13))
    h = h * np.uint32(1540483477)
    return ((h ^ (h >> np.uint32(15))) & np.uint32(0xFFFFFF)).astype(f32) / f32(0x1000000)


def paint(c, cam, t, wall, joy, sky):
    """Colour of every wall and street pixel, and the depth of the picture."""
    pos, M, cy = cam
    out = np.zeros((H * W, 3), f32)
    depth = np.full(H * W, 1e9, f32)
    yy, xx = np.mgrid[0:H, 0:W].astype(f32)
    a, b = (xx.ravel() - W / 2) / F, (cy - yy.ravel()) / F
    M4, p = M.astype(f32), pos.astype(f32)
    ray = lambda i: M4[2] + a[i, None] * M4[0] + b[i, None] * M4[1]
    w = wall.ravel()
    i = np.flatnonzero(w)
    if len(i):
        k, s = np.divmod(w[i] - 1, 5)
        B, R = c["box"][k], ray(i)
        ax = np.array([2, 2, 0, 0, 1])[s]
        plane = B[np.arange(len(i)), np.array([4, 5, 0, 1, 3])[s]]
        rr = R[np.arange(len(i)), ax]
        z = np.clip((plane - p[ax]) / np.where(np.abs(rr) < 1e-6, 1e-6, rr), 0.3, 2e4)
        X = np.clip(p + R * z[:, None], B[:, [0, 2, 4]], B[:, [1, 3, 5]])       # pixels on the rim stay on the wall
        depth[i] = z
        u = np.where(ax == 0, X[:, 2] - B[:, 4], X[:, 0] - B[:, 0])
        wide = np.where(ax == 0, B[:, 5] - B[:, 4], B[:, 1] - B[:, 0])
        v, tall = X[:, 1] - B[:, 2], B[:, 3] - B[:, 2]
        kind, top = c["kind"][k], ax == 1
        n = np.maximum(np.round(wide / c["pu"][k]), 1)
        pu, pv = wide / n, c["pv"][k]
        cu, cv = np.floor(u / pu), np.floor(v / pv)
        fu, fv = u / pu - cu, v / pv - cv
        px = z / F / np.maximum(np.abs(rr) / np.linalg.norm(R, axis=1), 0.12)      # metres per pixel, across
        soft_u, soft_v = np.clip(px / pu, 0.02, 1), np.clip(z / F / pv, 0.02, 1)
        half_u, half_v = c["fill"][k] / 2, 0.31
        pane = np.clip((half_u - np.abs(fu - 0.5)) / soft_u + 0.5, 0, 1) * np.clip((half_v - np.abs(fv - 0.5)) / soft_v + 0.5, 0, 1)
        shop = (v < 4.6) & (B[:, 2] < 1) & (kind != SCREEN)
        q = rnd(k, s, cu, cv)
        q2 = rnd(cu, k, cv + 77, s)
        on = (q < c["lit"][k]) * (0.25 + 1.1 * q2 * q2)
        clear = smooth((pv * F / z - 3.0) / 5.0)                      # far away the grains take over
        tone = np.where((rnd(k, cv, cu + 9) < np.where(c["warm"][k] > 0, 0.85, 0.2))[:, None], WARM, COOL)
        col = tone * (pane * on * clear * 0.95)[:, None]
        # the street lights up the lowest floors; the sky above gives a trace of blue
        g = c["glow"][k]
        base = np.exp(-X[:, 1] / 16) * 0.16 + 0.010
        rib = 0.75 + 0.25 * (np.abs(fu - 0.5) > 0.40)
        col += LAMP * (base * rib * (1 - 0.6 * pane))[:, None] + np.array([0.010, 0.016, 0.034], f32)
        old = (kind == PALACE) | (kind == TOWER) | (kind == SPIRE)
        wash = g * (0.10 + 0.46 * np.exp(-v / (0.45 * tall)) + 0.10 * np.exp(-((v % 13) / 2.0)))
        rib = 0.45 + 0.55 * smooth((np.abs(fu - 0.5) - 0.27) / 0.12)
        col += np.where(old & ~top, wash * rib * (1 - 0.8 * pane), 0)[:, None] * np.array([1.0, 0.62, 0.30], f32)
        near = shop & ~top
        col[near] = col[near] * 0.4 + (WARM * (0.35 + 0.75 * rnd(k, np.floor(u / 6.5), s))[:, None] *
                                       (np.clip(np.abs((u / 6.5) % 1 - 0.5) * -14 + 6.4, 0, 1) * (v < 3.9))[:, None])[near]
        col[top] = np.array([0.012, 0.014, 0.024], f32) + LAMP * 0.022
        m = np.flatnonzero((kind == SCREEN) & ~top)
        if len(m):                      # giant screens: slow waves of colour, dots of light
            U, V = u[m] / 6, X[m, 1] / 6
            h = (0.5 + 0.5 * np.sin(1.3 * U + 0.9 * np.sin(V * 1.1 + 1.4 * t) + 2.0 * t + k[m])) * 5.999
            h = np.where(rnd(k[m], k[m] * 0) < 0.5, h, 5.999 - h)
            j = h.astype(int)
            wave = PARTY[j] * (1 - h % 1)[:, None] + PARTY[(j + 1) % 6] * (h % 1)[:, None]
            dot = 0.62 + 0.38 * np.cos(2 * PI * u[m] / 0.55) * np.cos(2 * PI * v[m] / 0.55) * np.clip(1.2 - 5 * z[m] / F, 0, 1)
            col[m] = wave * (dot * (0.75 + 0.35 * joy))[:, None]
        m = np.flatnonzero((kind == SPIRE) & (s == 1))
        if len(m):                      # the clock
            x, y = X[m, 0], X[m, 1] - 74.0
            r, th = np.hypot(x, y), np.arctan2(x, y)
            e = 1.3 * z[m] / F
            line = lambda d, w: np.clip((w - d) / e + 0.5, 0, 1)
            face = line(r, 6.7)
            mark = line(np.abs((th / (PI / 6) + 0.5) % 1 - 0.5) * PI / 6 * r, 0.22) * (r > 5.0) * (r < 6.2)
            left = c["left"]            # seconds to midnight
            hand = 0
            for ang, L, wd in ((-2 * PI * left / 60, 5.6, 0.16), (-2 * PI * left / 3600, 5.0, 0.30), (-2 * PI * left / 43200, 3.3, 0.42)):
                al, ac = x * np.sin(ang) + y * np.cos(ang), x * np.cos(ang) - y * np.sin(ang)
                hand = np.maximum(hand, line(np.abs(ac), wd) * (al > -0.8) * (al < L))
            ink = np.maximum(np.maximum(mark, hand), line(np.abs(r - 6.5), 0.25))
            disc = np.array([1.0, 0.86, 0.58], f32) * (1.0 * (1 - 0.93 * ink))[:, None]
            col[m] = col[m] * (1 - face)[:, None] + disc * face[:, None]
        if sky is not None:             # fireworks throw their colour on the walls
            turned = np.where(top, 0.9, np.where(s == 1, 0.35, 0.65))
            col += sky * (0.10 * turned * (0.4 + 0.6 * smooth(X[:, 1] / 60)))[:, None]
        haze = np.exp(-z / 9000)[:, None]
        out[i] = col * haze
    i = np.flatnonzero((w == 0) & (M4[2, 1] + a * M4[0, 1] + b * M4[1, 1] < -1e-4))
    if len(i):
        R = ray(i)
        z = -p[1] / R[:, 1]
        depth[i] = z
        X, Z = p[0] + R[:, 0] * z, p[2] + R[:, 2] * z
        n = c["map"].shape[0]
        gx, gz = X / 1.5 + n / 2, Z / 1.5 + n / 2
        ok = (gx > 0) & (gx < n - 1) & (gz > 0) & (gz < n - 1)
        g = np.zeros(len(i), f32)
        g[ok] = c["map"][gz[ok].astype(int), gx[ok].astype(int)]
        g = g * float(0.17 + 0.36 * smooth((p[1] - 60) / 900))
        sq = (X > SQUARE[0]) & (X < SQUARE[1]) & (Z > SQUARE[2]) & (Z < SQUARE[3])
        fine = np.clip(1.5 - z / 260, 0, 1)                           # paving stones, only up close
        joint = np.maximum(np.abs(X / 3 % 1 - 0.5), np.abs(Z / 3 % 1 - 0.5)) > 0.47
        g = g * np.where(sq, 1 - 0.5 * joint * fine, 1)
        col = LAMP * g[:, None]
        water = wet(X, Z)
        col[water] = np.array([0.004, 0.010, 0.024], f32)
        town = np.exp(-np.hypot(X, Z) / 9000) * 0.030 * ~water
        col += LAMP * town[:, None]
        if sky is not None:
            col += sky * (0.05 * sq)[:, None]
        out[i] = col * np.exp(-z / 16000)[:, None]
    return out.reshape(H, W, 3), depth.reshape(H, W)


def grains(img, X, col, light, cam, depth, size=0.0, disc=None, slack=0.006):
    """Lamps and windows: grains of light, hidden when something stands in front of them."""
    x, y, z = view(X, cam)
    ok = (z > 0.5) & (x > 1) & (x < W - 2) & (y > 1) & (y < H - 2)
    x, y, z = x[ok], y[ok], z[ok]
    seen = z < depth[y.astype(int), x.astype(int)] * (1 + slack) + 0.5
    x, y, z, light = x[seen], y[seen], z[seen], light[ok][seen]
    col = np.broadcast_to(col, (len(ok), 3))[ok][seen]
    if size:                            # close lamps are small discs of many grains
        r = size * F / z
        big = r > 1.3
        put(img, x[~big], y[~big], col[~big], light[~big])
        j = np.flatnonzero(big)
        if len(j):
            m = np.clip((r[j] ** 2 * 1.6).astype(int), 3, 64)
            k = np.repeat(j, m)
            o = np.arange(len(k)) - np.repeat(np.cumsum(m) - m, m)
            put(img, x[k] + disc[o, 0] * r[k], y[k] + disc[o, 1] * r[k], col[k], light[k] * np.repeat(np.clip(2.6 * r[j] ** 2 / m, 0.5, 1.5), m) * 0.7)
        return
    put(img, x, y, col, light)


def lamp_light(X, pos, k, power=0.45):  # an eye that gets used to the dark: far lamps stay visible
    d = np.linalg.norm(X - pos.astype(f32), axis=1)
    return k * np.clip((9000 / np.maximum(d, 1)) ** power, 0, 5) * np.exp(-d / 26_000)


def draw_city(img, c, cam, t, joy=0.0, sky=None):
    """Adds the whole city to img; returns the depth of the picture."""
    pos = cam[0]
    wall = shape(c, cam)
    col, depth = paint(c, cam, t, wall, joy, sky)
    solid = depth < 1e8
    img[solid] = 0
    img += col
    late = Later(img)
    high = float(smooth((pos[1] - 60) / 500))
    if pos[1] > 25:
        grains(late, c["lamps"], c["lampc"], lamp_light(c["lamps"], pos, (2.6 + 2.0 * smooth((pos[1] - 300) / 1500)) * c["lampi"]), cam, depth)
    q = c["cars"]                       # cars: white towards us, red away
    s = (q[:, 6] + q[:, 5] * q[:, 7] * t) % q[:, 4]
    X = np.stack([q[:, 0] + q[:, 2] * s, np.full(len(q), 0.8), q[:, 1] + q[:, 3] * s], 1).astype(f32)
    go = np.sign(q[:, 5])[:, None] * q[:, 2:4]
    to = pos[[0, 2]] - X[:, [0, 2]]
    white = (np.sum(go * to, 1) > 0)[:, None]
    ok = ~wet(X[:, 0], X[:, 2]) | (np.abs(q[:, 3]) < 1e-6)
    ok &= ~((X[:, 0] > -80) & (X[:, 0] < 80) & (X[:, 2] > -170) & (X[:, 2] < 66))
    kc = np.where(white, np.array([1.0, 0.93, 0.80], f32), np.array([1.0, 0.10, 0.05], f32))
    li = lamp_light(X, pos, 0.75) * np.where(np.hypot(X[:, 0], X[:, 2]) > CORE * 1.1, 0.45, 1) * np.where(white[:, 0], 1.0, 0.85)
    for o in (-0.7, 0.7):
        Y = X + np.stack([-q[:, 3] * o, 0 * o * q[:, 3], q[:, 2] * o], 1).astype(f32)
        grains(late, Y[ok], kc[ok], li[ok] * 0.7, cam, depth, 0.38, c["disc"])
    X, N, C, I = c["win"]
    to = pos.astype(f32) - X
    d = np.linalg.norm(to, axis=1)
    face = np.sum(to * N, 1) / d
    far = 1 - smooth((3.5 * F / d - 3.0) / 5.0)
    ok = (face > 0.02) & (far > 0.02)
    grains(late, X[ok] + N[ok] * 0.3, C[ok], (I * far * np.clip(face * 2, 0, 1) * np.clip((1500 / d) ** 0.8, 0.75, 1.9))[ok] * 0.8, cam, depth)
    X = c["near"]
    grains(late, X, LAMP, lamp_light(X, pos, 0.75 + 1.3 * high), cam, depth, 0.30, c["disc"])
    X, C, I = c["edge"]
    d = np.linalg.norm(X - pos.astype(f32), axis=1)
    grains(late, X, C, I * np.clip(700 / d, 0.14, 1.3), cam, depth, 0.16, c["disc"], slack=0.01)
    if pos[1] < 900:
        X, C, I, f = c["tree"]
        tw = 0.55 + 0.45 * np.sin(5 * t + 3 * f)
        d = np.linalg.norm(X.mean(0) - pos)
        k = np.clip((150 / d) ** 1.2, 0.02, 1.6)
        grains(late, X, C, I * tw * k, cam, depth, 0.10, c["disc"])
        grains(late, c["spiral"], WARM, 0.8 * k * (0.7 + 0.3 * np.sin(9 * t + np.arange(2600) * 0.09)), cam, depth, 0.09, c["disc"])
        X, C = c["strings"]
        d = np.linalg.norm(X - pos.astype(f32), axis=1)
        grains(late, X, C, np.clip(90 / d, 0.03, 1.5) * (0.75 + 0.25 * np.sin(4 * t + np.arange(len(X)))), cam, depth, 0.13, c["disc"])
    late.flush()
    return depth
