"""V8 kapağının net çizimi: aynı motor, bu kez dolu yüzeylerden.

Videoda motor 180.000 seçik taneyle durur; kapakta ise aynı parçalar (v8_model)
üçgen yüzey olarak kurulur, arkada kalan kenarlar silinir ve görünen kenarlar sık
dizilmiş ince taneyle çizilir. Yazı düzeni kapak.py'nin aynısıdır.

    python v8_kapak.py        (~1,5 dk) → cikti/kapak/v8_kapak.png + v8_izgara.png
"""

import contextlib
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import Delaunay

import kapak
import v8
import v8_model as M
import v8_time as C

W, H, SS = 1080, 1920, 3
FPX, CY = 1250.0, 880.0                 # videonun merceği
PI = np.pi
_faces = []                             # son kurulan yüzeyin üçgenleri


# ── yüzeyler: v8_model'in kurucularının üçgenli karşılıkları ──
def grid(a, b, wrap=True):              # a x b noktalı ağın üçgenleri
    i, j = np.meshgrid(np.arange(a - 1), np.arange(b if wrap else b - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    k = (j + 1) % b
    p, q, r, s = i * b + j, i * b + k, (i + 1) * b + j, (i + 1) * b + k
    return np.r_[np.c_[p, q, r], np.c_[q, s, r]]


def done(P, F):
    _faces.append(F)
    return P, np.zeros_like(P), np.zeros(len(P))


def lathe(profile, n, edges=0.25):
    q = np.asarray(profile, float)
    m = 72
    a = np.arange(m) * 2 * PI / m
    P = np.stack([np.outer(q[:, 0], np.cos(a)), np.repeat(q[:, 1:], m, 1),
                  np.outer(q[:, 0], np.sin(a))], -1)
    return done(P.reshape(-1, 3), grid(len(q), m))


def extrude(poly, z0, z1, n, holes=(), edges=0.3, caps=0.5, corner=20):
    poly = np.asarray(poly, float)
    size = np.ptp(poly, axis=0).max()
    out = []
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / (size / 40))))
        out.append(a + (b - a) * (np.arange(k) / k)[:, None])
    loops = [np.concatenate(out)] + [M.circle(r, 40, x, y) for x, y, r in holes]
    lo, hi = poly.min(0), poly.max(0)
    g = np.stack(np.meshgrid(*[np.linspace(lo[k], hi[k], 24)[1:-1] for k in (0, 1)]), -1).reshape(-1, 2)
    keep = M.inside(poly, *g.T)
    rim = np.concatenate(loops)
    keep &= np.min(np.linalg.norm(g[:, None] - rim[None], axis=2), 1) > size / 90
    q = np.r_[rim, g[keep]]
    T = Delaunay(q).simplices
    c = q[T].mean(1)
    ok = M.inside(loops[0], *c.T)
    for h in loops[1:]:
        ok &= ~M.inside(h, *c.T)
    T, m = T[ok], len(q)
    F, at = [T, T + m], 0
    for h in loops:                     # yan duvarlar
        i = np.arange(len(h))
        j = (i + 1) % len(h)
        F += [np.c_[i, j, i + m] + at, np.c_[j, j + m, i + m] + at]
        at += len(h)
    return done(np.r_[np.c_[q, np.full(m, z0)], np.c_[q, np.full(m, z1)]], np.concatenate(F))


def pipe(line, radius, n, rings=0):
    radius = np.broadcast_to(np.asarray(radius, float), (len(line),))
    _, a, b = M.frame(line)
    w = np.arange(40) * 2 * PI / 40
    P = line[:, None] + radius[:, None, None] * (a[:, None] * np.cos(w)[:, None]
                                                 + b[:, None] * np.sin(w)[:, None])
    return done(P.reshape(-1, 3), grid(len(line), 40))


class Mesh(M.Pool):                     # aynı parçalar; tane yerine köşe noktaları
    def __init__(self):
        self.faces, self.own, self.count, self.row = [], [], 0, 0
        eski = M.lathe, M.extrude, M.pipe
        M.lathe, M.extrude, M.pipe = lathe, extrude, pipe
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                super().__init__(180_000)
        except AssertionError:          # gaz payı kalmaz: burada gerekmiyor
            pass
        finally:
            M.lathe, M.extrude, M.pipe = eski
        q = [np.concatenate(k) for k in zip(*self.rows)]
        self.P, self.N, self.glow, self.kind, self.idx, self.sub, self.edge = q
        self.n = len(self.P)
        self.at = {k: np.flatnonzero(self.kind == k) for k in range(11)}
        self.r = np.full((self.n, 8), 0.5)
        self.F, self.own = np.concatenate(self.faces), np.concatenate(self.own)

    def add(self, kind, geo, idx=0, glow=1.0, edge=1.7, sub=0):
        if kind == M.SPRING:            # yay teli
            c = geo[0]
            b = np.arange(8) * PI / 4
            k = 1 + 0.012 / 0.062 * np.cos(b)
            P = np.stack([c[:, :1] * k, c[:, 1:2] + 0.012 / 0.32 * np.sin(b), c[:, 2:] * k], -1)
            geo = done(P.reshape(-1, 3), grid(len(c), 8))
        elif kind == M.CHAIN:           # zincir baklaları
            a = np.arange(16) * PI / 8
            P, F = [], []
            for z in (-0.03, 0.03):
                for j in range(M.LINKS):
                    m = len(P) * 17
                    P.append(np.c_[(j + np.r_[0.5, 0.5 + 0.48 * np.cos(a)]) / M.LINKS,
                                   np.r_[0, 0.04 * np.sin(a)], np.full(17, z)])
                    F.append(np.c_[np.zeros(16, int), 1 + np.arange(16), 1 + (np.arange(16) + 1) % 16] + m)
            geo = done(np.concatenate(P), np.concatenate(F))
        if not _faces:                  # yalnız çizgi olan halkalar: delikler zaten yüzeyde var
            return
        F = _faces.pop()
        super().add(kind, geo, idx, glow, edge, sub)
        self.faces.append(F + self.count)
        self.own.append(np.full(len(F), self.row))
        self.count += len(geo[0])
        self.row += 1


# ── ekran ──
class Eye:
    def __init__(self, yaw, pitch, d, aim):
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        self.R = np.array([[cy, 0, sy], [sy * sp, cp, -cy * sp], [-sy * cp, sp, cy * cp]])
        self.d, self.aim = d, np.asarray(aim, float)

    def __call__(self, X):              # piksel x, y (büyütülmüş) ve derinlik
        q = (X - self.aim) @ self.R.T
        z = q[:, 2] + self.d
        s = FPX / z
        return np.stack([(W / 2 + q[:, 0] * s) * SS, (CY - q[:, 1] * s) * SS, z], 1)


def split(V, F, limit=14):              # ekranda uzun duran üçgenleri ikiye böle böle küçült
    T, own = V[F], np.arange(len(F))
    keep_t, keep_o = [], []
    while len(T):
        e = np.linalg.norm(T[:, [1, 2, 0], :2] - T[:, :, :2], axis=2)
        big = e.max(1) > limit
        keep_t.append(T[~big])
        keep_o.append(own[~big])
        T, own, k = T[big], own[big], e[big].argmax(1)
        i = np.arange(len(T))
        a, b, c = T[i, k], T[i, (k + 1) % 3], T[i, (k + 2) % 3]
        m = (a + b) / 2                 # 1/z ekranda doğrusaldır: üçüncü sütun 1/z taşır
        T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
        own = np.r_[own, own]
    return np.concatenate(keep_t), np.concatenate(keep_o)


def raster(V, F):                       # en yakın üçgen ve derinliği, her piksel için
    w, h = W * SS, H * SS
    zb, tb = np.full(w * h, np.inf, np.float32), np.full(w * h, -1, np.int32)
    V = np.c_[V[:, :2], 1 / V[:, 2]]
    T, name = split(V, F)
    lo = np.floor(T[..., :2].min(1)).astype(int)
    hi = np.ceil(T[..., :2].max(1)).astype(int)
    span = (hi - lo).max(1) + 1
    see = (hi[:, 0] >= 0) & (lo[:, 0] < w) & (hi[:, 1] >= 0) & (lo[:, 1] < h)
    area = ((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1])
            - (T[:, 2, 0] - T[:, 0, 0]) * (T[:, 1, 1] - T[:, 0, 1]))
    see &= np.abs(area) > 1e-6
    size = 2
    while True:
        pick = np.flatnonzero(see & (span <= size) & (span > (size // 2 if size > 2 else 0)))
        gx, gy = [q.ravel() for q in np.meshgrid(np.arange(size), np.arange(size))]
        step = max(1, 3_000_000 // size ** 2)
        for s in range(0, len(pick), step):
            i = pick[s:s + step]
            t, A = T[i], area[i][:, None]
            x, y = lo[i, 0][:, None] + gx, lo[i, 1][:, None] + gy
            px, py = x + 0.5, y + 0.5
            e = lambda a, b: ((t[:, b, 0] - t[:, a, 0])[:, None] * (py - t[:, a, 1][:, None])
                              - (t[:, b, 1] - t[:, a, 1])[:, None] * (px - t[:, a, 0][:, None])) / A
            w0, w1, w2 = e(1, 2), e(2, 0), e(0, 1)
            ok = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            r, c = np.nonzero(ok)
            z = 1 / (w0[r, c] * t[r, 0, 2] + w1[r, c] * t[r, 1, 2] + w2[r, c] * t[r, 2, 2])
            pix = y[r, c] * w + x[r, c]
            near = z < zb[pix]
            pix, z, r = pix[near], z[near], r[near]
            o = np.argsort(-z, kind="stable")
            zb[pix[o]], tb[pix[o]] = z[o], name[i[r[o]]]
        if size >= span[see].max():
            return zb.reshape(h, w), tb.reshape(h, w)
        size *= 2


def lines(z, t, N, own, jump=0.045, bend=0.86):
    """Dış hat (1) ve iç kırım (2) maskeleri; çizgi öndeki yüzeyin üstüne düşer."""
    out, fold = np.zeros(z.shape, bool), np.zeros(z.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(0, z.shape[0] - dy), slice(max(0, -dx), z.shape[1] - max(0, dx)))
        b = (slice(dy, None), slice(max(0, dx), z.shape[1] + min(0, dx)))
        za, zb, ta, tb = z[a], z[b], t[a], t[b]
        ne = np.flatnonzero((ta != tb).ravel())
        A, B = ta.ravel()[ne], tb.ravel()[ne]
        dz = np.nan_to_num(np.abs(za.ravel()[ne] - zb.ravel()[ne]), nan=0, posinf=9)
        cut = (dz > jump) | (A < 0) | (B < 0)
        part = own[A] != own[B]
        crease = ~cut & (part | (np.abs(np.sum(N[A] * N[B], 1)) < bend))
        front = za.ravel()[ne] <= zb.ravel()[ne]
        for mask, sel in ((out, cut), (fold, crease)):
            for pos, side in ((a, front), (b, ~front)):
                view = mask[pos]
                r, c = np.unravel_index(ne[sel & side], za.shape)
                view[r, c] = True
    return out, fold


def small(a):                           # büyük resimden 1080x1920'ye
    return a.reshape(H, SS, W, SS, -1).mean((1, 3))


KARE = 27.4833, (3.1506, -0.405, 7.8, (0.0, 0.85, 0.0))    # an ve bakış: arkadan, V'nin içine


def surfaces(T, view=None, fire=4):
    t0 = time.time()
    eye = Eye(*(view or v8.camera(T)))
    theta = float(C.theta(T))
    look = dict(power=1.0, hot=v8.ease(float(C.rpm(T)), 3800, 7800))
    mesh = Mesh()
    X, _, colour, _, _ = M.pose(mesh, np.full(mesh.n, theta), T, **look)
    V, F, own = eye(X), mesh.F, mesh.own
    N = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    toward = (eye.aim - eye.d * eye.R[2]) - X[F].mean(1)
    N *= np.where(np.sum(N * toward, 1) < 0, -1, 1)[:, None]
    lamp = -0.75 * eye.R[2] + 0.55 * eye.R[1] - 0.4 * eye.R[0]
    shade = np.clip(N @ (lamp / np.linalg.norm(lamp)), 0, 1)
    tone = colour[F].mean(1)
    kind, sub = mesh.kind[F[:, 0]], mesh.sub[F[:, 0]]
    ghost = kind == M.GHOST
    layers = [(~ghost, 1.0, 0.62, 0.20, 4, 0.045), (ghost & (sub == 1), 0.42, 0.25, 0.0, 3, 0.045),
              (ghost & (sub == 2), 0.8, 0.5, 0.15, 3, 0.045), (ghost & (sub == 3), 0.20, 0.20, 0, 3, 0.2),
              (ghost & (sub == 4), 0.26, 0.20, 0, 3, 0.2), (ghost & (sub == 5), 0.24, 0.24, 0, 3, 0.2)]
    def trace(q):
        ids = np.flatnonzero(q[0])
        z, t = raster(V, F[ids])
        t = np.where(t >= 0, ids[t], -1)
        out, fold = lines(z, t, N, own, q[5])
        L = np.maximum(q[1] * maximum_filter(out, q[4]), q[2] * maximum_filter(fold, max(2, q[4] - 1)))
        zl = maximum_filter(np.where(np.isfinite(z), z, 0).astype(np.float32), 5)
        far = np.clip((zl - (eye.d - 2.4)) / 4.8, 0, 1)         # uzaktaki parça daha sönük
        return z, t, (L * (1 - 0.62 * far)).astype(np.float32), zl, far, maximum_filter(t, 5)

    with ThreadPoolExecutor(6) as run:
        drawn = list(run.map(trace, layers))
    print(f"yüzeyler {time.time() - t0:.0f} sn", flush=True)
    # ateş ve hava: videodaki gaz taneleri, daha sık
    with contextlib.redirect_stdout(io.StringIO()):
        pool = M.Pool(180_000 * fire)
    X, B, colour, _, _ = M.pose(pool, np.full(pool.n, theta), T, **look)
    i = np.r_[pool.at[M.GAS], pool.at[M.SPARK]]
    i = i[X[i, 1] < 3.7]                # boruların üstündeki hava yazının arkasına düşmesin
    return dict(layers=layers, drawn=drawn, tone=tone, shade=shade, fire=fire,
                gas=(eye(X[i]), B[i], colour[i]))


def paint(tone, shade, layers, drawn, gas, fire):
    rng = np.random.default_rng(4)
    acc = np.zeros((H, W, 3), np.float32)
    front = None
    for (_, _, _, body, _, _), (z, t, L, zl, far, who) in zip(layers, drawn):
        tt = np.where(t >= 0, t, 0)
        tint = np.where((t >= 0)[..., None], tone[tt], tone[np.maximum(who, 0)]).astype(np.float32)
        pale = np.array([0.50, 0.77, 1.0], np.float32)
        blue = np.clip(1 - np.abs(tint - M.BLUE).sum(-1, keepdims=True) * 2, 0, 1)
        tint = tint * (1 - 0.65 * blue) + pale * 0.65 * blue
        # taneler: çizgide omuz omuza, yüzeyde ışığa göre seyrek
        seed = rng.random(z.shape, np.float32)
        ink = L * (0.45 + 0.75 * (seed < 0.8))
        if body:
            ink += (seed < body * (0.05 + shade[tt] ** 1.8) * (t >= 0) * (1 - 0.6 * far)) * 1.1 * (L < 0.05)
        if front is None:
            front = z
        else:                           # öndeki dolu parça bunu kapatır
            ink = ink * np.where(zl > front + 0.05, 0.12, 1.0)
        acc += small(ink[..., None] * tint) * 2.3
    P, B, colour = gas
    x, y = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int)
    ok = (x >= 0) & (x < W * SS - 1) & (y >= 0) & (y < H * SS - 1)
    x, y, P, B, colour = x[ok], y[ok], P[ok], B[ok], colour[ok]
    vis = np.where(P[:, 2] > front[y, x] + 0.03, 0.0, 1.0)
    g = np.zeros((H * SS, W * SS, 3), np.float32)
    glow = (np.minimum(B, 4) * vis)[:, None] * colour
    for dx in (0, 1):
        for dy in (0, 1):
            np.add.at(g, (y + dy, x + dx), glow)
    g = small(g) * (11.0 / fire)
    soft = lambda a, r: gaussian_filter(a, (r, r, 0))
    acc = acc + g + 0.10 * soft(acc, 3) + 0.35 * soft(g, 9)
    # egzoz boruları komut satırına değmeden söner; ortadaki volan tam kalır
    yy, xx = np.mgrid[:H, :W]
    yan = np.clip((np.abs(xx - W / 2) - 235) / 30, 0, 1)
    acc *= (1 - yan * np.clip((yy - 1270) / 110, 0, 1))[..., None]
    rgb = 1 - np.exp(-1.5 * acc)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def draw(T, view=None):
    return paint(**surfaces(T, view))


def main():
    yol = kapak.OUT / "kapak" / "v8_kapak.png"
    img = kapak.kapak(draw(*KARE), "v8", "V8", "", "010")
    img.save(yol)
    kapak.izgara(img).save(yol.with_name("v8_izgara.png"))
    print("kapak:", yol)


if __name__ == "__main__":
    main()
