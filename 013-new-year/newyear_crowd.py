"""Thousands of people in the square. They shout the last seconds, then they jump.

The jump is a real one (motion capture); the arms, the phones and the hats are written here.
Every person is a dark figure drawn from far to near, with grains of light along the outline.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from newyear_space import F, GOLD, H, PALE, PI, W, Later, put, smooth, unit
from newyear_city import PARTY, SQUARE, WARM, f32, view

_j = json.loads((Path(__file__).parent / "newyear_jump.json").read_text())
JUMP = np.array(_j["poses"], f32)       # 48 moments, 12 joints, metres; the back is towards +z
HEAD, NECK, LS, RS, LH, RH, LK, RK, LA, RA, LF, RF, LE, RE, LW, RW = range(16)
LIMBS = [(LH, LK, 0.085), (RH, RK, 0.085), (LK, LA, 0.062), (RK, RA, 0.062), (LS, LE, 0.062), (RS, RE, 0.062),
         (LE, LW, 0.050), (RE, RW, 0.050)]


def people():
    r = np.random.default_rng(12)
    x0, x1, z0, z1 = SQUARE
    s = 1.02
    gx, gz = np.meshgrid(np.arange(x0 + 1.5, x1 - 1, s), np.arange(z0 + 3, z1 - 2.0, s))
    X = np.stack([gx.ravel(), gz.ravel()], 1) + r.uniform(-0.34, 0.34, (gx.size, 2))
    X = X[(np.hypot(X[:, 0], X[:, 1] + 58) > 9.5) & (r.random(len(X)) < 0.90)]
    n = len(X)
    dark = np.array([(0.10, 0.13, 0.24), (0.20, 0.07, 0.08), (0.08, 0.16, 0.15), (0.17, 0.13, 0.09), (0.12, 0.12, 0.14),
                     (0.24, 0.17, 0.08), (0.10, 0.10, 0.20), (0.22, 0.20, 0.19)])
    return dict(at=X.astype(f32), yaw=r.normal(0, 0.28, n), size=r.normal(1.0, 0.065, n).clip(0.80, 1.14),
                ph=r.random(n), rate=r.uniform(0.62, 0.78, n), me=r.random((n, 8)).astype(f32),
                coat=dark[r.integers(0, 8, n)] * r.uniform(0.7, 1.4, (n, 1)), hat=r.integers(0, 6, n),
                phone=r.random(n) < 0.17, u=r.random((n, 150)).astype(f32))


def pose(c, i, t):
    """Joints (n, 16, 3) of the people i, t seconds after midnight (negative: still counting)."""
    me, n = c["me"][i], len(i)
    joy = smooth((t - 0.25 * me[:, 0]) / 0.35) if t > 0 else np.zeros(n)
    wild = joy * np.where(me[:, 1] < 0.78, 0.55 + 0.6 * me[:, 2], 0.12)
    k = ((c["ph"][i] * 0.35 + t / c["rate"][i] / 2) % 1) * 48
    a, q = k.astype(int) % 48, (k % 1)[:, None, None]
    J = JUMP[a] * (1 - q) + JUMP[(a + 1) % 48] * q
    rest = JUMP[0].copy()
    rest[:, 1] += 0.02
    sway = 0.03 * np.sin(2.2 * t + 6 * me[:, 3])
    beat = np.exp(-((t % 1.0)) / 0.22) if t < 0 else 0.0            # the shout: everybody bounces on the second
    J = rest + (J - rest) * wild[:, None, None]
    J[:, :4, 0] += sway[:, None]
    J[:, :4, 1] -= (0.035 * beat * me[:, 4])[:, None]
    out = np.empty((n, 16, 3), f32)
    out[:, :12] = J
    for s, sh, el, wr, m in ((-1, LS, LE, LW, 5), (1, RS, RE, RW, 6)):
        # up: 0 hangs, 1 straight up
        before = np.where(me[:, m] > 0.62, 0.62 + 0.30 * beat, 0.10)
        after = np.where(me[:, m] > 0.16, 0.80 + 0.16 * np.sin(2 * PI * t / c["rate"][i] + 6 * me[:, 7]), 0.35)
        up = before * (1 - joy) + after * joy
        if m == 6:
            up = np.where(c["phone"][i], 0.74 + 0.03 * np.sin(3 * t + 9 * me[:, 0]), up)
        lift = PI * (0.03 + 0.93 * up)
        side = (0.55 + 0.55 * me[:, 7]) * np.where(m == 5, -1, 1) * -1
        fwd = -0.35 - 0.2 * me[:, 3]
        wave = 0.22 * joy * np.sin(2 * PI * t * 1.3 + 7 * me[:, m])
        d = unit(np.stack([np.sin(lift) * side * 0.9 + 0.38 * side * (up > 0.3) + 0.08 * side, -np.cos(lift), np.sin(lift) * fwd * 0.7], 1))
        bend = lift + (PI * 0.97 - lift) * 0.55 * (up > 0.3)
        e = unit(np.stack([np.sin(bend) * side * 0.4 + 0.22 * side * (up > 0.3) + wave, -np.cos(bend), np.sin(bend) * fwd * 1.2 - 0.05], 1))
        out[:, el] = out[:, sh] + 0.29 * d
        out[:, wr] = out[:, el] + 0.33 * e
    out *= c["size"][i][:, None, None].astype(f32)
    ca, sa = np.cos(c["yaw"][i])[:, None], np.sin(c["yaw"][i])[:, None]
    x, z = out[..., 0] * ca + out[..., 2] * sa, -out[..., 0] * sa + out[..., 2] * ca
    out[..., 0], out[..., 2] = x + c["at"][i, 0:1], z + c["at"][i, 1:2]
    return out


def draw(img, depth, c, cam, t, sky, r_disc):
    """The crowd over the picture. sky: the colour the fireworks throw down now."""
    pos = cam[0]
    base = np.stack([c["at"][:, 0], np.full(len(c["at"]), 1.2, f32), c["at"][:, 1]], 1)
    x, y, z = view(base, cam)
    tall = F * 1.75 / np.maximum(z, 0.1)
    ok = (z > 2.0) & (x > -tall) & (x < W + tall) & (y > -tall) & (y < H + tall) & (tall > 1.5)
    inside = ok & (x > 0) & (x < W) & (y > 0) & (y < H)
    j = np.flatnonzero(inside)
    ok[j] &= z[j] < depth[y[j].astype(int), x[j].astype(int)] * 1.03 + 2
    i = np.flatnonzero(ok)
    if not len(i):
        return
    i = i[np.argsort(-z[i])]
    J = pose(c, i, t)
    n = len(i)
    px, py, pz = (a.reshape(n, 16) for a in view(J.reshape(-1, 3), cam))
    k = F / np.maximum(z[i], 1) * c["size"][i]
    layer = Image.new("I", (W, H), 0)
    d = ImageDraw.Draw(layer)
    X, Y, K = px.tolist(), py.tolist(), k.tolist()
    for m in range(n):
        a, b, s, ink = X[m], Y[m], K[m], 2 * m + 1
        if s < 4:                       # far away a person is a stroke
            d.line((a[NECK], b[NECK], a[LH], b[LH] + s), fill=ink, width=max(int(0.42 * s), 1))
            if s > 1.5:
                d.point((a[LW], b[LW]), fill=ink)
                d.point((a[RW], b[RW]), fill=ink)
            continue
        for g, (p, q, w) in enumerate(LIMBS[:4]):
            d.line((a[p], b[p], a[q], b[q]), fill=ink, width=max(int(2 * w * s), 1))
            if s > 25:
                e = w * s
                d.ellipse((a[q] - e, b[q] - e, a[q] + e, b[q] + e), fill=ink)
                d.ellipse((a[p] - e, b[p] - e, a[p] + e, b[p] + e), fill=ink)
        u = 0.10 * s                    # the coat
        cx, hx = (a[LS] + a[RS]) / 2, (a[LH] + a[RH]) / 2
        ws, wh = max(abs(a[LS] - a[RS]) / 2 + 0.55 * u, 0.19 * s), 0.165 * s
        sy, hy = min(b[LS], b[RS]) - 0.2 * u, max(b[LH], b[RH]) + 1.6 * u
        d.polygon(((cx - ws * 0.55, sy - 0.30 * u), (cx + ws * 0.55, sy - 0.30 * u), (cx + ws * 0.92, sy + 0.05 * u), (cx + ws, sy + 0.7 * u), (hx + wh, hy),
                   (hx - wh, hy), (cx - ws, sy + 0.7 * u), (cx - ws * 0.92, sy + 0.05 * u)), fill=ink)
        e = 0.108 * s
        d.line((a[HEAD], b[HEAD], cx, sy), fill=ink, width=max(int(0.13 * s), 1))
        d.ellipse((a[HEAD] - e, b[HEAD] - 1.25 * e, a[HEAD] + e, b[HEAD] + 1.15 * e), fill=ink)
        hat = c["hat"][i[m]]
        if hat < 2 and s > 14:          # a bobble hat
            d.ellipse((a[HEAD] - 0.38 * e, b[HEAD] - 1.95 * e, a[HEAD] + 0.38 * e, b[HEAD] - 1.2 * e), fill=ink)
        elif hat == 2 and s > 14:       # a paper cone
            d.polygon(((a[HEAD] - 0.75 * e, b[HEAD] - 0.8 * e), (a[HEAD] + 0.75 * e, b[HEAD] - 0.8 * e), (a[HEAD], b[HEAD] - 2.9 * e)), fill=ink)
        for p, q, w in LIMBS[4:]:       # the arms come last, over the coat
            d.line((a[p], b[p], a[q], b[q]), fill=ink + 1, width=max(int(2 * w * s), 1))
            if s > 25:
                e = w * s
                d.ellipse((a[q] - e, b[q] - e, a[q] + e, b[q] + e), fill=ink + 1)
                d.ellipse((a[p] - e, b[p] - e, a[p] + e, b[p] + e), fill=ink + 1)
    part = np.asarray(layer)
    who = (part + 1) // 2
    yy, xx = np.nonzero(who)
    m = who[yy, xx] - 1
    zed = z[i][m]
    front = zed < depth[yy, xx] * 1.02 + 1.5
    yy, xx, m = yy[front], xx[front], m[front]
    top = np.clip((yy - py[m, HEAD]) / np.maximum(k[m] * 1.0, 1), 0, 1)     # light falls from above, legs are dark
    far = smooth((z[i][m] - 25) / 110)
    lamp = np.array([1.0, 0.66, 0.36], f32) * 0.20 + sky * 0.24
    body = c["coat"][i][m] * lamp * ((1 - 0.85 * top) * (0.60 + 1.1 * far) * np.where(part[yy, xx] % 2, 1.0, 1.5))[:, None]
    img[yy, xx] = body
    # grains along every outline
    late, near = Later(img), k > 9
    j = np.flatnonzero(near)
    if len(j):
        U = c["u"][i[j]]
        g = 14
        segs = [(p, q, w) for p, q, w in LIMBS] + [(LS, LH, 0.10), (RS, RH, 0.10)]
        light = np.array([1.0, 0.72, 0.42], f32) * 1.15 + sky * 1.0
        for s, (p, q, w) in enumerate(segs):
            ax, ay, bx, by = px[j, p], py[j, p], px[j, q], py[j, q]
            L = np.hypot(bx - ax, by - ay) + 1e-3
            nx, ny = -(by - ay) / L, (bx - ax) / L
            m_ = np.clip(L / 1.6, 3, 90).astype(int)
            idx = np.repeat(np.arange(len(j)), m_)
            o = np.arange(len(idx)) - np.repeat(np.cumsum(m_) - m_, m_)
            f = (o + U[idx, (o + 11 * s) % 150]) / m_[idx]
            for way in (1, -1):
                r = w * k[j][idx]
                X_ = ax[idx] + (bx - ax)[idx] * f + way * nx[idx] * r
                Y_ = ay[idx] + (by - ay)[idx] * f + way * ny[idx] * r
                edge(late, part, 2 * j[idx] + (2 if s in (4, 5, 6, 7) else 1), X_, Y_, way * nx[idx], way * ny[idx], light, U[idx, (3 * o + s) % 150])
        m_ = np.clip(k[j] * 0.35, 6, 110).astype(int)
        idx = np.repeat(np.arange(len(j)), m_)
        o = np.arange(len(idx)) - np.repeat(np.cumsum(m_) - m_, m_)
        a = 2 * PI * (o + U[idx, o % 150]) / m_[idx]
        e = 0.108 * k[j][idx]
        edge(late, part, 2 * j[idx] + 1, px[j, HEAD][idx] + e * np.cos(a), py[j, HEAD][idx] + 1.2 * e * np.sin(a), np.cos(a), np.sin(a), light, U[idx, (7 * o) % 150])
    # phones: little windows of light held up over the heads
    j = np.flatnonzero(c["phone"][i])
    qx, qy, s = px[j, RW], py[j, RW] - 0.05 * k[j], k[j]
    inside = (qx > 2) & (qx < W - 3) & (qy > 2) & (qy < H - 3)
    j, qx, qy, s = j[inside], qx[inside], qy[inside], s[inside]
    vis = z[i][j] < depth[qy.astype(int), qx.astype(int)] * 1.02 + 1
    own = who[qy.astype(int), qx.astype(int)] <= j + 1
    j, qx, qy, s = (a[vis & own] for a in (j, qx, qy, s))
    m_ = np.clip(0.15 * 0.085 * s * s * 2.4, 1, 1500).astype(int)
    idx = np.repeat(np.arange(len(j)), m_)
    o = np.arange(len(idx)) - np.repeat(np.cumsum(m_) - m_, m_)
    a, b = (o * 0.754877666 ) % 1 - 0.5, (o * 0.569840291) % 1 - 0.5
    lit = np.clip(0.35 + s * 0.02, 0.35, 0.75)[idx]
    put(late, qx[idx] + a * 0.155 * s[idx], qy[idx] + b * 0.085 * s[idx], np.array([0.72, 0.86, 1.0], f32), lit)
    late.flush()


def edge(img, who, me, x, y, nx, ny, light, u):
    """Keep only the grains that really lie on the outline of this person."""
    ok = (x > 4) & (x < W - 5) & (y > 4) & (y < H - 5)
    ox, oy = np.where(ok, x + 2.2 * nx, 9).astype(int), np.where(ok, y + 2.2 * ny, 9).astype(int)
    ix, iy = np.where(ok, x - 1.6 * nx, 9).astype(int), np.where(ok, y - 1.6 * ny, 9).astype(int)
    ok &= (who[iy, ix] == me) & (who[oy, ox] != me)
    up = np.clip(0.42 - 0.75 * ny[ok], 0.06, 1.2)
    put(img, x[ok] - 0.5 * nx[ok], y[ok] - 0.5 * ny[ok], light, up * (0.25 + 0.95 * u[ok] ** 2))
