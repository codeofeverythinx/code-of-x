"""Code of everything: 29 dominoes.

The first one is 5 mm tall, every next one 1.5 times taller, the last one is a
tower of 426 m. The fall is real physics (domino_model); the camera is a bird
that grows with the wave and flies in and out between the stones.

    T : seconds of video        s : which stone is being hit (5.5 = half way to the next)
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter

import domino_break as X
import domino_model as M
from parcacik_film4 import render

N = 230_000                             # every loose grain: 28 x 5,000 from the stones, 90,000 from the tower
W, H = 1080, 1920
SS = 2                                  # drawn at twice the size, then halved
FPX = 1000.0                            # lens
CX, CY = 540.0, 880.0
LABEL = True                            # the large height at the top
PI = np.pi
f32 = np.float32
BLUE = np.array([0.16, 0.46, 1.0], f32)
PALE = np.array([0.70, 0.88, 1.0], f32)
WARM = np.array([1.0, 0.70, 0.34], f32)
SUN = np.array([0.0, 1.0, 0.0])         # set for every picture by lamp()

TIMES, POSES, HIT, STOP = M.load()

# ── the story clock: video seconds → stone number ──
LAND, MELT, END = 33.0, 35.1, 37.7       # the tower is down and breaks; it turns to dust; the loop closes
CLOCK = PchipInterpolator(*np.array([
    (0, 0.10), (1.4, 1.0), (3.0, 2.6), (5.0, 4.75), (6.0, 5.25), (7.0, 5.85), (8.6, 7.6), (11.4, 11.2), (12.4, 12.1),
    (13.6, 12.8), (15.2, 14.6), (18.4, 18.5), (19.2, 19.1), (20.4, 19.8), (22.0, 21.8), (24.4, 24.6), (25.3, 25.15),
    (26.5, 25.85), (28.0, 27.4), (29.4, 28.3), (LAND, 30.4), (36.5, 30.4)]).T)
_s = np.linspace(0, LAND, 4000)
WHEN = lambda n: float(np.interp(n, CLOCK(_s), _s))      # stone number → video second
_i = np.r_[np.arange(M.COUNT), 30.4]
_t = np.r_[0.0, HIT[1:], STOP * 1.02]
REAL = PchipInterpolator(_i, np.log(_t + 2.0))     # stone number → physical time


_last = WHEN(M.COUNT - 1)               # the tower is hit; from here its fall runs evenly to the ground
_speed = (np.exp(REAL(28.0)) - np.exp(REAL(27.98))) / (_last - WHEN(27.98))
_fall = CubicHermiteSpline([_last, LAND], [HIT[-1], STOP], [_speed, (STOP - HIT[-1]) / (LAND - _last) * 0.9])


def physical(T):                        # video second → time in the simulation
    if T >= LAND:
        return STOP
    return float(_fall(T)) if T > _last else float(np.exp(REAL(CLOCK(T))) - 2.0)


def poses(T):
    now = physical(T)
    j = int(np.clip(np.searchsorted(TIMES, now), 1, len(TIMES) - 1))
    k = np.clip((now - TIMES[j - 1]) / (TIMES[j] - TIMES[j - 1]), 0, 1)
    return POSES[j - 1] * (1 - k) + POSES[j] * k


# ── the bird: video second, stone number, sideways, height (in heights of that stone) ──
EYE = np.array([
    (0.0, -1.3, 1.90, 1.90), (1.4, 0.2, 1.95, 1.00), (3.0, 2.9, 1.45, 0.60), (4.6, 5.0, 1.10, 0.42),
    (5.5, 5.47, 0.50, 0.33), (6.4, 5.50, -0.42, 0.33), (7.6, 6.7, -1.25, 0.55), (9.6, 9.0, -1.45, 1.05),
    (11.0, 11.6, -1.05, 0.55), (11.9, 12.45, -0.50, 0.34), (12.9, 12.50, 0.42, 0.33), (14.2, 13.6, 1.25, 0.70),
    (16.2, 15.2, 0.95, 1.75), (17.6, 17.7, 1.15, 0.95), (18.7, 19.45, 0.52, 0.36), (19.7, 19.50, -0.42, 0.33),
    (21.0, 21.4, -1.05, 0.40), (23.0, 24.2, -1.00, 0.28), (24.7, 25.45, -0.55, 0.32), (25.8, 25.50, 0.42, 0.34),
    (27.2, 26.6, 1.30, 0.50), (28.7, 28.0, 0.86, 0.30), (30.2, 28.9, 0.60, 0.22), (31.6, 29.25, 0.53, 0.20),
    (32.3, 29.4, 0.47, 0.30), (LAND, 29.5, 0.40, 0.50), (36.5, 29.7, 0.30, 0.90)])
AIM = np.array([
    (0.0, 0.5, 0.0, 0.22), (1.4, 0.75, 0.0, 0.36), (3.0, 2.55, 0.0, 0.44), (4.6, 4.5, 0.0, 0.52),
    (5.5, 4.3, 0.0, 0.62), (6.4, 4.6, 0.0, 0.60), (7.6, 6.0, 0.0, 0.50), (9.6, 9.2, 0.0, 0.40),
    (11.2, 12.4, 0.0, 0.48), (12.1, 12.95, 0.22, 0.50), (12.9, 13.35, 0.42, 0.50), (13.8, 14.4, 0.40, 0.50),
    (15.0, 15.6, 0.1, 0.45), (16.2, 17.2, 0.0, 0.35), (17.6, 18.2, 0.0, 0.50), (18.7, 18.3, 0.0, 0.62),
    (19.7, 18.5, 0.0, 0.62), (21.0, 20.4, 0.0, 0.55), (23.0, 23.4, 0.0, 0.58), (24.3, 25.3, 0.0, 0.50),
    (25.2, 26.0, 0.20, 0.50), (26.0, 26.6, 0.35, 0.52), (27.2, 27.6, 0.25, 0.52), (28.7, 28.0, 0.0, 0.50),
    (30.2, 28.0, 0.0, 0.56), (31.6, 28.2, 0.0, 0.47), (32.3, 28.4, 0.0, 0.33),
    (LAND, 28.55, 0.0, 0.14), (36.5, 28.6, 0.0, 0.0)])
_e, _a = CubicSpline(EYE[:, 0], EYE[:, 1:]), CubicSpline(AIM[:, 0], AIM[:, 1:])


def _down(T):                           # once the tower breaks the bird sinks towards the rubble
    k = np.clip((T - LAND) / 2.3, 0, 1)
    return k * k * (3 - 2 * k)


def _eye(T):
    return _e(T) + _down(T) * np.array([-0.55, 0.10, -0.36])


def _aim(T):
    return _a(T) + _down(T) * np.array([0.02, 0.0, 0.02])


def lamp(i):                            # high, from behind the wave; it turns with the row
    a = np.exp(1j * M.BEND * i) * (-0.52 + 0.42j)
    v = np.array([a.real, 0.74, a.imag])
    return v / np.linalg.norm(v)


def spot(i, side, up):                  # a place given relative to the row
    h = M.GROW ** i
    q = M.path(i) + 1j * side * h * np.exp(1j * M.BEND * i)
    return np.array([q.real, up * h, q.imag])


def bird(T):
    e, a = _eye(T), _aim(T)
    P, A = spot(*e), spot(*a)
    f = (A - P) / np.linalg.norm(A - P)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    d = 0.35                            # banking: lean into the turn, like a wing
    g = [spot(*_aim(T + k)) - spot(*_eye(T + k)) for k in (-d, d)]
    turn = np.angle(complex(g[1][0], g[1][2]) / complex(g[0][0], g[0][2])) / (2 * d)
    b = float(np.clip(0.30 * turn, -0.32, 0.32))
    u = np.cross(r, f)
    return P, f, r * np.cos(b) + u * np.sin(b), u * np.cos(b) - r * np.sin(b), M.GROW ** e[0]


# ── the pips: all 28 stones of a double-six set, laid so that touching numbers match ──
def chain():
    left = {(a, b) for a in range(7) for b in range(a, 7)}
    out, stack = [], [3]
    while stack:                        # a walk that uses every stone exactly once
        a = stack[-1]
        go = next(((min(a, b), max(a, b)) for b in (6, 5, 4, 2, 1, 3, 0) if (min(a, b), max(a, b)) in left), None)
        if go:
            left.remove(go)
            stack.append(go[0] + go[1] - a)
        else:
            out.append(stack.pop())
    return list(zip(out[:-1], out[1:]))


_c = 0.26
SPOTS = {0: [], 1: [(0, 0)], 2: [(-_c, -_c), (_c, _c)], 3: [(-_c, -_c), (0, 0), (_c, _c)],
         4: [(-_c, -_c), (-_c, _c), (_c, -_c), (_c, _c)]}
SPOTS[5] = SPOTS[4] + [(0, 0)]
SPOTS[6] = SPOTS[4] + [(-_c, 0), (_c, 0)]
PIPS = CHAIN = chain()


# ── solids: centre, axes (thickness, width, height), half sizes, kind ──
STONE, TOWER, HOUSE, LIT, BASE, MAST, PAVE, PIECE = range(8)     # LIT: a step of the tower with lamps at its foot
# the tower, in its own heights: from, to, width, depth
SHAFT = [(0, 0.17, 0.42, 0.092, TOWER), (0, 0.25, 0.35, 0.100, TOWER), (0, 0.60, 0.27, 0.106, TOWER),
         (0, 0.63, 0.21, 0.113, TOWER), (0, 0.65, 0.13, 0.120, TOWER),
         (0.60, 0.74, 0.19, 0.090, LIT), (0.63, 0.76, 0.13, 0.098, LIT), (0.74, 0.82, 0.13, 0.074, LIT),
         (0.76, 0.84, 0.08, 0.082, LIT), (0.82, 0.88, 0.085, 0.058, LIT), (0.88, 0.91, 0.058, 0.044, LIT),
         (0.91, 0.94, 0.036, 0.032, LIT), (0.94, 0.98, 0.016, 0.016, MAST), (0.98, 1.03, 0.009, 0.009, MAST),
         (1.03, 1.10, 0.004, 0.004, MAST)]
# what stays standing when it breaks off: from, to, width, back, front
FOOT = [(0, 0.003, 0.86, -0.32, 0.30, PAVE), (0.003, 0.040, 0.52, -0.170, 0.050, BASE),
        (0.040, 0.055, 0.46, -0.145, 0.024, TOWER), (0.003, 0.050, 0.10, -0.178, 0.062, BASE)]


# ── the break: pieces of the tower, each with the part of the facade it carries ──
PIECES = X.pieces(SHAFT, M.THICK)
MOVE, SPIN, LOOSE, HITS = X.simulate(PIECES)
_piece = {}                             # solid number → what it shows; refreshed for every picture


def broken(T, edge, fwd, side, up, h):
    a = T - LAND
    k = min(a * 60, len(MOVE) - 1.001)
    j, q = int(k), k - int(k)
    C, Q = MOVE[j] * (1 - q) + MOVE[j + 1] * q, SPIN[j] * (1 - q) + SPIN[j + 1] * q
    world = np.stack([fwd, up, side], 1)            # the pieces' x, y, z in the world
    out = []
    for i, (mid, half, parts) in enumerate(PIECES):
        crack = np.clip((a - LOOSE[i]) / 0.12, 0, 1)
        if parts is None and crack <= 0:
            continue
        r = np.random.default_rng(500 + i)
        dead, weak = r.uniform(0.25, 1.1), r.uniform(0.08, 0.6)     # the lights flicker and go out
        off = 0.0 if a > dead else 0.35 if a > weak and int(a * 24 + i) % 3 else 1.0
        axes = (world @ Q[i])[:, [1, 2, 0]].T * [[-1], [1], [1]]    # thickness, width, height as in the shaft
        for box, m, s, whole in parts or [(-1, mid, half, mid)]:
            n = 1000 + len(out)
            lo, hi, wide, deep, kind = SHAFT[box]
            _piece[n] = (box, kind, (m - whole)[[1, 2, 0]] * [-1, 1, 1], np.array([deep, wide, hi - lo]) / 2, crack, off if i else 1.0)
            out.append((edge + h * (world @ (C[i] + Q[i] @ (m - mid))), axes, s[[1, 2, 0]] * h, PIECE, n))
    return out


def solids(T):
    a = poses(T)
    out = []
    for n in range(M.COUNT):
        h, s, c = M.HEIGHT[n], np.sin(a[n]), np.cos(a[n])
        d = np.exp(1j * M.ANGLE[n])
        fwd, side = np.array([d.real, 0, d.imag]), np.array([-d.imag, 0, d.real])
        up = np.array([0, 1.0, 0])
        F, U = fwd * c - up * s, up * c + fwd * s
        edge = np.array([M.EDGE[n].real, 0, M.EDGE[n].imag])
        half = np.array([M.THICK, M.WIDE, 1.0]) * h / 2
        whole = SHAFT if T <= LAND else []
        if n == M.COUNT - 1 and not whole:
            out += broken(T, edge, fwd, side, up, h)
        for lo, hi, wide, deep, kind in ([(0, 1, M.WIDE, M.THICK, STONE)] if n < M.COUNT - 1 else whole):
            hs = np.array([deep, wide, hi - lo]) * h / 2
            mid = edge - F * half[0] + U * h * (hi + lo) / 2
            out.append((mid, np.stack([F, side, U]), hs, kind, n))
        if n == M.COUNT - 1:            # square, terrace and entrance hall do not fall
            for lo, hi, wide, x0, x1, kind in FOOT:
                out.append((edge + fwd * h * (x0 + x1) / 2 + up * h * (lo + hi) / 2, np.stack([fwd, side, up]),
                            np.array([x1 - x0, wide, hi - lo]) * h / 2, kind, n))
    return out + _town


def town():                             # small blocks around the tower, for scale; its path stays free
    r, out = np.random.default_rng(3), []
    h = M.HEIGHT[-1]
    for _ in range(900):
        i, side = r.uniform(25.6, 29.8), r.uniform(-3.6, 3.6)
        if abs(side) < 0.62:
            continue
        p = spot(i, 0, 0) + (spot(i, 1, 0) - spot(i, 0, 0)) / M.GROW ** i * side * h * 0.9
        y = h * r.uniform(0.03, 0.10) * (1.8 if r.random() < 0.12 else 1)
        w, d = h * r.uniform(0.025, 0.05, 2)
        if any(np.hypot(*(p - q[0])[[0, 2]]) < h * 0.085 for q in out):
            continue
        near = np.abs(M.path(np.linspace(22, 30.5, 200)) - complex(p[0], p[2])).min()
        if near < 0.42 * h:
            continue
        e = np.exp(1j * M.ANGLE[-1])
        out.append((p + [0, y / 2, 0], np.array([[e.real, 0, e.imag], [-e.imag, 0, e.real], [0, 1, 0]]),
                    np.array([w, d, y]) / 2, HOUSE, 40 + len(out)))
        if len(out) >= 110:
            break
    return out


_town = town()


# ── drawing: one ray per pixel, lines and grains measured in pixels ──
def wash(a, b, s):                      # fixed random number per cell
    a, b = a.astype(np.int64), b.astype(np.int64)
    x = (a * 73856093 ^ b * 19349663 ^ (s * 83492791)) & 0xFFFFFFFF
    x = (x ^ (x >> 15)) * 2246822519 & 0xFFFFFFFF
    x = (x ^ (x >> 13)) * 3266489917 & 0xFFFFFFFF
    x = x ^ (x >> 16)
    return (x & 0xFFF).astype(f32) / 4096, ((x >> 12) & 0x3FF).astype(f32) / 1024, ((x >> 22) & 0x3FF).astype(f32) / 1024


def grains(u, v, J, tone, seed, cell):
    """Dots that stay on the surface; their spacing on the screen stays the same at any distance."""
    ux, uy, vx, vy = J
    size = np.sqrt(np.maximum(ux * ux + uy * uy, vx * vx + vy * vy)) + 1e-12
    lod = np.log2(size * cell)
    k = np.floor(lod)
    mix = lod - k                       # 0 → fine net, 1 → twice as coarse
    det = ux * vy - uy * vx
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)
    out = np.zeros(u.shape, f32)
    for j in (0, 1):
        c = np.exp2(k + j)
        gu, gv = u / c, v / c
        iu, iv = np.floor(gu), np.floor(gv)
        r1, r2, r3 = wash(iu + 40000, iv + 40000, seed + (np.int64(1) * (k + j + 60).astype(np.int64)))
        du, dv = (gu - iu - 0.2 - 0.6 * r2) * c, (gv - iv - 0.2 - 0.6 * r3) * c
        dx, dy = (du * vy - dv * uy) / det, (dv * ux - du * vx) / det
        dot = np.clip(1.25 * SS * 0.8 + 0.5 - np.sqrt(dx * dx + dy * dy), 0, 1)
        share = (1 - mix) if j == 0 else mix
        out = np.maximum(out, dot * np.clip((tone * share - r1) * 12, 0, 1))
    return out


def stroke(d, g, width):                # a line of a given width on the screen, d = distance on the surface
    return np.clip(width / 2 + 0.5 - np.abs(d) / (g + 1e-12), 0, 1)


def face_lines(kind, n, ax, u, v, hu, hv, J, near):
    """Pencil lines on one face of a solid; u, v from its middle."""
    ux, uy, vx, vy = J
    gu, gv = np.hypot(ux, uy), np.hypot(vx, vy)
    lw = SS * np.clip(1.3 + 1.1 * near, 1.0, 2.6)
    du, dv = hu - np.abs(u), hv - np.abs(v)
    ink = np.maximum(stroke(du, gu, 2 * lw), stroke(dv, gv, 2 * lw))
    glow = np.zeros_like(ink)
    if kind == STONE:
        h = 2 * hv if ax != 2 else 2 * hu / M.THICK
        b = 0.022 * h                   # the bevel
        ok = (du > b * 0.9) & (dv > b * 0.9)
        ink = np.maximum(ink, 0.55 * ok * np.maximum(stroke(du - b, gu, lw * 0.8), stroke(dv - b, gv, lw * 0.8)))
        if ax == 0:                     # the two halves and their pips
            ink = np.maximum(ink, 0.9 * (np.abs(u) < hu * 0.80) * stroke(v, gv, lw * 1.2))
            half = 0.5 * h
            um, ur = (u.min() + u.max()) / 2, np.ptp(u) / 2
            vm, vr = (v.min() + v.max()) / 2, np.ptp(v) / 2
            for k, up in zip(PIPS[n], (-1, 1)):
                for a, c in SPOTS[k]:
                    if (abs(a * half * 0.98 - um) > ur + 0.06 * h
                            or abs(up * half / 2 + c * half * 0.98 - vm) > vr + 0.06 * h):
                        continue        # not in this part of the picture
                    pu, pv = u - a * half * 0.98, v - up * half / 2 - c * half * 0.98
                    r = np.sqrt(pu * pu + pv * pv) + 1e-9
                    g = np.hypot(pu * ux + pv * vx, pu * uy + pv * vy) / r
                    R = 0.041 * h
                    ink = np.maximum(ink, stroke(r - R, g, lw * 1.1))
                    bowl = 0.30 + 0.70 * np.clip(0.5 - 0.5 * (0.8 * pv - 0.6 * pu) / R, 0, 1) ** 1.3
                    glow = np.maximum(glow, bowl * np.clip((R - r) / (g + 1e-12) + 0.5, 0, 1))
    return ink, glow


def facade(kind, ax, u, v, hu, hv, J, near, n=0, way=1, half=0.0):
    """The buildings: stone piers, glass between them, lamps. → lines, light, its colour, stone"""
    h = M.HEIGHT[-1]
    ux, uy, vx, vy = J
    gu, gv = np.hypot(ux, uy) + 1e-12, np.hypot(vx, vy) + 1e-12
    lw = SS * np.clip(0.9 + 0.7 * near, 0.8, 1.7)
    du, dv = hu - np.abs(u), hv - np.abs(v)
    ink = np.maximum(stroke(du, gu, 1.5 * lw), stroke(dv, gv, 1.5 * lw))
    glow, warm, tone = np.zeros_like(ink), np.ones_like(ink), np.full_like(ink, 0.6)
    cover = lambda d, g: np.clip(d / g + 0.5, 0, 1)         # soft edge, one pixel wide
    if kind == PIECE:                                       # a piece shows its share of the old facade
        box, was, off, full, crack, power = _piece[n]
        rim = np.maximum(stroke(du, gu, 0.9 * lw), stroke(dv, gv, 0.9 * lw)) * 0.60 * crack
        a, b = [(1, 2), (0, 2), (0, 1)][ax]
        outer = box >= 0 and full[ax] - abs(off[ax] + way * half) < 1e-4
        if outer:
            ink, glow, warm, tone = facade(was, ax, u + off[a] * h, v + off[b] * h, full[a] * h, full[b] * h, J, near)
            return np.maximum(ink, rim), glow * power, warm, tone
        q = v + off[b] * h                                  # torn open: floors and dark rooms
        fl = h / 100
        fade = np.clip((fl / gv / SS - 2) / 4, 0, 1)
        d = q - np.round(q / fl) * fl
        room, _, _ = wash(np.floor(q / fl) + 300, np.floor((u + off[a] * h) / (h / 60)) + 300, 31 + ax)
        if box < 0:
            return rim * 0.7, glow, warm, tone + 0.2
        ink = np.maximum(rim, 0.55 * fade * stroke(d, gv, lw * 0.8)) if ax != 2 else rim
        return ink, glow, warm, 0.15 + 0.45 * room
    if kind == PAVE:
        ink = ink * 0.45
        if ax != 2:
            return ink, glow, warm, tone
        for c, g in ((u, gu), (v, gv)):                     # flagstones
            q = c - np.round(c / (h / 50)) * h / 50
            ink = np.maximum(ink, 0.22 * np.clip((h / 50 / g / SS - 4) / 8, 0, 1) * stroke(q, g, lw * 0.5))
        x, y = np.abs(u + 0.05 * h) - 0.11 * h, np.abs(v) - 0.26 * h        # light from the hall falls on the square
        glow = 0.42 * np.exp(-np.hypot(np.maximum(x, 0), np.maximum(y, 0)) / (0.030 * h))
        st = 0.0573 * h
        for a, b in ((u, v), (v, u)):                       # two rows of lamps along every side
            edge = (hu if a is u else hv) - 0.022 * h
            p, q = np.abs(a) - edge, b - np.round(b / st) * st
            r = np.hypot(p, q)
            glow = np.maximum(glow, 0.55 * np.exp(-(r / (0.0085 * h)) ** 2))
            glow = np.maximum(glow, cover(0.0016 * h - r, np.maximum(gu, gv)))
        return ink, glow, warm, tone * 0.5
    if ax == 2:                                             # a roof: parapet and a plant room outline
        b = 0.004 * h
        ok = (du > b * 0.9) & (dv > b * 0.9)
        return np.maximum(ink, 0.5 * ok * np.maximum(stroke(du - b, gu, lw), stroke(dv - b, gv, lw))), glow, warm, tone
    if kind == MAST:
        return ink, 0.35 + 0 * glow, 0 * warm, tone + 1
    z = v + hv
    if kind == BASE:                                        # tall lit arches between columns
        gate = hu < 0.06 * h and ax == 0
        n = 3 if gate else max(1, 2 * int(hu / (0.0135 * h)) + 1)
        st, top = 2 * hu / n, (0.80 if gate else 0.70) * 2 * hv
        fu = ((u + hu) / st) % 1 - 0.5
        r = 0.34 * st
        arch = np.where(z < top - r, r - np.abs(fu * st), r - np.hypot(fu * st, z - top + r))
        g = np.maximum(gu, gv)
        door = cover(arch, g)
        bars = np.maximum(stroke(fu * st, gu, lw * 0.7), stroke((z % (0.0075 * h)) - 0.00375 * h, gv, lw * 0.7))
        glow = door * (0.95 - 0.45 * z / top) * (1 - 0.65 * bars * np.clip((st / gu / SS - 8) / 8, 0, 1))
        ink = np.maximum(ink, 0.9 * stroke(arch, g, lw) * (z > 0.002 * h))
        ink = np.maximum(ink, 0.7 * stroke(z - 0.86 * 2 * hv, gv, lw))
        return ink, glow, warm, 0.9 - 0.7 * door
    fl = h / 100
    n = max(1, int(round(2 * hu / (h / 85))))
    st = 2 * hu / n
    iu, iv = np.floor((u + hu) / st), np.floor(z / fl)
    fu, fv = (u + hu) / st - iu, z / fl - iv
    fine = np.clip((st / gu / SS - 1.6) / 2.5, 0, 1)        # far away the piers melt together
    wide = 0.20 if kind != HOUSE else 0.26
    glass = cover((0.5 - wide - np.abs(fu - 0.5)) * st, gu)
    storeys = np.round(2 * hv / fl)
    head = np.clip(iv - (storeys - (2 if storeys > 6 else 1)) + 1, 0, 1)        # the plain band under a roof
    plant = ((iv % 21) == 20) & (kind == TOWER)             # a machine floor
    head = np.maximum(head, plant)
    glass = glass * (1 - head)
    pane = glass * cover((0.33 - np.abs(fv - 0.60)) * fl, gv)
    seed = 77 + ax + int(hu / h * 4000 + 1e-2)              # the same windows in every picture
    r1, r2, r3 = wash(iu + 50, iv + 50, seed)
    busy, _, _ = wash(0 * iu + 9, iv + 50, seed)            # some storeys work late
    on = r1 < (0.20 + 0.45 * (busy > 0.72)) * (0.7 if kind == HOUSE else 1)
    glow = pane * on * (0.35 + 0.65 * r2)
    warm = np.where(r3 > 0.82, 0.25, 1.0).astype(f32)
    tone = 1.0 - 0.80 * glass + 0.22 * (glass - pane) + 0.25 * head
    tone = tone * fine + 0.62 * (1 - fine)
    ink = np.maximum(ink, 0.30 * np.clip((st / gu / SS - 5) / 6, 0, 1) * (1 - head)
                     * stroke((0.5 - wide - np.abs(fu - 0.5)) * st, gu, lw * 0.55))
    if kind != HOUSE:
        ink = np.maximum(ink, 0.5 * stroke(z - 2 * hv + 2 * fl, gv, lw * 0.7) * (storeys > 6))
    if kind == LIT:                                         # lamps on the terrace shine up along the piers
        up = np.exp(-z / (0.026 * h)) * (0.35 + 0.65 * (1 - glass))
        glow = np.maximum(glow, up)
    return ink, glow, warm, tone


FLOOR = 99


def frame_parts(T, w=W * SS, h=H * SS, bands=120):       # thin bands stay in the fast memory
    global SUN
    SUN = lamp(_eye(T)[0])
    P, f, r, u, S = bird(T)
    k = FPX * w / W
    cx, cy = CX * w / W, CY * w / W
    ready = []
    for mid, R, hs, kind, n in solids(T):
        o = (P - mid) @ R.T / S         # the eye seen from the solid
        ready.append((o.astype(f32), (R @ f).astype(f32), (R @ r / k).astype(f32), (R @ u / k).astype(f32),
                      (hs / S).astype(f32), kind, n, R, (mid - P) / S))
    boxes = []
    for q in ready:                     # where on the screen it can be
        o, Rf, Rr, Ru, hs, kind, n, R, m = q
        c = np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]) * hs
        X = m + c @ R
        z = X @ f
        if z.max() < 0.01:
            continue
        if z.min() < 0.02:
            box = (0, w, 0, h)
        else:
            x, y = cx + k * (X @ r) / z, cy - k * (X @ u) / z
            box = (max(0, int(x.min()) - 1), min(w, int(x.max()) + 2),
                   max(0, int(y.min()) - 1), min(h, int(y.max()) + 2))
            if box[0] >= box[1] or box[2] >= box[3] or max(box[1] - box[0], box[3] - box[2]) < 3 * SS:
                continue
        boxes.append((float(z.min()), box, q))
    boxes.sort(key=lambda b: b[0])
    # shadows: which solids can matter at all
    casters = [q for _, _, q in boxes if q[4].max() > 0.02 and q[5] not in (MAST, PAVE)]
    casters = sorted(casters, key=lambda q: -q[4].max())[:70] if T > LAND else casters[:28]
    out = np.zeros((h, w, 3), f32)
    depth = np.full((h, w), np.inf, f32)
    eye_y = P[1] / S
    for b in range(bands):
        y0, y1 = h * b // bands, h * (b + 1) // bands
        band(out[y0:y1], depth[y0:y1], y0, y1, w, k, cx, cy, boxes, casters, P / S, S, f, r, u, eye_y)
    return out, depth


def band(out, depth, y0, y1, w, k, cx, cy, boxes, casters, P, S, f, r, u, eye_y):
    xs = (np.arange(w, dtype=f32) + 0.5 - cx)
    ys = (cy - np.arange(y0, y1, dtype=f32) - 0.5)[:, None]
    zb = np.full((y1 - y0, w), np.inf, f32)
    who, axis = np.full(zb.shape, -1, np.int16), np.zeros(zb.shape, np.int8)
    for j, (_, (xa, xb, ya, yb), q) in enumerate(boxes):
        ya, yb = max(ya, y0), min(yb, y1)
        if ya >= yb:
            continue
        o, Rf, Rr, Ru, hs = q[:5]
        t0, t1, a0 = None, None, None
        for a in range(3):
            d = Rf[a] + Rr[a] * xs[xa:xb] + Ru[a] * ys[ya - y0:yb - y0]
            inv = 1 / np.where(np.abs(d) < 1e-9, f32(1e-9), d)
            far = np.abs(inv) * hs[a]
            mid = -o[a] * inv
            n, m = mid - far, mid + far
            if a == 0:
                t0, t1, a0 = n, m, np.zeros(n.shape, np.int8)
            else:
                a0[n > t0] = a
                t0, t1 = np.maximum(t0, n), np.minimum(t1, m)
        z = zb[ya - y0:yb - y0, xa:xb]
        ok = (t0 < t1) & (t0 > 0.004) & (t0 < z)
        z[ok] = t0[ok]
        who[ya - y0:yb - y0, xa:xb][ok] = j
        axis[ya - y0:yb - y0, xa:xb][ok] = a0[ok]
    fall = f[1] + r[1] / k * xs + u[1] / k * ys     # the ground
    with np.errstate(divide="ignore"):
        g = np.where(fall < -1e-6, -eye_y / np.minimum(fall, f32(-1e-6)), np.inf).astype(f32)
    hit = (g < zb) & (g < 60)
    zb[hit], who[hit] = g[hit], FLOOR * 100
    depth[:] = zb
    for j in np.unique(who):
        if j < 0:
            continue
        for ax in ((1,) if j == FLOOR * 100 else (0, 1, 2)):
            yy, xx = np.nonzero((who == j) if j == FLOOR * 100 else ((who == j) & (axis == ax)))
            if len(yy) == 0:
                continue
            x, y, t = xs[xx], ys[yy, 0], zb[yy, xx]
            if j == FLOOR * 100:
                out[yy, xx] = ground(x, y, t, k, P, S, f, r, u, casters)
            else:
                out[yy, xx] = wall(x, y, t, k, ax, boxes[j][2], S, f, r, u, casters)


def jac(o_dir, dx, dy, t, nn, nx, ny):  # how a surface coordinate changes from pixel to pixel
    q = o_dir / nn
    return t * (dx - q * nx), t * (dy - q * ny)


def shade_of(X, casters, skip=None):    # 1 where the sun is blocked
    out = np.zeros(len(X), bool)
    lo, hi = X.min(0), X.max(0)
    core, reach = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
    for q in casters:
        if skip is q:
            continue
        way = q[8] - core               # too far aside to shade any of these points
        along, near = float(way @ SUN), reach + float(np.linalg.norm(q[4]))
        if along < -near or float(way @ way) - along ** 2 > near ** 2:
            continue
        R, hs, m = q[7].astype(f32), q[4], q[8]
        d = (q[7] @ SUN).astype(f32)
        c = (-m).astype(f32)
        lo, hi = f32(1e-3), np.inf
        for a in range(3):
            o = (X + c) @ R[a]
            inv = 1 / (d[a] if abs(d[a]) > 1e-9 else f32(1e-9))
            mid, far = -o * inv, abs(inv) * hs[a]
            lo, hi = np.maximum(lo, mid - far), np.minimum(hi, mid + far)
        out |= lo < hi
    return out


def fog(t):
    return 1 / (1 + (t / 9.0) ** 1.5)


def wall(x, y, t, k, ax, q, S, f, r, u, casters):
    o, Rf, Rr, Ru, hs, kind, n, R, m = q
    a, b = [(1, 2), (0, 2), (0, 1)][ax]
    d = [Rf[c] + Rr[c] * x + Ru[c] * y for c in range(3)]
    U, V = o[a] + t * d[a], o[b] + t * d[b]
    J = (*jac(d[a], Rr[a], Ru[a], t, d[ax], Rr[ax], Ru[ax]), *jac(d[b], Rr[b], Ru[b], t, d[ax], Rr[ax], Ru[ax]))
    side = -np.sign(d[ax][0])
    normal = R[ax] * side
    lit = max(float(normal @ SUN), 0)
    X = (f + 0 * R[0]).astype(f32) * t[:, None] + r.astype(f32) * (x * t / k)[:, None] + u.astype(f32) * (y * t / k)[:, None]
    dark = shade_of(X + (normal * 2e-3).astype(f32), casters, q) if lit > 0 else np.ones(len(t), bool)
    light = 0.10 + 0.60 * lit * (1 - 0.82 * dark) + (0.22 if ax == 0 and side > 0 else 0.05)
    near = fog(t)
    scale = S if kind != STONE else S   # sizes in the units of stone 1
    place = U * scale, V * scale, hs[a] * scale, hs[b] * scale, tuple(j * scale for j in J), near
    if kind == STONE:
        ink, spots = face_lines(kind, n, ax, *place)
    else:
        ink, spots, warm, tone = facade(kind, ax, *place, n, side, hs[ax] * scale / M.HEIGHT[-1])
    big = M.HEIGHT[min(n, M.COUNT - 1)] / S
    su, sv, seed = 0.0, 0.0, n * 7 + ax
    if kind == PIECE:                   # the grains of the whole tower stay on its pieces
        su, sv, seed = _piece[n][2][a], _piece[n][2][b], (M.COUNT - 1) * 7 + ax
    dots = grains(U / big + f32(su), V / big + f32(sv), tuple(j / big for j in J), light * (0.35 + 0.65 * near), seed, 3.4 * SS)
    body = BLUE * (0.35 + 0.9 * light)[:, None]
    c = dots[:, None] * (BLUE * 0.55 + PALE * 0.45) * (0.35 + 1.0 * light)[:, None]
    c += body * (0.13 * near)[:, None]
    tint = PALE * 1.05
    if kind != STONE:
        warm = warm[:, None]
        tint = WARM * warm + PALE * (1 - warm)
        c = c * (0.35 + 0.65 * tone)[:, None]
        c += (BLUE * 0.42 + PALE * 0.36) * (tone * (0.05 + 0.62 * light) * near)[:, None]
        c = c * (1 - 0.85 * np.clip(spots, 0, 1))[:, None]       # lamplight covers the blue
    c = np.maximum(c, spots[:, None] * tint * (0.35 + 0.65 * near)[:, None])
    line = PALE * ((0.55 + 0.45 * (1 - dark * 0.6)) * (0.22 + 0.78 * near))[:, None]
    if kind == HOUSE:
        line = line * 0.55
    away = 1 / (1 + (t / 26) ** 4)      # nothing floats beyond the ground we can see
    line, c = line * away[:, None], c * away[:, None]
    return c * (1 - ink[:, None]) + line * ink[:, None]


def ground(x, y, t, k, P, S, f, r, u, casters):
    d = [f[c] + r[c] / k * x + u[c] / k * y for c in range(3)]
    U, V = t * d[0], t * d[2]
    J = (*jac(d[0], r[0] / k, u[0] / k, t, d[1], r[1] / k, u[1] / k),
         *jac(d[2], r[2] / k, u[2] / k, t, d[1], r[1] / k, u[1] / k))
    X = np.stack([U, t * d[1], V], 1).astype(f32)
    dark = shade_of(X + np.array([0, 2e-3, 0], f32), casters)
    near = fog(t * 1.5)
    light = (0.30 - 0.27 * dark) * near
    # grains and a ruler grid, both tied to the ground
    wu, wv = U.astype(np.float64) * S + P[0] * S, V.astype(np.float64) * S + P[2] * S
    dots = grains(wu, wv, tuple(j * S for j in J), light, 5, 4.6 * SS)
    ink = np.zeros(len(t), f32)
    a, b = np.hypot(J[0], J[1]) * S, np.hypot(J[2], J[3]) * S
    e = np.log10(S / M.FIRST * 0.005)
    for p in range(int(np.floor(e)) - 1, int(np.floor(e)) + 2):
        step = 10.0 ** p * 2
        for c, g in ((wu, a), (wv, b)):
            px = step / g / SS
            q = c - np.round(c / step) * step
            ink = np.maximum(ink, np.clip((px - 22) / 90, 0, 0.42) * stroke(q, g, 1.0 * SS))
    ink = ink * near * (1 - 0.6 * dark)
    return (dots * (0.30 + 0.75 * light))[:, None] * (BLUE * 0.7 + PALE * 0.3) + (ink[:, None] * BLUE * 0.9)


# ── dust: knocked loose where stones meet and where they come down ──
def puffs():
    r, out = np.random.default_rng(11), []
    ts = np.arange(0, LAND + 0.01, 0.02)
    lean = np.array([poses(t) for t in ts])         # when each stone is down on the next one
    down = [float(ts[np.argmax(lean[:, n] > min(1.22, 0.985 * lean[-1, n]))]) for n in range(M.COUNT)]
    for n in range(M.COUNT):
        h = M.HEIGHT[n]
        d = np.exp(1j * M.ANGLE[n])
        fwd, side = np.array([d.real, 0, d.imag]), np.array([-d.imag, 0, d.real])
        edge = np.array([M.EDGE[n].real, 0, M.EDGE[n].imag])
        if n < M.COUNT - 1:             # the knock, then the slide to the ground
            a = np.arcsin(0.64)
            jobs = [(WHEN(n + 1), 1100, a, (0.97, 1.0), 0.30), (down[n], 3900, 1.33, (0.1, 1.0), 0.42)]
        else:
            jobs = [(WHEN(n) + 0.35, 8_000, 0.0, (0.01, 0.07), 0.10), (LAND, 82_000, PI / 2, (0.0, 1.08), 0.45)]
        for t0, m, a, (lo, hi), v in jobs:
            z = r.uniform(lo, hi, m) * h
            q = np.where(r.random(m) < 0.5, r.choice([-0.5, 0.5], m), r.uniform(-0.5, 0.5, m)) * M.WIDE * h
            p = edge + fwd * (np.sin(a) * z)[:, None] + side * q[:, None] + np.array([0, 1, 0]) * (np.cos(a) * z)[:, None]
            if n == M.COUNT - 1:        # the tower gets narrower towards its top
                q *= np.interp(z / h, [0, 0.17, 0.25, 0.60, 0.65, 0.75, 0.84, 0.92, 0.95], [0.81, 0.81, 0.68, 0.52, 0.40, 0.37, 0.25, 0.10, 0.03])
                p = edge + fwd * (np.sin(a) * z)[:, None] + side * q[:, None] + np.array([0, 1, 0]) * (np.cos(a) * z)[:, None]
            speed = v * h * r.exponential(0.5, m)[:, None]
            w = r.normal(size=(m, 3)) * [0.6, 0.45, 0.6] + side * np.sign(q)[:, None] * 0.9 + [0, 0.35, 0]
            out.append((t0, p, w * speed, r.random(m), 0.7 + 1.5 * r.random(m), h))
    return out


_dust = puffs()


def flying(T):                          # places and brightness of the grains in the air
    X, B = [], []
    for t0, p, v, q, life, h in _dust:
        a = T - t0
        if not 0 <= a < 2.4:
            continue
        on = a < life
        k = 0.55 * (1 - np.exp(-a / 0.55))
        x = p[on] + v[on] * k
        x[:, 1] = np.maximum(x[:, 1] - 0.05 * h * a * a, 0.002 * h)
        X.append(x)
        B.append((1 - a / life[on]) ** 1.2 * (0.15 + 0.75 * q[on] ** 2) * min(1.0, 0.25 + a / 0.15))
    return (np.concatenate(X), np.concatenate(B)) if X else (np.zeros((0, 3)), np.zeros(0))


def splat(img, x, y, c, big):
    h, w = img.shape[:2]
    ix, iy = x.astype(int), y.astype(int)
    ok = (ix >= 0) & (ix < w - 1) & (iy >= 0) & (iy < h - 1)
    ix, iy, c, big = ix[ok], iy[ok], c[ok].astype(f32), big[ok]
    for dx, dy, g in ((0, 0, 1.0), (1, 0, 0.8), (0, 1, 0.8), (1, 1, 0.6)):
        s = slice(None) if dx + dy == 0 else big
        for j in range(3):
            np.maximum.at(img[..., j].reshape(-1), (iy[s] + dy) * w + ix[s] + dx, c[s, j] * g)


def scene(T, w, h, ss):
    img, z = frame_parts(T, w * ss, h * ss)
    img = img.reshape(h, ss, w, ss, 3).mean((1, 3))
    X, B = flying(T)
    if len(X):
        P, f, r, u, S = bird(T)
        X = (X - P) / S
        d = X @ f
        on = d > 0.03
        X, B, d = X[on], B[on], d[on]
        k = FPX * w / W
        x, y = CX * w / W + k * (X @ r) / d, CY * w / W - k * (X @ u) / d
        ix, iy = np.clip(x, 0, w - 1).astype(int), np.clip(y, 0, h - 1).astype(int)
        see = d < z[iy * ss, ix * ss] * 1.02 + 0.004
        c = (PALE * 0.75 + BLUE * 0.25) * (B * fog(d))[:, None]
        splat(img, x[see], y[see], c[see] * 1.2, (d < 1.6)[see])
    return img


# ── the way back: the last picture becomes dust, the dust becomes the first picture ──
_back = {}


def back(T, w, h, ss):
    if _back.get("w") != w:
        r = np.random.default_rng(2)
        A, Z = scene(MELT, w, h, ss), scene(0.0, w, h, ss)
        m, got = int(N * (w / W) ** 2), []
        for p in (A, Z):
            q = p.max(-1).ravel() ** 0.8
            i = np.sort(r.choice(len(q), m, p=q / q.sum()))
            y, x = np.divmod(i, w)
            # neighbours stay roughly together: sort by angle around the middle, loosely
            o = np.argsort(np.arctan2(y - h * 0.46, x - w / 2) + 0.35 * r.normal(size=m))
            got.append((x[o] + r.random(m), y[o] + r.random(m), p[y[o], x[o]] * 1.0))
        _back.update(w=w, A=A, Z=Z, got=got, late=r.random(m), spin=r.normal(1.0, 0.35, m), big=r.random(m) < 0.4)
    (xa, ya, ca), (xz, yz, cz) = _back["got"]
    k = np.clip((T - MELT - 0.10) / (END - MELT - 0.30), 0, 1)
    e = np.clip((k * 1.35 - 0.35 * _back["late"]), 0, 1)
    e = e * e * e * (e * (6 * e - 15) + 10)
    cx, cy = w / 2, h * 0.46
    pa, pz = (xa - cx) + 1j * (ya - cy), (xz - cx) + 1j * (yz - cy)
    swirl = np.exp(1j * 1.5 * _back["spin"] * np.sin(PI * e))
    p = (pa * (1 - e) + pz * e) * swirl * (1 - 0.42 * np.sin(PI * e))
    img = np.zeros((h, w, 3), f32)
    a0 = 1 - np.clip((T - MELT) / 0.45, 0, 1)
    a1 = np.clip((T - END + 0.40) / 0.38, 0, 1)
    img += _back["A"] * a0 ** 1.5 + _back["Z"] * a1 ** 1.5
    c = (ca * (1 - e)[:, None] + cz * e[:, None]) * (1 + 0.5 * np.sin(PI * e))[:, None]
    splat(img, p.real + cx, p.imag + cy, c * (1 - max(a0, a1) ** 3), _back["big"])
    return img


def frame(T, w=W, h=H, ss=SS):
    global SS
    SS = ss
    img = back(T, w, h, ss) if T > MELT else scene(T, w, h, ss)
    img = img + 0.10 * gaussian_filter(img, (4 * w / W, 4 * w / W, 0))
    y = (np.arange(h) * W / w)[:, None, None]       # a calmer strip under the data row
    q = np.clip((y - 1390) / 170, 0, 1)
    img = img * (1 - 0.60 * q * q * (3 - 2 * q))
    out = (np.clip(1.12 * (1 - np.exp(-1.75 * img)), 0, 1) * 255).astype(np.uint8)
    return label(out, T) if LABEL and w == W else out


def tall(T):                            # height of the stone that is being hit
    n = min(int(float(CLOCK(T)) + 1e-6), M.COUNT - 1) if T < END - 0.4 else 0
    m = M.FIRST * M.GROW ** n
    if m < 0.01:
        return f"{m * 1000:.0f}", "mm"
    return (f"{m * 100:.0f}", "cm") if m < 1 else (f"{m:.1f}" if m < 100 else f"{m:.0f}", "m")


def height(T):                          # the same, for the data row
    return "height " + "\u00a0".join(tall(T))


def label(out, T):                      # and large, at the top
    img = Image.fromarray(out)
    d, (a, b) = ImageDraw.Draw(img), tall(T)
    big, small = ImageFont.truetype("bahnschrift.ttf", 150), ImageFont.truetype("bahnschrift.ttf", 72)
    for f in (big, small):
        f.set_variation_by_axes([600, 80])
    w = d.textlength(a, font=big) + 16 + d.textlength(b, font=small)
    x = 540 - w / 2
    d.text((x, 300), a, font=big, fill=(236, 246, 255), anchor="ls", stroke_width=8, stroke_fill=(0, 0, 0))
    d.text((x + w, 300), b, font=small, fill=(120, 170, 230), anchor="rs", stroke_width=6, stroke_fill=(0, 0, 0))
    return np.asarray(img)


def airborne(T):
    if T > MELT:
        return int(N * np.clip(np.sin(PI * np.clip((T - MELT) / (END - MELT), 0, 1)) * 1.6, 0, 1))
    return len(flying(T)[0])


def domino(u, v, w, t):                 # the engine only writes the data row; frame() draws
    return u, v, w, u


def main():
    render(__file__, N, "domino_music.wav", "domino_beats.json", "domino.mp4",
           [(domino, 0.0, 0.001, "flow")], seed=7, halo=0.0, sizes=True, mono=True,
           clean_morph=True, sharp=True, final_note=height, hud_color="blue_white", fps=60, fullscreen=True)


if __name__ == "__main__":
    main()
