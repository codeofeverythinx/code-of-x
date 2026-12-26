"""A cross-plane V8, built from formulas: every part is a surface covered with
evenly spaced grains, and every part moves from one number, the crank angle.

    x : across the engine    y : up    z : along the crankshaft (front is -z)

A bank has its own axes: s runs up the cylinder, p points into the valley.
"""

import numpy as np

PI = np.pi
GOLD = (5 ** 0.5 - 1) / 2
R2 = np.array([0.7548776662466927, 0.5698402909980532])    # even 2D sequence

# ── measurements ──
THROW, ROD = 0.34, 0.98                 # crank radius, rod length
BORE, PITCH = 0.385, 0.94               # cylinder radius, distance between them
CROWN, SKIRT = 0.20, -0.17              # piston top and bottom, from its pin
DECK = THROW + ROD + CROWN + 0.02       # where the block ends and the head sits
ROOF = 0.2                              # the chamber's peak above the deck
TILT = np.radians(19)                   # valves lean out from the middle
STEM, LIFT = 0.62, 0.115
CAM_R, LOBE_L = 0.085, 0.1
ORDER = [1, 8, 4, 3, 6, 5, 7, 2]        # firing order, one every 90 degrees
FIRE = np.array([ORDER.index(c + 1) * 90.0 for c in range(8)])
SIDE = np.array([-1, 1] * 4)            # odd cylinders left, even right
BETA = np.where(SIDE < 0, 45.0, -45.0)
PIN = np.arange(8) // 2                 # two rods share one crank pin
PIN_Z = (np.arange(4) - 1.5) * PITCH
CYL_Z = PIN_Z[PIN] + SIDE * 0.085
PIN_A = (BETA - FIRE)[::2]              # crank pin angles: 0 90 270 180
FRONT, BACK = -2.0, 2.0

# part kinds
(STATIC, GHOST, CRANK, PISTON, CONROD, CAM, VALVE, SPRING, CHAIN, GAS,
 SPARK) = range(11)


def bank(side, p, s):                   # bank axes to world x, y
    c = np.sqrt(0.5)
    return side * s * c - side * p * c, s * c + p * c


# ── surfaces: every maker returns points, normals and an edge flag ──
def even(n):
    i = np.arange(n)
    return (i + 0.5) / n, (i * GOLD) % 1


def lathe(profile, n, edges=0.25):      # a profile (r, h) spun around the y axis
    q = np.asarray(profile, float)
    d = np.diff(q, axis=0)
    long = np.hypot(*d.T)
    area = long * (q[:-1, 0] + q[1:, 0]) / 2 + 1e-9
    m = int(n * edges)
    t, a = even(n - m)
    cum = np.r_[0, np.cumsum(area)] / area.sum()
    k = np.clip(np.searchsorted(cum, t, "right") - 1, 0, len(d) - 1)
    f = (t - cum[k]) / (cum[k + 1] - cum[k])
    r0, r1 = q[k, 0], q[k + 1, 0]       # even in area on cones and discs too
    f = np.where(np.abs(r1 - r0) > 1e-6,
                 (np.sqrt(r0 ** 2 + f * (r1 ** 2 - r0 ** 2)) - r0)
                 / np.where(np.abs(r1 - r0) > 1e-6, r1 - r0, 1), f)
    r, h = q[k, 0] + d[k, 0] * f, q[k, 1] + d[k, 1] * f
    out = 1 if q[-1, 1] >= q[0, 1] else -1          # normals point outwards
    nr, nh = out * d[k, 1] / long[k], -out * d[k, 0] / long[k]
    if m:                               # a bright ring at every corner
        c = q[q[:, 0] > 1e-6]
        cs = np.r_[0, np.cumsum(c[:, 0])] / c[:, 0].sum()
        te = (np.arange(m) + 0.5) / m
        j = np.clip(np.searchsorted(cs, te, "right") - 1, 0, len(c) - 1)
        r, h = np.r_[r, c[j, 0]], np.r_[h, c[j, 1]]
        a = np.r_[a, (te - cs[j]) / (cs[j + 1] - cs[j])]
        nr, nh = np.r_[nr, np.full(m, 0.8)], np.r_[nh, np.full(m, 0.6)]
    ca, sa = np.cos(2 * PI * a), np.sin(2 * PI * a)
    return (np.stack([r * ca, h, r * sa], 1), np.stack([nr * ca, nh, nr * sa], 1),
            np.r_[np.zeros(n - m), np.ones(m)])


def inside(poly, x, y):                 # is the point in the polygon
    a, b = poly, np.roll(poly, -1, 0)
    hit = np.zeros(len(x), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        if y0 != y1:
            hit ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return hit


def extrude(poly, z0, z1, n, holes=(), edges=0.3, caps=0.5, corner=20):
    """A flat outline (x, y) pulled along z; its rims are bright lines."""
    poly = np.asarray(poly, float)
    if np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) < 0:
        poly = poly[::-1]
    d = np.roll(poly, -1, 0) - poly
    long = np.hypot(*d.T)
    cum = np.r_[0, np.cumsum(long)] / long.sum()

    def along(t):
        k = np.clip(np.searchsorted(cum, t, "right") - 1, 0, len(d) - 1)
        xy = poly[k] + d[k] * ((t - cum[k]) / (cum[k + 1] - cum[k]))[:, None]
        return xy, np.stack([d[k, 1], -d[k, 0]], 1) / long[k][:, None]

    ne, nc = int(n * edges), int(n * caps * (1 - edges))
    nw = n - ne - nc
    out = []
    t, f = even(nw)
    xy, nn = along(f)
    out.append((np.c_[xy, z0 + (z1 - z0) * t], np.c_[nn, 0 * t], np.zeros(nw)))
    if nc:
        lo, hi = poly.min(0), poly.max(0)
        got, i0 = np.zeros((0, 2)), 1
        while len(got) < nc:
            c = lo + (np.outer(np.arange(i0, i0 + 4 * nc), R2) % 1) * (hi - lo)
            i0 += 4 * nc
            ok = inside(poly, *c.T)
            for hx, hy, hr in holes:
                ok &= np.hypot(c[:, 0] - hx, c[:, 1] - hy) > hr
            got = np.r_[got, c[ok]]
        far = np.arange(nc) % 2
        out.append((np.c_[got[:nc], np.where(far, z1, z0)],
                    np.c_[np.zeros((nc, 2)), np.where(far, 1.0, -1.0)], np.zeros(nc)))
    if ne:
        turn = np.arccos(np.clip(np.sum(d * np.roll(d, 1, 0), 1)
                                 / (long * np.roll(long, 1)), -1, 1))
        sharp = poly[turn > np.radians(corner)]     # long lines at sharp corners
        rim = 2 * long.sum()
        nl = int(ne * len(sharp) * (z1 - z0) / (rim + len(sharp) * (z1 - z0)))
        t = (np.arange(ne - nl) + 0.5) / (ne - nl)
        xy, nn = along((t * 2) % 1)
        out.append((np.c_[xy, np.where(t < 0.5, z0, z1)],
                    np.c_[nn * 0.7, np.where(t < 0.5, -0.7, 0.7)], np.ones(ne - nl)))
        if nl:
            j = np.arange(nl) % len(sharp)
            tz = (np.arange(nl) + 0.5) / nl
            mid = sharp[j] - poly.mean(0)
            mid /= np.linalg.norm(mid, axis=1, keepdims=True) + 1e-9
            out.append((np.c_[sharp[j], z0 + (z1 - z0) * tz], np.c_[mid, 0 * tz],
                        np.ones(nl)))
    return tuple(np.concatenate(a) for a in zip(*out))


def spline(points, m=200):              # a smooth line through points, even steps
    q = np.asarray(points, float)
    q = np.r_[2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]]
    t = np.linspace(0, len(q) - 3 - 1e-9, 2000)
    k, f = t.astype(int), (t % 1)[:, None]
    a, b, c, d = q[k], q[k + 1], q[k + 2], q[k + 3]
    x = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2
               + (3 * b - a - 3 * c + d) * f ** 3)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    e = np.linspace(0, s[-1], m)
    return np.stack([np.interp(e, s, x[:, i]) for i in range(3)], 1), s[-1]


def frame(line):                        # two directions across a line
    tan = np.gradient(line, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    ref = np.where(np.abs(tan[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[0, 1.0, 0]])
    a = np.cross(tan, ref)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return tan, a, np.cross(tan, a)


def pipe(line, radius, n, rings=0):     # a tube along a line, radius may change
    m = len(line)
    radius = np.broadcast_to(np.asarray(radius, float), (m,))
    _, a, b = frame(line)
    ne = int(n * 0.12) if rings else 0
    t, f = even(n - ne)
    cum = np.r_[0, np.cumsum((radius[1:] + radius[:-1]) / 2)]
    k = np.interp(t, cum / cum[-1], np.arange(m))
    if ne:                              # flanges at both ends
        k = np.r_[k, np.where(np.arange(ne) % rings, m - 1, 0)]
        f = np.r_[f, (np.arange(ne) * GOLD) % 1]
    at = lambda q: np.stack([np.interp(k, np.arange(m), q[:, i]) for i in range(3)], 1)
    w = 2 * PI * f
    nn = at(a) * np.cos(w)[:, None] + at(b) * np.sin(w)[:, None]
    r = np.interp(k, np.arange(m), radius)
    return at(line) + nn * r[:, None], nn, np.r_[np.zeros(n - ne), np.ones(ne)]


def circle(r, m=40, cx=0.0, cy=0.0, a0=0.0, a1=2 * PI):
    a = np.linspace(a0, a1, m, endpoint=abs(a1 - a0 - 2 * PI) > 1e-6)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def gear(r, teeth, depth):              # a toothed outline
    a = np.linspace(0, 2 * PI, teeth * 8, endpoint=False)
    k = np.arange(teeth * 8) % 8
    rr = r + depth * np.select([k < 2, k == 2, k < 6, k == 6], [0, 0.5, 1, 0.5], 0)
    return np.stack([rr * np.cos(a), rr * np.sin(a)], 1)


def hull(points):                       # the shortest band around the points
    pts = points[np.lexsort(points.T[::-1])]

    def half(ps):
        h = []
        for q in ps:
            while len(h) > 1 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                  - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return np.array(half(pts) + half(pts[::-1]))


# ── valve timing: degrees after the cylinder fires ──
def lift(phi, intake):                  # how far the valve is open, 0..1
    mid, half = np.where(intake, 470.0, 250.0), 128.0
    d = (np.asarray(phi) - mid + 360) % 720 - 360
    return np.where(np.abs(d) < half, np.cos(d / half * PI / 2) ** 2, 0.0)


def piston_at(phi):                     # pin height above the crank, along s
    a = np.radians(phi)
    return THROW * np.cos(a) + np.sqrt(ROD ** 2 - (THROW * np.sin(a)) ** 2)


# valve seats and cam centres, in bank axes; j = 0 exhaust (outside), 1 intake
LEAN = np.array([-1.0, 1.0])
SEAT_P, SEAT_S = 0.165 * LEAN, DECK + 0.115
AXIS_P, AXIS_S = np.sin(TILT) * LEAN, np.cos(TILT)
CAM_P = SEAT_P + AXIS_P * (STEM + CAM_R)
CAM_S = SEAT_S + AXIS_S * (STEM + CAM_R)


# ── ports: the way in from the trumpet, the way out through the header ──
def intake_line(c):
    sd, z = SIDE[c], CYL_Z[c]
    w = lambda p, s: (*bank(sd, p, s), z)
    x1, y1 = bank(sd, 0.62, DECK + 0.62)
    return spline([(sd * 0.47, 3.75, z), (sd * 0.47, 3.3, z), (sd * 0.5, 2.85, z),
                   (x1 * 0.92, y1 + 0.27, z), w(0.5, DECK + 0.46),
                   w(0.27, DECK + 0.24), w(0.16, DECK + 0.08)])[0]


def exhaust_line(c):
    sd, z = SIDE[c], CYL_Z[c]
    k = PIN[c]
    w = lambda p, s: (*bank(sd, p, s), z)
    x1, y1 = bank(sd, -0.62, DECK + 0.33)
    end = (sd * (1.62 + 0.12 * (k % 2)), -0.95 - 0.12 * (k // 2), 1.75)
    return spline([w(-0.16, DECK + 0.08), w(-0.28, DECK + 0.22), w(-0.5, DECK + 0.34),
                   (x1 + sd * 0.1, y1 - 0.03, z), (x1 + sd * 0.22, y1 - 0.38, z + 0.06),
                   (sd * 1.86, -0.25, z + 0.25 * (1.75 - z)),
                   (sd * 1.72, -0.75, z + 0.62 * (1.75 - z)),
                   end, (sd * 1.68, -1.02, 2.5), (sd * 1.68, -1.02, 3.3)])[0]


IN_LINE = np.stack([intake_line(c) for c in range(8)])
OUT_LINE = np.stack([exhaust_line(c) for c in range(8)])
IN_FRAME = [np.stack(q) for q in zip(*[frame(q) for q in IN_LINE])]
OUT_FRAME = [np.stack(q) for q in zip(*[frame(q) for q in OUT_LINE])]


def chain_loop(side):                   # around the crank and two cam sprockets
    rc, rk = 0.36, 0.18
    pts = [circle(rk, 60)]
    for j in range(2):
        pts.append(circle(rc, 90, *bank(side, CAM_P[j], CAM_S)))
    h = hull(np.concatenate(pts))
    d = np.linalg.norm(np.diff(np.r_[h, h[:1]], axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    e = np.linspace(0, s[-1], 721)
    q = np.r_[h, h[:1]]
    return np.stack([np.interp(e, s, q[:, i]) for i in range(2)], 1), s[-1]


CHAINS = [chain_loop(-1), chain_loop(1)]
LINKS = 84


class Pool:
    """All grains at rest: where they sit on their part, and which part."""

    def __init__(self, n, focus=False):
        self.rows = []
        self.n = n
        self.focus = focus              # most grains on cylinder 1, for the close-up
        self.w = 1.0
        self.build()

    def add(self, kind, geo, idx=0, glow=1.0, edge=1.7, sub=0):
        P, N, E = geo
        m = len(P)
        self.rows.append((P, N, np.where(E > 0, glow * edge, glow), np.full(m, kind),
                          np.full(m, idx), np.full(m, sub), E))

    def build(self):
        k = self.n / 180_000 * (0.62 if self.focus else 0.76)
        c = lambda a: max(int(a * k * self.w), 8)

        def share(cyl, near=4.6, twin=0.9, far=0.3, rest=0.45):
            """How many grains a part gets; the close-up favours cylinder 1."""
            if self.focus:
                self.w = rest if cyl is None else {0: near, 1: twin}.get(cyl, far)
        share(None)
        turned = lambda g: (g[0][:, [0, 2, 1]], g[1][:, [0, 2, 1]], g[2])   # spin axis: z

        # crankshaft: journals, webs with counterweights, pins, flywheel
        for z0, z1 in zip([FRONT - 0.42] + list(PIN_Z + 0.3), list(PIN_Z - 0.3) + [2.2]):
            self.add(CRANK, turned(lathe([(0.15, z0), (0.15, z1)], c(900 * (z1 - z0) / 0.4))),
                     glow=0.7)
        for j, z in enumerate(PIN_Z):
            share(0 if j == 0 else 7, near=2.6)
            a = np.radians(PIN_A[j])
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            pin = lathe([(0.12, -0.2), (0.12, 0.2)], c(700))
            P = pin[0][:, [0, 2, 1]] + [0, THROW, 0]
            P[:, 2] += z
            q = pin[1][:, [0, 2, 1]].copy()
            for V in (P, q):
                V[:, :2] = V[:, :2] @ rot.T
            self.add(CRANK, (P, q, pin[2]), glow=0.8)
            web = np.r_[circle(0.2, 14, 0, THROW, 0.05 * PI, 0.95 * PI),
                        [(-0.2, 0.05)], circle(0.5, 22, 0, 0, 1.08 * PI, 1.92 * PI),
                        [(0.2, 0.05)]]
            for z0 in (z - 0.29, z + 0.2):
                g = extrude(web @ rot.T, z0, z0 + 0.09, c(2300), edges=0.4)
                self.add(CRANK, g, glow=0.75)
        share(None)
        fly = extrude(gear(0.92, 90, 0.045), 2.2, 2.3, c(6500), edges=0.3, caps=0.75,
                      corner=200, holes=[(0.55 * np.cos(q), 0.55 * np.sin(q), 0.13)
                                         for q in np.arange(6) * PI / 3])
        self.add(CRANK, fly, glow=0.5)
        for q in np.arange(6) * PI / 3:
            h = circle(0.13, 220, 0.55 * np.cos(q), 0.55 * np.sin(q))
            self.add(CRANK, (np.c_[h, np.full(220, 2.2)],
                             np.tile([0, 0, -1.0], (220, 1)), np.ones(220)), glow=0.8)
        for z0 in (FRONT - 0.33, FRONT - 0.2):      # two chain sprockets on the nose
            self.add(CRANK, extrude(gear(0.155, 18, 0.03), z0, z0 + 0.06, c(700),
                                    corner=200), glow=0.9)
        pulley = [(0.05, -0.62), (0.4, -0.62), (0.4, -0.58), (0.33, -0.56), (0.4, -0.54),
                  (0.4, -0.5), (0.33, -0.48), (0.4, -0.46), (0.4, -0.42), (0.1, -0.42)]
        self.add(CRANK, turned(lathe([(r, FRONT + h) for r, h in pulley], c(2600), 0.4)),
                 glow=0.6)
        for q in np.arange(5) * 2 * PI / 5:         # marks that show it turning
            h = circle(0.055, 90, 0.23 * np.cos(q), 0.23 * np.sin(q))
            self.add(CRANK, (np.c_[h, np.full(90, FRONT - 0.625)],
                             np.tile([0, 0, -1.0], (90, 1)), np.ones(90)), glow=0.9)

        # pistons: crown, three ring grooves, skirt; pin bosses
        r = BORE - 0.012
        prof = [(0, CROWN), (0.3, CROWN), (0.32, CROWN - 0.012), (r - 0.015, CROWN), (r, CROWN - 0.015)]
        for g in (0.05, 0.095, 0.14):
            prof += [(r, CROWN - g), (r - 0.025, CROWN - g), (r - 0.025, CROWN - g - 0.018),
                     (r, CROWN - g - 0.018)]
        prof += [(r, SKIRT), (r - 0.05, SKIRT)]
        rodz = 0.075
        beam = np.r_[circle(0.2, 26, 0, 0, 0.72 * PI, 2.28 * PI), [(0.07, 0.3), (0.05, ROD - 0.16)],
                     circle(0.11, 18, 0, ROD, -0.32 * PI, 1.32 * PI), [(-0.05, ROD - 0.16), (-0.07, 0.3)]]
        for i in range(8):
            share(i)
            self.add(PISTON, lathe(prof, c(3300), 0.32), i, glow=1.0)
            self.add(CONROD, extrude(beam, -rodz, rodz, c(1900), edges=0.4,
                                     holes=[(0, 0, 0.12), (0, ROD, 0.06)]), i, glow=0.8)

        # camshafts, lobes, sprockets
        share(None)
        for b in range(2):
            sd = -1 if b == 0 else 1
            for j in range(2):
                idx = b * 2 + j
                self.add(CAM, turned(lathe([(0.045, FRONT - 0.2), (0.045, 1.9)], c(700), 0.05)),
                         idx, glow=0.6)
                z0 = FRONT - (0.33 if b == 0 else 0.2)
                sp = extrude(gear(0.335, 36, 0.03), z0, z0 + 0.06, c(1700), corner=200,
                             caps=0.7, holes=[(0.2 * np.cos(q), 0.2 * np.sin(q), 0.07)
                                              for q in np.arange(5) * 2 * PI / 5])
                self.add(CAM, sp, idx, glow=0.75)
                for q in np.arange(5) * 2 * PI / 5:
                    h = circle(0.07, 70, 0.2 * np.cos(q), 0.2 * np.sin(q))
                    self.add(CAM, (np.c_[h, np.full(70, z0)],
                                   np.tile([0, 0, -1.0], (70, 1)), np.ones(70)), idx)
                for cyl in np.flatnonzero(SIDE == sd):
                    # the lobe is the lift curve itself, wrapped around the shaft
                    a = np.linspace(0, 2 * PI, 72, endpoint=False)
                    down = self.cam_down(sd, j)
                    phi = np.degrees(down - a) * 2 - FIRE[cyl]
                    rr = CAM_R + LIFT * lift(phi, j == 1)
                    lobe = np.stack([rr * np.cos(a), rr * np.sin(a)], 1)
                    share(cyl)
                    for dz in (-0.17, 0.17):
                        z = CYL_Z[cyl] + dz
                        self.add(CAM, extrude(lobe, z - 0.045, z + 0.045, c(330), corner=200,
                                              edges=0.45), idx, glow=0.9)
                share(None)

        # 32 valves and their springs
        head = [(0, 0), (0.125, 0), (0.135, 0.014), (0.06, 0.05), (0.02, 0.1), (0.02, STEM)]
        turns = 6
        for i in range(8):
            share(i)
            tq = np.linspace(0, 1, c(340))
            coil = np.stack([0.062 * np.cos(2 * PI * turns * tq), tq,
                             0.062 * np.sin(2 * PI * turns * tq)], 1)
            for j in range(2):
                for m in range(2):
                    self.add(VALVE, lathe(head, c(270), 0.4), i, sub=j * 2 + m, glow=1.0)
                    self.add(SPRING, (np.repeat(coil, 1, 0), coil * [1, 0, 1] / 0.062,
                                      np.zeros(len(coil))), i, sub=j * 2 + m, glow=0.8)

        # two timing chains
        share(None)
        for b in range(2):
            m = c(4200)
            link = np.arange(m) % LINKS
            a = 2 * PI * ((np.arange(m) * GOLD) % 1)
            u = 0.5 + 0.5 * np.cos(a)
            P = np.stack([(link + u) / LINKS, 0.026 * np.sin(a),
                          np.where(np.arange(m) // LINKS % 2, 0.03, -0.03)], 1)
            self.add(CHAIN, (P, np.tile([0, 0, -1.0], (m, 1)), np.zeros(m)), b, glow=1.0)

        # intake trumpets and exhaust headers
        for i in range(8):
            share(i, near=3.4)
            L = IN_LINE[i]
            q = np.linspace(0, 1, len(L))
            rad = 0.15 + 0.13 * np.exp(-q / 0.035) + 0.03 * np.exp(-q / 0.12)
            self.add(STATIC, pipe(L[:150], rad[:150], c(2100)), i, glow=0.5, sub=1)
            rim = circle(rad[0], c(260), L[0, 0], L[0, 2])
            self.add(STATIC, (np.stack([rim[:, 0], np.full(len(rim), L[0, 1]), rim[:, 1]], 1),
                              np.tile([0, 1.0, 0], (len(rim), 1)), np.ones(len(rim))), i,
                     glow=1.0, sub=1)
            self.add(STATIC, pipe(OUT_LINE[i][22:150], 0.115, c(1700)), i, glow=0.42, sub=2)
        share(None)
        for sd in (-1, 1):                          # collectors
            L = spline([(sd * 1.68, -1.02, 1.7), (sd * 1.68, -1.02, 2.4), (sd * 1.68, -1.02, 3.3)])[0]
            q = np.linspace(0, 1, len(L))
            self.add(STATIC, pipe(L, 0.27 - 0.09 * np.clip(q / 0.35, 0, 1), c(2200), rings=2),
                     8, glow=0.42, sub=3)

        # see-through: cylinder walls, block, heads, cam covers, oil pan
        for i in range(8):
            share(i)
            g = lathe([(BORE, 0.52), (BORE, DECK)], c(1500), 0.34)
            self.add(GHOST, g, i, glow=0.3, edge=2.6, sub=1)
            # the roof of the chamber: two slopes and the ridge between them
            m = c(520)
            t, a = even(m)
            rr, a = BORE * np.sqrt(t), 2 * PI * a
            p, z = rr * np.cos(a), rr * np.sin(a)
            s = DECK + ROOF * (1 - np.abs(p) / BORE)
            nn = np.stack([np.sign(p) * 0.46, np.full(m, 0.89), 0 * p], 1)
            self.add(GHOST, (np.stack([p, s, z], 1), nn, np.zeros(m)), i, glow=0.3, sub=1)
            plug = lathe([(0.018, ROOF - 0.05), (0.035, ROOF), (0.05, ROOF + 0.05),
                          (0.05, ROOF + 0.3), (0.03, ROOF + 0.32), (0.03, ROOF + 0.72)],
                         c(330), 0.4)
            self.add(GHOST, (plug[0] + [0, DECK, 0], plug[1], plug[2]), i, glow=0.75, sub=2)
        share(None)
        o, q = bank(-1, -0.5, DECK), bank(-1, 0.5, DECK)
        half = [(-0.72, -0.42), (-0.78, 0.2), o, q]
        poly = np.array(half + [(0, 0.62)] + [(-x, y) for x, y in half[::-1]])
        self.add(GHOST, extrude(poly, FRONT, 1.98, c(9500), edges=0.55, caps=0.35), 0,
                 glow=0.15, edge=5.0, sub=3)
        for sd in (-1, 1):
            hp = [(-0.52, DECK), (-0.6, DECK + 0.62), (-0.62, CAM_S + 0.02), (-0.55, CAM_S + 0.2),
                  (-0.32, CAM_S + 0.22), (-0.2, CAM_S + 0.06), (0.2, CAM_S + 0.06),
                  (0.32, CAM_S + 0.22), (0.55, CAM_S + 0.2), (0.62, CAM_S + 0.02),
                  (0.6, DECK + 0.62), (0.52, DECK)]
            hp = np.array([bank(sd, p, s) for p, s in hp])
            self.add(GHOST, extrude(hp, FRONT, 1.98, c(7500), edges=0.6, caps=0.35), 0,
                     glow=0.13, edge=3.6, sub=4)
        pan = np.array([(-0.72, -0.44), (-0.6, -0.72), (-0.42, -1.0), (0.42, -1.0),
                        (0.6, -0.72), (0.72, -0.44)])
        self.add(GHOST, extrude(pan, FRONT, 1.98, c(4200), edges=0.55, caps=0.3), 0,
                 glow=0.14, edge=5.0, sub=5)

        used = sum(len(q[0]) for q in self.rows)
        gas = self.n - used - c(640)
        print(f"grains on parts {used:,}, gas {gas:,}", flush=True)
        assert gas > 8000 * k, "too many grains on the parts"
        zero = lambda m: (np.zeros((m, 3)), np.zeros((m, 3)), np.zeros(m))
        part = np.array([0.72] + [0.04] * 7) if self.focus else np.full(8, 0.125)
        for total, kind in ((gas, GAS), (c(640), SPARK)):
            m = (part * total).astype(int)
            m[0] += total - m.sum()
            for i in range(8):
                self.add(kind, zero(m[i]), i)

        cols = [np.concatenate(q) for q in zip(*self.rows)]
        mix = np.random.default_rng(3).permutation(len(cols[0]))[: self.n]
        self.P, self.N, self.glow, self.kind, self.idx, self.sub, self.edge = [q[mix] for q in cols]
        self.at = {k_: np.flatnonzero(self.kind == k_) for k_ in range(11)}
        r = np.random.default_rng(5)
        self.blur = r.random(self.n)                # each grain's moment in the shutter
        self.r = r.random((self.n, 8))
        del self.rows

    @staticmethod
    def cam_down(sd, j):                # angle of the direction cam -> valve
        x0, y0 = bank(sd, CAM_P[j], CAM_S)
        x1, y1 = bank(sd, SEAT_P[j], SEAT_S)
        return np.arctan2(y1 - y0, x1 - x0)


def turn(x, y, a):                      # rotate, positive from up towards -x
    c, s = np.cos(a), np.sin(a)
    return x * c - y * s, x * s + y * c


def tint(heat):                         # flame colour: dim red, orange, white
    h = np.clip(heat, 0, 1)[:, None]
    red, orange, white = (np.array(q, np.float32) for q in
                          ((0.95, 0.16, 0.02), (1.0, 0.48, 0.10), (1.0, 0.86, 0.62)))
    return np.where(h < 0.5, red + (orange - red) * h * 2, orange + (white - orange) * (h * 2 - 1))


BLUE = np.array([0.22, 0.52, 1.0], np.float32)
PALE = np.array([0.50, 0.76, 1.0], np.float32)


def pose(pool, theta, T, shell=1.0, fire_colour=True, cut=0.0, power=1.0, hot=0.0):
    """Every grain for the crank angle theta (degrees, one value per grain).
    power is the strength of the fire, hot (0..1) makes the headers glow.
    cut (0..1) fades everything but cylinder 1, seen from the front.
    Returns x y z, brightness, colour, normals, and who hides what."""
    n = pool.n
    X, N = np.zeros((n, 3)), np.zeros((n, 3))
    B, C = pool.glow.copy(), np.tile(BLUE, (n, 1))
    solid = np.ones(n)
    a = np.radians(theta)

    def heat(cyl, th):                  # light of the burning gas, by cylinder
        phi = (th - FIRE[cyl]) % 720
        return power * np.where(phi < 200, np.exp(-phi / 55), 0.0) * np.clip(phi / 6, 0, 1)

    def warm(i, h, gain):               # firelight on the metal around it
        B[i] += gain * h
        k = np.clip(h * 1.6, 0, 1)[:, None]
        C[i] = C[i] * (1 - k) + (tint(0.35 + 0.5 * h) if fire_colour else PALE) * k

    # the crank
    i = pool.at[CRANK]
    x, y = turn(*pool.P[i, :2].T, a[i])
    X[i] = np.c_[x, y, pool.P[i, 2]]
    x, y = turn(*pool.N[i, :2].T, a[i])
    N[i] = np.c_[x, y, pool.N[i, 2]]

    # pistons
    i = pool.at[PISTON]
    c, L, q = pool.idx[i], pool.P[i], pool.N[i]
    s = piston_at(theta[i] - FIRE[c])
    x, y = bank(SIDE[c], L[:, 0], L[:, 1] + s)
    X[i] = np.c_[x, y, L[:, 2] + CYL_Z[c]]
    x, y = bank(SIDE[c], q[:, 0], q[:, 1])
    N[i] = np.c_[x, y, q[:, 2]]
    warm(i, heat(c, theta[i]) * np.clip((L[:, 1] - 0.05) / 0.12, 0, 1), 1.2)

    # connecting rods: from the crank pin to the piston pin
    i = pool.at[CONROD]
    c, L, q = pool.idx[i], pool.P[i], pool.N[i]
    w = a[i] + np.radians(PIN_A[PIN[c]])
    px, py = -THROW * np.sin(w), THROW * np.cos(w)
    ex, ey = bank(SIDE[c], 0, piston_at(theta[i] - FIRE[c]))
    ux, uy = (ex - px) / ROD, (ey - py) / ROD
    X[i] = np.c_[px + uy * L[:, 0] + ux * L[:, 1], py - ux * L[:, 0] + uy * L[:, 1],
                 L[:, 2] + CYL_Z[c]]
    N[i] = np.c_[uy * q[:, 0] + ux * q[:, 1], -ux * q[:, 0] + uy * q[:, 1], q[:, 2]]

    # camshafts, at half the speed of the crank
    i = pool.at[CAM]
    c = pool.idx[i]
    sd, j = np.where(c < 2, -1, 1), c % 2
    x, y = turn(*pool.P[i, :2].T, a[i] / 2)
    cx, cy = bank(sd, CAM_P[j], CAM_S)
    X[i] = np.c_[x + cx, y + cy, pool.P[i, 2]]
    x, y = turn(*pool.N[i, :2].T, a[i] / 2)
    N[i] = np.c_[x, y, pool.N[i, 2]]

    # valves and springs
    for kind in (VALVE, SPRING):
        i = pool.at[kind]
        c, L, q = pool.idx[i], pool.P[i], pool.N[i]
        j, m = pool.sub[i] // 2, pool.sub[i] % 2
        up = LIFT * lift(theta[i] - FIRE[c], j == 1)
        h = L[:, 1] - up if kind == VALVE else 0.27 + L[:, 1] * (STEM - 0.03 - up - 0.27)
        p = SEAT_P[j] + AXIS_P[j] * h + AXIS_S * L[:, 0]
        s = SEAT_S + AXIS_S * h - AXIS_P[j] * L[:, 0]
        x, y = bank(SIDE[c], p, s)
        X[i] = np.c_[x, y, L[:, 2] + CYL_Z[c] + np.where(m, 0.17, -0.17)]
        x, y = bank(SIDE[c], AXIS_P[j] * q[:, 1] + AXIS_S * q[:, 0],
                    AXIS_S * q[:, 1] - AXIS_P[j] * q[:, 0])
        N[i] = np.c_[x, y, q[:, 2]]
        if kind == VALVE:
            warm(i, heat(c, theta[i]) * (L[:, 1] < 0.12), 1.0)

    # chains run at the speed of the sprocket teeth
    i = pool.at[CHAIN]
    for b in range(2):
        k = i[pool.idx[i] == b]
        loop, total = CHAINS[b]
        u = (pool.P[k, 0] + a[k] * 0.18 / total) % 1 * 720
        e = np.arange(721)
        x, y = np.interp(u, e, loop[:, 0]), np.interp(u, e, loop[:, 1])
        d = np.gradient(loop, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        tx, ty = np.interp(u, e, d[:, 0]), np.interp(u, e, d[:, 1])
        o = pool.P[k, 1]
        X[k] = np.c_[x + ty * o, y - tx * o,
                     pool.P[k, 2] + FRONT - (0.3 if b == 0 else 0.17)]
        N[k] = pool.N[k]

    # pipes: they glow where the hot gas is
    i = pool.at[STATIC]
    X[i], N[i] = pool.P[i], pool.N[i]
    solid[i] = 0
    if hot > 0:                         # hottest next to the engine
        k = i[pool.sub[i] == 2]
        near = np.clip(1.25 - 0.55 * np.hypot(np.abs(X[k, 0]) - 1.75, X[k, 1] - 0.9), 0, 1)
        warm(k, 0.8 * hot * near, 0.55)

    # the see-through shell; cylinder walls light up when their gas burns
    i = pool.at[GHOST]
    g = pool.sub[i]
    X[i], N[i] = pool.P[i], pool.N[i]
    k = i[(g == 1) | (g == 2)]
    c, L, q = pool.idx[k], pool.P[k], pool.N[k]
    x, y = bank(SIDE[c], L[:, 0], L[:, 1])
    X[k] = np.c_[x, y, L[:, 2] + CYL_Z[c]]
    x, y = bank(SIDE[c], q[:, 0], q[:, 1])
    N[k] = np.c_[x, y, q[:, 2]]
    B[i] *= np.where(g >= 3, shell, 1.0)
    k = i[g == 1]
    c = pool.idx[k]
    crown = piston_at(theta[k] - FIRE[c]) + CROWN
    warm(k, heat(c, theta[k]) * (pool.P[k, 1] > crown), 0.8)
    solid[i] = 0

    gas(pool, theta, T, X, B, C, fire_colour)
    for kind in (GAS, SPARK):
        B[pool.at[kind]] *= power
    solid[pool.at[GAS]] = solid[pool.at[SPARK]] = 0
    if cut > 0:
        kind, idx, z = pool.kind, pool.idx, X[:, 2]
        keep = np.where(z > -1.02, 0.07 * (z < 1.9), 1.0)       # the rows behind
        keep = np.where((X[:, 0] > 0.62) & (z <= -1.02), 0.2, keep)     # cylinder 2
        keep = np.where((kind == CHAIN) | (z < -1.93), 0.0, keep)       # the front drive
        keep = np.where((kind == GHOST) & (pool.sub >= 3), 0.25 * (z < 0), keep)
        web = (kind == CRANK) & (z < PIN_Z[0] - 0.1) & (z > -1.93)
        keep = np.where(web, 0.45, keep)            # look through the front web
        solid[(web | (keep < 0.3)) & (pool.r[:, 6] < cut)] = 0      # bit by bit
        B *= 1 + (keep - 1) * cut
    return X, B, C, N, solid


def gas(pool, theta, T, X, B, C, fire_colour):
    """One grain of gas lives for two cycles: down the trumpet, squeezed,
    burnt, and out through the header."""
    i = pool.at[GAS]
    c, r = pool.idx[i], pool.r[i]
    half = (r[:, 0] * 2).astype(int)    # half of them one cycle behind
    phi = (theta[i] - FIRE[c] + 720 * half) % 1440 - 720    # it burns at zero
    enter = -350 + 180 * r[:, 1]        # when it passes the valves
    leave = 155 + 190 * r[:, 1]
    # its place in the cylinder: tumbling, between the piston and the roof
    s0 = piston_at(phi) + CROWN
    ang = 2 * PI * r[:, 2] + np.radians(phi) * 0.45
    rad = (BORE - 0.02) * np.sqrt(r[:, 3])
    p, z = rad * np.cos(ang), rad * np.sin(ang)
    top = DECK + ROOF * (1 - np.abs(p) / BORE)
    s = s0 + 0.01 + (top - s0 - 0.02) * r[:, 4]
    x, y = bank(SIDE[c], p, s)
    home = np.c_[x, y, z + CYL_Z[c]]

    def along(lines, frames, f, width):             # inside a pipe
        k = np.clip(f, 0, 1) * (lines.shape[1] - 1)
        k0 = np.minimum(k.astype(int), lines.shape[1] - 2)
        w = (k - k0)[:, None]
        at = lambda q: q[c, k0] * (1 - w) + q[c, k0 + 1] * w
        o = width * np.sqrt(r[:, 3])
        return (at(lines) + at(frames[1]) * (o * np.cos(ang))[:, None]
                + at(frames[2]) * (o * np.sin(ang))[:, None])

    fin = 1 - (enter - phi) / 260                   # on the way in, 0..1
    fout = (phi - leave) / 330                      # on the way out, 0..1
    way_in = along(IN_LINE, IN_FRAME, fin, 0.11)
    # above the trumpet: air drawn in from all around
    above = np.clip(-fin, 0, 0.6)[:, None]
    way_in = way_in + above * np.c_[0.9 * np.cos(ang) * r[:, 3], 1.1 + 0 * ang,
                                    0.9 * np.sin(ang) * r[:, 3]]
    way_out = along(OUT_LINE, OUT_FRAME, fout, 0.085)
    settle = np.clip((phi - enter) / 40, 0, 1)
    settle = (settle * settle * (3 - 2 * settle))[:, None]
    part = np.clip((phi - leave) / 30 + 1, 0, 1)[:, None]
    P = np.where((phi < enter)[:, None], way_in, way_in * (1 - settle) + home * settle)
    P = np.where((phi > leave - 30)[:, None], home * (1 - part) + way_out * part, P)
    X[i] = P
    # flame front: starts at the plug, crosses the chamber
    from_plug = np.sqrt(p ** 2 + z ** 2 + (top - s) ** 2) / BORE
    lit = np.clip((phi + 6 - 22 * from_plug) / 8, 0, 1)
    burn = lit * np.exp(-np.maximum(phi, 0) / 75)
    squeeze = np.clip((phi + 180) / 180, 0, 1) * (phi < 0)
    air = 0.75 + 1.5 * squeeze ** 2
    fade = np.clip((fin + 0.6) / 0.6, 0, 1) * (phi < enter) + (phi >= enter)
    smoke = 0.75 * np.clip(1 - fout, 0, 1)
    B[i] = np.where(phi > leave, smoke, air * fade * (1 - lit) + lit * (0.4 + 7.0 * burn))
    if fire_colour:
        hot = np.where(phi > leave, 0.30 * np.clip(1 - 1.4 * fout, 0, 1), 0.25 + 0.75 * burn)
        k = np.where(phi > leave, np.clip(1.3 - 1.7 * fout, 0, 1), lit)[:, None]
        C[i] = PALE * (1 - k) + tint(hot) * k
    else:
        C[i] = PALE
    # the spark, just before the fire
    if pool.focus:                                  # crowded: each grain dimmer
        q = np.clip((260 - phi) / 120, 0, 1)
        B[i] *= 0.3 + 0.25 * (phi > -8) * q * q * (3 - 2 * q)
    i = pool.at[SPARK]
    c, r = pool.idx[i], pool.r[i]
    phi = (theta[i] - FIRE[c] + 360) % 720 - 360
    on = (phi > -26) & (phi < 8)
    q = r[:, 0]
    zig = 0.03 * np.sin(40 * q + 60 * T + c) * np.sin(PI * q) + 0.012 * (r[:, 1] - 0.5)
    x, y = bank(SIDE[c], zig, DECK + ROOF - 0.05 - 0.09 * q)
    X[i] = np.c_[x, y, CYL_Z[c] + 0.03 * np.cos(31 * q + 47 * T) * np.sin(PI * q)]
    B[i] = on * 5.0
    C[i] = np.array([0.75, 0.88, 1.0])


def pair(near, wide):
    """Reorder one pool so that each grain keeps its part when it can."""
    key = lambda q: q.kind * 10_000 + q.idx * 100 + q.sub
    a, b = key(wide), key(near)
    order, same = np.full(wide.n, -1), np.zeros(wide.n, bool)
    spare_b = []
    for k in np.union1d(a, b):
        ia, ib = np.flatnonzero(a == k), np.flatnonzero(b == k)
        m = min(len(ia), len(ib))
        order[ia[:m]] = ib[:m]
        same[ia[:m]] = True
        spare_b.append(ib[m:])
    order[order < 0] = np.concatenate(spare_b)
    for name in ("P", "N", "glow", "kind", "idx", "sub", "edge", "r"):
        setattr(near, name, getattr(near, name)[order])
    for name in ("P", "N", "glow", "edge", "r"):     # these do not move at all
        getattr(near, name)[same] = getattr(wide, name)[same]
    near.at = {k: np.flatnonzero(near.kind == k) for k in range(11)}
    near.blur = wide.blur
    return near


def apart(pool):
    """Where every part drifts to when the engine lets go: along its own axis."""
    D = np.zeros((pool.n, 3))
    kind, idx, sub = pool.kind, pool.idx, pool.sub
    out = lambda side, s, p=0.0: np.stack(bank(side, p, s), 1)

    def put(i, side, s, p=0.0, y=0.0, z=0.0):
        D[i, :2] = out(side, np.full(len(i), 1.0) * s, np.full(len(i), 1.0) * p)
        D[i, 1] += y
        D[i, 2] = z

    i = pool.at[CRANK]
    D[i, 1] = -1.5
    i = i[pool.P[i, 2] > 2.1]
    D[i, 2] = 0.9
    i = pool.at[CRANK]
    i = i[pool.P[i, 2] < FRONT - 0.36]
    D[i, 2] = -0.9
    i = pool.at[CONROD]
    put(i, SIDE[idx[i]], 0.35, y=-0.45, z=CYL_Z[idx[i]] * 0.25)
    i = pool.at[PISTON]
    put(i, SIDE[idx[i]], 0.95, y=0.0, z=CYL_Z[idx[i]] * 0.25)
    for kd in (VALVE, SPRING):
        i = pool.at[kd]
        j = sub[i] // 2
        put(i, SIDE[idx[i]], 1.55 + (0.3 if kd == SPRING else 0), p=0.3 * LEAN[j],
            y=0.15, z=CYL_Z[idx[i]] * 0.25)
    i = pool.at[CAM]
    put(i, np.where(idx[i] < 2, -1, 1), 2.1, p=0.45 * LEAN[idx[i] % 2], y=0.2)
    i = pool.at[CHAIN]
    put(i, np.where(idx[i] == 0, -1, 1), 0.8, z=-1.5)
    i = pool.at[STATIC]
    sd = np.sign(pool.P[i, 0])
    up = sub[i] == 1
    D[i, 0] = np.where(up, 0.45, 1.0) * sd
    D[i, 1] = np.where(up, 2.1, -1.15)
    D[i, 2] = np.where(up, pool.P[i, 2] * 0.25, 0.25)
    i = pool.at[GHOST]
    g = sub[i]
    k = i[(g == 1) | (g == 2)]
    put(k, SIDE[idx[k]], np.where(sub[k] == 1, 0.55, 2.4), z=CYL_Z[idx[k]] * 0.25)
    k = i[g == 4]
    put(k, np.sign(pool.P[k, 0]), 1.15)
    k = i[g == 5]
    D[k, 1] = -2.3
    return D
