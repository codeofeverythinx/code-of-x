"""Code of everything: a skyscraper.

Everything is 180,000 particles. Each shape function gives every particle
its position, brightness and the direction its surface faces (the normal);
a fixed light hits that direction and the tower gains volume.

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started
"""

import json
from pathlib import Path

import numpy as np

from parcacik_film4 import render

N = 180_000
PI = np.pi
ZERO = 0.0
EVENTS = json.loads((Path(__file__).parent / "cikti" / "skyscraper_beats.json")
                    .read_text(encoding="utf-8"))["events"]
BEEPS = np.array(EVENTS["beeps"])        # the timer beeps, in seconds
BLAST, FINAL = EVENTS["blast"], EVENTS["final"]
T_TIMER = 28.3                          # the dive starts down the front

G = -2.55                               # street level
FH = 0.055                              # one floor
FLOORS = 88
ROOF = G + FLOORS * FH
SPIRE = 0.3                             # the taller of two antennas
HEIGHT = FLOORS * FH + SPIRE
BOMB = np.array([0.0, G, 0.0])          # in the middle of the lobby floor
DOWN = -PI / 2 + 0.002                  # camera pitch: straight down


def rnd(a, n):                          # a new random number from the same one
    return (a * n) % 1


def hsh(a, s):                          # a random number from any number
    return (np.sin(a * 12.9898 + s * 78.233) * 43758.5453) % 1


def gauss(a, b):                        # bell curve from two uniform numbers
    return np.sqrt(-2 * np.log(np.clip(a, 1e-9, 1))) * np.cos(2 * PI * b)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def surface(x, y, z, p, nx, ny, nz):    # position, brightness, facing
    return x, y, z, p, 0.0, nx, ny, nz


def point(x, y, z, p):                  # no surface, glows by itself
    return x, y, z, p, 0.0, ZERO, ZERO, ZERO


def combine(part, *parts):              # deal particles out to their groups
    full = lambda a: np.broadcast_to(np.asarray(a, float), part.shape)
    return tuple(np.choose(part, [full(p[i]) for p in parts]) for i in range(8))


# ── the floor plan: a square with cut corners, 1 unit from the middle ──
CUT = 0.22
CORNERS = np.array([(1 - CUT, 1), (1, 1 - CUT), (1, CUT - 1), (1 - CUT, -1),
                    (CUT - 1, -1), (-1, CUT - 1), (-1, 1 - CUT), (CUT - 1, 1)])
EDGE = np.roll(CORNERS, -1, 0) - CORNERS
LONG = np.linalg.norm(EDGE, axis=1)
RUN = np.r_[0, np.cumsum(LONG)]
AROUND = RUN[-1]


def outline(s):                         # s: 0..1 around the plan
    a = (s % 1) * AROUND
    k = np.clip(np.searchsorted(RUN, a, "right") - 1, 0, 7)
    f = ((a - RUN[k]) / LONG[k])[:, None]
    x, z = (CORNERS[k] + EDGE[k] * f).T
    return x, z, -EDGE[k, 1] / LONG[k], EDGE[k, 0] / LONG[k]


# three setbacks; low floors get extra grains for the close-up at the door
LEVEL = np.arange(FLOORS)
HALF = np.select([LEVEL < 32, LEVEL < 60], [0.6, 0.52], 0.45)
DENSE = 1 + 3 * np.exp(-LEVEL / 4)
SHARE = np.cumsum(HALF * DENSE)
SHARE /= SHARE[-1]
STEPS = np.array([(G + 32 * FH, 0.6, 0.52), (G + 60 * FH, 0.52, 0.45),
                  (ROOF, 0.45, 0.0)])


def facade(u, v, w):                    # glass, floor slabs, fins
    f = np.minimum(np.searchsorted(SHARE, rnd(u, 3)), FLOORS - 1)
    a, fy, s = HALF[f], rnd(w, 7), rnd(v, 5)
    bay = s * AROUND * a / 0.07         # window bays
    crown = f >= 84                     # the top four floors: open fins
    s = np.where(crown, (np.floor(bay) + 0.05) * 0.07 / (AROUND * a), s)
    x, z, nx, nz = outline(s)
    hall = f < 3                        # a tall glass lobby, set back
    r = np.where(hall, a - 0.04, a)
    slab = np.where(hall, (f == 2) & (fy > 0.87), fy < 0.13)
    lit = hsh(f * 131 + np.floor(bay), 1) > 0.7     # some offices lit
    glass = np.where(hall, 0.42, np.where(lit, 0.62, 0.16))
    p = np.select([crown, slab, bay % 1 < 0.1], [0.9, 0.95, 0.7], glass)
    p = p * (0.75 + 0.5 * rnd(u, 11)) / DENSE[f] ** 0.6
    y = G + (f + fy) * FH
    return surface(x * r, y, z * r, p, nx, 0 * y, nz)


def lobby(u, v, w):                     # columns, door canopy, tiled floor
    x, z, nx, nz = outline((np.floor(rnd(v, 5) * 40) + 0.5) / 40)
    r = 0.6 + 0.006 * gauss(rnd(u, 7), rnd(v, 9))
    y = G + 3 * FH * rnd(u, 3)
    column = surface(x * r, y, z * r, 0.85, nx, 0 * y, nz)
    cx, cz = (rnd(u, 17) - 0.5) * 0.5, -0.6 - 0.16 * rnd(v, 19)
    rim = (np.abs(cx) > 0.24) | (cz < -0.755)
    canopy = surface(cx, G + 2.8 * FH, cz, np.where(rim, 1.0, 0.5), 0, 1, 0)
    fx, fz, _, _ = outline(rnd(v, 23))
    fr = 0.56 * np.sqrt(rnd(u, 21))
    fx, fz = fx * fr, fz * fr
    tile = ((fx % 0.08) < 0.005) | ((fz % 0.08) < 0.005)
    floor = surface(fx, G + 0 * fx, fz, np.where(tile, 0.4, 0.12), 0, 1, 0)
    part = np.searchsorted([0.5, 0.65], rnd(w, 13), "right")
    return combine(part, column, canopy, floor)


# inside: an open atrium in the middle, a corridor ring, offices around it
ATRIUM, HALL = 0.17, 0.3
OFFICE = 3 + np.arange(81)              # floors 3..83 have rooms


def slabs(u, v, w):                     # floor plates with a bright atrium rim
    f = OFFICE[np.minimum((rnd(u, 3) * 81).astype(int), 80)]
    x, z, _, _ = outline(rnd(v, 5))
    th = np.arctan2(z, x)
    ex, ez = ATRIUM * np.cos(th), ATRIUM * np.sin(th)
    rim = rnd(w, 7) < 0.4
    k = np.where(rim, 0, np.sqrt(rnd(u, 13)))
    px, pz = ex + (x * HALF[f] - ex) * k, ez + (z * HALF[f] - ez) * k
    return surface(px, G + f * FH + 0 * px, pz, np.where(rim, 0.7, 0.12), 0, 1, 0)


def rooms(u, v, w):                     # corridor wall with doors, room walls
    f = OFFICE[np.minimum((rnd(u, 3) * 81).astype(int), 80)]
    y = G + (f + rnd(w, 7)) * FH
    th = 2 * PI * rnd(u, 13)
    door = (th * 12 / PI) % 1 < 0.15                # a door every 15 degrees
    hall = surface(HALL * np.cos(th), y, HALL * np.sin(th),
                   np.where(door, 0.0, 0.18), np.cos(th), 0, np.sin(th))
    k = np.floor(rnd(v, 17) * 12)                   # 12 rooms per floor
    ox, oz, _, _ = outline((k + 0.5) / 12 + 0.02 * (f // 30))
    ox, oz = ox * HALF[f], oz * HALF[f]
    dl = np.hypot(ox, oz)
    s = HALL / dl + (1 - HALL / dl) * rnd(v, 19)
    wall = surface(ox * s, y, oz * s, 0.16, -oz / dl, 0, ox / dl)
    return combine((rnd(w, 23) < 0.6).astype(int), hall, wall)


def stairs(u, v, w):                    # a spiral stair around the atrium
    turn = rnd(u, 3) * 81 / 2           # half a turn per floor
    tread = np.floor(turn * 24)         # 24 treads per turn
    a = 2 * PI * (tread + 0.9 * rnd(v, 5)) / 24
    y = G + 3 * FH + tread / 12 * FH
    r = 0.11 + 0.06 * rnd(v, 11)
    nose = rnd(v, 5) > 0.88             # the front edge of each step
    step = surface(r * np.cos(a), y, r * np.sin(a), np.where(nose, 0.9, 0.35),
                   0, 1, 0)
    b = 2 * PI * turn                   # handrail on the inside, rising
    rail = point(0.11 * np.cos(b), G + 3 * FH + 2 * turn * FH + 0.03,
                 0.11 * np.sin(b), 0.9)
    edge = surface(ATRIUM * np.cos(b), G + 3 * FH + 2 * turn * FH - 0.004,
                   ATRIUM * np.sin(b), 0.6, -np.cos(b), 0, -np.sin(b))
    part = np.searchsorted([0.6, 0.85], rnd(w, 7), "right")
    return combine(part, step, rail, edge)


def roofs(u, v, w):                     # the setback terraces and the top
    k = np.searchsorted([0.25, 0.45], rnd(w, 17), "right")
    y, hi, lo = STEPS[k].T
    r = np.sqrt(lo ** 2 + (hi ** 2 - lo ** 2) * rnd(u, 3))
    x, z, _, _ = outline(rnd(v, 5))
    edge = r > hi - 0.012
    ring = (k == 2) & (np.abs(r - 0.24) < 0.008)    # landing ring on top
    p = np.select([edge, ring], [0.9, 1.0], 0.28)
    return surface(x * r, y, z * r, p, 0, 1, 0)


def antennas(u, v, w, T):               # two masts off the middle, lights on
    k = (rnd(w, 23) < 0.6).astype(int)
    tall = np.array([SPIRE, 0.2])[k]
    bx, bz = np.array([0.2, -0.17])[k], np.array([0.16, -0.21])[k]
    h, a = rnd(u, 3), 2 * PI * rnd(v, 5)
    r = 0.014 - 0.01 * h
    pole = surface(bx + r * np.cos(a), ROOF + tall * h, bz + r * np.sin(a), 0.8,
                   np.cos(a), 0, np.sin(a))
    blink = 2.5 * (((T + 0.6 * k) % 1.2) < 0.15)    # they take turns
    d = 0.007 * gauss(rnd(u, 7), rnd(v, 9))
    light = point(bx + d * np.cos(a), ROOF + tall + 0.01 + d * np.sin(a),
                  bz + 0.007 * gauss(rnd(v, 11), rnd(u, 13)), 0.3 + blink)
    return combine((rnd(w, 19) < 0.25).astype(int), pole, light)


def street(u, v, w):                    # the plaza: a faint grid
    r = 0.72 + 2.9 * rnd(u, 13) ** 1.7
    a = 2 * PI * rnd(v, 17)
    x, z = r * np.cos(a), r * np.sin(a)
    grid = ((x % 0.2) < 0.012) | ((z % 0.2) < 0.012)
    p = np.where(grid, 0.3, 0.07) * np.clip(1 - (r / 3.7) ** 2, 0, 1)
    return surface(x, G + 0 * x, z, p, 0, 1, 0)


# one floor drawn in detail for the close-up while the tower rises
F_SHOW = 24
Y_SHOW = G + (F_SHOW + 0.5) * FH
WALKERS = 7
MAN = 0.034                             # a person, a bit over half a floor


def walker(u, v, T):                    # people of bright grains, walking
    j = np.minimum((rnd(u, 29) * WALKERS).astype(int), WALKERS - 1)
    r = 0.5 + 0.04 * hsh(j, 1)          # along the windows
    way = np.where(hsh(j, 2) < 0.5, 1.0, -1.0)
    th = 2 * PI * hsh(j, 3) + way * 0.025 * T / r
    stride = 2 * PI * 1.8 * T + 6 * hsh(j, 4)
    k, e = rnd(v, 31), rnd(u, 37)
    leg = np.where(rnd(v, 41) < 0.5, 1.0, -1.0)     # left or right
    swing = leg * np.sin(stride)
    dx, dy, dz = (gauss(rnd(u, n), rnd(v, n + 2)) for n in (43, 47, 53))
    dl = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2) + 1e-9
    # (forward, up, side) for head, torso, legs, arms; a man is MAN tall
    head = (0.09 * dx / dl, 0.9 + 0.09 * dy / dl, 0.09 * dz / dl)
    torso = (0.05 * dx / dl, 0.5 + 0.3 * e, 0.14 * (2 * rnd(v, 61) - 1))
    legs = (0.5 * e * np.sin(0.4 * swing), 0.5 - 0.5 * e * np.cos(0.4 * swing),
            0.07 * leg)
    arms = (-0.35 * e * np.sin(0.35 * swing), 0.78 - 0.35 * e, 0.19 * leg)
    part = np.searchsorted([0.15, 0.45, 0.8], k, "right")
    fw, up, sd = (np.choose(part, [p[i] for p in (head, torso, legs, arms)])
                  for i in range(3))
    tx, tz = -np.sin(th) * way, np.cos(th) * way    # walking direction
    rx, rz = np.cos(th), np.sin(th)
    x = r * rx + MAN * (fw * tx + sd * rx)
    z = r * rz + MAN * (fw * tz + sd * rz)
    glow = np.where(part == 0, 1.5, 1.1) * (0.8 + 0.4 * rnd(v, 59))
    return point(x, G + (F_SHOW + 0.13) * FH + MAN * up, z, glow)


def office(u, v, w, T):                 # frames, glass, lights, desks, people
    a, y0 = HALF[F_SHOW], G + F_SHOW * FH
    s = rnd(v, 61)
    upright = rnd(u, 67) < 0.6
    s = np.where(upright, np.round(s * AROUND * a / 0.07) * 0.07 / (AROUND * a), s)
    fy = np.where(upright, rnd(u, 71), np.where(rnd(u, 73) < 0.5, 0.13, 0.95))
    x, z, nx, nz = outline(s)
    frames = surface(x * (a + 0.002), y0 + fy * FH, z * (a + 0.002), 0.9,
                     nx, 0, nz)
    s2, fy2 = rnd(u, 79), 0.13 + 0.82 * rnd(v, 83)
    gx, gz, gnx, gnz = outline(s2)
    glint = ((s2 * AROUND * a / 0.07 + 0.8 * fy2) * 3) % 1 < 0.15
    glass = surface(gx * a, y0 + fy2 * FH, gz * a, np.where(glint, 0.45, 0.08),
                    gnx, 0, gnz)
    lr = np.where(rnd(u, 89) < 0.5, 0.34, 0.46)     # two rings of lamps
    la = 2 * PI * (np.floor(rnd(v, 97) * 40) + 0.5) / 40
    lj = 0.003 * gauss(rnd(u, 101), rnd(v, 103))
    lights = point((lr + lj) * np.cos(la), y0 + 0.93 * FH + 0 * la,
                   (lr - lj) * np.sin(la), 1.2)
    da = 2 * PI * (np.floor(rnd(u, 107) * 24) + 0.5) / 24     # desks
    dr, along = 0.38 + 0.03 * (2 * rnd(v, 109) - 1), 0.035 * (rnd(u, 113) - 0.5)
    desks = surface(dr * np.cos(da) - along * np.sin(da), y0 + 0.31 * FH + 0 * da,
                    dr * np.sin(da) + along * np.cos(da), 0.4, 0, 1, 0)
    ox, oz, _, _ = outline(rnd(v, 131))             # the floor they walk on
    k = a * np.sqrt(0.1 + 0.9 * rnd(u, 137))
    floor = surface(ox * k, y0 + 0.13 * FH + 0 * k, oz * k, 0.22, 0, 1, 0)
    part = np.searchsorted([0.24, 0.36, 0.45, 0.54, 0.68], rnd(w, 127), "right")
    return combine(part, frames, glass, lights, desks, floor, walker(u, v, T))


# share of grains: facade, slabs, rooms, stairs, lobby, roofs, masts, plaza,
# and the one floor in detail
SPLIT = np.array([0.0, 0.44, 0.52, 0.57, 0.65, 0.70, 0.74, 0.755, 0.87, 1.0])


def building(u, v, w, T):
    part = np.searchsorted(SPLIT[1:-1], w, "right")
    wl = (w - SPLIT[part]) / (SPLIT[part + 1] - SPLIT[part])
    return combine(part, facade(u, v, wl), slabs(u, v, wl), rooms(u, v, wl),
                   stairs(u, v, wl), lobby(u, v, wl), roofs(u, v, wl),
                   antennas(u, v, wl, T), street(u, v, wl), office(u, v, wl, T))


def on_plaza(w):
    return (w >= SPLIT[7]) & (w < SPLIT[8])


def taken(u, v, w):                     # grains that will become the timer
    return (w < SPLIT[3]) & (hsh(u * 997 + v, 5) < 0.3)


# ── the timer: seven-segment digits ──
SEG = np.array([(0.5, 2.0, 0), (1.0, 1.5, 1), (1.0, 0.5, 1), (0.5, 0.0, 0),
                (0.0, 0.5, 1), (0.0, 1.5, 1), (0.5, 1.0, 0)])   # a b c d e f g
LIT = np.array([[c in s for c in "abcdefg"] for s in ("abcdef", "bc", "abdeg")])
START = np.array([-2.55, -1.3, 0.3, 1.55])      # 0 0 : 0 N
CELL = 0.016
STICK, ROD = 0.18, 0.019                        # length, radius
BOX = BOMB + [0, 0.104, -0.012]                 # the timer box, on top
BOX_HALF = np.array([0.058, 0.026, 0.028])


def blink(T):                           # the light flashes with every beep
    past = BEEPS[BEEPS <= T]
    hit = np.exp(-(T - past[-1]) / 0.1) if len(past) else 0.0
    return 1.0 if 31.86 <= T < BLAST else hit


def bomb(u, v, w, T):
    bx, by, bz = BOMB
    kind = np.searchsorted([0.38, 0.45, 0.6, 0.86, 0.93], rnd(w, 41), "right")
    # six sticks in a bundle, lying on the street
    k = np.minimum((rnd(u, 43) * 6).astype(int), 5)
    cz, cy = (k % 3 - 1) * 2 * ROD, ROD + (k // 3) * 2 * ROD
    a = 2 * PI * rnd(v, 47)
    sx = (rnd(u, 53) - 0.5) * STICK
    cap = rnd(v, 59) < 0.12
    rr = np.where(cap, ROD * np.sqrt(rnd(u, 61)), ROD)
    sx = np.where(cap, np.sign(sx) * STICK / 2, sx)
    sticks = surface(bx + sx, by + cy + rr * np.sin(a), bz + cz + rr * np.cos(a),
                     np.where(cap, 0.5, 0.75), np.where(cap, np.sign(sx), 0),
                     np.where(cap, 0, np.sin(a)), np.where(cap, 0, np.cos(a)))
    # two straps around them
    c, s = np.cos(a), np.sin(a)
    tz, ty = np.sign(c) * np.abs(c) ** 0.3, np.sign(s) * np.abs(s) ** 0.3
    sx = np.where(rnd(u, 67) < 0.5, -0.06, 0.06) + (rnd(v, 71) - 0.5) * 0.014
    straps = surface(bx + sx, by + 2 * ROD + 2.05 * ROD * ty, bz + 3.1 * ROD * tz,
                     1.1, 0, s, c)
    # the timer box: six faces, bright edges, a dark window in front
    face = np.minimum((rnd(u, 73) * 6).astype(int), 5)
    q1, q2 = rnd(v, 79) * 2 - 1, rnd(u, 83) * 2 - 1
    axis, side = face // 2, np.where(face % 2, 1.0, -1.0)
    P = np.stack([np.where(axis == 0, side, q1),
                  np.where(axis == 1, side, np.where(axis == 0, q1, q2)),
                  np.where(axis == 2, side, q2)])
    window = (axis == 2) & (side < 0) & (np.abs(q1) < 0.85) & (np.abs(q2) < 0.7)
    rim = (np.abs(q1) > 0.93) | (np.abs(q2) > 0.93)
    case = surface(*(BOX[:, None] + P * BOX_HALF[:, None]),
                   np.select([window, rim], [0.03, 1.2], 0.6),
                   *[(axis == i) * side for i in range(3)])
    # the digits: 00:02, then 00:01, then 00:00
    left = 2 if T < EVENTS["ticks"][0] else 1 if T < EVENTS["ticks"][1] else 0
    slot = np.minimum((rnd(u, 89) * 4.4).astype(int), 4)
    g = np.minimum((rnd(v, 97) * 7).astype(int), 6)
    along, across = rnd(u, 101) - 0.5, rnd(v, 103) - 0.5
    upright = SEG[g, 2] > 0
    gx = SEG[g, 0] + np.where(upright, 0.2 * across, 0.8 * along)
    gy = SEG[g, 1] + np.where(upright, 0.8 * along, 0.2 * across)
    on = LIT[np.where(slot == 3, left, 0), g]
    dots = slot == 4                    # the colon
    gx = np.where(dots, 0.25 * across, gx + START[np.minimum(slot, 3)])
    gy = np.where(dots, np.where(along > 0, 1.4, 0.6) + 0.25 * across, gy)
    gx = gx + 0.12 * (gy - 1)           # a slight slant
    glow = np.where(on | dots, 2.2, 0.03) * (1 + 0.4 * blink(T))
    digits = point(BOX[0] + gx * CELL, BOX[1] + (gy - 1) * CELL,
                   BOX[2] - BOX_HALF[2] - 0.001 + 0 * gx, glow)
    # four wires from the box to the sticks
    i = np.minimum((rnd(u, 107) * 4).astype(int), 3)
    sd, lo = np.where(i % 2, 1.0, -1.0), i // 2
    z0 = 0 * sd
    p0 = BOX[:, None] + np.stack([sd * BOX_HALF[0], 0.007 * lo - 0.003, z0])
    p3 = BOMB[:, None] + np.stack([sd * STICK / 2, ROD + 2 * ROD * lo,
                                   2 * ROD * (2 * lo - 1)])
    p1 = p0 + np.stack([sd * 0.045, 0.035 + z0, z0 - 0.02])
    p2 = p3 + np.stack([sd * 0.035, z0, z0 - 0.035])
    e = rnd(v, 109)
    curve = ((1 - e) ** 3 * p0 + 3 * (1 - e) ** 2 * e * p1
             + 3 * (1 - e) * e ** 2 * p2 + e ** 3 * p3)
    wires = point(*(curve + 0.002 * gauss(rnd(u, 113), rnd(v, 127))), 0.9)
    # the signal light: a bright bead and its glow
    dx, dy, dz = (gauss(rnd(u, n), rnd(v, n + 2)) for n in (131, 137, 139))
    dl = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2) + 1e-9
    core = rnd(w, 149) < 0.5
    reach = np.where(core, 0.006, 0.006 + 0.035 * rnd(u, 151) ** 2)
    shine = np.where(core, 0.6 + 2.5 * blink(T),
                     1.4 * blink(T) * (1 - (reach - 0.006) / 0.035) ** 2)
    lp = BOX + [0.044, BOX_HALF[1] + 0.002, -0.016]
    led = point(lp[0] + dx / dl * reach, lp[1] + dy / dl * reach,
                lp[2] + dz / dl * reach, shine)
    return combine(kind, sticks, straps, case, digits, wires, led)


# ── 0-28 s: grains swirl around and lock in, a few floors at a time ──
def skyscraper(u, v, w, t):
    x, y, z, p, c, nx, ny, nz = building(u, v, w, t)
    plaza = on_plaza(w)
    hf = np.clip((y - G) / HEIGHT, 0, 1)
    r = np.hypot(x, z)
    # a piece = two floors and a slice of the plan; it arrives as one swarm
    side = np.floor((np.arctan2(z, x) + PI) / (2 * PI) * 24)
    piece = np.floor(hf * 60) * 37 + side
    j1, j2, j3 = hsh(piece, 1), hsh(piece, 2), hsh(piece, 3)
    land = np.where(plaza, 0.5 + 0.45 * r, 1.4 + 20.8 * hf ** 0.9 + 0.6 * j1)
    k = smooth((t - land + 1.1) / 1.1)[:, None]     # 1.1 s from swarm to place
    # the swarms circle the tower just above the rising build line
    top = G + HEIGHT * np.clip((t - 1.4) / 20.8, 0, 1) ** (1 / 0.9)
    turn = 2 * PI * j2 + (0.5 + 0.45 * j3) * t
    ring = 1.0 + 1.1 * j3 + 0.05 * gauss(rnd(u, 71), rnd(v, 73))
    hover = np.minimum(top + 0.1 + 0.7 * j1, ROOF + 0.6)
    hover = np.where(plaza, G + 0.2, hover) + 0.06 * gauss(rnd(v, 79), rnd(w, 83))
    swarm = np.stack([ring * np.cos(turn), hover, ring * np.sin(turn)], 1)
    home = np.stack([x, y, z], 1)
    lift = np.sin(PI * k) * [0, 0.3, 0]             # a short arc on the way in
    P = swarm * (1 - k) + home * k + lift
    k = k[:, 0]
    spark = np.where(t > land, 1.5 * np.exp(-(t - land) / 0.3), 0)  # weld flash
    p = np.where(k < 1, 0.45 + 0.2 * np.sin(9 * j2 + 3 * t), p) + spark
    return (*P.T, p, c, nx * k, ny * k, nz * k)


# ── 28-32 s: straight down the middle; grains rain down into a timer ──
def countdown(u, v, w, t):
    T = T_TIMER + t
    x, y, z, p, c, nx, ny, nz = building(u, v, w, T)
    # a glowing ring runs down the walls just ahead of the camera: a portal
    ahead = dive_eye(T) - 0.45
    ring = np.exp(-((y - ahead) / 0.14) ** 2) * (w < SPLIT[1]) * (T < 29.4)
    x, z, p = x * (1 + 0.4 * ring), z * (1 + 0.4 * ring), p + 3.0 * ring
    bx, by, bz, bp, _, bnx, bny, bnz = bomb(u, v, w, T)
    m = taken(u, v, w)
    k = smooth((t - 0.5 * rnd(u, 157)) / 0.7)       # each grain falls in turn
    arc = 0.25 * np.sin(PI * k)
    mix = lambda a, b: np.where(m, a * (1 - k) + b * k, a)
    return (mix(x, bx), mix(y, by) + m * arc, mix(z, bz),
            np.where(m, p * (1 - k) + bp * k + arc * 4, p), c,
            mix(nx, bnx), mix(ny, bny), mix(nz, bnz))


# ── 00:00: the shock climbs the tower and throws every piece out ──
def blast(u, v, w, t):
    x, y, z, p, c, nx, ny, nz = building(u, v, w, BLAST + t)
    fire, plaza = taken(u, v, w), on_plaza(w)
    hf = np.clip((y - G) / HEIGHT, 0, 1)
    side = np.floor((np.arctan2(z, x) + PI) / (2 * PI) * 22)
    piece = np.floor(hf * 44) * 29 + side
    h1, h2, h3 = hsh(piece, 1), hsh(piece, 2), hsh(piece, 3)
    dt = np.maximum(t - (0.03 + 1.3 * hf ** 1.15 + 0.15 * h1), 0)   # 1.4 s up
    # pieces fly away from the blast, low ones hardest, and slowly fall
    turn = np.arctan2(z - 0.3 * BOMB[2], x - 0.3 * BOMB[0]) + (h3 - 0.5) * 0.9
    speed = (1.2 * np.exp(-2 * hf) + 0.45) * (0.45 + h2)
    fly = speed * 1.4 * (1 - np.exp(-dt / 1.4)) + 0.06 * dt
    lift = (0.8 * np.exp(-2 * hf) + 0.15) * (h3 - 0.4) * (1 - np.exp(-dt / 0.7))
    shard = 0.06 * (1 - np.exp(-dt / 0.5)) + 0.03 * dt      # pieces crumble
    jx, jy, jz = (gauss(rnd(u, n), rnd(v, n + 4)) * shard for n in (163, 167, 173))
    X, Z = x + np.cos(turn) * fly + jx, z + np.sin(turn) * fly + jz
    Y = np.maximum(y + lift - 0.08 * dt ** 2 + jy, G)
    glint = np.where(dt > 0, 1.5 * np.exp(-dt / 0.3) + 1.2 * (1 - np.exp(-dt)), 0)
    P = p * 1.8 * (1 + glint)                       # loose shards catch light
    # the plaza: a ring of dust runs out over the ground
    rs = 3.6 * t ** 0.55
    rp = np.hypot(x - BOMB[0], z - BOMB[2]) + 1e-6
    push = 0.35 * (1 - np.exp(-np.maximum(rs - rp, 0) / 0.4))
    X = np.where(plaza, x + (x - BOMB[0]) / rp * push, X)
    Z = np.where(plaza, z + (z - BOMB[2]) / rp * push, Z)
    Y = np.where(plaza, G + 0.6 * push * rnd(w, 179), Y)
    P = np.where(plaza, p + 1.5 * np.exp(-((rp - rs) / 0.08) ** 2), P)
    # the fireball: the timer's grains burst into a rising sphere
    fx, fy, fz = (gauss(rnd(u, n), rnd(w, n + 6)) for n in (181, 191, 193))
    fl = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2) + 1e-9
    R = (0.9 * (1 - np.exp(-t / 0.18)) + 0.22 * t) * rnd(v, 197) ** (1 / 3)
    R = R * (1 + 0.12 * np.sin(5 * fx / fl + 3 * t))
    up = 0.55 * (1 - np.exp(-t / 0.8)) + 0.04 * t
    X = np.where(fire, BOMB[0] + fx / fl * R, X)
    Y = np.where(fire, np.maximum(BOMB[1] + up + fy / fl * R * 0.8, G), Y)
    Z = np.where(fire, BOMB[2] + fz / fl * R, Z)
    P = np.where(fire, 3.2 * np.exp(-t / 0.3) + 0.35 * np.exp(-t / 3), P)
    P = P * (1 + 1.4 * np.exp(-t / 0.12))           # the first flash
    return X, Y, Z, P, c, nx, ny, nz


# ── the last hit: one more shock wave, then the dust hangs in the air ──
def aftermath(u, v, w, t):
    x, y, z, p, c, nx, ny, nz = blast(u, v, w, FINAL - BLAST + t)
    dx, dy, dz = x, y - G - 1.0, z
    r = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2) + 1e-6
    push = 0.6 * (1 - np.exp(-t / 0.3)) * np.exp(-r / 4) / r
    return (x + dx * push, np.maximum(y + dy * push, G), z + dz * push,
            p * (1 + 1.6 * np.exp(-t / 0.2)), c, nx, ny, nz)


# ── the camera: circles the rising tower, climbs, dives, pulls back ──
def ease(T, t0, t1):
    return float(smooth((T - t0) / (t1 - t0)))


def lerp(a, b, k):
    return a + (b - a) * k


def orbit(T):                           # around the tower, sometimes from above
    close = ease(T, 8.4, 9.6) * (1 - ease(T, 13.6, 14.8))   # one floor, close
    yaw = 0.3 * T + 0.5 * np.sin(2 * PI * T / 11) + 2.4 * ease(T, 8.4, 14.8)
    look = -0.25 + 0.3 * np.sin(2 * PI * T / 9 + 1)
    above = ease(T, 17, 18.2) * (1 - ease(T, 19.5, 20.7))
    top = G + HEIGHT * float(np.clip((T - 1.4) / 20.8, 0, 1)) ** (1 / 0.9)
    ty = lerp(max(G + 1.3, (G + top) / 2 + 0.25), top, above)
    d = 4.8 + 3.4 * ease(T, 0, 22) + 0.5 * np.sin(2 * PI * T / 7)
    pitch, d = lerp(look, -1.45, above), lerp(d, 5.0, above)
    return (yaw, lerp(pitch, -0.1, close), lerp(d, 1.02, close),
            lerp(ty, Y_SHOW, close))


YAW_END = 2 * PI * np.ceil((orbit(24)[0] + 1.2) / (2 * PI))
FACE = np.array([0, G + 0.06, BOMB[2]])         # where the camera ends up


def dive_eye(T):                        # camera height, falling down the shaft
    return lerp(ROOF + 1.8, G + 0.7, ease(T, 27.95, 29.35))


def camera(T):
    """yaw, pitch (below zero looks down), distance, target point."""
    if T < 27.8:                        # climb to the roof, then look down
        yaw, pitch, d, ty = orbit(T)
        k = ease(T, 24, 27.0)
        yaw = lerp(yaw, YAW_END - 0.8, ease(T, 24, 27.6))
        pitch = lerp(lerp(pitch, -0.25, ease(T, 24, 26.5)), DOWN,
                     ease(T, 26.8, 27.8))
        d = lerp(lerp(d, 2.2, k), 1.8, ease(T, 27.0, 27.8))
        out = [yaw, pitch, d, (0, lerp(ty, ROOF, k), 0)]
    elif T < 29.75:                     # through the roof, down the middle
        ty = lerp(ROOF, FACE[1], ease(T, 27.95, 28.35))
        d = lerp(dive_eye(T) - ty, 0.5, ease(T, 29.25, 29.75))
        yaw = lerp(YAW_END - 1.6, YAW_END, ease(T, 27.8, 29.4))   # a twist
        out = [yaw, lerp(DOWN, -0.28, ease(T, 29.25, 29.75)), d, (0, ty, 0)]
    elif T < BLAST:                     # face to face with the timer
        out = [YAW_END + 0.05 * np.sin(1.3 * (T - 29.75)),
               lerp(-0.28, -0.22, ease(T, 29.75, BLAST)),
               lerp(0.5, 0.42, ease(T, 29.75, BLAST)), FACE]
    else:                               # thrown back out by the blast
        s = min((T - BLAST) / 0.9, 1.0)
        k = 1 - (1 - s) ** 3
        after = max(T - BLAST - 0.9, 0)
        out = [YAW_END + 0.35 * k + 0.07 * after, lerp(-0.22, -0.1, k),
               lerp(0.42, 7.0, k) + 0.12 * after,
               lerp(FACE, np.array([0, -0.3, 0]), k)]
    shake = sum(a * np.exp(-(T - t0) / 0.35)
                for t0, a in ((BLAST, 0.06), (FINAL, 0.04)) if T >= t0)
    out[0] += shake * np.sin(2 * PI * 11 * T + 1)
    out[1] += shake * np.sin(2 * PI * 13 * T)
    return tuple(out)


# seconds: (shape, start, form time, transition)
TIMELINE = [
    (skyscraper, 0.0, 1.2, "flow"),     # rises from the dust
    (countdown, T_TIMER, 0.001, "flow"),
    (blast, BLAST, 0.001, "flow"),
    (aftermath, FINAL, 0.001, "flow"),
]


def main():
    render(__file__, N, "skyscraper_music.wav", "skyscraper_beats.json",
           "skyscraper.mp4", TIMELINE, seed=7, shake=True, halo=0.2, sizes=True,
           mono=True, clean_morph=True, sharp=True, final_note=f"floors {FLOORS}",
           hud_color="blue_white", fps=60, camera=camera)


if __name__ == "__main__":
    main()
