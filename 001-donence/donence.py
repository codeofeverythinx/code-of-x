"""Code of the universe: Dönence, from the first note to the last.

Everything is 180,000 particles. Each shape function computes every
particle's position, brightness, color and the direction its surface
faces (the normal); light hits that direction and the shape gains volume.
The intro melody is read note by note from the song itself.

    u, v, w : fixed random numbers per particle (0..1)
    t       : seconds since the shape started to form
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from parcacik_film4 import render

N = 180_000
PI = np.pi
TILT = np.radians(23.44)                # earth's axial tilt
ZERO = 0.0
HERE = Path(__file__).parent
SONG = json.loads((HERE / "donence_notes.json").read_text())
NOTES = np.array(SONG["notes"])         # intro melody: (second, pitch)
HITS = np.array(SONG["hits"])           # bass hits from 0:43 on
INTRO = [0.0, 9.2, 17.85, 26.5, 35.15, 43.0]    # four-bar sections


def gauss(a, b):                        # bell curve from two uniform numbers
    return np.sqrt(-2 * np.log(np.clip(a, 1e-9, 1))) * np.cos(2 * PI * b)


def rnd(a, n):                          # a new random number from the same one
    return (a * n) % 1


def pulse(T, times, tau):               # decaying flash after the last hit
    k = np.searchsorted(times, T, "right") - 1
    return float(np.exp(-(T - times[k]) / tau)) if k >= 0 else 0.0


# ── 3D helpers: q = (x, y, z, nx, ny, nz) ──
def rx(q, a):
    x, y, z, nx, ny, nz = q
    c, s = np.cos(a), np.sin(a)
    return x, y * c - z * s, y * s + z * c, nx, ny * c - nz * s, ny * s + nz * c


def ry(q, a):
    x, y, z, nx, ny, nz = q
    c, s = np.cos(a), np.sin(a)
    return x * c + z * s, y, -x * s + z * c, nx * c + nz * s, ny, -nx * s + nz * c


def rz(q, a):
    x, y, z, nx, ny, nz = q
    c, s = np.cos(a), np.sin(a)
    return x * c - y * s, x * s + y * c, z, nx * c - ny * s, nx * s + ny * c, nz


def move(q, dx, dy, dz):
    x, y, z, nx, ny, nz = q
    return x + dx, y + dy, z + dz, nx, ny, nz


def sphere(a, b, R):                    # sphere surface, normal points out
    cz = 2 * b - 1
    s = np.sqrt(1 - cz**2)
    nx, ny, nz = s * np.cos(2 * PI * a), cz, s * np.sin(2 * PI * a)
    return R * nx, R * ny, R * nz, nx, ny, nz


def band(a, s, R, width):               # ring strip around the z axis
    c, si = np.cos(2 * PI * a), np.sin(2 * PI * a)
    return R * c, R * si, (s - 0.5) * width, c, si, 0 * a


def disc(a, s, R0, R1):                 # flat disc around the z axis
    r = np.sqrt(R0**2 + (R1**2 - R0**2) * s)
    x, y = r * np.cos(2 * PI * a), r * np.sin(2 * PI * a)
    return x, y, 0 * a, 0 * a, 0 * a, 1 + 0 * a


def surface(q, p, c):                   # position + facing -> film format
    x, y, z, nx, ny, nz = q
    return x, y, z, p, c, nx, ny, nz


def point(x, y, z, p, c):               # no surface, glows by itself
    return x, y, z, p, c, ZERO, ZERO, ZERO


def combine(part, *parts):              # deal particles out to their groups
    full = lambda a: np.broadcast_to(np.asarray(a, float), part.shape)
    return tuple(np.choose(part, [full(p[i]) for p in parts]) for i in range(8))


def sparks(u, v, w, T, times, ox, oy, oz, spread=1.0):
    """Every note throws a handful of particles out of its origin."""
    k = np.minimum((rnd(u, 7) * len(times)).astype(int), len(times) - 1)
    age = T - times[k]
    dx, dy, dz = sphere(rnd(v, 3), rnd(w, 5), 1.0)[:3]
    sp = spread * (0.2 + 0.9 * rnd(w, 11) ** 2)
    fly = 1 - np.exp(-np.maximum(age, 0) / 0.4)
    fall = 0.06 * np.minimum(np.maximum(age, 0), 6) ** 1.3
    x = ox[k] + dx * sp * fly
    y = oy[k] + (dy * sp + 0.3) * fly - fall
    z = oz[k] + dz * sp * fly
    p = np.where(age < 0, 0.0, 1.6 * np.exp(-age / 0.35) + 0.2 * np.exp(-age / 5))
    return point(x, y, z, p, 0.33)


# ── pictures read from pixels: a photo and a title ──
def pixels(gray, n, seed, gamma=1.0):   # n points where the image is bright
    a = np.asarray(gray, float) / 255
    wgt = np.where(a > 0.06, a**gamma, 0).ravel()
    r = np.random.default_rng(seed)
    i = r.choice(a.size, n, p=wgt / wgt.sum())
    y, x = np.divmod(i, a.shape[1])
    jx, jy = r.random(n), r.random(n)
    return x + jx, y + jy, a.ravel()[i], i


def portrait_points(n):
    img = Image.open(HERE / "manco.jpg").convert("L").crop((0, 20, 236, 387))
    h, w = img.height, img.width                    # soften the cut edges
    fx = np.clip(np.minimum(np.arange(w) - 10, w - np.arange(w)) / 40, 0, 1)
    fy = np.clip((h - np.arange(h)) / 70, 0, 1)
    img = Image.fromarray((np.asarray(img) * fx * fy[:, None]).astype(np.uint8))
    x, y, lum, _ = pixels(img, n, 11, gamma=1.3)
    s = 4.6 / img.height
    return dict(x=(x - img.width / 2) * s, y=(img.height / 2 - y) * s,
                z=-0.45 * lum, lum=lum)


def title_points(n):
    font = lambda size: ImageFont.truetype("bahnschrift.ttf", size)
    big_f, small_f = font(300), font(96)
    big_f.set_variation_by_axes([300, 75])           # light, condensed
    small_f.set_variation_by_axes([400, 75])
    big = Image.new("L", (1300, 380))
    ImageDraw.Draw(big).text((10, 20), "DÖNENCE", font=big_f, fill=255)
    big = big.resize((1300, 640))                    # tall, thin letters
    right = 10 + big_f.getlength("DÖNENCE")         # name ends where it ends
    small = Image.new("L", (1300, 130))
    ImageDraw.Draw(small).text((right, 10), "BARIŞ MANÇO", font=small_f,
                               fill=255, anchor="ra")
    img = Image.fromarray(np.vstack([np.asarray(small), np.asarray(big)]))
    x, y, lum, _ = pixels(img, n, 13)
    edges = [big_f.getlength("DÖNENCE"[:j]) + 10 for j in range(8)]
    letter = np.where(y < 130, -1, np.searchsorted(edges, x) - 1)
    x0, y0, x1, y1 = img.getbbox()
    s = 4.3 / (x1 - x0)
    return dict(x=(x - (x0 + x1) / 2) * s, y=((y0 + y1) / 2 - y) * s,
                letter=letter)


PORTRAIT = portrait_points(N)
TITLE = title_points(N)


# ── intro 1: a single note runs along a line, leaping at every note ──
def melody(u, v, w, t):
    T = t + INTRO[0]
    run = lambda s: -2.2 + 4.4 * (s - INTRO[0]) / (INTRO[1] - INTRO[0])
    k = np.searchsorted(NOTES[:, 0], T, "right") - 1
    gap = np.diff(NOTES[:, 0], append=99)[max(k, 0)]
    a = np.clip((T - NOTES[max(k, 0), 0]) / min(gap, 0.3), 0, 1)
    hop = 0.3 + (NOTES[max(k, 0), 1] - 68) * 0.06
    dx, dy = run(T), -0.6 + (hop * 4 * a * (1 - a) if k >= 0 else 0)
    # the line itself, lit around the running note
    lx = (u * 2 - 1) * 2.4
    far = np.abs(lx - dx)
    ring = 0.05 * np.exp(-a * 3) * np.sin(30 * (lx - dx)) * np.exp(-2 * far)
    near = np.exp(-far / 0.25)
    line = point(lx, -0.6 + ring + 0.006 * gauss(v, w), 0.01 * gauss(w, v),
                 0.25 + 1.2 * near, 0.33)
    # the note: a small bright ball and its glow
    bx, by, bz = sphere(v, w, 0.05 + 0.12 * rnd(u, 3) ** 4)[:3]
    note = point(dx + bx, dy + by, bz, 1.6 - rnd(u, 3) ** 4, 1.0)
    # what each note leaves behind: a burst that settles as dust
    hit = NOTES[NOTES[:, 0] < INTRO[1] + 1, 0]
    dust = sparks(u, v, w, T, hit, run(hit), -0.6 + 0 * hit, 0 * hit, 0.8)
    part = np.select([w < 0.38, w < 0.45], [0, 1], 2)
    return combine(part, line, note, dust)


# ── intro 2: the bass comes in; the line becomes strings ──
def strings(u, v, w, t):
    T = t + INTRO[1]
    played = NOTES[NOTES[:, 0] <= T]
    s = np.minimum((v * 4).astype(int), 3)          # 3 strings + a bass string
    sy = np.array([0.75, 0.25, -0.25, -0.95])[s]
    sz = np.array([0.3, 0.0, -0.3, 0.2])[s]
    x = (u * 2 - 1) * 2.5
    amp = np.zeros(4)
    for tk, m in played[-12:]:                       # pluck by pitch
        j = 0 if m > 80 else (1 if m > 75 else 2)
        amp[j] += 0.16 * np.exp(-(T - tk) / 0.7)
    bar = (T - INTRO[1]) % 2.162
    amp[3] = 0.12 + 0.1 * np.exp(-bar / 0.6)        # the bass breathes per bar
    mode = np.array([3, 2, 4, 1])[s]
    shake = amp[s] * np.sin(mode * PI * (x + 2.5) / 5) * np.cos(9 * T + s)
    thick = np.array([0.01, 0.012, 0.014, 0.04])[s]
    y = sy + shake + thick * gauss(w, rnd(u, 5))
    z = sz + thick * gauss(rnd(w, 3), rnd(u, 9))
    glow = 0.3 + 2.5 * np.abs(shake) + 0.2 * (s == 3)
    wire = point(x, y, z, glow, 0.33)
    # each note sparks where it is plucked
    mine = (NOTES[:, 0] > INTRO[1] - 0.5) & (NOTES[:, 0] < INTRO[2] + 1)
    hit, m = NOTES[mine, 0], NOTES[mine, 1]
    j = np.where(m > 80, 0, np.where(m > 75, 1, 2))
    px = np.clip((m - 78) * 0.28, -2.2, 2.2)
    dust = sparks(u, v, w, T, hit, px, np.array([0.75, 0.25, -0.25])[j],
                  np.array([0.3, 0.0, -0.3])[j], 0.6)
    return combine((w > 0.7).astype(int), wire, dust)


# ── intro 3: a record turns; the needle lights the groove it plays ──
def record(u, v, w, t):
    T = t + INTRO[2]
    r = 0.72 + 1.43 * np.sqrt(u)
    a = 2 * PI * v
    groove = np.abs(np.sin(95 * r)) ** 8
    spin = a + 2 * PI * 0.55 * T                    # 33 turns a minute
    mark = np.exp(-((spin % (2 * PI) - PI) / 0.05) ** 2)
    rn = 2.05 - 1.2 * np.clip((T - INTRO[2]) / (INTRO[3] - INTRO[2]), 0, 1)
    played = np.exp(-np.abs(r - rn) / 0.03) * np.exp(-((a - 5.6) % (2 * PI)) / 2)
    beat = pulse(T, NOTES[:, 0], 0.25)
    up = (0 * u, 1 + 0 * u, 0 * u)                  # the record faces up
    vinyl = (r * np.cos(a), 0.012 * gauss(w, u), r * np.sin(a), *up)
    vinyl = surface(vinyl, 0.18 + 0.55 * groove + (0.6 + 1.4 * beat) * played, 0.0)
    # the label in the middle, with one mark to show it turns
    lr = 0.7 * np.sqrt(rnd(u, 3))
    label = (lr * np.cos(a), 0.02 + 0 * u, lr * np.sin(a), *up)
    lines = np.abs(np.sin(40 * lr)) ** 10 * 0.4 + 2 * mark * (lr > 0.2)
    label = surface(label, 0.35 + lines, 0.33)
    # the tonearm and its needle
    nx, nz = rn * np.cos(5.6), rn * np.sin(5.6)
    f = rnd(w, 7)
    arm = point(2.6 + (nx - 2.6) * f, 0.18 + 0.12 * f * (1 - f),
                1.6 + (nz - 1.6) * f, 0.7, 1.0)
    tip = sphere(v, w, 0.04 + 0.1 * beat)[:3]
    needle = point(nx + tip[0], 0.03 + tip[1], nz + tip[2], 1.5 + beat, 1.0)
    part = np.select([w < 0.72, w < 0.85, w < 0.93], [0, 1, 2], 3)
    x, y, z, p, c, *n = combine(part, vinyl, label, arm, needle)
    q = rx((x, y, z, *n), -0.5)                      # tipped toward us
    return q[0], q[1] - 0.2, q[2], p, c, q[3], q[4], q[5]


# ── intro 4: Barış Manço, drawn from a photograph ──
def portrait(u, v, w, t):
    T = t + INTRO[3]
    i = np.minimum((u * N).astype(int), N - 1)
    P = PORTRAIT
    sweep = np.exp(-((P["y"][i] - 3.2 + 1.4 * t) / 0.35) ** 2)   # light passes
    k = np.searchsorted(NOTES[:, 0], T, "right") - 1
    twinkle = pulse(T, NOTES[:, 0], 0.2) * (rnd(w + 0.618 * k, 1) < 0.06)
    p = 0.15 + 1.25 * P["lum"][i] + 0.8 * sweep + 1.2 * twinkle
    return point(P["x"][i], P["y"][i], P["z"][i] + 0.02 * gauss(v, w), p, 0.33)


# ── intro 5: the name and the song, one letter at a time ──
def title(u, v, w, t):
    T = t + INTRO[4]
    i = np.minimum((u * N).astype(int), N - 1)
    L = TITLE["letter"][i]
    lit_at = INTRO[4] + 0.8 + 1.0811 * np.maximum(L, 0)    # every 2 beats
    age = T - lit_at
    on = np.where(L < 0, 1.0, np.clip(age / 0.15, 0, 1))
    flash = np.where((L >= 0) & (age > 0), 1.5 * np.exp(-age / 0.3), 0)
    p = 0.12 + 1.0 * on + flash
    z = 0.06 * gauss(v, w)
    return point(TITLE["x"][i], TITLE["y"][i], z, p, 0.33)


def unsettle(q, u, v, w, T, loose=0.16, jit=0.03):
    """Nothing sits still: particles tremble, some peel off and drift."""
    x, y, z, p, c, nx, ny, nz = q
    ph = 2 * PI * rnd(u, 41)
    amp = jit * (0.6 + 0.4 * np.sin(1.3 * T + ph))
    x = x + amp * gauss(rnd(u, 43), rnd(v, 47)) + 0.012 * np.sin(4.1 * T + ph)
    y = y + amp * gauss(rnd(v, 53), rnd(w, 59)) + 0.012 * np.cos(3.7 * T + ph)
    z = z + amp * gauss(rnd(w, 61), rnd(u, 67))
    L = np.sqrt(nx**2 + ny**2 + nz**2)
    r = np.sqrt(x**2 + y**2 + z**2) + 1e-6
    has = L > 0.1                           # drift along the surface's facing
    Ls = np.maximum(L, 1e-6)
    dx, dy, dz = (np.where(has, n / Ls, m / r)
                  for n, m in ((nx, x), (ny, y), (nz, z)))
    age = rnd(rnd(w, 71) + 0.18 * T, 1)
    off = rnd(w, 29) < loose
    d = 0.9 * age**1.4 * off
    swirl = 0.25 * age * off
    x = x + d * dx + swirl * np.sin(5 * age + ph)
    y = y + d * dy + swirl * np.cos(4 * age + ph)
    z = z + d * dz
    p = np.where(off, p * (1 - age) ** 1.5 * 1.3, p)
    return x, y, z, p, c, nx, ny, nz


# ── chorus: an eye, close up; a small turning world in its pupil ──
def eye(u, v, w, t, T0=INTRO[5], rings=False):
    T = t + T0
    beat = pulse(T, HITS, 0.18)
    blink = np.clip(1 - np.exp(-((T - 48.97) / 0.09) ** 2), 0.04, 1)
    R, RI, RL, S = 1.2, 0.58, 1.32, 1.42    # eyeball, iris, lid radii; scale
    ci = np.sqrt(1 - (RI / R) ** 2)
    zi = -R * ci                            # depth of the iris rim
    up = lambda x: 0.8 * (1 - (x / 1.25) ** 2).clip(0) ** 0.8 * blink
    low = lambda x: -0.62 * (1 - (x / 1.25) ** 2).clip(0) ** 1.1 * blink
    yaw = 0.2 * np.sin(0.6 * T) + 0.08 * np.sin(1.9 * T)
    look = lambda q: rx(ry(q, yaw), 0.1 * np.sin(0.45 * T + 1))  # it looks around
    # the eyeball: a lit sphere, faint veins, a dark ring round the iris
    ct = ci - (ci + 0.2) * u
    fi = 2 * PI * v
    st = np.sqrt(1 - ct**2)
    d = (st * np.cos(fi), st * np.sin(fi), -ct)
    ball = look((R * d[0], R * d[1], R * d[2], *d))
    vein = np.abs(np.sin(11 * fi + 6 * ct)) ** 40 * ct.clip(0)
    limbus = np.exp(-((ct - ci) / 0.025) ** 2)
    sclera = surface(ball, 0.22 + 0.5 * vein + 0.7 * limbus, 0.0)
    # the iris: raised fibres round the pupil; the pupil opens on the bass
    pupil = 0.2 + 0.07 * beat
    r = pupil + (RI - pupil) * np.sqrt(rnd(u, 11))
    a = 2 * PI * v + 0.05 * T
    fib = np.abs(np.sin(40 * a + 5 * r)) ** 5
    collar = np.exp(-((r - 0.33) / 0.025) ** 2)
    k = r / RI
    tilt = 0.5 * k                          # a shallow cone, not a flat disc
    nn = np.sqrt(1 + tilt**2)
    iq = look((r * np.cos(a), r * np.sin(a), zi + 0.05 * k**2 - 0.03 * fib,
               tilt * np.cos(a) / nn, tilt * np.sin(a) / nn, -1 / nn))
    iris = surface(iq, (0.4 + 1.1 * fib + 0.9 * collar) * (1 + 0.5 * beat), 0.33)
    # through the pupil: a small turning world with its tropics
    gq = ry(sphere(v, w, 0.15), 0.8 * T)
    trop = np.abs(np.abs(gq[1] / 0.15) - np.sin(TILT)) < 0.05
    lines = 1.2 * trop + 1.2 * (np.abs(gq[1]) < 0.008)
    wq = look(move(gq, 0, 0, zi + 0.3))
    world = point(wq[0], wq[1], wq[2], 0.3 + lines, 1.0)
    # the cornea: a clear dome over the iris; the light's glint stays put
    cr = RI * 1.05 * np.sqrt(rnd(v, 13))
    ca = 2 * PI * rnd(u, 17)
    cz = zi - 0.2 * (1 - (cr / (RI * 1.05)) ** 2)
    cq = look((cr * np.cos(ca), cr * np.sin(ca), cz, 0 * u, 0 * u, -1 + 0 * u))
    cornea = surface(cq, 0.12 + 0 * u, 0.33)
    gx, gy, gz = sphere(u, v, 0.05)[:3]
    glint = point(0.22 + gx, 0.25 + gy, zi - 0.22 + gz, 1.6, 1.0)
    # eyelids: two shells over the ball, a bright rim, a crease above
    top = rnd(u, 7) < 0.55
    lx = (rnd(v, 19) * 2 - 1) * 1.45
    edge = np.where(top, up(lx), low(lx))
    reach = np.where(top, 1.25, -1.05) * np.sqrt((1 - (lx / 1.5) ** 2).clip(0))
    f = rnd(w, 23) ** 1.7
    ly = edge + f * (reach - edge)
    lz = -np.sqrt(np.clip(RL**2 - lx**2 - ly**2, 0.02, None))
    rim = np.exp(-f / 0.03)
    crease = np.exp(-((f - 0.25) / 0.03) ** 2) * top
    lid = surface((lx, ly, lz, lx / RL, ly / RL, lz / RL),
                  (0.5 + 1.1 * rim + 0.6 * crease) * (1 - f) ** 1.2, 0.33)
    # lashes: curled strands in clumps along both rims
    upper = rnd(v, 37) < 0.7
    sx = np.round((rnd(u, 31) * 2 - 1) * 1.15 * 30) / 30 + 0.006 * gauss(v, u)
    by = np.where(upper, up(sx), low(sx))
    bz = -np.sqrt(np.clip(RL**2 - sx**2 - by**2, 0.02, None))
    g = rnd(w, 37)
    ln = np.where(upper, 0.38, 0.18) * np.sqrt((1 - (sx / 1.2) ** 2).clip(0))
    lash = point(sx * (1 + 0.12 * g), by + np.where(upper, 1, -1) * ln * g**1.5,
                 bz - 0.8 * ln * g, 0.9 * (1 - g), 0.33)
    groups = [sclera, iris, world, cornea, glint, lid, lash]
    edges = [0.2, 0.5, 0.56, 0.61, 0.62, 0.9, 1.0]
    if rings:                                   # sound arriving in rings
        j = np.floor(rnd(u, 13) * 3)            # three rings, one per beat
        grow = ((T - T0) / 1.62 + j / 3) % 1
        rr = (2.0 + 2.2 * grow + 0.02 * gauss(w, v)) / S
        ra = 2 * PI * rnd(v, 17)
        wave = point(rr * np.cos(ra), rr * np.sin(ra) * 0.8,
                     0.04 * gauss(v, w), 1.1 * (1 - grow) ** 1.5, 0.33)
        groups.append(wave)
        edges = [e * 0.78 for e in edges] + [1.0]
    part = np.searchsorted(edges, rnd(w, 19), "right").clip(0, len(groups) - 1)
    x, y, z, p, c, nx, ny, nz = combine(part, *groups)
    hidden = (part < 5) & ((y > up(x) + 0.02) | (y < low(x) - 0.02))
    p = np.where(hidden, p * 0.08, p)       # the lids cover the ball
    return unsettle((x * S, y * S, z * S, p, c, nx, ny, nz), u, v, w, T)


# ── closing words: hearing and seeing, the eye listens ──
def listen(u, v, w, t):
    return eye(u, v, w, t, T0=92.2, rings=True)


# ── verse 1 · night: a giant open shell, one light inside ──
def night(u, v, w, t):
    ct = 1 - 1.55 * u                   # the opening is ~120°
    fi = 2 * PI * v + 0.08 * t
    st = np.sqrt(1 - ct**2)
    R = 2.05 * (1 + 0.012 * np.sin(5 * fi + 3 * ct + 0.6 * t))
    q = (R * st * np.cos(fi), R * st * np.sin(fi), -R * ct,
         st * np.cos(fi), st * np.sin(fi), -ct)
    q = ry(rx(q, -0.75), 0.35)          # open mouth up and facing us
    grid = np.abs(np.sin(14 * fi)) ** 30 + np.abs(np.sin(9 * np.arccos(ct))) ** 30
    rim = np.exp(-((u - 1) / 0.04) ** 2) * 1.2      # the edge of the opening glows
    shell = surface(q, 0.5 * (0.35 + 0.65 * grid) + rim, 0.4 * (1 - u))
    lx, ly, lz = sphere(rnd(v, 3), rnd(w, 7), 0.05 + 0.25 * rnd(u, 5) ** 6)[:3]
    light = point(lx + 0.1, ly - 0.2, lz, 1.3 - rnd(u, 5) ** 6, 0.33)
    sx, sy, sz = (u * 2 - 1) * 5, (rnd(v, 7) * 2 - 1) * 3.5, (rnd(w, 3) * 2 - 1) * 5
    star = point(sx, sy, sz, 0.1 + 0.6 * rnd(u, 3) ** 25, 0.0)
    part = np.select([w < 0.86, w < 0.93], [0, 1], 2)
    return combine(part, shell, light, star)


# ── verse 1 · suns: three suns rising over a planet's horizon ──
def suns(u, v, w, t):
    ct = 1 - 0.13 * u
    fi = PI * (0.5 + (v - 0.5) * 0.8)
    st = np.sqrt(1 - ct**2)
    pl = (6.5 * st * np.cos(fi), 6.5 * ct, 6.5 * st * np.sin(fi),
          st * np.cos(fi), ct, st * np.sin(fi))
    pl = move(rx(pl, 0.1), 0, -7.55, -0.6)
    grid = np.abs(np.sin(60 * fi)) ** 40 + np.abs(np.sin(120 * u)) ** 40
    horizon = surface(pl, 0.8 * (0.3 + 0.9 * grid), 0.0)
    j = np.minimum((rnd(w, 3) * 3).astype(int), 2)
    gx = np.array([-1.6, 0.2, 1.7])[j]
    gz = np.array([2.6, 1.2, 3.6])[j]
    R = np.array([0.62, 0.85, 0.52])[j]
    rise = 0.9 * (1 - np.exp(-t / 3 - 0.5 * j))
    gy = -1.2 + R * 0.3 + rise + np.array([0.15, 0.35, 0.05])[j]
    ball = sphere(u, v, R * np.cbrt(rnd(w, 11)))    # a solid ball of light
    boil = 0.7 + 0.35 * np.sin(9 * ball[3] + 7 * ball[4] + 5 * ball[5] + 2 * t)
    sun = point(ball[0] + gx, ball[1] + gy, ball[2] + gz, boil, 1.0)
    ring = disc(rnd(v, 7) + 0.06 * t, rnd(u, 5), R * 1.35, R * 1.8)
    ring = move(rz(rx(ring, 1.25), 0.2 * j - 0.2), gx, gy, gz)
    rays = 0.4 * (1 - rnd(u, 5)) * (0.5 + 0.5 * np.abs(np.sin(8 * PI * rnd(v, 7))))
    corona = surface(ring, rays, 1.0)
    part = np.select([w < 0.3, w < 0.72], [0, 1], 2)
    x, y, z, p, c, nx, ny, nz = combine(part, horizon, sun, corona)
    horizon_y = -7.55 + np.sqrt(np.clip(6.5**2 - x**2, 0, None)) - 0.05
    p = np.where((part > 0) & (y < horizon_y), p * 0.06, p)  # hidden behind it
    return x, y, z, p, c, nx, ny, nz


def branches(seed, starts, depth, angle, thick, bend, first=2):
    r = np.random.default_rng(seed)     # fractal: each branch splits in 2-3
    seg = []

    def grow(p, d, L, level, dist):
        R = thick * 0.62 ** (depth - level)
        for j in range(3):              # each branch bends in three pieces
            d = d + r.normal(size=3) * bend
            d = d / np.linalg.norm(d)
            q = p + d * L / 3
            r0, r1 = R * 0.62 ** (j / 3), R * 0.62 ** ((j + 1) / 3)
            if level == depth and j == 0:
                r0 *= 1.8               # the trunk flares out into the ground
            seg.append([*p, *q, depth - level, dist, r0, r1])
            p, dist = q, dist + L / 3
        if level == 0:
            return
        b1 = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(d, b1)
        m = first if level == depth else (2 if r.random() < 0.7 else 3)
        phase = r.random() * 2 * PI
        for j in range(m):
            phi = phase + j * 2 * PI / m + (r.random() - 0.5) * 0.6
            axis = b1 * np.cos(phi) + b2 * np.sin(phi)
            a = angle * (0.6 + 0.8 * r.random())
            new = d * np.cos(a) + np.cross(axis, d) * np.sin(a)
            new /= np.linalg.norm(new)
            grow(p, new, L * (0.7 + 0.12 * r.random()), level - 1, dist)

    for p, d, L in starts:
        d = np.array(d, float)
        grow(np.array(p, float), d / np.linalg.norm(d), L, depth, 0.0)
    return np.array(seg)


def frames(s):                          # a frame for every branch piece
    a, b = s[:, 0:3], s[:, 3:6]
    length = np.linalg.norm(b - a, axis=1)
    d = (b - a) / length[:, None]
    ref = np.where(np.abs(d[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    b1 = np.cross(d, ref)
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    area = length * ((s[:, 8] + s[:, 9]) / 2 + 0.01) * (1 + 2 * np.exp(-s[:, 6]))
    return dict(a=a, b=b, b1=b1, b2=np.cross(d, b1), level=s[:, 6],
                dist=s[:, 7], r0=s[:, 8], r1=s[:, 9], length=length,
                w=np.cumsum(area) / area.sum())


def tube(D, u, v, w):                   # tube surface wrapping each branch
    i = np.minimum(np.searchsorted(D["w"], u), len(D["w"]) - 1)
    phi = 2 * PI * rnd(w, 31)
    o = D["b1"][i] * np.cos(phi)[:, None] + D["b2"][i] * np.sin(phi)[:, None]
    r = D["r0"][i] + (D["r1"][i] - D["r0"][i]) * v
    p = D["a"][i] + (D["b"][i] - D["a"][i]) * v[:, None] + o * r[:, None]
    return (p[:, 0], p[:, 1], p[:, 2], o[:, 0], o[:, 1], o[:, 2]), i, phi


ROOT_ANGLES = np.linspace(0, 2 * PI, 6, endpoint=False) + 0.4
TREE = frames(np.vstack([
    branches(3, [((0, -1.95, 0), (0, 1, 0), 1.15)], 8, 0.62, 0.3, 0.12, first=3),
    branches(5, [((0, -1.8, 0), (np.cos(a), -0.35, np.sin(a)), 0.75)
                 for a in ROOT_ANGLES], 2, 0.5, 0.12, 0.15),  # roots in the soil
]))
TIPS = TREE["b"][TREE["level"] == 8]    # branch tips
ROOTS = frames(branches(11, [((0, 0.72, 0), (0, -1, 0), 0.8)], 8, 0.6, 0.1, 0.18))


# ── verse 2 · tree: an old, wide-trunked, leafless tree ──
def tree(u, v, w, t):
    q, i, phi = tube(TREE, u, v, w)
    x, y, z, nx, ny, nz = q
    x = x + 0.05 * np.sin(1.1 * t) * np.clip(y + 1.9, 0, None) ** 2 / 5
    level = TREE["level"][i]
    bark = 0.6 + 0.4 * np.abs(np.sin(9 * phi + 2.5 * y)) ** 2      # bark grooves
    trunk = (x, y, z, (0.7 + 0.25 * level / 8) * bark, 0.33 * level / 8, nx, ny, nz)
    tip = TIPS[(u * len(TIPS)).astype(int)]         # dust blown off the tips
    age = rnd(v + 0.22 * t, 1)
    sx = tip[:, 0] + 0.05 * np.sin(1.1 * t) + 2.2 * age**1.3
    sy = tip[:, 1] + 0.5 * age * np.sin(3 * age + 6 * rnd(w, 3)) - 0.3 * age**2
    sz = tip[:, 2] + 0.5 * gauss(rnd(w, 11), rnd(v, 13)) * age
    dust = point(sx, sy, sz, 0.9 * (1 - age), 1.0)
    ground = move(rx(disc(rnd(v, 3), u, 0.0, 2.6), PI / 2), 0, -1.95, 0)
    rings = 0.3 + np.abs(np.sin(9 * PI * np.sqrt(u))) ** 20
    ground = surface(ground, 0.25 * rings * (1 - u), 0.0)
    part = np.select([w < 0.84, w < 0.93], [0, 1], 2)
    return combine(part, trunk, dust, ground)


# ── verse 2 · roots: light flowing down roots, a sprout above ──
def roots(u, v, w, t):
    q, i, _ = tube(ROOTS, u, v, w)
    dist = ROOTS["dist"][i] + ROOTS["length"][i] * v
    wave = np.exp(-(((dist - (0.95 * t) % 3.4) / 0.16) ** 2))   # flowing light
    root = surface(q, 0.6 + 1.0 * wave, wave)
    ground = move(rx(disc(rnd(v, 3), u, 0.0, 2.4), PI / 2), 0, 0.72, 0)
    rings = 0.3 + np.abs(np.sin(9 * PI * np.sqrt(u))) ** 20
    ground = surface(ground, 0.28 * rings * (1 - u), 0.66)
    a = 2 * PI * v                      # a thin stem and two leaves
    stem = (0.03 * np.cos(a), 0.72 + 0.55 * u, 0.03 * np.sin(a),
            np.cos(a), 0 * u, np.sin(a))
    side = np.where(v < 0.5, -1.0, 1.0)
    lx = side * (0.05 + 0.3 * u)
    ly = 0.12 * np.sin(PI * u) + (rnd(v, 2) - 0.5) * 0.16 * np.sin(PI * u)
    leaf = rz((lx, ly, 0 * u, 0 * u, 0.3 + 0 * u, 1 + 0 * u), side * 0.3)
    leaf = move(leaf, 0, 1.27, 0)
    sprout = combine((w > 0.975).astype(int), surface(stem, 0.9, 0.33),
                     surface(leaf, 0.9, 0.33))
    part = np.select([w < 0.84, w < 0.95], [0, 1], 2)
    return combine(part, root, ground, sprout)


# ── dönence: the earth, its tropics and the sun's yearly path ──
def tropics(u, v, w, t):
    earth = ry(sphere(u, v, 0.95), 0.3 * t)
    grid = np.abs(np.sin(12 * PI * u)) ** 30 + np.abs(np.sin(9 * PI * v)) ** 30
    earth = surface(earth, 0.55 * (0.3 + 0.7 * grid), 0.0)
    R = 1.45                            # equator and the two tropics
    lat = np.select([rnd(v, 3) < 0.34, rnd(v, 3) < 0.67], [0.0, TILT], -TILT)
    circle = rx(band(u, rnd(w, 13), R * np.cos(lat), 0.07), PI / 2)
    circle = move(circle, 0, R * np.sin(lat), 0)
    eq = lat == 0
    latitude = surface(circle, np.where(eq, 0.6, 1.0), np.where(eq, 0.33, 1.0))
    spin = PI * np.floor(rnd(v, 5) * 3) / 3 + 0.4 * t
    meridian = surface(ry(band(u, rnd(w, 13), R, 0.05), spin), 0.5, 0.0)
    ecl = rx(rx(band(u, rnd(w, 13), R * 1.04, 0.09), PI / 2), TILT)
    ecl = surface(ecl, 0.9, 1.0)        # ecliptic: touches the tropics
    day = 0.6 * t
    gx, gy, gz = sphere(rnd(v, 9), rnd(w, 17), 0.07)[:3]
    sun = point(R * 1.04 * np.cos(day) + gx,
                R * 1.04 * np.sin(day) * np.sin(TILT) + gy,
                R * 1.04 * np.sin(day) * np.cos(TILT) + gz, 1.6, 1.0)
    o = np.floor(rnd(v, 7) * 2)         # tilted orbits, turning the other way
    orbit = disc(rnd(u, 3) - (0.05 + 0.03 * o) * t, rnd(w, 23),
                 1.75 + 0.22 * o, 1.82 + 0.22 * o)
    orbit = surface(ry(rx(orbit, 1.1 + 0.5 * o), 0.6 * o), 0.5, 0.66)
    part = np.select([w < 0.42, w < 0.6, w < 0.7, w < 0.78, w < 0.8],
                     [0, 1, 2, 3, 4], 5)
    x, y, z, p, c, nx, ny, nz = combine(part, earth, latitude, meridian,
                                        ecl, sun, orbit)
    q = rz((x, y, z, nx, ny, nz), TILT)     # the sky is tilted by the axis
    return q[0], q[1], q[2], p, c, q[3], q[4], q[5]


# shapes we look at face on: the camera stops circling
for shape in (portrait, title):
    shape.steady = 0.85
eye.steady = listen.steady = 0.5     # turns a little, to show its depth
melody.steady = 0.4

# seconds into the song: (shape, start, form time, transition)
# "flow": morphs by flowing · "dive": camera dives in, shape bursts, pulls back
TIMELINE = [
    (melody, 0.0, 1.0, "flow"),         # intro: the melody alone
    (strings, 9.2, 1.6, "flow"),        # the bass comes in
    (record, 17.85, 2.0, "flow"),
    (portrait, 26.5, 3.0, "flow"),
    (title, 35.15, 1.6, "flow"),
    (eye, 43.0, 1.8, "dive"),           # chorus
    (night, 52.0, 2.2, "dive"),         # verse 1
    (suns, 61.93, 2.6, "flow"),
    (tropics, 71.0, 1.5, "flow"),       # dönence
    (tree, 74.0, 2.2, "pull"),          # verse 2
    (roots, 83.55, 2.6, "dive"),
    (listen, 92.2, 1.6, "flow"),        # closing words
    (tropics, 96.53, 1.5, "dive"),      # the last turn
]


def main():
    render(__file__, N, "dnc_music.wav", "dnc_beats.json", "donence.mp4",
           TIMELINE, seed=7, shake=True, halo=0.2, sizes=True, mono=True,
           clean_morph=True, sharp=True,
           final_note=f"axial tilt {np.degrees(TILT):.2f}°", hud_color="blue_white",
           fps=60)


if __name__ == "__main__":
    main()
