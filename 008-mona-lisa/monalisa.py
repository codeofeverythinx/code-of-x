"""Mona Lisa, drawn with particles: she gathers, we come close, she speaks."""

import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from parcacik_film4 import render

N = 180_000
HERE = Path(__file__).parent
BEATS = json.loads((HERE / "cikti" / "monalisa_beats.json").read_text())
SAID, APART = BEATS["said"], BEATS["apart"]
SPEAK, DONE = SAID[0][0], SAID[-1][1]             # her words begin and end

# ── the painting, in pixels (y runs down), and where her face is ──
PAINTING = np.asarray(Image.open(HERE / "monalisa.jpg").convert("RGB"), np.float32)


def warm_shadows(img):
    """The scan's deepest shadows lean violet; on black dots that shows. Pull
    them back to the warm umber they are under the varnish."""
    lum = img.mean(-1, keepdims=True)
    w = 0.75 * np.clip((70 - lum) / 45, 0, 1)
    umber = lum * np.float32([1.3, 1.0, 0.62])
    return img * (1 - w) + umber * w


PAINTING = warm_shadows(PAINTING)
IMG_H, IMG_W = PAINTING.shape[:2]                  # 2683 x 1800
CORNER_L, CORNER_R = (742, 827), (877, 827)        # mouth corners
LIPS = (810, 842)                                  # middle of the lips
EYE_L, EYE_R = (725, 648), (900, 648)              # lower lids
CHEEK_L, CHEEK_R = (735, 770), (905, 770)
FACE, NECK = (815, 760), (830, 1000)

# what fills the screen, in world units: the whole painting, then her face
WHOLE = dict(centre=(IMG_W / 2, IMG_H / 2), tall=IMG_H, size=(3.19, 4.76), y=-0.05)
CLOSE = dict(centre=(812, 790), tall=560, size=(5.5, 5.85), y=-0.27)
COLS, ROWS = 379, 474                         # one dot per cell, a little jitter


def blur_levels():
    """The painting at a few softnesses: far away a dot covers many pixels."""
    levels = []
    for spread in (1.2, 2.4, 4.0, 6.0):            # pixels between dots
        img = Image.fromarray(PAINTING.astype(np.uint8))
        img = img.filter(ImageFilter.GaussianBlur(0.8 * spread))
        levels.append((spread, np.asarray(img, np.float32) / 255))
    return levels


LEVELS = blur_levels()


def sample(qx, qy, spread):
    """Colour of the painting at pixel (qx, qy), softened for the dot spacing."""
    s = [l[0] for l in LEVELS]
    k = int(np.clip(np.searchsorted(s, spread) - 1, 0, len(s) - 2))
    a = float(np.clip((spread - s[k]) / (s[k + 1] - s[k]), 0, 1))
    x = np.clip(qx, 0, IMG_W - 1.001)
    y = np.clip(qy, 0, IMG_H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def at(img):
        return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
                + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)
    return at(LEVELS[k][1]) * (1 - a) + at(LEVELS[k + 1][1]) * a


def look(o):                                       # colour a dot needs to show as o
    return 2.75 * -np.log(1 - 0.95 * np.clip(o, 0, 1))


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def push(qx, qy, at, spread, by):
    """A soft push of the paint around one point: (dx, dy) fading with distance."""
    g = np.exp(-0.5 * (((qx - at[0]) / spread[0]) ** 2
                       + ((qy - at[1]) / spread[1]) ** 2))
    return g * by[0], g * by[1]


def mouth_open():
    """How open her lips are, every 1/240 s, from the loudness of her voice."""
    with wave.open(str(HERE / "cikti" / "monalisa_voice.wav")) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
    hop = sr // 240
    k = int(0.03 * sr)
    loud = np.sqrt(np.convolve(x ** 2, np.ones(k) / k, "same"))[::hop]
    t = np.arange(len(loud)) / 240
    words = np.zeros_like(loud)
    for a, b in SAID:
        words += (t > a - 0.03) & (t < b + 0.03)
    o = np.clip(loud / np.percentile(loud[words > 0], 92), 0, 1) ** 0.7 * words
    out = np.zeros_like(o)
    for i in range(1, len(o)):                # opens fast, closes a little slower
        k = 0.17 if o[i] > out[i - 1] else 0.06
        out[i] = out[i - 1] + (o[i] - out[i - 1]) * k
    return out


OPEN = mouth_open()


def expression(qx, qy, t):
    """How far each bit of paint moves: a smile as we come close, a plain face
    while she speaks, then a shy smile with her head dipped."""
    hello = ease((t - 2.3) / 0.8) * (1 - ease((t - SPEAK + 0.2) / 0.45))
    shy = ease((t - DONE - 0.05) / 0.35)
    smile = 0.9 * hello + 1.25 * shy
    dx, dy = np.zeros_like(qx), np.zeros_like(qy)
    for at, spread, by in [
            (CORNER_L, (14, 10), (-5, -7)), (CORNER_R, (14, 10), (5, -7)),
            (CHEEK_L, (40, 35), (0, -4)), (CHEEK_R, (40, 35), (0, -4)),
            (EYE_L, (26, 8), (0, -2.2)), (EYE_R, (26, 8), (0, -2.2)),
            (LIPS, (40, 8), (0, -1.5))]:
        px, py = push(qx, qy, at, spread, by)
        dx, dy = dx + smile * px, dy + smile * py
    for at in (EYE_L, EYE_R):                     # shy: her eyes narrow a little
        px, py = push(qx, qy, at, (24, 7), (0, -1.8))
        dy = dy + shy * py
    # her lips part with her voice: the lower lip and the jaw drop below the line
    a = np.interp(t, np.arange(len(OPEN)) / 240, OPEN)
    line = LIPS[1] - 15 * ((qx - LIPS[0]) / 67.5) ** 2
    below = np.clip((qy - line) / 3, 0, 1) * np.clip((1010 - qy) / 60, 0, 1)
    lens = np.exp(-((qx - LIPS[0]) / 44) ** 2)
    jaw = np.exp(-((qx - LIPS[0]) / 110) ** 2)
    above = np.clip((line - qy) / 3, 0, 1) * np.clip((qy - line + 16) / 6, 0, 1)
    chin = np.clip((qy - line) / 40, 0, 1) * np.clip((1010 - qy) / 60, 0, 1)
    dy = dy + a * (below * 4.5 * lens + chin * 2.5 * jaw - above * 1.0 * lens)
    # a small tilt of the head; shy, she dips it a little more
    face = np.exp(-0.5 * ((qx - FACE[0]) ** 2 + (qy - FACE[1]) ** 2) / 230 ** 2)
    tilt = np.radians(-1.8 * ease((t - 2.2) / 1.6) - 1.6 * shy)
    rx, ry = qx - NECK[0], qy - NECK[1]
    dx += face * (rx * np.cos(tilt) - ry * np.sin(tilt) - rx)
    dy += face * (rx * np.sin(tilt) + ry * np.cos(tilt) - ry + 4 * shy)
    return dx, dy


def view(t):
    """Where the screen looks in the painting: all of it, then close on her face."""
    z = 0.92 * ease((t - 2.0) / 1.6) + 0.08 * ease((t - 3.6) / 4.5)
    tall = WHOLE["tall"] ** (1 - z) * CLOSE["tall"] ** z          # zoom evenly
    k = (WHOLE["tall"] - tall) / (WHOLE["tall"] - CLOSE["tall"])
    centre = [w + (c - w) * k for w, c in zip(WHOLE["centre"], CLOSE["centre"])]
    size = [w + (c - w) * z for w, c in zip(WHOLE["size"], CLOSE["size"])]
    return centre, tall, size, WHOLE["y"] + (CLOSE["y"] - WHOLE["y"]) * z, min(z, 1)


def grid(seed=8):
    """Every dot its own cell of the canvas, nudged off the grid a little."""
    r = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(COLS), np.arange(ROWS))
    s = (gx.ravel() + 0.5 + 0.35 * r.uniform(-1, 1, COLS * ROWS)) / COLS
    v = (gy.ravel() + 0.5 + 0.35 * r.uniform(-1, 1, COLS * ROWS)) / ROWS
    spare = N - s.size                            # left over: hidden in the dark
    fill = lambda a: np.concatenate([a, r.random(spare)])
    return (fill(s), fill(v), np.r_[np.ones(s.size), np.zeros(spare)],
            r.normal(size=(N, 3)))


CELL_S, CELL_V, LIVE, AWAY = grid()


def crowd(s, r, bins=96):
    """Close up, more dots where her face is bright, fewer in the dark hair:
    each dot moves to the same place in a brightness-weighted canvas."""
    c, tall = CLOSE["centre"], CLOSE["tall"]
    wide = tall * CLOSE["size"][0] / CLOSE["size"][1]
    box = (c[0] - wide / 2, c[1] - tall / 2, c[0] + wide / 2, c[1] + tall / 2)
    img = Image.fromarray(PAINTING.astype(np.uint8)).crop(tuple(map(round, box)))
    lum = img.convert("L").resize((bins, bins), Image.BOX)
    lum = lum.filter(ImageFilter.GaussianBlur(3))
    lum = np.asarray(lum, np.float32) / 255
    want = lum ** 0.8 + 0.12
    rows = want.sum(1)
    ry = np.r_[0, np.cumsum(rows)] / rows.sum()
    r2 = np.interp(r, ry, np.linspace(0, 1, bins + 1))
    k = np.clip((r2 * bins).astype(int), 0, bins - 1)
    cx = np.c_[np.zeros(bins), np.cumsum(want, 1)] / want.sum(1, keepdims=True)
    s2 = np.empty_like(s)
    for j in range(bins):                     # each row spread by its own weights
        m = k == j
        s2[m] = np.interp(s[m], cx[j], np.linspace(0, 1, bins + 1))
    dense = want[k, np.clip((s2 * bins).astype(int), 0, bins - 1)] / want.mean()
    return s2, r2, dense


CROWD_S, CROWD_V, DENSE = crowd(CELL_S, CELL_V)


def swirl(seed=4):
    """Before she is painted: a four-armed galaxy of her own colours, and when
    each dot lands (top left first, like brushwork)."""
    r = np.random.default_rng(seed)
    rad = 0.2 + 2.9 * r.random(N) ** 1.3
    arm = np.pi / 2 * r.integers(0, 4, N)
    a = arm + 2.4 * np.log(rad + 0.3) + 0.5 * r.normal(size=N) / (1 + rad)
    flat = 0.12 * r.normal(size=N) * np.exp(-rad / 2)
    tilt = np.radians(62)                         # seen from above, at a slant
    gx, gz = rad * np.cos(a), rad * np.sin(a)
    start = np.stack([gx, flat * np.cos(tilt) - gz * np.sin(tilt),
                      flat * np.sin(tilt) + gz * np.cos(tilt)], 1)
    order = 0.62 * CELL_V + 0.38 * CELL_S + 0.12 * r.random(N)
    return start, (order - order.min()) / np.ptp(order)


FROM, ORDER = swirl()


# ── she gathers from a galaxy, we come close, she smiles and speaks, she lets go ──
def mona_lisa(u, v, w, t):
    i = np.argsort(np.argsort(u))                 # each dot its own cell
    centre, tall, size, y0, near = view(t)
    # close up, the dots crowd onto her face: more of them, each one dimmer
    s = CELL_S[i] + (CROWD_S[i] - CELL_S[i]) * near
    r = CELL_V[i] + (CROWD_V[i] - CELL_V[i]) * near
    share = 1 / (1 + (DENSE[i] - 1) * near)
    wide = tall * size[0] / size[1]               # the window keeps its shape
    qx = centre[0] + (s - 0.5) * wide             # the pixel under this dot
    qy = centre[1] + (r - 0.5) * tall
    rgb = look(sample(qx, qy, tall / ROWS / np.sqrt(1 + 0.6 * near)))
    dx, dy = expression(qx, qy, t)                # smile, tilt, lips
    x = (s + dx / wide - 0.5) * size[0]
    y = y0 - (r + dy / tall - 0.5) * size[1]
    z = 0.02 * (v - 0.5)
    glow = LIVE[i] * share * (1.0 + 0.25 * near)
    glow *= 0.15 + 0.85 * ease((y + 2.8) / 0.35)  # dark under the readout

    # first, the galaxy: each dot spirals in and lands on its place
    land = ease((t - 0.1 - 1.2 * ORDER[i]) / 0.8)
    spin = 2.2 * (1 - land) + 0.6 * t             # it turns as it falls in
    c, sn = np.cos(spin), np.sin(spin)
    fx = FROM[i, 0] * c - FROM[i, 2] * sn
    fz = FROM[i, 0] * sn + FROM[i, 2] * c
    fy = FROM[i, 1]
    x, y, z = fx + (x - fx) * land, fy + (y - fy) * land, fz + (z - fz) * land
    glow *= 0.75 + 0.25 * land

    # last, she lets go: from her lips outward the dots blow away like dust
    lips_y = y0 - (LIPS[1] - centre[1]) / tall * size[1]
    gone = np.clip(t - APART - 0.08 * np.hypot(x, y - lips_y), 0, None)
    curl = np.sin(1.7 * y + 2.1 * AWAY[i, 0]), np.cos(1.3 * x + 2.1 * AWAY[i, 1])
    drift = 2.2 * gone ** 2 + 0.6 * gone
    x = x + drift * (1.2 + 0.6 * curl[0] + 0.5 * AWAY[i, 0])
    y = y + drift * (0.7 + 0.6 * curl[1] + 0.5 * AWAY[i, 1])
    z = z + drift * 0.6 * AWAY[i, 2]
    flare = 1 + 0.5 * np.sin(np.pi * np.clip(gone / 0.3, 0, 1))
    glow *= flare * np.exp(-1.8 * gone)
    return x, y, z, glow, rgb


mona_lisa.halo_scale = mona_lisa.shake = mona_lisa.pulse = 0.0   # she holds still
mona_lisa.even = 1.0


def camera(t):
    """The painting arrives turned a little and settles square to us."""
    settle = 1 - ease(t / 3.0)
    return 0.32 * settle, 0.10 * settle, 6.2, (0.0, 0.0, 0.0)


TIMELINE = [(mona_lisa, 0.0, 0.001, "flow")]   # she gathers herself


def main():
    render(__file__, N, "monalisa_music.wav", "monalisa_beats.json",
           "monalisa.mp4", TIMELINE, seed=7, shake=True, halo=0.2, sizes=True,
           mono=True, clean_morph=True, sharp=True, final_note="painted 1503",
           hud_color="blue_white", fps=60, camera=camera, tint=(1.0, 0.82, 0.55),
           glow=0.4)


if __name__ == "__main__":
    main()
