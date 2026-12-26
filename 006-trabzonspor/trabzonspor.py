"""Trabzonspor: a legend, drawn with particles."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from parcacik_film4 import render

N = 180_000
HERE = Path(__file__).parent


#                maroon        sky blue         white            gold
PAINT = np.array([[88, 20, 42], [116, 180, 228], [248, 248, 248],
                  [210, 155, 60]]) / 255
DENSE = np.array([1.0, 1.0, 5.0, 1.4])     # small white marks get more dots
LIGHT = np.array([0.85, 0.85, 0.5, 0.85])   # white is bright enough as it is
# what each colour needs, as dots on black, to look like itself
GAIN = np.array([[3.4, 1.4, 1.9], [2.6, 4.1, 5.6], [1.6, 1.6, 1.6],
                 [5.7, 3.6, 2.1]])


def crest_points(n, height=4.4, seed=11):
    """Every pixel of the crest, its own colour; outline and seams brighter."""
    img = Image.open(HERE / "trabzonspor_crest.png").convert("RGBA")
    img = img.resize((img.width // 2, img.height // 2), Image.LANCZOS)
    a = np.asarray(img, np.float32) / 255
    rgb, alpha = a[..., :3], a[..., 3]
    paint = np.argmin(((rgb[..., None, :] - PAINT) ** 2).sum(-1), -1)
    # outline and seams: where the crest meets the dark, or two colours meet
    edge = np.zeros_like(alpha)
    for m in [alpha > 0.5] + [(paint == k) & (alpha > 0.5) for k in range(4)]:
        m = Image.fromarray(np.uint8(m * 255)).filter(ImageFilter.GaussianBlur(2))
        gy, gx = np.gradient(np.asarray(m, np.float32) / 255)
        edge = np.maximum(edge, np.clip(np.hypot(gx, gy) * 5, 0, 1))
    white = Image.fromarray(((paint == 2) * 255).astype(np.uint8))
    near = np.asarray(white.filter(ImageFilter.MaxFilter(3)), np.float32) / 255
    gap = 1 - 0.5 * near * (paint != 2)        # a thin dark line round the white
    wide = np.asarray(white.filter(ImageFilter.MaxFilter(9)), np.float32) / 255
    edge = edge * (1 - wide * (paint != 2))         # no bright seam against white
    wgt = alpha * (1 + 1.5 * edge * (paint != 2)) * DENSE[paint] * gap
    r = np.random.default_rng(seed)
    i = r.choice(wgt.size, n, p=wgt.ravel() / wgt.sum())
    y, x = np.divmod(i, alpha.shape[1])
    s = height / alpha.shape[0]
    k = paint.ravel()[i]
    star = (k == 3) & (r.random(n) < 0.3)          # dust round the star only
    return dict(x=(x + r.random(n) - alpha.shape[1] / 2) * s,
                y=(alpha.shape[0] / 2 - y - r.random(n)) * s, paint=k,
                rgb=rgb.reshape(-1, 3)[i] * GAIN[k], edge=edge.ravel()[i],
                fly=np.where(star, 0.04 + 0.4 * r.random(n) ** 2, 0.0),
                turn=2 * np.pi * r.random(n))


CREST = crest_points(N)


# ── intro: the crest, in its own colours, held still ──
def crest(u, v, w, t):
    i = np.minimum((u * N).astype(int), N - 1)
    C = CREST
    a = C["turn"][i] + 0.4 * t                     # star dust circles slowly
    fly = C["fly"][i]
    x = C["x"][i] + fly * np.cos(a)
    y = C["y"][i] + 0.1 + 0.8 * fly * np.sin(a)
    z = 0.03 * (v - 0.5) + fly * np.sin(a + 1)      # a thin plate
    p = LIGHT[C["paint"][i]] * (1 + 1.6 * C["edge"][i] * (C["paint"][i] != 2))
    p = np.where(fly > 0, p * (0.6 + 0.5 * np.sin(5 * C["turn"][i] + 4 * t)), p)
    return x, y, z, p, C["rgb"][i]


crest.steady = 1.0
crest.halo_scale = 0.0                              # tight: no loose dots
crest.shake = 0.0
crest.pulse = 0.0                                   # no heartbeat: it stands still
crest.even = 0.6


# ── photographs: the legends, each drawn one of three ways ──
SHOTS = HERE / "trabzonspor_foto"
PX = 6.2 / 1250                                 # one screen pixel, in world units
RAMP = " .,:;-=+*%#@"                           # darkest to brightest character


def load(name, cutout=False):
    """The photo at the size it will fill on screen, one pixel per screen pixel.
    A player or a squad cut from the background stands on black; cutout=True
    also gives how much of each pixel is the player (0-1)."""
    cut = [SHOTS / d / f"{name}.png" for d in ("oyuncu", "kadro")]
    cut = [c for c in cut if c.exists()]
    img = Image.open(cut[0] if cut else SHOTS / f"{name}.png")
    img = img.convert("RGBA")
    w = min(1048, 867 * img.width / img.height)
    img = img.resize((round(w), round(w * img.height / img.width)), Image.LANCZOS)
    a = np.asarray(img, np.float32) / 255
    on_black = Image.fromarray((a[..., :3] * a[..., 3:] * 255).astype(np.uint8))
    return (on_black, a[..., 3]) if cutout else on_black


def frame_fade(w, h, edge):                     # 1 inside, 0 at the frame
    side = lambda n: np.clip(np.minimum(np.arange(n) + 0.5, n - 0.5 - np.arange(n))
                             / (edge * w), 0, 1)
    f = np.outer(side(h), side(w))
    return f * f * (3 - 2 * f)


def look(o):                                    # colour a dot needs to show as o
    return 2.75 * -np.log(1 - 0.95 * np.clip(o, 0, 1))


def shown(P, t):
    """How bright each dot is at time t: words come and go, the photo stays."""
    if "on" not in P:
        return P["p"]
    return P["p"] * (np.clip((t - P["on"]) / 0.35, 0, 1)
                     * np.clip((P["off"] - t) / 0.5, 0, 1))


def still(P, even, name):
    """A shape that holds the photo still: no halo, no shake, no pulse."""
    def fn(u, v, w, t):
        i = np.argsort(np.argsort(u))           # every dot its own place: no gaps
        return (P["x"][i], P["y"][i], 0.02 * (v - 0.5), shown(P, t)[i],
                P["rgb"][i])
    fn.__name__, fn.steady, fn.even, fn.P = name, 1.0, even, P
    fn.halo_scale = fn.shake = fn.pulse = 0.0
    return fn


# ── words in dots: a season under a squad, a name round a legend ──
INK = np.float32([1.25, 1.45, 1.6])             # white, a little blue


def ink(text, tall, angle=0.0):
    """The words as a picture, 1 on the letters; tall: letter height, pixels."""
    font = ImageFont.truetype("bahnschrift.ttf", round(tall / 0.7))
    font.set_variation_by_name("Bold Condensed")
    rows = text.split("\n")
    W_ = int(max(font.getlength(r) for r in rows)) + 2 * round(tall)
    H_ = round(tall / 0.7 * 1.1 * len(rows)) + 2 * round(tall)
    m = Image.new("L", (W_, H_))
    for k, r in enumerate(rows):
        y = H_ / 2 + (k - (len(rows) - 1) / 2) * tall / 0.7 * 1.1
        ImageDraw.Draw(m).text((W_ / 2, y), r, font=font, fill=255, anchor="mm")
    return m.rotate(angle, Image.BICUBIC, expand=True)


def lettering(name, words, seed=21):
    """words: (text, x, y, tall, angle, behind) with x, y, tall as parts of
    the photo (they may lie past its edge); behind: the person covers them."""
    img, alpha = load(name, cutout=True)
    w, h = img.size
    r = np.random.default_rng(seed)
    out = []
    for text, cx, cy, tall, angle, behind in words:
        m = ink(text, tall * h, angle)
        a = np.asarray(m, np.float32) / 255
        ys, xs = np.mgrid[:a.shape[0], :a.shape[1]]
        px = xs + cx * w - a.shape[1] / 2
        py = ys + cy * h - a.shape[0] / 2
        if behind:                          # hidden wherever the person stands
            ix, iy = np.round(px).astype(int), np.round(py).astype(int)
            on = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            cover = np.zeros_like(a)
            cover[on] = alpha[iy[on], ix[on]]
            cover = Image.fromarray(np.uint8(cover * 255))
            cover = cover.filter(ImageFilter.MaxFilter(5))
            a = a * (1 - np.asarray(cover, np.float32) / 255)
        soft = Image.fromarray(np.uint8(a * 255))
        soft = soft.filter(ImageFilter.GaussianBlur(1.5))
        gy, gx = np.gradient(np.asarray(soft, np.float32) / 255)
        edge = np.clip(np.hypot(gx, gy) * 4, 0, 1)
        n = int(np.clip(0.55 * a.sum(), 3000, 45000))
        wgt = (a * (1 + 1.5 * edge)).ravel()
        i = r.choice(wgt.size, n, p=wgt / wgt.sum())
        loose = (r.random(n) < 0.08) * r.normal(0, 0.035, (2, n))   # some dust
        out.append(dict(x=(px.ravel()[i] + r.random(n) - w / 2) * PX + loose[0],
                        y=(h / 2 - py.ravel()[i] - r.random(n)) * PX + loose[1],
                        p=0.8 * (1 + 1.4 * edge.ravel()[i]),
                        rgb=np.broadcast_to(INK, (n, 3))))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def written(P, words, on=0.0, off=np.inf):
    """The photo's dimmest dots become the words, shown from on to off."""
    n = words["x"].size
    dim = np.argsort(P["p"] * np.asarray(P["rgb"]).sum(-1))[:n]
    Q = {k: np.array(v, np.float32) for k, v in P.items()}
    for k in ("x", "y", "p", "rgb"):
        Q[k][dim] = words[k]
    Q["on"], Q["off"] = np.full(N, -np.inf), np.full(N, np.inf)
    Q["on"][dim], Q["off"][dim] = on, off
    return Q


def named(fn, name, words, on=0.35, off=np.inf):
    """A legend's photo with his name laid round him."""
    return still(written(fn.P, lettering(name, words), on, off), fn.even,
                 fn.__name__)


# ── glitch: a broken signal, at a scene's start and end ──
def glitch(fn, length, lead=0.3, tail=0.35, seed=0):
    """Bands of the picture jump sideways, colours split red and cyan,
    whole strips drop out and the light flickers; a new tear every frame."""
    def broken(u, v, w, t):
        x, y, z, p, rgb = fn(u, v, w, t)[:5]
        k = max(1 - t / max(lead, 1e-6), (t - length) / max(tail, 1e-6) + 1, 0.0)
        if k <= 0:
            return x, y, z, p, rgb
        k = min(k, 1.0)
        r = np.random.default_rng(seed * 10_000 + int(t * 60))
        band = ((y + 6) / (0.04 + 0.2 * r.random())).astype(int) % 256
        torn = r.random(256) < 0.45 * k
        x = x + np.where(torn, r.normal(0, 0.45, 256), 0)[band] * k
        p = p * np.where(r.random(256) < 0.2 * k, 0, 1)[band]
        part = np.minimum((w * 3).astype(int), 2)           # red, cyan, as is
        x = x + np.choose(part, [-0.09, 0.09, 0.0]) * k
        tint = np.float32([[1.7, 0.25, 0.3], [0.25, 1.2, 1.7], [1, 1, 1]])[part]
        rgb = np.broadcast_to(np.asarray(rgb, np.float32), (u.size, 3))
        rgb = rgb * (1 - k + k * tint)
        p = p * (1 + 0.8 * k * (r.random() - 0.4))
        return x, y, z, p, rgb
    for a in ("steady", "even", "halo_scale", "shake", "pulse", "P"):
        if hasattr(fn, a):
            setattr(broken, a, getattr(fn, a))
    broken.__name__ = fn.__name__
    return broken


# ── the dedication: the club in maroon, the channel in blue ──
MAROON = np.float32([0.95, 0.1, 0.17])
WHITE = np.float32([1.1, 1.1, 1.1])


def dedication_points(n, seed=19):
    rows = [([("Tüm ", WHITE), ("Trabzonspor", MAROON), (" camiasına", WHITE)],
             54, -80), ([("sevgilerle…", WHITE)], 54, 6),
            ([("Code of X", None)], 46, 130)]
    font = lambda tall: ImageFont.truetype("bahnschrift.ttf", round(tall / 0.7))
    W_, H_ = 1100, 600
    layers, paints = [], []
    for parts, tall, dy in rows:
        f = font(tall)
        f.set_variation_by_name("Bold")
        x = W_ / 2 - sum(f.getlength(t) for t, _ in parts) / 2
        for text, paint in parts:
            m = Image.new("L", (W_, H_))
            ImageDraw.Draw(m).text((x, H_ / 2 + dy), text, font=f, fill=255,
                                   anchor="lm")
            x += f.getlength(text)
            layers.append(np.asarray(m, np.float32) / 255)
            paints.append(paint)
    a = np.stack(layers)
    alpha = a.max(0)
    m = Image.fromarray(np.uint8(alpha * 255))
    m = m.filter(ImageFilter.GaussianBlur(1.5))
    gy, gx = np.gradient(np.asarray(m, np.float32) / 255)
    edge = np.clip(np.hypot(gx, gy) * 4, 0, 1)
    wgt = alpha * (1 + 1.5 * edge)
    r = np.random.default_rng(seed)
    i = r.choice(wgt.size, n, p=wgt.ravel() / wgt.sum())
    y, x = np.divmod(i, W_)
    which = np.argmax(a.reshape(len(layers), -1)[:, i], 0)
    rgb = np.zeros((n, 3), np.float32)
    for k, paint in enumerate(paints):
        if paint is None:                       # the channel's own blue
            c = 0.2 * r.random(n) ** 2.5
            paint = np.stack([0.22 + c, 0.52 + 1.03 * c, np.ones(n)], 1)
        rgb[which == k] = np.broadcast_to(paint, (n, 3))[which == k]
    return dict(x=(x + r.random(n) - W_ / 2) * PX,
                y=(H_ / 2 - y - r.random(n)) * PX,
                p=np.where(rgb.min(1) > 1, 0.3, 0.55) * (1 + 1.6 * edge.ravel()[i]),
                rgb=rgb)                        # white needs fewer, softer dots


DEDICATION = dedication_points(N)


def dedication(u, v, w, t):
    i = np.minimum((u * N).astype(int), N - 1)
    D = DEDICATION
    return D["x"][i], D["y"][i], 0.03 * (v - 0.5), D["p"][i], D["rgb"][i]


dedication.steady = 1.0                     # halo, shake and beat as the 61


# ── the last legend: the camera closes in on the kicking boot ──
def closing_in(fn, name, foot, start, dur, far=7.0):
    w, h = load(name).size
    fx, fy = (foot[0] - 0.5) * w * PX, (0.5 - foot[1]) * h * PX

    def moved(u, v, w_, t):
        x, y, z, p, rgb = fn(u, v, w_, t)
        aim = ease((t - start) / (0.6 * dur))       # first turn to the boot,
        s = 1 + (far - 1) * ease((t - start) / dur) ** 2    # then go close
        return (x - fx * aim) * s, (y - fy * aim) * s, z, p * s ** 0.6, rgb
    for a in ("steady", "even", "halo_scale", "shake", "pulse"):
        setattr(moved, a, getattr(fn, a))
    moved.__name__ = fn.__name__
    return moved


# 3 · a stadium screen: one dot per cell, each the colour of its cell
def grid(name, dust=0.0, seed=3):
    """dust > 0: a squad cut from the background, its outline breaking up."""
    img, alpha = load(name, cutout=True)
    cols = int(np.sqrt(N * img.width / img.height))
    rows = N // cols
    small = lambda a: np.asarray(Image.fromarray(a).resize((cols, rows),
                                                         Image.LANCZOS))
    cell = np.asarray(img.resize((cols, rows), Image.LANCZOS), np.float32) / 255
    cell = cell.reshape(-1, 3)
    cx, cy = np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5)
    x = (cx.ravel() / cols - 0.5) * img.width * PX
    y = (0.5 - cy.ravel() / rows) * img.height * PX
    if dust:                                    # near the outline: drifting off
        soft = Image.fromarray((alpha * 255).astype(np.uint8))
        soft = soft.filter(ImageFilter.GaussianBlur(0.003 * img.width))
        g = small(np.asarray(soft, np.float32) / 255).ravel()
        cover = np.maximum(small(alpha).ravel(), 1e-3)
        cell = np.clip(cell / cover[:, None], 0, 1) * g[:, None]
        r = np.random.default_rng(seed)
        x = x + r.normal(0, dust, x.size) * (1 - g) ** 3
        y = y + r.normal(0, dust, y.size) * (1 - g) ** 3
    spare = N - x.size                          # left over: dark, at the centre
    pad = lambda a: np.concatenate([a, np.zeros((spare,) + a.shape[1:])])
    return still(dict(x=pad(x), y=pad(y), p=pad(np.ones(x.size)),
                      rgb=pad(look(cell))), 1.0, "grid")


# 3 · a player alone: wider dots, and his outline breaks up into loose dust
def dots(name, pitch=3.0, boost=1.5, edge=0.04, dust=0.2, seed=3):
    img, alpha = load(name, cutout=True)       # pitch: screen pixels between dots
    w, h = img.size
    cols, rows = int(w / pitch), int(h / pitch)
    small = lambda a: np.asarray(Image.fromarray(a).resize((cols, rows),
                                                         Image.LANCZOS))
    rgb = np.asarray(img, np.float32) / 255
    cover = np.maximum(small(alpha), 1e-3)
    cell = np.stack([small(rgb[..., c]) for c in range(3)], -1) / cover[..., None]
    soft = Image.fromarray((alpha * 255).astype(np.uint8))
    soft = soft.filter(ImageFilter.GaussianBlur(0.006 * w))
    soft = np.asarray(soft, np.float32)
    g = small(soft / 255) * frame_fade(cols, rows, edge)
    cx, cy = np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5)
    k = max(1, N // cx.size)                    # dots stacked on each cell
    n = cx.size * k
    x = np.repeat((cx.ravel() / cols - 0.5) * w * PX, k)
    y = np.repeat((0.5 - cy.ravel() / rows) * h * PX, k)
    c = look(np.clip(cell.reshape(-1, 3) * g.reshape(-1, 1) * boost, 0, 1))
    c = c * (pitch / 2.5) / k                   # wider apart, each dot brighter
    loose = np.repeat(1 - g.ravel(), k) ** 2    # near the outline: drifting off
    r = np.random.default_rng(seed)
    x, y = x + r.normal(0, dust, n) * loose, y + r.normal(0, dust, n) * loose
    pad = lambda a: np.concatenate([a, np.zeros((N - n,) + a.shape[1:])])
    return still(dict(x=pad(x), y=pad(y), p=pad(np.ones(n)),
                      rgb=pad(np.repeat(c, k, 0))), 1.0, "dots")


# 5 · lines: the dots trace every edge, in the photo's own colours
def lines(name, seed=5, shade=None):
    """shade: (x0, y0, x1, y1, k) as parts of the photo; that area is k darker."""
    img = load(name)
    a = np.asarray(img, np.float32) / 255
    lum = a @ np.float32([0.299, 0.587, 0.114])
    soft = img.convert("L").filter(ImageFilter.GaussianBlur(1.2))
    gy, gx = np.gradient(np.asarray(soft, np.float32) / 255)
    edge = np.clip(np.hypot(gx, gy) * 9, 0, 1)
    wgt = 0.03 * lum + edge ** 2
    r = np.random.default_rng(seed)
    i = r.choice(wgt.size, N, p=wgt.ravel() / wgt.sum())
    py, px = np.divmod(i, img.width)
    rgb = a.reshape(-1, 3)[i] / np.maximum(lum.ravel()[i], 0.3)[:, None]
    p = 0.3 + 1.2 * edge.ravel()[i]
    if shade:                           # e.g. a bright face: let its lines show
        x0, y0, x1, y1, k = shade
        box = Image.new("L", img.size)
        ImageDraw.Draw(box).rectangle([x0 * img.width, y0 * img.height,
                                       x1 * img.width, y1 * img.height], fill=255)
        box = box.filter(ImageFilter.GaussianBlur(0.02 * img.width))
        p = p * (1 - k * np.asarray(box, np.float32).ravel()[i] / 255)
    return still(dict(x=(px + r.random(N) - img.width / 2) * PX,
                      y=(img.height / 2 - py - r.random(N)) * PX,
                      p=p, rgb=1.1 * rgb), 0.6, "lines")


# 6 · code: the photo typed out in characters, dots along every stroke
def code(name, size=7, dim=0.55, seed=5, no_green=False):
    img = load(name)
    font = ImageFont.truetype("consolab.ttf", 2 * size)    # typed at twice the size
    cw, ch = font.getlength("M"), 2.24 * size
    cols, rows = int(2 * img.width / cw), int(2 * img.height / ch)
    cell = np.asarray(img.resize((cols, rows), Image.LANCZOS), np.float32) / 255
    if no_green:                        # an old print's green cast, taken out
        cell[..., 1] = np.minimum(cell[..., 1], cell[..., [0, 2]].max(-1))
        grey = cell.mean(-1, keepdims=True)     # and the dark parts lose their tint
        cell = grey + (cell - grey) * np.clip(grey / 0.35, 0, 1)
    lum = cell @ np.float32([0.299, 0.587, 0.114])
    ink = Image.new("L", (2 * img.width, 2 * img.height))
    pen = ImageDraw.Draw(ink)
    for row, col in np.ndindex(rows, cols):
        k = min(len(RAMP) - 1, int(lum[row, col] ** 0.8 * len(RAMP)))
        if k:
            pen.text((col * cw, row * ch), RAMP[k], font=font, fill=255)
    ink = np.asarray(ink, np.float32) / 255
    r = np.random.default_rng(seed)
    i = r.choice(ink.size, N, p=ink.ravel() / ink.sum())
    py, px = np.divmod(i, ink.shape[1])
    hit = (np.minimum(py // ch, rows - 1).astype(int),
           np.minimum(px // cw, cols - 1).astype(int))
    L = lum[hit][:, None]
    rgb = cell[hit] / np.maximum(L, 0.2) * np.minimum(1, 0.55 + 1.2 * L)
    return still(dict(x=((px + r.random(N)) / 2 - img.width / 2) * PX,
                      y=(img.height / 2 - (py + r.random(N)) / 2) * PX,
                      p=np.ones(N), rgb=look(dim * rgb)), 1.0, "code")


# ── the finale: a ball, three stadiums, a whirl and the number 61 ──
def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ball_points(n, seed=13):
    """A classic ball: white hexagons, black pentagons, thin dark seams.
    Points on the sphere, a pentagon facing us and one above it."""
    r = np.random.default_rng(seed)
    z = 2 * r.random(n) - 1
    a = 2 * np.pi * r.random(n)
    ring = np.sqrt(1 - z * z)
    P = np.stack([ring * np.cos(a), ring * np.sin(a), z], 1)
    g = (1 + 5 ** 0.5) / 2
    ico = [(0, s1, s2 * g) for s1 in (-1, 1) for s2 in (-1, 1)]
    ico = ico + [(b, c, a_) for a_, b, c in ico] + [(c, a_, b) for a_, b, c in ico]
    dod = [(x, y, z_) for x in (-1, 1) for y in (-1, 1) for z_ in (-1, 1)]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            dod += [(0, s1 * g, s2 / g), (s2 / g, 0, s1 * g), (s1 * g, s2 / g, 0)]
    C = np.float32(ico + dod)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    front, up = C[0], C[np.argsort(C[:12] @ C[0])[-2]]     # a pentagon, a neighbour
    f = -front                                  # turn: that pentagon faces the lens
    u_ = up - (up @ f) * f
    u_ /= np.linalg.norm(u_)
    R = np.stack([np.cross(u_, f), u_, f])      # rows: new x, y, z axes
    C = C @ R.T
    tilt = -0.15                                # the front pentagon a little low
    Rx = np.float32([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)],
                     [0, np.sin(tilt), np.cos(tilt)]])
    C = C @ Rx.T
    # a panel is the flat face a ray from the centre meets first:
    # pentagons sit a little deeper than hexagons (2.3274 vs 2.2673 edges)
    hit = (P @ C.T) / np.where(np.arange(32) < 12, 2.3274, 2.2673)
    near = np.sort(hit, 1)
    face = np.argmax(hit, 1)
    seam = near[:, -1] - near[:, -2] < 0.006    # where two panels are sewn
    p = np.where(face < 12, 0.13, 0.95) * np.where(seam, 0.15, 1.0)
    return P.astype(np.float32), p


BALL, BALL_P = ball_points(N)
SUN = np.float32([-0.45, 0.55, -0.7]) / np.linalg.norm([-0.45, 0.55, -0.7])


# finale 1 · the ball: born at the boot, the camera backs off, then it flies
# spinning straight at the lens; it never stops turning
def ball(u, v, w, t):
    i = np.minimum((u * N).astype(int), N - 1)
    back = ease((t - 0.45) / 0.6)                   # the camera backs away
    shot = np.clip((t - 1.85) / 1.07, 0, 1) ** 3    # then it is shot at us
    depth = -3.4 + 4.4 * back - 8.4 * shot          # close, far, past the lens
    a, b = 4.0 * t + 9.0 * shot, 1.3 * t            # always spinning
    x, y, z = BALL[i].T
    x, z = x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)
    y, z = y * np.cos(b) - z * np.sin(b), z * np.cos(b) + y * np.sin(b)
    light = 0.45 + 0.65 * np.clip(x * SUN[0] + y * SUN[1] + z * SUN[2], 0, 1)
    inside = np.clip(1.6 - (depth + 6.2), 0, 1)     # near: its inside shows too
    seen = np.where(z < 0.05, 1.0, inside * 0.5)    # the far side stays hidden
    bob = 0.06 * np.sin(5 * t) * back * (1 - shot)  # hanging in the air
    return (0.9 * x, 0.9 * y + bob, 0.9 * z + depth,
            BALL_P[i] * light * seen, np.ones((u.size, 3)) * 0.9)


ball.steady, ball.halo_scale, ball.shake, ball.pulse = 1.0, 0.3, 0.0, 0.0


def number_points(n, text="61", height=3.4, seed=17):
    """The number in the club's colours: 6 maroon, 1 sky blue."""
    font = ImageFont.truetype("bahnschrift.ttf", 520)
    font.set_variation_by_name("Bold")
    W_, H_ = int(font.getlength(text)) + 40, 600
    ink = [Image.new("L", (W_, H_)) for _ in text]
    x0 = 20
    for k, ch in enumerate(text):
        ImageDraw.Draw(ink[k]).text((x0, H_ // 2), ch, font=font, fill=255,
                                    anchor="lm")
        x0 += font.getlength(ch)
    a = np.stack([np.asarray(m, np.float32) / 255 for m in ink])
    alpha = a.max(0)
    m = Image.fromarray(np.uint8(alpha * 255)).filter(ImageFilter.GaussianBlur(2))
    gy, gx = np.gradient(np.asarray(m, np.float32) / 255)
    edge = np.clip(np.hypot(gx, gy) * 5, 0, 1)
    wgt = alpha * (1 + 1.5 * edge)
    r = np.random.default_rng(seed)
    i = r.choice(wgt.size, n, p=wgt.ravel() / wgt.sum())
    y, x = np.divmod(i, W_)
    ys, xs = np.nonzero(alpha > 0.5)
    s = height / (ys.max() - ys.min())
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    paint = np.where(a[0].ravel()[i] > a[1].ravel()[i], 0, 1)   # 6 maroon, 1 blue
    return dict(x=(x + r.random(n) - cx) * s, y=(cy - y - r.random(n)) * s,
                rgb=np.float32([[0.95, 0.1, 0.17], GAIN[1] * PAINT[1]])[paint],
                p=LIGHT[paint] * (1 + 1.6 * edge.ravel()[i]))   # deep maroon


NUMBER = number_points(N)


# finale 3 · out of the whirl, the number 61
def sixty_one(u, v, w, t):
    i = np.minimum((u * N).astype(int), N - 1)
    x, y = NUMBER["x"][i], NUMBER["y"][i]
    k = ease(t / 1.9)
    r = np.hypot(x, y) * (0.15 + 0.85 * k)
    a = np.arctan2(y, x) - 7 * (1 - k) ** 1.5 / (np.hypot(x, y) + 0.35)
    return (r * np.cos(a), r * np.sin(a), 0.03 * (v - 0.5), NUMBER["p"][i],
            NUMBER["rgb"][i])


sixty_one.steady = 1.0                      # halo, shake and beat as usual


# finale 2 · three stadiums, one camera move: in on the stands, a drift left
# into the second view, a rush backwards out of the ground, then the whirl
def frozen(fn):
    """A photo shape's dots as plain arrays, in their own order."""
    u = (np.arange(N) + 0.5) / N
    x, y, z, p, rgb = fn(u, u, u, 0.0)
    return np.stack([x, y]), np.asarray(p, np.float32), np.asarray(rgb, np.float32)


STANDS = (0.0, -0.19)                           # the TRABZONSPOR seats, stadium 1
INSIDE = (-0.15, 0.35)                          # the inner stand, seen from the air


def stadiums(u, v, w, t):
    i = np.argsort(np.argsort(u))               # every dot its own place
    (A, pa, ca), (B, pb, cb), (C, pc, cc) = (VIEW[k] for k in range(3))
    A, B, C = A[:, i], B[:, i], C[:, i]
    at, ins = np.float32(STANDS)[:, None], np.float32(INSIDE)[:, None]
    # 1 · in close on the stands, easing back until the ground fits
    A = at + (A - at) * (3.0 - 2.0 * ease(t / 3.6))
    # 2 · the camera drifts left: one view fades as the next appears
    e = ease((t - 5.84) / 1.6)
    A, B = A + np.float32([[1.6 * e], [0]]), B - np.float32([[1.6 * (1 - e)], [0]])
    # 3 · a rush backwards: the view shrinks, the air streaks, the ground is seen
    s2 = 1 - 0.85 * ease((t - 9.73) / 0.9) ** 1.5
    s3 = 2.6 - 1.6 * ease((t - 10.13) / 1.5)
    rush = 3.0 * (np.clip((t - 9.73) / 0.6, 0, 1) - ease((t - 10.4) / 1.2))
    streak = 1 + np.clip(rush, 0, None) * 0.35 * w
    B, C = ins + (B - ins) * s2 * streak, ins + (C - ins) * s3 * streak
    # 3b · the ground comes alive: it brightens, and light sweeps the roof twice
    # in the club's colours: first a maroon light, then a sky blue one
    glow = 0.55 + 0.25 * ease((t - 10.6) / 1.2)
    paint = cc[i]
    for start, light in ((10.9, MAROON), (12.2, GAIN[1] * PAINT[1])):
        pos = -3.4 + 6.8 * np.clip((t - start) / 1.2, 0, 1)
        on = (start < t < start + 1.2)
        band = on * np.exp(-((C[0] + 0.5 * C[1] - pos) / 0.5) ** 2)
        glow = glow + 2.6 * band
        paint = paint * (1 - band[:, None]) + np.float32(light) * band[:, None]
    # 4 · the whirl: everything is drawn down to the centre
    k = ease((t - 13.62) / 1.94)
    r = np.hypot(*C)
    a = np.arctan2(C[1], C[0]) + 7 * k ** 1.5 / (r + 0.35)
    C = np.stack([r * np.cos(a), r * np.sin(a)]) * (1 - 0.85 * k)
    # which view each dot draws: a quiet cross-fade, dot by dot
    show = np.where(v < e, 1, 0)
    show = np.where(v < ease((t - 10.13) / 0.6), 2, show)
    P = np.where(show == 0, A, np.where(show == 1, B, C))
    p = np.choose(show, [pa[i], pb[i] * s2 ** 0.8, pc[i] * s3 ** 0.8 * glow])
    p = p * (1 + 1.2 * k)
    rgb = np.where((show == 0)[:, None], ca[i], np.where((show == 1)[:, None],
                                                        cb[i], paint))
    return P[0], P[1], 0.02 * (w - 0.5), p, rgb


stadiums.steady, stadiums.even = 1.0, 0.8
stadiums.halo_scale = stadiums.shake = stadiums.pulse = 0.0


SEASONS = {"1967": "1967–68", "1975": "1975–76", "1976": "1976–77",
           "1978": "1978–79", "1979": "1979–80", "1980": "1980–81",
           "1983": "1983–84", "1996": "1996–97", "2010": "2010–11",
           "2021": "2021–22"}
CHAMPIONS = {"1975", "1976", "1978", "1979", "1980", "1983", "2021"}
CLOSE = 2.0                                     # how near the camera goes


# ── the squads: the whole team and its season, then the camera walks the faces
def squad(year, sweep, seed=3):
    """sweep: where the close look starts and ends, as parts of the photo."""
    name = f"squad_{year}"
    w, h = load(name).size
    words = [(SEASONS[year], 0.5, 1.13, 0.085, 0, False)]
    if year in CHAMPIONS:                       # a title season: said above them
        words.append(("ŞAMPİYON", 0.5, 0.5 - 425 / h, 70 / h, 0, False))
    label = lettering(name, words)
    P = written(grid(name, dust=0.12, seed=seed).P, label, 0.3, 2.3)
    (x0, y0), (x1, y1) = sweep

    def fn(u, v, w_, t):
        i = np.argsort(np.argsort(u))
        near, walk = ease((t - 2.2) / 0.9), ease((t - 2.4) / 2.9)
        s = 1 + (CLOSE - 1) * near
        fx = (x0 + (x1 - x0) * walk - 0.5) * w * PX * near
        fy = (0.5 - y0 - (y1 - y0) * walk) * h * PX * near
        return ((P["x"][i] - fx) * s, (P["y"][i] - fy) * s, 0.02 * (v - 0.5),
                shown(P, t)[i] * s ** 1.7, P["rgb"][i])
    fn.__name__, fn.steady, fn.even = "squad", 1.0, 1.0
    fn.halo_scale = fn.shake = fn.pulse = 0.0
    return fn


SQUADS = ["1967", "1975", "1976", "1978", "1979", "1980", "1983", "1996",
          "2010", "2021"]
WALKS = [((0.25, 0.3), (0.75, 0.3)), ((0.75, 0.62), (0.25, 0.62))]

# each legend: how he is drawn, and his name laid round him:
# (text, x, y, letter height, angle, behind him), x, y as parts of the photo
LEGENDS = [
    (code, "senol_gunes", {}, [("ŞENOL\nGÜNEŞ", 0.15, 0.26, 0.1, 0, True)]),
    (code, "cemil_usta", dict(no_green=True),
     [("CEMİL\nUSTA", 0.2, 0.24, 0.12, 0, False)]),
    (code, "kadir_ozcan", {}, [("KADİR ÖZCAN", -0.13, 0.5, 0.11, 90, False)]),
    (dots, "ali_kemal_denizci", {}, [("ALİ\nKEMAL", 0.12, 0.6, 0.09, 0, True),
                                     ("DENİZCİ", 0.9, 0.6, 0.085, 0, False)]),
    (code, "necmi_perekli", {}, [("NECMİ", 0.14, 0.3, 0.14, 0, True),
                                 ("PEREKLİ", 0.86, 0.3, 0.14, 0, True)]),
    (dots, "arveladze", {}, [("ARÇİL & ŞOTA\nARVELADZE", 0.5, -0.22, 0.09, 0,
                              False)]),
    (lines, "unal_karaman", dict(shade=(0.33, 0.04, 0.48, 0.30, 0.7)),
     [("ÜNAL KARAMAN", 0.45, -0.08, 0.08, 0, True)]),
    (dots, "colman", {}, [("GUSTAVO", -0.42, 0.5, 0.15, 90, False),
                          ("COLMAN", 1.42, 0.5, 0.15, -90, False)]),
    (lines, "fatih_tekke", {}, [("FATİH", 0.19, 0.15, 0.16, 0, True),
                                ("TEKKE", 0.81, 0.15, 0.16, 0, True)]),
    (dots, "gokdeniz_karadeniz", {},
     [("GÖKDENİZ\nKARADENİZ", 0.2, 0.24, 0.08, 8, False)]),
    (lines, "hami_mandirali", dict(shade=(0.47, 0.03, 0.66, 0.22, 0.7)),
     [("HAMİ\nMANDIRALI", 0.74, 0.72, 0.08, 0, False)])]


FOOT = (0.9, 0.41)                              # Hami's kicking boot


def timeline():
    beats = json.loads((HERE / "cikti" / "trabzonspor_beats.json").read_text())
    beat = lambda k: beats["vuruslar"][k]
    cut = 0.04                                  # a glitch is a cut, not a morph
    T = [(glitch(crest, beat(4), lead=0.0), 0.0, 0.8, "flow"),
         (glitch(lines("fan"), beat(10) - beat(4), seed=1), beat(4), cut, "flow"),
         (glitch(dedication, 9.0, tail=0.0, seed=2), beat(10), cut, "flow")]
    for k, year in enumerate(SQUADS):           # eleven beats each
        T.append((squad(year, WALKS[k % 2]), beat(16 + 11 * k), 0.9, "flow"))
    for k, (draw, name, extra, words) in enumerate(LEGENDS):    # five beats each
        last = k == len(LEGENDS) - 1
        fn = named(draw(name, **extra), name, words, off=2.9 if last else np.inf)
        if last:                                # ten beats: the boot comes close
            fn = closing_in(fn, name, FOOT, 2.9, beat(186) - beat(176) - 2.9)
        T.append((fn, beat(126 + 5 * k), 0.5, "slam"))
    T.append((ball, beat(186), 0.45, "flow"))
    T.append((stadiums, beat(192), 0.7, "flow"))
    T.append((sixty_one, beat(224), 0.8, "flow"))
    return T


VIEW = [frozen(lines("stadium_1")), frozen(grid("stadium_2")),
        frozen(lines("stadium_3"))]
TIMELINE = timeline()


def main():
    render(__file__, N, "trabzonspor.wav", "trabzonspor_beats.json",
           "trabzonspor.mp4", TIMELINE, seed=7, shake=True, halo=0.2, sizes=True,
           mono=True, clean_morph=True, sharp=True, final_note="founded 1967",
           hud_color="blue_white", fps=60)


if __name__ == "__main__":
    main()
