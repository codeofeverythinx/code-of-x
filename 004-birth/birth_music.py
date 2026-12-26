"""Birth (video 004) music: fully synthesized with numpy, no samples.

Calm, mysterious orchestral-ambient piece, 60 BPM, D minor -> D major, 60 seconds.
One beat = 1 s, one bar = 4 s.
    0     void: sub drone, air, one falling glass tone (the spark)
    4     first cells: a bell on every division (1 -> 2 -> 4 -> 8 -> 16)
    8     implantation: soft landing, low strings rise
    12    felt-piano ostinato in eighths, chords Dm Bb F C
    22    first heartbeat; from 24 a steady lub-dub, one per second
    30    growth: ostinato in sixteenths, choir and organ join
    40    thumb: everything thins out, celesta line over the heart
    48    swell: organ, strings, choir, low horns, Gm -> A
    54    eye opens: D major bloom
    56.5  dive into the pupil: riser, filters open
    58.5  through: the hall rings out, one high shimmer, tail to 60
Usage: python birth_music.py
    -> cikti/birth_music.wav + cikti/birth_beats.json
"""

import json
import wave
from pathlib import Path

import numpy as np

SR = 44100
BPM = 60
BEAT = 60 / BPM
DUR = 60.0
N = int(DUR * SR)
OUT = Path(__file__).resolve().parent / "cikti"
rng = np.random.default_rng(4)

T_SPARK, T_LAND, T_HEART, T_GROW = 0.5, 8.5, 22.0, 30.0
T_THUMB, T_SWELL, T_EYE, T_DIVE, T_PASS = 40.0, 48.0, 54.0, 56.5, 58.5
DIVISIONS = [4.0, 5.0, 6.0, 7.0]
HEART = [22.0, 23.4] + [float(k) for k in range(24, 58)]

BUS = {k: np.zeros((2, N)) for k in ("music", "heart", "fx")}


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(bus, t0, sig, gain=1.0, pan=0.0):
    a = int(round(t0 * SR))
    if sig.ndim == 1:
        th = (pan + 1) * np.pi / 4
        sig = np.stack([sig * np.cos(th), sig * np.sin(th)]) * np.sqrt(2)
    sig = sig.copy()                 # short fades: no clicks at the edges
    fi, fo = min(22, sig.shape[1] // 4), min(220, sig.shape[1] // 4)
    sig[:, :fi] *= np.linspace(0, 1, fi)
    sig[:, sig.shape[1] - fo:] *= np.linspace(1, 0, fo)
    if a < 0:
        sig, a = sig[:, -a:], 0
    if a >= N:
        return
    b = min(N, a + sig.shape[1])
    BUS[bus][:, a:b] += gain * sig[:, : b - a]


def filt(x, lo=None, hi=None, slope=4):
    n = len(x)
    X = np.fft.rfft(x, 2 * n)
    f = np.fft.rfftfreq(2 * n, 1 / SR)
    f[0] = 1e-3
    m = np.ones_like(f)
    if hi:
        m /= np.sqrt(1 + (f / hi) ** (2 * slope))
    if lo:
        m /= np.sqrt(1 + (lo / f) ** (2 * slope))
    return np.fft.irfft(X * m, 2 * n)[:n]


def formant(x, peaks):               # vowel colour: bumps on a log-frequency axis
    n = len(x)
    X = np.fft.rfft(x, 2 * n)
    f = np.fft.rfftfreq(2 * n, 1 / SR) + 1
    m = 0.04 / np.sqrt(1 + (f / 900) ** 4)
    for fc, g in peaks:
        m = m + g * np.exp(-np.log(f / fc) ** 2 / 0.02)
    return np.fft.irfft(X * m, 2 * n)[:n]


def saw(f, n, ph0=None):             # band-limited saw (polyBLEP), f may glide
    dt = np.broadcast_to(np.asarray(f, float) / SR, (n,))
    ph0 = rng.random() if ph0 is None else ph0
    t = (ph0 + np.cumsum(dt)) % 1.0
    y = 2 * t - 1
    m = t < dt
    x = t[m] / dt[m]
    y[m] -= x + x - x * x - 1
    m = t > 1 - dt
    x = (t[m] - 1) / dt[m]
    y[m] -= x * x + x + x + 1
    return y


def swell(n, a, dur, r):             # slow bow: sine-shaped rise, hold, long release
    t = np.arange(n) / SR
    e = np.sin(np.pi / 2 * np.clip(t / a, 0, 1)) ** 2
    return e * np.where(t < dur, 1.0, np.exp(-(t - dur) / r))


def vibrato(n, rate, cents, delay=0.8):
    t = np.arange(n) / SR
    lfo = np.sin(2 * np.pi * rate * t + rng.random() * 6.3) * np.minimum(1, t / delay)
    return 2 ** (cents * lfo / 1200)


def noise(n):
    return rng.normal(size=n)


# ── instruments ──
def strings(notes, dur, cut=1400, a=1.2, r=2.2):
    n = int((dur + 3 * r) * SR)
    ch = []
    for side in (0, 1):
        x = sum(saw(hz(m) * 2 ** (d / 1200) * vibrato(n, 4.6 + rng.random(), 7), n)
                for m in notes for d in ((-9, 2, 11) if side else (-11, -2, 9)))
        ch.append(filt(x, hi=cut, slope=2))
    return np.stack(ch) * swell(n, a, dur, r) * 0.03


def choir(notes, dur, a=1.6, r=2.5):
    n = int((dur + 3 * r) * SR)
    ch = []
    for side in (0, 1):
        x = sum(saw(hz(m) * 2 ** (d / 1200) * vibrato(n, 5.1 + rng.random() * 0.5, 14), n)
                for m in notes for d in ((-6, 5) if side else (-4, 7)))
        x = x + 0.15 * filt(noise(n), lo=2000, hi=6000) * len(notes)
        ch.append(formant(x, [(720, 1.0), (1150, 0.55), (2700, 0.22)]))
    return np.stack(ch) * swell(n, a, dur, r) * 0.05


def organ(notes, dur, a=1.0, r=2.5):
    n = int((dur + 3 * r) * SR)
    t = np.arange(n) / SR
    ch = []
    for side in (-1, 1):
        x = np.zeros(n)
        for m in notes:
            f = hz(m) * 2 ** (side * 1.5 / 1200)
            for k, g in zip((1, 2, 3, 4, 6, 8), (1, 0.55, 0.3, 0.22, 0.1, 0.06)):
                if f * k < 9000:
                    x += g * np.sin(2 * np.pi * f * k * t + rng.random() * 6.3)
        ch.append(x * (1 + 0.08 * np.sin(2 * np.pi * 0.3 * t + side)))
    return np.stack(ch) * swell(n, a, dur, r) * 0.05


def horn(notes, dur, a=2.0, r=2.0):
    n = int((dur + 3 * r) * SR)
    e = swell(n, a, dur, r)
    x = sum(saw(hz(m) * 2 ** (d / 1200) * vibrato(n, 4.2, 4), n) for m in notes for d in (-5, 5))
    dark, bright = filt(x, hi=320, slope=2), filt(x, hi=1300, slope=2)
    y = (dark + (bright - dark) * e ** 2) * e
    return np.stack([y, np.roll(y, int(0.009 * SR))]) * 0.06


def piano(m, dur):                   # soft felt piano: slightly stretched partials
    n = int((dur + 2.5) * SR)
    t = np.arange(n) / SR
    f = hz(m)
    x = np.zeros(n)
    for k in range(1, 9):
        fk = k * f * np.sqrt(1 + 0.0004 * k * k)
        if fk < 8000:
            x += np.sin(2 * np.pi * fk * t) / k ** 1.6 * np.exp(-t * (0.5 + 0.45 * k))
    x += filt(noise(n), hi=1200) * np.exp(-t / 0.01) * 0.05
    x *= np.minimum(1, t / 0.006) * np.where(t < dur, 1.0, np.exp(-(t - dur) / 0.5))
    return filt(x, hi=2600, slope=2)


def bell(m, decay=2.5):              # celesta / glass bell
    n = int(decay * 3 * SR)
    t = np.arange(n) / SR
    f = hz(m)
    x = sum(g * np.sin(2 * np.pi * f * r * t) * np.exp(-t / (decay * d))
            for r, g, d in ((1, 1, 1), (2.0, 0.35, 0.5), (2.76, 0.25, 0.35),
                            (5.4, 0.12, 0.15), (8.93, 0.05, 0.08)) if f * r < 16000)
    return x * np.minimum(1, t / 0.002)


def heartbeat():
    n = int(0.7 * SR)
    t = np.arange(n) / SR

    def thump(f0, f1, dec, td):
        tt = np.maximum(t - td, 0)
        f = f1 + f0 * np.exp(-tt / 0.025)
        on = np.minimum(1, tt / 0.004) * (t >= td)
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / dec)
        # a muffled knock on top, so the beat is heard on a phone speaker too
        y += 0.45 * np.sin(2 * np.pi * (2.3 * f1) * tt) * np.exp(-tt / (dec * 0.5))
        y += 0.5 * kn * np.exp(-tt / 0.018)
        return y * on

    kn = filt(noise(n), lo=140, hi=520, slope=2)
    kn /= np.abs(kn).max()
    y = thump(40, 42, 0.10, 0.0) + 0.7 * thump(45, 52, 0.075, 0.30)
    return np.tanh(1.5 * y) * 0.8


def sweep_noise(dur, f0, f1, width=0.35):
    n = int(dur * SR)
    W, H = 1024, 256
    x = noise(n + W)
    out = np.zeros(n + W)
    win = np.hanning(W)
    fr = np.fft.rfftfreq(W, 1 / SR) + 1
    for i in range(0, n, H):
        fc = f0 * (f1 / f0) ** (i / n)
        S = np.fft.rfft(x[i:i + W] * win) * np.exp(-np.log(fr / fc) ** 2 / width)
        out[i:i + W] += np.fft.irfft(S, W) * win
    out = out[:n]
    return out / np.abs(out).max()


# ── harmony ──
CHORDS = {"Dm": (38, [50, 57, 62, 65]), "Bb": (34, [50, 53, 58, 62]),
          "F": (41, [48, 53, 57, 60]), "C": (36, [48, 52, 55, 60]),
          "Gm": (43, [50, 55, 58, 62]), "Asus": (33, [50, 52, 57, 62]),
          "A": (33, [49, 52, 57, 61]), "D": (38, [50, 54, 57, 62])}
SEQ = [(8, 4, "Dm"), (12, 4, "Bb"), (16, 4, "F"), (20, 4, "C"),
       (24, 4, "Dm"), (28, 4, "Bb"), (32, 4, "F"), (36, 2, "C"), (38, 2, "A"),
       (40, 4, "Dm"), (44, 4, "Bb"), (48, 3, "Gm"), (51, 1.5, "Asus"), (52.5, 1.5, "A"),
       (54, T_PASS - 54, "D")]
OSTINATO = [0, 1, 2, 1, 3, 1, 2, 1]


def level(t):                        # overall arc of the piece
    pts = [(8, 0.55), (22, 0.7), (30, 0.85), (40, 0.55), (48, 0.75), (54, 1.15), (58.5, 1.25)]
    return float(np.interp(t, *zip(*pts)))


# void: sub drone and air under everything until the pass
n = int(T_PASS * SR)
t = np.arange(n) / SR
dr = (0.6 * np.sin(2 * np.pi * hz(26) * t) + np.sin(2 * np.pi * hz(38) * t + 1)
      + 0.3 * np.sin(2 * np.pi * hz(45) * t)) * (1 + 0.15 * np.sin(2 * np.pi * 0.11 * t))
add("music", 0, dr * np.minimum(1, t / 3) * np.interp(t, [0, 46, 54, 58.5], [0.08, 0.08, 0.14, 0.16]))
air = filt(noise(n), lo=500, hi=3500, slope=1)
air = air / np.abs(air).max() * (0.6 + 0.4 * np.sin(2 * np.pi * 0.07 * t))
add("fx", 0, np.stack([air, np.roll(air, 15000)]) * np.minimum(1, t / 2) * 0.05)

# the spark: a glass tone gliding down, a bell where it appears
add("fx", T_SPARK, bell(86, 3.0), 0.16, 0.1)
n = int(3.6 * SR)
t = np.arange(n) / SR
ph = np.cumsum(2350 * (700 / 2350) ** (t / t[-1])) / SR
glass = (np.sin(2 * np.pi * ph) + 0.2 * np.sin(4 * np.pi * ph)) * np.sin(np.pi * t / t[-1]) ** 2
add("fx", T_SPARK + 0.2, glass * 0.035, 1.0, 0.2)

# first cells: one bell per division, a soft cluster as the ball fills in
for k, (tt, m) in enumerate(zip(DIVISIONS, (74, 77, 81, 86))):
    add("fx", tt, bell(m, 2.2), 0.12, (-0.4, 0.4, -0.2, 0.2)[k])
    add("fx", tt + 0.012, bell(m + 12, 1.2), 0.04, -(-0.4, 0.4, -0.2, 0.2)[k])
for k in range(10):
    tt = 7.3 + k * 0.11 + rng.random() * 0.05
    add("fx", tt, bell(int(rng.choice([86, 89, 93, 98])), 1.0), 0.025, rng.uniform(-0.8, 0.8))

# implantation: the ball settles into the wall
add("heart", T_LAND, heartbeat(), 0.45)
add("fx", T_LAND - 1.2, sweep_noise(1.4, 3000, 400, 0.5) * np.linspace(0, 1, int(1.4 * SR)) ** 2 * 0.06)

# chords: low strings from the landing, choir and organ for growth and the finale
for t0, dur, name in SEQ:
    root, tones = CHORDS[name]
    g = level(t0)
    first = t0 == 8
    a = 3.0 if first else 0.9
    add("music", t0, strings([root, root + 12], dur, cut=500, a=a), 0.9 * g)
    add("music", t0, strings(tones, dur, cut=900 if t0 < 24 else 1500, a=a), g)
    if T_GROW <= t0 < T_THUMB or t0 >= T_SWELL:
        add("music", t0, choir(tones[1:] + [tones[0] + 12], dur), 0.8 * g)
        add("music", t0, organ([root + 12] + tones, dur, a=1.4), 0.6 * g)
    if t0 >= T_SWELL:
        add("music", t0, strings([m + 12 for m in tones], dur, cut=2600), 0.6 * g)
        add("music", t0, horn([root + 12, root + 19], dur, a=1.5), 1.2 * g)
        add("music", t0, organ([root - 12 if root > 36 else root], dur, a=1.5), 0.9 * g)

# eye opens: a high D major bloom over the full chord
add("music", T_EYE, strings([66, 69, 74, 78], T_PASS - T_EYE, cut=4000, a=1.0), 0.8)
add("music", T_EYE, choir([66, 69, 74], T_PASS - T_EYE, a=1.0), 1.0)
for k, m in enumerate((74, 78, 81, 86)):
    add("fx", T_EYE + 0.09 * k, bell(m, 3.0), 0.1, (-0.5, -0.15, 0.15, 0.5)[k])

# felt-piano ostinato: eighths while the embryo forms, sixteenths while it grows
for t0, dur, name in SEQ:
    tones = CHORDS[name][1]
    pool = [m + 12 for m in tones]
    for start, stop, step, g in ((12, 30, 0.5, 0.16), (30, 40, 0.25, 0.14), (48, T_DIVE, 0.25, 0.15)):
        tt = max(t0, start)
        k = int(round((tt - start) / step))
        while tt < min(t0 + dur, stop) - 1e-6:
            gg = g * (0.7 + 0.3 * (k % 4 == 0)) * (1 if start != 48 else 0.6 + 0.6 * (tt - 48) / 8.5)
            add("music", tt, piano(pool[OSTINATO[k % 8]], step * 1.6), gg, 0.3 * np.sin(k * 1.3))
            tt += step
            k += 1

# thumb: a tender celesta line over the heartbeat
MELODY = [(40.0, 81, 1.0), (41.0, 77, 0.5), (41.5, 79, 0.5), (42.0, 81, 1.5), (43.5, 84, 0.5),
          (44.0, 86, 1.0), (45.0, 84, 0.5), (45.5, 82, 0.5), (46.0, 81, 1.0), (47.0, 77, 1.0)]
for tt, m, d in MELODY:
    add("fx", tt, bell(m, 1.6 + d), 0.11, 0.15)
    add("music", tt, piano(m - 12, d), 0.07, -0.15)

# heartbeat: first beats, then steady; softer while the thumb finds the mouth
for tt in HEART:
    g = 0.55 if tt < 24 else 0.95 if tt < T_THUMB else 0.6 if tt < T_SWELL else 1.0
    add("heart", tt, heartbeat(), g)

# dive into the pupil: riser and a rising tone, then the pass
r = sweep_noise(T_PASS - T_DIVE, 250, 9000, 0.4)
add("fx", T_DIVE, r * np.linspace(0, 1, len(r)) ** 2.5 * 0.22)
n = int((T_PASS - T_DIVE) * SR)
t = np.arange(n) / SR
ph = np.cumsum(hz(62) * 2 ** (2 * (t / t[-1]) ** 2)) / SR
add("fx", T_DIVE, np.sin(2 * np.pi * ph) * (t / t[-1]) ** 2 * 0.05)
n = int(1.5 * SR)
t = np.arange(n) / SR
boom = np.sin(2 * np.pi * np.cumsum(30 + 50 * np.exp(-t / 0.2)) / SR) * np.exp(-t / 0.6)
add("fx", T_PASS, boom * np.minimum(1, t / 0.01) * 0.35)
add("fx", T_PASS + 0.05, bell(98, 2.0), 0.07, -0.2)
add("fx", T_PASS + 0.05, bell(105, 1.6), 0.04, 0.3)
n = int((DUR - T_PASS) * SR)
t = np.arange(n) / SR
sh = sum(np.sin(2 * np.pi * hz(m) * t + rng.random() * 6) for m in (86, 93, 98)) / 3
sh = sh * (1 + 0.3 * np.sin(2 * np.pi * 6 * t)) * np.minimum(1, t / 0.15) * np.exp(-t / 0.7)
add("fx", T_PASS, np.stack([sh, np.roll(sh, 400)]) * 0.05)


# ── mix ──
def reverb(x, length, decay, seed, pre=0.02):
    r = np.random.default_rng(seed)
    n = int(length * SR)
    t = np.arange(n) / SR
    ir = r.normal(size=n) * np.exp(-t / decay) * np.clip((t - pre) / 0.05, 0, 1)
    ir = filt(ir, hi=5000, slope=1)
    ir /= np.sqrt(np.sum(ir ** 2))
    m = 1 << int(np.ceil(np.log2(len(x) + n)))
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[: len(x)]


cut = int(T_PASS * SR)                       # through the pupil: the orchestra stops,
for k in ("music", "heart"):                 # only the hall keeps ringing
    BUS[k][:, cut:cut + int(0.12 * SR)] *= np.linspace(1, 0, int(0.12 * SR))
    BUS[k][:, cut + int(0.12 * SR):] = 0
mus = BUS["music"]
mus = 0.8 * mus + 0.45 * np.stack([reverb(mus[0], 7.0, 1.7, 1), reverb(mus[1], 7.0, 1.7, 2)])
hrt = BUS["heart"] + 0.08 * np.stack([reverb(BUS["heart"][0], 1.5, 0.3, 3),
                                      reverb(BUS["heart"][1], 1.5, 0.3, 4)])
fx = BUS["fx"]
fx = 0.8 * fx + 0.5 * np.stack([reverb(fx[0], 6.0, 1.5, 5), reverb(fx[1], 6.0, 1.5, 6)])
mix = mus + 0.6 * hrt + fx
mix = np.stack([filt(c, lo=30, slope=2) for c in mix])   # nothing below what a hall can hold
mix /= np.percentile(np.abs(mix), 99.95)     # headroom first, then gentle saturation
mix = np.tanh(1.0 * mix)
mix /= np.abs(mix).max() / 0.89
mix[:, -int(0.8 * SR):] *= np.linspace(1, 0, int(0.8 * SR)) ** 1.5

OUT.mkdir(exist_ok=True)
wav = OUT / "birth_music.wav"
with wave.open(str(wav), "wb") as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(SR)
    f.writeframes((mix.T * 32767).astype(np.int16).tobytes())
# the particle pulse follows the heart: nothing pulses before the first beat
beats = {"vuruslar": HEART, "tempo": BPM,
         "events": {"spark": T_SPARK, "divisions": DIVISIONS, "land": T_LAND, "heart": T_HEART,
                    "grow": T_GROW, "thumb": T_THUMB, "swell": T_SWELL, "eye": T_EYE,
                    "dive": T_DIVE, "pass": T_PASS}}
(OUT / "birth_beats.json").write_text(json.dumps(beats), encoding="utf-8")
print(f"music: {DUR:.0f} s -> {wav}")
