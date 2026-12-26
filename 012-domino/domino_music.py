"""The sound of 29 dominoes, all synthesised (no recordings).

Every knock sits on the moment two stones touch in the picture, comes from the side
of the screen where it happens, and gets deeper as the stones grow: a tick, a clack,
a thud, a building. Together the knocks play one long falling melody.

    python domino_music.py  ->  cikti/domino_music.wav, cikti/domino_beats.json
"""
import json
import os
import wave

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

import domino as D
import domino_model as M

SR, END, LAND = 48_000, D.END, D.LAND
N = int(SR * END)
T = np.arange(N) / SR
OUT = M.CACHE.parent
rng = np.random.default_rng(12)
PI2 = 2 * np.pi


def band(x, lo=None, hi=None):
    if lo and hi:
        return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
    return sosfilt(butter(2, lo or hi, "high" if lo else "low", fs=SR, output="sos"), x)


def smooth(a, b, t=T):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def sweep(f):
    return np.sin(PI2 * np.cumsum(f) / SR)


def put(buf, x, t, g=1.0, pan=0.0):     # pan: -1 left … 1 right
    x = np.atleast_2d(x)
    x = np.repeat(x, 2, 0) if len(x) == 1 else x
    i = int(t * SR)
    n = min(x.shape[1], N - i)
    a = (pan + 1) * np.pi / 4
    buf[:, i:i + n] += g * x[:, :n] * np.array([[np.cos(a)], [np.sin(a)]]) * 1.41


def where(n, t):                        # side of the screen and distance of a knock
    P, f, r, u, S = D.bird(t)
    d = np.exp(1j * M.ANGLE[n])
    X = np.array([M.EDGE[n].real, 0, M.EDGE[n].imag]) + M.HEIGHT[n] * (np.array([d.real, 0, d.imag]) * 0.6 + [0, 0.7, 0])
    q = (X - P) / S
    z, dist = q @ f, np.linalg.norm(q)
    return float(np.clip((q @ r) / max(abs(z), 0.35) * 1.3, -0.8, 0.8)), float(dist)


# ── the melody: one note per knock, five octaves down, over slow chords ──
CHORDS = [(0.0, (50, 57, 62, 65)), (6.6, (46, 53, 58, 65)), (12.9, (41, 53, 57, 60)), (19.6, (48, 55, 60, 64)),
          (25.6, (50, 57, 62, 65))]       # D minor, B flat, F, C, D minor
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
hits = [D.WHEN(n + 1) for n in range(M.COUNT - 1)]
line = []
for k, t in enumerate(hits):            # the chord note nearest to a steady descent
    tones = [c for c in CHORDS if c[0] <= t][-1][1]
    goal = 93 - 57 * k / 27
    pool = [m for x in tones for m in range(x % 12, 108, 12)]
    pool = [m for m in pool if not line or m != line[-1]]
    line.append(min(pool, key=lambda m: abs(m - goal)))

dry, soft = np.zeros((2, N)), np.zeros((2, N))
for k, t in enumerate(hits):
    size = k / 27                       # 0 = millimetres, 1 = a building
    pan, dist = where(k, t)
    near = 1 / (0.75 + 0.35 * dist)
    m = int((0.5 + 2.6 * size) * SR)
    q = np.arange(m) / SR
    # the stone itself: a few ringing modes, lower and longer as it grows
    f0 = 2600 * 2 ** (-5.2 * size)
    x = sum(np.sin(PI2 * f0 * a * q + a) * np.exp(-q / ((0.022 + 0.10 * size) / a ** 0.6)) * g
            for a, g in ((1, 1), (2.32, 0.6), (3.9, 0.4), (5.6, 0.22)))
    x += band(rng.normal(size=m), 900 * 2 ** (-2 * size)) * np.exp(-q / (0.004 + 0.012 * size)) * 0.9
    if size > 0.3:                      # weight
        s = (size - 0.3) / 0.7
        x += s * 1.9 * sweep(34 + 70 * np.exp(-q / 0.045)) * np.exp(-q / (0.16 + 0.45 * s))
        x += s * 1.1 * band(rng.normal(size=m), hi=500 - 250 * s) * np.exp(-q / (0.10 + 0.40 * s))
    put(dry, np.tanh(x) * np.clip(q / 0.0006, 0, 1) * np.clip((q[-1] - q) / 0.05, 0, 1), t, (0.25 + 0.42 * size) * near ** 0.7, pan)
    # its note
    f, m = hz(line[k]), int(2.8 * SR)
    q = np.arange(m) / SR
    x = sum(np.sin(PI2 * f * h * q) * np.exp(-q * (0.8 + 0.7 * h) / (0.5 + 0.9 * size)) * g
            for h, g in ((1, 1), (2, 0.45), (3.01, 0.22), (4.02, 0.12), (6.05, 0.05)))
    put(soft, x * np.clip(q / 0.003, 0, 1) * np.clip((q[-1] - q) / 0.3, 0, 1), t, 0.13 + 0.05 * size, pan * 0.5)

for n in range(M.COUNT - 1):            # every stone slides down onto the next: a scrape and a soft landing
    t, size = D._dust[2 * n + 1][0], n / 27
    pan, dist = where(n, t)
    m = int((0.18 + 0.5 * size) * SR)
    q = np.arange(m) / SR
    x = band(rng.normal(size=m), 1800 * 2 ** (-3 * size), 6000 * 2 ** (-2.4 * size)) * np.sin(np.pi * q / q[-1]) ** 2
    put(dry, x, max(t - q[-1] * 0.7, 0), 0.10 + 0.10 * size, pan)
    m = int((0.12 + 0.6 * size) * SR)
    q = np.arange(m) / SR
    put(dry, sweep(np.full(m, 420 * 2 ** (-3.4 * size))) * np.exp(-q / (0.02 + 0.10 * size)), t, 0.10 + 0.14 * size, pan)

# ── the air: a slow pad, and wind where the bird slips between two stones ──
pad = np.zeros((2, N))
for i, (a, notes) in enumerate(CHORDS):
    b = CHORDS[i + 1][0] if i + 1 < len(CHORDS) else LAND - 0.25
    on = smooth(a - 0.9 if i else -1, a + 0.9 if i else 0.0) * (1 - smooth(b - 0.9, b + 0.9 if i + 1 < len(CHORDS) else b))
    for j, m in enumerate(notes + (notes[0] - 12,)):
        f = hz(m)
        for ch in (0, 1):
            x = sum(np.sin(PI2 * f * h * (1 + (ch - 0.5) * 0.003) * T + 1.7 * j + ch) / h ** 1.7 for h in (1, 2, 3, 4))
            pad[ch] += 0.026 * x * on * (0.8 + 0.2 * np.sin(PI2 * (0.13 + 0.04 * j) * T + j))
pad *= 0.55 + 0.75 * smooth(4, 28)
for t0, way in ((6.0, -1), (12.45, 1), (19.2, -1), (25.3, 1)):
    w = np.exp(-((T - t0) / 0.55) ** 2)
    air = band(rng.normal(size=N), 250, 1500) * w + 0.5 * band(rng.normal(size=N), 1500, 5000) * w ** 2
    side = np.tanh((T - t0) / 0.35) * way
    pad += 0.20 * air * np.stack([np.sqrt((1 - 0.8 * side) / 2), np.sqrt((1 + 0.8 * side) / 2)])
    pad += 0.10 * sweep(np.full(N, 52.0)) * w

# ── the tower: it groans, holds its breath, and comes down ──
last = hits[-1]
lean = np.interp(T, np.arange(last, LAND, 0.02), [np.degrees(D.poses(t)[-1]) for t in np.arange(last, LAND, 0.02)], left=0, right=0) / 90
wobble = np.cumsum(rng.normal(size=N // 480 + 2))
wobble = np.interp(T, np.arange(len(wobble)) * 0.01, wobble - np.linspace(0, wobble[-1], len(wobble)))
steel = sum(sweep(f * (1 - 0.35 * lean) + 1.2 * wobble) * g for f, g in ((92, 1), (139, 0.6), (233, 0.35), (351, 0.2)))
groan = np.clip(band(rng.normal(size=N), hi=7) * 14, 0, 1.5)
hush = 1 - smooth(LAND - 0.22, LAND - 0.12) * (T < LAND)
dry += 0.24 * steel * groan * smooth(last + 0.2, last + 1.2) * (T < LAND) * hush
rush = band(rng.normal(size=(2, N)), 120, 1400) * lean ** 1.5 * (T < LAND)
dry += 0.60 * rush * hush
pad *= hush
d = np.arange(int(3.5 * SR)) / SR
low = sweep(23 + 80 * np.exp(-d / 0.10)) * (np.exp(-d / 0.8) + 0.3 * np.exp(-d / 1.8))
body = band(rng.normal(size=(2, len(d))), hi=380) * (np.exp(-d / 0.45) + 0.4 * np.exp(-d / 1.4)) * 2.4
crack = band(rng.normal(size=(2, len(d))), 1000) * np.exp(-d / 0.06) * 0.8
boom = np.tanh(1.5 * (1.4 * low + body + crack)) * np.clip(d / 0.001, 0, 1) * np.clip((3.5 - d) / 0.6, 0, 1)
put(dry, boom, LAND, 0.95)
# the pieces: every knock of the rubble is one from the picture, big ones deep, small ones sharp
knocks = sorted(D.HITS, key=lambda k: -k[1] ** 0.4 * k[2])[:170]
top = knocks[0][1] ** 0.4 * knocks[0][2]
for t0, volume, speed, i in knocks:
    size = np.clip((volume ** (1 / 3) - 0.012) / 0.06, 0, 1)
    m = int((0.25 + 0.75 * size) * SR)
    q = np.arange(m) / SR
    f0 = 520 * 2 ** (-2.6 * size) * rng.uniform(0.8, 1.25)
    x = band(rng.normal(size=m), hi=2600 * 2 ** (-2.2 * size)) * np.exp(-q / (0.03 + 0.10 * size)) * 1.6
    x += sum(np.sin(PI2 * f0 * a * q + a) * np.exp(-q * a / (0.05 + 0.09 * size)) / a for a in (1, 1.63, 2.71))
    x += size * sweep(38 + 50 * np.exp(-q / 0.04)) * np.exp(-q / 0.22)
    put(dry, np.tanh(x) * np.clip(q / 0.001, 0, 1) * np.clip((q[-1] - q) / 0.05, 0, 1), LAND + t0,
        0.05 + 0.40 * (volume ** 0.4 * speed / top) ** 0.7, rng.uniform(-0.6, 0.6))
grit = np.exp(-np.maximum(T - LAND, 0) / 0.75) * (T > LAND)          # crumbling underneath
crumbs = band(rng.normal(size=(2, N)) * (rng.random((2, N)) < 0.004) * 9, 500, 5000)
dry += 0.55 * crumbs * grit + 0.16 * band(rng.normal(size=(2, N)), 60, 420) * grit
for b in LAND + 0.05 + 1.5 * rng.random(420) ** 1.7:         # windows
    q = np.arange(int(0.25 * SR)) / SR
    f = rng.uniform(2200, 6500)
    put(dry, np.sin(PI2 * f * q) * np.exp(-q / 0.03), b, 0.020, rng.uniform(-0.9, 0.9))

# ── the dust flies back to the first stone: everything is drawn upwards ──
back = smooth(D.MELT, END - 0.45) ** 2 * (1 - smooth(END - 0.45, END - 0.25))
dry += band(rng.normal(size=(2, N)), 700, 6000) * back * 0.17
dry += 0.12 * sweep(110 * 2 ** (3.6 * smooth(D.MELT, END - 0.4) ** 1.5)) * back
for b in D.MELT + 0.3 + 1.75 * rng.random(120) ** 0.6:      # grains finding their place
    q = np.arange(int(0.3 * SR)) / SR
    f = hz(rng.choice([74, 77, 81, 86, 89, 93, 98]))
    put(soft, np.sin(PI2 * f * q) * np.exp(-q / 0.07), b, 0.030, rng.uniform(-0.8, 0.8))
for t0, g in ((END - 0.30, 0.30), (0.06, 0.22)):            # the small stone stands; then it is touched
    q = np.arange(int(0.25 * SR)) / SR
    x = sum(np.sin(PI2 * 2700 * a * q) * np.exp(-q * a ** 0.6 / 0.018) / a for a in (1, 2.32, 3.9))
    put(dry, x * np.clip(q / 0.0006, 0, 1), t0, g, -0.35)

# ── space ──
r = np.arange(int(2.4 * SR)) / SR
room = band(rng.normal(size=(2, len(r))), 200, 5500) * np.exp(-r / 0.60)
room /= np.sqrt((room ** 2).sum(1, keepdims=True))
send = 0.5 * dry + 1.2 * soft + 0.3 * pad
wet = np.stack([fftconvolve(send[c], room[c])[:N] for c in (0, 1)])
mix = dry + soft + pad + 0.30 * wet * (1 - 0.8 * (1 - hush))
mix *= 1 - smooth(END - 0.25, END - 0.02) * 0.9
mix = np.tanh(mix * 1.25)
mix *= 0.93 / np.abs(mix).max()
# keep the true peaks (between the samples too) low enough for phones and for AAC
mix = sosfilt(butter(4, 17_000, "low", fs=SR, output="sos"), mix)
peak = np.abs(resample_poly(mix, 4, 1, axis=1)).max(0)[:4 * N].reshape(-1, 4).max(1)
gain = np.minimum(1, 0.74 / np.maximum(peak, 1e-6))
mix *= gaussian_filter1d(minimum_filter1d(gain, 481), 80)
mix[:, :200] *= np.linspace(0, 1, 200)
mix[:, -200:] *= np.linspace(1, 0, 200)

tmp = OUT / "domino_music_yeni.wav"
with wave.open(str(tmp), "wb") as w:
    w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype("<i2").tobytes())
os.replace(tmp, OUT / "domino_music.wav")
(OUT / "domino_beats.json").write_text(json.dumps({"vuruslar": [round(t, 4) for t in hits] + [LAND], "land": LAND}))
print("notes", line)
for a in range(0, 36, 2):
    part = mix[:, a * SR:(a + 2) * SR]
    print(a, round(float(np.sqrt((part ** 2).mean())), 3), round(float(np.abs(part).max()), 2), end=" | ")
