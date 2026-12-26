"""The sound of two worlds meeting, all synthesised (no recordings).

    python two_earths_music.py  ->  cikti/two_earths_music.wav, cikti/two_earths_beats.json
"""
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR, END, HIT = 48_000, 16.5, 7.3
BACK, AGAIN = 1.5, 2.7                  # time runs backwards between these
N = int(SR * END)
T = np.arange(N) / SR
OUT = Path(__file__).parent / "cikti"
rng = np.random.default_rng(3)


def band(x, lo=None, hi=None):
    if lo and hi:
        return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
    return sosfilt(butter(2, lo or hi, "high" if lo else "low", fs=SR, output="sos"), x)


def smooth(a, b, t=T):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def sweep(f):
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def put(buf, x, t, g=1.0):
    i = int(t * SR)
    n = min(x.shape[-1], N - i)
    buf[:, i:i + n] += g * x[..., :n]


mix = np.zeros((2, N))
hush = 1 - smooth(HIT - 0.30, HIT - 0.22) * (T < HIT)      # a held breath before the hit
# two low voices, one for each world, that slide into the same note
near = smooth(AGAIN, HIT) * (T > AGAIN)
for ch, (f0, pan) in enumerate(((43.0, 0.75), (57.5, 0.75))):
    f = f0 + (49.0 - f0) * near ** 2 + 3 * smooth(5, HIT)
    x = sum(sweep(f * h * (1 + 0.0015 * np.sin(h + T * 0.7))) / h ** 1.25 for h in range(1, 9))
    x *= (0.10 + 0.12 * near) * (T < HIT) * smooth(AGAIN - 0.2, AGAIN + 0.3)
    mix[ch] += x * pan * hush
    mix[1 - ch] += x * (1 - pan) * hush
# a heartbeat that hurries
beats, t = [], AGAIN + 0.1
while t < HIT - 0.35:
    beats.append(round(t, 4))
    t += float(np.interp(t, [2.7, 5, 7.0], [0.85, 0.62, 0.26]))
tk = np.arange(int(0.6 * SR)) / SR
kick = sweep(42 + 75 * np.exp(-tk / 0.03)) * np.exp(-tk / 0.13) * np.clip(tk / 0.002, 0, 1)
for b in beats:
    put(mix, np.stack([kick, kick]), b, 0.32 + 0.28 * b / HIT)
# crust tearing: short crackles, more and more of them
for b in np.sort(4.9 + 2.1 * rng.random(150) ** 0.55):
    n = int(rng.uniform(0.01, 0.07) * SR)
    x = band(rng.normal(size=n) * np.exp(-np.arange(n) / (n / 5)), rng.uniform(300, 2200))
    p = rng.random()
    put(mix, np.stack([x * p, x * (1 - p)]), b, 0.10 * (b - 4.4) / 2.6)
# rising air
rise = band(rng.normal(size=(2, N)), 400, 3500) * smooth(3.6, HIT) ** 3 * (T < HIT) * 0.16
mix += rise * hush
mix += 0.10 * sweep(120 * 2 ** (2.2 * smooth(4, HIT) ** 2)) * smooth(4.8, HIT) ** 2 * (T < HIT) * hush
# the impact
d = np.arange(int(8 * SR)) / SR
low = sweep(24 + 85 * np.exp(-d / 0.09)) * (np.exp(-d / 0.9) + 0.35 * np.exp(-d / 2.4))
body = band(rng.normal(size=(2, len(d))), hi=420) * (np.exp(-d / 0.5) + 0.35 * np.exp(-d / 2.2)) * 2.4
crack = band(rng.normal(size=(2, len(d))), 1200) * np.exp(-d / 0.05) * 0.8
boom = np.tanh(1.5 * (low * 1.4 + body + crack)) * np.clip(d / 0.001, 0, 1) * np.clip((8 - d) / 0.5, 0, 1)
put(mix, boom, HIT, 0.85)
# the opening: the same blast, already under way, then sucked back
first = boom[:, : int(BACK * SR)] * np.linspace(1, 0.55, int(BACK * SR))
roar = band(rng.normal(size=(2, int(BACK * SR))), 60, 900) * 0.30
put(mix, first + roar, 0, 0.80)
back = np.arange(int((AGAIN - BACK) * SR)) / SR
rev = boom[:, : len(back)][:, ::-1] * 0.65
rev = rev + band(rng.normal(size=(2, len(back))), 500, 5000) * (back / back[-1]) ** 2 * 0.35
rev = rev + sweep(900 * 2 ** (-3.2 * back / back[-1])) * 0.16
put(mix, rev * np.clip(back / 0.02, 0, 1) * np.clip((back[-1] - back) / 0.015, 0, 1), BACK, 0.75)
for b, g in ((7.85, 0.30), (8.6, 0.26), (9.75, 0.55), (10.6, 0.22)):      # aftershocks
    put(mix, band(boom, hi=260), b, g)
# falling glowing dust
for b in 7.7 + 4.5 * rng.random(170) ** 1.4:
    q = np.arange(int(0.5 * SR)) / SR
    x = np.sin(2 * np.pi * rng.choice([784, 988, 1175, 1568, 1976, 2349]) * q) * np.exp(-q / 0.12)
    p = rng.random()
    put(mix, np.stack([x * p, x * (1 - p)]), b, 0.022)
# the disc, and new worlds: a wide warm chord that opens, then sinks into the first note
for i, f in enumerate((49.0, 73.4, 98.0, 146.8, 196.0, 246.9, 293.7, 392.0)):
    on = smooth(10.8 + 0.2 * i, 13.2 + 0.2 * i) * (1 - smooth(15.5, 16.45))
    for ch in (0, 1):
        x = sum(np.sin(2 * np.pi * f * h * (1 + (ch - 0.5) * 0.0024) * T + i + ch) / h ** 1.8 for h in (1, 2, 3))
        mix[ch] += 0.075 * x * on * (0.85 + 0.15 * np.sin(2 * np.pi * 0.31 * T + i))
swirl = band(rng.normal(size=(2, N)), 500, 2600) * smooth(11.5, 14.4) * (1 - smooth(14.6, 15.9)) * 0.05
mix += swirl * (0.6 + 0.4 * np.stack([np.sin(2 * np.pi * 0.7 * T), np.cos(2 * np.pi * 0.7 * T)]))
for b, f in ((14.9, 392.0), (15.4, 587.3)):                 # each world closes with a bell
    q = np.arange(int(2 * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * h * q) * np.exp(-q * h / 0.7) / h for h in (1, 2.01, 3.02))
    put(mix, np.stack([x, x]) * np.clip((2 - q) / 0.3, 0, 1), b, 0.10)
# space around it all
r = np.arange(int(2.2 * SR)) / SR
room = band(rng.normal(size=(2, len(r))), 180, 5000) * np.exp(-r / 0.55)
room /= np.sqrt((room ** 2).sum(1, keepdims=True))
wet = np.stack([fftconvolve(mix[c], room[c])[:N] for c in (0, 1)])
mix = mix + 0.28 * wet * (1 - 0.8 * (1 - hush))
low2 = smooth(15.5, 16.5) ** 2 * (0.30 * sweep(40 + 90 * smooth(15.5, 16.5) ** 2) + 0.10 * band(rng.normal(size=N), 600, 6000))   # falling again
mix += low2
mix = np.tanh(mix * 1.15)
mix *= 0.93 / np.abs(mix).max()
mix[:, :240] *= np.linspace(0, 1, 240)
mix[:, -200:] *= np.linspace(1, 0, 200)
OUT.mkdir(exist_ok=True)
with wave.open(str(OUT / "two_earths_music.wav"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype("<i2").tobytes())
later = [HIT] + [round(HIT + 0.75 * k, 3) for k in range(1, 13)]
(OUT / "two_earths_beats.json").write_text(json.dumps({"vuruslar": beats + later, "impact": HIT}))
for a in range(0, 16, 2):
    print(a, round(float(np.sqrt((mix[:, a * SR:(a + 2) * SR] ** 2).mean())), 3), end=" | ")
