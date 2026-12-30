"""The sound of one lap around the Sun, all synthesised (no recordings).

Twelve bells, one for every month the Earth passes; a clock that slows down with it;
then the orbit catches fire. Every firework is heard where it is seen.

    python newyear_music.py  ->  cikti/newyear_music.wav, cikti/newyear_beats.json
"""
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from newyear import END, LAP, MIDNIGHT, W, WHEN, bursts, camera, place, see

SR = 48_000
N = int(SR * END)
T = np.arange(N) / SR
OUT = Path(__file__).parent / "cikti"
rng = np.random.default_rng(5)
A, Z = 0.004, MIDNIGHT


def band(x, lo=None, hi=None):
    if lo and hi:
        return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
    return sosfilt(butter(2, lo or hi, "high" if lo else "low", fs=SR, output="sos"), x)


def smooth(a, b, t=T):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def sweep(f):
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def put(buf, x, t, g=1.0, pan=0.5):
    """Add a sound at time t; a mono one is placed between left (0) and right (1)."""
    i = int(t * SR)
    if x.ndim == 1:
        x = np.stack([x * np.cos(pan * np.pi / 2), x * np.sin(pan * np.pi / 2)]) * 1.2
    n = min(x.shape[-1], N - i)
    if n > 0:
        buf[:, i:i + n] += g * x[..., :n]


def bell(f, long=2.6, bright=1.0):
    q = np.arange(int(long * SR)) / SR
    x = sum(g * np.sin(2 * np.pi * f * h * q + h) * np.exp(-q * d / long * 3)
            for h, g, d in ((1, 1, 1.4), (2.0, 0.5, 2.2), (3.01, 0.32 * bright, 3.4), (4.17, 0.2 * bright, 5), (6.3, 0.1 * bright, 8)))
    return x * np.clip(q / A, 0, 1) * np.clip((long - q) / 0.3, 0, 1)


def earth_pan(t):
    x, _, _ = see(place("earth", np.float64(LAP(t))), camera(t))
    return float(np.clip(0.5 + 0.42 * (x - W / 2) / (W / 2), 0.08, 0.92))


dry, air = np.zeros((2, N)), np.zeros((2, N))   # air goes to the big room
hush = 1 - smooth(Z - 0.24, Z - 0.16) * (T < Z)
before, after = (T < Z) * hush, T >= Z

# the first picture: a deep swell and a bright chord, at once
q = np.arange(int(3 * SR)) / SR
put(dry, sweep(36.7 + 40 * np.exp(-q / 0.05)) * np.exp(-q / 0.8) * np.clip(q / 0.003, 0, 1), 0.02, 0.75)
for i, f in enumerate((293.66, 440.0, 587.33, 880.0)):
    put(air, bell(f, 3.0, 0.7), 0.02 + 0.03 * i, 0.17, 0.25 + 0.17 * i)

# space: a wide, slow chord that climbs while the year runs out (D, G, B minor, A)
chords = [(0.0, (73.42, 146.83, 220.0, 293.66, 369.99)), (2.6, (98.0, 146.83, 196.0, 293.66, 392.0)),
          (4.4, (61.74, 123.47, 185.0, 293.66, 369.99)), (5.8, (55.0, 110.0, 164.81, 277.18, 329.63)),
          (Z, (73.42, 146.83, 220.0, 293.66, 440.0, 587.33)), (Z + 2.4, (98.0, 146.83, 246.94, 293.66, 493.88, 587.33)),
          (Z + 4.2, (110.0, 164.81, 220.0, 329.63, 554.37)), (Z + 5.75, (73.42, 146.83, 220.0, 369.99, 587.33, 880.0)), (END + 1, ())]
for (a, notes), (b, _) in zip(chords, chords[1:]):
    env = smooth(a - (0.25 if a not in (0.0, Z) else 0.0), a + (0.35 if a != Z else 0.05)) * (1 - smooth(b - 0.25, b + 0.15))
    if a < Z:
        env = env * before * (0.55 + 0.45 * smooth(1, Z))
    else:
        env = env * after * 1.5
    for i, f in enumerate(notes):
        for ch in (0, 1):
            x = sum(np.sin(2 * np.pi * f * h * (1 + (ch - 0.5) * 0.003 + 0.0012 * k) * T + i * 1.7 + ch + k) / h ** (1.5 if a >= Z else 1.9)
                    for h in (1, 2, 3, 4, 5) for k in (-1, 1))
            air[ch] += 0.017 * x * env * (0.85 + 0.15 * np.sin(2 * np.pi * 0.4 * T + i))

# twelve months, twelve bells, each one higher than the last
scale = [293.66, 329.63, 369.99, 440.0, 493.88, 587.33, 659.26, 739.99, 880.0, 987.77, 1108.73, 1174.66]
months = [float(WHEN(m / 12)) for m in range(1, 13)]
for t, f in list(zip(months, scale))[:-1]:
    put(air, bell(f, 2.0), t, 0.24, earth_pan(t))

# the clock follows the Earth: hurried in the middle of the lap, slow at the end
ticks = [float(WHEN(k / 48)) for k in range(1, 47)] + [Z - 0.66]
for k, t in enumerate(ticks):
    n = int(0.05 * SR)
    e = np.exp(-np.arange(n) / SR / 0.006)
    x = band(rng.normal(size=n), 1800 if k % 2 else 2600, 7000) * e
    put(dry, x, t, 0.16 if t < 5.5 else 0.30, earth_pan(t))
# the last heartbeats
beat = np.arange(int(0.7 * SR)) / SR
kick = sweep(40 + 80 * np.exp(-beat / 0.03)) * np.exp(-beat / 0.15) * np.clip(beat / 0.002, 0, 1)
beats = [5.0, 5.45, 5.9, 6.35, 6.75]
for k, t in enumerate(beats):
    put(dry, kick, t, 0.45 + 0.09 * k)

# sparks pouring onto the orbit: fine sand that moves with the Earth
pans = np.interp(T, np.linspace(0, Z, 60), [earth_pan(t) for t in np.linspace(0, Z, 60)])
rate = np.gradient(LAP(np.clip(T, 0, Z)), 1 / SR)
sand = band(rng.normal(size=N), 3500, 11000) * (rng.random(N) < 0.06) * 3 + band(rng.normal(size=N), 1200, 5000) * 0.30
sand *= rate / rate.max() * before * 0.20
dry += np.stack([sand * np.cos(pans * np.pi / 2), sand * np.sin(pans * np.pi / 2)])
# the pull towards midnight
rise = band(rng.normal(size=(2, N)), 500, 5000) * smooth(4.6, Z) ** 3 * before * 0.20
dry += rise + 0.09 * sweep(146.83 * 2 ** (2 * smooth(4.8, Z) ** 2)) * smooth(5.0, Z) ** 2 * before

# midnight: the lap closes
d = np.arange(int(5 * SR)) / SR
boom = sweep(30 + 95 * np.exp(-d / 0.07)) * (np.exp(-d / 0.6) + 0.3 * np.exp(-d / 1.8)) * 1.4
boom = boom + band(rng.normal(size=(2, len(d))), hi=500) * np.exp(-d / 0.35) * 2.2
boom = boom + band(rng.normal(size=(2, len(d))), 1500) * np.exp(-d / 0.06) * 0.9
boom = np.tanh(1.4 * boom) * np.clip(d / 0.001, 0, 1) * np.clip((5 - d) / 0.5, 0, 1)
put(dry, boom, Z, 0.85)
put(air, boom, Z, 0.25)
# fire runs along the orbit, away from us on both sides, and the sparks go up
fire = band(rng.normal(size=(2, N)), 900, 9000) * (0.3 + 2.5 * (rng.random((2, N)) < 0.02))
dry += fire * smooth(Z, Z + 0.25) * np.exp(-np.clip(T - Z - 0.5, 0, 99) / 0.7) * after * 0.17
up = np.clip((T - Z - 0.1) / 1.4, 0, 1)
air += 0.10 * sweep(300 * 2 ** (2.0 * up)) * np.sin(np.pi * up) ** 1.5 * after
for k, f in enumerate((587.33, 739.99, 880.0, 1174.66, 1479.98, 1760.0)):       # 2027 lights up
    put(air, bell(f, 3.0), Z + 0.95 + 0.085 * k, 0.24, 0.15 + 0.14 * k)
put(dry, boom, Z + 1.45, 0.35)

# the feast: a pulse, a tune of bells, and every firework in its own place
beats += [round(Z + 0.6 * k, 4) for k in range(3, 13) if Z + 0.6 * k < END - 0.4]
for t in beats[5:]:
    put(dry, kick, t, 0.50)
tune = [1174.66, 880.0, 1479.98, 880.0, 1174.66, 1760.0, 1479.98, 1174.66] * 3
for k in range(20):
    t = Z + 2.4 + 0.3 * k
    if t < END - 1.4:
        put(air, bell(tune[k], 1.4, 0.6), t, 0.10, 0.3 + 0.4 * (k % 2))
events = bursts()
for t, x, y, size, *_ in events:
    pan, big = float(np.clip(x / W, 0.05, 0.95)), size / 340
    n = np.arange(int(1.9 * SR)) / SR
    thump = sweep(48 + 90 * np.exp(-n / 0.03)) * np.exp(-n / 0.16) + band(rng.normal(size=len(n)), 90, 1400) * np.exp(-n / 0.10) * 1.3
    put(dry, thump * np.clip(n / 0.001, 0, 1), t, 0.30 * big, pan)
    put(air, thump, t, 0.16 * big, pan)
    crackle = band(rng.normal(size=len(n)) * (rng.random(len(n)) < 0.0035), 2000, 12000) * 9
    put(dry, crackle * smooth(0.45, 0.9, n) * (1 - smooth(1.2, 1.9, n)), t, 0.20 * big, pan)
put(dry, boom, events[-6][0], 0.45)

r = np.arange(int(3.0 * SR)) / SR                    # a very large room
room = band(rng.normal(size=(2, len(r))), 160, 6500) * np.exp(-r / 0.75) * np.clip(r / 0.02, 0, 1)
room /= np.sqrt((room ** 2).sum(1, keepdims=True))
wet = np.stack([fftconvolve(air[c] + 0.15 * dry[c], room[c])[:N] for c in (0, 1)])
mix = dry + 0.75 * air + 0.55 * wet * (1 - 0.7 * (1 - hush))
mix = band(np.tanh(mix * 1.1), hi=15_000)
mix *= 0.80 / np.abs(mix).max()         # room for the peaks between samples
mix[:, :96] *= np.linspace(0, 1, 96)
mix *= 1 - smooth(END - 0.7, END - 0.01)
OUT.mkdir(exist_ok=True)
with wave.open(str(OUT / "newyear_music.wav"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype("<i2").tobytes())
json.dump({"vuruslar": beats, "months": months, "midnight": Z, "bursts": [round(e[0], 3) for e in events]},
          open(OUT / "newyear_beats.json", "w"))
print(f"{N / SR:.2f} s, peak {np.abs(mix).max():.2f}")
for a in range(15):
    s = mix[:, a * SR:(a + 1) * SR]
    print(a, round(float(20 * np.log10(np.sqrt((s ** 2).mean()) + 1e-9)), 1), end="  ")
