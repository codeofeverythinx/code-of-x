"""The sound of the last night of the year, all synthesised (no recordings, no AI voices).

Space hums, the air roars while we fall, the city wakes up under us, ten thousand people
shout the last seconds (a choir of simple waves, no words), and every firework is heard where it is seen.

    python newyear_music.py  ->  cikti/newyear_music.wav, cikti/newyear_beats.json
"""
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from newyear import CLOUDS, END, LAND, MIDNIGHT, bursts, space, space_camera
from newyear_space import W, place, see

SR = 48_000
N = int(SR * END)
T = np.arange(N) / SR
OUT = Path(__file__).parent / "cikti"
rng = np.random.default_rng(5)
Z = MIDNIGHT


def band(x, lo=None, hi=None):
    if lo and hi:
        return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
    return sosfilt(butter(2, lo or hi, "high" if lo else "low", fs=SR, output="sos"), x)


def smooth(a, b, t=T):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def hill(m, w):
    return np.exp(-((T - m) / w) ** 2)


def sweep(f):
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def put(buf, x, t, g=1.0, pan=0.5):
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
    return x * np.clip(q / 0.004, 0, 1) * np.clip((long - q) / 0.3, 0, 1)


def tower(f, long=4.5):                 # a heavy bell of bronze
    q = np.arange(int(long * SR)) / SR
    x = sum(g * np.sin(2 * np.pi * f * h * q + 2 * h) * np.exp(-q / d) for h, g, d in
            ((0.5, 0.7, 2.6), (1, 1, 1.7), (1.19, 0.7, 1.3), (1.5, 0.45, 1.0), (2, 0.8, 0.9), (2.51, 0.35, 0.5), (3.01, 0.3, 0.4), (4.1, 0.2, 0.25)))
    return x * np.clip(q / 0.002, 0, 1) * np.clip((long - q) / 0.5, 0, 1)


def voices(n, long, pitch, vowel, seed):
    """A crowd without words: n throats, each one a buzz of its own pitch, shaped into an open vowel."""
    r = np.random.default_rng(seed)
    q = np.arange(int(long * SR)) / SR
    out = np.zeros((2, len(q)))
    for _ in range(n):
        f = pitch * 2 ** (r.normal(0, 0.45))
        a, w = r.uniform(0, 0.10), r.uniform(4, 7)
        g = f * (1 + 0.10 * np.exp(-q / 0.12) - 0.10 * q / long + 0.018 * np.sin(2 * np.pi * w * q + r.uniform(0, 6)) +
                 0.01 * np.interp(q, np.linspace(0, long, 12), r.normal(size=12)))
        ph = np.cumsum(g) / SR + r.random()
        x = 2 * (ph % 1) - 1
        e = np.clip((q - a) / 0.05, 0, 1)
        p = r.uniform(0.05, 0.95)
        out += np.stack([x * e * np.cos(p * np.pi / 2), x * e * np.sin(p * np.pi / 2)]) * r.uniform(0.4, 1)
    out += rng.normal(size=out.shape) * 0.5 * np.sqrt(n)
    y = sum(g * band(out, c * 0.82, c * 1.2) for c, g in vowel)
    return y / np.abs(y).max()


AH = ((760, 1.0), (1250, 0.7), (2600, 0.28), (3500, 0.12))
OH = ((520, 1.0), (980, 0.6), (2500, 0.18))
dry, air = np.zeros((2, N)), np.zeros((2, N))
before, after = T < Z, T >= Z
earth = lambda t: float(np.clip(0.5 + 0.42 * (see(place("earth", np.float64(space.LAP(t))), space_camera(t))[0] - W / 2) / (W / 2), 0.08, 0.92))

# the first picture: a deep swell and a bright chord
q = np.arange(int(3 * SR)) / SR
put(dry, sweep(36.7 + 40 * np.exp(-q / 0.05)) * np.exp(-q / 0.8) * np.clip(q / 0.003, 0, 1), 0.02, 0.75)
for i, f in enumerate((293.66, 440.0, 587.33, 880.0)):
    put(air, bell(f, 3.0, 0.7), 0.02 + 0.03 * i, 0.17, 0.25 + 0.17 * i)

# slow chords (D, G, B minor, A), wide open after midnight
chords = [(0.0, (73.42, 146.83, 220.0, 293.66, 369.99)), (2.4, (98.0, 146.83, 196.0, 293.66, 392.0)),
          (4.4, (61.74, 123.47, 185.0, 293.66, 369.99)), (6.6, (55.0, 110.0, 164.81, 277.18, 329.63)), (8.6, (61.74, 123.47, 185.0, 293.66, 369.99)),
          (9.6, (98.0, 146.83, 196.0, 293.66, 392.0)), (10.6, (55.0, 110.0, 164.81, 277.18, 329.63, 554.37)),
          (Z, (73.42, 146.83, 220.0, 293.66, 440.0, 587.33)), (Z + 2.0, (98.0, 146.83, 246.94, 293.66, 493.88, 587.33)),
          (Z + 4.0, (110.0, 164.81, 220.0, 329.63, 554.37)), (Z + 5.6, (73.42, 146.83, 220.0, 369.99, 587.33, 880.0)), (END + 1, ())]
for (a, notes), (b, _) in zip(chords, chords[1:]):
    env = smooth(a - (0.0 if a in (0.0, Z) else 0.2), a + (0.05 if a == Z else 0.3)) * (1 - smooth(b - 0.2, b + 0.12))
    env = env * (before * (0.55 + 0.45 * smooth(6, Z)) if a < Z else after * 1.5)
    for i, f in enumerate(notes):
        for ch in (0, 1):
            x = sum(np.sin(2 * np.pi * f * h * (1 + (ch - 0.5) * 0.003 + 0.0012 * k) * T + i * 1.7 + ch + k) / h ** (1.5 if a >= Z else 1.9)
                    for h in (1, 2, 3, 4, 5) for k in (-1, 1))
            air[ch] += 0.017 * x * env * (0.85 + 0.15 * np.sin(2 * np.pi * 0.4 * T + i))

# the months pass, each bell higher than the last; the clock slows down with the Earth
scale = [293.66, 329.63, 369.99, 440.0, 493.88, 587.33, 659.26, 739.99, 880.0, 987.77, 1108.73]
months = [float(space.WHEN(m / 12)) for m in range(1, 12)]
for t, f in zip(months, scale):
    put(air, bell(f, 2.0), t, 0.24, earth(t))
for k in range(1, 46):
    t = float(space.WHEN(k / 48))
    e = np.exp(-np.arange(int(0.05 * SR)) / SR / 0.006)
    put(dry, band(rng.normal(size=len(e)), 1800 if k % 2 else 2600, 7000) * e, t, 0.15, earth(t))
rate = np.gradient(space.LAP(np.clip(T, 0, Z)), 1 / SR)
sand = band(rng.normal(size=N), 3500, 11000) * (rng.random(N) < 0.06) * 3 + band(rng.normal(size=N), 1200, 5000) * 0.30
dry += sand * rate / rate.max() * before * 0.15

# the fall: hot air, then the hush of the clouds, then wind that dies away in the square
push = np.exp(-((np.clip(T, 0, 7.7) - 7.7) / 0.55) ** 2) * (1 - smooth(7.7, 8.25)) + 0.42 * smooth(8.0, 8.5) * (1 - smooth(9.3, LAND + 0.1))
roar = band(rng.normal(size=(2, N)), 60, 700) * 1.6 + band(rng.normal(size=(2, N)), 700, 5000) * 0.55
dry += roar * push * (0.85 + 0.15 * np.sin(2 * np.pi * 7 * T)) * 0.42
dry += 0.20 * sweep(70 * 2 ** (2.2 * smooth(6.3, 7.8))) * smooth(6.3, 7.6) * (1 - smooth(7.7, 8.0))
air += band(rng.normal(size=(2, N)), 2500, 9000) * hill(CLOUDS, 0.35) * 0.16
swoop = smooth(9.2, 9.75) * (1 - smooth(9.75, 10.15))
dry += band(rng.normal(size=(2, N)), 300, 3500) * swoop * 0.35

# the city: a far hum that becomes ten thousand people
hum = band(rng.normal(size=(2, N)), 90, 420) * smooth(8.0, 9.6) * 0.10
murmur = voices(36, END, 190, OH, 3)[:, :N] * (0.75 + 0.25 * band(rng.normal(size=N), hi=3) / 0.02 * 0.1)
near_ = smooth(8.8, 10.1)
air += hum + murmur * near_ * (0.13 * before + 0.10 * after)

# five, four, three, two, one: a stroke, a heartbeat, and the shout, louder as we come down
beat = np.arange(int(0.7 * SR)) / SR
kick = sweep(40 + 80 * np.exp(-beat / 0.03)) * np.exp(-beat / 0.15) * np.clip(beat / 0.002, 0, 1)
beats = [Z - k for k in (5, 4, 3, 2, 1)]
for k, t in enumerate(beats):
    put(dry, kick, t, 0.62 + 0.06 * k)
    put(air, tower(293.66, 1.6), t, 0.10 + 0.03 * k)
    put(dry, bell(880.0 if k < 4 else 1174.66, 0.9), t, 0.13)
    loud = (0.0, 0.05, 0.16, 0.42, 0.55)[k]
    if loud:
        y = voices(46, 0.72, 235 + 9 * k, AH if k % 2 else OH, 20 + k)
        n = np.arange(y.shape[1]) / SR
        y = y * np.clip(n / 0.03, 0, 1) * np.exp(-np.maximum(n - 0.22, 0) / 0.11)
        put(dry, y, t + 0.02, loud * 0.75)
        put(air, y, t + 0.02, loud * 0.5)
dry += band(rng.normal(size=(2, N)), 500, 5000) * smooth(10.2, Z) ** 3 * before * 0.13

# midnight
d = np.arange(int(5 * SR)) / SR
boom = sweep(30 + 95 * np.exp(-d / 0.07)) * (np.exp(-d / 0.6) + 0.3 * np.exp(-d / 1.8)) * 1.4
boom = boom + band(rng.normal(size=(2, len(d))), hi=500) * np.exp(-d / 0.35) * 2.2 + band(rng.normal(size=(2, len(d))), 1500) * np.exp(-d / 0.06) * 0.9
boom = np.tanh(1.4 * boom) * np.clip(d / 0.001, 0, 1) * np.clip((5 - d) / 0.5, 0, 1)
put(dry, boom, Z, 0.80)
put(air, boom, Z, 0.25)
cheer = voices(90, END - Z, 300, AH, 40)
n = np.arange(cheer.shape[1]) / SR
wave_ = 0.62 + 0.38 * np.exp(-n / 1.6) + 0.10 * np.sin(2 * np.pi * n / 1.7)
put(dry, cheer * np.clip(n / 0.10, 0, 1) * wave_, Z + 0.02, 0.40)
put(air, cheer * np.clip(n / 0.10, 0, 1) * wave_, Z + 0.02, 0.30)
for k in range(26):                     # whistles here and there
    t = Z + 0.3 + rng.uniform(0, END - Z - 1.4)
    m = np.arange(int(rng.uniform(0.25, 0.55) * SR)) / SR
    L = m[-1]
    f = rng.uniform(1700, 2600) * (1 + 0.28 * np.sin(np.pi * m / L) * rng.choice([-1, 1]))
    put(air, sweep(f) * np.sin(np.pi * m / L) ** 0.6, t, rng.uniform(0.02, 0.05), rng.uniform(0.05, 0.95))
for k in range(5):                      # the tower strikes over the feast
    put(air, tower(293.66), Z + 1.4 * k, 0.20)
for k, f in enumerate((587.33, 739.99, 880.0, 1174.66, 1479.98, 1760.0)):
    put(air, bell(f, 3.0), Z + 0.55 + 0.075 * k, 0.24, 0.15 + 0.14 * k)
pulse = [round(Z + 0.7 * k, 4) for k in range(2, 11) if Z + 0.7 * k < END - 0.4]
for t in pulse:
    put(dry, kick, t, 0.50)
tune = [1174.66, 880.0, 1479.98, 880.0, 1174.66, 1760.0, 1479.98, 1174.66] * 3
for k in range(20):
    t = Z + 1.4 + 0.35 * k
    if t < END - 1.2:
        put(air, bell(tune[k], 1.4, 0.6), t, 0.10, 0.3 + 0.4 * (k % 2))
events = bursts()
for t, x, y, size, *_ in events:
    pan, big = float(np.clip(x / W, 0.05, 0.95)), size / 340
    n = np.arange(int(1.9 * SR)) / SR
    thump = sweep(48 + 90 * np.exp(-n / 0.03)) * np.exp(-n / 0.16) + band(rng.normal(size=len(n)), 90, 1400) * np.exp(-n / 0.10) * 1.3
    put(dry, thump * np.clip(n / 0.001, 0, 1), t, 0.24 * big, pan)
    put(air, thump, t, 0.14 * big, pan)
    crackle = band(rng.normal(size=len(n)) * (rng.random(len(n)) < 0.0035), 2000, 12000) * 9
    put(dry, crackle * smooth(0.45, 0.9, n) * (1 - smooth(1.2, 1.9, n)), t, 0.18 * big, pan)
put(dry, boom, events[-6][0], 0.42)

r = np.arange(int(3.0 * SR)) / SR
room = band(rng.normal(size=(2, len(r))), 160, 6500) * np.exp(-r / 0.7) * np.clip(r / 0.02, 0, 1)
room /= np.sqrt((room ** 2).sum(1, keepdims=True))
wet = np.stack([fftconvolve(air[c] + 0.15 * dry[c], room[c])[:N] for c in (0, 1)])
mix = dry + 0.75 * air + 0.50 * wet
mix = band(np.tanh(mix * 1.1), hi=15_000)
mix *= 0.68 / np.abs(mix).max()
mix[:, :96] *= np.linspace(0, 1, 96)
mix *= 1 - smooth(END - 0.7, END - 0.01)
OUT.mkdir(exist_ok=True)
with wave.open(str(OUT / "newyear_music.wav"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype("<i2").tobytes())
json.dump({"vuruslar": beats + pulse, "months": months, "midnight": Z, "bursts": [round(e[0], 3) for e in events]},
          open(OUT / "newyear_beats.json", "w"))
print(f"{N / SR:.2f} s, peak {np.abs(mix).max():.2f}")
for a in range(int(END)):
    s = mix[:, a * SR:(a + 1) * SR]
    print(a, round(float(20 * np.log10(np.sqrt((s ** 2).mean()) + 1e-9)), 1), end="  ")
