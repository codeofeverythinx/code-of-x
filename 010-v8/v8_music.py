"""The sound of the V8, made from its own explosions (no recordings).

Every plug that fires is one pressure pulse in one of two exhaust pipes. Slow,
they are single bangs; fast, they melt together into the note of the engine.

    python v8_music.py  ->  cikti/v8_music.wav, cikti/v8_beats.json
"""

import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

import v8_time as C
from v8_model import ORDER

SR = 48_000
N = int(C.END * SR)
T = np.arange(N) / SR
OUT = Path(__file__).parent / "cikti"
rng = np.random.default_rng(10)


def band(x, lo=None, hi=None, order=2):
    if lo and hi:
        return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)
    return sosfilt(butter(order, lo or hi, "high" if lo else "low", fs=SR, output="sos"), x)


def smooth(a, b, t=T):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def noise(n=N):
    return rng.normal(size=n)


def put(buf, x, t, gain=1.0):
    i = int(t * SR)
    n = min(len(x), len(buf) - i)
    if n > 0:
        buf[i:i + n] += gain * x[:n]


def sweep(freq):                        # a sine that follows a moving pitch
    return np.sin(2 * np.pi * np.cumsum(freq) / SR)


def moving(x, centre, width=0.5, steps=12):
    """Noise through a band that slides: crossfaded fixed filters."""
    f = np.geomspace(max(centre.min(), 40), centre.max() * 1.001, steps)
    pos = np.interp(np.log(centre), np.log(f), np.arange(steps))
    out = np.zeros_like(x)
    for i, c in enumerate(f):
        w = np.clip(1 - np.abs(pos - i), 0, 1)
        if w.any():
            out += w * band(x, c * (1 - width / 2), min(c * (1 + width / 2), 20_000))
    return out


def bang(size, seconds):                # one explosion heard on its own
    n = int(seconds * 5 * SR)
    t = np.arange(n) / SR
    sub = sweep(32 + 95 * np.exp(-t / 0.045)) * np.exp(-t / seconds)
    body = band(noise(n), hi=700) * np.exp(-t / (seconds * 0.45)) * 1.6
    crack = band(noise(n), lo=1500) * np.exp(-t / 0.012) * 0.55
    ring = sum(np.sin(2 * np.pi * f * t + f) * np.exp(-t / d) for f, d in
               ((187, 0.09), (311, 0.06), (523, 0.04))) * 0.16
    x = np.tanh((sub * 1.5 + body + crack + ring) * (1 + size))
    return x * np.clip(t / 0.0008, 0, 1) * size * np.clip((n - np.arange(n)) / 400, 0, 1)


rate = C.rpm(T) / 15                    # explosions per second
tf, number = C.fires()
f_at = C.rpm(tf) / 15
cyl = np.array(ORDER)[number]
left = cyl % 2 == 1

# ── the engine: pulses down two pipes ──
load = np.interp(tf, [0, 0.2, 0.85, 1.0, 2.2, 14, 22, 22.72, 23.1, 23.2, 24.08, 24.5, 24.6,
                      25.6, 26, 29.6, 31],
                 [0.8, 1, 1, 0.45, 0.5, 0.95, 0.6, 0.6, 1, 0.4, 0.45, 1, 0.4, 0.5, 0.95, 1.1, 1.1])
limiter = (tf > 29.7) & (np.sin(2 * np.pi * 9 * (tf - 29.7)) > 0.2)
load = np.where(limiter, 0.18, load)    # the limiter cuts the spark in bursts
load = load * rng.normal(1, 0.07, len(tf)) * np.array([1.0, .93, 1.05, .97, 1.02, .9, 1.04, .96])[number]


def pipe(which, comb, gain):
    level = {}
    for name, tau in (("long", 0.011), ("mid", 0.0045), ("short", 0.0018)):
        q = np.log(np.clip(f_at, 4, 600))
        w = {"long": np.interp(q, np.log([30, 90]), [1, 0]),
             "mid": np.interp(q, np.log([30, 90, 200, 420]), [0, 1, 1, 0.35]),
             "short": np.interp(q, np.log([120, 420]), [0, 0.8])}[name]
        a = (load * w)[which]
        pos = tf[which] * SR
        i, fr = pos.astype(int), pos % 1
        buf = np.zeros(N + 2)
        np.add.at(buf, i, a * (1 - fr))
        np.add.at(buf, i + 1, a * fr)
        t = np.arange(int(0.09 * SR)) / SR
        k = np.exp(-t / tau) - np.exp(-t / (tau * 0.16))
        push = k - 0.55 * np.interp(t - tau * 2.6, t, k, left=0)    # pressure, then pull
        level[name] = fftconvolve(buf[:N], push)[:N]
        env = fftconvolve(buf[:N], np.exp(-t / (tau * 1.3)))[:N]
        level[name] += 0.32 * env * band(noise(), 250, 5200)        # tearing gas
    x = sum(level.values())
    for seconds, g in comb:             # standing waves in the pipe
        d = int(seconds * SR)
        a = np.zeros(d + 2)
        a[0], a[d], a[d + 1] = 1, g * 0.55, g * 0.45
        x = lfilter([1.0], a, x)
    return x * gain


L = pipe(left, ((0.0062, 0.5), (0.0021, 0.32)), 1.0)
R = pipe(~left, ((0.0071, 0.5), (0.0024, 0.32)), 1.0)
bright = np.clip((rate - 40) / 420, 0, 1)
engine = []
for x in (L, R):
    dark = band(x, hi=850)
    y = dark * (1 - bright) + (0.55 * x + 0.45 * band(x, 350, 4200) * 1.7) * bright
    y = np.tanh(1.5 * y / (np.percentile(np.abs(y[: 2 * SR]), 95) + 1e-9))
    engine.append(band(y, lo=28))
engine = np.array(engine)
# chains, gears and the roar of eight open trumpets
turns = rate / 4                        # crank turns per second
whine = (sweep(turns * 18) * 0.5 + sweep(turns * 36 + 3) * 0.3) * np.clip(turns / 110, 0, 1) ** 1.5
suck = moving(noise(), np.clip(rate * 2.2, 60, 1300), 0.7, 10)
half = sweep(rate / 2 + 0.01)
suck = suck * (1 + 0.6 * half) * np.clip(rate / 420, 0, 1) ** 1.3
fade = np.where(T < 9, 1 - smooth(3.4, 4.6), smooth(16.2, 19.6)) * (1 - smooth(C.CUT, C.CUT + 0.02))
swell = 0.62 + 0.38 * np.clip(rate / 330, 0, 1) ** 0.6
engine = (engine * 0.95 + 0.09 * whine + 0.5 * suck) * fade * swell

# ── single bangs while time runs slowly ──
hits = np.zeros((2, N))
for t, f, lf in zip(tf, f_at, left):
    near = C.SLOW < t < C.WIDE - 0.05   # inside cylinder 1 the others are far away
    if abs(t - C.IGNITE) < 0.03:
        continue
    w = 1 / (1 + (f / 15) ** 3)
    if near:
        x = band(bang(0.5, 0.12), hi=170) * 0.55
    elif w < 0.03 or t < 2.4:
        continue
    else:
        x = bang(0.8, min(0.17, 0.75 / max(f, 1))) * w * (0.75 if t < 9 else 1)
    for ch, g in enumerate((1.0, 0.55) if lf else (0.55, 1.0)):
        put(hits[ch], x, t, g * 0.8)

fx = np.zeros((2, N))


def both(x, t=0.0, gain=1.0, pan=0.0):
    put(fx[0], x, t, gain * (1 - max(pan, 0)))
    put(fx[1], x, t, gain * (1 + min(pan, 0)))


# ── inside cylinder 1: breath in, squeeze, spark, fire, breath out ──
breath = moving(noise(), np.interp(T, [5, 6.2, 7.5], [260, 900, 420]), 0.8)
both(breath * smooth(4.9, 5.9) * (1 - smooth(6.9, 7.6)) * 0.42, pan=0.3)
air = moving(noise(), np.interp(T, [7.4, 9.7], [300, 3800]), 0.35)
both(air * smooth(7.5, 9.6) ** 1.5 * (1 - smooth(9.72, 9.82)) * 0.34)
tone = np.interp(T, [7.4, 8.4, 9.2, 9.75], [55, 82, 150, 235])
press = np.tanh(2 * (sweep(tone) + 0.6 * sweep(tone * 1.498) + 0.4 * sweep(tone * 2.01)))
both(press * smooth(7.5, 9.7) ** 2 * (1 - smooth(9.72, 9.8)) * 0.16)
n = int(0.09 * SR)                      # the spark
zap = band(noise(n), lo=2500) * (rng.random(n // 40 + 1).repeat(40)[:n] > 0.45)
both(zap * np.linspace(0.3, 1, n), C.IGNITE - 0.09, 0.4)
both(bang(2.0, 0.75), C.IGNITE, 0.5)
roar = moving(noise(), np.interp(T, [10.2, 12.2], [900, 130]), 1.0)
both(roar * smooth(C.IGNITE, 10.26) * np.exp(-np.maximum(T - C.IGNITE, 0) / 0.75) * 1.1)
blow = moving(noise(), np.interp(T, [11.8, 12.3, 13.9], [300, 1500, 260]), 0.9)
both(blow * smooth(11.75, 12.1) * (1 - smooth(12.7, 14.0)) * 0.42, pan=-0.35)

# ── a low bed under it all, and the climb ──
drone = sum(a * sweep(np.full(N, f) * (1 + 0.0015 * np.sin(2 * np.pi * 0.13 * T + f)))
            for f, a in ((36.71, 1), (55.0, 0.6), (73.42, 0.45), (110.0, 0.16), (146.83, 0.1)))
bed = smooth(3.0, 5.0) * (1 - smooth(9.7, 9.85) * (1 - smooth(10.4, 12.0))) * (1 - 0.6 * smooth(20, 23))
bed = np.where(T > C.CUT, 1.0 * smooth(C.CUT, C.CUT + 0.6) * (1 - smooth(34.3, 35.3)), bed)
both(drone * bed * 0.075)
rise = np.interp(T, [25.7, 29.7], [73.42, 146.83])
saw = sum(((np.cumsum(rise * d) / SR) % 1 * 2 - 1) for d in (0.995, 1.0, 1.006, 1.5))
both(band(saw, hi=900) * smooth(26, 29.7) * (1 - smooth(C.CUT - 0.01, C.CUT)) * 0.05)

# ── ignition off: one backfire, the parts let go and hang in the air ──
both(bang(1.9, 0.6), C.CUT + 0.03, 0.48)
fall = moving(noise(), np.interp(T, [31, 33.2], [1800, 90]), 0.8)
both(fall * smooth(31.02, 31.1) * np.exp(-np.maximum(T - 31.05, 0) / 0.8) * 0.5)
for i in range(26):                     # small steel sounds
    t0 = 31.25 + 2.6 * rng.random() ** 1.3
    t = np.arange(int(0.9 * SR)) / SR
    f = rng.choice([1174.7, 1568, 1760, 2349.3, 2637, 3136]) * rng.normal(1, 0.004)
    x = sum(np.sin(2 * np.pi * f * m * t) * np.exp(-t / d) for m, d in
            ((1, 0.22), (2.76, 0.09), (5.4, 0.04)))
    both(x, t0, 0.028 * (1.2 - 0.3 * (t0 - 31.25)), pan=rng.uniform(-0.6, 0.6))
back = moving(noise(), np.interp(T, [34.4, 35.5], [200, 3200]), 0.8)
both(back * smooth(34.4, 35.48) ** 2.5 * 0.55)       # everything rushes back

# ── the room ──
dry = engine + hits + fx
t = np.arange(int(1.3 * SR)) / SR
wet = []
for ch in range(2):
    ir = band(noise(len(t)), 120, 5000) * np.exp(-t / 0.3)
    wet.append(fftconvolve(dry[ch], ir / np.sqrt(np.sum(ir ** 2)))[:N])
mix = dry + 0.13 * np.array(wet)
mix *= 1 - 0.93 * smooth(9.82, 9.9) * (1 - smooth(C.IGNITE - 0.1, C.IGNITE - 0.09))   # hush
mix = np.tanh(mix * 0.95)
mix *= 0.79 / np.abs(mix).max()
mix[:, :240] *= np.linspace(0, 1, 240)
mix[:, -240:] *= np.linspace(1, 0, 240)

if __name__ == "__main__":
    with wave.open(str(OUT / "v8_music.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix.T * 32767).astype("<i2").tobytes())
    slow = [float(x) for x, f in zip(tf, f_at) if (2.6 < x < 19.5 and (f < 9))]
    beats = sorted({0.0, *[round(x, 4) for x in slow], C.CUT + 0.03})
    (OUT / "v8_beats.json").write_text(json.dumps({
        "vuruslar": beats, "events": {"ignite": C.IGNITE, "cut": C.CUT}}), encoding="utf-8")
    db = lambda a, b: 20 * np.log10(np.sqrt(np.mean(mix[:, int(a * SR):int(b * SR)] ** 2)) + 1e-9)
    for a, b in ((0, 2), (2, 5), (5, 7.5), (7.5, 9.8), (9.85, 10.1), (10.2, 11), (12, 14), (14, 17),
                 (17, 20), (20, 22.7), (23, 25.7), (26, 29.6), (29.7, 31), (31, 32), (33, 34.4), (34.5, 35.5)):
        print(f"{a:5.1f}-{b:5.1f}  {db(a, b):6.1f} dB")
    print(len(tf), "explosions; ignition at", tf[np.argmin(np.abs(tf - C.IGNITE))])
