"""Skyscraper (video 003) music: fully synthesized with numpy, no samples.

Dark driving electronic track, 120 BPM, E minor, 40 seconds.
Timeline (seconds), one bar = 2 s:
    0    intro: drone, clock tick, filtered arpeggio opening up
    4    groove: four-on-the-floor kick, hats, octave bass
    12   full: breakbeat, chord stabs, bright arpeggio, lead
    24   build: snare roll, noise riser (camera climbs)
    28   impact + dive: whoosh down, tape stop at the bottom
    29.6 silence: countdown beeps only
    32   blast + drop: the music slams back in
    38   final hit, tail to 40
Usage: python skyscraper_music.py
    -> cikti/skyscraper_music.wav + cikti/skyscraper_beats.json
"""

import json
import wave
from pathlib import Path

import numpy as np

SR = 44100
BPM = 120
BEAT = 60 / BPM
STEP = BEAT / 4                     # sixteenth note
BAR = BEAT * 4
DUR = 40.0
N = int(DUR * SR)
OUT = Path(__file__).resolve().parent / "cikti"
rng = np.random.default_rng(3)

T_DIVE, T_STOP, T_CUT, T_BLAST, T_FINAL = 28.0, 29.1, 29.6, 32.0, 38.0
BEEPS = [29.7, 30.15, 30.6, 31.0, 31.4, 31.6, 31.75]   # timer: 00:02 · 00:01 at 30.6 · 00:00 at 31.4
T_TICK = [30.6, 31.4]

BUS = {k: np.zeros((2, N)) for k in ("drum", "music", "fx")}
KICKS = []


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tb(bar, step=0):                 # bar + sixteenth -> seconds
    return bar * BAR + step * STEP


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


def filt(x, lo=None, hi=None, q=0.0, slope=4):
    n = len(x)
    X = np.fft.rfft(x, 2 * n)
    f = np.fft.rfftfreq(2 * n, 1 / SR)
    f[0] = 1e-3
    m = np.ones_like(f)
    if hi:
        m /= np.sqrt(1 + (f / hi) ** (2 * slope))
        if q:
            m *= 1 + q * np.exp(-np.log(f / hi) ** 2 / 0.03)
    if lo:
        m /= np.sqrt(1 + (lo / f) ** (2 * slope))
    return np.fft.irfft(X * m, 2 * n)[:n]


def saw(f, n, ph0=None):             # band-limited saw (polyBLEP)
    dt = f / SR
    ph0 = rng.random() if ph0 is None else ph0
    t = (ph0 + np.arange(n) * dt) % 1.0
    y = 2 * t - 1
    m = t < dt
    x = t[m] / dt
    y[m] -= x + x - x * x - 1
    m = t > 1 - dt
    x = (t[m] - 1) / dt
    y[m] -= x * x + x + x + 1
    return y


def square(f, n):
    p = rng.random()
    return 0.5 * (saw(f, n, p) - saw(f, n, (p + 0.5) % 1))


def gate(n, dur, a=0.003, r=0.03):
    t = np.arange(n) / SR
    e = np.minimum(1, t / a)
    return e * np.where(t < dur, 1.0, np.exp(-(t - dur) / r))


def noise(n):
    return rng.normal(size=n)


# ── drums ──
def make_kick():
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    f = 46 + 150 * np.exp(-t / 0.022) + 30 * np.exp(-t / 0.12)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.30)
    y += filt(noise(n), lo=1500) * np.exp(-t / 0.004) * 0.35
    return np.tanh(2.2 * y) * 0.9


def make_snare():
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    tone = (np.sin(2 * np.pi * 185 * t) + 0.5 * np.sin(2 * np.pi * 330 * t)) * np.exp(-t / 0.05)
    nz = filt(noise(n), lo=900, hi=9000)
    nz = nz / np.abs(nz).max() * np.exp(-t / 0.15)
    return np.tanh(1.6 * (0.55 * tone + 0.9 * nz)) * 0.7


def make_clap():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    e = np.exp(-t / 0.12)
    for k in (0.0, 0.011, 0.022):
        e = np.maximum(e, (t >= k) * np.exp(-np.maximum(t - k, 0) / 0.006))
    y = filt(noise(n), lo=1100, hi=5500) * e
    return y / np.abs(y).max() * 0.6


def make_hat(decay, length):
    n = int(length * SR)
    t = np.arange(n) / SR
    y = filt(noise(n), lo=7000) * np.exp(-t / decay)
    return y / np.abs(y).max() * 0.35


def make_crash():
    n = int(3.0 * SR)
    t = np.arange(n) / SR
    y = filt(noise(n), lo=3500) * np.exp(-t / 1.1)
    ring = sum(square(f, n) for f in (540, 811, 1253, 1712, 2390))
    y = y / np.abs(y).max() + 0.25 * filt(ring, lo=3000) * np.exp(-t / 0.8)
    return y / np.abs(y).max() * 0.45


def make_tick(fc):
    n = int(0.03 * SR)
    t = np.arange(n) / SR
    y = filt(noise(n), lo=fc * 0.8, hi=fc * 1.25) * np.exp(-t / 0.003)
    return y / np.abs(y).max()


KICK, SNARE, CLAP = make_kick(), make_snare(), make_clap()
HAT, OHAT, CRASH = make_hat(0.025, 0.08), make_hat(0.22, 0.5), make_crash()
TICK, TOCK = make_tick(3200), make_tick(2400)


def kick(t, g=1.0):
    add("drum", t, KICK, g)
    KICKS.append(round(t, 3))


def drums(bar, style):
    for s in range(16):
        t = tb(bar, s)
        if style == "four":
            if s % 4 == 0:
                kick(t)
            add("drum", t, HAT, 0.7 if s % 2 else 0.35, 0.25)
            if bar >= 4 and s in (4, 12):
                add("drum", t, CLAP, 0.8)
        elif style in ("break", "drop"):
            if s in (0, 3, 8, 10):
                kick(t)
            if s in (4, 12):
                add("drum", t, SNARE, 1.0)
                add("drum", t, CLAP, 0.5)
            if s in (7, 15):
                add("drum", t, SNARE, 0.3, -0.2)
            add("drum", t, HAT, 0.75 if s % 2 else 0.4, 0.3)
            if style == "drop" and s in (2, 6, 10, 14):
                add("drum", t, OHAT, 0.45, -0.3)


# ── synths ──
CHORDS = {"Em": (40, [64, 67, 71]), "C": (36, [60, 64, 67]),
          "D": (38, [62, 66, 69]), "B": (35, [59, 63, 66])}
BASS = [0, 0, 12, 0, 0, 12, 0, 7, 0, 0, 12, 0, 7, 0, 12, 0]
ARP = [0, 1, 2, 3, 4, 3, 2, 1, 0, 2, 3, 5, 4, 2, 3, 1]
LEAD = {"Em": [(0, 76, 2), (2, 76, 1), (3, 79, 3), (6, 78, 2), (8, 76, 4), (12, 71, 2), (14, 74, 2)],
        "C": [(0, 72, 2), (2, 72, 1), (3, 76, 3), (6, 79, 2), (8, 76, 4), (12, 79, 2), (14, 81, 2)],
        "D": [(0, 74, 2), (2, 74, 1), (3, 78, 3), (6, 81, 2), (8, 78, 4), (12, 74, 2), (14, 69, 2)],
        "B": [(0, 78, 3), (3, 75, 3), (6, 71, 2), (8, 78, 4), (12, 75, 2), (14, 71, 2)]}


def bass_note(m, dur, acc):
    n = int((dur + 0.06) * SR)
    t = np.arange(n) / SR
    f = hz(m)
    x = saw(f, n) + 0.7 * saw(f * 1.006, n)
    dark, bright = filt(x, hi=280), filt(x, hi=2400, q=1.5)
    y = dark + (bright - dark) * np.exp(-t / 0.05) * acc
    y = np.tanh(2.5 * y) * gate(n, dur, r=0.02)
    sub = np.sin(2 * np.pi * f / 2 * t) * gate(n, dur, r=0.02)
    return 0.35 * y + 0.45 * sub


def pluck(m, dur, cut):
    n = int((dur + 0.25) * SR)
    t = np.arange(n) / SR
    f = hz(m)
    x = 0.6 * square(f, n) + 0.5 * saw(f * 1.004, n)
    return filt(x, hi=cut, q=0.8) * np.exp(-t / 0.16) * gate(n, dur, r=0.12)


def supersaw(notes, n, cut):
    ch = []
    for side in (0, 1):
        x = sum(saw(hz(m) * 2 ** (d / 1200), n)
                for m in notes for d in ((-15, -6, 3, 11) if side else (-11, -3, 6, 15)))
        ch.append(filt(x, hi=cut))
    return np.stack(ch)


def stab(notes, dur=0.2, cut=3200):
    n = int((dur + 0.3) * SR)
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.003) * (0.25 + 0.75 * np.exp(-t / 0.09)) * gate(n, dur, r=0.1)
    return supersaw(notes, n, cut) * env * 0.12


def pad(notes, dur, cut=900):
    n = int((dur + 1.0) * SR)
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.8) * gate(n, dur, a=1e-4, r=0.8)
    return supersaw(notes, n, cut) * env * 0.05


def lead_note(m, dur):
    n = int((dur + 0.2) * SR)
    t = np.arange(n) / SR
    f = hz(m)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3)
    ph = np.cumsum(f * vib) / SR
    x = sum(np.sin(2 * np.pi * k * ph) / k ** 1.1 for k in range(1, 24) if f * k < 12000)
    y = filt(x, hi=3800) * gate(n, dur, a=0.01, r=0.1)
    return np.stack([y, np.roll(y, int(0.012 * SR))]) * 0.09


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


# ── arrangement ──
SONG = {0: "Em", 1: "Em", 2: "Em", 3: "Em", 4: "C", 5: "D", 6: "Em", 7: "C", 8: "D", 9: "B",
        10: "Em", 11: "C", 12: "D", 13: "B", 14: "Em", 16: "Em", 17: "C", 18: "B"}

# intro drone + clock tick (foreshadows the timer)
n = int(5 * SR)
t = np.arange(n) / SR
drone = (np.sin(2 * np.pi * hz(28) * t) + 0.4 * np.sin(2 * np.pi * hz(40) * t)) * np.minimum(1, t / 2)
add("music", 0, drone * np.clip((5 - t) / 1.5, 0, 1) * 0.25)
add("music", 0, pad([40, 47, 52, 55], 4.0, 700), 1.0)
for k in range(int(T_DIVE / BEAT)):
    tt = k * BEAT
    add("fx", tt, TICK if k % 2 == 0 else TOCK, 0.16 if tt < 4 else 0.06, 0.4 if k % 2 else -0.4)

for bar, name in SONG.items():
    root, tones = CHORDS[name]
    t0 = tb(bar)
    six = tones + [m + 12 for m in tones]
    # arpeggio: dark in the intro, opens up over the build
    if bar <= 14:
        for s in range(16):
            ts = t0 + s * STEP
            cut = (400 + 2600 * (ts / 4) ** 1.5 if ts < 4 else 1800 if bar < 6
                   else 3500 if bar < 12 else 3500 + 3000 * (ts - 24) / 4)
            add("music", ts, pluck(six[ARP[s]], STEP * 0.9, cut), 0.07 if bar < 2 else 0.09,
                0.35 * np.sin(s * 0.9))
    if bar < 2:
        continue
    # bass
    for s in range(16):
        if bar == 13 and s >= 12:
            break
        add("music", t0 + s * STEP, bass_note(root + BASS[s], STEP * 0.8,
                                              1.0 if s in (0, 7, 12) else 0.45))
    if bar >= 6:
        add("music", t0, pad([root + 12, root + 19, root + 24, tones[1]], BAR, 1100))
    # stabs on the off-beats
    if 6 <= bar <= 11 or bar >= 14:
        for s in (2, 6, 10, 14) if bar < 14 else (0, 3, 6, 10, 14):
            add("music", t0 + s * STEP, stab([m - 12 for m in tones] + [tones[0]]))
    # lead melody
    if bar in (10, 11, 14, 16, 17, 18):
        for s, m, d in LEAD[name]:
            add("music", t0 + s * STEP, lead_note(m, d * STEP * 0.95))
    # drums
    if bar <= 5:
        drums(bar, "four")
    elif bar <= 11:
        drums(bar, "break")
    elif bar == 12:
        drums(bar, "four")
    elif bar == 14 or bar >= 16:
        drums(bar, "drop")

# build: snare roll + riser (camera climbs to the top)
for k in range(8):
    add("drum", tb(12, 2 * k), SNARE, 0.35 + 0.03 * k)
for k in range(16):
    add("drum", tb(13, k), SNARE, 0.5 + 0.03 * k)
for k in range(8):
    add("drum", tb(13, 12) + k * STEP / 2, SNARE, 0.9)
for k in range(4):
    kick(tb(13, 4 * k))
r = sweep_noise(4.0, 300, 9000)
add("fx", 24.0, r * np.linspace(0, 1, len(r)) ** 2 * 0.35)
n = int(4 * SR)
t = np.arange(n) / SR
ph = np.cumsum(hz(52) * 2 ** (2 * t / 4)) / SR
add("fx", 24.0, np.sin(2 * np.pi * ph) * (t / 4) ** 2 * 0.12)

# impact at the top, then the dive
add("drum", T_DIVE, CRASH, 1.0)
kick(T_DIVE, 1.2)
w = sweep_noise(T_CUT - T_DIVE + 0.3, 7000, 140, 0.5)
tw = np.linspace(0, 1, len(w))
add("fx", T_DIVE, w * np.sin(np.pi * np.minimum(tw * 1.15, 1)) ** 0.7 * 0.5)

# countdown beeps (in the silence)
for k, tt in enumerate(BEEPS):
    nb = int(0.09 * SR)
    t = np.arange(nb) / SR
    b = filt(square(2900, nb), hi=7000) * gate(nb, 0.08, a=0.002, r=0.005)
    add("fx", tt, b, 0.55 if k else 0.35)
nb = int((T_BLAST - 31.86) * SR)
t = np.arange(nb) / SR
add("fx", 31.86, filt(square(2900, nb), hi=7000) * np.minimum(1, t / 0.003), 0.55)
n = int((T_BLAST - T_CUT) * SR)
t = np.arange(n) / SR
room = filt(noise(n), hi=180) * 0.05 + 0.08 * np.sin(2 * np.pi * hz(28) * t)
add("fx", T_CUT, room * np.minimum(1, t / 0.3) * (1 + 0.5 * t / t[-1]))
rc = CRASH[::-1][-int(1.0 * SR):]            # reversed cymbal swelling into the blast
add("fx", T_BLAST - len(rc) / SR, rc, 0.5)


# blast
def boom(length, sub_dec, g):
    n = int(length * SR)
    t = np.arange(n) / SR
    sub = np.sin(2 * np.pi * np.cumsum(24 + 80 * np.exp(-t / 0.25)) / SR) * np.exp(-t / sub_dec)
    lowb = filt(noise(n), hi=900)
    blast = lowb / np.abs(lowb).max() * np.exp(-t / 0.7)
    hib = filt(noise(n), lo=2000)
    blast += hib / np.abs(hib).max() * np.exp(-t / 0.12) * 0.5
    return np.tanh(1.8 * (sub + 0.9 * blast)) * g


add("fx", T_BLAST, boom(4.0, 1.4, 0.9))
for _ in range(260):                          # debris crackle
    tt = T_BLAST + rng.exponential(0.7)
    nd = int(rng.uniform(0.004, 0.02) * SR)
    d = filt(noise(nd), lo=rng.uniform(800, 5000)) * np.exp(-np.arange(nd) / SR / 0.004)
    add("fx", tt, d, 0.25 * np.exp(-(tt - T_BLAST) / 1.2), rng.uniform(-0.9, 0.9))
add("drum", T_BLAST, CRASH, 1.0)
kick(T_BLAST, 1.3)

# final hit
kick(T_FINAL, 1.4)
add("drum", T_FINAL, CRASH, 1.1)
add("fx", T_FINAL, boom(2.0, 0.9, 0.7))
n = int(2.0 * SR)
t = np.arange(n) / SR
power = sum(saw(hz(m), n) + saw(hz(m) * 1.005, n) for m in (28, 35, 40, 47, 52))
power = np.tanh(2.0 * filt(power, hi=1800)) * np.exp(-t / 0.7) * np.minimum(1, t / 0.004)
add("music", T_FINAL, power * 0.3)
add("music", T_FINAL, stab([52, 55, 59, 64], 0.6, 4000), 1.4)


# ── mix ──
def reverb(x, length, decay, seed):
    r = np.random.default_rng(seed)
    n = int(length * SR)
    t = np.arange(n) / SR
    ir = r.normal(size=n) * np.exp(-t / decay) * np.minimum(1, t / 0.01)
    ir /= np.sqrt(np.sum(ir ** 2))
    m = 1 << int(np.ceil(np.log2(len(x) + n)))
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[: len(x)]


tt = np.arange(N) / SR
duck = np.ones(N)
for k in KICKS:
    a = int(k * SR)
    e = 1 - 0.6 * np.exp(-np.arange(int(0.3 * SR)) / SR / 0.09)
    duck[a:a + len(e)] = np.minimum(duck[a:a + len(e)], e[: N - a])
mus = BUS["music"] * duck
mus = mus + 0.22 * np.stack([reverb(mus[0], 2.2, 0.5, 1), reverb(mus[1], 2.2, 0.5, 2)])
drm = BUS["drum"] + 0.08 * np.stack([reverb(BUS["drum"][0], 1.2, 0.25, 3),
                                     reverb(BUS["drum"][1], 1.2, 0.25, 4)])
band = 0.75 * mus + 0.85 * drm

# tape stop as the camera hits the bottom, then a hard cut
a, b = int(T_STOP * SR), int(T_CUT * SR)
T = T_CUT - T_STOP
dt = tt[a:b] - T_STOP
pos = (T_STOP + dt - dt ** 2 / (2 * T)) * SR
for c in range(2):
    band[c, a:b] = np.interp(pos, np.arange(N), band[c]) * np.minimum(1, (b - np.arange(a, b)) / (0.01 * SR))
band[:, b:int(T_BLAST * SR)] = 0

fx = BUS["fx"] + 0.15 * np.stack([reverb(BUS["fx"][0], 2.5, 0.6, 5), reverb(BUS["fx"][1], 2.5, 0.6, 6)])
mix = band + fx
mix /= np.percentile(np.abs(mix), 99.95)     # headroom first, then gentle saturation
mix = np.tanh(1.1 * mix)
mix /= np.abs(mix).max() / 0.89
mix[:, -int(0.4 * SR):] *= np.linspace(1, 0, int(0.4 * SR))

OUT.mkdir(exist_ok=True)
wav = OUT / "skyscraper_music.wav"
with wave.open(str(wav), "wb") as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(SR)
    f.writeframes((mix.T * 32767).astype(np.int16).tobytes())
# the beat grid drives the particle pulse; no beats in the silence before the blast
grid = [round(k * BEAT, 3) for k in range(int(DUR / BEAT)) if not T_CUT <= k * BEAT < T_BLAST]
beats = {"vuruslar": grid, "tempo": BPM,
         "events": {"dive": T_DIVE, "cut": T_CUT, "beeps": BEEPS, "ticks": T_TICK,
                    "blast": T_BLAST, "final": T_FINAL}}
(OUT / "skyscraper_beats.json").write_text(json.dumps(beats), encoding="utf-8")
print(f"music: {DUR:.0f} s -> {wav}")
