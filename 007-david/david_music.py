"""Music for DAVID, made from numbers: no recordings, no samples.

75 bpm, one bar = 3.2 s, D minor turning to D major at the smile.
  bar 0       dust gathers: a low drone and a choir breathing in
  bars 1-4    the block is carved: a chisel strike on every eighth note
  bars 5-7    the statue turns: choir and a plucked lute
  bars 8-10   the climb: the lute runs upward with the camera
  bars 11-12  the face: the music thins out, a warm major chord (the smile)
  40.0 s      the wink: one glass ping, and its echo carries to the end

-> cikti/david_music.wav, cikti/david_beats.json
"""
import json
import wave
from pathlib import Path

import numpy as np

SR = 48_000
BPM = 75
BEAT = 60 / BPM                          # 0.8 s
BAR = 4 * BEAT                           # 3.2 s
LENGTH = 48.8
PING = 40.0                              # the wink
OUT = Path(__file__).parent / "cikti"
rng = np.random.default_rng(1504)


def hz(m):                               # midi note -> frequency
    return 440.0 * 2 ** ((m - 69) / 12)


def track():
    return np.zeros((int(LENGTH * SR) + SR, 2))


def put(buf, t, x, pan=0.0, gain=1.0):
    """Mix mono x into stereo buf at time t (pan -1 left .. 1 right)."""
    i = int(t * SR)
    x = x[: max(0, len(buf) - i)]
    a = np.pi / 4 * (pan + 1)
    buf[i:i + len(x), 0] += x * np.cos(a) * gain
    buf[i:i + len(x), 1] += x * np.sin(a) * gain


def env(n, attack, release, hold=None):
    t = np.arange(n) / SR
    e = np.minimum(1, t / max(attack, 1e-4))
    end = n / SR
    return e * np.clip((end - t) / max(release, 1e-4), 0, 1)


def fft_lowpass(x, cut, width=0.3):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= 1 / (1 + (f / cut) ** (2 / width))
    return np.fft.irfft(X, len(x))


def bandpass(x, lo, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X *= ((f > lo) & (f < hi)) * 1.0
    return np.fft.irfft(X, len(x))


# ── voices ──
def choir(midi, dur, vowel=(800, 1150, 2900)):
    """An 'ah' sung by three slightly different voices."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    f0 = hz(midi)
    for v in range(3):
        det = 1 + (v - 1) * 0.004
        vib = 1 + 0.006 * np.sin(2 * np.pi * (4.8 + 0.4 * v) * t + v)
        ph = 2 * np.pi * np.cumsum(f0 * det * vib) / SR
        for k in range(1, 40):
            fk = f0 * k
            if fk > 7000:
                break
            g = sum(np.exp(-0.5 * ((fk - F) / (90 + 0.08 * F)) ** 2) * w
                    for F, w in zip(vowel, (1.0, 0.7, 0.25)))
            out += (g + 0.02 / k) * np.sin(k * ph + rng.random() * 6.28)
    return out * env(n, 0.7, 1.2) / 3


def pluck(midi, dur=2.2, bright=0.6):
    """A lute string: Karplus-Strong."""
    f = hz(midi)
    N = int(SR / f)
    n = int(dur * SR)
    y = np.zeros(n + N + 1)
    y[:N] = fft_lowpass(rng.uniform(-1, 1, N), 1500 + 4000 * bright)[:N]
    decay = 0.996
    for s in range(N, n + N, N):         # one period at a time
        e = min(s + N, n + N)
        k = e - s
        y[s:e] = decay * 0.5 * (y[s - N:s - N + k] + y[s - N - 1:s - N - 1 + k]
                                if s - N - 1 >= 0 else y[s - N:s - N + k])
    x = y[:n]
    return x * env(n, 0.002, 0.3)


def bass(midi, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = hz(midi)
    x = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
    return x * env(n, 0.04, 0.8) * np.exp(-t / 3)


def chisel(accent):
    """Steel on marble: a sharp tick, the stone ringing high, a dull knock."""
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    tick = rng.normal(size=n) * np.exp(-t / 0.0015)
    ring = sum(a * np.sin(2 * np.pi * f * (1 + rng.normal() * 0.02) * t) * np.exp(-t / d)
               for f, a, d in ((2950, 1.0, 0.05), (4310, 0.7, 0.035),
                               (6120, 0.45, 0.025), (8800, 0.25, 0.015)))
    knock = np.sin(2 * np.pi * 170 * t) * np.exp(-t / 0.03)
    grit = bandpass(rng.normal(size=n), 2500, 9000) * np.exp(-t / 0.06) * 0.25
    # chips falling a moment later
    fall = np.zeros(n)
    for _ in range(6):
        i = int(rng.uniform(0.04, 0.25) * SR)
        m = int(0.004 * SR)
        fall[i:i + m] += rng.normal(size=m) * np.exp(-np.arange(m) / (0.0012 * SR)) * rng.uniform(.05, .15)
    x = tick * 0.6 + ring * 0.5 + knock * (0.9 if accent else 0.5) + grit + fall
    return x * (1.0 if accent else 0.65)


def bell(f0, dur):
    """A small glass bell: a clean note with a few soft overtones."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = sum(a * np.sin(2 * np.pi * f0 * r * t + p) * np.exp(-t / d)
            for r, a, d, p in ((1.0, 1.0, 1.3, 0), (2.0, 0.22, 0.8, .5),
                               (2.76, 0.30, 0.8, 1.), (5.4, 0.10, 0.35, 2.), (8.9, 0.12, 0.06, 1.5)))
    return x * np.minimum(1, t / 0.002)


def whoosh(dur, lo, hi):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = bandpass(rng.normal(size=n), lo, hi)
    return x * np.sin(np.pi * t / dur) ** 2


# ── reverb and echo ──
def reverb(x, length=3.2, wet=0.35):
    n = int(length * SR)
    t = np.arange(n) / SR
    out = np.zeros_like(x)
    for c in range(2):
        ir = rng.normal(size=n) * np.exp(-t / (length / 6.9))
        ir = fft_lowpass(ir, 5000)
        ir[: int(0.012 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        L = len(x) + n
        size = 1 << int(np.ceil(np.log2(L)))
        y = np.fft.irfft(np.fft.rfft(x[:, c], size) * np.fft.rfft(ir, size), size)[: len(x)]
        out[:, c] = y
    return x * (1 - wet) + out * wet * 2.2


def echo(x, delay, feedback, repeats, darken=0.75):
    """Ping-pong echo: each repeat a little quieter, darker, other side."""
    out = x.copy()
    cur = x[:, 0] + x[:, 1]
    d = int(delay * SR)
    for r in range(1, repeats + 1):
        cur = fft_lowpass(cur, 9000 * darken ** r)
        g = feedback ** r
        side = 0 if r % 2 else 1
        out[r * d:, side] += cur[: len(cur) - r * d] * g * 0.5
        out[r * d:, 1 - side] += cur[: len(cur) - r * d] * g * 0.18
    return out


ECHO_EVERY, ECHO_FALL, ECHOES = BEAT, 0.74, 10   # one repeat a beat, to the end


def main():
    music = track()
    ping = track()
    beats = [round(k * BEAT, 4) for k in range(int(LENGTH / BEAT) + 1)]
    strikes = [round(BAR + k * BEAT / 2, 4) for k in range(32)]

    # bar 0: drone and a breath of choir as the dust gathers
    put(music, 0.0, bass(38, 3.6) * 0.5)
    put(music, 0.2, choir(50, 3.4) * 0.5, -0.2)
    put(music, 0.2, choir(57, 3.4) * 0.35, 0.2)
    put(music, 0.0, whoosh(3.2, 200, 2500) * 0.06)

    # bars 1-4: carving, lament chords under the chisel
    lament = [(38, [50, 53, 57]), (36, [48, 52, 55]), (34, [46, 50, 53]), (33, [45, 49, 52])]
    for b, (root, ch) in enumerate(lament):
        t0 = BAR * (b + 1)
        put(music, t0, bass(root, BAR + 0.4) * 0.55)
        for j, m in enumerate(ch):
            put(music, t0, choir(m, BAR + 0.6) * 0.28, (j - 1) * 0.4)
    for k, t in enumerate(strikes):
        put(music, t, chisel(k % 2 == 0), pan=rng.uniform(-0.3, 0.3), gain=0.5)

    # bars 5-7: the statue turns; choir opens, a lute plays broken chords
    turn = [(41, [53, 57, 60, 65]), (36, [52, 55, 60, 64]), (38, [53, 57, 62, 65])]
    for b, (root, ch) in enumerate(turn):
        t0 = BAR * (b + 5)
        put(music, t0, bass(root, BAR + 0.4) * 0.6)
        for j, m in enumerate(ch[:3]):
            put(music, t0, choir(m, BAR + 0.6) * 0.32, (j - 1) * 0.5)
        for e in range(8):
            m = ch[[0, 1, 2, 3, 2, 1, 2, 3][e]] + 12
            put(music, t0 + e * BEAT / 2, pluck(m, 1.8), pan=0.35 * np.sin(e), gain=0.32)

    # bars 8-10: the climb; the lute runs upward
    climb = [(34, [46, 50, 53]), (36, [48, 52, 55]), (38, [50, 53, 57])]
    for b, (root, ch) in enumerate(climb):
        t0 = BAR * (b + 8)
        put(music, t0, bass(root, BAR + 0.4) * 0.6)
        for j, m in enumerate(ch):
            put(music, t0, choir(m + 12, BAR + 0.6) * 0.3, (j - 1) * 0.5)
        steps = [ch[i % 3] + 12 * (1 + i // 3) for i in range(8)]
        for e, m in enumerate(steps):
            put(music, t0 + e * BEAT / 2, pluck(m + 2 * b, 1.6, 0.7), pan=-0.4 + 0.1 * e, gain=0.3)

    # bars 11-12: the face; a hush, then D major (the smile) fading before the ping
    t0 = BAR * 11
    put(music, t0, choir(62, BAR + 0.4) * 0.22, -0.3)
    put(music, t0, choir(69, BAR + 0.4) * 0.16, 0.3)
    put(music, t0, bass(38, BAR) * 0.4)
    smile = 36.0
    for j, m in enumerate([50, 54, 57, 62, 66]):           # D major, the F# makes it smile
        put(music, smile, choir(m, PING - smile - 0.5) * (0.24 if j < 3 else 0.17), (j - 2) * 0.35)
    put(music, smile, bass(38, PING - smile - 0.6) * 0.4)     # a hush before the ping
    for e, m in enumerate([74, 78, 81, 86]):
        put(music, smile + e * BEAT / 2, pluck(m, 2.0, 0.4), pan=0.3 * (e - 1.5), gain=0.2)

    # the wink: a glass ping on A, then only its echo
    put(ping, PING, bell(hz(93), 4.0), gain=0.8)
    ping = echo(ping, ECHO_EVERY, ECHO_FALL, ECHOES, darken=0.86)
    put(music, PING + 1.2, whoosh(2.4, 300, 3000) * 0.025)  # through the iris: air

    music = reverb(music, 3.0, 0.32)
    ping = reverb(ping, 4.5, 0.2)
    mix = music + ping
    n = int(LENGTH * SR)
    mix = mix[:n]
    fade = np.clip((LENGTH - np.arange(n) / SR) / 1.5, 0, 1)
    mix *= fade[:, None]
    mix *= 0.89 / np.abs(mix).max()
    pcm = (mix * 32767).astype("<i2")
    OUT.mkdir(exist_ok=True)
    with wave.open(str(OUT / "david_music.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    (OUT / "david_beats.json").write_text(json.dumps({
        "vuruslar": beats, "bpm": BPM, "bar": BAR,
        "events": {"strikes": strikes, "smile": smile, "ping": PING,
                   "echoes": [round(PING + k * ECHO_EVERY, 4) for k in range(1, ECHOES + 1)],
                   "echo_fall": ECHO_FALL}}, indent=1),
        encoding="utf-8")
    print("cikti/david_music.wav", LENGTH, "s")


if __name__ == "__main__":
    main()
