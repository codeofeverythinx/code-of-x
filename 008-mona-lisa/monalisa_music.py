"""Sound for MONA LISA, made from numbers: no recordings, no samples.

The voice is the plain speech synthesizer that ships with Windows (Microsoft
Zira, SAPI), told to speak slowly and a little low, then made a robot by code:
the pitch held on one note, the shape of her mouth kept. The music under it is
made from scratch.

  0.0 - 2.1   the dots gather: a rising shimmer over a warm chord
  2.1 - 3.6   the painting is whole; we drift in towards her face
  3.4 - 8.3   she speaks, slowly, in one steady robot note, three phrases
  ~9.05       she comes apart: a soft rush, and glints falling away

-> cikti/monalisa_music.wav, cikti/monalisa_voice.wav (dry voice, for the lips),
   cikti/monalisa_beats.json
"""
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SR = 48_000
LENGTH = 10.0
BEAT = 0.75                              # 80 bpm, a slow pulse under it all
HERE = Path(__file__).parent
OUT = HERE / "cikti"
TAKES = OUT / "monalisa_zira"            # the synthesizer's raw takes
rng = np.random.default_rng(1503)

LINES = [("hi", "Hi handsome.", 3.40),     # (name, words, silence before it)
         ("me", "I'm Lisa.", 0.45),
         ("name", "Mona Lisa.", 0.38)]
APART = 1.2                              # after her last word, she comes apart
F0 = 210.0                               # her one note, Hz: a low woman's voice
STYLE = "monotone"
TAKE_SR = 22_050                         # the synthesizer's own rate
GATHER = 2.1                             # the painting is whole
TAPE = 2 ** (-0.7 / 12)                  # a little lower, 4 % slower


# ── the synthesizer: one phrase at a time ──
SPEAK = r"""
param($out, $text, $rate, $pitch)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice("Microsoft Zira Desktop")
$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050,
  [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
  [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile($out, $f)
$x = '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" ' +
     'xml:lang="en-US"><prosody rate="-' + $rate + '%" pitch="-' + $pitch + '%">' +
     $text + '</prosody></speak>'
$s.SpeakSsml($x)
$s.Dispose()
"""


def say(name, text, rate="36", pitch="8"):         # percent slower, lower
    TAKES.mkdir(parents=True, exist_ok=True)
    ps, wav_ = TAKES / "speak.ps1", TAKES / f"{name}.wav"
    ps.write_text(SPEAK, encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(ps), str(wav_), text, rate, pitch], check=True)
    with wave.open(str(wav_)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768.0
    loud = np.flatnonzero(np.abs(x) > 0.01)              # trim the silence
    return x[max(0, loud[0] - 200): loud[-1] + 1100]


# ── filters ──
def fft_filter(x, gain):
    """gain(f) -> amplitude at each frequency."""
    X = np.fft.rfft(x)
    return np.fft.irfft(X * gain(np.fft.rfftfreq(len(x), 1 / SR)), len(x))


def lowpass(x, cut, order=2):
    return fft_filter(x, lambda f: 1 / np.sqrt(1 + (f / cut) ** (2 * order)))


def highpass(x, cut, order=2):
    return fft_filter(x, lambda f: 1 / np.sqrt(1 + (cut / np.maximum(f, 1))
                                               ** (2 * order)))


def bump(f, at, width, db):                              # a smooth bell in dB
    octaves = np.log2(np.maximum(f, 1) / at) / width
    return 10 ** (db / 20 * np.exp(-0.5 * octaves ** 2))


# ── short-time spectra ──
def stft(x, n=1024, hop=256):
    win = np.hanning(n)
    pad = np.concatenate([np.zeros(n), x, np.zeros(n)])
    k = (len(pad) - n) // hop
    idx = np.arange(n)[None] + hop * np.arange(k)[:, None]
    return np.fft.rfft(pad[idx] * win, axis=1)


def istft(X, size, n=1024, hop=256):
    win = np.hanning(n)
    frames = np.fft.irfft(X, n, axis=1) * win
    out, norm = np.zeros(hop * len(X) + n), np.zeros(hop * len(X) + n)
    for k, fr in enumerate(frames):
        out[k * hop:k * hop + n] += fr
        norm[k * hop:k * hop + n] += win ** 2
    return (out / np.maximum(norm, 1e-3))[n:n + size]


def warm(x):
    """Close to the ear: a little fuller, clear in the middle, soft on top."""
    x = fft_filter(x, lambda f: bump(f, 200, 0.9, 2.0) * bump(f, 2800, 0.8, 3.0)
                   * bump(f, 7500, 0.5, -3.0))
    x = highpass(lowpass(x, 10000, 3), 80)
    return x / np.abs(x).max()


def zira48(x):
    """Zira, brought to 48 kHz a touch slower and lower."""
    up = round(SR / TAPE)
    g = np.gcd(up, TAKE_SR)
    return resample_poly(x, up // g, TAKE_SR // g)


def mouth_shape(X, keep=40):
    """The smooth spectral envelope of each frame: the shape of her mouth,
    which is what makes the voice hers (and a woman's), whatever the pitch."""
    ceps = np.fft.irfft(np.log(np.abs(X) + 1e-6), axis=1)
    ceps[:, keep:-keep] = 0
    return np.exp(np.fft.rfft(ceps, axis=1).real)


def robot(x, style="monotone"):
    """Her words with the life taken out of the pitch: one steady note.
    monotone: every frame's phase is reset, the frames repeat at F0 (a buzz);
              only the voiced low end: her s, h and d stay as they were,
              so the words stay clear
    vocoder:  her mouth shapes laid over a synth tone and a little noise"""
    x = zira48(x)
    if style == "monotone":
        hop = round(SR / F0)
        X = stft(x, 1024, hop)
        f = np.fft.rfftfreq(1024, 1 / SR)
        A = np.abs(X)
        band = (f > 300) & (f < 8000)                # how noisy each frame is
        flat = (np.exp(np.log(A[:, band] + 1e-9).mean(1))
                / (A[:, band].mean(1) + 1e-9))
        breathy = np.clip((flat - 0.12) / 0.18, 0, 1)[:, None]
        hiss = np.clip((f - 1800) / 1400, 0, 1)[None]   # above ~2.5 kHz
        keep = np.maximum(breathy, hiss)             # these stay her own
        y = istft(A * (1 - keep) + X * keep, len(x), 1024, hop)
    else:
        X = stft(x)
        t = np.arange(len(x)) / SR
        tone = sum(np.sin(2 * np.pi * F0 * h * t) / h for h in range(1, 60)
                   if F0 * h < 11000)
        C = stft(tone + 0.25 * rng.normal(size=len(x)) * np.std(tone))
        y = istft(mouth_shape(X) * C / mouth_shape(C), len(x))
    return warm(y)


# ── the music under her ──
def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def pad(midi, dur, bright=0.5):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.zeros(n)
    for d in (-0.07, 0.0, 0.06):                  # three voices, slightly apart
        f = hz(midi) * 2 ** (d / 12)
        for h in range(1, 7):
            x += (np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6))
                  * bright ** (h - 1) / h)
    return x / 3


def bell(f0, dur=2.5):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = sum(a * np.sin(2 * np.pi * f0 * r * t) * np.exp(-t / (dur * d))
            for r, a, d in [(1, 1, 0.5), (2.76, 0.4, 0.25), (5.4, 0.2, 0.12)])
    return x * np.minimum(1, t / 0.002)


def rush(dur, lo, hi, rise=True):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = highpass(lowpass(rng.normal(size=n), hi), lo)
    e = (t / dur) ** 2 if rise else np.exp(-t / (0.3 * dur))
    return x * e * np.minimum(1, (dur - t) / 0.05) / np.abs(x).max()


def put(buf, t, x, pan=0.0, gain=1.0):
    i = int(t * SR)
    x = x[: max(0, len(buf) - i)]
    a = np.pi / 4 * (pan + 1)
    buf[i:i + len(x), 0] += x * np.cos(a) * gain
    buf[i:i + len(x), 1] += x * np.sin(a) * gain


def room(x, length=1.1, wet=0.16):
    """A small warm room: decaying noise, a little different on each side."""
    n = int(length * SR)
    t = np.arange(n) / SR
    out = np.zeros_like(x)
    for c in range(2):
        ir = lowpass(rng.normal(size=n), 4500) * np.exp(-t / (length / 6.9))
        ir[: int(0.009 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        size = 1 << int(np.ceil(np.log2(len(x) + n)))
        out[:, c] = np.fft.irfft(np.fft.rfft(x[:, c], size) * np.fft.rfft(ir, size),
                                 size)[: len(x)]
    return x * (1 - wet) + out * wet * 2.0


def envelope(x, win=0.02):
    k = int(win * SR)
    return np.sqrt(np.convolve(x ** 2, np.ones(k) / k, "same"))


def write(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1] if x.ndim > 1 else 1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def main(style=STYLE, tag=""):
    n = int(LENGTH * SR)
    voice = np.zeros(n)
    said, at = [], 0.0
    for name, words, gap in LINES:
        x = robot(say(name, words), style)
        on = np.flatnonzero(envelope(x) > 0.02)   # where the words really are
        at += gap - on[0] / SR
        i = int(at * SR)
        voice[i:i + len(x)] += x[: n - i]
        said.append([round(at + on[0] / SR, 3), round(at + on[-1] / SR, 3)])
        at += on[-1] / SR
    apart = round(said[-1][1] + APART, 3)
    voice *= 0.9 / np.abs(voice).max()

    music = np.zeros((n, 2))
    # the dots gather: a warm F major seventh, a shimmer rising under it
    swell = np.clip(np.arange(n) / SR / GATHER, 0, 1) ** 2
    chord = [(41, 0.0), (53, -0.3), (57, 0.3), (60, -0.15), (64, 0.2)]
    for m, p in chord:
        x = pad(m, LENGTH, 0.45)                         # it opens up as it grows
        x = lowpass(x, 900) * (1 - swell) + lowpass(x, 3500) * swell
        put(music, 0.0, x * (0.35 + 0.65 * swell), p, 0.05 if m > 41 else 0.08)
    put(music, 0.0, rush(GATHER, 1500, 9000) * 0.05)
    for k, m in enumerate([77, 81, 84, 88]):             # the painting is whole
        put(music, GATHER + 0.09 * k, bell(hz(m)), 0.5 * (k - 1.5), 0.05)
    # she comes apart: a soft rush, glints falling away
    put(music, apart - 0.05, rush(0.8, 600, 7000, rise=False) * 0.09)
    for k, m in enumerate([93, 88, 84, 81, 76, 72]):
        put(music, apart + 0.07 * k, bell(hz(m), 1.2), 0.6 * np.sin(2 * k), 0.035)

    # duck the music under her voice
    duck = 1 - 0.55 * np.clip(envelope(voice, 0.25) / 0.08, 0, 1)
    mix = music * duck[:, None]
    put(mix, 0.0, voice, 0.0, 1.0 / np.cos(np.pi / 4) * 0.5)
    mix = room(mix)
    fade = np.clip((LENGTH - np.arange(n) / SR) / 0.5, 0, 1)
    mix *= (fade * np.minimum(1, np.arange(n) / SR / 0.05))[:, None]
    mix *= 0.89 / np.abs(mix).max()

    write(OUT / f"monalisa_music{tag}.wav", mix)
    if tag:                                       # a trial: only the sound
        return
    write(OUT / "monalisa_voice.wav", voice)
    beats = [round(k * BEAT, 4) for k in range(int(LENGTH / BEAT) + 1)]
    (OUT / "monalisa_beats.json").write_text(json.dumps(
        {"vuruslar": beats, "said": said, "apart": apart}, indent=1),
        encoding="utf-8")
    print("said", said, "apart", apart)


if __name__ == "__main__":
    main()
