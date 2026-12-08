"""Quiet bossa nova background, synthesized here (no samples, no licences).

    python3 video/music.py <seconds> <out.wav>

Nylon guitar: Karplus-Strong plucks (a filtered noise burst in a delay loop).
Pattern: thumb bass on 1 and the "and" of 2, syncopated chords, a soft shaker
and a rim click. An original ii-V-I progression in C, 130 bpm, 8 bars, looped
with small random variations from a fixed seed (same file every run).
"""
import sys
import numpy as np
from scipy.signal import lfilter
import soundfile as sf

SR = 44100
BPM = 130
S16 = 60 / BPM / 4  # one sixteenth in seconds
rng = np.random.default_rng(2026)

def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)

_cache = {}
def pluck(midi, dur=2.2, bright=0.5):
    key = (midi, dur, bright)
    if key not in _cache:
        n = int(SR / hz(midi))
        burst = rng.uniform(-1, 1, n)
        burst = lfilter([bright], [1, bright - 1], burst)  # soften the attack
        x = np.zeros(int(SR * dur)); x[:n] = burst
        a = 0.996
        den = np.zeros(n + 2); den[0] = 1; den[n] = -a / 2; den[n + 1] = -a / 2
        y = lfilter([1], den, x)
        y *= np.exp(-np.arange(len(y)) / (SR * 0.9))
        _cache[key] = y / (np.abs(y).max() + 1e-9)
    return _cache[key]

# chords as MIDI notes: bass, then a four note voicing
PROG = [
    (38, [53, 57, 60, 64]),  # Dm9
    (43, [53, 57, 59, 64]),  # G13
    (36, [52, 55, 59, 62]),  # Cmaj9
    (36, [52, 55, 59, 62]),
    (40, [50, 55, 59, 62]),  # Em7
    (45, [49, 55, 58, 64]),  # A7(b9)
    (38, [53, 57, 60, 64]),  # Dm9
    (43, [53, 56, 59, 65]),  # G7(b13)
]
CHORD_HITS = [[0, 3, 6, 10, 12], [2, 5, 8, 12, 14]]  # sixteenths, two bar types
BASS_HITS = [0, 6, 8, 14]

def add(buf, sig, t, gain):
    i = max(0, int(t * SR))
    if i >= len(buf):
        return
    j = min(len(buf), i + len(sig))
    buf[i:j] += gain * sig[: j - i]

def render(seconds):
    total = int(seconds * SR) + SR
    gtr, perc = np.zeros(total), np.zeros(total)
    bar_len = 16 * S16
    nbars = int(seconds / bar_len) + 1
    shaker = rng.uniform(-1, 1, int(0.06 * SR)) * np.exp(-np.linspace(0, 8, int(0.06 * SR)))
    shaker = lfilter([1, -1], [1, -0.6], shaker)  # high-pass: just air
    click = np.sin(2 * np.pi * 1800 * np.arange(int(0.02 * SR)) / SR) * np.exp(-np.linspace(0, 12, int(0.02 * SR)))
    for b in range(nbars):
        t0 = b * bar_len
        bass, voicing = PROG[b % len(PROG)]
        for k, s in enumerate(BASS_HITS):
            note = bass if k % 2 == 0 else bass + 7
            add(gtr, pluck(note, 1.6, 0.3), t0 + s * S16 + rng.normal(0, 0.004), 0.55)
        for s in CHORD_HITS[b % 2]:
            t = t0 + s * S16 + rng.normal(0, 0.006)
            for v, note in enumerate(voicing):  # a quick strum, low to high
                add(gtr, pluck(note, 1.2, 0.55), t + v * 0.008, 0.18 * rng.uniform(0.8, 1.0))
        for s in range(16):
            add(perc, shaker, t0 + s * S16, 0.05 if s % 4 else 0.09)
        for s in (0, 3, 6, 10, 12) if b % 2 == 0 else (2, 4, 8, 11):
            add(perc, click, t0 + s * S16, 0.06)
    mix = gtr + perc
    # small room: convolve with a short decaying noise tail
    ir = rng.normal(0, 1, int(0.5 * SR)) * np.exp(-np.linspace(0, 9, int(0.5 * SR)))
    ir[0] = 6
    wet = np.convolve(mix, ir / np.abs(ir).sum() * 6)[: len(mix)]
    out = mix * 0.75 + wet * 0.25
    out = out[: int(seconds * SR)]
    fade = int(3 * SR)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out / np.abs(out).max() * 0.9

if __name__ == "__main__":
    sf.write(sys.argv[2], render(float(sys.argv[1])), SR)
