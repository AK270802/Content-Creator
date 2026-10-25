"""
Procedurally generated audio — original, licence-free sound.

Used as a clearly-labelled fallback when no licensed track / sound effect is
available, so an edit never silently borrows unlicensed audio. The rhythm bed
is a simple drum + bass + pad loop at a chosen BPM and energy; the sound
effects are synthesised whooshes, impacts, risers, pops and clicks.
"""

from __future__ import annotations

import wave

import numpy as np

RATE = 44100


def _write_wav(path: str, audio: np.ndarray, rate: int = RATE) -> None:
    audio = np.clip(audio, -1.0, 1.0)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    pcm = (audio * 32767 * 0.95).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def _env(n: int, attack: float, decay: float, rate: int = RATE) -> np.ndarray:
    t = np.arange(n) / rate
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    return a * np.exp(-np.maximum(t - attack, 0) / max(decay, 1e-4))


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1, 1, n)


def _lowpass(x: np.ndarray, alpha: float) -> np.ndarray:
    """Vectorised moving-average low-pass; alpha in (0,1], smaller = darker."""
    width = max(1, int(round(1.0 / max(alpha, 1e-3))))
    if width == 1 or x.size == 0:
        return x
    return np.convolve(x, np.ones(width) / width, mode="same")


# ── sound effects ───────────────────────────────────────────────────────────

def synth_sfx(kind: str, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "whoosh":
        n = int(RATE * 0.6)
        t = np.linspace(0, 1, n)
        sweep = _noise(n, rng)
        # band sweep: high-pass-ish by differencing, amplitude bell
        sweep = np.diff(np.concatenate([[0], sweep])) * 0.5 + _lowpass(sweep, 0.08) * 0.8
        return sweep * np.sin(np.pi * t) ** 2 * 0.8
    if kind in ("impact", "boom"):
        n = int(RATE * (0.9 if kind == "boom" else 0.45))
        t = np.arange(n) / RATE
        f = 55 * np.exp(-t * 6) + 38
        body = np.sin(2 * np.pi * np.cumsum(f) / RATE) * _env(n, 0.002, 0.25 if kind == "boom" else 0.12)
        click = _lowpass(_noise(n, rng), 0.3) * _env(n, 0.0005, 0.015)
        return np.tanh(1.6 * (body + 0.5 * click))
    if kind == "riser":
        n = int(RATE * 1.6)
        t = np.arange(n) / RATE
        f = 200 + 1400 * (t / t[-1]) ** 2
        tone = np.sin(2 * np.pi * np.cumsum(f) / RATE) * 0.35
        air = _lowpass(_noise(n, rng), 0.25) * 0.5
        return (tone + air) * (t / t[-1]) ** 1.5
    if kind == "swell":
        n = int(RATE * 2.0)
        t = np.arange(n) / RATE
        chord = sum(np.sin(2 * np.pi * f * t) for f in (220, 277.2, 329.6)) / 3
        return chord * np.sin(np.pi * t / t[-1]) ** 2 * 0.6
    if kind == "pop":
        n = int(RATE * 0.12)
        t = np.arange(n) / RATE
        f = 900 * np.exp(-t * 30) + 300
        return np.sin(2 * np.pi * np.cumsum(f) / RATE) * _env(n, 0.001, 0.03)
    if kind == "click":
        n = int(RATE * 0.04)
        return _lowpass(_noise(n, rng), 0.6) * _env(n, 0.0003, 0.006)
    if kind == "drop":
        n = int(RATE * 0.8)
        t = np.arange(n) / RATE
        f = 600 * np.exp(-t * 5) + 40
        return np.sin(2 * np.pi * np.cumsum(f) / RATE) * _env(n, 0.003, 0.3)
    if kind == "ambience":
        n = int(RATE * 4.0)
        return _lowpass(_noise(n, rng), 0.02) * 0.6
    raise ValueError(f"unknown sfx kind {kind}")


def write_sfx(path: str, kind: str, seed: int = 7) -> str:
    _write_wav(path, synth_sfx(kind, seed))
    return path


# ── rhythm bed ──────────────────────────────────────────────────────────────

_PROGRESSIONS = {
    "dark": [(110.0, "m"), (87.31, "M"), (65.41, "M"), (98.0, "M")],      # Am F C G-ish (low)
    "bright": [(130.81, "M"), (98.0, "M"), (110.0, "m"), (87.31, "M")],   # C G Am F
    "calm": [(146.83, "m"), (116.54, "M"), (174.61, "M"), (130.81, "M")],
}


def _chord(root: float, quality: str, t: np.ndarray) -> np.ndarray:
    third = root * (1.1892 if quality == "m" else 1.2599)
    fifth = root * 1.4983
    return (np.sin(2 * np.pi * root * t) + np.sin(2 * np.pi * third * t) * 0.8 +
            np.sin(2 * np.pi * fifth * t) * 0.7) / 2.5


def synth_bed(duration: float, bpm: float, energy: float, mood: str = "bright", seed: int = 11) -> np.ndarray:
    """Drum + bass + pad loop. Energy 0-1 controls drum density and drive."""
    rng = np.random.default_rng(seed)
    n = int(RATE * (duration + 1.0))
    out = np.zeros(n)
    beat = 60.0 / bpm
    kick = synth_sfx("impact", seed) * 0.9
    hat_n = int(RATE * 0.05)
    hat = np.diff(np.concatenate([[0], _noise(hat_n, rng)])) * _env(hat_n, 0.0005, 0.012) * 0.35
    snare_n = int(RATE * 0.2)
    snare = (_noise(snare_n, rng) * 0.7 + np.sin(2 * np.pi * 190 * np.arange(snare_n) / RATE) * 0.4) * _env(snare_n, 0.001, 0.06)

    def place(sample: np.ndarray, at: float, gain: float) -> None:
        i = int(at * RATE)
        if i >= n:
            return
        j = min(n, i + sample.size)
        out[i:j] += sample[: j - i] * gain

    t = 0.0
    k = 0
    while t < duration + 0.5:
        bar_pos = k % 4
        if energy > 0.15 or bar_pos == 0:
            place(kick, t, 0.9 if bar_pos in (0, 2) or energy > 0.6 else 0.0)
        if energy > 0.35 and bar_pos in (1, 3):
            place(snare, t, 0.55)
        if energy > 0.25:
            place(hat, t + beat / 2, 0.6)
            if energy > 0.7:
                place(hat, t + beat / 4, 0.35)
                place(hat, t + 3 * beat / 4, 0.35)
        t += beat
        k += 1

    prog = _PROGRESSIONS.get(mood, _PROGRESSIONS["bright"])
    bar = 4 * beat
    tt = np.arange(n) / RATE
    pad = np.zeros(n)
    bass = np.zeros(n)
    for b in range(int(duration / bar) + 2):
        root, q = prog[b % len(prog)]
        i0, i1 = int(b * bar * RATE), min(n, int((b + 1) * bar * RATE))
        if i0 >= n:
            break
        seg_t = tt[i0:i1] - tt[i0]
        fade = np.minimum(1, np.minimum(seg_t / 0.05, (seg_t[-1] - seg_t + 1e-3) / 0.05)) if seg_t.size else seg_t
        pad[i0:i1] = _chord(root * 2, q, tt[i0:i1]) * fade
        bass[i0:i1] = np.sin(2 * np.pi * root / 2 * tt[i0:i1]) * fade
    pad = _lowpass(pad, 0.12)
    mix = out * (0.5 + 0.5 * energy) + pad * (0.35 - 0.15 * energy) + bass * (0.25 + 0.2 * energy)
    # gentle fade in/out
    fi = int(RATE * 0.5)
    mix[:fi] *= np.linspace(0, 1, fi)
    mix[-fi:] *= np.linspace(1, 0, fi)
    peak = np.max(np.abs(mix)) or 1.0
    return np.tanh(1.2 * mix / peak) * 0.8


def write_bed(path: str, duration: float, bpm: float, energy: float, mood: str = "bright") -> str:
    _write_wav(path, synth_bed(duration, bpm, energy, mood))
    return path
