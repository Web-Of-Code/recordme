"""Beat loading, BPM detection, click generation. numpy/scipy only (no librosa)."""
from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import SAMPLE_RATE

AN_SR = 24000          # analysis rate
AN_HOP = 256           # ~10.7 ms per onset frame
AN_FFT = 1024
LOW_HZ = 150.0         # kick band for the downbeat
ONSET_LAG_S = 0.012    # flux peaks this much before the true onset (window lead)


def load_beat(path: str | Path) -> np.ndarray:
    """Load a wav/mp3/flac as float32 stereo (n, 2) at SAMPLE_RATE."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    elif y.shape[1] > 2:
        y = y[:, :2]
    y = resample(y, sr, SAMPLE_RATE)
    return np.ascontiguousarray(y, dtype=np.float32)


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling along axis 0 (no-op when the rates match)."""
    if sr_in == sr_out or len(y) == 0:
        return y
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(y, sr_out // g, sr_in // g, axis=0).astype(np.float32)


def _onsets(mono: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(full-band onset envelope, low-band onset envelope, frames per second).

    Spectral flux of the log-magnitude STFT at AN_SR, half-wave rectified. Frame j is
    centred on analysis sample j*AN_HOP."""
    x = resample(np.asarray(mono, dtype=np.float32), SAMPLE_RATE, AN_SR)
    fps = AN_SR / AN_HOP
    if len(x) < AN_FFT:
        return np.zeros(1), np.zeros(1), fps
    x = np.pad(x, AN_FFT // 2)
    n = 1 + (len(x) - AN_FFT) // AN_HOP
    win = np.hanning(AN_FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(AN_FFT, 1 / AN_SR)
    low_bins = freqs <= LOW_HZ
    full = np.zeros(n)
    low = np.zeros(n)
    prev = None
    for b0 in range(0, n, 2048):           # batches keep memory flat on long beats
        b1 = min(n, b0 + 2048)
        idx = np.arange(b0, b1)[:, None] * AN_HOP + np.arange(AN_FFT)
        lin = np.abs(np.fft.rfft(x[idx] * win, axis=1))
        lin = np.vstack([prev if prev is not None else lin[:1], lin])
        d = np.maximum(np.diff(np.log1p(1000.0 * lin), axis=0), 0.0)
        full[b0:b1] = d.sum(axis=1)
        # linear magnitude here: broadband hats barely register, kicks dominate
        low[b0:b1] = np.maximum(np.diff(lin[:, low_bins], axis=0), 0.0).sum(axis=1)
        prev = lin[-1:]
    return full, low, fps


def _autocorr(env: np.ndarray) -> np.ndarray:
    e = env - env.mean()
    nfft = 1 << (2 * len(e) - 1).bit_length()
    f = np.fft.rfft(e, nfft)
    ac = np.fft.irfft(f * np.conj(f), nfft)[: len(e)]
    return ac / ac[0] if ac[0] > 0 else ac


def _interp(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.interp(x, np.arange(len(a)), a, right=0.0)


def tempo_from_envelope(env: np.ndarray, fps: float, lo: float = 60.0,
                        hi: float = 200.0, prior_bpm: float = 120.0) -> float:
    """BPM from an onset envelope: autocorrelation comb with a log-normal tempo prior."""
    if len(env) < 4 or not np.any(env > 0):
        return 120.0
    # smooth ~2 frames so peaks between integer lags are not undercounted
    ac = _autocorr(np.convolve(env, np.hanning(7), mode="same"))
    bpms = np.arange(lo, hi + 1e-9, 0.05)
    lags = 60.0 * fps / bpms
    prior = np.exp(-0.5 * (np.log2(bpms / prior_bpm) / 1.0) ** 2)
    coarse = bpms[int(np.argmax(_interp(ac, lags) * prior))]
    # refine: comb over the first harmonics of the lag, within +-3% of the coarse pick
    near = (bpms > coarse * 0.97) & (bpms < coarse * 1.03)
    comb = sum(_interp(ac, k * lags[near]) for k in (1, 2, 3, 4))
    return float(bpms[near][int(np.argmax(comb))])


def detect_bpm(beat: np.ndarray) -> float:
    """Estimate tempo. Folded into 70-180 BPM to avoid half/double-time picks."""
    mono = beat.mean(axis=1) if beat.ndim == 2 else beat
    env, _, fps = _onsets(mono)
    bpm = tempo_from_envelope(env, fps)
    while bpm < 70:
        bpm *= 2
    while bpm > 180:
        bpm /= 2
    return round(bpm, 1)


def make_click(accent: bool) -> np.ndarray:
    """Short decaying sine click, mono float32."""
    n = int(0.04 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    freq = 1600.0 if accent else 1000.0
    return (0.6 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 90)).astype(np.float32)


def click_track(bpm: float, beats: int, total_len: int, start: int = 0) -> np.ndarray:
    """Mono click track: `beats` clicks from `start`, accent every 4th, padded to total_len."""
    out = np.zeros(total_len, dtype=np.float32)
    step = SAMPLE_RATE * 60.0 / bpm
    for b in range(beats):
        pos = start + int(round(b * step))
        if pos >= total_len:
            break
        c = make_click(b % 4 == 0)
        end = min(pos + len(c), total_len)
        out[pos:end] += c[: end - pos]
    return out


# ---- bar grid -------------------------------------------------------------------

def beat_samples(bpm: float) -> float:
    return SAMPLE_RATE * 60.0 / bpm


def bar_samples(bpm: float) -> int:
    """Length of one 4/4 bar in samples."""
    return int(round(4 * beat_samples(bpm)))


def bar_start(bar: int, bpm: float, offset: int = 0) -> int:
    """Sample where 1-based `bar` starts. Bar 1 starts at sample 0 so pickups are kept;
    later bars sit on the downbeat grid (first downbeat at `offset`)."""
    if bar <= 1:
        return 0
    return int(round(offset + (bar - 1) * 4 * beat_samples(bpm)))


def bar_end(bar: int, bpm: float, offset: int = 0) -> int:
    """Sample just after 1-based `bar` ends."""
    return int(round(offset + bar * 4 * beat_samples(bpm)))


def n_bars(n_samples: int, bpm: float, offset: int = 0) -> int:
    """Number of bars (the last one may be partial) in a beat of n_samples."""
    return max(1, int(np.ceil((n_samples - offset) / (4 * beat_samples(bpm)))))


def grid_clicks(bpm: float, offset: int, t0: int, t1: int) -> np.ndarray:
    """Mono clicks for beat-time samples [t0, t1) on the grid offset + k*beat; accent k%4==0.

    t0 may be negative (count-in before the beat starts)."""
    out = np.zeros(max(t1 - t0, 0), dtype=np.float32)
    step = beat_samples(bpm)
    k = int(np.ceil((t0 - offset) / step))
    while True:
        pos = int(round(offset + k * step)) - t0
        if pos >= len(out):
            break
        if pos >= 0:
            c = make_click(k % 4 == 0)
            end = min(pos + len(c), len(out))
            out[pos:end] += c[: end - pos]
        k += 1
    return out


def detect_downbeat(beat: np.ndarray, bpm: float) -> int:
    """Sample (0 <= x < one bar) of the first downbeat.

    Beat phase: the phase of a comb at the beat period that collects the most onset energy.
    Bar phase: of the four beats in a bar, the one with the most low-band (kick) onset
    energy."""
    mono = beat.mean(axis=1) if beat.ndim == 2 else beat
    env, low, fps = _onsets(mono)
    period = beat_samples(bpm)
    bar = 4 * period
    pf = period / SAMPLE_RATE * fps            # beat period in onset frames
    if len(env) < 2 * pf or not np.any(env > 0):
        return 0
    ks = np.arange(0, len(env) / pf)
    phases = np.arange(0, pf, 0.1)
    score = [_interp(env, ph + ks * pf).sum() for ph in phases]
    phase = (float(phases[int(np.argmax(score))]) / fps + ONSET_LAG_S) * SAMPLE_RATE
    scores = []
    for j in range(4):
        pos = (phase + j * period + np.arange(0, len(mono), bar)) / SAMPLE_RATE * fps
        pos = pos[pos < len(low)]
        scores.append(float(_interp(low, pos).mean()) if len(pos) else 0.0)
    return int(round((phase + int(np.argmax(scores)) * period) % bar))
