"""Key detection, YIN pitch tracking, scale snapping and pitch correction (numpy/scipy only).

Keys are strings "C major" .. "B minor" (sharps, English on disk); None means unknown.
"""
from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE

NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MODES = ("major", "minor")
KEYS = tuple(f"{n} {m}" for m in MODES for n in NOTES)
SCALE_STEPS = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}
CHROMATIC = "chromatic"

# Krumhansl-Kessler key profiles (probe-tone ratings), index 0 = tonic
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

KEY_SR = 12000          # analysis rate for chroma
KEY_MAX_S = 120.0       # analyse at most this much of the beat
CHROMA_FMIN, CHROMA_FMAX = 55.0, 2000.0

YIN_SR = 16000          # analysis rate for pitch tracking
YIN_HOP = 80            # 5 ms
YIN_WIN = 512           # 32 ms integration window
YIN_FMIN, YIN_FMAX = 70.0, 1000.0
YIN_THRESHOLD = 0.12
YIN_CHUNK = 2048        # frames per FFT batch
YIN_VOICED = 0.25       # cmnd minimum above this -> unvoiced
GATE_DB = -50.0         # frames quieter than this (RMS dBFS) are unvoiced
UNVOICED_PERIOD = 480   # PSOLA grain spacing (samples at 48 kHz) where there is no pitch


# ---- keys and scales ---------------------------------------------------------------

def parse_key(key: str | None) -> tuple[int, str] | None:
    """"A minor" -> (9, "minor"); None or unparsable -> None."""
    if not key:
        return None
    parts = str(key).split()
    if len(parts) != 2 or parts[0] not in NOTES or parts[1] not in MODES:
        return None
    return NOTES.index(parts[0]), parts[1]


def scale_classes(key: str | None) -> tuple[int, ...]:
    """Pitch classes allowed by a key; chromatic (all 12) for None, unknown or "chromatic"."""
    k = parse_key(key)
    if k is None:
        return tuple(range(12))
    tonic, mode = k
    return tuple(sorted((tonic + s) % 12 for s in SCALE_STEPS[mode]))


def hz_to_midi(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    out = np.full(f.shape, np.nan)
    ok = f > 0
    out[ok] = 69.0 + 12.0 * np.log2(f[ok] / 440.0)
    return out


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((np.asarray(m, dtype=float) - 69.0) / 12.0)


def snap(midi: np.ndarray, key: str | None) -> np.ndarray:
    """Nearest MIDI note (float in, integer-valued float out) whose pitch class is in the
    key's scale. NaN stays NaN."""
    m = np.asarray(midi, dtype=float)
    out = np.full(m.shape, np.nan)
    ok = np.isfinite(m)
    if not np.any(ok):
        return out
    classes = np.array(scale_classes(key))
    base = np.floor(m[ok] / 12.0) * 12.0
    # candidate notes in this octave and its neighbours
    cand = (base[:, None] + np.concatenate([classes - 12, classes, classes + 12])[None, :])
    idx = np.argmin(np.abs(cand - m[ok][:, None]), axis=1)
    out[ok] = cand[np.arange(len(idx)), idx]
    return out


# ---- key detection -------------------------------------------------------------------

def chroma(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """12-bin pitch-class energy profile (sums to 1) of mono or (n, ch) audio."""
    from scipy.signal import resample_poly, stft
    x = audio.mean(axis=1) if audio.ndim == 2 else audio
    x = np.asarray(x[: int(KEY_MAX_S * sr)], dtype=np.float64)
    if len(x) < sr // 4:
        return np.zeros(12)
    g = np.gcd(int(sr), KEY_SR)
    y = resample_poly(x, KEY_SR // g, int(sr) // g)
    f, _, z = stft(y, KEY_SR, nperseg=4096, noverlap=2048)
    mag = np.abs(z)
    band = (f >= CHROMA_FMIN) & (f <= CHROMA_FMAX)
    f, mag = f[band], mag[band]
    if mag.size == 0:
        return np.zeros(12)
    # per frame: log compression relative to the frame peak, so loud hits do not dominate
    peak = mag.max(axis=0, keepdims=True) + 1e-12
    w = np.log1p(100.0 * mag / peak)
    pc = np.round(hz_to_midi(f)).astype(int) % 12
    prof = np.zeros(12)
    np.add.at(prof, pc, w.sum(axis=1))
    s = prof.sum()
    return prof / s if s > 0 else prof


def detect_key(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str | None, float]:
    """(key, confidence) of the beat. Confidence = correlation of the best profile (-1..1);
    None if there is too little tonal energy."""
    c = chroma(audio, sr)
    if not np.any(c) or np.ptp(c) < 1e-3:
        return None, 0.0
    best, best_r = None, -2.0
    for mode, prof in (("major", KK_MAJOR), ("minor", KK_MINOR)):
        for t in range(12):
            r = float(np.corrcoef(c, np.roll(prof, t))[0, 1])
            if r > best_r:
                best, best_r = f"{NOTES[t]} {mode}", r
    return best, best_r


# ---- pitch tracking ------------------------------------------------------------------

def yin(audio: np.ndarray, sr: int = SAMPLE_RATE, fmin: float = YIN_FMIN,
        fmax: float = YIN_FMAX) -> tuple[np.ndarray, int]:
    """YIN f0 track. Returns (f0 Hz per frame, 0 = unvoiced; hop in samples at `sr`).
    Frame k is centred near sample k * hop of the input."""
    from scipy.signal import resample_poly
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    g = np.gcd(int(sr), YIN_SR)
    y = resample_poly(x, YIN_SR // g, int(sr) // g) if sr != YIN_SR else x
    hop_out = int(round(YIN_HOP * sr / YIN_SR))
    tau_min = int(YIN_SR / fmax)
    tau_max = int(np.ceil(YIN_SR / fmin)) + 1
    W = YIN_WIN
    L = W + tau_max
    n_frames = int(np.ceil(len(y) / YIN_HOP)) if len(y) else 0
    if n_frames == 0:
        return np.zeros(0), hop_out
    pad = np.concatenate([np.zeros(W // 2), y, np.zeros(L)])
    nfft = 1 << int(np.ceil(np.log2(2 * L)))
    taus = np.arange(tau_max)
    d = np.empty((n_frames, tau_max))
    e0 = np.empty(n_frames)
    for c0 in range(0, n_frames, YIN_CHUNK):  # chunks keep memory bounded on long takes
        c1 = min(c0 + YIN_CHUNK, n_frames)
        idx = np.arange(c0, c1)[:, None] * YIN_HOP + np.arange(L)[None, :]
        frames = pad[idx]                                    # (m, L)
        A = np.fft.rfft(frames[:, :W], nfft)
        B = np.fft.rfft(frames, nfft)
        r = np.fft.irfft(np.conj(A) * B, nfft)[:, :tau_max]  # r[tau] = sum_j x_j x_{j+tau}
        sq = np.concatenate([np.zeros((c1 - c0, 1)), np.cumsum(frames ** 2, axis=1)], axis=1)
        e = sq[:, W]
        e_tau = sq[:, taus + W] - sq[:, taus]
        d[c0:c1] = np.maximum(e[:, None] + e_tau - 2.0 * r, 0.0)
        e0[c0:c1] = e
    d[:, 0] = 0.0
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * np.arange(1, tau_max)[None, :] / np.maximum(cum, 1e-12)
    rms_db = 10 * np.log10(np.maximum(e0 / W, 1e-12))
    f0 = np.zeros(n_frames)
    for k in range(n_frames):
        if rms_db[k] < GATE_DB:
            continue
        c = cmnd[k]
        below = np.nonzero(c[tau_min:tau_max - 1] < YIN_THRESHOLD)[0]
        if len(below):
            t = tau_min + below[0]
            while t + 1 < tau_max - 1 and c[t + 1] < c[t]:
                t += 1
        else:
            t = tau_min + int(np.argmin(c[tau_min:tau_max - 1]))
            if c[t] > YIN_VOICED:
                continue
        if 1 <= t < tau_max - 1:  # parabolic interpolation
            a, b, cc = d[k, t - 1], d[k, t], d[k, t + 1]
            den = a - 2 * b + cc
            shift = 0.5 * (a - cc) / den if abs(den) > 1e-12 else 0.0
            tt = t + float(np.clip(shift, -1, 1))
        else:
            tt = float(t)
        f0[k] = YIN_SR / tt
    return f0, hop_out


# ---- pitch correction ----------------------------------------------------------------

def _smooth(x: np.ndarray, tau_frames: float) -> np.ndarray:
    """One-pole low-pass (forward only), time constant in frames; 0 = no smoothing."""
    if tau_frames <= 0:
        return x.copy()
    a = float(np.exp(-1.0 / tau_frames))
    from scipy.signal import lfilter
    zi = np.array([x[0] * a]) if len(x) else None
    return lfilter([1 - a], [1, -a], x, zi=zi)[0] if len(x) else x.copy()


def correction(f0: np.ndarray, hop: int, sr: int, key: str | None, strength: float,
               speed_ms: float) -> np.ndarray:
    """Pitch shift in semitones per frame (0 where unvoiced)."""
    midi = hz_to_midi(f0)
    voiced = np.isfinite(midi)
    if not np.any(voiced):
        return np.zeros(len(f0))
    target = snap(midi, key)
    # hold the last target through unvoiced gaps so the glide restarts from a sane value
    hold = target.copy()
    last = np.nan
    for i in range(len(hold)):
        if np.isfinite(hold[i]):
            last = hold[i]
        else:
            hold[i] = last
    first = np.nonzero(np.isfinite(hold))[0][0]
    hold[:first] = hold[first]
    tau = speed_ms / 1000.0 * sr / hop
    glide = _smooth(hold, tau)
    shift = np.where(voiced, (glide - midi) * float(strength), 0.0)
    return np.clip(np.nan_to_num(shift), -2.0, 2.0)


def psola(x: np.ndarray, period: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """TD-PSOLA: x (n,) or (channels, n); period and ratio per sample (n,). Same length out.

    Analysis marks are spaced one local period apart; synthesis marks one period/ratio
    apart; each synthesis mark copies the nearest analysis grain (Hann, two periods long).
    Overlap is normalized by the summed window, so level is kept."""
    mono = x.ndim == 1
    X = x[None, :] if mono else x
    n = X.shape[1]
    out = np.zeros_like(X, dtype=np.float64)
    wsum = np.zeros(n)
    if n == 0:
        return x.copy()
    # analysis marks
    marks = [0.0]
    while True:
        m = marks[-1] + max(float(period[min(int(marks[-1]), n - 1)]), 16.0)
        if m >= n:
            break
        marks.append(m)
    a = np.array(marks)
    s = 0.0
    windows: dict[int, np.ndarray] = {}
    while s < n:
        i = min(int(s), n - 1)
        p = max(float(period[i]), 16.0)
        P = int(round(p))
        k = int(np.clip(np.searchsorted(a, s), 0, len(a) - 1))
        if k > 0 and abs(a[k - 1] - s) < abs(a[k] - s):
            k -= 1
        c = int(round(a[k]))
        w = windows.get(P)
        if w is None:
            w = windows[P] = np.hanning(2 * P + 1)
        src0, src1 = c - P, c + P + 1
        dst0 = int(round(s)) - P
        # clip to valid ranges in both signals
        lo = max(0, -src0, -dst0)
        hi = min(2 * P + 1, n - src0, n - dst0)
        if hi > lo:
            ww = w[lo:hi]
            out[:, dst0 + lo: dst0 + hi] += X[:, src0 + lo: src0 + hi] * ww
            wsum[dst0 + lo: dst0 + hi] += ww
        s += p / max(float(ratio[i]), 1e-3)
    ok = wsum > 1e-3
    out[:, ok] /= wsum[ok]
    out[:, ~ok] = X[:, ~ok]
    out = out.astype(np.float32)
    return out[0] if mono else out


def tune(x: np.ndarray, sr: int = SAMPLE_RATE, key: str | None = None, strength: float = 0.8,
         speed_ms: float = 40.0) -> np.ndarray:
    """Pitch-correct x ((channels, n) or (n,)) towards the key's scale; same shape out."""
    if strength <= 0 or x.shape[-1] == 0:
        return x.astype(np.float32)
    mono_mix = x if x.ndim == 1 else x.mean(axis=0)
    f0, hop = yin(mono_mix, sr)
    shift = correction(f0, hop, sr, key, strength, speed_ms)
    n = x.shape[-1]
    t = np.arange(len(f0)) * hop
    pos = np.arange(n)
    f0_s = np.interp(pos, t, f0) if len(f0) else np.zeros(n)
    voiced = np.interp(pos, t, (f0 > 0).astype(float)) > 0.5 if len(f0) else np.zeros(n, bool)
    period = np.where(voiced & (f0_s > 0), sr / np.maximum(f0_s, 1.0), UNVOICED_PERIOD)
    ratio = 2.0 ** (np.interp(pos, t, shift) / 12.0) if len(f0) else np.ones(n)
    ratio = np.where(voiced, ratio, 1.0)
    return psola(np.asarray(x, dtype=np.float64), period, ratio)
