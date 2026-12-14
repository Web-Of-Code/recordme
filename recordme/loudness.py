"""Loudness metering: ITU-R BS.1770-4 integrated loudness (LUFS) and true peak (dBTP).

Pure numpy/scipy (no extra dependency). Audio is float32 shaped (n,) or (n, channels);
channel weights are 1.0 (mono/stereo programme, no surround channels).
"""
from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE

BLOCK_S = 0.400          # gating block length
STEP_S = 0.100           # 75 % overlap
ABS_GATE = -70.0         # LUFS
REL_GATE = -10.0         # LU below the absolutely-gated loudness
OVERSAMPLE = 4           # true-peak oversampling factor


def _biquads(sr: int) -> np.ndarray:
    """K-weighting as two biquads (high shelf, then RLB high-pass) for any rate, as SOS.

    Coefficients come from the BS.1770 analog prototypes via the bilinear transform; at
    48 kHz they match the tabulated values of the standard."""
    # stage 1: high shelf (+4 dB above ~1.7 kHz)
    g, q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    k = np.tan(np.pi * fc / sr)
    vh = 10 ** (g / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    s1 = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
          1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    # stage 2: RLB high-pass (~38 Hz)
    q, fc = 0.5003270373238773, 38.13547087602444
    k = np.tan(np.pi * fc / sr)
    a0 = 1 + k / q + k * k
    s2 = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([s1, s2])


def _as_2d(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64)
    return x[:, None] if x.ndim == 1 else x


def integrated_loudness(audio: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Gated integrated loudness in LUFS; -inf if nothing passes the gates or the
    signal is shorter than one 400 ms block."""
    from scipy.signal import sosfilt
    x = _as_2d(audio)
    block, step = int(round(BLOCK_S * sr)), int(round(STEP_S * sr))
    if len(x) < block:
        return float("-inf")
    y = sosfilt(_biquads(sr), x, axis=0)
    # mean square per block and channel via a cumulative sum
    c = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(y * y, axis=0)])
    starts = np.arange(0, len(y) - block + 1, step)
    z = (c[starts + block] - c[starts]) / block          # (blocks, channels)
    power = z.sum(axis=1)                                 # channel weights 1.0
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(power)
    keep = lk > ABS_GATE
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10 * np.log10(power[keep].mean()) + REL_GATE
    keep &= lk > rel
    if not keep.any():
        return float("-inf")
    return float(-0.691 + 10 * np.log10(power[keep].mean()))


def true_peak(audio: np.ndarray) -> float:
    """Linear true peak: max |x| after 4x polyphase oversampling (and of x itself)."""
    from scipy.signal import resample_poly
    x = _as_2d(audio)
    if len(x) == 0:
        return 0.0
    up = resample_poly(x, OVERSAMPLE, 1, axis=0)
    return float(max(np.max(np.abs(up)), np.max(np.abs(x))))


def db(x: float) -> float:
    return float("-inf") if x <= 0 else float(20 * np.log10(x))


def true_peak_db(audio: np.ndarray) -> float:
    return db(true_peak(audio))
