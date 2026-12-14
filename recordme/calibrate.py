"""Loopback latency calibration: play a chirp, record it, find the delay by cross-correlation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import SAMPLE_RATE
from .config import set_latency

MIN_CONFIDENCE = 8.0   # peak-to-background ratio of the correlation
MIN_LEVEL_DB = -40.0   # peak of the chirp as recorded; below this the mic did not hear it
MAX_DELAY_S = 0.5      # search window


@dataclass
class DelayResult:
    delay_samples: int
    confidence: float
    level_db: float = 0.0      # recorded chirp peak (dBFS) at the found delay

    @property
    def ok(self) -> bool:
        return self.reason is None

    @property
    def reason(self) -> str | None:
        """None when usable, "level" when the mic barely heard the chirp (muted mic or
        input gain at zero: correlation of near-silence can still look confident),
        "confidence" when the correlation peak is not distinct."""
        if self.level_db < MIN_LEVEL_DB:
            return "level"
        if self.confidence < MIN_CONFIDENCE:
            return "confidence"
        return None


def make_chirp(seconds: float = 0.3, f0: float = 300.0, f1: float = 8000.0,
               level: float = 0.5) -> np.ndarray:
    """Linear sweep with short fades; sharp autocorrelation peak."""
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    k = (f1 - f0) / seconds
    x = np.sin(2 * np.pi * (f0 * t + 0.5 * k * t * t))
    fade = int(0.01 * SAMPLE_RATE)
    w = np.ones(n)
    w[:fade] = np.linspace(0, 1, fade)
    w[-fade:] = np.linspace(1, 0, fade)
    return (level * x * w).astype(np.float32)


def estimate_delay(played: np.ndarray, recorded: np.ndarray,
                   max_delay: int = int(MAX_DELAY_S * SAMPLE_RATE)) -> DelayResult:
    """Delay (samples) of `played` inside `recorded` via FFT cross-correlation.

    Confidence = correlation peak / mean |correlation| away from the peak. Level = peak of
    `recorded` where the played signal is active, shifted by the found delay.
    """
    n = len(played) + len(recorded)
    nfft = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(recorded, nfft) * np.conj(np.fft.rfft(played, nfft)), nfft)
    corr = np.abs(corr[: min(max_delay, len(recorded)) + 1])
    peak = int(np.argmax(corr))
    mask = np.ones(len(corr), dtype=bool)
    mask[max(peak - 200, 0): peak + 200] = False
    background = float(np.mean(corr[mask])) if mask.any() else 0.0
    conf = float(corr[peak] / background) if background > 0 else 0.0
    active = np.flatnonzero(np.abs(played) > 0.1 * np.max(np.abs(played)))
    idx = active + peak
    idx = idx[idx < len(recorded)]
    lvl = float(np.max(np.abs(recorded[idx]))) if len(idx) else 0.0
    level_db = 20.0 * np.log10(lvl) if lvl > 1e-9 else -180.0
    return DelayResult(peak, conf, level_db)


def run_calibration(in_dev: int, out_dev: int, save: bool = True) -> DelayResult:
    """Play chirp on out_dev, record on in_dev. Mic must hear the headphones. Hardware."""
    import sounddevice as sd

    from .engine import play_record

    chirp = make_chirp()
    lead = int(0.5 * SAMPLE_RATE)
    tail = int(0.8 * SAMPLE_RATE)
    out = np.zeros(lead + len(chirp) + tail, dtype=np.float32)
    out[lead: lead + len(chirp)] = chirp
    rec = play_record(out, in_dev, out_dev)
    res = estimate_delay(out, rec)
    if res.ok and save:
        set_latency(sd.query_devices(in_dev)["name"], sd.query_devices(out_dev)["name"],
                    res.delay_samples, res.confidence)
    return res
