"""Hardware loopback test through VB-Audio Virtual Cable.

Playback goes to "CABLE Input" and is recorded back from "CABLE Output", so the real
WASAPI full-duplex path is exercised without a mic or speakers. Checks:
  - loopback calibration finds a sane latency with good confidence (not saved),
  - a short take recorded with that latency lines up with the beat and has no dropouts,
  - the take survives a 24-bit 48 kHz WAV write and read-back.
Run: python -m recordme hwtest   (tests/test_hw_vbcable.py skips when the cable is missing)
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE
from .calibrate import make_chirp

PLAY_HINT = "cable input"     # output device: what we play into
REC_HINT = "cable output"     # input device: what we record from
MAX_LATENCY_S = 0.2
# Take vs beat misalignment after latency compensation. VB-Cable's own buffering moves its
# round-trip latency by up to ~21 ms each time a stream opens (measured 4535-5539
# samples), so this is a sanity bound; the NT-USB measured within 1 ms run to run.
MAX_RESIDUAL_S = 0.025
TEST_BPM = 120.0


def find_cable() -> tuple[int | None, int | None]:
    """(input index of CABLE Output, output index of CABLE Input) on WASAPI, or None."""
    from .devices import list_devices
    inp = out = None
    for d in list_devices():
        name = d.name.lower()
        if inp is None and d.inputs and REC_HINT in name:
            inp = d.index
        if out is None and d.outputs and PLAY_HINT in name:
            out = d.index
    return inp, out


@dataclass
class HwReport:
    latency_samples: int = 0
    confidence: float = 0.0
    residual_samples: int = 0
    dropouts: int = 0
    take_peak_db: float = -120.0
    wav_rate: int = 0
    wav_subtype: str = ""
    wav_max_err: float = 1.0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def lines(self) -> list[str]:
        ms = 1000.0 / SAMPLE_RATE
        return [
            f"latency     {self.latency_samples} samples ({self.latency_samples * ms:.1f} ms), "
            f"confidence {self.confidence:.1f}",
            f"alignment   residual {self.residual_samples} samples "
            f"({self.residual_samples * ms:.2f} ms)",
            f"dropouts    {self.dropouts}",
            f"take peak   {self.take_peak_db:.1f} dBFS",
            f"wav         {self.wav_rate} Hz {self.wav_subtype}, max error "
            f"{self.wav_max_err:.2e}",
            "result      " + ("OK" if self.ok else "FAIL: " + "; ".join(self.problems)),
        ]


def probe_beat(seconds: float = 3.0) -> np.ndarray:
    """Stereo test beat: a chirp on every beat at TEST_BPM (sharp correlation peaks)."""
    n = int(seconds * SAMPLE_RATE)
    y = np.zeros(n, dtype=np.float32)
    c = make_chirp(0.1, level=0.4)
    step = SAMPLE_RATE * 60.0 / TEST_BPM
    for k in range(int(seconds * TEST_BPM / 60)):
        p = int(round(k * step))
        m = min(len(c), n - p)
        y[p:p + m] += c[:m]
    return np.stack([y, y], axis=1)


def lag(ref: np.ndarray, sig: np.ndarray, max_lag: int) -> int:
    """Signed lag of `ref` inside `sig` (positive = sig is late), within +-max_lag."""
    n = len(ref) + len(sig)
    nfft = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(sig, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)
    cand = np.concatenate([corr[nfft - max_lag:], corr[: max_lag + 1]])
    return int(np.argmax(np.abs(cand))) - max_lag


def run(in_dev: int, out_dev: int, seconds: float = 3.0,
        wav_dir: Path | None = None) -> HwReport:
    """Calibrate (unsaved), record a short take through the loopback, round-trip a WAV."""
    import soundfile as sf

    from .calibrate import run_calibration
    from .engine import record_take, save_wav

    rep = HwReport()
    cal = run_calibration(in_dev, out_dev, save=False)
    rep.latency_samples, rep.confidence = cal.delay_samples, cal.confidence
    if cal.reason == "level":
        rep.problems.append(f"calibration level {cal.level_db:.0f} dBFS too low (cable muted?)")
    elif not cal.ok:
        rep.problems.append(f"calibration confidence {cal.confidence:.1f} too low")
    if not 0 < cal.delay_samples < MAX_LATENCY_S * SAMPLE_RATE:
        rep.problems.append(f"latency {cal.delay_samples} samples out of range")

    beat = probe_beat(seconds)
    res = record_take(beat, TEST_BPM, in_dev, out_dev, count_in_bars=1,
                      latency_samples=cal.delay_samples)
    rep.dropouts, rep.take_peak_db = res.dropouts, res.peak_db
    vocal = res.vocal
    if res.dropouts:
        rep.problems.append(f"{res.dropouts} dropouts")
    if len(vocal) < len(beat) or res.peak_db < -40:
        rep.problems.append("take is short or silent (cable muted?)")
    else:
        rep.residual_samples = lag(beat[:, 0], vocal[: len(beat)], int(0.05 * SAMPLE_RATE))
        if abs(rep.residual_samples) > MAX_RESIDUAL_S * SAMPLE_RATE:
            rep.problems.append(f"take misaligned by {rep.residual_samples} samples")

    with tempfile.TemporaryDirectory() as tmp:
        path = save_wav(Path(wav_dir or tmp) / "hwtest_take.wav", vocal)
        info = sf.info(str(path))
        back, sr = sf.read(str(path), dtype="float64")
    rep.wav_rate, rep.wav_subtype = sr, info.subtype
    want = np.clip(vocal.astype(np.float64), -1.0, 1.0 - 2.0 ** -23)
    rep.wav_max_err = float(np.max(np.abs(back - want))) if len(back) == len(want) else 1.0
    if sr != SAMPLE_RATE or info.subtype != "PCM_24":
        rep.problems.append(f"wav is {sr} Hz {info.subtype}")
    if rep.wav_max_err > 2.0 ** -22:
        rep.problems.append(f"wav round trip error {rep.wav_max_err:.2e}")
    return rep
