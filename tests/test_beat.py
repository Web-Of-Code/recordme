"""Offline checks: BPM detection, beat loading and click track timing (numpy/scipy, no librosa).
Run: pytest tests/test_beat.py, or python tests/test_beat.py"""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recordme import SAMPLE_RATE
from recordme.beat import click_track, detect_bpm, load_beat


def synth_beat(bpm: float, seconds: float = 16.0) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    kick = np.zeros(n, dtype=np.float32)
    t = np.arange(int(0.12 * SAMPLE_RATE)) / SAMPLE_RATE
    hit = (np.sin(2 * np.pi * 70 * t) * np.exp(-t * 25)).astype(np.float32)
    step = SAMPLE_RATE * 60.0 / bpm
    for i in range(int(seconds * bpm / 60)):
        p = int(i * step)
        kick[p : p + len(hit)] += hit[: n - p]
    return kick


@pytest.mark.parametrize("bpm", [75.0, 92.0, 120.0, 128.0, 140.0, 160.0])
def test_bpm_accuracy_synthetic(bpm):
    """Kick on every beat, and a full kit (hats, kick on 1, accent on 3) with a pickup."""
    from test_punch_loop import _drum_beat
    y = synth_beat(bpm)
    assert abs(detect_bpm(np.stack([y, y], 1)) - bpm) <= 1.0
    assert abs(detect_bpm(_drum_beat(bpm, int(0.37 * SAMPLE_RATE))) - bpm) <= 1.0


def test_bpm_silence_and_short():
    assert 70 <= detect_bpm(np.zeros((SAMPLE_RATE, 2), np.float32)) <= 180
    assert 70 <= detect_bpm(np.zeros((100, 2), np.float32)) <= 180


def test_load_beat_resamples_and_widens(tmp_path):
    sr = 44100
    t = np.arange(sr) / sr
    mono = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = tmp_path / "mono44k.wav"
    sf.write(path, mono, sr, subtype="PCM_16")
    y = load_beat(path)
    assert y.dtype == np.float32 and y.shape == (SAMPLE_RATE, 2)
    assert np.allclose(y[:, 0], y[:, 1])
    spec = np.abs(np.fft.rfft(y[:, 0] * np.hanning(len(y))))
    assert abs(np.argmax(spec) * SAMPLE_RATE / len(y) - 440) < 2
    assert 0.45 < np.abs(y[1000:-1000, 0]).max() < 0.55


def test_click_track_timing():
    ct = click_track(120, 4, SAMPLE_RATE * 3)
    step = SAMPLE_RATE // 2  # 120 BPM
    for i in range(4):
        assert np.abs(ct[i * step : i * step + 200]).max() > 0.3, i
        assert np.abs(ct[i * step + 3000 : (i + 1) * step - 100]).max() < 1e-6, i
    assert np.abs(ct[4 * step :]).max() == 0.0


def main() -> None:
    for bpm in (90, 120, 140):
        y = synth_beat(bpm)
        tmp = Path(__file__).with_name(f"_tmp_{bpm}.wav")
        sf.write(tmp, np.stack([y, y], 1), SAMPLE_RATE)
        got = detect_bpm(load_beat(tmp))
        tmp.unlink()
        print(f"bpm {bpm} -> {got}")
        assert abs(got - bpm) <= 2, (bpm, got)

    ct = click_track(120, 4, SAMPLE_RATE * 3)
    step = SAMPLE_RATE // 2  # 120 BPM
    for i in range(4):
        assert np.abs(ct[i * step : i * step + 200]).max() > 0.3, i
        assert np.abs(ct[i * step + 3000 : (i + 1) * step - 100]).max() < 1e-6, i
    assert np.abs(ct[4 * step :]).max() == 0.0
    print("OK")


if __name__ == "__main__":
    main()
