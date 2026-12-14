"""VB-Audio Virtual Cable loopback test (Phase G).

test_vbcable_hardware runs the real WASAPI path through the cable and skips when the cable
is not installed. The other tests check the same code offline with a fake loopback stream.
"""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from recordme import SAMPLE_RATE as SR, engine, hwtest
from recordme.devices import Device

FLAGS = SimpleNamespace(input_overflow=False, input_underflow=False, output_underflow=False,
                        output_overflow=False)


def _loopback_stream(delay: int):
    """sd.Stream stand-in: the input hears the output channel 0, `delay` samples later
    (delay must be at least one block)."""

    class Loopback:
        latency = (0.0, 0.0)

        def __init__(self, callback, finished_callback, **kw):
            self.cb, self.fin = callback, finished_callback

        def __enter__(self):
            def run():
                hist = np.zeros(0, dtype=np.float32)
                out = np.zeros((engine.BLOCK, 2), dtype=np.float32)
                pos = 0
                try:
                    while True:
                        blk = np.zeros((engine.BLOCK, 1), dtype=np.float32)
                        idx = np.arange(pos, pos + engine.BLOCK) - delay
                        ok = (idx >= 0) & (idx < len(hist))
                        blk[ok, 0] = hist[idx[ok]]
                        self.cb(blk, out, engine.BLOCK, None, FLAGS)
                        hist = np.concatenate([hist, out[:, 0]])
                        pos += engine.BLOCK
                        time.sleep(0.0005)
                except engine.sd.CallbackStop:
                    pass
                self.fin()
            threading.Thread(target=run, daemon=True).start()
            return self

        def __exit__(self, *a):
            return False

    return Loopback


def test_find_cable(monkeypatch):
    devs = [Device(3, "Speakers (Realtek(R) Audio)", 0, 2, 48000.0),
            Device(7, "CABLE Output (VB-Audio Virtual Cable)", 2, 0, 48000.0),
            Device(9, "CABLE Input (VB-Audio Virtual Cable)", 0, 2, 48000.0)]
    monkeypatch.setattr("recordme.devices.list_devices", lambda: devs)
    assert hwtest.find_cable() == (7, 9)
    monkeypatch.setattr("recordme.devices.list_devices", lambda: devs[:1])
    assert hwtest.find_cable() == (None, None)


def test_lag_signed():
    ref = hwtest.probe_beat(1.0)[:, 0]
    late = np.concatenate([np.zeros(37, np.float32), ref])[: len(ref)]
    assert hwtest.lag(ref, late, 500) == 37
    assert hwtest.lag(late, ref, 500) == -37


def test_run_offline_loopback(monkeypatch, tmp_path):
    delay = 1234
    monkeypatch.setattr(engine.sd, "Stream", _loopback_stream(delay))
    monkeypatch.setattr(engine.sd, "WasapiSettings", lambda **k: None)
    rep = hwtest.run(0, 1, seconds=2.0, wav_dir=tmp_path)
    assert rep.ok, rep.lines()
    assert rep.latency_samples == delay and rep.confidence > 8
    assert abs(rep.residual_samples) <= 1 and rep.dropouts == 0
    assert rep.wav_rate == SR and rep.wav_subtype == "PCM_24" and rep.wav_max_err < 2 ** -22
    assert (tmp_path / "hwtest_take.wav").exists()


def test_run_flags_misalignment(monkeypatch, tmp_path):
    """A take recorded with the wrong latency is reported, not passed."""
    monkeypatch.setattr(engine.sd, "Stream", _loopback_stream(2400))
    monkeypatch.setattr(engine.sd, "WasapiSettings", lambda **k: None)
    import recordme.calibrate as cal  # run() imports run_calibration from here on each call
    monkeypatch.setattr(cal, "run_calibration",
                        lambda i, o, save=True: cal.DelayResult(600, 50.0))
    rep = hwtest.run(0, 1, seconds=2.0, wav_dir=tmp_path)
    assert not rep.ok and rep.residual_samples == 1800
    assert any("misaligned" in p for p in rep.problems)


@pytest.mark.skipif(hwtest.find_cable()[0] is None or hwtest.find_cable()[1] is None,
                    reason="VB-Audio Virtual Cable not installed (CABLE Input/Output)")
def test_vbcable_hardware(tmp_path):
    inp, out = hwtest.find_cable()
    rep = hwtest.run(inp, out, seconds=3.0, wav_dir=tmp_path)
    print("\n".join(rep.lines()))
    assert rep.ok, rep.lines()
