"""Offscreen Qt smoke tests. Hardware recording is faked; real audio I/O is not exercised."""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from recordme import SAMPLE_RATE
from recordme.engine import TakeResult
from recordme.mixdown import mix_arrays
from recordme.session import new_session, open_session
from recordme.ui import app as ui


def _tone(n, amp=0.2, f=220):
    return (amp * np.sin(2 * np.pi * f * np.arange(n) / SAMPLE_RATE)).astype(np.float32)


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ui, "load_beat", lambda p: np.stack([_tone(SAMPLE_RATE * 2)] * 2, axis=1))
    monkeypatch.setattr(ui, "detect_bpm", lambda b: 100.0)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))
    played = []

    class FakePlayer:
        out_dev = None
        def play(self, audio): played.append(audio)
        def stop(self): pass
        def position(self): return None

    w = ui.MainWindow(tmp_path / "proj")
    w.player = FakePlayer()
    w.played = played
    # fake devices
    w.cmb_in.addItem("fake in", 1)
    w.cmb_out.addItem("fake out", 2)
    yield w
    w.timer.stop()
    w.close()


def wait(w, timeout=20):
    t0 = time.time()
    while w.jobs.active and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not w.jobs.active


def test_session_preset_backcompat_and_delete(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    for i in range(3):
        s.add_take("Lead", _tone(480 + i))
    s.set_preset("Lead", "Double")
    assert open_session(s.folder).preset_for("Lead") == "Double"
    assert open_session(s.folder).preset_for("Adlib") == "Adlib"
    # old session.json without "presets"
    import json
    d = json.loads(s.json_path.read_text())
    del d["presets"]
    s.json_path.write_text(json.dumps(d))
    assert open_session(s.folder).preset_for("Lead") == "Lead"
    # delete middle take: renumber + files follow
    s = open_session(s.folder)
    s.processed_path("Lead", 3).write_bytes(b"x")
    s.delete_take("Lead", 2)
    assert [t.file for _, _, t in s.list_takes("Lead")] == \
        ["Lead_Take_01_Raw.wav", "Lead_Take_02_Raw.wav"]
    assert sf.info(str(s.raw_path("Lead", 2))).frames == 482
    assert s.processed_path("Lead", 2).exists() and not (s.folder / "Lead_Take_03_Processed.wav").exists()
    assert not (s.folder / "Lead_Take_03_Raw.wav").exists()
    s.add_take("Lead", _tone(10))
    assert s.list_takes("Lead")[-1][1] == 3


def test_mix_uses_preset_name(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("recordme.mixdown.process_lane",
                        lambda lane, a, fx=True: seen.append(lane) or a)
    mix_arrays(None, [("Lead", _tone(100), 0.0, "Double"), ("Adlib", _tone(100), 0.0)], fx=True)
    assert seen == ["Double", "Adlib"]


def test_ui_full_flow(win, tmp_path, monkeypatch):
    win.load_beat_path(tmp_path / "beat.wav")
    wait(win)
    assert win.session is not None and win.spin_bpm.value() == 100.0
    win.spin_bpm.setValue(95.0)
    assert open_session(win.session.folder).bpm == 95.0
    assert "Lead" in [win.cmb_preset["Lead"].itemText(i) for i in range(win.cmb_preset["Lead"].count())]

    voice = _tone(SAMPLE_RATE, 0.3, 300)

    def fake_record(beat, bpm, i, o, bars, click, lat, stop, on_meter=None, max_seconds=None,
                    **kw):
        assert (i, o) == (1, 2) and bpm == 95.0 and len(beat) == SAMPLE_RATE * 2
        on_meter(0.5)
        return TakeResult(voice, -6.0, False, 0, 0)

    monkeypatch.setattr(ui, "record_take", fake_record)
    win.cmb_lane.setCurrentText("Lead")
    win._refresh_all()
    assert win.btn_rec.isEnabled()
    win.toggle_record()
    wait(win)
    assert win.session.list_takes("Lead") and win.selected() == ("Lead", 1)
    assert win.table.rowCount() == 1 and len(win.wave._audio) == len(voice)

    win.cmb_preset["Lead"].setCurrentText("Adlib")
    assert open_session(win.session.folder).preset_for("Lead") == "Adlib"
    win.table.cellWidget(0, 2).setValue(-3.0)
    assert open_session(win.session.folder).lanes["Lead"][0].gain_db == -3.0

    win.play_selected(processed=True)  # not processed yet -> no play
    assert not win.played
    win.process(selected_only=True)
    wait(win)
    assert win.session.processed_path("Lead", 1).exists() and win.last_error == ""
    assert win.table.item(0, 4).text() == "yes"
    win.play_selected(processed=True)
    win.play_selected(processed=False)
    win.chk_with_beat.setChecked(True)
    win.play_selected(processed=True)
    assert len(win.played) == 3 and win.played[2].ndim == 2

    win.mix()
    wait(win)
    assert (win.session.folder / "Master_FullSong.wav").exists() and win.last_error == ""
    win.play_master()
    assert len(win.played) == 4

    monkeypatch.setattr(win, "confirm", lambda t: True)
    win.delete_take("Lead", 1)
    assert win.table.rowCount() == 0


def test_meter_and_waveform(qapp):
    from recordme.ui.widgets import LevelMeter, peaks
    m = LevelMeter()
    m.feed(0.5)
    assert -7 < m.level_db < -5 and not m.clipped
    m.feed(1.0)
    assert m.clipped
    pk = peaks(np.array([0, 0.5, -1.0, 0.1], dtype=np.float32), 2)
    assert list(pk) == [0.5, 1.0]
