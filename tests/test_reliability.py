"""Phase A reliability: partial-take streaming, dropouts, trash/undo, project reuse, close."""
import os
import threading
import time
from datetime import datetime

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf

from recordme import SAMPLE_RATE, engine
from recordme.config import add_recent, get_recent
from recordme.engine import TakeResult, read_partial
from recordme.session import PARTIAL, TRASH, find_project, new_session, open_session


def _tone(n, amp=0.1):
    return (amp * np.sin(2 * np.pi * 220 * np.arange(n) / SAMPLE_RATE)).astype(np.float32)


# ---- engine ---------------------------------------------------------------------

class _Flags:
    def __init__(self, xrun=False):
        self.input_overflow = xrun
        self.input_underflow = False
        self.output_underflow = False
        self.output_overflow = False


def _fake_stream(mic: np.ndarray, xrun_blocks=()):
    """sd.Stream stand-in: feeds `mic` through the callback in BLOCK chunks on a thread."""

    class FakeStream:
        latency = (0.0, 0.0)

        def __init__(self, callback, finished_callback, **kw):
            self.cb, self.fin = callback, finished_callback

        def __enter__(self):
            def run():
                pos, k = 0, 0
                out = np.zeros((engine.BLOCK, 2), dtype=np.float32)
                try:
                    while True:
                        blk = np.zeros((engine.BLOCK, 1), dtype=np.float32)
                        chunk = mic[pos:pos + engine.BLOCK]
                        blk[: len(chunk), 0] = chunk
                        self.cb(blk, out, engine.BLOCK, None, _Flags(k in xrun_blocks))
                        pos += engine.BLOCK
                        k += 1
                        time.sleep(0.002)
                except engine.sd.CallbackStop:
                    pass
                self.fin()
            threading.Thread(target=run, daemon=True).start()
            return self

        def __exit__(self, *a):
            return False

    return FakeStream


def test_record_take_streams_partial_and_counts_dropouts(tmp_path, monkeypatch):
    n_beat = engine.BLOCK * 40
    beat = np.zeros((n_beat, 2), dtype=np.float32)
    bpm = 120.0
    count_in = int(round(4 * SAMPLE_RATE * 60 / bpm))
    mic = _tone(count_in + n_beat + engine.BLOCK, 0.3)
    monkeypatch.setattr(engine.sd, "Stream", _fake_stream(mic, xrun_blocks=(2, 5)))
    monkeypatch.setattr(engine.sd, "WasapiSettings", lambda **kw: None)
    part = tmp_path / "_partial" / "Lead_x.raw"
    res = engine.record_take(beat, bpm, 0, 1, 1, False, 100, partial_path=part,
                             partial_meta={"lane": "Lead"})
    assert res.dropouts == 2
    raw, meta = read_partial(part)
    assert meta["lane"] == "Lead" and meta["count_in_samples"] == count_in
    assert meta["latency_samples"] == 100
    total = count_in + n_beat + 100  # latency tail so the take covers the whole beat
    assert len(raw) == total and np.allclose(raw, mic[:total])
    assert len(res.vocal) == n_beat and np.allclose(res.vocal, mic[count_in + 100: total])


def test_partial_survives_mid_take(tmp_path):
    """The writer flushes while the take is still running (crash safety)."""
    rec = _tone(48000)
    state = {"pos": 0}
    done = threading.Event()
    part = tmp_path / "p.raw"
    t = engine._start_partial_writer(part, rec, state, done, {"lane": "Adlib"})
    state["pos"] = 24000
    time.sleep(engine.FLUSH_S * 4)
    assert part.stat().st_size == 24000 * 4  # on disk before the take ends
    state["pos"] = 48000
    done.set()
    t.join()
    assert np.allclose(np.fromfile(part, dtype=np.float32), rec)


# ---- session --------------------------------------------------------------------

def test_delete_moves_to_trash_and_restore_renumbers(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    for i in range(3):
        s.add_take("Lead", _tone(480 + i))
    s.processed_path("Lead", 2).write_bytes(b"p2")
    s.set_take_gain("Lead", 2, -4.0)
    rec = s.delete_take("Lead", 2)
    trash = list((s.folder / TRASH).iterdir())
    assert len(trash) == 2 and rec.raw in trash and rec.processed in trash
    assert sf.info(str(s.raw_path("Lead", 2))).frames == 482

    s.restore_take(rec)
    assert [t.file for _, _, t in s.list_takes("Lead")] == \
        [f"Lead_Take_0{i}_Raw.wav" for i in (1, 2, 3)]
    assert [sf.info(str(s.raw_path("Lead", i))).frames for i in (1, 2, 3)] == [480, 481, 482]
    assert s.processed_path("Lead", 2).read_bytes() == b"p2"
    assert not list((s.folder / TRASH).iterdir())
    r = open_session(s.folder)
    assert r.lanes["Lead"][1].gain_db == -4.0


def test_restore_last_and_after_more_deletes(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    for i in range(3):
        s.add_take("Adlib", _tone(100 + i))
    r3 = s.delete_take("Adlib", 3)
    r1 = s.delete_take("Adlib", 1)
    s.restore_take(r1)
    s.restore_take(r3)
    assert [sf.info(str(s.raw_path("Adlib", i))).frames for i in (1, 2, 3)] == [100, 101, 102]


def test_dropouts_persist(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    s.add_take("Lead", _tone(100), dropouts=3)
    assert open_session(s.folder).lanes["Lead"][0].dropouts == 3


def test_recover_partial(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    p = s.partial_path("Double")
    p.parent.mkdir(parents=True)
    audio = _tone(1000)
    audio.tofile(p)
    p.with_suffix(".json").write_text('{"lane": "Double", "count_in_samples": 300, '
                                      '"latency_samples": 50}')
    assert s.find_partials() == [p]
    takes = s.recover_partial(p)
    assert [t.file for t in takes] == ["Double_Take_01_Raw.wav"]
    got, _ = sf.read(str(s.raw_path("Double", 1)), dtype="float32")
    assert len(got) == 650 and np.allclose(got, audio[350:], atol=1e-5)
    assert s.find_partials() == [] and not p.exists()


def test_recover_partial_only_count_in(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    p = s.folder / PARTIAL / "Lead_x.raw"
    p.parent.mkdir()
    _tone(200).tofile(p)
    p.with_suffix(".json").write_text('{"lane": "Lead", "count_in_samples": 300}')
    assert s.recover_partial(p) == [] and not p.exists() and not s.lanes["Lead"]


def test_new_session_reuses_across_days(tmp_path):
    beat = tmp_path / "beats" / "My Beat.wav"
    s1 = new_session(beat, 90, tmp_path, date=datetime(2026, 1, 1))
    s1.add_take("Lead", _tone(100))
    s2 = new_session(beat, 95, tmp_path, date=datetime(2026, 1, 5))
    assert s2.folder == s1.folder and s2.bpm == 90 and len(s2.lanes["Lead"]) == 1
    # another beat with the same file name in another folder is a different project
    other = new_session(tmp_path / "x" / "My Beat.wav", 90, tmp_path, date=datetime(2026, 1, 5))
    assert other.folder != s1.folder
    # reuse=False: fresh folder, suffixed when today's name is taken
    f1 = new_session(beat, 90, tmp_path, date=datetime(2026, 1, 5), reuse=False)
    f2 = new_session(beat, 90, tmp_path, date=datetime(2026, 1, 5), reuse=False)
    assert f1.folder.name == other.folder.name + "_2" and f2.folder.name.endswith("_3")
    assert not f1.lanes["Lead"]
    # latest saved project for this beat wins
    f2.add_take("Lead", _tone(10))
    assert find_project(beat, tmp_path) == f2.folder


def test_recent_projects(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    folders = [new_session(f"b{i}.wav", 100, tmp_path).folder for i in range(12)]
    for f in folders:
        add_recent(f)
    add_recent(folders[3])
    rec = get_recent()
    assert len(rec) == 10 and rec[0] == str(folders[3]) and rec[1] == str(folders[11])
    (folders[11] / "session.json").unlink()
    assert str(folders[11]) not in get_recent()


# ---- UI -------------------------------------------------------------------------

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from recordme.ui import app as ui  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ui, "load_beat", lambda p: np.stack([_tone(SAMPLE_RATE)] * 2, axis=1))
    monkeypatch.setattr(ui, "detect_bpm", lambda b: 100.0)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))

    class FakePlayer:
        out_dev = None
        def play(self, audio): pass
        def stop(self): pass
        def position(self): return None

    w = ui.MainWindow(tmp_path / "proj")
    w.player = FakePlayer()
    w.cmb_in.addItem("fake in", 1)
    w.cmb_out.addItem("fake out", 2)
    w.asked = []
    monkeypatch.setattr(w, "confirm", lambda t: w.asked.append(t) or True)
    yield w
    w.timer.stop()
    w._rec = None
    w.close()


def wait(w, timeout=20):
    t0 = time.time()
    while w.jobs.active and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not w.jobs.active


def test_ui_undo_delete_and_dropout_mark(win, tmp_path):
    beat = tmp_path / "beat.wav"
    beat.write_bytes(b"")
    win.load_beat_path(beat)
    wait(win)
    win.session.add_take("Lead", _tone(100))
    win.session.add_take("Lead", _tone(200), dropouts=2)
    win._refresh_all()
    assert "⚠" in win.table.item(1, 1).text()
    win.table.selectRow(1)
    assert win.selected() == ("Lead", 2)
    win.delete_take("Lead", 1)
    assert win.table.rowCount() == 1 and win.act_undo.isEnabled()
    win.act_undo.trigger()
    assert win.table.rowCount() == 2 and win.selected() == ("Lead", 1)
    assert not win.act_undo.isEnabled()
    assert get_recent() == [str(win.session.folder)]


def test_ui_recovers_partial_on_open(win, tmp_path):
    beat = tmp_path / "beat.wav"
    beat.write_bytes(b"")
    s = new_session(beat, 100, tmp_path / "proj")
    p = s.partial_path("Adlib")
    p.parent.mkdir(parents=True)
    _tone(500).tofile(p)
    p.with_suffix(".json").write_text('{"lane": "Adlib", "count_in_samples": 100}')
    win.open_project(s.folder)
    wait(win)
    assert any("unfinished" in a for a in win.asked)
    assert win.table.rowCount() == 1 and not s.find_partials()


def test_ui_open_project_with_missing_beat(win, tmp_path, monkeypatch):
    s = new_session(tmp_path / "gone.wav", 87, tmp_path / "proj")
    moved = tmp_path / "moved.wav"
    moved.write_bytes(b"")
    monkeypatch.setattr(win, "_locate_beat", lambda old: str(moved))
    win.open_project(s.folder)
    wait(win)
    assert win.session.beat_path == str(moved) and win.spin_bpm.value() == 87
    assert open_session(s.folder).beat_path == str(moved)


def test_ui_close_mid_record_saves_take(win, tmp_path, monkeypatch):
    beat = tmp_path / "beat.wav"
    beat.write_bytes(b"")
    win.load_beat_path(beat)
    wait(win)
    started = threading.Event()
    seen = {}

    def fake_record(beat, bpm, i, o, bars, click, lat, stop, on_meter=None, **kw):
        seen.update(kw)
        started.set()
        stop.wait(5)
        return TakeResult(_tone(300), -10.0, False, 0, 0, 1)

    monkeypatch.setattr(ui, "record_take", fake_record)
    win.toggle_record()
    started.wait(5)
    assert seen["partial_path"].parent.name == PARTIAL
    assert win.close() is False  # refused while recording; take is being saved
    wait(win)
    assert len(win.session.lanes["Lead"]) == 1 and win.session.lanes["Lead"][0].dropouts == 1
    assert any("Recording in progress" in a for a in win.asked)
    assert win._close_after_record
