"""Phase E: timeline with seek, playback from the cursor, preset editor, live A/B."""
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from recordme import SAMPLE_RATE as SR
from recordme import chains
from recordme.beat import bar_samples
from recordme.i18n import STRINGS
from recordme.mixdown import arrangement, pan_gains
from recordme.session import LANES, new_session, open_session
from recordme.ui import app as ui
from recordme.ui.ab import XFADE, ABController, ABPlayer
from recordme.ui.preset_editor import PresetEditor
from recordme.ui.timeline import LABEL_W, TimelineView, envelope

BPM = 120.0
N_BEAT = bar_samples(BPM) * 4   # 4 bars = 8 s


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def _tone(n, amp=0.2, f=220.0):
    return (amp * np.sin(2 * np.pi * f * np.arange(n) / SR)).astype(np.float32)


def _ramp_beat():
    r = (np.arange(N_BEAT) / N_BEAT * 0.5).astype(np.float32)  # sample value marks position
    return np.stack([r, r], axis=1)


class FakePlayer:
    out_dev = None

    def __init__(self):
        self.played, self.frac = [], None

    def play(self, audio):
        self.played.append(audio)
        self.frac = 0.0

    def stop(self):
        self.frac = None

    def position(self):
        return self.frac


class FakeAB:
    def __init__(self):
        self.buffers, self.which, self.playing = {}, "B", False

    def set_buffer(self, key, audio):
        self.buffers[key] = np.asarray(audio)

    def select(self, key):
        self.which = key

    def start(self):
        self.playing = True

    def stop(self):
        self.playing = False


def wait(w, timeout=20):
    t0 = time.time()
    while w.jobs.active and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not w.jobs.active


def wait_ab(ab, timeout=20):
    t0 = time.time()
    while ab.pending and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not ab.pending


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "load_beat", lambda p: _ramp_beat())
    monkeypatch.setattr(ui, "detect_bpm", lambda b: BPM)
    monkeypatch.setattr(ui, "detect_downbeat", lambda b, bpm: 0)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))
    w = ui.MainWindow(tmp_path / "proj")
    w.player = FakePlayer()
    w.ab_player_factory = FakeAB
    monkeypatch.setattr(w, "confirm", lambda t: True)
    beat = tmp_path / "beat.wav"
    beat.write_bytes(b"")
    w.load_beat_path(beat)
    wait(w)
    w.resize(1100, 720)
    w.show()
    QApplication.processEvents()
    yield w
    w.timer.stop()
    w.close()


# ---- timeline geometry ----------------------------------------------------------

def test_timeline_geometry_roundtrip(qapp, tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    s.add_take("Double", _tone(SR), start=2 * SR)
    tl = TimelineView()
    tl.resize(900, 200)
    tl.set_session(s, _ramp_beat())
    assert tl.total == N_BEAT
    assert tl.x_of(0) == LABEL_W and abs(tl.x_of(N_BEAT) - (900 - 4)) < 1e-6
    per_px = N_BEAT / tl.track_width()
    for sample in (0, 1, 12345, N_BEAT // 3, N_BEAT - 1, N_BEAT):
        assert abs(tl.sample_of(tl.x_of(sample)) - sample) <= 1
    for x in range(LABEL_W, 896, 37):
        assert abs(tl.x_of(tl.sample_of(x)) - x) < 1.0
    assert abs(tl.sample_of(tl.x_of(5 * SR) + 1) - 5 * SR - per_px) <= 1
    assert tl.sample_of(-50) == 0 and tl.sample_of(5000) == N_BEAT  # clamped
    # rows: ruler, beat, lanes; take hit test at its start
    assert tl.row_at(5) == -1 and tl.row_at(tl.row_top(0) + 2) == 0
    y_double = tl.row_top(1 + LANES.index("Double")) + tl.row_height() / 2
    assert tl.take_at(tl.x_of(2.5 * SR), y_double) == ("Double", 1)
    assert tl.take_at(tl.x_of(1.5 * SR), y_double) is None   # before Take.start
    assert tl.take_at(tl.x_of(2.5 * SR), tl.row_top(1) + 3) is None  # Lead row
    assert tl.bar_at(0) == 1 and tl.bar_at(bar_samples(BPM) * 2 + 10) == 3
    env = envelope(np.array([0, 0.5, -1.0, 0.1] * 128, np.float32), hop=256)
    assert list(env) == [1.0, 1.0]
    tl.grab()  # paints without error


# ---- seek and playback from the cursor -------------------------------------------

def test_seek_plays_from_cursor(win):
    beat = win.beat
    win.seek(3 * SR)
    assert win.cursor == 3 * SR
    win.act_play.trigger()          # Space: timeline from the cursor
    a = win.player.played[-1]
    assert a.shape[1] == 2 and np.allclose(a[0], beat[3 * SR])
    assert len(a) == N_BEAT - 3 * SR
    # seeking while playing continues from the new position
    win.seek(5 * SR)
    assert np.allclose(win.player.played[-1][0], beat[5 * SR])
    win.act_play.trigger()          # Space stops
    assert win.player.position() is None and win.timeline.playhead is None
    # click on the timeline seeks
    tl = win.timeline
    x = int(tl.x_of(2 * SR))
    QTest.mouseClick(tl, Qt.LeftButton, Qt.NoModifier, QPoint(x, 8 + 18))
    assert win.cursor == tl.sample_of(x) and abs(win.cursor - 2 * SR) <= N_BEAT / 800
    # a take alone: cursor inside the take starts mid-take, outside from its start
    win.session.add_take("Lead", _tone(2 * SR), start=4 * SR)
    win._refresh_all()
    win.table.selectRow(0)
    win.seek(5 * SR)
    win.play_selected(processed=False)
    take = win.session.take_audio("Lead", 1)
    assert np.allclose(win.player.played[-1], take[SR:])
    win.stop_playback()
    win.seek(SR)
    win.play_selected(processed=False)
    assert len(win.player.played[-1]) == len(take)


def test_arrangement_mix(tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    s.add_take("Adlib", _tone(SR, 0.1), start=SR)    # take 1: panned left
    s.add_take("Adlib", _tone(SR, 0.1), start=SR)
    s.set_take_mute("Adlib", 2, True)
    beat = np.zeros((3 * SR, 2), np.float32)
    mix = arrangement(s, beat)
    gl, gr = pan_gains(s.lanes["Adlib"][0].pan)
    t = _tone(SR, 0.1)
    assert mix.shape == (3 * SR, 2) and not np.any(mix[:SR])
    assert np.allclose(mix[SR:2 * SR, 0], t * gl, atol=1e-6)
    assert np.allclose(mix[SR:2 * SR, 1], t * gr, atol=1e-6)


# ---- selection sync and playhead ---------------------------------------------------

def test_take_selection_sync(win):
    s = win.session
    s.add_take("Lead", _tone(SR), start=0)
    s.add_take("Adlib", _tone(SR), start=4 * SR)
    win._refresh_all()
    tl = win.timeline
    y = int(tl.row_top(1 + LANES.index("Adlib")) + tl.row_height() / 2)
    QTest.mouseClick(tl, Qt.LeftButton, Qt.NoModifier, QPoint(int(tl.x_of(4.5 * SR)), y))
    assert win.selected() == ("Adlib", 1) and tl.selected == ("Adlib", 1)
    assert abs(win.cursor - 4.5 * SR) <= N_BEAT / 800
    win.table.selectRow(0)
    assert win.selected() == ("Lead", 1) and tl.selected == ("Lead", 1)
    # marks and dimmed muted takes are drawn from the model
    s.set_take_mute("Lead", 1, True)
    s.set_take_align("Adlib", 1, [[0, SR, 10]])
    win._refresh_all()
    assert [t.muted for _, _, t, _, _ in tl.takes] == [True, False]
    from recordme.ui.timeline import take_marks
    assert take_marks(s.lanes["Adlib"][0]) == "≈"
    tl.grab()
    # Shift+drag on the ruler sets From/To bars
    bar = bar_samples(BPM)
    QTest.mousePress(tl, Qt.LeftButton, Qt.ShiftModifier, QPoint(int(tl.x_of(1.5 * bar)), 6))
    QTest.mouseMove(tl, QPoint(int(tl.x_of(2.5 * bar)), 6))
    QTest.mouseRelease(tl, Qt.LeftButton, Qt.ShiftModifier, QPoint(int(tl.x_of(2.5 * bar)), 6))
    assert (win.spin_from.value(), win.spin_to.value()) == (2, 3)
    assert tl.region == (bar, 3 * bar)


def test_playhead_follows_player(win):
    win.seek(2 * SR)
    win.play_timeline()
    win.player.frac = 0.25
    win._tick()
    expect = 2 * SR + int(0.25 * (N_BEAT - 2 * SR))
    assert abs(win.timeline.playhead - expect) <= 1
    win.player.frac = 0.5
    win._tick()
    assert win.timeline.playhead > expect
    win.player.frac = None   # playback ended
    win._tick()
    assert win.timeline.playhead is None
    # the selected take's waveform playhead is relative to its start
    win.session.add_take("Lead", _tone(2 * SR), start=4 * SR)
    win._refresh_all()
    win.table.selectRow(0)
    win.seek(0)
    win.play_timeline()
    win.player.frac = (5 * SR) / N_BEAT
    win._tick()
    assert abs(win.wave.playhead - 0.5) < 1e-3


# ---- preset editor --------------------------------------------------------------

def test_preset_editor_roundtrip(qapp, tmp_path, home):
    d = home / "presets"
    blocks = json.loads(json.dumps(chains.DEFAULTS["Lead"]))
    blocks[0]["comment"] = "kept"            # unknown keys survive an edit
    chains.save_preset("Mine", blocks, d)
    ed = PresetEditor("Mine", "Lead", directory=d)
    assert ed.ab is None and not ed.btn_play.isEnabled()
    assert ed.lst.count() == len(blocks)
    ed.lst.setCurrentRow(0)
    ed.param_widgets["freq"].setValue(120)
    assert ed.blocks[0]["freq"] == 120 and ed.dirty and ed.windowTitle().endswith("*")
    ed.add_block("delay")                    # inserted after block 0
    assert ed.blocks[1]["type"] == "delay" and ed.blocks[1]["note"] == "1/8D"
    ed.param_widgets["note"].setCurrentIndex(ed.param_widgets["note"].findData("1/4T"))
    assert ed.blocks[1]["note"] == "1/4T"
    ed.param_widgets["note"].setCurrentIndex(0)   # Off: seconds
    assert "note" not in ed.blocks[1] and ed.param_widgets["seconds"].isEnabled()
    ed.param_widgets["seconds"].setValue(0.25)
    ed.move_block(1)                          # delay moves down one
    assert ed.blocks[2]["type"] == "delay" and ed.current() == 2
    ed.lst.setCurrentRow(3)
    removed = ed.blocks[3]["type"]
    ed.remove_block()
    ed.save()
    assert not ed.dirty
    loaded = chains.load_preset("Mine", d)
    assert loaded == ed.blocks and loaded[0]["comment"] == "kept" and loaded[0]["freq"] == 120
    assert loaded[2] == {"type": "delay", "feedback": 0.2, "mix": 0.1, "seconds": 0.25}
    assert len(loaded) == len(blocks) and removed not in [b["type"] for b in loaded[3:4]]
    out = chains.render(loaded, _tone(SR // 2), bpm=BPM)
    assert out.shape == (SR // 2,) and np.all(np.isfinite(out))
    # every block type has a form, and its defaults render
    for t in chains.BLOCK_SPECS:
        ed.add_block(t)
        assert ed.blocks[ed.current()]["type"] == t and ed.form.rowCount() >= 1
    every = [chains.default_block(t) for t in chains.BLOCK_SPECS]
    assert np.all(np.isfinite(chains.render(every, _tone(SR // 4), bpm=BPM)))
    ed.dirty = False
    ed.close()


def test_save_as_assigns_lane(win):
    win.session.add_take("Lead", _tone(SR))
    win._refresh_all()
    ed = win.open_preset_editor("Lead")
    assert ed.btn_save_as.isVisibleTo(ed)
    assert not ed.save_as("bad/name") and ed.assigned is None
    assert ed.save_as("My Lead")
    win.preset_editor_done(ed, "Lead")
    assert open_session(win.session.folder).preset_for("Lead") == "My Lead"
    assert win.cmb_preset["Lead"].currentText() == "My Lead"
    assert chains.load_preset("My Lead") == chains.load_preset("Lead")
    m = win.open_preset_editor("Master")
    assert m.name == "Master" and not m.btn_save_as.isVisibleTo(m) and m.ab is not None
    wait_ab(m.ab)
    m.close()
    ed.close()


def test_ab_switch_without_rerender(win):
    win.session.add_take("Lead", _tone(SR, 0.3))
    win._refresh_all()
    win.table.selectRow(0)
    ed = win.open_preset_editor("Lead")
    ab = ed.ab
    wait_ab(ab)
    assert ab.renders == 1                    # A (saved) and B (unchanged) share one render
    p = ab.player
    assert np.array_equal(p.buffers["A"], p.buffers["B"]) and p.buffers["A"].shape == (SR, 2)
    for k in "ABABAB":
        ed.select(k)
        assert p.which == k
    ed.toggle_loop()
    assert p.playing and ed.btn_play.text() == STRINGS["en"]["pe.stop"]
    QApplication.processEvents()
    assert ab.renders == 1
    # raw as A: no render needed
    ed.cmb_a.setCurrentIndex(ed.cmb_a.findData("raw"))
    assert ab.renders == 1 and np.allclose(p.buffers["A"][:, 0], _tone(SR, 0.3), atol=1e-3)
    ed.cmb_a.setCurrentIndex(ed.cmb_a.findData("saved"))
    assert ab.renders == 1
    # an edit renders B once; undoing the edit is served from the cache
    ed.lst.setCurrentRow(len(ed.blocks) - 1)
    ed.add_block("gain")
    ed.param_widgets["gain_db"].setValue(-12.0)
    wait_ab(ab)
    assert ab.renders == 2 and not np.allclose(p.buffers["A"], p.buffers["B"])
    ed.remove_block()                          # back to the saved blocks
    wait_ab(ab)
    assert ab.renders == 2 and np.array_equal(p.buffers["A"], p.buffers["B"])
    assert not ed.dirty
    ed.close()
    assert not p.playing


def test_debounced_rerender(qapp, home):
    src = _tone(SR // 2, 0.3)
    player = FakeAB()
    ab = ABController(player, src, BPM, debounce_ms=150)
    blocks = [{"type": "gain", "gain_db": 0.0}]
    ab.set_a(blocks)
    ab.set_b(blocks, immediate=True)
    wait_ab(ab)
    assert ab.renders == 1
    for g in (-1.0, -2.0, -3.0, -4.0, -6.0):    # a knob being turned
        ab.set_b([{"type": "gain", "gain_db": g}])
        QApplication.processEvents()
    assert ab.renders == 1 and ab.pending       # nothing rendered while still editing
    wait_ab(ab)
    assert ab.renders == 2                      # only the last value
    assert np.allclose(player.buffers["B"][:, 0], src * 10 ** (-6 / 20), atol=1e-5)
    assert np.allclose(player.buffers["A"][:, 0], src, atol=1e-5)
    ab.set_b([{"type": "gain", "gain_db": -6.0}])
    wait_ab(ab)
    assert ab.renders == 2                      # unchanged blocks: cached


def test_ab_player_gapless_switch():
    n = 1000
    ramp = np.arange(n, dtype=np.float32) / n
    p = ABPlayer()
    p.set_buffer("A", ramp)
    p.set_buffer("B", -ramp)
    p.select("B")
    out = np.zeros((300, 2), np.float32)
    p.fill(out)
    assert np.allclose(out[:, 0], -ramp[:300]) and p.pos == 300
    p.select("A")                               # switch mid-loop: same position, no restart
    out = np.zeros((600, 2), np.float32)
    p.fill(out)
    assert p.pos == 900
    assert np.allclose(out[XFADE:, 0], ramp[300 + XFADE:900])
    assert abs(out[0, 0] - (-ramp[300])) < 1e-6    # crossfade starts on the old buffer
    assert np.all(np.diff(out[XFADE - 2:XFADE + 2, 0]) > -0.01)
    out = np.zeros((200, 2), np.float32)
    p.fill(out)                                 # loops around
    assert p.pos == 100 and np.allclose(out[100:, 0], ramp[:100])
