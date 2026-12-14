"""Phase B workflow: bar grid, downbeat detection, punch-in, loop passes, sound check, shortcuts."""
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf

from recordme import SAMPLE_RATE as SR, engine
from recordme.beat import (bar_end, bar_samples, bar_start, detect_downbeat, grid_clicks,
                           n_bars)
from recordme.engine import TakeResult, level_advice, level_report, split_passes
from recordme.mixdown import mixdown
from recordme.session import new_session, open_session

from test_reliability import _fake_stream


def _tone(n, amp=0.1, f=220):
    return (amp * np.sin(2 * np.pi * f * np.arange(n) / SR)).astype(np.float32)


# ---- grid -----------------------------------------------------------------------

def test_bar_math():
    bpm, off = 120.0, 1000
    bar = bar_samples(bpm)
    assert bar == 96000
    assert bar_start(1, bpm, off) == 0  # bar 1 keeps the pickup
    assert bar_start(3, bpm, off) == off + 2 * bar
    assert bar_end(2, bpm, off) == off + 2 * bar
    assert n_bars(off + 4 * bar, bpm, off) == 4 and n_bars(off + 4 * bar + 1, bpm, off) == 5


def test_grid_clicks_on_offset():
    bpm, off = 120.0, 7000
    c = grid_clicks(bpm, off, -48000, 48000)  # 2 s window from beat-time -1 s
    onsets = [i for i in range(1, len(c)) if c[i - 1] == 0 and c[i] != 0]
    step = 24000
    want = [off + k * step + 48000 for k in range(-3, 2) if 0 <= off + k * step + 48000 < 96000]
    assert [o - 1 for o in onsets] == want or onsets == want
    # accent on the downbeat (k=0): higher click frequency -> more zero crossings
    def zc(i):
        seg = c[i: i + 400]
        return int(np.sum(np.abs(np.diff(np.sign(seg))) > 0))
    assert zc(off + 48000) > zc(off + 48000 - step)


def _drum_beat(bpm, off, bars=12):
    period = SR * 60 / bpm
    n = int(off + bars * 4 * period) + SR
    t = np.arange(int(0.12 * SR)) / SR
    kick = (np.sin(2 * np.pi * 55 * t) * np.exp(-t * 25)).astype(np.float32)
    rng = np.random.default_rng(0)
    hat = (rng.standard_normal(int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / 300) * 0.3
           ).astype(np.float32)
    y = np.zeros(n, np.float32)
    for b in range(int(np.ceil(-off / period)), bars * 4):
        p = int(round(off + b * period))
        y[p:p + len(hat)] += hat
        if b >= 0 and b % 4 == 0:
            y[p:p + len(kick)] += kick
        if b >= 0 and b % 4 == 2:
            y[p:p + len(hat)] += hat * 2
    return np.stack([y, y], 1)


@pytest.mark.parametrize("bpm,off_s", [(92.0, 1.71), (140.0, 0.25)])
def test_detect_downbeat(bpm, off_s):
    off = int(off_s * SR)
    beat = _drum_beat(bpm, off)
    bar = 4 * SR * 60 / bpm
    d = detect_downbeat(beat, bpm)
    err = (d - off) % bar
    err = min(err, bar - err)
    assert err < 0.03 * SR, (d, off % bar)


# ---- engine ---------------------------------------------------------------------

def test_split_passes():
    rec = np.arange(100, dtype=np.float32)
    # count-in 10, latency 2, region 20 -> passes start at 12
    assert len(split_passes(rec, 100, 10, 2, 20, False, 5)) == 1
    p = split_passes(rec, 100, 10, 2, 20, True, 5)
    assert [len(x) for x in p] == [20, 20, 20, 20, 8] and p[1][0] == 32
    assert [len(x) for x in split_passes(rec, 95, 10, 2, 20, True, 5)] == [20, 20, 20, 20]
    assert split_passes(rec, 11, 10, 2, 20, True, 5) == []


def _record(monkeypatch, beat, mic, stop_after=None, **kw):
    monkeypatch.setattr(engine.sd, "Stream", _fake_stream(mic))
    monkeypatch.setattr(engine.sd, "WasapiSettings", lambda **k: None)
    stop = threading.Event()
    if stop_after is not None:
        threading.Timer(stop_after, stop.set).start()
    return engine.record_take(beat, 120.0, 0, 1, 1, False, 64, stop, **kw)


def test_punch_in_preroll_and_alignment(monkeypatch):
    bpm, off = 120.0, 3000
    bar = bar_samples(bpm)
    beat = np.zeros((6 * bar, 2), np.float32)
    beat[:, 0] = np.arange(6 * bar) / (6 * bar)  # ramp marks beat position
    start, end = bar_start(3, bpm, off), bar_end(4, bpm, off)
    mic = _tone(bar * 4, 0.3)
    res = _record(monkeypatch, beat, mic, start_sample=start, end_sample=end, grid_offset=off)
    count_in = bar
    assert res.start_sample == start and len(res.passes) == 1
    assert len(res.vocal) == end - start
    assert np.allclose(res.vocal, mic[count_in + 64: count_in + 64 + end - start])


def test_punch_output_plays_preroll_from_beat(monkeypatch):
    """The output buffer: pre-roll = beat just before the punch point, then the region."""
    bpm, off = 120.0, 0
    bar = bar_samples(bpm)
    beat = np.zeros((4 * bar, 2), np.float32)
    beat[:, 1] = np.linspace(0.1, 0.9, 4 * bar)
    outs = []

    class FakeStream:
        latency = (0.0, 0.0)

        def __init__(self, callback, finished_callback, **kw):
            self.cb, self.fin = callback, finished_callback

        def __enter__(self):
            def run():
                try:
                    while True:
                        o = np.zeros((engine.BLOCK, 2), np.float32)
                        self.cb(np.zeros((engine.BLOCK, 1), np.float32), o, engine.BLOCK,
                                None, type("F", (), {"input_overflow": 0, "input_underflow": 0,
                                                      "output_underflow": 0,
                                                      "output_overflow": 0})())
                        outs.append(o)
                except engine.sd.CallbackStop:
                    pass
                self.fin()
            threading.Thread(target=run, daemon=True).start()
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(engine.sd, "Stream", FakeStream)
    monkeypatch.setattr(engine.sd, "WasapiSettings", lambda **k: None)
    start = bar_start(3, bpm, off)
    engine.record_take(beat, bpm, 0, 1, 1, False, 0, start_sample=start,
                       end_sample=bar_end(3, bpm, off))
    out = np.concatenate(outs)[:, 1]
    click_free = slice(2000, 20000)
    assert np.allclose(out[click_free], beat[start - bar + 2000: start - bar + 20000, 1],
                       atol=1e-6)
    assert np.allclose(out[bar + 5000: bar + 9000], beat[start + 5000: start + 9000, 1],
                       atol=1e-6)


def test_loop_records_passes(monkeypatch):
    bpm = 120.0
    bar = bar_samples(bpm)
    beat = np.zeros((8 * bar, 2), np.float32)
    region = bar  # one-bar loop
    mic = _tone(bar * 12, 0.2)
    monkeypatch.setattr(engine, "LOOP_MAX_S", (bar + 4.5 * region) / SR)  # cap: 4 passes
    res = _record(monkeypatch, beat, mic, start_sample=bar_start(2, bpm, 0),
                  end_sample=bar_end(2, bpm, 0), loop=True)
    # the cap ends playback after 4 passes; the latency tail is still recorded
    assert [len(p) for p in res.passes] == [region] * 4
    for k, p in enumerate(res.passes):
        a = bar + 64 + k * region
        assert np.allclose(p, mic[a: a + len(p)])


def test_level_report_and_advice():
    quiet = np.concatenate([_tone(SR, 0.05), np.zeros(SR, np.float32)])
    peak, floor = level_report(quiet)
    assert -27 < peak < -25 and level_advice(peak, floor) == ["adv.quiet"]
    hot = _tone(SR, 0.9)
    assert level_advice(*level_report(hot)) == ["adv.hot", "adv.noisy"]
    voice = np.concatenate([_tone(SR, 0.3), np.zeros(SR, np.float32)])
    assert level_advice(*level_report(voice)) == ["adv.good"]


# ---- session / mix ---------------------------------------------------------------

def test_punch_take_placed_in_mix(tmp_path):
    s = new_session("b.wav", 120, tmp_path)
    s.grid_offset = 1234
    s.save()
    assert open_session(s.folder).grid_offset == 1234
    s.add_take("Lead", np.full(100, 0.5, np.float32), start=1000)
    assert open_session(s.folder).lanes["Lead"][0].start == 1000
    beat = np.zeros((2000, 2), np.float32)
    mixdown(s, beat=beat)
    mix, _ = sf.read(str(s.folder / "Master_FullSong.wav"), dtype="float32")
    assert np.allclose(mix[:1000], 0) and abs(mix[1050, 0] - 0.5 * np.sqrt(0.5)) < 1e-3 and np.allclose(mix[1100:], 0)


def test_recover_loop_partial(tmp_path):
    s = new_session("b.wav", 120, tmp_path)
    p = s.partial_path("Adlib")
    p.parent.mkdir(parents=True)
    _tone(10 + 2 + 3 * 20 + 3).tofile(p)
    p.with_suffix(".json").write_text(
        '{"lane": "Adlib", "count_in_samples": 10, "latency_samples": 2, "start_sample": 500,'
        ' "region_samples": 20, "loop": true, "bar_samples": 5}')
    takes = s.recover_partial(p)
    assert len(takes) == 3 and all(t.start == 500 for t in takes)


# ---- UI -------------------------------------------------------------------------

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from recordme.ui import app as ui  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ui, "load_beat",
                        lambda p: np.stack([_tone(bar_samples(120) * 8)] * 2, axis=1))
    monkeypatch.setattr(ui, "detect_bpm", lambda b: 120.0)
    monkeypatch.setattr(ui, "detect_downbeat", lambda b, bpm: 4800)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))
    played = []

    class FakePlayer:
        out_dev = None
        playing = False
        def play(self, audio): played.append(audio); FakePlayer.playing = True
        def stop(self): FakePlayer.playing = False
        def position(self): return 0.1 if FakePlayer.playing else None

    w = ui.MainWindow(tmp_path / "proj")
    w.player = FakePlayer()
    w.played = played
    w.cmb_in.addItem("fake in", 1)
    w.cmb_out.addItem("fake out", 2)
    monkeypatch.setattr(w, "confirm", lambda t: True)
    beat = tmp_path / "beat.wav"
    beat.write_bytes(b"")
    w.load_beat_path(beat)
    wait(w)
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


def test_ui_grid_and_bar_ranges(win):
    assert win.session.grid_offset == 4800 and win.spin_grid.value() == 100
    assert win.spin_from.maximum() == n_bars(bar_samples(120) * 8, 120, 4800) == 8
    win.spin_grid.setValue(1000)
    assert open_session(win.session.folder).grid_offset == 48000
    win.spin_bpm.setValue(60.0)  # bars twice as long
    assert win.spin_from.maximum() == 4 and win.spin_to.maximum() == 4
    assert win.spin_to.specialValueText() == "End"


def test_ui_punch_loop_record(win, monkeypatch):
    seen = {}
    bar = bar_samples(120)

    def fake_record(beat, bpm, i, o, bars, click, lat, stop, on_meter=None, **kw):
        seen.update(kw)
        n = kw["end_sample"] - kw["start_sample"]
        return TakeResult(_tone(n), -9.0, False, 0, 0, 0, [_tone(n), _tone(n)],
                          kw["start_sample"])

    monkeypatch.setattr(ui, "record_take", fake_record)
    win.spin_grid.setValue(100)
    win.spin_from.setValue(3)
    win.spin_to.setValue(4)
    win.act_loop.trigger()
    assert win.chk_loop.isChecked()
    win.act_lane["Adlib"].trigger()
    win.act_record.trigger()
    wait(win)
    assert seen["loop"] and seen["start_sample"] == 4800 + 2 * bar
    assert seen["end_sample"] == 4800 + 4 * bar and seen["grid_offset"] == 4800
    takes = win.session.lanes["Adlib"]
    assert len(takes) == 2 and all(t.start == 4800 + 2 * bar for t in takes)
    # playback with beat places the take at its start
    win.chk_with_beat.setChecked(True)
    win.table.selectRow(0)
    win.act_play.trigger()
    assert win.played and np.allclose(win.played[-1][: takes[0].start], win.beat[: takes[0].start])
    win.act_play.trigger()  # Space again stops
    assert win.player.position() is None
    # bad region
    win.spin_to.setValue(2)
    win.act_record.trigger()
    assert "must not be before" in win.last_error


def test_ui_sound_check_and_mute_delete_keys(win, monkeypatch):
    seen = {}

    def fake_record(beat, bpm, i, o, bars, click, lat, stop, on_meter=None, **kw):
        seen.update(kw, click=click)
        return TakeResult(_tone(SR, 0.9), -1.0, False, 0, 0)

    monkeypatch.setattr(ui, "record_take", fake_record)
    win.chk_click.setChecked(True)
    win.sound_check()
    wait(win)
    assert seen["partial_path"] is None and not seen["loop"] and not seen["click"]
    assert seen["end_sample"] - seen["start_sample"] == int(engine.SOUND_CHECK_S * SR)
    assert "Too hot" in win.statusBar().currentMessage()
    assert not any(win.session.lanes.values())

    win.session.add_take("Lead", _tone(100))
    win._refresh_all()
    win.table.selectRow(0)
    win.act_mute.trigger()
    assert open_session(win.session.folder).lanes["Lead"][0].muted
    win.act_mute.trigger()
    assert not open_session(win.session.folder).lanes["Lead"][0].muted
    win.act_delete.trigger()
    assert not win.session.lanes["Lead"]
