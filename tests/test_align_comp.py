"""Phase D: non-destructive auto-align to the lead, auto-comp, undo."""
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf

from recordme import SAMPLE_RATE as SR
from recordme.align import align, align_take, apply_shifts, guide_take
from recordme.comp import auto_comp, cut_point, viterbi
from recordme.mixdown import mixdown
from recordme.session import new_session, open_session

BPM = 120.0            # one bar = 2 s
BAR = 2 * SR


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))


def _syl(f, n, seed):
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.005) * np.exp(-t * 8)
    r = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6)) * 0.3
    return (env * (x + 0.05 * r.standard_normal(n))).astype(np.float32)


# syllable onsets (s): 4 phrases, one per bar, 6 syllables each, starting 0.2 s into the bar
_rng = np.random.default_rng(0)
ONSETS = [list(b * 2.0 + 0.2 + np.concatenate([[0.0], np.cumsum(_rng.uniform(0.12, 0.22, 5))]))
          for b in range(4)]


def _take(f=180, jitter=(0, 0, 0, 0), seed=0, n=4 * BAR, amp=1.0):
    x = np.zeros(n, np.float32)
    for ph, onsets in enumerate(ONSETS):
        for s, o in enumerate(onsets):
            i = int((o + jitter[ph]) * SR)
            y = _syl(f, int(0.15 * SR), seed + ph * 6 + s)
            x[i:i + len(y)] += y[: n - i]
    return x * amp


def _onset_samples(x):
    """First sample of each syllable burst (threshold crossing after silence)."""
    a = np.abs(x) > 0.05
    out, last = [], -SR
    for i in np.flatnonzero(a):
        if i - last > int(0.05 * SR):
            out.append(i)
        last = i
    return np.array(out)


# ---- align ------------------------------------------------------------------------

def test_apply_shifts_moves_region_keeps_length():
    x = np.zeros(SR, np.float32)
    x[1000:2000] = 1.0
    x += 0.001  # "room noise" between phrases is kept
    y = apply_shifts(x, [[900, 2100, 480]])
    assert len(y) == len(x) and y[1500 + 480] > 0.99 and abs(y[1200]) < 0.01
    assert abs(y[10] - 0.001) < 1e-6 and abs(y[-10] - 0.001) < 1e-6
    assert apply_shifts(x, None) is x and apply_shifts(x, []) is x
    z = apply_shifts(x, [[SR - 500, SR, 1000]])  # pushed past the end: dropped, no error
    assert len(z) == SR


def test_align_recovers_phrase_offsets():
    jitter = (0.035, -0.025, 0.045, -0.040)
    guide = _take(180)
    dub = _take(230, jitter, seed=100, amp=0.7)
    r = align(guide, dub)
    shifts = sorted((s[0], s[2]) for s in r.segments)
    assert len(shifts) == 4
    for (_, sh), j in zip(shifts, jitter):
        assert abs(sh + j * SR) <= 0.002 * SR  # within 2 ms
    fixed = apply_shifts(dub, r.segments)
    og, od = _onset_samples(guide), _onset_samples(fixed)
    assert len(og) == len(od) and np.max(np.abs(og - od)) <= 0.003 * SR
    # identical timing: nothing to move
    assert align(guide, _take(230, seed=100)).segments == []


def test_align_honours_take_starts():
    guide = _take(180)
    dub = _take(230, (0.03, 0.03, 0.03, 0.03), seed=7)[BAR:]  # punch-in from bar 2
    r = align(guide, dub, guide_start=0, dub_start=BAR)
    assert len(r.segments) == 3
    assert all(abs(s[2] + 0.03 * SR) <= 0.002 * SR for s in r.segments)
    assert all(0 <= s[0] < s[1] <= len(dub) for s in r.segments)


def test_session_align_non_destructive(tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    s.add_take("Lead", _take(180))
    s.add_take("Double", _take(230, (0.04, -0.03, 0.02, 0.05), seed=3))
    raw_before = sf.read(str(s.raw_path("Double", 1)), dtype="float32")[0]
    s.processed_path("Double", 1).write_bytes(b"stale")
    r = align_take(s, "Double", 1)
    assert len(r.segments) == 4 and r.mean_shift_ms > 15
    assert not s.processed_path("Double", 1).exists()  # stale preview removed
    raw_after = sf.read(str(s.raw_path("Double", 1)), dtype="float32")[0]
    assert np.array_equal(raw_before, raw_after)  # raw file untouched
    o = open_session(s.folder)
    assert o.lanes["Double"][0].align == r.segments
    assert not np.allclose(o.take_audio("Double", 1), raw_after, atol=1e-4)
    o.set_take_align("Double", 1, None)
    assert np.allclose(open_session(s.folder).take_audio("Double", 1), raw_after, atol=1e-4)
    with pytest.raises(ValueError):
        align_take(s, "Lead", 1, guide=1)


def test_old_session_without_align_and_cache_key(tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    s.add_take("Lead", _take(180, n=BAR))
    s.add_take("Double", _take(230, (0.03, 0, 0, 0), seed=3, n=BAR))
    d = json.loads(s.json_path.read_text())
    for takes in d["lanes"].values():
        for t in takes:
            del t["align"], t["comp"]
    s.json_path.write_text(json.dumps(d))
    s = open_session(s.folder)
    assert s.lanes["Double"][0].align is None and s.lanes["Lead"][0].comp is None
    beat = np.zeros((BAR, 2), np.float32)
    assert mixdown(s, beat, fx=True).renders == 2
    assert mixdown(s, beat, fx=True).renders == 0
    align_take(s, "Double", 1)
    r = mixdown(s, beat, fx=True)
    assert (r.renders, r.cache_hits) == (1, 1)  # only the aligned take re-renders


def test_guide_prefers_unmuted_comp(tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    assert guide_take(s) is None
    for _ in range(3):
        s.add_take("Lead", _take(180, n=BAR))
    s.set_take_mute("Lead", 1, True)
    assert guide_take(s) == 2
    s.lanes["Lead"][2].comp = [[0, BAR, "Lead_Take_02_Raw.wav"]]
    assert guide_take(s) == 3


# ---- comp -------------------------------------------------------------------------

def test_viterbi_and_cut_point():
    sc = np.array([[1.0, 1.0, 0.9, 1.0], [0.0, 0.0, 1.0, 0.0]])
    assert viterbi(sc, switch=0.5) == [0, 0, 0, 0]   # a small win is not worth 2 switches
    assert viterbi(sc, switch=0.0) == [0, 0, 1, 0]
    a = np.ones(SR, np.float32)
    b = np.ones(SR, np.float32)
    a[30000:30480] = 0
    b[30000:30480] = 0
    c = cut_point(a, b, 24000, 12000)
    assert 30000 <= c <= 30480


def _comp_session(tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    good = [_take(180, seed=10 * k) for k in range(3)]
    a, b, c = (g.copy() for g in good)
    a[BAR: 2 * BAR] *= 0.0                                 # take 1 misses bar 2
    b[2 * BAR: 3 * BAR] = np.clip(b[2 * BAR: 3 * BAR] * 8, -1, 1)  # take 2 clips in bar 3
    c[:BAR] = _take(180, (0.09, 0, 0, 0), seed=20)[:BAR]    # take 3 is late in bar 1
    for x in (a, b, c):
        s.add_take("Lead", x)
    s.set_take_gain("Lead", 2, -1.0)
    return s


def test_auto_comp_picks_clean_bars(tmp_path):
    s = _comp_session(tmp_path)
    r = auto_comp(s, "Lead")
    assert r.number == 4 and len(r.choice) == 4
    assert r.choice[0] != 3 and r.choice[1] != 1 and r.choice[2] != 2
    lead = s.lanes["Lead"]
    assert [t.muted for t in lead] == [True, True, True, False]
    comp = lead[3]
    assert comp.comp and comp.comp[0][0] == 0 and comp.comp[-1][1] == 4 * BAR
    assert all(f.startswith("Lead_Take_0") for _, _, f in comp.comp)
    audio = s.take_audio("Lead", 4)
    assert len(audio) == 4 * BAR and np.max(np.abs(audio)) < 0.99
    # every bar has voice (take 1's silent bar was not chosen)
    for k in range(4):
        assert np.max(np.abs(audio[k * BAR:(k + 1) * BAR])) > 0.1
    assert r.muted_before == {1: False, 2: False, 3: False}
    with pytest.raises(ValueError):
        auto_comp(s, "Lead")  # only the comp is unmuted now
    assert open_session(s.folder).lanes["Lead"][3].comp == comp.comp


# ---- UI ---------------------------------------------------------------------------

@pytest.fixture
def win(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from recordme.ui import app as ui
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, "load_beat", lambda p: np.zeros((4 * BAR, 2), np.float32))
    monkeypatch.setattr(ui, "detect_bpm", lambda b: BPM)
    monkeypatch.setattr(ui, "detect_downbeat", lambda b, bpm: 0)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))
    w = ui.MainWindow(tmp_path / "proj")
    yield w
    w.timer.stop()
    w.close()


def _wait(w, timeout=60):
    from PySide6.QtWidgets import QApplication
    t0 = time.time()
    while w.jobs.active and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not w.jobs.active


def test_ui_align_comp_and_undo(win, tmp_path):
    from recordme import i18n
    win.load_beat_path(tmp_path / "beat.wav")
    _wait(win)
    s = win.session
    s.add_take("Lead", _take(180))
    s.add_take("Double", _take(230, (0.04, -0.03, 0.02, 0.05), seed=3))
    win._refresh_all()
    assert win.act_align_doubles.isEnabled()

    win.act_align_doubles.trigger()
    _wait(win)
    assert win.last_error == "" and "1" in win.statusBar().currentMessage()
    assert s.lanes["Double"][0].align and "≈" in win.table.item(1, 1).text()
    win.table.selectRow(1)
    win.act_undo.trigger()
    assert s.lanes["Double"][0].align is None and "≈" not in win.table.item(1, 1).text()

    win.table.selectRow(0)
    win.act_align_selected.trigger()  # Lead selected: refused, nothing runs
    assert not win.jobs.active and win.statusBar().currentMessage() == i18n.tr("st.align_lead")

    win.cmb_lane.setCurrentIndex(0)   # Lead
    win.act_comp.trigger()            # one Lead take: refused
    assert "2" in win.statusBar().currentMessage() and len(s.lanes["Lead"]) == 1
    s.add_take("Lead", _take(180, seed=50))
    win.act_comp.trigger()
    _wait(win)
    assert win.last_error == "" and len(s.lanes["Lead"]) == 3
    assert win.selected() == ("Lead", 3) and "★" in win.table.item(2, 1).text()
    assert [t.muted for t in s.lanes["Lead"]] == [True, True, False]
    win.act_undo.trigger()
    assert len(s.lanes["Lead"]) == 2 and not any(t.muted for t in s.lanes["Lead"])
    assert list((s.folder / "_trash").glob("*Lead_Take_03_Raw.wav"))

    try:
        win.switch_language("es")
        assert win.menu_vocals.title() == "Voces"
        assert win.act_comp.text() == "Comp automático de la pista actual"
    finally:
        win.switch_language("en")
        i18n.set_language("en")
