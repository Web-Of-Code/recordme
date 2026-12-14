"""Phase C: panning, lane buses with shared FX, tempo-synced delay, LUFS target, render cache."""
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf

from recordme import SAMPLE_RATE as SR
from recordme import chains, loudness
from recordme.config import get_mix_target, set_mix_target
from recordme.mixdown import MixTake, mix_arrays, mixdown, pan_gains
from recordme.session import new_session, open_session


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Isolated config and presets (built-in DEFAULTS)."""
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def _tone(n, amp=0.2, f=220.0):
    return (amp * np.sin(2 * np.pi * f * np.arange(n) / SR)).astype(np.float32)


def _voice(seconds=3.0, f=180.0, seed=0):
    """Syllable-like bursts: harmonic tone with an on/off envelope plus a little noise."""
    n = int(SR * seconds)
    t = np.arange(n) / SR
    env = (np.sin(2 * np.pi * 2.5 * t) > -0.2).astype(np.float32)
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 6))
    return (0.15 * env * x + 0.01 * rng.standard_normal(n)).astype(np.float32)


def _beat(seconds=3.0):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    kick = np.sin(2 * np.pi * 55 * t) * np.exp(-((t % 0.5) * 12))
    hat = np.random.default_rng(1).standard_normal(n) * np.exp(-((t % 0.25) * 40)) * 0.05
    m = (0.3 * kick + hat).astype(np.float32)
    return np.stack([m, m], axis=1)


# ---- pan -------------------------------------------------------------------------

def test_pan_law_constant_power():
    l, r = pan_gains(0.0)
    assert abs(l - np.sqrt(0.5)) < 1e-9 and abs(r - np.sqrt(0.5)) < 1e-9  # -3 dB each
    assert abs(20 * np.log10(l) + 3.0103) < 1e-3
    assert pan_gains(-1.0) == pytest.approx((1.0, 0.0), abs=1e-9)
    assert pan_gains(1.0) == pytest.approx((0.0, 1.0), abs=1e-9)
    for p in (-0.7, -0.4, 0.25, 0.9):
        l, r = pan_gains(p)
        assert abs(l * l + r * r - 1.0) < 1e-9 and (l > r) == (p < 0)
    assert pan_gains(5.0) == pan_gains(1.0)  # clamped


def test_default_pan_per_lane_and_set(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    for lane, k in (("Lead", 2), ("Double", 3), ("Adlib", 2)):
        for _ in range(k):
            s.add_take(lane, _tone(480))
    pans = {l: [t.pan for t in s.lanes[l]] for l in s.lanes}
    assert pans == {"Lead": [0.0, 0.0], "Double": [-0.7, 0.7, -0.7], "Adlib": [-0.4, 0.4]}
    s.set_take_pan("Lead", 1, -2.0)
    s.set_take_pan("Adlib", 2, 0.25)
    r = open_session(s.folder)
    assert r.lanes["Lead"][0].pan == -1.0 and r.lanes["Adlib"][1].pan == 0.25


def test_old_session_without_pan_loads(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    s.add_take("Double", _tone(480))
    d = json.loads(s.json_path.read_text())
    for takes in d["lanes"].values():
        for t in takes:
            del t["pan"]
    s.json_path.write_text(json.dumps(d))
    assert open_session(s.folder).lanes["Double"][0].pan == 0.0


def test_panned_mix_places_takes():
    a = np.full(1000, 0.1, np.float32)
    mix, _ = mix_arrays(None, [("Double", a, 0.0, None, -1.0), ("Adlib", a, -6.0, None, 1.0)])
    assert abs(mix[10, 0] - 0.1) < 1e-6 and abs(mix[10, 1] - 0.1 * 10 ** (-6 / 20)) < 1e-6
    # legacy tuples (no pan) keep the old dual-mono sum
    mix, _ = mix_arrays(None, [("Lead", a, 0.0)])
    assert np.allclose(mix[10], 0.1)


# ---- tempo-synced delay ---------------------------------------------------------

def test_note_seconds_and_fallbacks():
    assert chains.note_seconds("1/4", 120) == pytest.approx(0.5)
    assert chains.note_seconds("1/8", 120) == pytest.approx(0.25)
    assert chains.note_seconds("1/16", 120) == pytest.approx(0.125)
    assert chains.note_seconds("1/8D", 90) == pytest.approx(0.5)
    assert chains.note_seconds("1/4T", 100) == pytest.approx(0.4)
    assert chains.note_seconds("1/2", 80) == pytest.approx(1.5)
    assert chains.delay_seconds({"note": "1/4"}, 60) == pytest.approx(1.0)
    assert chains.delay_seconds({"note": "1/4", "seconds": 0.3}) == pytest.approx(0.3)
    assert chains.delay_seconds({"note": "1/4"}) == pytest.approx(0.5)  # 120 BPM fallback
    assert chains.delay_seconds({"seconds": 0.2}, 140) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        chains.note_seconds("0/4", 120)
    assert chains.DEFAULTS["Lead"][8] == {"type": "delay", "note": "1/8D", "feedback": 0.2,
                                          "mix": 0.08}
    assert any(b.get("note") == "1/4" for b in chains.DEFAULTS["Adlib"])


def test_render_delay_follows_bpm():
    x = np.zeros(SR, np.float32)
    x[0] = 1.0
    blk = [{"type": "delay", "note": "1/4", "feedback": 0.0, "mix": 1.0}]
    for bpm, want in ((120, SR // 2), (96, int(SR * 0.625))):
        y = chains.render(blk, x, bpm=bpm)
        assert abs(int(np.argmax(np.abs(y))) - want) <= 2
    # bus blocks are ignored by render; old "seconds" presets still render
    y = chains.render([{"type": "bus_reverb"}, {"type": "delay", "seconds": 0.1, "mix": 1.0,
                                                "feedback": 0.0}], x)
    assert abs(int(np.argmax(np.abs(y))) - SR // 10) <= 2


def test_process_take_uses_session_bpm(tmp_path, monkeypatch):
    s = new_session("b.wav", 87.0, tmp_path)
    s.add_take("Adlib", _voice(0.5))
    seen = []
    real = chains.render
    monkeypatch.setattr(chains, "render", lambda b, a, sr=SR, bpm=None: seen.append(bpm)
                        or real(b, a, sr, bpm))
    chains.process_take(s, "Adlib", 1)
    assert seen == [87.0] and s.processed_path("Adlib", 1).exists()


# ---- shared buses -----------------------------------------------------------------

def test_shared_reverb_bus_built_once(monkeypatch):
    import pedalboard as pb
    real = pb.Reverb
    made = []
    monkeypatch.setattr(pb, "Reverb", lambda *a, **k: made.append(k) or real(*a, **k))
    v = _voice(1.0)
    takes = [MixTake("Lead", v, 0.0, pan=0.0), MixTake("Double", v, -3.0, pan=-0.7),
             MixTake("Double", v, -3.0, pan=0.7), MixTake("Adlib", v, -2.0, pan=0.4)]
    mix, res = mix_arrays(_beat(1.0), takes, fx=True, bpm=95.0)
    assert len(made) == 1 and made[0]["wet_level"] == 1.0 and made[0]["dry_level"] == 0.0
    assert made[0]["room_size"] == 0.4  # bus_reverb from DEFAULTS["Master"]
    assert res.renders == 4 and np.isfinite(mix).all()
    # the per-take preview path still uses inline reverb (one per take)
    made.clear()
    for lane in ("Lead", "Double"):
        chains.process_lane(lane, v, bpm=95.0)
    assert len(made) == 2


def test_bus_settings_from_master_and_defaults():
    st = chains.bus_settings([{"type": "highpass", "freq": 25},
                              {"type": "bus_delay", "note": "1/4", "feedback": 0.4}])
    assert st["bus_delay"]["note"] == "1/4" and st["bus_delay"]["feedback"] == 0.4
    assert st["bus_reverb"] == chains.BUS_DEFAULTS["bus_reverb"]
    assert chains.sends(chains.DEFAULTS["Lead"]) == pytest.approx((0.12, 0.08))
    assert chains.sends(chains.DEFAULTS["Double"]) == pytest.approx((0.08, 0.0))
    assert not {"reverb", "delay"} & {b["type"] for b in chains.dry_blocks(chains.DEFAULTS["Adlib"])}


def test_old_master_preset_without_bus_blocks(home, tmp_path):
    old_master = [b for b in chains.DEFAULTS["Master"] if not b["type"].startswith("bus_")]
    old_lead = [dict(b, seconds=0.3) if b["type"] == "delay" else b
                for b in chains.DEFAULTS["Lead"]]
    for b in old_lead:
        b.pop("note", None)
    chains.save_preset("Master", old_master)
    chains.save_preset("Lead", old_lead)
    s = new_session("b.wav", 100, tmp_path)
    s.add_take("Lead", _voice(1.0))
    res = mixdown(s, _beat(1.0), fx=True)
    audio, _ = sf.read(str(res.path))
    assert np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.01


# ---- loudness ---------------------------------------------------------------------

def test_lufs_reference_sine():
    x = _tone(SR * 10, amp=10 ** (-23 / 20), f=1000.0)
    assert abs(loudness.integrated_loudness(np.stack([x, x], axis=1)) + 23.0) < 0.3
    assert loudness.integrated_loudness(np.zeros((SR * 2, 2))) == float("-inf")
    assert loudness.integrated_loudness(np.ones((100, 2))) == float("-inf")  # < one block
    # gating: adding long silence does not change the integrated value
    y = np.concatenate([np.zeros(SR * 10, np.float32), x])
    assert abs(loudness.integrated_loudness(np.stack([y, y], axis=1)) + 23.0) < 0.3


def test_true_peak_exceeds_sample_peak():
    n = np.arange(4800)
    x = (0.5 * np.sin(2 * np.pi * n / 4 + np.pi / 4)).astype(np.float32)  # samples at +-0.354
    sp = float(np.max(np.abs(x)))
    tp = loudness.true_peak(np.stack([x, x], axis=1))
    assert abs(sp - 0.5 * np.sqrt(0.5)) < 1e-6 and tp > sp * 1.3 and abs(tp - 0.5) < 0.02
    assert loudness.true_peak_db(x) > 20 * np.log10(sp) + 2.5


def _phase_c_session(tmp_path):
    s = new_session("b.wav", 92.0, tmp_path)
    s.add_take("Lead", _voice(3.0, 180, 0))
    s.add_take("Double", _voice(3.0, 181, 1))
    s.add_take("Double", _voice(3.0, 179, 2))
    s.add_take("Adlib", _voice(1.5, 260, 3), start=SR)
    return s


def test_mix_hits_lufs_target_with_true_peak_ceiling(tmp_path):
    s = _phase_c_session(tmp_path)
    assert get_mix_target() == -14.0
    res = mixdown(s, _beat(3.0), fx=True)
    audio, _ = sf.read(str(res.path), dtype="float32")
    assert abs(loudness.integrated_loudness(audio) + 14.0) < 0.5
    assert abs(res.lufs + 14.0) < 0.5 and res.target_lufs == -14.0
    assert res.true_peak_db <= -1.0 + 1e-3
    assert loudness.true_peak_db(audio) <= -1.0 + 0.05  # 24-bit rounding
    # stereo: Double takes are panned apart, so L and R differ
    assert not np.allclose(audio[:, 0], audio[:, 1], atol=1e-3)
    # -9 LUFS: louder, still under the true-peak ceiling
    loud = mixdown(s, _beat(3.0), fx=True, target_lufs=-9.0)
    assert loud.lufs > res.lufs + 2 and loud.true_peak_db <= -1.0 + 1e-3
    # None: old peak-only normalize
    peak = mixdown(s, _beat(3.0), fx=True, target_lufs=None)
    a2, _ = sf.read(str(peak.path), dtype="float32")
    assert peak.target_lufs is None and np.max(np.abs(a2)) <= 10 ** (-1 / 20) + 1e-4


def test_config_mix_target_roundtrip(home):
    assert get_mix_target() == -14.0
    set_mix_target(None)
    assert get_mix_target() is None
    set_mix_target(-9)
    assert get_mix_target() == -9.0


# ---- render cache -----------------------------------------------------------------

def test_render_cache_hit_and_cleanup(tmp_path, monkeypatch):
    s = _phase_c_session(tmp_path)
    calls = []
    real = chains.render
    monkeypatch.setattr(chains, "render", lambda b, a, sr=SR, bpm=None: calls.append(len(b))
                        or real(b, a, sr, bpm))
    beat = _beat(3.0)
    r1 = mixdown(s, beat, fx=True)
    assert (r1.renders, r1.cache_hits) == (4, 0) and len(calls) == 5  # 4 takes + master
    cache = s.folder / "_cache"
    assert len(list(cache.glob("*.npy"))) == 4
    a1, _ = sf.read(str(r1.path), dtype="float32")

    calls.clear()
    r2 = mixdown(s, beat, fx=True)
    assert (r2.renders, r2.cache_hits) == (0, 4) and len(calls) == 1  # master only
    a2, _ = sf.read(str(r2.path), dtype="float32")
    assert np.allclose(a1, a2, atol=1e-6)

    # gain/pan changes reuse the cache; a preset change re-renders that lane and the old
    # entries are deleted
    s.set_take_gain("Lead", 1, -2.0)
    s.set_take_pan("Double", 1, -1.0)
    calls.clear()
    assert mixdown(s, beat, fx=True).renders == 0
    s.set_preset("Double", "Adlib")
    r4 = mixdown(s, beat, fx=True)
    assert (r4.renders, r4.cache_hits) == (2, 2)
    assert sorted(p.name for p in cache.glob("*.npy")) == r4.cache_files and len(r4.cache_files) == 4
    # muting a take drops its entry; a bpm change invalidates every entry
    s.set_take_mute("Adlib", 1, True)
    assert len(mixdown(s, beat, fx=True).cache_files) == 3
    assert len(list(cache.glob("*.npy"))) == 3
    s.bpm = 100.0
    assert mixdown(s, beat, fx=True).renders == 3


# ---- UI ---------------------------------------------------------------------------

@pytest.fixture
def win(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from recordme.ui import app as ui
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, "load_beat", lambda p: _beat(3.0))
    monkeypatch.setattr(ui, "detect_bpm", lambda b: 92.0)
    monkeypatch.setattr(ui, "detect_downbeat", lambda b, bpm: 0)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))
    w = ui.MainWindow(tmp_path / "proj")
    yield w
    w.timer.stop()
    w.close()


def _wait(w, timeout=30):
    from PySide6.QtWidgets import QApplication
    t0 = time.time()
    while w.jobs.active and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not w.jobs.active


def test_ui_pan_column_and_target_combo(win, tmp_path):
    from recordme import i18n
    from recordme.ui.widgets import PanSpin
    win.load_beat_path(tmp_path / "beat.wav")
    _wait(win)
    s = win.session
    s.add_take("Lead", _voice(3.0))
    s.add_take("Double", _voice(3.0, 181, 1))
    win._fill_table()
    assert win.table.horizontalHeaderItem(5).text() == "Pan"
    lead, dbl = win.table.cellWidget(0, 5), win.table.cellWidget(1, 5)
    assert isinstance(dbl, PanSpin) and dbl.value() == -70 and dbl.text() == "L70"
    assert lead.text() == "C" and dbl.textFromValue(25) == "R25"
    assert dbl.valueFromText("R40") == 40 and dbl.valueFromText("l15") == -15
    assert dbl.valueFromText("-30") == -30
    dbl.setValue(30)
    assert open_session(s.folder).lanes["Double"][0].pan == 0.3

    items = [win.cmb_target.itemText(i) for i in range(win.cmb_target.count())]
    assert items == ["-14 LUFS (streaming)", "-9 LUFS (loud)", "Peak only"]
    assert win.mix_target() == -14.0
    win.cmb_target.setCurrentIndex(1)
    assert get_mix_target() == -9.0 and win.mix_target() == -9.0
    win.mix()
    _wait(win)
    msg = win.statusBar().currentMessage()
    assert win.last_error == "" and "LUFS" in msg and "dBTP" in msg
    audio, _ = sf.read(str(s.folder / "Master_FullSong.wav"), dtype="float32")
    assert abs(loudness.integrated_loudness(audio) + 9.0) < 0.7
    win.cmb_target.setCurrentIndex(2)
    assert get_mix_target() is None and win.mix_target() is None

    try:
        win.switch_language("es")
        assert win.table.horizontalHeaderItem(5).text() == "Paneo"
        assert win.table.cellWidget(1, 5).text() == "D30"
        assert win.cmb_target.itemText(2) == "Solo pico" and win.mix_target() is None
    finally:
        win.switch_language("en")
        i18n.set_language("en")
