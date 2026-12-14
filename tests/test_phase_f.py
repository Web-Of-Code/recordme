"""Phase F: lyrics teleprompter, Whisper labels, key detection, pitch correction."""
import json
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from recordme import SAMPLE_RATE as SR
from recordme import chains, i18n, lyrics, mixdown, pitch, transcribe
from recordme.beat import bar_samples, bar_start
from recordme.session import new_session, open_session
from recordme.ui import app as ui
from recordme.ui.preset_editor import PresetEditor
from recordme.ui.teleprompter import TeleprompterView
from recordme.ui.timeline import take_label

BPM = 120.0
N_BEAT = bar_samples(BPM) * 8   # 8 bars = 16 s


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    i18n.set_language("en")
    yield tmp_path / "home"
    i18n.set_language("en")


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def _note(midi, dur, amp=0.15):
    t = np.arange(int(dur * SR)) / SR
    f = float(pitch.midi_to_hz(midi))
    return sum(amp / h * np.sin(2 * np.pi * f * h * t) for h in range(1, 5))


def _chords(prog, dur=1.0):
    return np.concatenate([sum(_note(m, dur) for m in ch) for ch in prog]).astype(np.float32)


def _sine(f, secs, amp=0.3):
    return (amp * np.sin(2 * np.pi * f * np.arange(int(secs * SR)) / SR)).astype(np.float32)


def _peak_hz(x):
    seg = x[len(x) // 4: len(x) // 4 + SR]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    return np.argmax(spec) * SR / len(seg)


# ---- lyrics ---------------------------------------------------------------------------

LYRICS = "[Intro]\nfirst line here\nsecond line\n\n[5] fifth bar line\nsixth bar line\n[Chorus]\n"


def test_lyrics_parse_and_prompt():
    lines = lyrics.parse(LYRICS)
    assert [(l.bar, l.text) for l in lines] == [
        (1, "first line here"), (2, "second line"), (5, "fifth bar line"), (6, "sixth bar line")]
    assert lyrics.prompt(lines, 1) == (lines[0], lines[1])
    assert lyrics.prompt(lines, 3) == (lines[1], lines[2])   # line 2 holds until bar 5
    assert lyrics.prompt(lines, 6) == (lines[3], None)
    late = lyrics.parse("[3] starts late")
    assert lyrics.prompt(late, 1) == (None, late[0])
    assert lyrics.prompt([], 4) == (None, None)
    out = lyrics.with_bars("a\nb\n[9] c", {0: 2, 2: 4})
    assert out == "[2] a\nb\n[4] c"


def test_lyrics_key_roundtrip_and_old_session(tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    assert s.key is None and s.lyrics == ""
    s.set_lyrics(LYRICS)
    s.set_key("A minor")
    s.add_take("Lead", _sine(220, 1))
    s.set_take_words("Lead", 1, [[0, 4800, "first"], [4800, 9600, "line"]])
    r = open_session(s.folder)
    assert r.lyrics == LYRICS and r.key == "A minor"
    assert r.lanes["Lead"][0].words == [[0, 4800, "first"], [4800, 9600, "line"]]
    # a Phase E session.json (no key, lyrics or words) still loads
    data = json.loads(s.json_path.read_text(encoding="utf-8"))
    for k in ("key", "lyrics"):
        data.pop(k)
    for t in data["lanes"]["Lead"]:
        t.pop("words")
    s.json_path.write_text(json.dumps(data), encoding="utf-8")
    old = open_session(s.folder)
    assert old.key is None and old.lyrics == "" and old.lanes["Lead"][0].words is None


def test_teleprompter_view_follows_bar(qapp):
    tp = TeleprompterView()
    tp.resize(600, tp.HEIGHT)
    tp.set_lyrics(LYRICS)
    tp.set_bar(1)
    assert tp.texts() == ("first line here", "second line")
    tp.set_bar(5)
    assert tp.texts() == ("fifth bar line", "sixth bar line")
    tp.set_lyrics("")
    assert tp.texts() == ("", "")
    tp.grab()  # paints without error


# ---- key detection and scales ----------------------------------------------------------

C, F, G = [48, 52, 55, 60], [53, 57, 60, 65], [55, 59, 62, 67]
AM, DM, E = [45, 57, 60, 64], [50, 57, 62, 65], [52, 56, 59, 64]


def test_detect_key_major_and_minor():
    key, conf = pitch.detect_key(_chords([C, F, G, C] * 2))
    assert key == "C major" and conf > 0.7
    key, conf = pitch.detect_key(_chords([AM, DM, E, AM] * 2))
    assert key == "A minor" and conf > 0.7
    up = [[m + 5 for m in c] for c in (AM, DM, E, AM)]   # D minor
    assert pitch.detect_key(np.stack([_chords(up * 2)] * 2, axis=1))[0] == "D minor"
    assert pitch.detect_key(np.zeros(SR, np.float32)) == (None, 0.0)


def test_scale_snapping():
    assert pitch.scale_classes("C major") == (0, 2, 4, 5, 7, 9, 11)
    assert pitch.scale_classes("A minor") == (0, 2, 4, 5, 7, 9, 11)
    assert pitch.scale_classes("E minor") == (0, 2, 4, 6, 7, 9, 11)
    assert pitch.scale_classes(None) == tuple(range(12))
    assert pitch.scale_classes("chromatic") == tuple(range(12))
    m = np.array([60.3, 60.9, 61.6, 70.4, np.nan, 66.0])
    out = pitch.snap(m, "C major")
    assert list(out[:4]) == [60, 60, 62, 71] and np.isnan(out[4])
    assert out[5] in (65, 67)   # F# is between F and G
    assert list(pitch.snap(np.array([61.4]), None)) == [61]
    assert pitch.parse_key("A minor") == (9, "minor") and pitch.parse_key("H dur") is None


# ---- pitch correction ---------------------------------------------------------------------

def test_yin_tracks_tone():
    f0, hop = pitch.yin(_sine(196.0, 1.0))
    assert hop == 240
    v = f0[f0 > 0]
    assert len(v) > 0.9 * len(f0) and abs(np.median(v) - 196.0) < 1.0
    f0, _ = pitch.yin(np.zeros(SR, np.float32))
    assert not np.any(f0)


def test_tune_pulls_detuned_tone_to_scale_and_keeps_length():
    x = _sine(450.0, 2.0)      # A4 + 39 cents; A is in C major
    y = pitch.tune(x, key="C major", strength=1.0, speed_ms=0)
    assert y.shape == x.shape and y.dtype == np.float32
    assert abs(_peak_hz(y) - 440.0) <= 1.5
    assert abs(np.sqrt(np.mean(y ** 2)) - np.sqrt(np.mean(x ** 2))) < 0.03
    half = pitch.tune(x, key="C major", strength=0.5, speed_ms=0)
    assert 443 <= _peak_hz(half) <= 447
    # 425 Hz sits between G#4 (not in C major) and A4: pulled to A4, the nearest scale note
    z = pitch.tune(_sine(425.0, 2.0), key="C major", strength=1.0, speed_ms=0)
    assert abs(_peak_hz(z) - 440.0) <= 1.5
    st = pitch.tune(np.stack([x, x]), key="C major", strength=1.0, speed_ms=0)
    assert st.shape == (2, len(x)) and abs(_peak_hz(st[1]) - 440.0) <= 1.5
    assert np.array_equal(pitch.tune(x, key="C major", strength=0.0), x)


def test_tune_block_in_preset_renders(tmp_path):
    d = tmp_path / "presets"
    blk = chains.default_block("tune")
    assert blk == {"type": "tune", "strength": 0.8, "speed_ms": 40, "scale": ""}
    chains.save_preset("Tuned", [{"type": "highpass", "freq": 80},
                                 dict(blk, strength=1.0, speed_ms=0)], d)
    x = _sine(450.0, 2.0)
    y = chains.render(chains.load_preset("Tuned", d), x, key="C major")
    assert len(y) == len(x) and abs(_peak_hz(y) - 440.0) <= 1.5
    # explicit scale overrides the session key; old callers (no key) still work
    fixed = [dict(blk, strength=1.0, speed_ms=0, scale="C major")]
    assert abs(_peak_hz(chains.render(fixed, x)) - 440.0) <= 1.5
    assert len(chains.render([{"type": "gain", "gain_db": 0}], x)) == len(x)
    assert chains.has_tune(fixed) and not chains.has_tune(chains.DEFAULTS["Lead"])
    assert "" in chains.scale_choices() and "A minor" in chains.scale_choices()


def test_mixdown_cache_key_includes_key_only_with_tune(tmp_path, monkeypatch):
    s = new_session("b.wav", BPM, tmp_path)
    s.add_take("Lead", _sine(450, 1.0, 0.2))
    raw = s.raw_path("Lead", 1)
    plain = chains.dry_blocks(chains.DEFAULTS["Lead"])
    assert mixdown._cache_key(raw, plain, BPM, 0, None, "C major") == \
        mixdown._cache_key(raw, plain, BPM, 0, None, None)
    tuned = plain + [chains.default_block("tune")]
    assert mixdown._cache_key(raw, tuned, BPM, 0, None, "C major") != \
        mixdown._cache_key(raw, tuned, BPM, 0, None, "D major")
    # mixdown passes the session key down to the dry render
    seen = []
    real = chains.render
    monkeypatch.setattr(chains, "render", lambda b, a, sr=SR, bpm=None, key=None:
                        seen.append(key) or real(b, a, sr, bpm))
    s.set_key("E minor")
    mixdown.mixdown(s, beat=np.zeros((SR, 2), np.float32), fx=True, target_lufs=None)
    assert "E minor" in seen


# ---- Whisper (fake transcriber) ---------------------------------------------------------------

def test_transcribe_take_with_fake(tmp_path):
    s = new_session("b.wav", BPM, tmp_path)
    s.add_take("Lead", _sine(220, 3.0), start=2 * SR)
    got = []

    def fake(audio16):
        got.append(audio16)
        return [(0.5, 0.9, " Yeah"), (1.0, 1.4, " we "), (1.5, 2.0, "go!"), (2.1, 2.2, "  ")]

    words = transcribe.transcribe_take(s, "Lead", 1, fake)
    assert len(got[0]) == 3 * transcribe.WHISPER_SR
    assert words == [[24000, 43200, "Yeah"], [48000, 67200, "we"], [72000, 96000, "go!"]]
    assert open_session(s.folder).lanes["Lead"][0].words == words
    assert transcribe.label(words) == "Yeah we go!"
    assert transcribe.label([[0, 1, "word"]] * 10, chars=12) == "word word…"
    assert take_label(1, s.lanes["Lead"][0]) == "1  Yeah we go!"
    # timing lyric lines from the words: "we go" starts at take 1.0 s = beat 3.0 s = bar 2
    lines = lyrics.parse("yeah\nwe go now\nnot sung")
    bars = lyrics.time_lines(lines, words, 2 * SR, lambda smp: smp // bar_samples(BPM) + 1)
    assert bars == {0: 2, 1: 2}


def test_whisper_missing_is_clear(monkeypatch):
    monkeypatch.setattr(transcribe, "backend", lambda: None)
    assert not transcribe.available()
    with pytest.raises(transcribe.WhisperMissing):
        transcribe.get_transcriber()


# ---- UI wiring ------------------------------------------------------------------------------------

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


def wait(w, timeout=30):
    t0 = time.time()
    while w.jobs.active and time.time() - t0 < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert not w.jobs.active


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    beat = np.stack([_chords([AM, DM, E, AM] * 4)] * 2, axis=1)[:N_BEAT]
    monkeypatch.setattr(ui, "load_beat", lambda p: beat)
    monkeypatch.setattr(ui, "detect_bpm", lambda b: BPM)
    monkeypatch.setattr(ui, "detect_downbeat", lambda b, bpm: 0)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))
    w = ui.MainWindow(tmp_path / "proj")
    w.player = FakePlayer()
    w.ab_player_factory = FakeAB
    monkeypatch.setattr(w, "confirm", lambda t: True)
    path = tmp_path / "beat.wav"
    path.write_bytes(b"")
    w.load_beat_path(path)
    wait(w)
    w.resize(1100, 720)
    w.show()
    QApplication.processEvents()
    yield w
    w.timer.stop()
    w.close()


def test_ui_key_detected_editable_and_saved(win):
    s = win.session
    assert s.key == "A minor"                                 # detected on beat load
    assert win.cmb_key.currentData() == "A minor"
    assert win.cmb_key.currentText() == "A minor"
    win.cmb_key.setCurrentIndex(win.cmb_key.findData("D major"))
    assert open_session(s.folder).key == "D major"
    win.switch_language("fr")
    try:
        assert win.cmb_key.currentText() == "Ré majeur"
        assert win.cmb_key.itemText(0) == "Inconnue"
    finally:
        win.switch_language("en")
    win.detect_key_again()
    wait(win)
    assert s.key == "A minor" and "A minor" in win.statusBar().currentMessage()


def test_ui_lyrics_teleprompter_follows_cursor_playhead_and_recording(win, monkeypatch):
    class Dlg:
        def __init__(self, text):
            self.text_in = text

        def exec(self):
            return True

        def text(self):
            return LYRICS

    monkeypatch.setattr(win, "lyrics_dialog", Dlg)
    win.act_lyrics.trigger()
    assert win.session.lyrics == LYRICS
    assert open_session(win.session.folder).lyrics == LYRICS
    win._tick()
    assert win.prompter.texts() == ("first line here", "second line")
    win.seek(bar_start(5, BPM) + 10)                          # cursor in bar 5
    win._tick()
    assert win.prompter.bar == 5 and win.prompter.texts()[0] == "fifth bar line"
    win.seek(0)
    win.play_timeline()                                       # playhead wins over cursor
    win.player.frac = (bar_start(6, BPM) + 100) / N_BEAT
    win._tick()
    assert win.prompter.texts()[0] == "sixth bar line"
    win.stop_playback()
    # while recording: region start + time since the count-in
    win._rec = {"t0": time.monotonic() - 2.0 - 1.0, "count_in": 2.0, "loop": False,
                "region_s": 10.0, "start": bar_start(2, BPM), "check": False,
                "q": __import__("queue").Queue(), "stop": __import__("threading").Event(),
                "lane": "Lead"}
    assert abs(win.prompt_position() - (bar_start(2, BPM) + SR)) < SR * 0.1
    win._tick()
    assert win.prompter.texts()[0] == "second line"
    win._rec = None
    win.act_prompter.setChecked(False)
    assert not win.prompter.isVisible()
    win.act_prompter.setChecked(True)


def test_ui_transcribe_labels_and_time_lyrics(win, monkeypatch):
    s = win.session
    s.add_take("Lead", _sine(220, 3.0), start=bar_start(3, BPM))
    win._refresh_all()
    win.table.selectRow(0)
    monkeypatch.setattr(win, "whisper_available", lambda: False)
    win.act_transcribe.trigger()
    assert "not installed" in win.statusBar().currentMessage()
    assert s.lanes["Lead"][0].words is None
    monkeypatch.setattr(win, "whisper_available", lambda: True)
    monkeypatch.setattr(win, "transcriber",
                        lambda: (lambda a: [(0.1, 0.4, "Hello"), (2.1, 2.5, "world")]))
    win.act_transcribe.trigger()
    wait(win)
    assert s.lanes["Lead"][0].words == [[4800, 19200, "Hello"], [100800, 120000, "world"]]
    assert "Hello world" in win.table.item(0, 1).toolTip()
    win.timeline.grab()
    win.set_lyrics("hello there\nworld again")
    win.table.selectRow(0)
    win.act_time_lyrics.trigger()
    # "world" at take 2.1 s; the take starts at bar 3 (4 s) -> beat 6.1 s = bar 4
    assert s.lyrics == "[3] hello there\n[4] world again"
    assert win.prompter.lines[1].bar == 4


def test_ui_preset_editor_tune_scale(win):
    s = win.session
    s.add_take("Lead", _sine(450, 1.0))
    win._refresh_all()
    dlg = win.open_preset_editor("Lead")
    assert dlg.ab.music_key == s.key
    n = len(dlg.blocks)
    dlg.lst.setCurrentRow(n - 1)
    dlg.add_block("tune")
    assert dlg.blocks[-1]["type"] == "tune" and "scale" in dlg.param_widgets
    cmb = dlg.param_widgets["scale"]
    assert cmb.itemText(0) == "Session key"
    cmb.setCurrentIndex(cmb.findData("chromatic"))
    assert dlg.blocks[-1]["scale"] == "chromatic"
    dlg.save()
    assert chains.load_preset(s.preset_for("Lead"))[-1]["scale"] == "chromatic"
    dlg.dirty = False
    dlg.close()
