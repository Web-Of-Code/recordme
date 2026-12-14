"""i18n dictionaries, fallback, config persistence and live language switch."""
import json
import os
import string

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from recordme import SAMPLE_RATE, config, i18n
from recordme.i18n import STRINGS, tr


@pytest.fixture(autouse=True)
def reset_lang():
    i18n.set_language("en")
    yield
    i18n.set_language("en")


def _fields(text):
    return sorted((name, spec, conv) for _, name, spec, conv in string.Formatter().parse(text)
                  if name is not None)


@pytest.mark.parametrize("lang", ["fr", "es"])
def test_same_keys_as_english(lang):
    assert set(STRINGS[lang]) == set(STRINGS["en"])


@pytest.mark.parametrize("lang", ["fr", "es"])
def test_placeholders_match_english(lang):
    for key, en in STRINGS["en"].items():
        assert _fields(STRINGS[lang][key]) == _fields(en), key


def test_tr_fallbacks():
    key = "btn.stop"
    i18n.set_language("xx")
    assert i18n.language() == "en" and tr(key) == STRINGS["en"][key]
    i18n.set_language("fr")
    assert tr(key) == STRINGS["fr"][key]
    saved = STRINGS["fr"].pop(key)
    try:
        assert tr(key) == STRINGS["en"][key]
    finally:
        STRINGS["fr"][key] = saved
    STRINGS.pop("zz", None)
    i18n._lang = "zz"  # unknown language reaching tr directly
    assert tr(key) == STRINGS["en"][key]


def test_config_language_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    assert config.get_language() == "en"
    config.set_language("es")
    assert config.get_language() == "es"
    assert json.loads(config.config_path().read_text(encoding="utf-8"))["language"] == "es"
    config.set_language("fr")
    assert config.get_language() == "fr"
    assert str(config.config_path()).startswith(str(tmp_path))


def _make_window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from recordme.ui import app as ui
    QApplication.instance() or QApplication([])
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "find_default_pair", lambda: (None, None))
    return ui.MainWindow(tmp_path / "proj")


def test_window_switch_and_persist(tmp_path, monkeypatch):
    from recordme.session import new_session, open_session
    w = _make_window(tmp_path, monkeypatch)
    try:
        assert w.cmb_lang.currentData() == "en"
        en_rec, en_takes = w.btn_rec.text(), w.grp_takes.title()
        for code in ("fr", "es"):
            w.cmb_lang.setCurrentIndex(w.cmb_lang.findData(code))
            assert i18n.language() == code
            assert w.btn_rec.text() == STRINGS[code]["btn.record"] != en_rec
            assert w.grp_takes.title() == STRINGS[code]["grp.takes"] != en_takes
            assert config.get_language() == code
        # lane keys stay English with a take selected, while translated
        s = new_session("b.wav", 100, tmp_path / "sess")
        s.add_take("Double", (0.1 * np.ones(480)).astype(np.float32))
        w.session = s
        w._refresh_all()
        w.table.selectRow(0)
        assert w.selected() == ("Double", 1)
        assert w.table.item(0, 0).text() == STRINGS["es"]["lane.Double"]
        assert [w.cmb_lane.itemData(i) for i in range(w.cmb_lane.count())] == [
            "Lead", "Double", "Adlib"]
        assert "Double" in open_session(s.folder).lanes
    finally:
        w.timer.stop()
        w.close()
    # new window starts in saved language
    w2 = _make_window(tmp_path, monkeypatch)
    try:
        assert i18n.language() == "es"
        assert w2.cmb_lang.currentData() == "es"
        assert w2.btn_rec.text() == STRINGS["es"]["btn.record"]
    finally:
        w2.timer.stop()
        w2.close()
