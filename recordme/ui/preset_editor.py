"""Preset editor dialog: edit a chain's blocks and hear it against the saved preset (live A/B)."""
from __future__ import annotations

import copy
import re

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QInputDialog, QLabel, QListWidget,
                               QMessageBox, QPushButton, QVBoxLayout)

from .. import chains
from ..i18n import tr
from .ab import ABController, ABPlayer

NAME_RE = re.compile(r"^[\w\- ]+$")


def block_label(b: dict) -> str:
    name = tr(f"block.{b['type']}") if f"block.{b['type']}" in _known_blocks() else b["type"]
    if b["type"] in ("highpass", "lowpass", "lowshelf", "highshelf", "peak", "deess") \
            and "freq" in b:
        name += f"  {float(b['freq']):g} Hz"
    if b["type"] in chains.NOTE_TYPES and b.get("note"):
        name += f"  {b['note']}"
    if b["type"] in chains.SCALE_TYPES:
        name += f"  {scale_label(str(b.get('scale') or ''))}"
    return name


def scale_label(scale: str) -> str:
    """"" -> session key, "chromatic", or a key name in the current language."""
    from ..pitch import CHROMATIC
    if not scale:
        return tr("scale.session")
    if scale == CHROMATIC:
        return tr("scale.chromatic")
    from .app import MainWindow
    return MainWindow.key_text(scale)


def _known_blocks() -> set[str]:
    return {f"block.{t}" for t in chains.BLOCK_SPECS}


class PresetEditor(QDialog):
    """Edits preset `name`. lane is the lane key ("Lead"...) or "Master"; it names the dialog
    and is the lane a Save as assigns the new preset to (`assigned`). source: mono or stereo
    float32 audio looped by the A/B player (None disables A/B)."""

    def __init__(self, name: str, lane: str, parent=None, *, source: np.ndarray | None = None,
                 source_desc: str = "", bpm: float | None = None, player=None,
                 directory=None, key: str | None = None) -> None:
        super().__init__(parent)
        self.name = name
        self.lane = lane
        self.directory = directory
        self.saved = copy.deepcopy(chains.load_preset(name, directory))
        self.blocks = copy.deepcopy(self.saved)
        self.dirty = False
        self.assigned: str | None = None
        self.ab: ABController | None = None
        self._source_desc = source_desc
        self._build()
        if source is not None and len(source):
            self.ab = ABController(player if player is not None else ABPlayer(), source, bpm,
                                   key=key)
            self.ab.rendered.connect(self._ab_rendered)
            self.ab.failed.connect(lambda e: self.lbl_ab.setText(tr("pe.error", err=e)))
            self.ab.busy.connect(lambda b: self.lbl_ab.setText(tr("pe.rendering") if b
                                                               else tr("pe.ready")))
            self.ab.set_a(self.saved)
            self.ab.set_b(self.blocks, immediate=True)
            self.ab.player.select("B")
        self._enable_ab()
        self._fill_list(0)
        self._retitle()

    # ---- construction -------------------------------------------------------

    def _build(self) -> None:
        self.resize(720, 460)
        root = QVBoxLayout(self)
        body = QHBoxLayout()
        left = QGroupBox(tr("pe.blocks"))
        lv = QVBoxLayout(left)
        self.lst = QListWidget()
        self.lst.currentRowChanged.connect(lambda _r: self._show_params())
        lv.addWidget(self.lst, 1)
        add_row = QHBoxLayout()
        self.cmb_add = QComboBox()
        for t in chains.BLOCK_SPECS:
            self.cmb_add.addItem(tr(f"block.{t}"), t)
        self.btn_add = QPushButton(tr("pe.add"))
        self.btn_add.clicked.connect(lambda: self.add_block(self.cmb_add.currentData()))
        add_row.addWidget(self.cmb_add, 1)
        add_row.addWidget(self.btn_add)
        lv.addLayout(add_row)
        move_row = QHBoxLayout()
        self.btn_remove = QPushButton(tr("pe.remove"))
        self.btn_up = QPushButton(tr("pe.up"))
        self.btn_down = QPushButton(tr("pe.down"))
        self.btn_remove.clicked.connect(self.remove_block)
        self.btn_up.clicked.connect(lambda: self.move_block(-1))
        self.btn_down.clicked.connect(lambda: self.move_block(1))
        for b in (self.btn_remove, self.btn_up, self.btn_down):
            move_row.addWidget(b)
        lv.addLayout(move_row)
        body.addWidget(left, 1)

        right = self.grp_params = QGroupBox(tr("pe.params"))
        self.form = QFormLayout(right)
        body.addWidget(right, 1)
        root.addLayout(body, 1)

        ab = QGroupBox(tr("pe.ab"))
        av = QVBoxLayout(ab)
        row = QHBoxLayout()
        self.lbl_compare = QLabel(tr("pe.compare"))
        self.cmb_a = QComboBox()
        self.cmb_a.addItem(tr("pe.a_saved"), "saved")
        self.cmb_a.addItem(tr("pe.a_raw"), "raw")
        self.cmb_a.currentIndexChanged.connect(self._a_mode_changed)
        self.btn_play = QPushButton(tr("pe.play"))
        self.btn_play.clicked.connect(self.toggle_loop)
        self.btn_a = QPushButton(tr("pe.a"))
        self.btn_b = QPushButton(tr("pe.b"))
        self.grp_ab = QButtonGroup(self)
        for k, b in (("A", self.btn_a), ("B", self.btn_b)):
            b.setCheckable(True)
            self.grp_ab.addButton(b)
            b.clicked.connect(lambda _=False, key=k: self.select(key))
        self.btn_b.setChecked(True)
        for w in (self.lbl_compare, self.cmb_a, self.btn_play, self.btn_a, self.btn_b):
            row.addWidget(w)
        row.addStretch(1)
        av.addLayout(row)
        self.lbl_source = QLabel()
        self.lbl_ab = QLabel()
        av.addWidget(self.lbl_source)
        av.addWidget(self.lbl_ab)
        root.addWidget(ab)

        bottom = QHBoxLayout()
        self.lbl_status = QLabel()
        self.btn_save = QPushButton(tr("pe.save"))
        self.btn_save_as = QPushButton(tr("pe.save_as"))
        self.btn_close = QPushButton(tr("pe.close"))
        self.btn_save.clicked.connect(self.save)
        self.btn_save_as.clicked.connect(lambda: self.save_as())
        self.btn_close.clicked.connect(self.close)
        bottom.addWidget(self.lbl_status, 1)
        for b in (self.btn_save, self.btn_save_as, self.btn_close):
            bottom.addWidget(b)
        self.btn_save_as.setVisible(self.lane != "Master")  # mixdown always uses "Master"
        root.addLayout(bottom)

    def _enable_ab(self) -> None:
        on = self.ab is not None
        for w in (self.cmb_a, self.btn_play, self.btn_a, self.btn_b):
            w.setEnabled(on)
        self.lbl_source.setText(tr("pe.source", desc=self._source_desc) if on
                                else tr("pe.no_source"))

    def _retitle(self) -> None:
        self.setWindowTitle(tr("pe.title", name=self.name, lane=tr(f"lane.{self.lane}"))
                            + (" *" if self.dirty else ""))

    # ---- block list ---------------------------------------------------------

    def current(self) -> int:
        return self.lst.currentRow()

    def _fill_list(self, select: int | None = None) -> None:
        keep = self.current() if select is None else select
        self.lst.blockSignals(True)
        self.lst.clear()
        for b in self.blocks:
            self.lst.addItem(block_label(b))
        self.lst.blockSignals(False)
        if self.blocks:
            self.lst.setCurrentRow(min(max(keep, 0), len(self.blocks) - 1))
        self._show_params()

    def _clear_form(self) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)

    def _show_params(self) -> None:
        self._clear_form()
        self.param_widgets: dict[str, object] = {}
        i = self.current()
        n = len(self.blocks)
        self.btn_remove.setEnabled(0 <= i < n)
        self.btn_up.setEnabled(0 < i < n)
        self.btn_down.setEnabled(0 <= i < n - 1)
        if not 0 <= i < n:
            return
        b = self.blocks[i]
        specs = chains.BLOCK_SPECS.get(b["type"])
        if specs is None:
            self.form.addRow(QLabel(tr("pe.unknown", type=b["type"])))
            return
        if b["type"] in chains.NOTE_TYPES:
            cmb = QComboBox()
            for note in chains.NOTE_CHOICES:
                cmb.addItem(note or tr("note.off"), note)
            cur = str(b.get("note") or "")
            if cmb.findData(cur) < 0:
                cmb.addItem(cur, cur)  # a note value from a hand-edited preset
            cmb.setCurrentIndex(cmb.findData(cur))
            cmb.currentIndexChanged.connect(lambda _i, c=cmb: self.set_note(c.currentData()))
            self.form.addRow(tr("param.note"), cmb)
            self.param_widgets["note"] = cmb
        if b["type"] in chains.SCALE_TYPES:
            cmb = QComboBox()
            for sc in chains.scale_choices():
                cmb.addItem(scale_label(sc), sc)
            cur = str(b.get("scale") or "")
            if cmb.findData(cur) < 0:
                cmb.addItem(cur, cur)  # a scale from a hand-edited preset
            cmb.setCurrentIndex(cmb.findData(cur))
            cmb.currentIndexChanged.connect(lambda _i, c=cmb: self.set_scale(c.currentData()))
            self.form.addRow(tr("param.scale"), cmb)
            self.param_widgets["scale"] = cmb
        for key, default, lo, hi, step, dec in specs:
            spin = QDoubleSpinBox()
            spin.setDecimals(dec)
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setValue(float(b.get(key, default)))
            spin.valueChanged.connect(lambda v, k=key, d=dec: self.set_param(k, v, d))
            if key == "seconds" and b["type"] in chains.NOTE_TYPES:
                spin.setEnabled(not b.get("note"))
            self.form.addRow(tr(f"param.{key}"), spin)
            self.param_widgets[key] = spin
        if b["type"] in chains.BUS_TYPES:
            note = QLabel(tr("pe.bus_note"))
            note.setWordWrap(True)
            self.form.addRow(note)

    # ---- edits --------------------------------------------------------------

    def set_param(self, key: str, value: float, decimals: int = 2) -> None:
        i = self.current()
        if not 0 <= i < len(self.blocks):
            return
        v = int(round(value)) if decimals == 0 else round(float(value), decimals)
        if self.blocks[i].get(key) == v:
            return
        self.blocks[i][key] = v
        self.lst.item(i).setText(block_label(self.blocks[i]))
        self._changed()

    def set_note(self, note: str) -> None:
        i = self.current()
        if not 0 <= i < len(self.blocks):
            return
        b = self.blocks[i]
        if note:
            b["note"] = note
        else:
            b.pop("note", None)
            b.setdefault("seconds", round(chains.delay_seconds({"note": "1/8D"},
                                                               chains.FALLBACK_BPM), 3))
        w = self.param_widgets.get("seconds")
        if w is not None:
            w.setEnabled(not note)
            w.blockSignals(True)
            w.setValue(float(b.get("seconds", 0.3)))
            w.blockSignals(False)
        self.lst.item(i).setText(block_label(b))
        self._changed()

    def set_scale(self, scale: str) -> None:
        i = self.current()
        if not 0 <= i < len(self.blocks) or self.blocks[i].get("scale", "") == scale:
            return
        self.blocks[i]["scale"] = scale
        self.lst.item(i).setText(block_label(self.blocks[i]))
        self._changed()

    def add_block(self, block_type: str) -> None:
        i = self.current()
        at = len(self.blocks) if i < 0 else i + 1
        self.blocks.insert(at, chains.default_block(block_type))
        self._fill_list(at)
        self._changed()

    def remove_block(self) -> None:
        i = self.current()
        if 0 <= i < len(self.blocks):
            del self.blocks[i]
            self._fill_list(min(i, len(self.blocks) - 1))
            self._changed()

    def move_block(self, step: int) -> None:
        i = self.current()
        j = i + step
        if 0 <= i < len(self.blocks) and 0 <= j < len(self.blocks):
            self.blocks[i], self.blocks[j] = self.blocks[j], self.blocks[i]
            self._fill_list(j)
            self._changed()

    def _changed(self) -> None:
        self.dirty = self.blocks != self.saved
        self._retitle()
        self.lbl_status.setText("")
        if self.ab is not None:
            self.ab.set_b(self.blocks)

    # ---- save ---------------------------------------------------------------

    def save(self) -> None:
        chains.save_preset(self.name, self.blocks, self.directory)
        self.saved = copy.deepcopy(self.blocks)
        self.dirty = False
        self._retitle()
        self.lbl_status.setText(tr("pe.saved", name=self.name))
        if self.ab is not None and self.cmb_a.currentData() == "saved":
            self.ab.set_a(self.saved)

    def ask_name(self) -> str:
        name, ok = QInputDialog.getText(self, "RecordME", tr("pe.name_prompt"),
                                        text=f"{self.name} 2")
        return name.strip() if ok else ""

    def save_as(self, name: str | None = None) -> bool:
        name = (self.ask_name() if name is None else name).strip()
        if not name:
            return False
        if not NAME_RE.match(name):
            self.lbl_status.setText(tr("pe.bad_name"))
            return False
        self.name = name
        self.assigned = name
        self.save()
        return True

    # ---- A/B ----------------------------------------------------------------

    def _a_mode_changed(self, _i: int) -> None:
        if self.ab is not None:
            self.ab.set_a(self.saved if self.cmb_a.currentData() == "saved" else None)

    def select(self, key: str) -> None:
        if self.ab is None:
            return
        self.ab.player.select(key)
        (self.btn_a if key == "A" else self.btn_b).setChecked(True)

    def toggle_loop(self) -> None:
        if self.ab is None:
            return
        p = self.ab.player
        try:
            if p.playing:
                p.stop()
            else:
                p.start()
        except Exception as e:  # noqa: BLE001 - no output device
            self.lbl_ab.setText(tr("pe.error", err=e))
        self.btn_play.setText(tr("pe.stop") if p.playing else tr("pe.play"))

    def _ab_rendered(self, _slot: str) -> None:
        if self.ab is not None and not self.ab.pending:
            self.lbl_ab.setText(tr("pe.ready"))

    # ---- closing ------------------------------------------------------------

    def confirm(self, text: str) -> bool:
        return QMessageBox.question(self, "RecordME", text) == QMessageBox.Yes

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self.dirty and not self.confirm(tr("pe.unsaved", name=self.name)):
            event.ignore()
            return
        if self.ab is not None:
            try:
                self.ab.player.stop()
            except Exception:  # noqa: BLE001 - audio stack may be gone
                pass
        event.accept()

    def reject(self) -> None:  # Esc goes through closeEvent's unsaved-changes check
        self.close()
