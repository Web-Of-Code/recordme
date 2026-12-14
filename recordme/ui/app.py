"""Main window: beat, record, waveform, meter, lanes/takes, presets, process, mix, playback."""
from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget, QAbstractItemView)

from .. import SAMPLE_RATE, chains
from ..beat import bar_end, bar_start, detect_bpm, detect_downbeat, load_beat, n_bars
from ..config import (add_recent, get_language, get_latency, get_mix_target, get_recent,
                      set_language as save_language, set_mix_target)
from ..devices import find_default_pair, list_devices
from ..engine import (SOUND_CHECK_S, level_advice, level_report, record_take,
                      remove_partial)
from ..pitch import KEYS, NOTES, detect_key, parse_key
from .. import i18n
from ..i18n import LANGUAGES, set_language, tr
from ..session import (DEFAULT_ROOT, LANES, DeletedTake, Session, Take, new_session,
                       open_session)
from . import theme
from .player import Player
from .teleprompter import LyricsDialog, TeleprompterView
from .timeline import TimelineView
from .widgets import LevelMeter, PanSpin, WaveformView

TICK_MS = 30
AB_MAX_S = 20.0   # longest loop the preset editor's A/B plays
MIX_TARGETS = (-14.0, -9.0, None)  # combo order; None = peak-only normalize
COL_PAN, COL_DELETE = 5, 6


@dataclass
class AlignUndo:
    """Previous alignment of each (lane, take) an align or remove-alignment changed."""
    items: list[tuple[str, Take, list | None]]


@dataclass
class CompUndo:
    lane: str
    comp: Take                        # the take auto-comp created
    muted: list[tuple[Take, bool]]    # source takes and their mute state before the comp


class Jobs(QObject):
    """Run a function on a worker thread; deliver (result, error) to a callback on the GUI thread."""

    _done = Signal(object, object, object)

    def __init__(self) -> None:
        super().__init__()
        self.active = 0
        self._done.connect(self._finish)

    def run(self, fn, callback) -> None:
        self.active += 1

        def work() -> None:
            try:
                res, err = fn(), None
            except Exception as e:  # noqa: BLE001 - surfaced to the UI
                res, err = None, e
            self._done.emit(callback, res, err)

        threading.Thread(target=work, daemon=True).start()

    def _finish(self, callback, res, err) -> None:
        self.active -= 1
        callback(res, err)


class MainWindow(QMainWindow):
    def __init__(self, root: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("RecordME")
        self.resize(1100, 720)
        self.root = Path(root) if root else DEFAULT_ROOT
        self.jobs = Jobs()
        self.player = Player()
        self.beat: np.ndarray | None = None
        self.session: Session | None = None
        self._rec: dict | None = None
        self._playing_file: Path | None = None
        # what is playing: full buffer, its beat-time origin, the sliced start (beat sample)
        self._play: dict | None = None
        self._shown_file: Path | None = None
        self.last_error = ""
        self._beat_info: tuple[str, float] | None = None
        self._lat: int | None | bool = False  # False: no device pair yet
        self._undo: list = []  # DeletedTake | AlignUndo | CompUndo of this session, newest last
        self._close_after_record = False
        set_language(get_language())
        chains.ensure_defaults()

        self._build()
        self.retranslate()
        self.statusBar().showMessage(tr("st.start"))
        self._load_devices()
        self._refresh_all()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(TICK_MS)

    # ---- construction -------------------------------------------------------

    def _build(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # beat + record
        top = self.grp_beat = QGroupBox()
        g = QGridLayout(top)
        self.btn_beat = QPushButton()
        self.btn_beat.clicked.connect(self.choose_beat)
        self.lbl_beat = QLabel()
        self.spin_bpm = QDoubleSpinBox()
        self.spin_bpm.setRange(40, 240)
        self.spin_bpm.setDecimals(1)
        self.spin_bpm.setSingleStep(0.5)
        self.spin_bpm.setValue(120)
        self.spin_bpm.valueChanged.connect(self._bpm_changed)
        self.spin_bars = QSpinBox()
        self.spin_bars.setRange(1, 4)
        self.chk_click = QCheckBox()
        self.cmb_lane = QComboBox()
        for lane in LANES:
            self.cmb_lane.addItem("", lane)
        self.btn_rec = QPushButton()
        self.btn_rec.setObjectName("rec")
        self.btn_rec.clicked.connect(self.toggle_record)
        g.addWidget(self.btn_beat, 0, 0)
        g.addWidget(self.lbl_beat, 0, 1, 1, 2)
        self.lbl_key = QLabel()
        self.cmb_key = QComboBox()
        self.cmb_key.currentIndexChanged.connect(self._key_changed)
        key_box = QHBoxLayout()
        key_box.addWidget(self.lbl_key)
        key_box.addWidget(self.cmb_key, 1)
        g.addLayout(key_box, 0, 3)
        self.lbl_bpm = QLabel()
        g.addWidget(self.lbl_bpm, 0, 4)
        g.addWidget(self.spin_bpm, 0, 5)
        self.lbl_count_in = QLabel()
        g.addWidget(self.lbl_count_in, 1, 0)
        g.addWidget(self.spin_bars, 1, 1)
        g.addWidget(self.chk_click, 1, 2)
        self.lbl_lane = QLabel()
        g.addWidget(self.lbl_lane, 1, 3)
        g.addWidget(self.cmb_lane, 1, 4)
        g.addWidget(self.btn_rec, 1, 5)
        # punch-in / loop region and bar grid
        self.lbl_from, self.lbl_to, self.lbl_grid = QLabel(), QLabel(), QLabel()
        self.spin_from = QSpinBox()
        self.spin_from.setRange(1, 1)
        self.spin_to = QSpinBox()
        self.spin_to.setRange(0, 1)  # 0 = end of beat (special value text)
        self.chk_loop = QCheckBox()
        self.spin_grid = QSpinBox()
        self.spin_grid.setRange(0, 5000)
        self.spin_grid.setSingleStep(5)
        self.spin_grid.setSuffix(" ms")
        self.spin_grid.valueChanged.connect(self._grid_changed)
        self.spin_from.valueChanged.connect(lambda _v: self._show_region())
        self.spin_to.valueChanged.connect(lambda _v: self._show_region())
        g.addWidget(self.lbl_from, 2, 0)
        g.addWidget(self.spin_from, 2, 1)
        g.addWidget(self.lbl_to, 2, 2)
        g.addWidget(self.spin_to, 2, 3)
        g.addWidget(self.chk_loop, 2, 4)
        grid_box = QHBoxLayout()
        grid_box.addWidget(self.lbl_grid)
        grid_box.addWidget(self.spin_grid, 1)
        g.addLayout(grid_box, 2, 5)
        root.addWidget(top)

        # devices
        dev = self.grp_dev = QGroupBox()
        h = QHBoxLayout(dev)
        self.cmb_in = QComboBox()
        self.cmb_out = QComboBox()
        for cmb in (self.cmb_in, self.cmb_out):
            # long WASAPI names must not force the window wide; full name in list + tooltip
            cmb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cmb.setMinimumContentsLength(22)
            cmb.view().setTextElideMode(Qt.ElideNone)
            cmb.currentIndexChanged.connect(self._device_changed)
        self.lbl_latency = QLabel()
        self.btn_cal = QPushButton()
        self.btn_cal.clicked.connect(self.calibrate)
        self.btn_check = QPushButton()
        self.btn_check.clicked.connect(self.sound_check)
        self.lbl_in, self.lbl_out = QLabel(), QLabel()
        self.cmb_lang = QComboBox()
        for code, name in LANGUAGES.items():
            self.cmb_lang.addItem(name, code)
        self.cmb_lang.blockSignals(True)
        self.cmb_lang.setCurrentIndex(self.cmb_lang.findData(i18n.language()))
        self.cmb_lang.blockSignals(False)
        self.cmb_lang.currentIndexChanged.connect(
            lambda _i: self.switch_language(self.cmb_lang.currentData()))
        for w in (self.lbl_in, self.cmb_in, self.lbl_out, self.cmb_out, self.lbl_latency,
                  self.btn_cal, self.btn_check, self.cmb_lang):
            h.addWidget(w)
        h.setStretch(1, 1)
        h.setStretch(3, 1)
        root.addWidget(dev)

        # timeline (seek) + selected take waveform + meter
        self.timeline = TimelineView()
        self.timeline.seeked.connect(self.seek)
        self.timeline.take_clicked.connect(lambda l, n: self._fill_table(select=(l, n)))
        self.timeline.region_bars.connect(self._set_region_bars)
        root.addWidget(self.timeline, 2)
        self.wave = WaveformView()
        self.wave.setMinimumHeight(64)
        root.addWidget(self.wave, 1)
        self.meter = LevelMeter()
        root.addWidget(self.meter)
        self.prompter = TeleprompterView()
        root.addWidget(self.prompter)

        # lanes (presets) + takes
        mid = QHBoxLayout()
        lanes_box = self.grp_presets = QGroupBox()
        lg = QGridLayout(lanes_box)
        self.cmb_preset: dict[str, QComboBox] = {}
        self.lbl_preset_lane: dict[str, QLabel] = {}
        self.btn_edit_preset: dict[str, QPushButton] = {}
        for r, lane in enumerate(LANES + ("Master",)):
            self.lbl_preset_lane[lane] = QLabel()
            lg.addWidget(self.lbl_preset_lane[lane], r, 0)
            if lane != "Master":
                cmb = QComboBox()
                cmb.currentTextChanged.connect(lambda name, l=lane: self._preset_changed(l, name))
                self.cmb_preset[lane] = cmb
                lg.addWidget(cmb, r, 1)
            btn = QPushButton()
            btn.clicked.connect(lambda _=False, l=lane: self.edit_preset(l))
            self.btn_edit_preset[lane] = btn
            lg.addWidget(btn, r, 2)
        lg.setColumnStretch(1, 1)
        lanes_box.setFixedWidth(300)
        mid.addWidget(lanes_box)

        takes_box = self.grp_takes = QGroupBox()
        tv = QVBoxLayout(takes_box)
        self.table = QTableWidget(0, 7)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        tv.addWidget(self.table)
        mid.addWidget(takes_box, 1)
        root.addLayout(mid, 1)

        # actions
        bar = QHBoxLayout()
        self.btn_proc = QPushButton()
        self.btn_proc_all = QPushButton()
        self.btn_mix = QPushButton()
        self.cmb_target = QComboBox()
        self._fill_targets()
        self.cmb_target.currentIndexChanged.connect(self._target_changed)
        self.btn_play_raw = QPushButton()
        self.btn_play_proc = QPushButton()
        self.btn_play_mix = QPushButton()
        self.btn_stop = QPushButton()
        self.chk_with_beat = QCheckBox()
        self.btn_proc.clicked.connect(lambda: self.process(selected_only=True))
        self.btn_proc_all.clicked.connect(lambda: self.process(selected_only=False))
        self.btn_mix.clicked.connect(self.mix)
        self.btn_play_raw.clicked.connect(lambda: self.play_selected(processed=False))
        self.btn_play_proc.clicked.connect(lambda: self.play_selected(processed=True))
        self.btn_play_mix.clicked.connect(self.play_master)
        self.btn_stop.clicked.connect(self.stop_playback)
        for w in (self.btn_proc, self.btn_proc_all, self.btn_mix, self.cmb_target):
            bar.addWidget(w)
        bar.addStretch(1)
        for w in (self.chk_with_beat, self.btn_play_raw, self.btn_play_proc, self.btn_play_mix,
                  self.btn_stop):
            bar.addWidget(w)
        root.addLayout(bar)
        self._build_menu()

    def _build_menu(self) -> None:
        mb = self.menuBar()
        self.menu_file = mb.addMenu("")
        self.act_open = QAction(self)
        self.act_open.setShortcut(QKeySequence.Open)
        self.act_open.triggered.connect(self.choose_project)
        self.menu_recent = self.menu_file.addMenu("")
        self.menu_recent.aboutToShow.connect(self._fill_recent)
        self.act_new_project = QAction(self)
        self.act_new_project.triggered.connect(self.new_project_for_beat)
        self.act_quit = QAction(self)
        self.act_quit.setShortcut(QKeySequence.Quit)
        self.act_quit.triggered.connect(self.close)
        self.menu_file.insertAction(self.menu_recent.menuAction(), self.act_open)
        self.menu_file.addAction(self.act_new_project)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_quit)
        self.menu_edit = mb.addMenu("")
        self.act_undo = QAction(self)
        self.act_undo.setShortcut(QKeySequence.Undo)
        self.act_undo.triggered.connect(self.undo_delete)
        self.menu_edit.addAction(self.act_undo)

        self.menu_transport = mb.addMenu("")
        self.act_record = QAction(self)
        self.act_record.setShortcut(QKeySequence("R"))
        self.act_record.triggered.connect(self.toggle_record)
        self.act_play = QAction(self)
        self.act_play.setShortcut(QKeySequence("Space"))
        self.act_play.triggered.connect(self.toggle_play)
        self.act_mute = QAction(self)
        self.act_mute.setShortcut(QKeySequence("M"))
        self.act_mute.triggered.connect(self.toggle_mute_selected)
        self.act_delete = QAction(self)
        self.act_delete.setShortcut(QKeySequence.Delete)
        self.act_delete.triggered.connect(self.delete_selected)
        self.act_loop = QAction(self)
        self.act_loop.setShortcut(QKeySequence("L"))
        self.act_loop.triggered.connect(self.chk_loop.toggle)
        for a in (self.act_record, self.act_play, self.act_mute, self.act_delete, self.act_loop):
            self.menu_transport.addAction(a)
        self.menu_transport.addSeparator()
        self.act_lane: dict[str, QAction] = {}
        for i, lane in enumerate(LANES):
            a = QAction(self)
            a.setShortcut(QKeySequence(str(i + 1)))
            a.triggered.connect(lambda _=False, k=i: self.cmb_lane.setCurrentIndex(k))
            self.act_lane[lane] = a
            self.menu_transport.addAction(a)

        self.menu_vocals = mb.addMenu("")
        self.act_align_doubles = QAction(self)
        self.act_align_doubles.triggered.connect(self.align_doubles)
        self.act_align_selected = QAction(self)
        self.act_align_selected.triggered.connect(self.align_selected)
        self.act_clear_align = QAction(self)
        self.act_clear_align.triggered.connect(self.clear_align_selected)
        self.act_comp = QAction(self)
        self.act_comp.triggered.connect(self.comp_lane)
        for a in (self.act_align_doubles, self.act_align_selected, self.act_clear_align):
            self.menu_vocals.addAction(a)
        self.menu_vocals.addSeparator()
        self.menu_vocals.addAction(self.act_comp)
        self.menu_vocals.addSeparator()
        self.act_detect_key = QAction(self)
        self.act_detect_key.triggered.connect(self.detect_key_again)
        self.menu_vocals.addAction(self.act_detect_key)

        self.menu_lyrics = mb.addMenu("")
        self.act_lyrics = QAction(self)
        self.act_lyrics.setShortcut(QKeySequence("Ctrl+L"))
        self.act_lyrics.triggered.connect(self.edit_lyrics)
        self.act_prompter = QAction(self)
        self.act_prompter.setCheckable(True)
        self.act_prompter.setChecked(True)
        self.act_prompter.toggled.connect(self.prompter.setVisible)
        self.act_transcribe = QAction(self)
        self.act_transcribe.triggered.connect(lambda: self.transcribe(selected_only=True))
        self.act_transcribe_all = QAction(self)
        self.act_transcribe_all.triggered.connect(lambda: self.transcribe(selected_only=False))
        self.act_time_lyrics = QAction(self)
        self.act_time_lyrics.triggered.connect(self.time_lyrics)
        for a in (self.act_lyrics, self.act_prompter):
            self.menu_lyrics.addAction(a)
        self.menu_lyrics.addSeparator()
        for a in (self.act_transcribe, self.act_transcribe_all, self.act_time_lyrics):
            self.menu_lyrics.addAction(a)

    def _fill_recent(self) -> None:
        self.menu_recent.clear()
        items = get_recent()
        if not items:
            a = self.menu_recent.addAction(tr("act.no_recent"))
            a.setEnabled(False)
        for folder in items:
            a = self.menu_recent.addAction(Path(folder).name)
            a.setToolTip(folder)
            a.triggered.connect(lambda _=False, f=folder: self.open_project(f))

    def retranslate(self) -> None:
        """Set every static text in the current language, then refill dynamic parts."""
        self.grp_beat.setTitle(tr("grp.beat"))
        self.grp_dev.setTitle(tr("grp.devices"))
        self.grp_presets.setTitle(tr("grp.presets"))
        self.grp_takes.setTitle(tr("grp.takes"))
        self.btn_beat.setText(tr("btn.load_beat"))
        self.lbl_bpm.setText(tr("lbl.bpm"))
        self.lbl_count_in.setText(tr("lbl.count_in"))
        self.lbl_lane.setText(tr("lbl.lane"))
        self.lbl_in.setText(tr("lbl.in"))
        self.lbl_out.setText(tr("lbl.out"))
        self.chk_click.setText(tr("chk.click"))
        self.chk_with_beat.setText(tr("chk.with_beat"))
        self.btn_cal.setText(tr("btn.calibrate"))
        self.btn_proc.setText(tr("btn.process_sel"))
        self.btn_proc_all.setText(tr("btn.process_all"))
        self.btn_mix.setText(tr("btn.mix"))
        self.btn_play_raw.setText(tr("btn.play_raw"))
        self.btn_play_proc.setText(tr("btn.play_proc"))
        self.btn_play_mix.setText(tr("btn.play_master"))
        self.btn_stop.setText(tr("btn.stop"))
        self.menu_file.setTitle(tr("menu.file"))
        self.menu_edit.setTitle(tr("menu.edit"))
        self.menu_recent.setTitle(tr("act.recent"))
        self.act_open.setText(tr("act.open_project"))
        self.act_new_project.setText(tr("act.new_project"))
        self.act_quit.setText(tr("act.quit"))
        self.act_undo.setText(tr("act.undo_delete"))
        self.menu_vocals.setTitle(tr("menu.vocals"))
        self.act_align_doubles.setText(tr("act.align_doubles"))
        self.act_align_selected.setText(tr("act.align_selected"))
        self.act_clear_align.setText(tr("act.clear_align"))
        self.act_comp.setText(tr("act.comp"))
        self.act_detect_key.setText(tr("act.detect_key"))
        self.menu_lyrics.setTitle(tr("menu.lyrics"))
        self.act_lyrics.setText(tr("act.edit_lyrics"))
        self.act_prompter.setText(tr("act.show_prompter"))
        self.act_transcribe.setText(tr("act.transcribe"))
        self.act_transcribe_all.setText(tr("act.transcribe_all"))
        self.act_time_lyrics.setText(tr("act.time_lyrics"))
        self.lbl_key.setText(tr("lbl.key"))
        self.cmb_key.setToolTip(tr("tip.key"))
        self.prompter.setToolTip(tr("tip.prompter"))
        self._fill_keys()
        self.lbl_from.setText(tr("lbl.from_bar"))
        self.lbl_to.setText(tr("lbl.to_bar"))
        self.spin_to.setSpecialValueText(tr("spin.end"))
        self.chk_loop.setText(tr("chk.loop"))
        self.lbl_grid.setText(tr("lbl.grid"))
        self.btn_check.setText(tr("btn.sound_check"))
        self.menu_transport.setTitle(tr("menu.transport"))
        self.act_record.setText(tr("act.record"))
        self.act_play.setText(tr("act.play"))
        self.act_mute.setText(tr("act.mute"))
        self.act_delete.setText(tr("act.delete"))
        self.act_loop.setText(tr("act.loop"))
        for lane, a in self.act_lane.items():
            a.setText(tr("act.lane", lane=tr(f"lane.{lane}")))
        for i, lane in enumerate(LANES):
            self.cmb_lane.setItemText(i, tr(f"lane.{lane}"))
            self.lbl_preset_lane[lane].setText(tr(f"lane.{lane}"))
        self.lbl_preset_lane["Master"].setText(tr("lane.Master"))
        for b in self.btn_edit_preset.values():
            b.setText(tr("btn.edit_preset"))
            b.setToolTip(tr("tip.edit_preset"))
        self.timeline.setToolTip(tr("tip.timeline"))
        self.table.setHorizontalHeaderLabels(
            [tr("col.lane"), tr("col.take"), tr("col.gain"), tr("col.mute"), tr("col.processed"),
             tr("col.pan"), ""])
        self.cmb_target.setToolTip(tr("tip.target"))
        self._fill_targets()
        self._show_beat_info()
        self._show_latency()
        self._refresh_all()

    def switch_language(self, code: str) -> None:
        """Change the UI language live and remember it."""
        set_language(code)
        save_language(code)
        self.retranslate()

    def _show_beat_info(self) -> None:
        self.lbl_beat.setText(tr("lbl.no_beat") if self._beat_info is None
                              else tr("lbl.beat_info", name=self._beat_info[0],
                                      secs=self._beat_info[1]))

    def _show_latency(self) -> None:
        if self._lat is False:
            self.lbl_latency.setText("")
        else:
            self.lbl_latency.setText(tr("lbl.not_calibrated") if self._lat is None
                                     else tr("lbl.latency", n=self._lat, ms=self._lat / 48))

    def _load_devices(self) -> None:
        try:
            devs = list_devices()
            din, dout = find_default_pair()
        except Exception as e:  # noqa: BLE001 - no audio stack (CI/offscreen)
            self.statusBar().showMessage(tr("st.no_audio", err=e))
            return
        for cmb, want, key in ((self.cmb_in, din, "inputs"), (self.cmb_out, dout, "outputs")):
            cmb.blockSignals(True)
            for d in devs:
                if getattr(d, key):
                    cmb.addItem(f"{d.index}: {d.name}", d.index)
            if want is not None:
                cmb.setCurrentIndex(max(cmb.findData(want), 0))
            cmb.blockSignals(False)
        self._device_changed()

    # ---- state helpers ------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.jobs.active > 0 or self._rec is not None

    def _fail(self, err: Exception | str) -> None:
        self.last_error = str(err)
        self.statusBar().showMessage(tr("st.error", err=err))

    def confirm(self, text: str) -> bool:
        return QMessageBox.question(self, "RecordME", text) == QMessageBox.Yes

    def _devices(self) -> tuple[int, int] | None:
        i, o = self.cmb_in.currentData(), self.cmb_out.currentData()
        return None if i is None or o is None else (int(i), int(o))

    def _refresh_all(self) -> None:
        has_s = self.session is not None
        rec = self._rec is not None
        idle = not self.busy
        self.btn_beat.setEnabled(idle)
        self.btn_rec.setEnabled((has_s and self.jobs.active == 0 and self._devices() is not None)
                                or rec)
        self.btn_rec.setText(tr("btn.stop") if rec else tr("btn.record"))
        self.btn_cal.setEnabled(idle and self._devices() is not None)
        for b in (self.btn_proc, self.btn_proc_all, self.btn_mix):
            b.setEnabled(idle and has_s)
        for b in (self.btn_play_raw, self.btn_play_proc, self.btn_play_mix):
            b.setEnabled(not rec and has_s)
        self.spin_bpm.setEnabled(idle)
        self.act_open.setEnabled(idle)
        self.menu_recent.setEnabled(idle)
        self.act_new_project.setEnabled(idle and has_s)
        self.act_undo.setEnabled(idle and bool(self._undo))
        for a in (self.act_align_doubles, self.act_align_selected, self.act_clear_align,
                  self.act_comp, self.act_detect_key, self.act_lyrics, self.act_transcribe,
                  self.act_transcribe_all, self.act_time_lyrics):
            a.setEnabled(idle and has_s)
        self.cmb_key.setEnabled(idle and has_s)
        for w in (self.spin_from, self.spin_to, self.chk_loop, self.spin_grid):
            w.setEnabled(idle and has_s)
        self.btn_check.setEnabled(has_s and not self.busy and self._devices() is not None)
        for b in self.btn_edit_preset.values():
            b.setEnabled(has_s and idle)
        self._fill_presets()
        self._fill_table()

    def _fill_presets(self) -> None:
        names = chains.list_presets()
        for lane, cmb in self.cmb_preset.items():
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItems(names)
            want = self.session.preset_for(lane) if self.session else lane
            if want not in names:
                cmb.addItem(want)  # preset file missing: keep it visible
            cmb.setCurrentText(want)
            cmb.setEnabled(self.session is not None)
            cmb.blockSignals(False)

    def _fill_table(self, select: tuple[str, int] | None = None) -> None:
        keep = select or self.selected()
        self.timeline.set_session(self.session, self.beat)
        self._show_region()
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        if self.session:
            for lane, n, tk in self.session.list_takes():
                r = self.table.rowCount()
                self.table.insertRow(r)
                item = QTableWidgetItem(tr(f"lane.{lane}"))
                item.setData(Qt.UserRole, lane)
                self.table.setItem(r, 0, item)
                marks = ("  ★" if tk.comp else "") + ("  ≈" if tk.align else "") + \
                    ("  ⚠" if tk.dropouts else "")
                take_item = QTableWidgetItem(f"{n}{marks}")
                take_item.setData(Qt.UserRole, n)
                tips = []
                if tk.comp:
                    src = ", ".join(dict.fromkeys(f for _, _, f in tk.comp))
                    tips.append(tr("tip.comp", n=len(tk.comp), src=src))
                if tk.align:
                    tips.append(tr("tip.aligned", segs=len(tk.align)))
                if tk.dropouts:
                    tips.append(tr("tip.dropouts", n=tk.dropouts))
                if tk.words:
                    from ..transcribe import text as words_text
                    words = words_text(tk.words)
                    tips.append(tr("tip.words", text=words if len(words) <= 300
                                   else words[:300] + "…"))
                if tips:
                    take_item.setToolTip("\n".join(tips))
                self.table.setItem(r, 1, take_item)
                spin = QDoubleSpinBox()
                spin.setRange(-60, 24)
                spin.setSingleStep(0.5)
                spin.setValue(tk.gain_db)
                spin.valueChanged.connect(lambda v, l=lane, k=n: self._gain_changed(l, k, v))
                self.table.setCellWidget(r, 2, spin)
                chk = QCheckBox()
                chk.setChecked(tk.muted)
                chk.toggled.connect(lambda v, l=lane, k=n: self._mute_changed(l, k, v))
                self.table.setCellWidget(r, 3, chk)
                done = self.session.processed_path(lane, n).exists()
                self.table.setItem(r, 4, QTableWidgetItem(tr("cell.yes") if done else "-"))
                pan = PanSpin()
                pan.setValue(int(round(tk.pan * 100)))
                pan.setToolTip(tr("tip.pan"))
                pan.valueChanged.connect(lambda v, l=lane, k=n: self._pan_changed(l, k, v))
                self.table.setCellWidget(r, COL_PAN, pan)
                btn = QPushButton(tr("btn.delete"))
                btn.clicked.connect(lambda _=False, l=lane, k=n: self.delete_take(l, k))
                self.table.setCellWidget(r, COL_DELETE, btn)
                if keep == (lane, n):
                    self.table.selectRow(r)
        self.table.blockSignals(False)
        self._selection_changed()

    def selected(self) -> tuple[str, int] | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        r = rows[0].row()
        return self.table.item(r, 0).data(Qt.UserRole), int(self.table.item(r, 1).data(Qt.UserRole))

    def _selection_changed(self) -> None:
        sel = self.selected()
        self.timeline.set_selected(sel)
        if not sel or not self.session:
            self._shown_file = None
            self._shown_start = None
            self.wave.set_audio(None)
            return
        raw = self.session.raw_path(*sel)
        proc = self.session.processed_path(*sel)
        path = proc if proc.exists() and self._show_processed else raw
        self._shown_file = path
        audio = sf.read(str(path), dtype="float32")[0] if path == proc else \
            self.session.take_audio(*sel)
        kind = tr("wave.processed") if path == proc else tr("wave.raw")
        self._shown_start = int(self.session._take(*sel).start)
        self.wave.set_audio(audio, tr("wave.title", lane=tr(f"lane.{sel[0]}"), n=sel[1], kind=kind))

    _show_processed = False
    _shown_start: int | None = None

    # ---- beat & session -----------------------------------------------------

    def choose_beat(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("dlg.load_beat"), "", tr("dlg.audio_filter"))
        if path:
            self.load_beat_path(path)

    def load_beat_path(self, path: str | Path, reuse: bool = True) -> None:
        """Load a beat and open its latest project (reuse) or start a new one."""
        self.statusBar().showMessage(tr("st.loading_beat"))

        def work():
            beat = load_beat(path)
            bpm = detect_bpm(beat)
            try:
                offset = detect_downbeat(beat, bpm)
            except Exception:  # noqa: BLE001 - grid is a convenience; fall back to 0
                offset = 0
            return beat, bpm, offset, self._safe_key(beat)

        def done(res, err) -> None:
            if err:
                self._fail(err)
            else:
                beat, bpm, offset, key = res
                session = new_session(path, bpm, self.root, reuse=reuse)
                if session.grid_offset == 0 and offset:
                    session.grid_offset = int(offset)
                    session.save()
                if session.key is None and key:
                    session.set_key(key)
                self._session_loaded(session, beat)
            self._refresh_all()

        self.jobs.run(work, done)
        self._refresh_all()

    def new_project_for_beat(self) -> None:
        if self.session and not self.busy:
            self.load_beat_path(self.session.beat_path, reuse=False)

    def choose_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("dlg.open_project"), str(self.root))
        if folder:
            self.open_project(folder)

    def _locate_beat(self, old: str) -> str:
        """Ask for a moved beat file; '' if cancelled."""
        if QMessageBox.question(self, "RecordME", tr("dlg.beat_missing", path=old)) \
                != QMessageBox.Yes:
            return ""
        path, _ = QFileDialog.getOpenFileName(self, tr("dlg.load_beat"), "",
                                              tr("dlg.audio_filter"))
        return path

    def open_project(self, folder: str | Path) -> None:
        """Open an existing project folder; its beat loads from beat_path (BPM from session)."""
        if self.busy:
            return
        try:
            s = open_session(folder)
        except (OSError, ValueError, KeyError) as e:
            self._fail(e)
            return
        if not Path(s.beat_path).exists():
            new = self._locate_beat(s.beat_path)
            if not new:
                return
            s.beat_path = new
            s.save()
        self.statusBar().showMessage(tr("st.loading_beat"))

        def work():
            beat = load_beat(s.beat_path)
            return beat, (self._safe_key(beat) if s.key is None else None)

        def done(res, err) -> None:
            if err:
                self._fail(err)
            else:
                beat, key = res
                if key:
                    s.set_key(key)
                self._session_loaded(s, beat)
            self._refresh_all()

        self.jobs.run(work, done)
        self._refresh_all()

    def _session_loaded(self, session: Session, beat: np.ndarray) -> None:
        self.beat = beat
        self.session = session
        self._undo.clear()
        self._beat_info = (Path(session.beat_path).name, len(beat) / SAMPLE_RATE)
        self._show_beat_info()
        self.spin_bpm.blockSignals(True)
        self.spin_bpm.setValue(session.bpm)
        self.spin_bpm.blockSignals(False)
        self.spin_grid.blockSignals(True)
        self.spin_grid.setValue(int(round(session.grid_offset * 1000 / SAMPLE_RATE)))
        self.spin_grid.blockSignals(False)
        self.spin_from.setValue(1)
        self.spin_to.setValue(0)
        self._update_bar_ranges()
        self._fill_keys()
        self.prompter.set_lyrics(session.lyrics)
        self.statusBar().showMessage(tr("st.session", folder=session.folder))
        try:
            add_recent(session.folder)
        except OSError:
            pass
        self._offer_recovery()

    def _offer_recovery(self) -> None:
        """Turn leftover partial takes into real takes if the user agrees."""
        parts = self.session.find_partials() if self.session else []
        if not parts or not self.confirm(tr("dlg.recover", n=len(parts))):
            return
        n = 0
        for p in parts:
            try:
                n += len(self.session.recover_partial(p))
            except (OSError, ValueError) as e:
                self._fail(e)
                return
        self.statusBar().showMessage(tr("st.recovered", n=n))
        self._refresh_all()

    # ---- key ------------------------------------------------------------------

    @staticmethod
    def _safe_key(beat: np.ndarray) -> str | None:
        """Detected key of the beat, None if detection fails (it is a convenience)."""
        try:
            return detect_key(beat)[0]
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def key_text(key: str | None) -> str:
        """Display name of a key in the current language ("La mineur")."""
        k = parse_key(key)
        if k is None:
            return tr("key.unknown")
        names = tr("key.notes").split()
        return tr("key.name", note=names[k[0]] if len(names) == 12 else NOTES[k[0]],
                  mode=tr(f"key.{k[1]}"))

    def _fill_keys(self) -> None:
        cur = self.session.key if self.session else None
        self.cmb_key.blockSignals(True)
        self.cmb_key.clear()
        self.cmb_key.addItem(tr("key.unknown"), None)
        for k in KEYS:
            self.cmb_key.addItem(self.key_text(k), k)
        i = self.cmb_key.findData(cur) if cur else 0
        self.cmb_key.setCurrentIndex(max(i, 0))
        self.cmb_key.blockSignals(False)

    def _key_changed(self, _i: int) -> None:
        if self.session:
            self.session.set_key(self.cmb_key.currentData())

    def detect_key_again(self) -> None:
        if not self.session or self.beat is None or self.busy:
            return
        beat = self.beat
        self.statusBar().showMessage(tr("st.detecting_key"))

        def done(res, err) -> None:
            if err:
                self._fail(err)
            elif res[0] is None:
                self.statusBar().showMessage(tr("st.key_unknown"))
            else:
                self.session.set_key(res[0])
                self._fill_keys()
                self.statusBar().showMessage(tr("st.key", name=self.key_text(res[0]),
                                                conf=res[1]))
            self._refresh_all()

        self.jobs.run(lambda: detect_key(beat), done)
        self._refresh_all()

    # ---- lyrics / transcripts -------------------------------------------------

    def lyrics_dialog(self, text: str):
        return LyricsDialog(text, self)

    def edit_lyrics(self) -> None:
        if not self.session or self.busy:
            return
        dlg = self.lyrics_dialog(self.session.lyrics)
        if dlg.exec():
            self.set_lyrics(dlg.text())

    def set_lyrics(self, text: str) -> None:
        self.session.set_lyrics(text)
        self.prompter.set_lyrics(text)
        from ..lyrics import parse
        self.statusBar().showMessage(tr("st.lyrics_saved", n=len(parse(text))))

    def transcriber(self):
        """Whisper transcriber (tests replace this); raises WhisperMissing without one."""
        from ..transcribe import get_transcriber
        return get_transcriber()

    def whisper_available(self) -> bool:
        from ..transcribe import available
        return available()

    def transcribe(self, selected_only: bool) -> None:
        if not self.session or self.busy:
            return
        if not self.whisper_available():
            self.statusBar().showMessage(tr("st.no_whisper"))
            return
        sel = self.selected()
        if selected_only and not sel:
            self.statusBar().showMessage(tr("st.select_first"))
            return
        items = [sel] if selected_only else [(l, n) for l, n, _ in self.session.list_takes()]
        if not items:
            self.statusBar().showMessage(tr("st.nothing"))
            return
        from ..transcribe import transcribe_take
        s = self.session
        self.statusBar().showMessage(tr("st.transcribing", n=len(items)))

        def work():
            fn = self.transcriber()
            return [len(transcribe_take(s, l, n, fn)) for l, n in items]

        def done(res, err) -> None:
            if err:
                self._fail(err)
            else:
                self.statusBar().showMessage(tr("st.transcribed", n=len(res), words=sum(res)))
            self._refresh_all()

        self.jobs.run(work, done)
        self._refresh_all()

    def time_lyrics(self) -> None:
        """Pin lyric lines to bars using the selected take's transcript."""
        from ..lyrics import parse, time_lines, with_bars
        s = self.session
        sel = self.selected()
        if not s or self.busy:
            return
        if not sel:
            self.statusBar().showMessage(tr("st.select_first"))
            return
        tk = s._take(*sel)
        if not tk.words:
            self.statusBar().showMessage(tr("st.no_words"))
            return
        lines = parse(s.lyrics)
        if not lines:
            self.statusBar().showMessage(tr("st.no_lyrics"))
            return
        bars = time_lines(lines, tk.words, int(tk.start), self.timeline.bar_at)
        if bars:
            self.set_lyrics(with_bars(s.lyrics, bars))
        self.statusBar().showMessage(tr("st.lyrics_timed", n=len(bars), total=len(lines)))

    def prompt_position(self) -> int:
        """Beat sample the teleprompter follows: the recording position while recording,
        else the playhead while playing, else the cursor."""
        r = self._rec
        if r is not None and not r.get("check"):
            rec_s = max(time.monotonic() - r["t0"] - r["count_in"], 0.0)
            if r["loop"] and r["region_s"] > 0:
                rec_s %= r["region_s"]
            return int(r.get("start", 0) + rec_s * SAMPLE_RATE)
        ph = self.playhead()
        return self.cursor if ph is None else ph

    def _bpm_changed(self, v: float) -> None:
        if self.session:
            self.session.bpm = float(v)
            self.session.save()
            self._update_bar_ranges()

    def _grid_changed(self, ms: int) -> None:
        if self.session:
            self.session.grid_offset = int(round(ms * SAMPLE_RATE / 1000))
            self.session.save()
            self._update_bar_ranges()

    def _update_bar_ranges(self) -> None:
        n = 1
        if self.session and self.beat is not None:
            n = n_bars(len(self.beat), self.session.bpm, self.session.grid_offset)
        self.spin_from.setRange(1, n)
        self.spin_to.setRange(0, n)
        self._show_region()

    def _show_region(self) -> None:
        """Shade the From/To bars on the timeline unless they cover the whole beat."""
        region = None
        if self.session and self.beat is not None and (
                self.spin_from.value() > 1 or self.spin_to.value() > 0):
            r = self._region()
            if r is not None:
                region = (r[0], r[1] if r[1] is not None else len(self.beat))
        self.timeline.set_region(region)

    def _set_region_bars(self, first: int, last: int) -> None:
        """Shift+drag on the timeline ruler: From/To bars."""
        if not self.session or self.busy:
            return
        self.spin_from.setValue(first)
        self.spin_to.setValue(last)

    def _region(self) -> tuple[int, int | None] | None:
        """(start, end) samples of the From/To bars; end None = end of beat. None if empty."""
        s = self.session
        a, b = self.spin_from.value(), self.spin_to.value()
        if b and b < a:
            return None
        start = bar_start(a, s.bpm, s.grid_offset)
        end = bar_end(b, s.bpm, s.grid_offset) if b else None
        if start >= (end if end is not None else len(self.beat)):
            return None
        return start, end

    def _device_changed(self) -> None:
        for cmb in (self.cmb_in, self.cmb_out):
            cmb.setToolTip(cmb.currentText())
        d = self._devices()
        if d:
            import sounddevice as sd
            try:
                lat = get_latency(sd.query_devices(d[0])["name"], sd.query_devices(d[1])["name"])
            except Exception:  # noqa: BLE001
                lat = None
            self.player.out_dev = d[1]
            self._lat = lat
            self._show_latency()
        self._refresh_all()

    # ---- recording ----------------------------------------------------------

    def toggle_record(self) -> None:
        self._capture(check=False)

    def sound_check(self) -> None:
        """Play a few seconds of the region and rate the mic level; nothing is saved."""
        self._capture(check=True)

    def _capture(self, check: bool) -> None:
        if self._rec:
            self._rec["stop"].set()
            self.statusBar().showMessage(tr("st.stopping"))
            return
        if not (self.session and self.beat is not None) or self.jobs.active:
            return
        devs = self._devices()
        if not devs:
            self._fail(tr("st.no_devices"))
            return
        region = self._region()
        if region is None:
            self._fail(tr("st.bad_region"))
            return
        start, end = region
        lane = self.cmb_lane.currentData()
        s = self.session
        bpm, bars, offset = s.bpm, self.spin_bars.value(), s.grid_offset
        click = self.chk_click.isChecked() and not check
        loop = self.chk_loop.isChecked() and not check
        if check:
            end = min(end if end is not None else len(self.beat),
                      start + int(SOUND_CHECK_S * SAMPLE_RATE))
        stop, meter_q = threading.Event(), queue.Queue()
        count_in_s = bars * 4 * 60.0 / bpm
        region_s = ((end if end is not None else len(self.beat)) - start) / SAMPLE_RATE
        partial = None if check else s.partial_path(lane)
        self._rec = {"stop": stop, "q": meter_q, "t0": time.monotonic(), "count_in": count_in_s,
                     "lane": lane, "partial": partial, "check": check, "loop": loop,
                     "region_s": region_s, "start": start}
        self.meter.reset()
        beat = self.beat
        meta = {"lane": lane, "beat_path": s.beat_path}

        def work():
            return record_take(beat, bpm, devs[0], devs[1], bars, click, None, stop,
                               on_meter=meter_q.put, partial_path=partial, partial_meta=meta,
                               start_sample=start, end_sample=end, loop=loop,
                               grid_offset=offset)

        self.jobs.run(work, self._record_done)
        self._refresh_all()

    def _record_done(self, res, err) -> None:
        rec, self._rec = self._rec, None
        if err:
            self._fail(err)
            if rec and not rec["check"]:
                self._offer_recovery()  # whatever reached the partial file before the error
        elif rec and rec["check"]:
            peak, floor = level_report(res.vocal)
            advice = "".join(tr(k) for k in level_advice(peak, floor))
            self.statusBar().showMessage(
                tr("st.check_result", peak=peak, floor=floor, advice=advice))
            self._refresh_all()
        elif rec:
            passes = [a for a in (res.passes if res.passes is not None else [res.vocal])
                      if len(a)]
            take = None
            for a in passes:
                take = self.session.add_take(rec["lane"], a, res.dropouts, res.start_sample)
            remove_partial(rec["partial"])
            n = len(self.session.lanes[rec["lane"]])
            if take is None:
                msg = tr("st.empty_take")
            elif len(passes) > 1:
                msg = tr("st.saved_passes", n=len(passes), lane=tr(f"lane.{rec['lane']}"))
            else:
                msg = tr("st.saved_take", file=take.file, peak=res.peak_db)
            self.statusBar().showMessage(
                msg + (tr("st.clipped") if res.clipped else "")
                + (tr("st.dropouts", n=res.dropouts) if res.dropouts else ""))
            self._show_processed = False
            self._refresh_all()
            if take is not None:
                self._fill_table(select=(rec["lane"], n))
        else:
            self._refresh_all()
        if self._close_after_record:
            self.close()

    # ---- takes --------------------------------------------------------------

    def _gain_changed(self, lane: str, n: int, v: float) -> None:
        self.session.set_take_gain(lane, n, v)

    def _mute_changed(self, lane: str, n: int, v: bool) -> None:
        self.session.set_take_mute(lane, n, v)

    def _pan_changed(self, lane: str, n: int, v: int) -> None:
        self.session.set_take_pan(lane, n, v / 100.0)

    def _preset_changed(self, lane: str, name: str) -> None:
        if self.session and name:
            self.session.set_preset(lane, name)

    def delete_take(self, lane: str, n: int) -> None:
        if self.busy:
            return
        if not self.confirm(tr("dlg.delete", lane=tr(f"lane.{lane}"), n=n)):
            return
        self._undo.append(self.session.delete_take(lane, n))
        self.statusBar().showMessage(tr("st.deleted", lane=tr(f"lane.{lane}"), n=n))
        self._refresh_all()

    def delete_selected(self) -> None:
        sel = self.selected()
        if sel:
            self.delete_take(*sel)

    def toggle_mute_selected(self) -> None:
        sel = self.selected()
        if not sel or not self.session or self._rec:
            return
        tk = self.session.lanes[sel[0]][sel[1] - 1]
        self.session.set_take_mute(sel[0], sel[1], not tk.muted)
        self._fill_table(select=sel)

    def undo_delete(self) -> None:
        if self.busy or not self.session:
            return
        if not self._undo:
            self.statusBar().showMessage(tr("st.nothing_undo"))
            return
        rec = self._undo.pop()
        if isinstance(rec, AlignUndo):
            self._undo_align(rec)
            return
        if isinstance(rec, CompUndo):
            self._undo_comp(rec)
            return
        try:
            self.session.restore_take(rec)
        except OSError as e:
            self._fail(e)
            self._refresh_all()
            return
        n = self.session.lanes[rec.lane].index(rec.take) + 1
        self.statusBar().showMessage(tr("st.restored", lane=tr(f"lane.{rec.lane}"), n=n))
        self._refresh_all()
        self._fill_table(select=(rec.lane, n))

    def _number(self, lane: str, take: Take) -> int | None:
        takes = self.session.lanes[lane]
        return next((i + 1 for i, t in enumerate(takes) if t is take), None)

    def _undo_align(self, rec: AlignUndo) -> None:
        last = None
        for lane, take, prev in rec.items:
            n = self._number(lane, take)
            if n is not None:
                self.session.set_take_align(lane, n, prev)
                last = (lane, n)
        if last:
            self.statusBar().showMessage(tr("st.undo_align", lane=tr(f"lane.{last[0]}"),
                                            n=last[1]))
        self._refresh_all()

    def _undo_comp(self, rec: CompUndo) -> None:
        n = self._number(rec.lane, rec.comp)
        if n is not None:
            self.session.delete_take(rec.lane, n)  # to _trash, like a delete
        for take, was in rec.muted:
            take.muted = was
        self.session.save()
        self.statusBar().showMessage(tr("st.undo_comp", lane=tr(f"lane.{rec.lane}")))
        self._refresh_all()

    # ---- vocals: align / comp -------------------------------------------------

    def _run_align(self, targets: list[tuple[str, int]]) -> None:
        from ..align import align_take, guide_take
        s = self.session
        g = guide_take(s)
        if g is None:
            self.statusBar().showMessage(tr("st.no_guide"))
            return
        before = [(l, s._take(l, n), list(s._take(l, n).align or []) or None)
                  for l, n in targets]
        self.statusBar().showMessage(tr("st.aligning", n=len(targets), g=g))

        def work():
            return [align_take(s, l, n, g) for l, n in targets]

        def done(res, err) -> None:
            if err:
                self._fail(err)
            else:
                self._undo.append(AlignUndo(before))
                segs = sum(len(r.segments) for r in res)
                ms = float(np.mean([r.mean_shift_ms for r in res])) if res else 0.0
                self.statusBar().showMessage(tr("st.aligned", n=len(res), g=g, segs=segs, ms=ms))
            self._refresh_all()

        self.jobs.run(work, done)
        self._refresh_all()

    def align_doubles(self) -> None:
        if not self.session or self.busy:
            return
        targets = [(l, n) for l, n, _ in self.session.list_takes("Double")]
        if not targets:
            self.statusBar().showMessage(tr("st.no_doubles"))
            return
        self._run_align(targets)

    def align_selected(self) -> None:
        sel = self.selected()
        if not self.session or self.busy:
            return
        if not sel:
            self.statusBar().showMessage(tr("st.select_first"))
            return
        if sel[0] == "Lead":
            self.statusBar().showMessage(tr("st.align_lead"))
            return
        self._run_align([sel])

    def clear_align_selected(self) -> None:
        sel = self.selected()
        if not self.session or self.busy or not sel:
            return
        take = self.session._take(*sel)
        if not take.align:
            return
        self._undo.append(AlignUndo([(sel[0], take, list(take.align))]))
        self.session.set_take_align(*sel, None)
        self.statusBar().showMessage(tr("st.align_cleared", lane=tr(f"lane.{sel[0]}"), n=sel[1]))
        self._refresh_all()

    def comp_lane(self) -> None:
        if not self.session or self.busy:
            return
        from ..comp import auto_comp
        s = self.session
        lane = LANES[max(self.cmb_lane.currentIndex(), 0)]
        cands = [(n, t) for _, n, t in s.list_takes(lane) if not t.muted]
        if len(cands) < 2:
            self.statusBar().showMessage(tr("st.comp_needs", lane=tr(f"lane.{lane}")))
            return
        muted = [(t, t.muted) for _, t in cands]
        self.statusBar().showMessage(tr("st.comping", lane=tr(f"lane.{lane}")))

        def done(res, err) -> None:
            if err:
                self._fail(err)
            else:
                comp = s.lanes[lane][res.number - 1]
                self._undo.append(CompUndo(lane, comp, muted))
                src = ", ".join(str(n) for n in dict.fromkeys(res.choice))
                self.statusBar().showMessage(tr("st.comped", lane=tr(f"lane.{lane}"),
                                                n=res.number, src=src))
            self._refresh_all()
            if not err:
                self._fill_table(select=(lane, res.number))

        self.jobs.run(lambda: auto_comp(s, lane), done)
        self._refresh_all()

    # ---- process / mix ------------------------------------------------------

    def process(self, selected_only: bool) -> None:
        if not self.session or self.busy:
            return
        sel = self.selected()
        items = [(l, n) for l, n, _ in self.session.list_takes()
                 if not selected_only or (l, n) == sel]
        if not items:
            self.statusBar().showMessage(tr("st.nothing"))
            return
        s = self.session
        self.statusBar().showMessage(tr("st.processing", n=len(items)))

        def work():
            return [chains.process_take(s, l, n, preset=s.preset_for(l)) for l, n in items]

        def done(res, err) -> None:
            if err:
                self._fail(err)
            else:
                self.statusBar().showMessage(tr("st.processed", n=len(res)))
                self._show_processed = True
            self._refresh_all()

        self.jobs.run(work, done)
        self._refresh_all()

    def mix(self) -> None:
        if not self.session or self.beat is None or self.busy:
            return
        from ..mixdown import mixdown
        s, beat = self.session, self.beat
        self.statusBar().showMessage(tr("st.mixing"))

        def done(res, err) -> None:
            if err:
                self._fail(err)
            else:
                self.statusBar().showMessage(
                    tr("st.mixed", name=res.path.name, n=res.n_takes, lufs=res.lufs,
                       tp=res.true_peak_db, peak=res.peak_db, gain=res.applied_gain_db))
            self._refresh_all()

        target = self.mix_target()
        self.jobs.run(lambda: mixdown(s, beat=beat, fx=True, target_lufs=target), done)
        self._refresh_all()

    def _fill_targets(self) -> None:
        """Loudness target items in the current language; selection from config."""
        cur = get_mix_target()
        targets = list(MIX_TARGETS) + ([cur] if cur not in MIX_TARGETS else [])
        names = {-14.0: tr("mix.target_14"), -9.0: tr("mix.target_9"), None: tr("mix.peak_only")}
        self.cmb_target.blockSignals(True)
        self.cmb_target.clear()
        for v in targets:
            self.cmb_target.addItem(names[v] if v in names else f"{v:g} LUFS", v)
        self.cmb_target.setCurrentIndex(targets.index(cur))
        self.cmb_target.blockSignals(False)

    def mix_target(self) -> float | None:
        return self.cmb_target.currentData()

    def _target_changed(self, _i: int) -> None:
        set_mix_target(self.cmb_target.currentData())

    def calibrate(self) -> None:
        devs = self._devices()
        if not devs or self.busy:
            return
        if not self.confirm(tr("dlg.calibrate")):
            return
        from ..calibrate import MIN_CONFIDENCE, MIN_LEVEL_DB, run_calibration
        self.statusBar().showMessage(tr("st.calibrating"))

        def done(res, err) -> None:
            if err:
                self._fail(err)
            elif res.ok:
                self.statusBar().showMessage(
                    tr("st.calibrated", n=res.delay_samples, ms=res.delay_samples / 48,
                       conf=res.confidence))
            elif res.reason == "level":
                self.statusBar().showMessage(
                    tr("st.rejected_level", db=res.level_db, min=MIN_LEVEL_DB))
            else:
                self.statusBar().showMessage(
                    tr("st.rejected", conf=res.confidence, min=MIN_CONFIDENCE))
            self._device_changed()

        self.jobs.run(lambda: run_calibration(*devs), done)
        self._refresh_all()

    # ---- playback -----------------------------------------------------------

    @property
    def cursor(self) -> int:
        """Seek position (beat sample) set on the timeline; playback starts here."""
        return self.timeline.cursor

    def _start_play(self, audio: np.ndarray, origin: int, path: Path | None = None) -> int:
        """Play audio, whose sample 0 is beat sample `origin`, from the cursor (from the start
        when the cursor is outside it). Returns the beat sample playback starts at."""
        off = self.cursor - origin
        if not 0 <= off < len(audio):
            off = 0
        self._play = {"audio": audio, "origin": origin, "at": origin + off,
                      "len": len(audio) - off, "path": path}
        self._playing_file = path
        self.player.play(audio[off:])
        return origin + off

    def playhead(self) -> int | None:
        """Beat sample being played, or None."""
        pos = self.player.position()
        if pos is None or self._play is None:
            return None
        return int(self._play["at"] + pos * self._play["len"])

    def seek(self, sample: int) -> None:
        """Move the cursor; if something is playing, continue it from there."""
        self.timeline.set_cursor(sample)
        if self._play is not None and self.player.position() is not None:
            p = self._play
            self._start_play(p["audio"], p["origin"], p["path"])

    def play_selected(self, processed: bool) -> None:
        sel = self.selected()
        if not sel or not self.session:
            self.statusBar().showMessage(tr("st.select_first"))
            return
        path = self.session.processed_path(*sel) if processed else self.session.raw_path(*sel)
        if not path.exists():
            self.statusBar().showMessage(tr("st.not_processed"))
            return
        audio = (sf.read(str(path), dtype="float32")[0] if processed
                 else self.session.take_audio(*sel))
        self._show_processed = processed
        self._selection_changed()
        tk = self.session.lanes[sel[0]][sel[1] - 1]
        origin = tk.start
        if self.chk_with_beat.isChecked() and self.beat is not None:
            gain = 10 ** (tk.gain_db / 20)
            n = max(len(self.beat), tk.start + len(audio))
            mix = np.zeros((n, 2), dtype=np.float32)
            mix[: len(self.beat)] += self.beat
            mix[tk.start: tk.start + len(audio)] += (audio * gain)[:, None]
            audio, origin = np.clip(mix, -1.0, 1.0), 0
        self._start_play(audio, origin, path)
        self.statusBar().showMessage(tr("st.playing", name=path.name))

    def play_master(self) -> None:
        if not self.session:
            return
        path = self.session.folder / "Master_FullSong.wav"
        if not path.exists():
            self.statusBar().showMessage(tr("st.no_master"))
            return
        audio, _ = sf.read(str(path), dtype="float32")
        self._start_play(audio, 0, path)
        self.statusBar().showMessage(tr("st.playing", name=path.name))

    def play_timeline(self) -> None:
        """Beat plus unmuted takes (gain, pan, processed file if present; no FX) from the
        cursor."""
        if not self.session or self.beat is None:
            return
        from ..mixdown import arrangement
        at = self._start_play(arrangement(self.session, self.beat), 0)
        self.statusBar().showMessage(tr("st.playing_timeline", secs=at / SAMPLE_RATE))

    def toggle_play(self) -> None:
        """Space: stop if playing; else play the timeline from the cursor."""
        if self._rec or not self.session:
            return
        if self.player.position() is not None:
            self.stop_playback()
            return
        self.play_timeline()

    def stop_playback(self) -> None:
        self.player.stop()
        self._playing_file = None
        self._play = None
        self.wave.set_playhead(None)
        self.timeline.set_playhead(None)

    # ---- preset editor --------------------------------------------------------

    def ab_player_factory(self):
        from .ab import ABPlayer
        return ABPlayer(self.player.out_dev)

    def _ab_source(self, lane: str) -> tuple[np.ndarray | None, str]:
        """Audio the preset editor loops: for Master the timeline mix, else the selected take
        (or the lane's first unmuted take); at most AB_MAX_S from the cursor."""
        s = self.session
        n_max = int(AB_MAX_S * SAMPLE_RATE)
        if lane == "Master":
            if self.beat is None:
                return None, ""
            from ..mixdown import arrangement
            full = arrangement(s, self.beat)
            a = self.cursor if self.cursor < len(full) else 0
            seg = full[a: a + n_max]
            return seg, tr("pe.src_mix", secs=len(seg) / SAMPLE_RATE, at=a / SAMPLE_RATE)
        sel = self.selected()
        if sel is None or sel[0] != lane:
            cand = [(l, n) for l, n, t in s.list_takes(lane) if not t.muted]
            sel = cand[0] if cand else sel
        if sel is None:
            return None, ""
        tk = s._take(*sel)
        audio = s.take_audio(*sel)
        off = self.cursor - tk.start
        if not 0 <= off < len(audio):
            off = 0
        seg = audio[off: off + n_max]
        return seg, tr("pe.src_take", lane=tr(f"lane.{sel[0]}"), n=sel[1],
                       secs=len(seg) / SAMPLE_RATE, at=(tk.start + off) / SAMPLE_RATE)

    def open_preset_editor(self, lane: str):
        """Build the editor for a lane's preset ("Master" for the master chain)."""
        from .preset_editor import PresetEditor
        name = chains.MASTER_PRESET if lane == "Master" else self.session.preset_for(lane)
        src, desc = self._ab_source(lane)
        return PresetEditor(name, lane, self, source=src, source_desc=desc,
                            bpm=self.session.bpm, player=self.ab_player_factory(),
                            key=self.session.key)

    def edit_preset(self, lane: str) -> None:
        if not self.session or self.busy:
            return
        self.stop_playback()
        dlg = self.open_preset_editor(lane)
        dlg.exec()
        self.preset_editor_done(dlg, lane)

    def preset_editor_done(self, dlg, lane: str) -> None:
        """Save as assigns the new preset to the lane; preset lists refresh."""
        if dlg.assigned and lane != "Master":
            self.session.set_preset(lane, dlg.assigned)
        self._refresh_all()

    # ---- closing ------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        """Never drop a take: stop and save it first; ask before abandoning a running job."""
        if self._rec is not None:
            if self._close_after_record or self.confirm(tr("dlg.close_recording")):
                self._close_after_record = True
                self._rec["stop"].set()
                self.statusBar().showMessage(tr("st.stopping"))
            event.ignore()  # _record_done saves the take, then closes again
            return
        if self.jobs.active and not self.confirm(tr("dlg.close_busy")):
            event.ignore()
            return
        try:
            self.player.stop()
        except Exception:  # noqa: BLE001 - audio stack may be gone at shutdown
            pass
        event.accept()

    # ---- timer --------------------------------------------------------------

    def _tick(self) -> None:
        if self._rec:
            q = self._rec["q"]
            try:
                while True:
                    self.meter.feed(q.get_nowait())
            except queue.Empty:
                pass
            r = self._rec
            el = time.monotonic() - r["t0"]
            if not r["stop"].is_set():
                lane = tr(f"lane.{r['lane']}")
                rec_s = el - r["count_in"]
                if rec_s < 0:
                    msg = tr("st.count_in", secs=-rec_s)
                elif r["check"]:
                    msg = tr("st.check_running", secs=max(r["region_s"] - rec_s, 0.0))
                elif r["loop"] and r["region_s"] > 0:
                    msg = tr("st.recording_pass", lane=lane, k=int(rec_s // r["region_s"]) + 1,
                             secs=rec_s % r["region_s"])
                else:
                    msg = tr("st.recording", lane=lane, secs=rec_s)
                self.statusBar().showMessage(msg)
        else:
            self.meter.decay()
        ph = self.playhead()
        self.timeline.set_playhead(ph)
        if self.session is not None and self.prompter.isVisible():
            self.prompter.set_bar(self.timeline.bar_at(self.prompt_position()))
        frac = None
        if ph is not None and self._shown_start is not None and len(self.wave._audio):
            frac = (ph - self._shown_start) / len(self.wave._audio)
            frac = frac if 0.0 <= frac < 1.0 else None
        self.wave.set_playhead(frac)


def run(root: Path | None = None, beat: str | None = None) -> int:
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.STYLE)
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    icon = base / "assets" / "RecordME.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    win = MainWindow(root)
    win.show()
    if beat:
        win.load_beat_path(beat)
    return app.exec()
