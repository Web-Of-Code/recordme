"""Custom widgets: waveform view, dBFS meter, pan spin box."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QValidator
from PySide6.QtWidgets import QSizePolicy, QSpinBox, QWidget

from ..i18n import tr
from . import theme

METER_FLOOR_DB = -60.0


def db(x: float) -> float:
    return -120.0 if x <= 1e-6 else float(20.0 * np.log10(x))


def peaks(audio: np.ndarray, columns: int) -> np.ndarray:
    """Max |sample| per column, shape (columns,). Empty audio -> zeros."""
    columns = max(int(columns), 1)
    if len(audio) == 0:
        return np.zeros(columns, dtype=np.float32)
    edges = np.linspace(0, len(audio), columns + 1).astype(int)
    a = np.abs(audio)
    out = np.zeros(columns, dtype=np.float32)
    for i in range(columns):
        lo, hi = edges[i], max(edges[i + 1], edges[i] + 1)
        out[i] = a[lo:hi].max() if lo < len(a) else 0.0
    return out


class WaveformView(QWidget):
    """Mono waveform with an optional playhead. set_audio() takes float32 mono."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._audio = np.zeros(0, dtype=np.float32)
        self._cache: tuple[int, np.ndarray] | None = None
        self.title = ""
        self.playhead: float | None = None  # 0..1

    def set_audio(self, audio: np.ndarray | None, title: str = "") -> None:
        self._audio = np.zeros(0, dtype=np.float32) if audio is None else audio
        self.title = title
        self._cache = None
        self.update()

    def set_playhead(self, frac: float | None) -> None:
        self.playhead = frac
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(theme.PANEL))
        mid = h / 2
        p.setPen(QPen(QColor(theme.EDGE)))
        p.drawLine(0, int(mid), w, int(mid))
        if len(self._audio):
            if self._cache is None or self._cache[0] != w:
                self._cache = (w, peaks(self._audio, w))
            pk = np.minimum(self._cache[1], 1.0)
            p.setPen(QPen(QColor(theme.ACCENT)))
            for x, v in enumerate(pk):
                half = float(v) * (mid - 4)
                p.drawLine(x, int(mid - half), x, int(mid + half))
        if self.playhead is not None:
            p.setPen(QPen(QColor(theme.WARN)))
            x = int(self.playhead * w)
            p.drawLine(x, 0, x, h)
        p.setPen(QColor(theme.DIM))
        p.drawText(8, 16, self.title or (tr("wave.none") if not len(self._audio) else ""))
        p.end()


class LevelMeter(QWidget):
    """Horizontal peak meter, -60..0 dBFS, with peak hold and clip indicator."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(22)
        self.setMinimumWidth(200)
        self.level_db = METER_FLOOR_DB
        self.hold_db = METER_FLOOR_DB
        self.clipped = False

    def feed(self, peak_linear: float) -> None:
        d = db(peak_linear)
        self.level_db = max(d, self.level_db - 3.0)  # fall 3 dB per tick
        if d >= self.hold_db:
            self.hold_db = d
        if peak_linear >= 0.999:
            self.clipped = True
        self.update()

    def decay(self) -> None:
        if self.level_db > METER_FLOOR_DB:
            self.level_db = max(METER_FLOOR_DB, self.level_db - 3.0)
            self.update()

    def reset(self) -> None:
        self.level_db = self.hold_db = METER_FLOOR_DB
        self.clipped = False
        self.update()

    @staticmethod
    def frac(d: float) -> float:
        return min(max((d - METER_FLOOR_DB) / -METER_FLOOR_DB, 0.0), 1.0)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(theme.PANEL))
        bar = self.frac(self.level_db) * (w - 60)
        color = theme.REC if self.level_db > -3 else theme.WARN if self.level_db > -12 else theme.OK
        p.fillRect(QRectF(0, 3, bar, h - 6), QColor(color))
        hx = self.frac(self.hold_db) * (w - 60)
        p.setPen(QPen(QColor(theme.TEXT)))
        p.drawLine(int(hx), 2, int(hx), h - 2)
        p.setPen(QColor(theme.REC if self.clipped else theme.DIM))
        txt = tr("meter.clip") if self.clipped else f"{max(self.hold_db, -99):.1f} dB"
        p.drawText(w - 58, 0, 56, h, Qt.AlignRight | Qt.AlignVCenter, txt)
        p.end()


class PanSpin(QSpinBox):
    """Pan -100..100 shown as L70 / C / R70 (letters translated); plain numbers also accepted."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setRange(-100, 100)
        self.setSingleStep(5)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def textFromValue(self, v: int) -> str:
        if v < 0:
            return f"{tr('pan.l')}{-v}"
        if v > 0:
            return f"{tr('pan.r')}{v}"
        return tr("pan.c")

    def _parse(self, text: str) -> int | None:
        s = text.strip().upper()
        if not s:
            return None
        if s == tr("pan.c").upper():
            return 0
        sign = 1
        if s.startswith(tr("pan.l").upper()):
            s, sign = s[len(tr("pan.l")):].strip(), -1
        elif s.startswith(tr("pan.r").upper()):
            s = s[len(tr("pan.r")):].strip()
        try:
            v = sign * int(s)
        except ValueError:
            return None
        return v if -100 <= v <= 100 else None

    def valueFromText(self, text: str) -> int:
        v = self._parse(text)
        return self.value() if v is None else v

    def validate(self, text: str, pos: int):
        if self._parse(text) is not None:
            return QValidator.Acceptable, text, pos
        s = text.strip().upper()
        if s in ("", "-", tr("pan.l").upper(), tr("pan.r").upper()):
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos
