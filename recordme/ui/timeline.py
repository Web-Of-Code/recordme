"""Timeline: bar ruler, beat overview and one row per lane with takes drawn at their start.

Click or drag to seek (the cursor, in beat samples). Clicking a take selects it. Shift+drag
on the ruler picks a bar range. The playhead (beat samples) is set from outside.
"""
from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..beat import bar_samples, bar_start, beat_samples
from ..i18n import tr
from ..session import LANES
from . import theme

LABEL_W = 56      # lane name gutter (px)
RULER_H = 18      # bar ruler height (px)
ENV_HOP = 256     # samples per envelope point


def envelope(audio: np.ndarray, hop: int = ENV_HOP) -> np.ndarray:
    """Max |sample| per hop block of mono (or channel-averaged stereo) audio."""
    a = np.abs(audio if audio.ndim == 1 else audio.mean(axis=1)).astype(np.float32)
    if len(a) == 0:
        return np.zeros(0, dtype=np.float32)
    pad = (-len(a)) % hop
    if pad:
        a = np.concatenate([a, np.zeros(pad, dtype=np.float32)])
    return a.reshape(-1, hop).max(axis=1)


def take_marks(take) -> str:
    return ("★" if take.comp else "") + ("≈" if take.align else "")


def take_label(n: int, take) -> str:
    """Text on a take block: number, marks, then the first transcript words if any."""
    from ..transcribe import label
    words = label(getattr(take, "words", None))
    return f"{n}{take_marks(take)}" + (f"  {words}" if words else "")


class TimelineView(QWidget):
    seeked = Signal(int)              # cursor moved by the user (beat sample)
    take_clicked = Signal(str, int)   # (lane, take number)
    region_bars = Signal(int, int)    # Shift+drag on the ruler: (first bar, last bar)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(130)
        self.setMinimumWidth(240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.session = None
        self._beat = None
        self._beat_env = np.zeros(0, dtype=np.float32)
        self._beat_len = 0
        self._env_cache: dict[str, tuple[str, np.ndarray, int]] = {}  # file: key, env, len
        self.takes: list[tuple[str, int, object, int, np.ndarray]] = []  # lane, n, take, len, env
        self.total = 0
        self.cursor = 0
        self.playhead: int | None = None
        self.selected: tuple[str, int] | None = None
        self.region: tuple[int, int] | None = None   # From/To in beat samples (drawn)
        self._drag: str | None = None
        self._moved = False
        self._bar_a = 1
        self.setToolTip(tr("tip.timeline"))

    # ---- model --------------------------------------------------------------

    def set_session(self, session, beat: np.ndarray | None) -> None:
        if beat is not self._beat:
            self._beat = beat
            self._beat_env = envelope(beat) if beat is not None else np.zeros(0, np.float32)
            self._beat_len = 0 if beat is None else len(beat)
        if session is not self.session:
            self.cursor = 0
            self._env_cache.clear()
        self.session = session
        self.refresh_takes()

    def _take_env(self, lane: str, n: int, take) -> tuple[int, np.ndarray]:
        raw = self.session.folder / take.file
        try:
            st = raw.stat()
            key = json.dumps([take.file, st.st_size, st.st_mtime_ns, take.align or []])
        except OSError:
            return 0, np.zeros(0, np.float32)
        hit = self._env_cache.get(take.file)
        if hit is None or hit[0] != key:
            try:
                audio = self.session.take_audio(lane, n)
            except (OSError, ValueError, RuntimeError):
                audio = np.zeros(0, np.float32)
            hit = (key, envelope(audio), len(audio))
            self._env_cache[take.file] = hit
        return hit[2], hit[1]

    def refresh_takes(self) -> None:
        self.takes = []
        if self.session is not None:
            for lane, n, t in self.session.list_takes():
                length, env = self._take_env(lane, n, t)
                self.takes.append((lane, n, t, length, env))
        ends = [self._beat_len] + [int(t.start) + length for _, _, t, length, _ in self.takes]
        self.total = max(ends) if ends else 0
        self.cursor = min(self.cursor, self.total)
        self.update()

    def set_cursor(self, sample: int) -> None:
        self.cursor = int(min(max(sample, 0), self.total))
        self.update()

    def set_playhead(self, sample: int | None) -> None:
        if sample != self.playhead:
            self.playhead = sample
            self.update()

    def set_selected(self, sel: tuple[str, int] | None) -> None:
        if sel != self.selected:
            self.selected = sel
            self.update()

    def set_region(self, region: tuple[int, int] | None) -> None:
        self.region = region
        self.update()

    # ---- geometry -----------------------------------------------------------

    def track_width(self) -> float:
        return float(max(self.width() - LABEL_W - 4, 1))

    def x_of(self, sample: float) -> float:
        if self.total <= 0:
            return float(LABEL_W)
        return LABEL_W + float(sample) / self.total * self.track_width()

    def sample_of(self, x: float) -> int:
        if self.total <= 0:
            return 0
        s = (float(x) - LABEL_W) / self.track_width() * self.total
        return int(round(min(max(s, 0.0), self.total)))

    def row_height(self) -> float:
        return max((self.height() - RULER_H) / (1 + len(LANES)), 1.0)

    def row_top(self, row: int) -> float:
        """Row 0 is the beat, rows 1.. are the lanes in LANES order."""
        return RULER_H + row * self.row_height()

    def row_at(self, y: float) -> int:
        """-1 for the ruler, 0 beat, 1..len(LANES) lanes."""
        if y < RULER_H:
            return -1
        return min(int((y - RULER_H) // self.row_height()), len(LANES))

    def take_at(self, x: float, y: float) -> tuple[str, int] | None:
        row = self.row_at(y)
        if row < 1 or x < LABEL_W:
            return None
        lane = LANES[row - 1]
        s = self.sample_of(x)
        hit = None
        for ln, n, t, length, _ in self.takes:  # later takes are drawn on top: last wins
            if ln == lane and int(t.start) <= s < int(t.start) + max(length, 1):
                hit = (ln, n)
        return hit

    def bar_at(self, sample: int) -> int:
        s = self.session
        if s is None:
            return 1
        return max(int((sample - s.grid_offset) // bar_samples(s.bpm)) + 1, 1)

    # ---- mouse --------------------------------------------------------------

    def mousePressEvent(self, e) -> None:  # noqa: N802 - Qt override
        if e.button() != Qt.LeftButton or self.total <= 0:
            return
        x, y = e.position().x(), e.position().y()
        if y < RULER_H and e.modifiers() & Qt.ShiftModifier:
            self._drag = "bars"
            self._bar_a = self.bar_at(self.sample_of(x))
            self.region_bars.emit(self._bar_a, self._bar_a)
            return
        self._drag, self._moved = "seek", False
        hit = self.take_at(x, y)
        if hit:
            self.take_clicked.emit(*hit)
        self.set_cursor(self.sample_of(x))
        self.seeked.emit(self.cursor)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        x = e.position().x()
        if self._drag == "bars":
            b = self.bar_at(self.sample_of(x))
            self.region_bars.emit(min(self._bar_a, b), max(self._bar_a, b))
        elif self._drag == "seek":
            self._moved = True
            self.set_cursor(self.sample_of(x))

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        if self._drag == "seek" and self._moved:
            self.set_cursor(self.sample_of(e.position().x()))
            self.seeked.emit(self.cursor)
        self._drag = None

    # ---- painting -----------------------------------------------------------

    def _draw_env(self, p: QPainter, env: np.ndarray, start: int, length: int,
                  top: float, h: float, color: QColor) -> None:
        if len(env) == 0 or length <= 0:
            return
        xa, xb = int(self.x_of(start)), int(np.ceil(self.x_of(start + length)))
        cols = np.arange(xa, xb + 1)
        if len(cols) < 2:
            return
        s = np.clip((cols - LABEL_W) / self.track_width() * self.total, 0, self.total) - start
        idx = np.clip(s // ENV_HOP, 0, len(env) - 1).astype(int)
        pk = np.maximum.reduceat(env, idx[:-1]) if len(idx) > 1 else env[idx]
        mid, half = top + h / 2, h / 2 - 2
        p.setPen(QPen(color))
        for c, v in zip(cols[:-1], np.minimum(pk, 1.0)):
            d = float(v) * half
            p.drawLine(int(c), int(mid - d), int(c), int(mid + d))

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(theme.PANEL))
        p.fillRect(0, 0, w, RULER_H, QColor(theme.BG))
        rh = self.row_height()
        s = self.session
        if self.region and self.total:
            x0, x1 = self.x_of(self.region[0]), self.x_of(self.region[1])
            p.fillRect(QRectF(x0, 0, max(x1 - x0, 1), h), QColor(74, 163, 255, 28))
        # ruler
        if s is not None and self.total:
            bar_px = bar_samples(s.bpm) / self.total * self.track_width()
            every = 1
            while bar_px * every < 26:
                every *= 2
            k = 1
            while True:
                b0 = bar_start(k, s.bpm, s.grid_offset)
                if b0 >= self.total:
                    break
                x = self.x_of(b0)
                major = (k - 1) % every == 0
                p.setPen(QPen(QColor(theme.DIM if major else theme.EDGE)))
                p.drawLine(int(x), RULER_H - (10 if major else 5), int(x), h)
                if major:
                    p.drawText(int(x) + 3, 12, str(k))
                if bar_px >= 48:
                    p.setPen(QPen(QColor(theme.EDGE)))
                    for j in range(1, 4):
                        xb = self.x_of(s.grid_offset + (k - 1) * bar_samples(s.bpm)
                                       + j * beat_samples(s.bpm))
                        if LABEL_W < xb < LABEL_W + self.track_width():
                            p.drawLine(int(xb), RULER_H - 4, int(xb), RULER_H)
                k += 1
        # rows
        for row in range(1 + len(LANES)):
            top = self.row_top(row)
            p.setPen(QPen(QColor(theme.EDGE)))
            p.drawLine(0, int(top), w, int(top))
            p.setPen(QColor(theme.DIM))
            name = tr("tl.beat") if row == 0 else tr(f"lane.{LANES[row - 1]}")
            p.drawText(QRectF(4, top, LABEL_W - 6, rh), Qt.AlignLeft | Qt.AlignVCenter, name)
        self._draw_env(p, self._beat_env, 0, self._beat_len, self.row_top(0), rh,
                       QColor(theme.DIM))
        for lane, n, t, length, env in self.takes:
            row = LANES.index(lane) + 1
            top = self.row_top(row) + 2
            x0, x1 = self.x_of(t.start), self.x_of(t.start + length)
            rect = QRectF(x0, top, max(x1 - x0, 2), rh - 4)
            base = QColor(theme.EDGE) if t.muted else QColor(38, 64, 92)
            p.fillRect(rect, base)
            self._draw_env(p, env, int(t.start), length, top, rh - 4,
                           QColor(theme.DIM) if t.muted else QColor(theme.ACCENT))
            if self.selected == (lane, n):
                p.setPen(QPen(QColor(theme.WARN), 2))
                p.drawRect(rect)
            p.setPen(QColor(theme.DIM if t.muted else theme.TEXT))
            text_rect = rect.adjusted(3, 0, -2, 0)
            text = p.fontMetrics().elidedText(take_label(n, t), Qt.ElideRight,
                                              max(int(text_rect.width()), 0))
            p.drawText(text_rect, Qt.AlignLeft | Qt.AlignTop, text)
        # cursor and playhead
        if self.total:
            pen = QPen(QColor(theme.TEXT))
            pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            xc = int(self.x_of(self.cursor))
            p.drawLine(xc, 0, xc, h)
            if self.playhead is not None:
                p.setPen(QPen(QColor(theme.WARN), 2))
                xp = int(self.x_of(self.playhead))
                p.drawLine(xp, 0, xp, h)
        else:
            p.setPen(QColor(theme.DIM))
            p.drawText(QRectF(LABEL_W, RULER_H, w - LABEL_W, h - RULER_H), Qt.AlignCenter,
                       tr("wave.none"))
        p.end()
