"""Teleprompter (current and next lyric line, large) and the lyrics editor dialog."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QSizePolicy,
                               QVBoxLayout, QWidget)

from ..i18n import tr
from ..lyrics import LyricLine, parse, prompt
from . import theme


class TeleprompterView(QWidget):
    """Shows the line at the current bar big and bold, the next one smaller underneath.
    Text is elided, so the widget never forces the window wider."""

    HEIGHT = 66

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumWidth(120)
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lines: list[LyricLine] = []
        self.bar = 1
        self.current: LyricLine | None = None
        self.next: LyricLine | None = None

    def set_lyrics(self, text: str) -> None:
        self.lines = parse(text)
        self._update_lines(force=True)

    def set_bar(self, bar: int) -> None:
        if bar != self.bar:
            self.bar = bar
            self._update_lines()

    def _update_lines(self, force: bool = False) -> None:
        cur, nxt = prompt(self.lines, self.bar)
        if force or (cur, nxt) != (self.current, self.next):
            self.current, self.next = cur, nxt
            self.update()

    def texts(self) -> tuple[str, str]:
        """(current, next) text as shown (empty when none)."""
        return (self.current.text if self.current else "",
                self.next.text if self.next else "")

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(theme.BG))
        small = QFont(self.font())
        small.setPointSizeF(max(self.font().pointSizeF(), 8.0))
        p.setFont(small)
        p.setPen(QColor(theme.DIM))
        p.drawText(QRectF(6, 2, 80, 16), Qt.AlignLeft | Qt.AlignTop, tr("tp.bar", bar=self.bar))
        if not self.lines:
            p.drawText(QRectF(0, 0, w, h), Qt.AlignCenter, tr("tp.none"))
            p.end()
            return
        cur, nxt = self.texts()
        big = QFont(self.font())
        big.setPointSizeF(18)
        big.setBold(True)
        mid = QFont(self.font())
        mid.setPointSizeF(12)
        pad = 60
        for text, font, color, rect in (
                (cur, big, theme.TEXT, QRectF(pad, 2, w - 2 * pad, h * 0.6)),
                (nxt, mid, theme.DIM, QRectF(pad, h * 0.6, w - 2 * pad, h * 0.4 - 2))):
            if not text:
                continue
            p.setFont(font)
            p.setPen(QColor(color))
            el = QFontMetrics(font).elidedText(text, Qt.ElideRight, int(rect.width()))
            p.drawText(rect, Qt.AlignCenter, el)
        p.end()


class LyricsDialog(QDialog):
    """Plain text editor for the session lyrics with a hint about [bar] markers."""

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("ly.title"))
        self.resize(560, 520)
        v = QVBoxLayout(self)
        hint = QLabel(tr("ly.hint"))
        hint.setWordWrap(True)
        v.addWidget(hint)
        self.edit = QPlainTextEdit()
        self.edit.setPlainText(text)
        v.addWidget(self.edit, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)

    def text(self) -> str:
        return self.edit.toPlainText()
