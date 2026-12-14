"""Lyrics text -> lines placed on bars, for the teleprompter.

One lyric line per text line. "[12]" at the start of a line pins it to bar 12; an unmarked
line starts one bar after the previous line (the first line at bar 1). Blank lines and
bracketed headers that are not a number ("[Chorus]") are not timed and not shown.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_MARK = re.compile(r"^\s*\[(\d{1,4})\]\s*")
_HEADER = re.compile(r"^\s*\[[^\]]*\]\s*$")


@dataclass
class LyricLine:
    bar: int
    text: str
    source: int   # line index in the original text


def parse(text: str) -> list[LyricLine]:
    out: list[LyricLine] = []
    bar = 0
    for i, raw in enumerate((text or "").splitlines()):
        m = _MARK.match(raw)
        if m:
            bar = max(int(m.group(1)), 1)
            body = raw[m.end():].strip()
        else:
            if not raw.strip() or _HEADER.match(raw):
                continue
            bar += 1
            body = raw.strip()
        if body:
            out.append(LyricLine(bar, body, i))
    return out


def prompt(lines: list[LyricLine], bar: int) -> tuple[LyricLine | None, LyricLine | None]:
    """(current line, next line) at a 1-based bar. Current is the last line starting at or
    before the bar; before the first line it is None and next is the first line."""
    cur = None
    for i, ln in enumerate(lines):
        if ln.bar <= bar:
            cur = i
        else:
            break
    if cur is None:
        return None, lines[0] if lines else None
    return lines[cur], lines[cur + 1] if cur + 1 < len(lines) else None


def with_bars(text: str, bars: dict[int, int]) -> str:
    """Rewrite text with "[bar]" markers on the source lines in bars {line index: bar}."""
    rows = (text or "").splitlines()
    for i, bar in bars.items():
        if 0 <= i < len(rows):
            rows[i] = f"[{int(bar)}] " + _MARK.sub("", rows[i]).strip()
    return "\n".join(rows)


def norm(word: str) -> str:
    """Lower case, accents and punctuation removed (for matching lyrics to transcripts)."""
    w = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in w if c.isalnum())


def time_lines(lines: list[LyricLine], words: list, take_start: int, bar_of) -> dict[int, int]:
    """Match each lyric line's first word, in order, to the take's transcript words and
    return {source line index: bar of that word}. words: [[start, end, word], ...] in take
    samples; bar_of(beat sample) -> 1-based bar. Lines whose first word is not found within
    the next 40 transcript words are left out."""
    seq = [(norm(w), int(a)) for a, _b, w in words if norm(w)]
    out: dict[int, int] = {}
    j = 0
    for ln in lines:
        toks = [norm(t) for t in ln.text.split() if norm(t)]
        if not toks:
            continue
        for k in range(j, min(j + 40, len(seq))):
            if seq[k][0] == toks[0]:
                out[ln.source] = bar_of(take_start + seq[k][1])
                j = k + 1
                break
    return out
