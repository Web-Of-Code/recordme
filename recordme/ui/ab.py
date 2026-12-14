"""Live A/B for the preset editor.

ABPlayer: one looping output stream over two buffers. Switching A/B changes which buffer the
callback reads at the same position (with a 10 ms crossfade), so there is no restart gap.
ABController: renders buffers with chains.render on a worker thread. B re-renders a short
time after the last edit (debounced); renders are cached by the blocks' JSON, so switching
or returning to unchanged blocks never renders again.
"""
from __future__ import annotations

import copy
import json
import threading
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from .. import SAMPLE_RATE, chains

DEBOUNCE_MS = 250
XFADE = 480            # samples (10 ms) crossfade when switching A/B
CACHE_MAX = 8
RAW = "raw"            # cache key of the unprocessed source


def stereo(audio: np.ndarray) -> np.ndarray:
    a = audio if audio.ndim == 2 else np.repeat(audio[:, None], 2, axis=1)
    return np.ascontiguousarray(a, dtype=np.float32)


class ABPlayer:
    """Loops buffer A or B on the output device. Tests drive `fill` directly."""

    def __init__(self, out_dev: int | None = None) -> None:
        self.out_dev = out_dev
        self.buffers: dict[str, np.ndarray | None] = {"A": None, "B": None}
        self.which = "B"
        self._shown = "B"   # buffer the last fill ended on (crossfade source)
        self.pos = 0
        self._stream = None

    def set_buffer(self, key: str, audio: np.ndarray) -> None:
        self.buffers[key] = stereo(audio)

    def select(self, key: str) -> None:
        self.which = key

    @property
    def playing(self) -> bool:
        return self._stream is not None

    @staticmethod
    def _read(buf: np.ndarray, pos: int, frames: int) -> np.ndarray:
        n = len(buf)
        idx = (pos + np.arange(frames)) % n
        return buf[idx]

    def fill(self, out: np.ndarray) -> None:
        """Write the next len(out) frames (looping) into out, shape (frames, 2)."""
        frames = len(out)
        cur = self.buffers.get(self.which)
        if cur is None:
            cur = self.buffers.get("B" if self.which == "A" else "A")
        if cur is None or len(cur) == 0:
            out.fill(0)
            return
        y = self._read(cur, self.pos, frames)
        old = self.buffers.get(self._shown)
        if self._shown != self.which and old is not None and len(old):
            k = min(XFADE, frames)
            r = np.linspace(0.0, 1.0, k, dtype=np.float32)[:, None]
            y[:k] = self._read(old, self.pos, k) * (1 - r) + y[:k] * r
        self._shown = self.which
        out[:] = y
        self.pos = (self.pos + frames) % len(cur)

    def _callback(self, outdata, frames, _time, _status) -> None:
        self.fill(outdata)

    def start(self) -> None:
        import sounddevice as sd
        if self._stream is not None:
            return
        kwargs = {}
        if self.out_dev is not None:
            kwargs["device"] = self.out_dev
            if sd.query_hostapis(sd.query_devices(self.out_dev)["hostapi"])["name"] == \
                    "Windows WASAPI":
                kwargs["extra_settings"] = sd.WasapiSettings(auto_convert=True)
        self.pos = 0
        self._stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=2, dtype="float32",
                                       callback=self._callback, **kwargs)
        self._stream.start()

    def stop(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            s.stop()
            s.close()


class ABController(QObject):
    """Keeps the player's A and B buffers rendered for the current blocks."""

    rendered = Signal(str)   # "A" or "B" buffer now current
    failed = Signal(str)
    busy = Signal(bool)
    _done = Signal(str, object, object)  # key, audio, error

    def __init__(self, player, source: np.ndarray, bpm: float | None,
                 debounce_ms: int = DEBOUNCE_MS, key: str | None = None) -> None:
        super().__init__()
        self.player = player
        self.source = np.ascontiguousarray(source, dtype=np.float32)
        self.bpm = bpm
        self.music_key = key   # session key for tune blocks ("key" is the cache-key method)
        self.renders = 0
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._blocks: dict[str, list[dict] | None] = {}
        self._want: dict[str, str | None] = {"A": None, "B": None}
        self._inflight: set[str] = set()
        self._pending_b: list[dict] | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self._render_pending)
        self._done.connect(self._finish)

    @staticmethod
    def key(blocks: list[dict] | None) -> str:
        return RAW if blocks is None else json.dumps(blocks, sort_keys=True)

    def set_a(self, blocks: list[dict] | None) -> None:
        """A = these blocks (the saved preset) or None for the raw source. Renders now."""
        self._request("A", None if blocks is None else copy.deepcopy(blocks))

    def set_b(self, blocks: list[dict], immediate: bool = False) -> None:
        """B = the edited blocks; rendered DEBOUNCE_MS after the last call unless immediate."""
        self._pending_b = copy.deepcopy(blocks)
        if immediate:
            self._render_pending()
        else:
            self._timer.start()

    def flush(self) -> None:
        """Render a pending B now (tests, closing)."""
        if self._timer.isActive():
            self._render_pending()

    @property
    def pending(self) -> bool:
        return self._timer.isActive() or bool(self._inflight)

    def _render_pending(self) -> None:
        self._timer.stop()
        if self._pending_b is not None:
            blocks, self._pending_b = self._pending_b, None
            self._request("B", blocks)

    def _request(self, slot: str, blocks: list[dict] | None) -> None:
        key = self.key(blocks)
        self._want[slot] = key
        if key == RAW and key not in self._cache:
            self._cache[key] = stereo(self.source)
        if key in self._cache:
            self._cache.move_to_end(key)
            self.player.set_buffer(slot, self._cache[key])
            self.rendered.emit(slot)
            return
        if key in self._inflight:
            return  # delivered to every slot that wants it when it finishes
        self._inflight.add(key)
        self.renders += 1
        self.busy.emit(True)
        src, bpm, music_key = self.source, self.bpm, self.music_key

        def work() -> None:
            try:
                out, err = stereo(chains.render(blocks, src, bpm=bpm,
                                              **chains._key_kw(music_key))), None
            except Exception as e:  # noqa: BLE001 - shown in the dialog
                out, err = None, e
            self._done.emit(key, out, err)

        threading.Thread(target=work, daemon=True).start()

    def _finish(self, key: str, audio, err) -> None:
        self._inflight.discard(key)
        self.busy.emit(bool(self._inflight))
        if err is not None:
            self.failed.emit(str(err))
            return
        self._cache[key] = audio
        while len(self._cache) > CACHE_MAX:
            self._cache.popitem(last=False)
        for slot in ("A", "B"):
            if self._want[slot] == key:
                self.player.set_buffer(slot, audio)
                self.rendered.emit(slot)
