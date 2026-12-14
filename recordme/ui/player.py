"""Playback of in-memory 48 kHz audio on the output device (sounddevice)."""
from __future__ import annotations

import time

import numpy as np

from .. import SAMPLE_RATE


class Player:
    """Plays one buffer at a time. The UI monkeypatches this class in tests."""

    def __init__(self, out_dev: int | None = None) -> None:
        self.out_dev = out_dev
        self._start = 0.0
        self._len = 0

    def play(self, audio: np.ndarray) -> None:
        """audio: (n,) mono or (n, 2) float32 at 48 kHz."""
        import sounddevice as sd
        sd.stop()
        data = audio if audio.ndim == 2 else np.repeat(audio[:, None], 2, axis=1)
        kwargs = {}
        if self.out_dev is not None:
            kwargs["device"] = self.out_dev
            if sd.query_hostapis(sd.query_devices(self.out_dev)["hostapi"])["name"] == "Windows WASAPI":
                kwargs["extra_settings"] = sd.WasapiSettings(auto_convert=True)
        sd.play(np.ascontiguousarray(data, dtype=np.float32), SAMPLE_RATE, **kwargs)
        self._start = time.monotonic()
        self._len = len(data)

    def stop(self) -> None:
        import sounddevice as sd
        sd.stop()
        self._len = 0

    def position(self) -> float | None:
        """Playback fraction 0..1, or None when not playing."""
        if not self._len:
            return None
        frac = (time.monotonic() - self._start) * SAMPLE_RATE / self._len
        if frac >= 1.0:
            self._len = 0
            return None
        return frac
