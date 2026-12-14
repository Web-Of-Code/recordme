"""Optional Whisper transcription of takes (word timings), imported lazily.

Uses faster-whisper if installed, else openai-whisper. Neither is a dependency: without
them `available()` is False and `get_transcriber()` raises WhisperMissing. A transcriber is
a callable taking mono float32 audio at 16 kHz and returning [(start_s, end_s, word), ...].
"""
from __future__ import annotations

import importlib.util
import os
import threading

import numpy as np

from . import SAMPLE_RATE

WHISPER_SR = 16000
DEFAULT_MODEL = "small"
LABEL_CHARS = 28

_lock = threading.Lock()
_cached: dict[str, object] = {}


class WhisperMissing(RuntimeError):
    pass


def backend() -> str | None:
    for mod in ("faster_whisper", "whisper"):
        try:
            if importlib.util.find_spec(mod) is not None:
                return mod
        except (ImportError, ValueError):
            continue
    return None


def available() -> bool:
    return backend() is not None


def model_name() -> str:
    return os.environ.get("RECORDME_WHISPER_MODEL", DEFAULT_MODEL)


def get_transcriber():
    """Load (once) and return a transcriber; raises WhisperMissing without a backend."""
    b = backend()
    if b is None:
        raise WhisperMissing("Whisper is not installed (pip install faster-whisper)")
    name = model_name()
    with _lock:
        fn = _cached.get(f"{b}:{name}")
        if fn is not None:
            return fn
        if b == "faster_whisper":
            from faster_whisper import WhisperModel
            model = WhisperModel(name, device="cpu", compute_type="int8")

            def fn(audio16):
                segs, _info = model.transcribe(audio16, word_timestamps=True, vad_filter=True)
                return [(w.start, w.end, w.word) for s in segs for w in (s.words or [])]
        else:
            import whisper
            model = whisper.load_model(name, device="cpu")

            def fn(audio16):
                res = model.transcribe(audio16, word_timestamps=True, fp16=False)
                return [(w["start"], w["end"], w["word"]) for s in res.get("segments", [])
                        for w in s.get("words", [])]
        _cached[f"{b}:{name}"] = fn
        return fn


def to_16k(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    from scipy.signal import resample_poly
    x = audio.mean(axis=1) if audio.ndim == 2 else audio
    g = np.gcd(int(sr), WHISPER_SR)
    return resample_poly(np.asarray(x, dtype=np.float32), WHISPER_SR // g,
                         int(sr) // g).astype(np.float32)


def words_from(result, sr: int = SAMPLE_RATE) -> list[list]:
    """Transcriber output -> [[start, end, word], ...] in samples, words stripped."""
    out = []
    for a, b, w in result:
        w = str(w).strip()
        if w:
            out.append([int(round(float(a) * sr)), int(round(float(b) * sr)), w])
    return out


def transcribe_take(session, lane: str, number: int, transcriber=None) -> list[list]:
    """Transcribe a take as heard and store its words on it (non-destructive)."""
    fn = transcriber or get_transcriber()
    audio = session.take_audio(lane, number)
    words = words_from(fn(to_16k(audio)))
    session.set_take_words(lane, number, words)
    return words


def text(words: list | None) -> str:
    return " ".join(w for _a, _b, w in (words or []))


def label(words: list | None, chars: int = LABEL_CHARS) -> str:
    """Short label: the first words, cut at a word boundary, "…" when cut."""
    t = text(words)
    if len(t) <= chars:
        return t
    cut = t[:chars].rsplit(" ", 1)[0] or t[:chars]
    return cut + "…"
