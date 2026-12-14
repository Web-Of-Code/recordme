"""Frozen-app entry point. Opens the GUI without going through the CLI parser.

Errors go to ~/.recordme/recordme.log (the windowed exe has no console).
`RecordME.exe --selftest` checks that audio libs and BPM detection work, logs, and exits.
"""
import faulthandler
import logging
import multiprocessing
import os
import sys
from pathlib import Path


def _log_file() -> Path:
    home = os.environ.get("RECORDME_HOME")
    base = Path(home) if home else Path.home() / ".recordme"
    base.mkdir(parents=True, exist_ok=True)
    return base / "recordme.log"


def _setup_logging() -> None:
    path = _log_file()
    logging.basicConfig(filename=path, level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(message)s")

    def hook(et, ev, tb):
        logging.critical("uncaught exception", exc_info=(et, ev, tb))

    sys.excepthook = hook
    if sys.stderr is None:  # windowed exe
        sys.stderr = open(path, "a", encoding="utf-8")
    faulthandler.enable(sys.stderr)


def _selftest() -> int:
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
    import pedalboard

    from recordme import SAMPLE_RATE
    import tempfile

    from recordme.beat import click_track, detect_bpm, load_beat

    clicks = click_track(120.0, 24, SAMPLE_RATE * 12)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.wav"
        sf.write(str(p), clicks, SAMPLE_RATE)
        bpm = detect_bpm(load_beat(p))
    logging.info("selftest bpm=%s portaudio=%s libsndfile=%s pedalboard=%s",
                 bpm, sd.get_portaudio_version()[1], sf.__libsndfile_version__,
                 pedalboard.__version__)
    print("selftest ok", bpm)
    return 0


def _main() -> int:
    from recordme.session import DEFAULT_ROOT
    from recordme.ui.app import run

    beat = sys.argv[1] if len(sys.argv) > 1 else None
    return run(Path(DEFAULT_ROOT), beat)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _setup_logging()
    try:
        code = _selftest() if "--selftest" in sys.argv else _main()
    except Exception:
        logging.exception("fatal")
        raise
    raise SystemExit(code)
