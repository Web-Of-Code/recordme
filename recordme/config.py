"""User config (~/.recordme/config.json): latency calibration, UI language, recent projects,
mix loudness target."""
from __future__ import annotations

import json
import os
from pathlib import Path


def config_path() -> Path:
    home = os.environ.get("RECORDME_HOME")
    base = Path(home) if home else Path.home() / ".recordme"
    return base / "config.json"


def load_config(path: Path | None = None) -> dict:
    path = path or config_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_config(cfg: dict, path: Path | None = None) -> Path:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return path


def device_key(in_name: str, out_name: str) -> str:
    return f"{in_name} || {out_name}"


def get_latency(in_name: str, out_name: str, path: Path | None = None) -> int | None:
    entry = load_config(path).get("calibration", {}).get(device_key(in_name, out_name))
    return None if entry is None else int(entry["latency_samples"])


def set_latency(in_name: str, out_name: str, samples: int, confidence: float,
                path: Path | None = None) -> Path:
    from datetime import datetime

    cfg = load_config(path)
    cfg.setdefault("calibration", {})[device_key(in_name, out_name)] = {
        "latency_samples": int(samples),
        "confidence": round(float(confidence), 2),
        "calibrated": datetime.now().isoformat(timespec="seconds"),
    }
    return save_config(cfg, path)


def get_language(path: Path | None = None) -> str:
    return str(load_config(path).get("language", "en"))


def set_language(code: str, path: Path | None = None) -> Path:
    cfg = load_config(path)
    cfg["language"] = code
    return save_config(cfg, path)


MAX_RECENT = 10


def get_recent(path: Path | None = None) -> list[str]:
    """Recent project folders, newest first, only those that still have a session.json."""
    items = load_config(path).get("recent_projects", [])
    return [p for p in items if (Path(p) / "session.json").exists()]


def add_recent(folder: str | Path, path: Path | None = None) -> Path:
    cfg = load_config(path)
    f = str(Path(folder))
    items = [p for p in cfg.get("recent_projects", []) if p != f]
    cfg["recent_projects"] = [f] + items[: MAX_RECENT - 1]
    return save_config(cfg, path)


DEFAULT_TARGET_LUFS = -14.0


def get_mix_target(path: Path | None = None) -> float | None:
    """Mixdown loudness target in LUFS; None means the old peak-only normalize."""
    cfg = load_config(path)
    v = cfg.get("mix_target_lufs", DEFAULT_TARGET_LUFS)  # an explicit null stays None
    return None if v is None else float(v)


def set_mix_target(lufs: float | None, path: Path | None = None) -> Path:
    cfg = load_config(path)
    cfg["mix_target_lufs"] = None if lufs is None else float(lufs)
    return save_config(cfg, path)
