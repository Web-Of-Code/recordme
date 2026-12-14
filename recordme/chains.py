"""Processing chains built from pedalboard blocks, plus preset JSON store and VST3 loader.

A preset is JSON: {"name": str, "blocks": [{"type": ..., params...}, ...]}.
Block types: highpass, lowpass, lowshelf, highshelf, peak, compressor, deess,
saturation, reverb, delay, limiter, gain. 48 kHz only (filters go unstable lower).

A delay takes "seconds" or a tempo-synced "note" ("1/4", "1/8", "1/8D", "1/16", "1/4T"...).
Master-only blocks "bus_reverb" and "bus_delay" set the shared mixdown FX buses; render()
ignores them. In mixdown a lane's reverb "wet" and delay "mix" are send levels into those
buses, and the remaining ("dry") blocks run per take.

A "tune" block pitch-corrects towards a scale (pitch.py): "strength" 0-1, "speed_ms" retune
time, "scale" "" = the session key passed to render(key=), "chromatic", or a key "A minor".
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE

LANE_PRESETS = ("Lead", "Double", "Adlib")
MASTER_PRESET = "Master"

# --- generic default presets (hand-picked, no third-party content) -----------

DEFAULTS: dict[str, list[dict]] = {
    "Lead": [
        {"type": "highpass", "freq": 90},
        {"type": "peak", "freq": 280, "gain_db": -2.0, "q": 1.0},
        {"type": "peak", "freq": 3200, "gain_db": 2.0, "q": 0.8},
        {"type": "highshelf", "freq": 10000, "gain_db": 2.5, "q": 0.7},
        {"type": "compressor", "threshold_db": -18, "ratio": 3.0, "attack_ms": 8, "release_ms": 120,
         "makeup_db": 3.0},
        {"type": "deess", "freq": 6500, "threshold_db": -28, "ratio": 4.0},
        {"type": "saturation", "drive_db": 3.0},
        {"type": "reverb", "room_size": 0.3, "damping": 0.6, "wet": 0.12, "width": 1.0},
        {"type": "delay", "note": "1/8D", "feedback": 0.2, "mix": 0.08},
        {"type": "limiter", "threshold_db": -1.0, "release_ms": 100},
    ],
    "Double": [
        {"type": "highpass", "freq": 130},
        {"type": "peak", "freq": 300, "gain_db": -2.5, "q": 1.0},
        {"type": "highshelf", "freq": 9000, "gain_db": 1.0, "q": 0.7},
        {"type": "compressor", "threshold_db": -20, "ratio": 4.0, "attack_ms": 5, "release_ms": 100,
         "makeup_db": 3.0},
        {"type": "deess", "freq": 6500, "threshold_db": -30, "ratio": 4.0},
        {"type": "reverb", "room_size": 0.2, "damping": 0.7, "wet": 0.08, "width": 1.0},
        {"type": "gain", "gain_db": -3.0},
        {"type": "limiter", "threshold_db": -1.0, "release_ms": 100},
    ],
    "Adlib": [
        {"type": "highpass", "freq": 200},
        {"type": "peak", "freq": 1600, "gain_db": 2.0, "q": 0.9},
        {"type": "lowpass", "freq": 12000},
        {"type": "compressor", "threshold_db": -20, "ratio": 4.0, "attack_ms": 4, "release_ms": 90,
         "makeup_db": 3.0},
        {"type": "deess", "freq": 6500, "threshold_db": -30, "ratio": 4.0},
        {"type": "saturation", "drive_db": 4.0},
        {"type": "reverb", "room_size": 0.5, "damping": 0.5, "wet": 0.25, "width": 1.0},
        {"type": "delay", "note": "1/4", "feedback": 0.35, "mix": 0.2},
        {"type": "gain", "gain_db": -2.0},
        {"type": "limiter", "threshold_db": -1.0, "release_ms": 100},
    ],
    "Master": [
        {"type": "highpass", "freq": 25},
        {"type": "compressor", "threshold_db": -14, "ratio": 1.8, "attack_ms": 30, "release_ms": 200,
         "makeup_db": 1.0},
        {"type": "highshelf", "freq": 12000, "gain_db": 1.0, "q": 0.7},
        {"type": "limiter", "threshold_db": -1.0, "release_ms": 100},
        {"type": "bus_reverb", "room_size": 0.4, "damping": 0.5, "width": 1.0},
        {"type": "bus_delay", "note": "1/8D", "feedback": 0.25},
    ],
}

SEND_TYPES = ("reverb", "delay")           # become bus sends in mixdown
BUS_TYPES = ("bus_reverb", "bus_delay")    # Master-only bus settings
BUS_DEFAULTS = {
    "bus_reverb": {"type": "bus_reverb", "room_size": 0.4, "damping": 0.5, "width": 1.0},
    "bus_delay": {"type": "bus_delay", "note": "1/8D", "feedback": 0.25},
}
FALLBACK_BPM = 120.0

# Editable parameters per block type (preset editor): (key, default, min, max, step, decimals).
# "note" (delay, bus_delay) is a choice from NOTE_CHOICES; "" means use "seconds" instead.
BLOCK_SPECS: dict[str, list[tuple[str, float, float, float, float, int]]] = {
    "highpass": [("freq", 90, 20, 2000, 5, 0)],
    "lowpass": [("freq", 12000, 1000, 20000, 100, 0)],
    "lowshelf": [("freq", 200, 20, 2000, 10, 0), ("gain_db", 0.0, -18, 18, 0.5, 1),
                 ("q", 0.7, 0.1, 4, 0.05, 2)],
    "highshelf": [("freq", 10000, 1000, 20000, 100, 0), ("gain_db", 0.0, -18, 18, 0.5, 1),
                  ("q", 0.7, 0.1, 4, 0.05, 2)],
    "peak": [("freq", 1000, 20, 20000, 10, 0), ("gain_db", 0.0, -18, 18, 0.5, 1),
             ("q", 1.0, 0.1, 12, 0.05, 2)],
    "compressor": [("threshold_db", -18, -60, 0, 0.5, 1), ("ratio", 3.0, 1, 20, 0.1, 1),
                   ("attack_ms", 8, 0.1, 200, 0.5, 1), ("release_ms", 120, 5, 2000, 5, 0),
                   ("makeup_db", 0.0, 0, 24, 0.5, 1)],
    "deess": [("freq", 6500, 2000, 12000, 100, 0), ("threshold_db", -28, -60, 0, 0.5, 1),
              ("ratio", 4.0, 1, 20, 0.1, 1), ("width", 0.5, 0.1, 0.9, 0.05, 2)],
    "saturation": [("drive_db", 3.0, 0, 30, 0.5, 1)],
    "reverb": [("room_size", 0.3, 0, 1, 0.01, 2), ("damping", 0.6, 0, 1, 0.01, 2),
               ("wet", 0.15, 0, 1, 0.01, 2), ("width", 1.0, 0, 1, 0.01, 2)],
    "delay": [("seconds", 0.3, 0.01, 2, 0.01, 3), ("feedback", 0.2, 0, 0.95, 0.01, 2),
              ("mix", 0.1, 0, 1, 0.01, 2)],
    "limiter": [("threshold_db", -1.0, -24, 0, 0.1, 1), ("release_ms", 100, 1, 1000, 5, 0)],
    "gain": [("gain_db", 0.0, -24, 24, 0.5, 1)],
    "bus_reverb": [("room_size", 0.4, 0, 1, 0.01, 2), ("damping", 0.5, 0, 1, 0.01, 2),
                   ("width", 1.0, 0, 1, 0.01, 2)],
    "bus_delay": [("seconds", 0.3, 0.01, 2, 0.01, 3), ("feedback", 0.25, 0, 0.95, 0.01, 2)],
    "tune": [("strength", 0.8, 0, 1, 0.05, 2), ("speed_ms", 40, 0, 400, 5, 0)],
}
NOTE_TYPES = ("delay", "bus_delay")
NOTE_CHOICES = ("", "1/2", "1/4", "1/4D", "1/4T", "1/8", "1/8D", "1/8T", "1/16", "1/16T")
NOTE_DEFAULTS = {"delay": "1/8D", "bus_delay": "1/8D"}
# "scale" of a tune block: "" = session key, "chromatic", or one of pitch.KEYS
SCALE_TYPES = ("tune",)


def scale_choices() -> tuple[str, ...]:
    from .pitch import CHROMATIC, KEYS
    return ("", CHROMATIC) + KEYS


def has_tune(blocks: list[dict]) -> bool:
    return any(b.get("type") == "tune" for b in blocks)


def default_block(block_type: str) -> dict:
    """A new block of block_type with every editable parameter at its default."""
    if block_type not in BLOCK_SPECS:
        raise ValueError(f"unknown block type {block_type!r}")
    b: dict = {"type": block_type}
    for key, default, *_ in BLOCK_SPECS[block_type]:
        if key == "seconds" and block_type in NOTE_TYPES:
            continue  # synced by default
        b[key] = default
    if block_type in NOTE_TYPES:
        b["note"] = NOTE_DEFAULTS[block_type]
    if block_type in SCALE_TYPES:
        b["scale"] = ""
    return b


# --- preset store -------------------------------------------------------------

def presets_dir() -> Path:
    home = os.environ.get("RECORDME_HOME")
    return (Path(home) if home else Path.home() / ".recordme") / "presets"


def save_preset(name: str, blocks: list[dict], directory: Path | None = None) -> Path:
    d = directory or presets_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.json"
    path.write_text(json.dumps({"name": name, "blocks": blocks}, indent=2), encoding="utf-8")
    return path


def ensure_defaults(directory: Path | None = None) -> None:
    """Write the generic default presets to disk if absent (never overwrites edits)."""
    d = directory or presets_dir()
    for name, blocks in DEFAULTS.items():
        if not (d / f"{name}.json").exists():
            save_preset(name, blocks, d)


def load_preset(name: str, directory: Path | None = None) -> list[dict]:
    """Blocks of a preset: JSON file if present, else the built-in default."""
    path = (directory or presets_dir()) / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["blocks"]
    if name in DEFAULTS:
        return DEFAULTS[name]
    raise FileNotFoundError(f"no preset {name!r} in {path.parent}")


def list_presets(directory: Path | None = None) -> list[str]:
    d = directory or presets_dir()
    names = set(DEFAULTS)
    if d.exists():
        names |= {p.stem for p in d.glob("*.json")}
    return sorted(names)


# --- DSP ----------------------------------------------------------------------

def deess(x: np.ndarray, sr: int, freq: float = 6500, threshold_db: float = -28,
          ratio: float = 4.0, width: float = 0.5) -> np.ndarray:
    """Split-band de-esser. x is (channels, n). Reduces only the sibilant band."""
    from scipy.signal import butter, sosfilt
    nyq = sr / 2
    lo, hi = freq * (1 - width), min(freq * (1 + width), nyq * 0.95)
    band_sos = butter(2, [lo / nyq, hi / nyq], btype="band", output="sos")
    env_sos = butter(1, 60 / nyq, output="sos")
    band = sosfilt(band_sos, x, axis=-1)
    env = np.maximum(sosfilt(env_sos, np.abs(band), axis=-1) * 1.57, 1e-9)  # ~RMS-ish
    env_db = 20 * np.log10(env)
    over = np.maximum(env_db - threshold_db, 0.0)
    gain = 10 ** (-(over * (1 - 1 / max(ratio, 1.0))) / 20)
    return (x - band + band * gain).astype(np.float32)


def note_seconds(note: str, bpm: float) -> float:
    """Length of a note value at bpm (quarter note = one beat). "1/8D" dotted, "1/4T" triplet."""
    s = str(note).strip().upper()
    mult = 1.0
    if s.endswith("D"):
        s, mult = s[:-1], 1.5
    elif s.endswith("T"):
        s, mult = s[:-1], 2.0 / 3.0
    num, _, den = s.partition("/")
    frac = float(num) / float(den or 1)
    if frac <= 0 or bpm <= 0:
        raise ValueError(f"bad note {note!r} or bpm {bpm}")
    return 4.0 * frac * mult * 60.0 / float(bpm)


def delay_seconds(b: dict, bpm: float | None = None) -> float:
    """Delay time of a delay/bus_delay block: note at bpm, else seconds, else note at 120 BPM."""
    if b.get("note") and bpm:
        return note_seconds(b["note"], bpm)
    if "seconds" in b:
        return float(b["seconds"])
    if b.get("note"):
        return note_seconds(b["note"], FALLBACK_BPM)
    return 0.3


def dry_blocks(blocks: list[dict]) -> list[dict]:
    """Blocks that run per take in mixdown (everything except reverb, delay and bus blocks)."""
    return [b for b in blocks if b["type"] not in SEND_TYPES + BUS_TYPES]


def sends(blocks: list[dict]) -> tuple[float, float]:
    """(reverb send, delay send) levels of a lane preset: reverb wet and delay mix."""
    rv = sum(float(b.get("wet", 0.15)) for b in blocks if b["type"] == "reverb")
    dl = sum(float(b.get("mix", 0.1)) for b in blocks if b["type"] == "delay")
    return rv, dl


def bus_settings(master_blocks: list[dict]) -> dict[str, dict]:
    """bus_reverb / bus_delay settings from the Master preset, defaults filled in."""
    out = {k: dict(v) for k, v in BUS_DEFAULTS.items()}
    for b in master_blocks:
        if b["type"] in BUS_TYPES:
            out[b["type"]].update(b)
    return out


def _pb_block(b: dict, bpm: float | None = None):
    import pedalboard as pb
    t = b["type"]
    if t == "highpass":
        return pb.HighpassFilter(b["freq"])
    if t == "lowpass":
        return pb.LowpassFilter(b["freq"])
    if t == "lowshelf":
        return pb.LowShelfFilter(b["freq"], b["gain_db"], b.get("q", 0.7))
    if t == "highshelf":
        return pb.HighShelfFilter(b["freq"], b["gain_db"], b.get("q", 0.7))
    if t == "peak":
        return pb.PeakFilter(b["freq"], b["gain_db"], b.get("q", 1.0))
    if t == "compressor":
        return [pb.Compressor(b["threshold_db"], max(b["ratio"], 1.0), max(b["attack_ms"], 0.1),
                              max(b["release_ms"], 5.0)), pb.Gain(b.get("makeup_db", 0.0))]
    if t == "saturation":
        d = b.get("drive_db", 3.0)
        return [pb.Distortion(d), pb.Gain(-d * 0.7)]
    if t == "reverb":
        w = b.get("wet", 0.15)
        return pb.Reverb(room_size=b.get("room_size", 0.3), damping=b.get("damping", 0.6),
                         wet_level=w, dry_level=1.0 - w * 0.5, width=b.get("width", 1.0))
    if t == "delay":
        return pb.Delay(delay_seconds(b, bpm), b.get("feedback", 0.2), b.get("mix", 0.1))
    if t == "limiter":
        return pb.Limiter(b.get("threshold_db", -1.0), b.get("release_ms", 100))
    if t == "gain":
        return pb.Gain(b["gain_db"])
    raise ValueError(f"unknown block type {t!r}")


def render(blocks: list[dict], audio: np.ndarray, sr: int = SAMPLE_RATE,
           bpm: float | None = None, key: str | None = None) -> np.ndarray:
    """Run blocks over audio shaped (n,) or (n, channels); returns the same shape, float32.

    bpm sets tempo-synced delay times (see delay_seconds). key ("A minor", None = unknown)
    is the scale of tune blocks whose "scale" is empty. Bus blocks are skipped."""
    if sr != SAMPLE_RATE:
        raise ValueError(f"chains need {SAMPLE_RATE} Hz, got {sr}")
    import pedalboard as pb
    mono = audio.ndim == 1
    x = np.ascontiguousarray((audio[None, :] if mono else audio.T), dtype=np.float32)

    pending: list = []

    def flush(x):
        if not pending:
            return x
        y = pb.Pedalboard(pending)(x, sr)
        pending.clear()
        return y

    for b in blocks:
        if b["type"] in BUS_TYPES:
            continue
        if b["type"] == "tune":
            from .pitch import tune
            x = flush(x)
            x = tune(x, sr, b.get("scale") or key, float(b.get("strength", 0.8)),
                     float(b.get("speed_ms", 40)))
        elif b["type"] == "deess":
            x = flush(x)
            x = deess(x, sr, b.get("freq", 6500), b.get("threshold_db", -28),
                      b.get("ratio", 4.0), b.get("width", 0.5))
        else:
            r = _pb_block(b, bpm)
            pending.extend(r if isinstance(r, list) else [r])
    x = flush(x)
    x = np.nan_to_num(x).astype(np.float32)
    return x[0] if mono else np.ascontiguousarray(x.T)


def _key_kw(key: str | None) -> dict:
    """key=... only when there is one, so render() replacements without it keep working."""
    return {"key": key} if key else {}


def process_lane(lane: str, audio: np.ndarray, directory: Path | None = None,
                 bpm: float | None = None, key: str | None = None) -> np.ndarray:
    return render(load_preset(lane, directory), audio, bpm=bpm, **_key_kw(key))


def process_master(audio: np.ndarray, directory: Path | None = None,
                   bpm: float | None = None, key: str | None = None) -> np.ndarray:
    return render(load_preset(MASTER_PRESET, directory), audio, bpm=bpm, **_key_kw(key))


def process_take(session, lane: str, number: int, directory: Path | None = None,
                 preset: str | None = None) -> Path:
    """Render <Lane>_Take_NN_Raw.wav -> <Lane>_Take_NN_Processed.wav (gain not applied).

    preset overrides the session's preset for the lane (default: the lane's name)."""
    import soundfile as sf
    from .engine import save_wav
    raw = session.folder / session._take(lane, number).file
    audio = session.take_audio(lane, number)
    out = raw.with_name(raw.name.replace("_Raw.wav", "_Processed.wav"))
    save_wav(out, process_lane(preset or session.preset_for(lane), audio, directory,
                               bpm=session.bpm, key=getattr(session, "key", None)))
    return out


# --- seeding from .fst (local only; never ship the output) -------------------

def _blocks_from_decoded(decoded: list[dict]) -> tuple[list[dict], dict | None]:
    eq, comp = [], None
    for d in decoded:
        if "bands" in d:
            for b in d["bands"]:
                t, f, g, q = b["type"], b["freq_hz"], b["gain_db"], max(b["q"], 0.3)
                if t in ("highpass", "lowpass"):
                    eq.append({"type": t, "freq": round(f, 1)})
                elif t in ("lowshelf", "highshelf"):
                    eq.append({"type": t, "freq": round(f, 1), "gain_db": round(g, 2),
                               "q": round(min(q, 1.5), 2)})
                elif t == "peak" and abs(g) > 0.1:
                    eq.append({"type": t, "freq": round(f, 1), "gain_db": round(g, 2),
                               "q": round(min(q, 6), 2)})
        elif "threshold_db" in d and comp is None:
            comp = {"type": "compressor", "threshold_db": min(d["threshold_db"], -3.0),
                    "ratio": min(max(d["ratio"], 1.0), 10.0),
                    "attack_ms": min(max(d["attack_ms"], 0.5), 100),
                    "release_ms": min(max(d["release_ms"], 20), 1000),
                    "makeup_db": min(max(d["makeup_db"], 0.0), 12.0)}
    return eq, comp


def seed_from_fst(template: list[dict], fst_path) -> list[dict]:
    """Template blocks with EQ and compressor replaced by those decoded from a .fst."""
    from . import fst
    decoded = [d for s in fst.parse(fst_path) if (d := fst.decode(s))]
    eq, comp = _blocks_from_decoded(decoded)
    out: list[dict] = list(eq) if eq else [b for b in template if b["type"] in
                                           ("highpass", "lowpass", "lowshelf", "highshelf", "peak")]
    out.append(comp or next((b for b in template if b["type"] == "compressor"), None))
    out = [b for b in out if b]
    out += [b for b in template if b["type"] in ("deess", "saturation", "reverb", "delay",
                                                  "gain", "limiter")]
    return out


# --- VST3 loader (low priority) -----------------------------------------------

def read_vstpreset(path) -> tuple[str, bytes]:
    """Parse a .vstpreset -> (class id, component state bytes from the 'Comp' chunk)."""
    d = Path(path).read_bytes()
    if d[:4] != b"VST3":
        raise ValueError("not a .vstpreset")
    class_id = d[8:40].decode("ascii", "replace")
    list_off = struct.unpack_from("<q", d, 40)[0]
    if d[list_off:list_off + 4] != b"List":
        raise ValueError("bad .vstpreset chunk list")
    (n,) = struct.unpack_from("<i", d, list_off + 4)
    for i in range(n):
        cid, off, size = struct.unpack_from("<4sqq", d, list_off + 8 + i * 20)
        if cid == b"Comp":
            return class_id, d[off:off + size]
    raise ValueError("no Comp chunk in .vstpreset")


def load_vst3(plugin_path, preset_path=None):
    """Load a VST3 plugin; apply a .vstpreset or raw state file (.bin/.state) if given.

    Returns a pedalboard plugin usable as a block. Untested against real plugins
    (user owns none); the preset state is applied best-effort via raw_state.
    """
    import pedalboard as pb
    plug = pb.load_plugin(str(plugin_path))
    if preset_path:
        p = Path(preset_path)
        if p.suffix.lower() == ".vstpreset":
            plug.raw_state = read_vstpreset(p)[1]
        else:
            plug.raw_state = p.read_bytes()
    return plug
