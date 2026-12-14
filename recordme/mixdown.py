"""Mixdown: beat + unmuted takes -> Master_FullSong.wav (24-bit stereo).

Signal flow with fx on: each take runs its lane preset's dry blocks (cached on disk), then
gain, then a constant-power pan into a stereo lane bus. The lane preset's reverb wet and
delay mix are post-pan send levels into one shared reverb bus and one shared delay bus
(settings from the Master preset's bus_reverb / bus_delay blocks). Bus returns + beat +
lane buses are summed, the Master chain runs, then loudness normalization to a LUFS
target with a -1 dBTP true-peak ceiling (or the old peak-only normalize).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from . import SAMPLE_RATE
from .session import Session

PEAK_CEILING = 10 ** (-1.0 / 20)  # -1 dBFS (sample peak, peak-only mode)
TRUE_PEAK_CEILING_DB = -1.0       # dBTP (LUFS mode)
LUFS_TOLERANCE = 0.15            # LU
LUFS_MAX_PASSES = 6
CACHE = "_cache"                  # per-take dry-chain renders, <sha1>.npy
CACHE_VERSION = 1
_UNSET = object()


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power pan law: (left, right) gains; -3 dB each at center, L^2 + R^2 = 1."""
    p = min(max(float(pan), -1.0), 1.0)
    theta = (p + 1.0) * np.pi / 4.0
    return float(np.cos(theta)), float(np.sin(theta))


def process_lane(lane: str, audio: np.ndarray, fx: bool = True, **kw) -> np.ndarray:
    """Full per-lane DSP chain (chains.py preset, inline reverb/delay). Mono float32."""
    if not fx or len(audio) == 0:
        return audio
    from . import chains
    return chains.process_lane(lane, audio, **kw)


def process_master(audio: np.ndarray, fx: bool = True, **kw) -> np.ndarray:
    """Master chain on the (n, 2) float32 mix; same shape back."""
    if not fx or len(audio) == 0:
        return audio
    from . import chains
    return chains.process_master(audio, **kw)


@dataclass
class MixTake:
    lane: str
    audio: np.ndarray            # mono float32, sample 0 == beat sample `start`
    gain_db: float = 0.0
    preset: str | None = None    # default: lane name
    pan: float | None = None     # None: legacy dual-mono path (no pan, inline lane chain)
    start: int = 0
    dry: np.ndarray | None = None  # pre-rendered dry chain output (render cache)


@dataclass
class MixResult:
    path: Path | None
    peak_db: float          # sample peak of the summed mix, before normalization
    applied_gain_db: float  # normalization gain (peak-only: 0 unless the sum was over -1 dBFS)
    n_takes: int
    lufs: float = float("-inf")         # integrated loudness of the written mix
    true_peak_db: float = float("-inf")  # true peak of the written mix (dBTP)
    target_lufs: float | None = None
    cache_hits: int = 0
    renders: int = 0
    cache_files: list = field(default_factory=list)


def _db(x: float) -> float:
    return -120.0 if x <= 1e-9 else float(20 * np.log10(x))


def _blocks(name: str) -> list[dict]:
    from . import chains
    return chains.load_preset(name)


def render_dry(preset: str, audio: np.ndarray, bpm: float | None = None,
               key: str | None = None) -> np.ndarray:
    """A lane preset's dry blocks (no reverb/delay) over mono audio."""
    from . import chains
    if len(audio) == 0:
        return audio
    return chains.render(chains.dry_blocks(_blocks(preset)), audio, bpm=bpm,
                         **chains._key_kw(key))


def _bus_fx(kind: str, settings: dict, bpm: float | None):
    """Fully wet stereo bus effect (the sends carry the level)."""
    import pedalboard as pb
    from . import chains
    if kind == "reverb":
        return pb.Reverb(room_size=settings.get("room_size", 0.4),
                         damping=settings.get("damping", 0.5), wet_level=1.0, dry_level=0.0,
                         width=settings.get("width", 1.0))
    return pb.Delay(chains.delay_seconds(settings, bpm), settings.get("feedback", 0.25), 1.0)


def normalize(mix: np.ndarray, target_lufs: float | None) -> tuple[np.ndarray, float, float, float]:
    """Returns (out, applied gain dB, lufs, true peak dBTP).

    target None: old peak-only normalize (scale down only, sample peak -1 dBFS).
    Otherwise gain to target LUFS, pedalboard Limiter at the ceiling, then a final scale if
    the true peak is still over -1 dBTP; the gain is re-aimed while limiting moves the
    loudness off the target."""
    from . import loudness
    if len(mix) == 0:
        return mix, 0.0, float("-inf"), float("-inf")
    if target_lufs is None:
        peak = float(np.max(np.abs(mix)))
        g = PEAK_CEILING / peak if peak > PEAK_CEILING else 1.0
        out = (mix * g).astype(np.float32)
        return out, _db(g), loudness.integrated_loudness(out), loudness.true_peak_db(out)
    lufs0 = loudness.integrated_loudness(mix)
    if not np.isfinite(lufs0):  # silence or shorter than one block: only cap the peak
        out = _ceiling(mix, 0.0, limit=False)
        return out, 0.0, lufs0, loudness.true_peak_db(out)
    # Limiting is non-linear (pedalboard's Limiter also adds its own makeup gain), so the
    # pre-gain is found by a few secant steps on the measured loudness; best result wins.
    gain_db = float(target_lufs - lufs0)
    best, prev = None, None
    for _ in range(LUFS_MAX_PASSES):
        out = _ceiling(mix, gain_db)
        lufs = loudness.integrated_loudness(out)
        err = abs(lufs - target_lufs)
        if best is None or err < best[0]:
            best = (err, out, gain_db, lufs)
        if err <= LUFS_TOLERANCE:
            break
        slope = 1.0
        if prev is not None and abs(lufs - prev[1]) > 1e-3:
            slope = min(max((gain_db - prev[0]) / (lufs - prev[1]), 1.0), 8.0)
        prev = (gain_db, lufs)
        gain_db += (target_lufs - lufs) * slope
    _, out, gain_db, lufs = best
    return out, gain_db, lufs, loudness.true_peak_db(out)


def _ceiling(mix: np.ndarray, gain_db: float, limit: bool = True) -> np.ndarray:
    """Gain, then pedalboard Limiter, then a final scale if the true peak is still over
    -1 dBTP. The limiter always runs in LUFS mode so loudness changes smoothly with gain."""
    import pedalboard as pb
    from . import loudness
    ceiling = 10 ** (TRUE_PEAK_CEILING_DB / 20)
    y = (mix * 10 ** (gain_db / 20)).astype(np.float32)
    if limit:
        y = pb.Limiter(TRUE_PEAK_CEILING_DB, 100)(np.ascontiguousarray(y.T), SAMPLE_RATE).T
    tp = loudness.true_peak(y)
    if tp > ceiling:
        y = y * (ceiling / tp)
    return np.ascontiguousarray(y, dtype=np.float32)


def _mix(beat: np.ndarray | None, takes: list[MixTake], fx: bool, bpm: float | None,
         target_lufs: float | None, key: str | None = None) -> tuple[np.ndarray, MixResult]:
    from . import chains
    ends = [len(beat) if beat is not None else 0] + [t.start + len(t.audio) for t in takes]
    n = max(ends)
    mix = np.zeros((n, 2), dtype=np.float32)
    if beat is not None:
        mix[: len(beat)] += beat
    rv_bus = np.zeros((n, 2), dtype=np.float32)
    dl_bus = np.zeros((n, 2), dtype=np.float32)
    lane_bus: dict[str, np.ndarray] = {}
    renders = 0
    for t in takes:
        preset = t.preset or t.lane
        g = 10 ** (t.gain_db / 20)
        a = t.audio.astype(np.float32)
        if t.pan is None:  # legacy: inline full chain, mono summed at unity into L and R
            kw = {"bpm": bpm} if bpm else {}
            if key:
                kw["key"] = key
            v = process_lane(preset, a, fx, **kw) * g
            mix[t.start: t.start + len(v)] += v[:, None]
            continue
        if fx:
            if t.dry is None:
                t.dry = render_dry(preset, a, bpm, key)
                renders += 1
            v = t.dry
        else:
            v = a
        gl, gr = pan_gains(t.pan)
        st = np.stack([v * (g * gl), v * (g * gr)], axis=1).astype(np.float32)
        s0, s1 = t.start, t.start + len(st)
        bus = lane_bus.setdefault(t.lane, np.zeros((n, 2), dtype=np.float32))
        bus[s0:s1] += st
        if fx:
            rv, dl = chains.sends(_blocks(preset))
            if rv:
                rv_bus[s0:s1] += st * rv
            if dl:
                dl_bus[s0:s1] += st * dl
    for bus in lane_bus.values():
        mix += bus
    if fx and lane_bus:
        settings = chains.bus_settings(_blocks(chains.MASTER_PRESET))
        if np.any(rv_bus):
            mix += _bus_fx("reverb", settings["bus_reverb"], bpm)(
                np.ascontiguousarray(rv_bus.T), SAMPLE_RATE).T
        if np.any(dl_bus):
            mix += _bus_fx("delay", settings["bus_delay"], bpm)(
                np.ascontiguousarray(dl_bus.T), SAMPLE_RATE).T
    kw = {"bpm": bpm} if bpm else {}
    if key:
        kw["key"] = key
    mix = process_master(np.ascontiguousarray(mix, dtype=np.float32), fx, **kw)
    peak = float(np.max(np.abs(mix))) if n else 0.0
    out, gain_db, lufs, tp = normalize(mix, target_lufs)
    res = MixResult(None, _db(peak), gain_db, len(takes), lufs, tp, target_lufs,
                    renders=renders)
    return out, res


def mix_arrays(beat: np.ndarray | None, takes: list, fx: bool = False, *,
               bpm: float | None = None, target_lufs: float | None = None,
               key: str | None = None) -> tuple[np.ndarray, MixResult]:
    """Sum beat (n,2) and takes; returns (mix, MixResult).

    A take is a MixTake or a tuple (lane, mono audio, gain_db[, preset[, pan]]); preset
    defaults to the lane. Tuples without pan use the old path (full lane chain, mono at
    unity in both channels, no buses). fx=True runs lane chains and the master chain.
    target_lufs None keeps the old peak-only normalize (scale down only, -1 dBFS)."""
    items = []
    for t in takes:
        if isinstance(t, MixTake):
            items.append(t)
        else:
            lane, audio, gain_db, *rest = t
            items.append(MixTake(lane, audio, gain_db, rest[0] if rest else None,
                                 rest[1] if len(rest) > 1 else None))
    return _mix(beat, items, fx, bpm, target_lufs, key)


def _cache_key(raw: Path, dry: list[dict], bpm: float, start: int,
               align: list | None = None, key: str | None = None) -> str:
    """key (the session key) only enters the hash when the dry blocks contain a tune
    block, so cache entries of presets without pitch correction stay valid."""
    from . import chains
    st = raw.stat()
    data = {"v": CACHE_VERSION, "size": st.st_size, "mtime": st.st_mtime_ns,
            "dry": dry, "bpm": float(bpm), "start": int(start), "align": align or []}
    if chains.has_tune(dry):
        data["key"] = key or ""
    blob = json.dumps(data, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def mixdown(session: Session, beat: np.ndarray | None = None,
            out_name: str = "Master_FullSong.wav", fx: bool = False,
            target_lufs=_UNSET) -> MixResult:
    """Mix the session to out_name. target_lufs defaults to config `mix_target_lufs`
    (-14.0; None = peak-only). With fx, dry-chain renders are cached in <session>/_cache;
    entries this mix did not use are deleted."""
    from . import chains
    from .config import get_mix_target
    if beat is None:
        from .beat import load_beat
        beat = load_beat(session.beat_path)
    if target_lufs is _UNSET:
        target_lufs = get_mix_target()
    cache_dir = session.folder / CACHE
    used: set[str] = set()
    hits = renders = 0
    takes: list[MixTake] = []
    for lane, num, t in session.list_takes():
        if t.muted:
            continue
        raw = session.folder / t.file
        audio = session.take_audio(lane, num)  # alignment applied
        preset = session.preset_for(lane)
        mt = MixTake(lane, audio, t.gain_db, preset, t.pan, max(int(t.start), 0))
        if fx and len(audio):
            key = _cache_key(raw, chains.dry_blocks(_blocks(preset)), session.bpm, t.start,
                             t.align, session.key)
            path = cache_dir / f"{key}.npy"
            used.add(path.name)
            if path.exists():
                try:
                    cached = np.load(path)
                    if len(cached) == len(audio):
                        mt.dry, hits = cached, hits + 1
                except (OSError, ValueError):
                    pass
            if mt.dry is None:
                mt.dry = render_dry(preset, audio, session.bpm, session.key)
                renders += 1
                cache_dir.mkdir(exist_ok=True)
                np.save(path, mt.dry.astype(np.float32))
        takes.append(mt)
    mix, res = _mix(beat, takes, fx, session.bpm, target_lufs, session.key)
    res.cache_hits, res.renders = hits, renders + res.renders
    if fx and cache_dir.exists():
        for f in cache_dir.glob("*.npy"):
            if f.name not in used:
                f.unlink(missing_ok=True)
        res.cache_files = sorted(used)
    res.path = session.folder / out_name
    sf.write(str(res.path), mix, SAMPLE_RATE, subtype="PCM_24")
    return res


def arrangement(session: Session, beat: np.ndarray | None) -> np.ndarray:
    """Quick preview of the timeline: beat + unmuted takes (processed file if present, else
    the raw take as heard) with gain and constant-power pan; no FX, no normalization.
    Returns (n, 2) float32, sample 0 == beat sample 0, clipped to -1..1."""
    parts: list[tuple[int, np.ndarray, float, float]] = []
    for lane, num, t in session.list_takes():
        if t.muted:
            continue
        proc = session.processed_path(lane, num)
        if proc.exists():
            audio = sf.read(str(proc), dtype="float32")[0]
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
        else:
            audio = session.take_audio(lane, num)
        parts.append((max(int(t.start), 0), audio, t.gain_db, t.pan))
    n = max([len(beat) if beat is not None else 0] + [s + len(a) for s, a, _, _ in parts])
    mix = np.zeros((n, 2), dtype=np.float32)
    if beat is not None:
        mix[: len(beat)] += beat
    for s, a, gain_db, pan in parts:
        g = 10 ** (gain_db / 20)
        gl, gr = pan_gains(pan)
        mix[s: s + len(a), 0] += a * (g * gl)
        mix[s: s + len(a), 1] += a * (g * gr)
    return np.clip(mix, -1.0, 1.0)
