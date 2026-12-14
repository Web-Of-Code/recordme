"""Full-duplex record engine: beat + count-in click out, mic in, one stream."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from . import SAMPLE_RATE
from .beat import bar_samples, grid_clicks
from .config import get_latency

BLOCK = 256
FLUSH_S = 0.1  # partial-file writer interval
LOOP_MAX_S = 600.0  # loop recording cap (the record buffer is preallocated)


@dataclass
class TakeResult:
    vocal: np.ndarray          # mono float32, aligned so sample 0 == beat sample 0
    peak_db: float
    clipped: bool
    est_latency_samples: int   # PortAudio-reported in+out latency, informational
    count_in_samples: int
    dropouts: int = 0          # callbacks that reported an input or output xrun
    passes: list | None = None  # loop recording: one array per pass (vocal == passes[0])
    start_sample: int = 0      # beat sample where the vocal starts


def to_db(x: float) -> float:
    return -120.0 if x <= 1e-6 else float(20.0 * np.log10(x))


def split_passes(rec: np.ndarray, pos: int, count_in: int, latency: int, region: int,
                 loop: bool, min_tail: int) -> list[np.ndarray]:
    """Cut the recorded mic buffer into takes aligned to the region start.

    rec[count_in + latency + k*region ...] is pass k. Without loop there is one pass (cut
    short if stopped early). With loop, full passes are kept, plus a final partial pass if
    it is at least min_tail samples long."""
    c = count_in + latency
    avail = min(pos, len(rec)) - c
    if avail <= 0:
        return []
    if not loop:
        return [rec[c: c + min(avail, region)].copy()]
    n_full = avail // region
    out = [rec[c + k * region: c + (k + 1) * region].copy() for k in range(n_full)]
    rem = avail - n_full * region
    if rem >= min_tail:
        out.append(rec[c + n_full * region: c + n_full * region + rem].copy())
    return out


def record_take(
    beat: np.ndarray,
    bpm: float,
    in_dev: int,
    out_dev: int,
    count_in_bars: int = 1,
    click_during_beat: bool = False,
    latency_samples: int | None = None,
    stop_event: threading.Event | None = None,
    on_meter: Callable[[float], None] | None = None,
    max_seconds: float | None = None,
    partial_path: Path | None = None,
    partial_meta: dict | None = None,
    start_sample: int = 0,
    end_sample: int | None = None,
    loop: bool = False,
    grid_offset: int = 0,
) -> TakeResult:
    """Play count-in then the beat region while recording the mic.

    The region is beat[start_sample:end_sample] (end None = end of beat). The count-in is
    a pre-roll of the beat just before start_sample (silence before sample 0) with clicks on
    the grid (first downbeat at grid_offset), so a punch-in hears the music leading in.
    loop=True repeats the region until stopped; each pass becomes one entry of `passes`.
    latency_samples=None uses the stored calibration for this device pair (0 if none).
    partial_path: while recording, the raw mic input (count-in included) is appended to
    this float32 .raw file, with a .json sidecar (partial_meta + layout), so a crash leaves
    a recoverable take. The caller deletes both after saving (see `remove_partial`).
    """
    if latency_samples is None:
        latency_samples = get_latency(sd.query_devices(in_dev)["name"],
                                      sd.query_devices(out_dev)["name"]) or 0
    latency_samples = int(latency_samples)
    stop_event = stop_event or threading.Event()
    count_in = int(round(count_in_bars * 4 * SAMPLE_RATE * 60.0 / bpm))
    end = len(beat) if end_sample is None else min(int(end_sample), len(beat))
    start = max(0, min(int(start_sample), end))
    region_len = end - start
    if region_len <= 0:
        raise ValueError("empty recording region")

    pre = np.zeros((count_in, 2), dtype=np.float32)
    src = beat[max(start - count_in, 0): start]
    if len(src):
        pre[count_in - len(src):] = src
    pre += grid_clicks(bpm, grid_offset, start - count_in, start)[:, None]
    region = np.array(beat[start:end], dtype=np.float32)
    if click_during_beat:
        region += grid_clicks(bpm, grid_offset, start, end)[:, None]
    np.clip(pre, -1.0, 1.0, out=pre)
    np.clip(region, -1.0, 1.0, out=region)

    n_passes = (max(1, int((LOOP_MAX_S * SAMPLE_RATE - count_in) // region_len)) if loop
                else 1)
    play_end = count_in + n_passes * region_len
    total = play_end + latency_samples  # silent tail: the late end of the last pass
    if max_seconds is not None:
        total = max(1, min(total, int(max_seconds * SAMPLE_RATE)))

    def fill(outdata: np.ndarray, pos: int, n: int) -> None:
        """Write output samples pos..pos+n (pre-roll, then region, wrapping if loop)."""
        i = 0
        while i < n:
            p = pos + i
            if p < count_in:
                m = min(n - i, count_in - p)
                outdata[i:i + m] = pre[p:p + m]
            elif p >= play_end:
                outdata[i:n] = 0
                return
            else:
                r = (p - count_in) % region_len
                m = min(n - i, region_len - r, play_end - p)
                outdata[i:i + m] = region[r:r + m]
            i += m

    rec = np.zeros(total, dtype=np.float32)
    state = {"pos": 0, "peak": 0.0, "xruns": 0}
    done = threading.Event()
    writer = None
    if partial_path is not None:
        writer = _start_partial_writer(Path(partial_path), rec, state, done, {
            **(partial_meta or {}), "count_in_samples": count_in,
            "latency_samples": latency_samples, "sample_rate": SAMPLE_RATE,
            "start_sample": start, "region_samples": region_len, "loop": bool(loop),
            "bar_samples": bar_samples(bpm)})

    def callback(indata, outdata, frames, time_info, status):
        if (status.input_overflow or status.input_underflow or status.output_underflow
                or status.output_overflow):
            state["xruns"] += 1
        pos = state["pos"]
        n = max(min(frames, total - pos), 0)
        if n:
            fill(outdata, pos, n)
            rec[pos : pos + n] = indata[:n, 0]
            blk = float(np.max(np.abs(indata[:n, 0])))
            state["peak"] = max(state["peak"], blk)
            if on_meter:
                on_meter(blk)
        if n < frames:
            outdata[n:] = 0
        state["pos"] = pos + n
        if state["pos"] >= total or stop_event.is_set():
            raise sd.CallbackStop

    wasapi = sd.WasapiSettings(auto_convert=True)
    est = 0
    try:
        with sd.Stream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK,
            device=(in_dev, out_dev),
            channels=(1, 2),
            dtype="float32",
            extra_settings=(wasapi, wasapi),
            callback=callback,
            finished_callback=done.set,
        ) as stream:
            est = int(round(sum(stream.latency) * SAMPLE_RATE))
            done.wait()
    finally:
        done.set()
        if writer is not None:
            writer.join()

    passes = split_passes(rec, state["pos"], count_in, latency_samples, region_len, loop,
                          bar_samples(bpm))
    vocal = passes[0] if passes else np.zeros(0, dtype=np.float32)
    peak = state["peak"]
    return TakeResult(vocal, to_db(peak), peak >= 0.999, est, count_in, state["xruns"],
                      passes, start)


# ---- sound check ----------------------------------------------------------------

SOUND_CHECK_S = 8.0
HOT_DB, QUIET_DB, NOISY_DB = -3.0, -18.0, -50.0


def level_report(vocal: np.ndarray) -> tuple[float, float]:
    """(peak dBFS, noise floor dBFS = 10th percentile of 50 ms RMS blocks)."""
    if len(vocal) == 0:
        return -120.0, -120.0
    peak = to_db(float(np.max(np.abs(vocal))))
    blk = int(0.05 * SAMPLE_RATE)
    n = len(vocal) // blk
    if n == 0:
        return peak, to_db(float(np.sqrt(np.mean(vocal ** 2))))
    rms = np.sqrt(np.mean(vocal[: n * blk].reshape(n, blk) ** 2, axis=1))
    return peak, to_db(float(np.percentile(rms, 10)))


def level_advice(peak_db: float, floor_db: float) -> list[str]:
    """i18n keys of the advice for a sound check result."""
    keys = ["adv.hot" if peak_db >= HOT_DB else "adv.quiet" if peak_db < QUIET_DB
            else "adv.good"]
    if floor_db > NOISY_DB:
        keys.append("adv.noisy")
    return keys


def _start_partial_writer(path: Path, rec: np.ndarray, state: dict, done: threading.Event,
                          meta: dict) -> threading.Thread:
    """Append rec[written:state['pos']] to path every FLUSH_S until done, then the rest.

    Reads the shared buffer instead of taking copies in the audio callback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def run() -> None:
        written = 0
        with open(path, "wb") as f:
            while True:
                finished = done.wait(FLUSH_S)
                pos = state["pos"]
                if pos > written:
                    f.write(rec[written:pos].tobytes())
                    f.flush()
                    written = pos
                if finished:
                    break

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def read_partial(path: Path) -> tuple[np.ndarray, dict]:
    """Raw float32 mic input and sidecar metadata of an unfinished take."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return np.fromfile(path, dtype=np.float32), meta


def remove_partial(path: Path) -> None:
    path = Path(path)
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)


def save_wav(path: Path, audio: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_24")
    return path


def play_record(out_mono: np.ndarray, in_dev: int, out_dev: int) -> np.ndarray:
    """Play a mono signal on out_dev (both channels) while recording in_dev. Same length back."""
    total = len(out_mono)
    out = np.repeat(out_mono.astype(np.float32)[:, None], 2, axis=1)
    rec = np.zeros(total, dtype=np.float32)
    pos = [0]
    done = threading.Event()

    def callback(indata, outdata, frames, time_info, status):
        p = pos[0]
        n = max(min(frames, total - p), 0)
        if n:
            outdata[:n] = out[p : p + n]
            rec[p : p + n] = indata[:n, 0]
        if n < frames:
            outdata[n:] = 0
        pos[0] = p + n
        if pos[0] >= total:
            raise sd.CallbackStop

    wasapi = sd.WasapiSettings(auto_convert=True)
    with sd.Stream(samplerate=SAMPLE_RATE, blocksize=BLOCK, device=(in_dev, out_dev),
                   channels=(1, 2), dtype="float32", extra_settings=(wasapi, wasapi),
                   callback=callback, finished_callback=done.set):
        done.wait()
    return rec
