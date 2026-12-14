"""Auto-align a double (or any vocal take) to a guide take, without time-stretching.

The dub is split into phrases at silences; each phrase is shifted by the lag that best
matches the guide. The result is a list of [src_start, src_end, shift] segments that is
stored on the take and applied when the audio is read (`apply_shifts`), so the raw file
never changes. numpy/scipy only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import SAMPLE_RATE

HOP = 96                 # 2 ms feature hop at 48 kHz
WIN = 384                # 8 ms frames
GLOBAL_MAX_MS = 150.0
LOCAL_MAX_MS = 60.0
MIN_CONFIDENCE = 0.3     # normalized correlation below this -> phrase keeps the global lag
PHRASE_DB = 30.0         # phrase = frames within this many dB of the loudest frame
GAP_MS = 100.0           # silences shorter than this do not split a phrase
MIN_PHRASE_MS = 80.0
FADE_MS = 5.0


@dataclass
class AlignResult:
    segments: list[list[int]]   # [src_start, src_end, shift] in take samples
    global_lag: int             # samples the dub was late (+) or early (-) overall
    confidence: float           # global normalized correlation peak

    @property
    def mean_shift_ms(self) -> float:
        if not self.segments:
            return 0.0
        return float(np.mean([abs(s[2]) for s in self.segments]) * 1000 / SAMPLE_RATE)


def features(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """(log energy dB, positive flux) per HOP frame, high-passed at 150 Hz."""
    from scipy.signal import butter, sosfilt
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    x = sosfilt(butter(2, 150 / (sr / 2), "high", output="sos"), x)
    n = 1 + (len(x) - WIN) // HOP
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    idx = np.arange(n) * HOP
    e = (c[idx + WIN] - c[idx]) / WIN
    edb = 10 * np.log10(e + 1e-10)
    flux = np.maximum(np.diff(edb, prepend=edb[0]), 0.0)
    return edb, flux


def _feat_vec(edb: np.ndarray, flux: np.ndarray) -> np.ndarray:
    """Energy (floored 50 dB under the max) plus flux, as one zero-mean feature track."""
    e = np.maximum(edb, edb.max() - 50.0)
    e = (e - e.mean()) / (e.std() + 1e-9)
    f = (flux - flux.mean()) / (flux.std() + 1e-9)
    return e + f


def _best_lag(g: np.ndarray, d: np.ndarray, center: int, radius: int) -> tuple[int, float]:
    """Lag L (frames) maximizing normalized corr of g[t] with d[t + L], L in center±radius.

    g and d are on the same frame timeline and the same length."""
    best, best_c = center, -1.0
    n = len(g)
    for lag in range(center - radius, center + radius + 1):
        if lag >= 0:
            a, b = g[: n - lag], d[lag:]
        else:
            a, b = g[-lag:], d[: n + lag]
        if len(a) < 4:
            continue
        a = a - a.mean()
        b = b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        c = float((a * b).sum() / den) if den > 0 else 0.0
        if c > best_c:
            best, best_c = lag, c
    return best, best_c


def phrases(edb: np.ndarray) -> list[tuple[int, int]]:
    """Voiced regions (frame index ranges) of a take."""
    if len(edb) == 0:
        return []
    on = edb > max(edb.max() - PHRASE_DB, -60.0)
    gap = int(GAP_MS / 1000 * SAMPLE_RATE / HOP)
    min_len = int(MIN_PHRASE_MS / 1000 * SAMPLE_RATE / HOP)
    out: list[list[int]] = []
    i, n = 0, len(on)
    while i < n:
        if not on[i]:
            i += 1
            continue
        j = i
        while j < n and on[j]:
            j += 1
        if out and i - out[-1][1] < gap:
            out[-1][1] = j
        else:
            out.append([i, j])
        i = j
    return [(a, b) for a, b in out if b - a >= min_len]


def align(guide: np.ndarray, dub: np.ndarray, guide_start: int = 0, dub_start: int = 0,
          sr: int = SAMPLE_RATE) -> AlignResult:
    """Phrase shifts that line `dub` up with `guide`. Starts are beat-timeline samples."""
    t0 = min(guide_start, dub_start)
    n = max(guide_start + len(guide), dub_start + len(dub)) - t0
    g = np.zeros(n, np.float32)
    g[guide_start - t0: guide_start - t0 + len(guide)] = guide
    d = np.zeros(n, np.float32)
    d[dub_start - t0: dub_start - t0 + len(dub)] = dub
    ge, gf = features(g, sr)
    de, df = features(d, sr)
    gv, dv = _feat_vec(ge, gf), _feat_vec(de, df)
    frames_per_ms = sr / HOP / 1000
    glag, gconf = _best_lag(gv, dv, 0, int(GLOBAL_MAX_MS * frames_per_ms))
    rad = int(LOCAL_MAX_MS * frames_per_ms)
    pad = int(30 * frames_per_ms)
    off = dub_start - t0  # dub sample 0 on the shared timeline
    segs: list[list[int]] = []
    f0, f1 = off // HOP, min((off + len(dub)) // HOP + 1, len(de))
    for a, b in phrases(de[f0:f1]):
        fa, fb = a + f0, b + f0                     # phrase frames on the shared timeline
        # search the local radius around both the global lag and zero
        c_lo, c_hi = min(glag, 0) - rad, max(glag, 0) + rad
        lo, hi = max(fa - pad + min(c_lo, 0), 0), min(fb + pad + max(c_hi, 0), len(gv))
        # guide window around the phrase vs the dub phrase (dub floored outside it)
        dwin = np.full(hi - lo, dv[fa:fb].min())
        dwin[fa - lo: fb - lo] = dv[fa:fb]
        lag, conf = _best_lag(gv[lo:hi], dwin, (c_lo + c_hi) // 2, (c_hi - c_lo) // 2)
        if conf < MIN_CONFIDENCE:
            lag = glag
        shift = -lag * HOP
        s0 = max(fa * HOP - off, 0)
        s1 = min(fb * HOP + WIN - off, len(dub))
        if shift and s1 > s0:
            segs.append([int(s0), int(s1), int(shift)])
    return AlignResult(segs, int(glag * HOP), float(gconf))


def _fade_window(n: int, fade: int) -> np.ndarray:
    w = np.ones(n, np.float32)
    f = min(fade, n // 2)
    if f > 0:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, f))).astype(np.float32)
        w[:f] = ramp
        w[-f:] = ramp[::-1]
    return w


def apply_shifts(audio: np.ndarray, segments: list | None, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Move each [src_start, src_end, shift] region of a mono take by shift samples.

    The region is faded out of its old place and faded into the new one (5 ms edges);
    audio between phrases is kept. Length is unchanged; anything pushed past either end
    is dropped."""
    if not segments:
        return audio
    x = np.asarray(audio, dtype=np.float32)
    out = x.copy()
    fade = int(FADE_MS / 1000 * sr)
    n = len(x)
    for s0, s1, sh in segments:
        s0, s1 = max(int(s0), 0), min(int(s1), n)
        if s1 <= s0 or not sh:
            continue
        seg = x[s0:s1] * _fade_window(s1 - s0, fade)
        out[s0:s1] -= seg
        d0, d1 = s0 + int(sh), s1 + int(sh)
        c0, c1 = max(d0, 0), min(d1, n)
        if c1 > c0:
            out[c0:c1] += seg[c0 - d0: c1 - d0]
    return out


# ---- session helpers ----------------------------------------------------------------

def guide_take(session) -> int | None:
    """Lead take to align to: an unmuted comp first, else the first unmuted Lead take."""
    lead = session.lanes["Lead"]
    for want_comp in (True, False):
        for i, t in enumerate(lead):
            if not t.muted and (bool(t.comp) or not want_comp):
                return i + 1
    return None


def align_take(session, lane: str, number: int, guide: int | None = None) -> AlignResult:
    """Align one take to a Lead take (default: `guide_take`) and store the segments on it."""
    import soundfile as sf
    g = guide or guide_take(session)
    if g is None:
        raise ValueError("no unmuted Lead take to align to")
    if lane == "Lead" and g == number:
        raise ValueError("a take cannot be aligned to itself")
    gt, dt = session._take("Lead", g), session._take(lane, number)
    guide_audio = session.take_audio("Lead", g)
    dub, _ = sf.read(str(session.raw_path(lane, number)), dtype="float32")  # unaligned
    res = align(guide_audio, dub, gt.start, dt.start)
    session.set_take_align(lane, number, res.segments)
    return res
