"""Auto-comp: build one take from the best bar of each take in a lane.

Each bar of the session grid is scored per take (missed lines, clipping, level, how well
its rhythm matches the other takes); a Viterbi pass with a switch penalty picks one take
per bar; cuts move to the quietest moment near the bar line and are crossfaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import SAMPLE_RATE
from .align import HOP, _feat_vec, features
from .beat import bar_start, beat_samples

ACTIVE_DB = 35.0        # frame is voiced if within this many dB of the loudest frame
SWITCH_PENALTY = 0.5
CROSSFADE_MS = 15.0
W_MISS, W_CLIP, W_LEVEL, W_CORR, W_NOISE = 4.0, 2.0, 0.1, 2.0, 0.5


@dataclass
class CompResult:
    lane: str
    number: int                       # the new comp take
    choice: list[int]                 # source take number per bar
    sources: list[list] = field(default_factory=list)   # [start, end, source file]
    muted_before: dict[int, bool] = field(default_factory=dict)  # source number -> muted


def bars_between(t0: int, t1: int, bpm: float, offset: int) -> list[tuple[int, int]]:
    """Bar spans of the session grid, clipped to [t0, t1)."""
    edges, b = [], 1
    while True:
        s = bar_start(b, bpm, offset)
        if s >= t1:
            break
        edges.append(s)
        b += 1
    edges.append(t1)
    out = []
    for a, z in zip(edges[:-1], edges[1:]):
        a, z = max(a, t0), min(z, t1)
        if z - a > HOP * 4:
            out.append((a, z))
    return out or [(t0, t1)]


def score_bars(xs: np.ndarray, bars: list[tuple[int, int]], t0: int,
               covered: np.ndarray) -> np.ndarray:
    """(takes, bars) scores, higher is better; xs is (takes, n) on a timeline from t0."""
    k = len(xs)
    feats = [features(x) for x in xs]
    edb = np.stack([f[0] for f in feats])
    vec = np.stack([_feat_vec(*f) for f in feats])
    thr = edb.max() - ACTIVE_DB
    floor = np.percentile(edb, 10, axis=1)
    sc = np.zeros((k, len(bars)))
    for j, (a, z) in enumerate(bars):
        fa = (a - t0) // HOP
        fz = max((z - t0) // HOP, fa + 1)
        e = edb[:, fa:fz]
        voiced = e > thr
        act = voiced.mean(axis=1)
        med_act = float(np.median(act))
        lvl = np.array([e[i][voiced[i]].mean() if voiced[i].any() else thr for i in range(k)])
        med_lvl = float(np.median(lvl))
        for i in range(k):
            if not covered[i, j]:
                sc[i, j] = -1e6
                continue
            seg = xs[i, a - t0: z - t0]
            clips = int(np.count_nonzero(np.abs(seg) >= 0.99))
            s = -W_MISS * max(0.0, med_act - act[i]) - W_CLIP * min(1.0, clips / 10)
            s -= W_LEVEL * min(abs(lvl[i] - med_lvl), 15.0)
            s -= W_NOISE * float(floor[i] > -50.0)
            others = [m for m in range(k) if m != i and covered[m, j]]
            if others and act[i] > 0.05:
                v, ref = vec[i, fa:fz], np.median(vec[others, fa:fz], axis=0)
                if v.std() > 1e-6 and ref.std() > 1e-6:
                    s += W_CORR * float(np.corrcoef(v, ref)[0, 1])
            sc[i, j] = s
    return sc


def viterbi(sc: np.ndarray, switch: float = SWITCH_PENALTY) -> list[int]:
    """Row per column maximizing the total score minus a penalty per switch."""
    k, m = sc.shape
    acc = sc[:, 0].copy()
    back = np.zeros((k, m), dtype=int)
    for j in range(1, m):
        trans = acc[None, :] - switch * (1 - np.eye(k))   # [to, from]
        back[:, j] = np.argmax(trans, axis=1)
        acc = trans[np.arange(k), back[:, j]] + sc[:, j]
    path = [int(np.argmax(acc))]
    for j in range(m - 1, 0, -1):
        path.append(int(back[path[-1], j]))
    return path[::-1]


def cut_point(xa: np.ndarray, xb: np.ndarray, boundary: int, radius: int) -> int:
    """Centre of the quietest 10 ms frame (both takes) within boundary ± radius."""
    lo, hi = max(boundary - radius, 0), min(boundary + radius, len(xa))
    frame = int(0.010 * SAMPLE_RATE)
    if hi - lo < frame * 2:
        return boundary
    e = xa[lo:hi] ** 2 + xb[lo:hi] ** 2
    n = (hi - lo) // frame
    en = e[: n * frame].reshape(n, frame).mean(axis=1)
    return lo + int(np.argmin(en)) * frame + frame // 2


def render_comp(xs: np.ndarray, runs: list[tuple[int, int, int]]) -> np.ndarray:
    """Sum takes over their runs [(take index, s0, s1)] with equal-power crossfades."""
    n = xs.shape[1]
    half = int(CROSSFADE_MS / 1000 * SAMPLE_RATE) // 2
    out = np.zeros(n, np.float32)
    for idx, (i, s0, s1) in enumerate(runs):
        w = np.zeros(n, np.float32)
        w[s0:s1] = 1.0
        if idx > 0:
            a, z = max(s0 - half, 0), min(s0 + half, n)
            w[a:z] = np.sin(np.linspace(0, np.pi / 2, z - a))
        if idx < len(runs) - 1:
            a, z = max(s1 - half, 0), min(s1 + half, n)
            w[a:z] = np.cos(np.linspace(0, np.pi / 2, z - a))
        out += xs[i] * w
    return out


def auto_comp(session, lane: str) -> CompResult:
    """Comp the unmuted takes of a lane into a new take (gains baked in); mute the sources."""
    cands = [(n, t) for _, n, t in session.list_takes(lane) if not t.muted]
    if len(cands) < 2:
        raise ValueError(f"{lane} needs at least 2 unmuted takes to comp")
    audios = [session.take_audio(lane, n) * np.float32(10 ** (t.gain_db / 20))
              for n, t in cands]
    t0 = min(t.start for _, t in cands)
    t1 = max(t.start + len(a) for (_, t), a in zip(cands, audios))
    xs = np.zeros((len(cands), t1 - t0), np.float32)
    for i, ((_, t), a) in enumerate(zip(cands, audios)):
        xs[i, t.start - t0: t.start - t0 + len(a)] = a
    bars = bars_between(t0, t1, session.bpm, session.grid_offset)
    covered = np.array([[min(t.start + len(a), z) - max(t.start, b0) > 0.5 * (z - b0)
                         for b0, z in bars] for (_, t), a in zip(cands, audios)])
    covered[:, ~covered.any(axis=0)] = True  # nobody covers a bar: anyone may take it
    path = viterbi(score_bars(xs, bars, t0, covered))
    radius = int(beat_samples(session.bpm) / 2)
    runs: list[list[int]] = [[path[0], 0, 0]]
    for j in range(1, len(bars)):
        if path[j] != runs[-1][0]:
            cut = cut_point(xs[runs[-1][0]], xs[path[j]], bars[j][0] - t0, radius)
            runs[-1][2] = cut
            runs.append([path[j], cut, 0])
    runs[-1][2] = t1 - t0
    comp = render_comp(xs, [tuple(r) for r in runs])
    used = np.zeros(len(cands))
    for i, s0, s1 in runs:
        used[i] += s1 - s0
    muted_before = {n: t.muted for n, t in cands}
    sources = [[int(s0 + t0), int(s1 + t0), cands[i][1].file] for i, s0, s1 in runs]
    pan = cands[int(np.argmax(used))][1].pan
    take = session.add_take(lane, comp, start=t0)
    take.pan, take.comp = pan, sources
    for n, _ in cands:
        session._take(lane, n).muted = True
    session.save()
    return CompResult(lane, len(session.lanes[lane]), [cands[i][0] for i in path], sources,
                      muted_before)
