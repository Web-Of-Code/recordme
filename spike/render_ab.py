"""Rebuild .fst chains from pedalboard blocks and render a test vocal through them.

usage: python -I spike/render_ab.py <dry.wav> <out_dir> <preset.fst> [...]

Only decoded plugins are rendered (EQ, EQ2, Compressor, Soundgoodizer approx,
Limiter placeholder). Pitcher, Maximus, Multiband, Patcher (reverb/delay/chorus),
Reeverb 2 etc. are bypassed and listed. Output goes outside git (*.wav ignored anyway).
"""
import os
import sys

import numpy as np
import soundfile as sf
from pedalboard import (Compressor, Gain, HighpassFilter, HighShelfFilter, Limiter,
                        LowpassFilter, LowShelfFilter, PeakFilter, Pedalboard)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recordme import fst  # noqa: E402


def blocks_for(slot, d):
    p = slot.plugin
    if "bands" in d:
        out = []
        for b in d["bands"]:
            t, f, g, q = b["type"], b["freq_hz"], b["gain_db"], b["q"]
            if t == "highpass":
                out.append(HighpassFilter(f))
            elif t == "lowpass":
                out.append(LowpassFilter(f))
            elif t == "lowshelf":
                out.append(LowShelfFilter(f, g, max(q, 0.3)))
            elif t == "highshelf":
                out.append(HighShelfFilter(f, g, max(q, 0.3)))
            elif t == "peak" and abs(g) > 0.01:
                out.append(PeakFilter(f, g, max(q, 0.3)))
        return out
    if p == "Fruity Compressor":
        return [Compressor(d["threshold_db"], max(d["ratio"], 1.0), max(d["attack_ms"], 0.1),
                           max(d["release_ms"], 5.0)), Gain(d["makeup_db"])]
    if p == "Soundgoodizer":  # approximation only: mode/amount -> gentle comp + makeup
        a = d["amount"]
        return [Compressor(-6 - 24 * a, 2 + 2 * "ABCD".index(d["mode"]) / 3, 5, 80), Gain(6 * a)]
    return []


def build(path):
    board, skipped = [], []
    for s in fst.parse(path):
        if s.plugin == "Wave Candy":
            continue
        d = fst.decode(s)
        if d is None:
            skipped.append(f"{s.plugin}({s.label.strip()})" if s.plugin == "Patcher" else s.plugin)
        else:
            board += blocks_for(s, d)
    return Pedalboard(board), skipped


def main(dry, out_dir, presets):
    x, sr = sf.read(dry, dtype="float32", always_2d=True)
    if sr != 48000:  # app runs at 48 kHz; high-freq EQ bands are unstable below that
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, 48000)
        x = resample_poly(x, 48000 // g, sr // g, axis=0).astype("float32")
        sr = 48000
        sf.write(os.path.join(out_dir, "test_vocal_dry_48k.wav"), x, sr, subtype="PCM_24")
    os.makedirs(out_dir, exist_ok=True)
    for p in presets:
        name = os.path.splitext(os.path.basename(p))[0].replace(" ", "_")
        board, skipped = build(p)
        y = board(x, sr)
        # level-match to dry RMS so A/B is about tone, not loudness
        y *= (np.sqrt(np.mean(x ** 2)) / max(np.sqrt(np.mean(y ** 2)), 1e-9))
        y /= max(1.0, float(np.abs(y).max()) / 0.98)
        sf.write(os.path.join(out_dir, f"{name}_rebuilt.wav"), y, sr, subtype="PCM_24")
        print(f"{name}: {len(board)} blocks; bypassed: {', '.join(skipped) or '-'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
