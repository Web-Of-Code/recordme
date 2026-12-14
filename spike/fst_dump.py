"""Dump plugin list + decoded params of .fst presets.

usage: python -I spike/fst_dump.py <preset.fst> [...]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recordme import fst  # noqa: E402

SKIP = {"Wave Candy"}  # visualiser, no audio effect

for path in sys.argv[1:]:
    print(f"== {os.path.basename(path)}")
    for i, s in enumerate(fst.parse(path)):
        if s.plugin in SKIP:
            continue
        d = fst.decode(s)
        tag = "" if d is not None else "  [no decoder]"
        print(f"  [{i}] {s.plugin} ({s.label!r}, {len(s.state)} B){tag}".encode("ascii", "replace").decode())
        if d:
            if "bands" in d:
                for b in d["bands"]:
                    if b["type"] != "off" and (b["gain_db"] or b["type"] in ("highpass", "lowpass")):
                        print(f"        {b['type']:<9} {b['freq_hz']:8.0f} Hz  {b['gain_db']:+6.2f} dB  Q {b['q']:.2f}")
            else:
                print("       ", d)
