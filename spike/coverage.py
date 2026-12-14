"""Coverage of decodable slots over a folder of .fst presets.

usage: python -I spike/coverage.py <folder>
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path  # noqa: E402

from recordme import fst  # noqa: E402

tot = dec = 0
full = 0
miss = collections.Counter()
files = sorted(Path(sys.argv[1]).rglob("*.fst"))
for p in files:
    slots = [s for s in fst.parse(p) if s.plugin != "Wave Candy"]
    bad = [s for s in slots if fst.decode(s) is None]
    tot += len(slots)
    dec += len(slots) - len(bad)
    full += not bad
    for s in bad:
        miss[f"{s.plugin}:{s.label.strip()}" if s.plugin == "Patcher" else s.plugin] += 1
print(f"{len(files)} presets, {dec}/{tot} audio slots decoded, {full} presets fully covered")
for k, v in miss.most_common(25):
    print(f"  {v:3d}  {k}".encode("ascii", "replace").decode())
