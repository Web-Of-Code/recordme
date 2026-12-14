"""Parser for FL Studio mixer-state presets (.fst).

Container: 'FLhd' chunk, then 'FLdt' chunk holding an FL event stream.
Event id <64: 1 byte; <128: 2 bytes; <192: 4 bytes; else varint length + data.
Plugin slots: event 201 (name), 212 (NewPlugin header), 213 (plugin state),
203 (user-set slot name) ; 0x?? others kept raw in `Slot.events`.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

EV_PLUGIN_NAME = 201
EV_SLOT_NAME = 203
EV_NEW_PLUGIN = 212
EV_PLUGIN_STATE = 213


@dataclass
class Slot:
    plugin: str = ""          # internal plugin name, e.g. "Fruity Parametric EQ 2"
    label: str = ""           # user-visible slot name
    header: bytes = b""       # event 212 payload
    state: bytes = b""        # event 213 payload (plugin-specific)
    events: list = field(default_factory=list)


def _varint(d: bytes, i: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        b = d[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


def events(data: bytes):
    """Yield (id, payload bytes/int) from a .fst/.flp file."""
    if data[:4] != b"FLhd":
        raise ValueError("not an FL file")
    hl = struct.unpack_from("<I", data, 4)[0]
    i = 8 + hl
    if data[i:i + 4] != b"FLdt":
        raise ValueError("missing FLdt")
    end = i + 8 + struct.unpack_from("<I", data, i + 4)[0]
    i += 8
    while i < end:
        eid = data[i]
        i += 1
        if eid < 64:
            val, i = data[i], i + 1
        elif eid < 128:
            val, i = struct.unpack_from("<H", data, i)[0], i + 2
        elif eid < 192:
            val, i = struct.unpack_from("<I", data, i)[0], i + 4
        else:
            n, i = _varint(data, i)
            val, i = data[i:i + n], i + n
        yield eid, val


def _text(b: bytes) -> str:
    return b.decode("utf-16-le", "replace").rstrip("\x00")


def parse(path) -> list[Slot]:
    """Return plugin slots in file order (stream order, effects chain order)."""
    slots: list[Slot] = []
    cur: Slot | None = None
    pending_name = ""
    for eid, val in events(Path(path).read_bytes()):
        if eid == EV_PLUGIN_NAME:
            pending_name = _text(val)
        elif eid == EV_NEW_PLUGIN:
            cur = Slot(plugin=pending_name, header=val)
            slots.append(cur)
            pending_name = ""
        elif cur is not None:
            if eid == EV_SLOT_NAME:
                cur.label = _text(val)
            elif eid == EV_PLUGIN_STATE:
                cur.state = val
            else:
                cur.events.append((eid, val))
    return slots


# ---------------------------------------------------------------------------
# Stock plugin state decoders.
# Layouts derived from FL's own plugin presets (names give ground truth) and
# the VS3 files. Scalings marked (guess) are unverified against FL's UI.
# ---------------------------------------------------------------------------

def _ints(state: bytes) -> list[int]:
    n = len(state) // 4
    return list(struct.unpack("<%di" % n, state[:n * 4]))


def knob_to_hz(v: int) -> float:
    """16-bit freq knob -> Hz. Fitted to FL EQ2 '30/40Hz cut' presets."""
    return 25.2 * 2.718281828 ** (v * 1.0216e-4)


def knob_to_q(w: int) -> float:
    """16-bit width knob -> Q (guess)."""
    return 1.4 * 2.718281828 ** (-(w / 65536 - 0.388) * 3.5)


EQ_TYPES = {0: "off", 1: "lowpass", 3: "highpass", 5: "lowshelf",
            6: "peak", 7: "highshelf"}


def decode_eq2(state: bytes) -> dict:
    """Fruity Parametric EQ 2: [ver, gain*7 (0.01 dB), freq*7, width*7, type*7, ...]."""
    v = _ints(state)
    bands = []
    for i in range(7):
        t = v[22 + i]
        bands.append(dict(type=EQ_TYPES.get(t, f"type{t}"), gain_db=v[1 + i] / 100,
                          freq_hz=knob_to_hz(v[8 + i]), q=knob_to_q(v[15 + i])))
    return dict(bands=bands)


def decode_eq1(state: bytes) -> dict:
    """Fruity Parametric EQ: [gain*7, freq*7, width*7, type*7, flags]."""
    v = _ints(state)
    bands = []
    for i in range(7):
        t = v[21 + i]
        bands.append(dict(type=EQ_TYPES.get(t, f"type{t}"), gain_db=v[i] / 100,
                          freq_hz=knob_to_hz(v[7 + i]), q=knob_to_q(v[14 + i] * 2)))
    return dict(bands=bands)


def decode_compressor(state: bytes) -> dict:
    """Fruity Compressor: [ver, thr(0.1dB), ratio(x10), gain(0.1dB), att(0.1ms), rel(ms), type, knee?]. (guess)"""
    v = _ints(state)
    return dict(threshold_db=v[1] / 10, ratio=v[2] / 10, makeup_db=v[3] / 10,
                attack_ms=v[4] / 10, release_ms=float(v[5]), kind=v[6])


def decode_soundgoodizer(state: bytes) -> dict:
    """Soundgoodizer: [ver, mode A-D = 0..3, amount 0..1000]."""
    v = _ints(state)
    return dict(mode="ABCD"[v[1] & 3], amount=v[2] / 1000)


DECODERS = {
    "Fruity Parametric EQ 2": decode_eq2,
    "Fruity Parametric EQ": decode_eq1,
    "Fruity Compressor": decode_compressor,
    "Soundgoodizer": decode_soundgoodizer,
}


def decode(slot: Slot) -> dict | None:
    """Decoded params for a slot, or None if no decoder (Maximus, Pitcher, Patcher...)."""
    f = DECODERS.get(slot.plugin)
    return f(slot.state) if f else None
