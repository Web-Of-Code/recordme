"""WASAPI device enumeration and NT-USB Mini auto-detection."""
from __future__ import annotations

from dataclasses import dataclass

import sounddevice as sd


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    inputs: int
    outputs: int
    default_rate: float


def _wasapi_index() -> int:
    for i, api in enumerate(sd.query_hostapis()):
        if api["name"] == "Windows WASAPI":
            return i
    raise RuntimeError("WASAPI host API not found")


def list_devices() -> list[Device]:
    api = _wasapi_index()
    return [
        Device(i, d["name"], d["max_input_channels"], d["max_output_channels"], d["default_samplerate"])
        for i, d in enumerate(sd.query_devices())
        if d["hostapi"] == api
    ]


def find_default_pair(hint: str = "NT-USB") -> tuple[int | None, int | None]:
    """Return (input_index, output_index) of the first devices whose name contains hint."""
    inp = out = None
    for d in list_devices():
        if hint.lower() not in d.name.lower():
            continue
        if d.inputs and inp is None:
            inp = d.index
        if d.outputs and out is None:
            out = d.index
    return inp, out
