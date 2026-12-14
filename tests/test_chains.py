import struct

import numpy as np
import pytest
import soundfile as sf

from recordme import SAMPLE_RATE, chains
from recordme.mixdown import mix_arrays, mixdown, process_lane, process_master
from recordme.session import new_session


def _voice(n=SAMPLE_RATE, amp=0.3):
    t = np.arange(n) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 7000 * t)).astype(np.float32)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RECORDME_HOME", str(tmp_path / "home"))


def test_defaults_render_all_lanes_finite_same_shape():
    x = _voice()
    for lane in chains.LANE_PRESETS:
        y = chains.process_lane(lane, x)
        assert y.shape == x.shape and y.dtype == np.float32
        assert np.isfinite(y).all() and np.abs(y).max() <= 1.0
        assert not np.allclose(y, x)


def test_master_stereo_shape():
    x = np.stack([_voice(), _voice()], axis=1)
    y = chains.process_master(x)
    assert y.shape == x.shape and np.isfinite(y).all() and np.abs(y).max() <= 1.0


def test_highpass_removes_rumble():
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    x = (0.5 * np.sin(2 * np.pi * 30 * t)).astype(np.float32)
    y = chains.render([{"type": "highpass", "freq": 200}], x)
    assert np.abs(y[SAMPLE_RATE // 2:]).max() < 0.5 * 0.3  # 6 dB/oct slope: >10 dB down at 30 Hz


def test_deess_reduces_sibilance_only():
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    ess = (0.3 * np.sin(2 * np.pi * 6500 * t)).astype(np.float32)
    low = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    blk = [{"type": "deess", "freq": 6500, "threshold_db": -30, "ratio": 6.0}]
    assert np.abs(chains.render(blk, ess)[SAMPLE_RATE // 2:]).max() < 0.6 * 0.3
    assert np.abs(chains.render(blk, low)[SAMPLE_RATE // 2:]).max() > 0.28


def test_rejects_wrong_samplerate():
    with pytest.raises(ValueError):
        chains.render([], _voice(), 44100)


def test_unknown_block():
    with pytest.raises(ValueError):
        chains.render([{"type": "nope"}], _voice())


def test_preset_json_roundtrip_and_override():
    chains.ensure_defaults()
    assert set(chains.list_presets()) >= {"Lead", "Double", "Adlib", "Master"}
    assert chains.load_preset("Lead") == chains.DEFAULTS["Lead"]
    chains.save_preset("Lead", [{"type": "gain", "gain_db": -6.0}])
    chains.ensure_defaults()  # must not overwrite edits
    y = chains.process_lane("Lead", np.full(1000, 0.5, np.float32))
    assert np.allclose(y, 0.25, atol=1e-3)
    with pytest.raises(FileNotFoundError):
        chains.load_preset("Missing")


def test_process_take_writes_processed_next_to_raw(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    s.add_take("Lead", _voice())
    out = chains.process_take(s, "Lead", 1)
    assert out.name == "Lead_Take_01_Processed.wav" and out.parent == s.folder
    info = sf.info(str(out))
    assert (info.samplerate, info.channels, info.subtype) == (48000, 1, "PCM_24")
    assert info.frames == SAMPLE_RATE


def test_hooks_fx_flag():
    x = _voice()
    assert np.array_equal(process_lane("Lead", x, fx=False), x)
    assert not np.allclose(process_lane("Lead", x), x)
    m = np.stack([x, x], axis=1)
    assert np.array_equal(process_master(m, fx=False), m)
    assert process_master(m).shape == m.shape


def test_mix_with_fx_and_default_dry():
    beat = np.zeros((SAMPLE_RATE, 2), np.float32)
    x = _voice()
    dry, _ = mix_arrays(beat, [("Lead", x, 0.0)])
    wet, res = mix_arrays(beat, [("Lead", x, 0.0)], fx=True)
    assert np.allclose(dry[:, 0], x) and not np.allclose(wet, dry)
    assert wet.shape == dry.shape and res.n_takes == 1


def test_mixdown_fx_file(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    s.add_take("Adlib", _voice())
    res = mixdown(s, np.zeros((SAMPLE_RATE, 2), np.float32), fx=True)
    audio, sr = sf.read(str(res.path))
    assert sr == 48000 and audio.shape == (SAMPLE_RATE, 2) and np.isfinite(audio).all()


def _fake_state():
    # FL "Fruity Compressor"-like decode input is covered elsewhere; here: fake decoded dicts
    return [
        {"bands": [{"type": "highpass", "gain_db": 0, "freq_hz": 150.0, "q": 1.0},
                   {"type": "peak", "gain_db": 3.0, "freq_hz": 3000.0, "q": 1.2},
                   {"type": "peak", "gain_db": 0.0, "freq_hz": 500.0, "q": 1.0},
                   {"type": "off", "gain_db": 0, "freq_hz": 100.0, "q": 1.0}]},
        {"threshold_db": -20.0, "ratio": 4.0, "makeup_db": 2.0, "attack_ms": 5.0,
         "release_ms": 100.0, "kind": 0},
    ]


def test_seed_from_fst(monkeypatch):
    from recordme import fst
    monkeypatch.setattr(fst, "parse", lambda p: [object(), object()])
    decoded = iter(_fake_state())
    monkeypatch.setattr(fst, "decode", lambda s: next(decoded))
    out = chains.seed_from_fst(chains.DEFAULTS["Lead"], "x.fst")
    types = [b["type"] for b in out]
    assert types[:3] == ["highpass", "peak", "compressor"]
    assert out[0]["freq"] == 150.0 and out[1]["gain_db"] == 3.0 and out[2]["ratio"] == 4.0
    assert {"deess", "reverb", "delay", "limiter"} <= set(types)
    chains.render(out, _voice())  # renders


def test_vstpreset_parser(tmp_path):
    comp = b"STATEBYTES"
    header = b"VST3" + struct.pack("<i", 1) + b"A" * 32
    list_off = len(header) + 8 + len(comp)
    data = header + struct.pack("<q", list_off) + comp
    # offset math: header(40) + int64 list offset(8) -> comp starts at 48
    data += b"List" + struct.pack("<i", 1) + struct.pack("<4sqq", b"Comp", 48, len(comp))
    assert list_off == len(header) + 8 + len(comp)
    p = tmp_path / "x.vstpreset"
    p.write_bytes(data)
    cid, state = chains.read_vstpreset(p)
    assert cid == "A" * 32 and state == comp
    p.write_bytes(b"nope" + b"\0" * 60)
    with pytest.raises(ValueError):
        chains.read_vstpreset(p)
