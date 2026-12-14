import numpy as np
import soundfile as sf

from recordme import SAMPLE_RATE
from recordme.calibrate import MIN_CONFIDENCE, MIN_LEVEL_DB, estimate_delay, make_chirp
from recordme.config import get_latency, set_latency
from recordme.mixdown import mix_arrays, mixdown
from recordme.session import new_session, open_session


def _tone(n, amp=0.1):
    return (amp * np.sin(2 * np.pi * 220 * np.arange(n) / SAMPLE_RATE)).astype(np.float32)


def test_session_roundtrip(tmp_path):
    s = new_session("C:/beats/My Beat!.wav", 93.5, tmp_path)
    assert s.folder.parent == tmp_path and s.folder.name.startswith("Project_My_Beat_")
    s.add_take("Lead", _tone(4800))
    s.add_take("Lead", _tone(4800))
    s.add_take("Adlib", _tone(2400))
    s.set_take_gain("Lead", 2, -6.0)
    s.set_take_mute("Lead", 1, True)
    assert (s.folder / "Lead_Take_02_Raw.wav").exists()
    info = sf.info(str(s.folder / "Lead_Take_01_Raw.wav"))
    assert (info.samplerate, info.channels, info.subtype) == (48000, 1, "PCM_24")

    r = open_session(s.folder)
    assert r.bpm == 93.5 and r.beat_path == s.beat_path
    assert [(l, n, t.file, t.gain_db, t.muted) for l, n, t in r.list_takes()] == \
           [(l, n, t.file, t.gain_db, t.muted) for l, n, t in s.list_takes()]
    r.add_take("Lead", _tone(100))  # extend
    assert r.list_takes("Lead")[-1][1] == 3
    # new_session on same beat/day reopens
    assert len(new_session("C:/beats/My Beat!.wav", 90, tmp_path).list_takes("Lead")) == 3


def test_mix_sum_gain_mute():
    beat = np.full((1000, 2), 0.1, dtype=np.float32)
    a = np.full(500, 0.1, dtype=np.float32)
    mix, res = mix_arrays(beat, [("Lead", a, 0.0), ("Adlib", a, -20.0)])
    assert np.allclose(mix[0], 0.1 + 0.1 + 0.01, atol=1e-6)
    assert np.allclose(mix[600], 0.1)  # past take end: beat only
    assert res.applied_gain_db == 0.0 and abs(res.peak_db - 20 * np.log10(0.21)) < 1e-3


def test_mix_normalizes_clipping():
    beat = np.full((100, 2), 0.9, dtype=np.float32)
    mix, res = mix_arrays(beat, [("Lead", np.full(100, 0.9, np.float32), 0.0)])
    assert res.peak_db > 0 and res.applied_gain_db < 0
    assert abs(np.max(np.abs(mix)) - 10 ** (-1 / 20)) < 1e-5


def test_mixdown_file_and_mute(tmp_path):
    s = new_session("b.wav", 100, tmp_path)
    s.add_take("Lead", np.full(1000, 0.2, np.float32))
    s.add_take("Double", np.full(1000, 0.2, np.float32))
    s.set_take_mute("Double", 1, True)
    beat = np.zeros((1200, 2), dtype=np.float32)
    res = mixdown(s, beat)
    audio, sr = sf.read(str(res.path))
    assert sr == 48000 and audio.shape == (1200, 2) and res.n_takes == 1
    assert abs(audio[10, 0] - 0.2 * np.sqrt(0.5)) < 1e-4  # Lead centered: -3 dB pan law
    assert sf.info(str(res.path)).subtype == "PCM_24"


def test_calibration_detects_delay():
    rng = np.random.default_rng(0)
    chirp = make_chirp()
    played = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    played[24000: 24000 + len(chirp)] = chirp
    delay = 2371
    rec = np.zeros_like(played)
    rec[delay:] = 0.3 * played[:-delay]
    rec += 0.01 * rng.standard_normal(len(rec)).astype(np.float32)
    res = estimate_delay(played, rec)
    assert res.delay_samples == delay and res.ok


def test_calibration_rejects_noise():
    rng = np.random.default_rng(1)
    chirp = make_chirp()
    played = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    played[24000: 24000 + len(chirp)] = chirp
    rec = 0.05 * rng.standard_normal(len(played)).astype(np.float32)
    res = estimate_delay(played, rec)
    assert not res.ok and res.reason == "confidence"


def _silent_mic(scale, seed=2):
    """Mic input as seen with a muted NT-USB: a short start-up burst, then exact zeros,
    plus the chirp far below a usable level."""
    rng = np.random.default_rng(seed)
    chirp = make_chirp()
    played = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    played[24000: 24000 + len(chirp)] = chirp
    rec = np.zeros_like(played)
    rec[:3360] = 1e-3 * rng.standard_normal(3360)
    rec[5219:] += scale * played[:-5219]
    return played, rec


def test_calibration_rejects_near_silent_mic():
    """Near-silence can still correlate 'confidently'; the level gate must reject it."""
    played, rec = _silent_mic(2e-3)   # chirp peak about -60 dBFS
    res = estimate_delay(played, rec)
    assert res.confidence >= MIN_CONFIDENCE, res   # the old check alone would accept this
    assert not res.ok and res.reason == "level" and res.level_db < MIN_LEVEL_DB
    played, rec = _silent_mic(0.3)    # healthy acoustic loopback
    res = estimate_delay(played, rec)
    assert res.ok and res.delay_samples == 5219 and res.level_db > -20


def test_config_latency_roundtrip(tmp_path):
    p = tmp_path / "config.json"
    assert get_latency("in", "out", p) is None
    set_latency("in", "out", 2371, 55.0, p)
    assert get_latency("in", "out", p) == 2371
    assert get_latency("in", "other", p) is None
