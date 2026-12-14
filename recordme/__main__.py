"""CLI: python -m recordme gui | devices | bpm | calibrate | record | takes | process | mix |
align | comp | presets | hwtest"""
from __future__ import annotations

import argparse
import threading
from pathlib import Path

from .session import DEFAULT_ROOT, LANES, new_session, open_session


def _pair(a) -> tuple[int, int]:
    from .devices import find_default_pair
    inp, out = find_default_pair()
    inp = a.input if a.input is not None else inp
    out = a.output if a.output is not None else out
    if inp is None or out is None:
        raise SystemExit("NT-USB Mini not found. Use --input/--output (see: devices).")
    return inp, out


def _session_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("beat")
    p.add_argument("--root", default=str(DEFAULT_ROOT), help="projects root folder")


def _get_session(a, bpm: float | None = None):
    from .beat import detect_bpm, load_beat
    folder_probe = new_session_folder(a)
    if (folder_probe / "session.json").exists():
        s = open_session(folder_probe)
        if bpm:
            s.bpm = bpm
            s.save()
        return s
    return new_session(a.beat, bpm or detect_bpm(load_beat(a.beat)), Path(a.root))


def new_session_folder(a) -> Path:
    from datetime import datetime
    from .session import _safe
    return Path(a.root) / f"Project_{_safe(Path(a.beat).stem)}_{datetime.now():%Y%m%d}"


def main() -> None:
    p = argparse.ArgumentParser(prog="recordme")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gui", help="open the desktop UI")
    g.add_argument("beat", nargs="?", help="beat to load on start")
    g.add_argument("--root", default=str(DEFAULT_ROOT), help="projects root folder")
    sub.add_parser("devices")
    b = sub.add_parser("bpm")
    b.add_argument("beat")

    c = sub.add_parser("calibrate", help="loopback latency calibration")
    c.add_argument("--input", type=int)
    c.add_argument("--output", type=int)

    hw = sub.add_parser("hwtest", help="loopback test through VB-Audio Virtual Cable")
    hw.add_argument("--input", type=int, help="record device (default: CABLE Output)")
    hw.add_argument("--output", type=int, help="play device (default: CABLE Input)")
    hw.add_argument("--seconds", type=float, default=3.0, help="test take length")

    r = sub.add_parser("record", help="record a take into the session")
    _session_args(r)
    r.add_argument("--lane", choices=LANES, default="Lead")
    r.add_argument("--bpm", type=float, help="override detected BPM")
    r.add_argument("--bars", type=int, default=1, help="count-in bars")
    r.add_argument("--click", action="store_true", help="keep metronome during beat")
    r.add_argument("--input", type=int)
    r.add_argument("--output", type=int)
    r.add_argument("--seconds", type=float, help="cap length (testing)")
    r.add_argument("--latency", type=int, default=None,
                   help="latency samples (default: stored calibration)")

    t = sub.add_parser("takes", help="list or edit takes")
    _session_args(t)
    t.add_argument("--lane", choices=LANES)
    t.add_argument("--take", type=int, help="take number to edit (needs --lane)")
    t.add_argument("--gain", type=float, help="set gain dB")
    t.add_argument("--mute", choices=("on", "off"))
    t.add_argument("--pan", type=float, help="set pan -1 (left) .. 0 (center) .. 1 (right)")

    m = sub.add_parser("mix", help="write Master_FullSong.wav")
    _session_args(m)
    m.add_argument("--dry", action="store_true", help="skip lane/master chains")
    m.add_argument("--target", help="loudness target in LUFS, or 'peak' for peak-only "
                                    "(default: config mix_target_lufs, -14)")

    al = sub.add_parser("align", help="align takes to a Lead take (non-destructive)")
    _session_args(al)
    al.add_argument("--lane", choices=("Double", "Adlib"), default="Double")
    al.add_argument("--take", type=int, help="take number (default: every take in the lane)")
    al.add_argument("--guide", type=int, help="Lead take to align to (default: first unmuted)")
    al.add_argument("--clear", action="store_true", help="remove the alignment instead")

    cp = sub.add_parser("comp", help="auto-comp the unmuted takes of a lane into a new take")
    _session_args(cp)
    cp.add_argument("--lane", choices=LANES, default="Lead")

    pr = sub.add_parser("process", help="render <Lane>_Take_NN_Processed.wav")
    _session_args(pr)
    pr.add_argument("--lane", choices=LANES)
    pr.add_argument("--take", type=int, help="take number (needs --lane); default all")
    pr.add_argument("--preset", help="preset name (default: lane name)")

    pl = sub.add_parser("presets", help="list presets / write defaults / seed from .fst")
    pl.add_argument("--init", action="store_true", help="write default preset JSONs")
    pl.add_argument("--seed", metavar="FST", help="seed EQ+comp from this .fst (local use only)")
    pl.add_argument("--base", choices=LANES, default="Lead", help="template lane for --seed")
    pl.add_argument("--name", help="saved preset name for --seed (default: <base>_<fst name>)")

    a = p.parse_args()

    if a.cmd == "gui":
        from .ui.app import run
        raise SystemExit(run(Path(a.root), a.beat))

    if a.cmd == "devices":
        from .devices import list_devices
        for d in list_devices():
            print(f"{d.index:3d}  in={d.inputs} out={d.outputs}  {d.name}")
        return

    if a.cmd == "bpm":
        from .beat import detect_bpm, load_beat
        print(detect_bpm(load_beat(a.beat)))
        return

    if a.cmd == "hwtest":
        from .hwtest import find_cable, run
        inp, out = find_cable()
        inp = a.input if a.input is not None else inp
        out = a.output if a.output is not None else out
        if inp is None or out is None:
            print("VB-Audio Virtual Cable not found (need WASAPI 'CABLE Input' and "
                  "'CABLE Output'). Install it from vb-audio.com, or pass --input/--output.")
            raise SystemExit(2)
        rep = run(inp, out, a.seconds)
        print("\n".join(rep.lines()))
        raise SystemExit(0 if rep.ok else 1)

    if a.cmd == "calibrate":
        from .calibrate import MIN_CONFIDENCE, MIN_LEVEL_DB, run_calibration
        inp, out = _pair(a)
        print("Hold a headphone cup against the mic grille. Playing chirp in 3 s...")
        import time
        time.sleep(3)
        res = run_calibration(inp, out)
        if res.ok:
            print(f"OK delay={res.delay_samples} samples ({res.delay_samples / 48:.1f} ms) "
                  f"confidence={res.confidence:.1f}  saved")
        elif res.reason == "level":
            print(f"REJECTED level={res.level_db:.0f} dBFS < {MIN_LEVEL_DB:.0f}: the mic barely "
                  "heard the chirp. Check the mic is not muted and its input volume is up, "
                  "then retry. Nothing saved.")
            raise SystemExit(1)
        else:
            print(f"REJECTED confidence={res.confidence:.1f} < {MIN_CONFIDENCE}. "
                  "Raise headphone volume / hold closer to mic, then retry. Nothing saved.")
            raise SystemExit(1)
        return

    if a.cmd == "takes":
        s = _get_session(a)
        if a.take is not None:
            if not a.lane:
                raise SystemExit("--take needs --lane")
            if a.gain is not None:
                s.set_take_gain(a.lane, a.take, a.gain)
            if a.mute:
                s.set_take_mute(a.lane, a.take, a.mute == "on")
            if a.pan is not None:
                s.set_take_pan(a.lane, a.take, a.pan)
        print(f"{s.folder}  bpm={s.bpm}")
        for lane, n, tk in s.list_takes(a.lane):
            print(f"{lane:6s} {n:2d}  {tk.file}  gain={tk.gain_db:+.1f} dB  "
                  f"pan={tk.pan:+.2f}  {'MUTED' if tk.muted else ''}")
        return

    if a.cmd == "mix":
        from .mixdown import mixdown
        s = _get_session(a)
        kw = {}
        if a.target is not None:
            kw["target_lufs"] = None if a.target.lower() == "peak" else float(a.target)
        res = mixdown(s, fx=not a.dry, **kw)
        print(f"saved {res.path}  takes={res.n_takes}  {res.lufs:.1f} LUFS  "
              f"true peak {res.true_peak_db:.1f} dBTP  raw peak {res.peak_db:.1f} dBFS  "
              f"gain {res.applied_gain_db:+.1f} dB  chains={'off' if a.dry else 'on'}  "
              f"cache hits {res.cache_hits}/{res.cache_hits + res.renders}")
        return

    if a.cmd == "align":
        from .align import align_take
        s = _get_session(a)
        for lane, n, _ in s.list_takes(a.lane):
            if a.take is not None and n != a.take:
                continue
            if a.clear:
                s.set_take_align(lane, n, None)
                print(f"{lane} {n}: alignment removed")
                continue
            r = align_take(s, lane, n, a.guide)
            print(f"{lane} {n}: global lag {r.global_lag / 48:+.1f} ms  "
                  f"phrases moved {len(r.segments)}  mean shift {r.mean_shift_ms:.1f} ms  "
                  f"confidence {r.confidence:.2f}")
        return

    if a.cmd == "comp":
        from .comp import auto_comp
        s = _get_session(a)
        r = auto_comp(s, a.lane)
        print(f"saved {a.lane} take {r.number}  bars from takes {r.choice}  "
              f"muted {sorted(r.muted_before)}")
        return

    if a.cmd == "process":
        from .chains import ensure_defaults, process_take
        ensure_defaults()
        s = _get_session(a)
        for lane, n, _ in s.list_takes(a.lane):
            if a.take is not None and n != a.take:
                continue
            print(f"saved {process_take(s, lane, n, preset=a.preset)}")
        return

    if a.cmd == "presets":
        from .chains import (MASTER_PRESET, DEFAULTS, ensure_defaults, list_presets,
                             load_preset, presets_dir, save_preset, seed_from_fst)
        if a.init:
            ensure_defaults()
        if a.seed:
            name = a.name or f"{a.base}_{Path(a.seed).stem.replace(' ', '_')}"
            print(f"saved {save_preset(name, seed_from_fst(load_preset(a.base), a.seed))}")
        print(f"{presets_dir()}: {', '.join(list_presets())}")
        return

    from .beat import load_beat
    from .engine import record_take
    beat = load_beat(a.beat)
    inp, out = _pair(a)
    s = _get_session(a, a.bpm)
    print(f"{a.lane}  BPM {s.bpm}  in={inp} out={out}  Enter = stop")

    stop = threading.Event()

    def wait_enter() -> None:
        try:
            input()
        except EOFError:
            return
        stop.set()

    threading.Thread(target=wait_enter, daemon=True).start()
    res = record_take(beat, s.bpm, inp, out, a.bars, a.click, a.latency, stop,
                      max_seconds=a.seconds)
    take = s.add_take(a.lane, res.vocal, res.dropouts)
    print(f"saved {s.folder / take.file}  peak {res.peak_db:.1f} dBFS  clipped={res.clipped}  "
          f"est_latency={res.est_latency_samples} samples")


main()
