# RecordME

A vocal recorder for rappers: lanes, stacked takes, effect chains, one-click mix.

**Download:** [latest release](https://github.com/Web-Of-Code/recordme/releases/latest) · **Platform:** Windows · **Licence:** GPL-3.0 · **More apps:** [Web of Code](https://github.com/Web-Of-Code)

> The Windows builds are not code-signed yet. If SmartScreen warns, choose **More info**, then **Run anyway**.

Windows desktop vocal recorder. Records vocals over a beat on one full-duplex clock, with lanes (Lead, Double, Adlib), stacked takes, per-lane effect chains and a final mixdown. Built around the NT-USB Mini microphone.

## Setup

Requires Windows and Python 3.10.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install numpy scipy sounddevice soundfile pedalboard PySide6 pytest pyinstaller
```

Run from source:

```bash
.venv/Scripts/python -m recordme gui [beat.wav]
```

## Build the exe

```bash
.venv/Scripts/python -m PyInstaller recordme.spec --noconfirm
```

Output: `dist/RecordME/RecordME.exe` (icon from `assets/`) (folder build, about 380 MB; `dist/` and `build/` are git-ignored). Ship the whole `dist/RecordME` folder. User data is created at runtime in `~/.recordme` (config, calibration, presets); nothing from the VS3 pack, `.fst` files or personal presets is bundled.

Errors from the windowed exe are logged to `~/.recordme/recordme.log`. `RecordME.exe --selftest` checks PortAudio, libsndfile, pedalboard and BPM detection, then exits.

## Workflow with the NT-USB Mini

1. Plug in the NT-USB Mini. Headphones go into its headphone jack. Use its hardware direct-monitor knob to hear yourself (dry). The app does not monitor.
2. **Calibrate first.** Hold a headphone cup against the mic grille and press Calibrate (GUI) or run `python -m recordme calibrate`. A chirp is played and recorded; the measured delay is stored per device pair and applied to every take. If it is rejected (low confidence), raise the headphone volume or hold it closer and retry.
3. Load a beat. BPM is auto-detected (70-180); edit the BPM box if it is wrong.
4. Pick a lane, set count-in bars and click, press Record. Stop when done. Each take is stacked under its lane.
5. Pick a preset per lane, then Process. Raw is kept; a `_Processed` file is written next to it.
6. Mix writes `Master_FullSong.wav` (lane chains, master chain, normalized to peak -1 dBFS).

Processed vocals are heard only after a take; the live signal is the hardware monitor.

## CLI

```bash
.venv/Scripts/python -m recordme devices
.venv/Scripts/python -m recordme bpm beat.wav
.venv/Scripts/python -m recordme calibrate
.venv/Scripts/python -m recordme record beat.wav --lane Lead [--bars 1] [--click] [--bpm N]
.venv/Scripts/python -m recordme takes beat.wav [--lane Lead --take 1 --gain -2 --mute on]
.venv/Scripts/python -m recordme process beat.wav [--lane Lead --take 1 --preset Lead]
.venv/Scripts/python -m recordme mix beat.wav [--dry]
.venv/Scripts/python -m recordme presets [--init]
```

`record` stops on Enter. Set `RECORDME_HOME` to relocate `~/.recordme`.

## Output layout

```text
~/Music/RecordME/
└── Project_<BeatName>_<YYYYMMDD>/
    ├── session.json
    ├── Lead_Take_01_Raw.wav
    ├── Lead_Take_01_Processed.wav
    ├── Adlib_Take_01_Raw.wav
    └── Master_FullSong.wav
```

Capture is 48 kHz, written as 24-bit WAV. The beat is read from its original path, not copied.

## Presets

JSON files in `~/.recordme/presets/`, created on first run (`Lead`, `Double`, `Adlib`, `Master`). Edit them freely; defaults are not overwritten.

## Licence note: Vocal Sauce 3

The `VOCAL SAUCE 3 - FL Studio/` pack is licensed content for personal use only. It is git-ignored and is never bundled in the exe. The `.fst` decoder (`recordme/fst.py`) and `presets --seed` exist only to seed your own local presets from a pack you own. Do not redistribute presets derived from it.

## Tests

```bash
QT_QPA_PLATFORM=offscreen .venv/Scripts/python -m pytest tests
```
