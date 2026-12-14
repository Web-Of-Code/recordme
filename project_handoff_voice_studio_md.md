# PROJECT HANDOFF: CUSTOM VOCAL STUDIO & BEAT RECORDER

---

## 1. Executive Summary & Vision

The goal of this project is to build a standalone, lightweight **Windows desktop app** designed for vocal tracking, rap performance recording, and automated post-processing. 

Unlike full Digital Audio Workstations (DAWs) such as FL Studio or Ableton, which feature heavy MIDI sequencing and multi-bus routing, this application provides a streamlined, **one-button recording workflow** inspired by RØDE hardware utility apps. It bridges the gap between hardware simplicity and high-end vocal mastering by automatically applying saved **VST3 plugin preset chains** immediately upon take completion.

---

## 2. Core Target Hardware & Audio Architecture

| Specification Component | Requirement / Value |
| :--- | :--- |
| **Primary Input Device** | RØDE NT-USB Mini Condenser Microphone |
| **Hardware Monitoring** | Zero-latency direct 3.5mm headphone audio passthrough |
| **Sample Rate / Bit Depth** | 48.0 kHz / 24-bit uncompressed PCM WAV capture |
| **Target Operating System** | Windows 10 / 11 (64-bit) |
| **Audio Subsystem** | WASAPI Low-Latency / Windows DirectSound API |
| **DSP Processing Engine** | Spotify `pedalboard` wrapper supporting VST3 & native DSP modules |

---

## 3. High-Level User Workflow

1. **Load Instrumental Beat:** User drags and drops or browses for an instrumental track (`.wav` or `.mp3`).
2. **Select Microphone & Preset:** Application auto-detects the RØDE NT-USB Mini and displays a drop-down menu of available vocal presets (VST3 chains, EQ curve profiles, or Impulse Responses).
3. **Record Performance:** User hits `START RECORDING`. The app plays the instrumental beat in sync through headphones while recording the microphone input.
4. **Auto Post-Processing:** User hits `STOP & PROCESS`. The DSP engine silently processes the raw vocal track through the designated preset chain in milliseconds.
5. **Multi-Stem Save:** The app automatically saves organized, timestamped WAV stems to disk.

---

## 4. Preset & DSP Engine Requirements

### Third-Party VST3 Integration
* **Directory Scanner:** Automatic scanning of standard Windows VST3 directories (`C:\Program Files\Common Files\VST3`).
* **Preset File Reader:** Support loading `.vstpreset`, `.ffp`, or binary state preset files directly into active VST3 plugin instances.
* **Chaining Capability:** Ability to stack multiple VST3 plugins sequentially (e.g., Pitch Correction $\rightarrow$ Dynamic EQ $\rightarrow$ Vocal Compressor $\rightarrow$ Reverb / Space).

### Fallback Native DSP Module Stack
For setups without external plugins installed, the engine will feature custom parameter preset profiles constructed from native DSP blocks:
* **High-Pass Filter (HPF):** Steep cut below $80\text{--}100\text{ Hz}$ to remove room rumble and proximity boom.
* **Parametric EQ:** Targeted notches for mud reduction ($300\text{--}400\text{ Hz}$) and high-shelf boosts for presence/air ($3\text{ kHz}$ & $8\text{ kHz}$).
* **Dynamic Range Compressor:** Fast attack and medium release tuned specifically for loud vocal transients and consistent front-of-mix volume.
* **Convolution Reverb:** Support for loading custom `.wav` Impulse Response (IR) room profiles.
* **Peak Limiter / Maximizer:** Brickwall output limiter set at $-0.3\text{ dBFS}$ to maximize loudness without digital clipping.

---

## 5. UI/UX Design Specifications

* **Theme Aesthetic:** Sleek, modern dark-mode GUI inspired by dark studio hardware (deep charcoals `#121212`, accent blues, high-contrast indicators).
* **Beat Player Panel:** Displays track title, waveform summary, play/pause controls, and volume fader for backing track.
* **Live Recording Meter:** Visual gain meter displaying real-time $\text{dBFS}$ levels with a prominent red clipping alert indicator.
* **Mastering Controls:** Single-click dropdown menu for preset selection with preview or quick-toggle toggles.
* **Session File List:** Quick-access list showing recent takes with built-in play, rename, and export buttons.

---

## 6. Directory & File Output Structure

All recorded sessions will be managed systematically in the user's local profile folder (`~/Music/VoiceStudioRecordings/`):

```text
VoiceStudioRecordings/
├── Project_BeatName_20261106/
│   ├── Take_01_Raw_Vocal.wav          (Unprocessed 24-bit 48kHz original input)
│   ├── Take_01_Processed_Vocal.wav    (Vocal track with VST3 preset chain applied)
│   └── Take_01_Master_FullSong.wav    (Summed stereo mixdown of Beat + Processed Vocal)
└── VST3_Presets/                      (User directory for storing .vstpreset files)
```

---

## 7. Phased Implementation Roadmap for Claude Code

### Phase 1: Core Audio Capture & File Management
* Initialize application workspace.
* Configure microphone device enumeration and establish reliable multi-channel stream recording via `sounddevice`.
* Build timestamped WAV export handler.

### Phase 2: Beat Playback & Dual-Track Sync
* Integrate audio file playback engine to handle simultaneous beat streaming and vocal capture.
* Ensure precise latency alignment between backing beat and incoming vocal buffer.

### Phase 3: Pedalboard DSP & VST3 Chain Integration
* Construct the `pedalboard` audio transformation pipeline.
* Build VST3 state loader and implement native fallback DSP preset chains.

### Phase 4: Qt6 GUI Construction & Windows Executable
* Design dark-mode PySide6 interface incorporating gain meters and track selectors.
* Package the complete project into a single, standalone Windows `.exe` bundle using PyInstaller.