"""Session model: one beat, bpm, lanes of stacked takes, persisted as session.json."""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .engine import read_partial, remove_partial, save_wav, split_passes

LANES = ("Lead", "Double", "Adlib")
DEFAULT_ROOT = Path.home() / "Music" / "RecordME"
TRASH = "_trash"       # deleted takes are moved here, never unlinked
PARTIAL = "_partial"   # takes being recorded; leftovers after a crash are recoverable


@dataclass
class Take:
    file: str            # relative to session folder
    gain_db: float = 0.0
    muted: bool = False
    dropouts: int = 0    # audio xruns reported while recording
    start: int = 0       # beat sample where the take starts (punch-in); 0 = from the top
    pan: float = 0.0     # -1 hard left .. 0 center .. +1 hard right (constant-power law)
    align: list | None = None  # [[src_start, src_end, shift], ...] applied on read (align.py)
    comp: list | None = None   # auto-comp sources: [[start, end, source file], ...]
    words: list | None = None  # Whisper transcript: [[start, end, word], ...] samples of the
    #                            take as heard (transcribe.py); None = not transcribed


# default pan width per lane; Double/Adlib takes alternate sides (odd take numbers left)
PAN_SPREAD = {"Lead": 0.0, "Double": 0.7, "Adlib": 0.4}


def default_pan(lane: str, number: int) -> float:
    w = PAN_SPREAD.get(lane, 0.0)
    return 0.0 if not w else (-w if number % 2 else w)


@dataclass
class DeletedTake:
    """What `Session.restore_take` needs to undo a delete."""
    lane: str
    number: int
    take: Take
    raw: Path | None          # file in _trash
    processed: Path | None    # file in _trash, if there was one


@dataclass
class Session:
    folder: Path
    beat_path: str
    bpm: float
    lanes: dict[str, list[Take]] = field(default_factory=lambda: {l: [] for l in LANES})
    # per-lane preset name overrides; a lane without an entry uses the preset named after it
    presets: dict[str, str] = field(default_factory=dict)
    grid_offset: int = 0  # sample of the beat's first downbeat (bar grid for clicks/punch)
    key: str | None = None  # musical key of the beat, "A minor" (pitch.KEYS); None = unknown
    lyrics: str = ""        # lyrics text, optional [bar] markers (lyrics.py)

    @property
    def json_path(self) -> Path:
        return self.folder / "session.json"

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        data = {
            "beat_path": self.beat_path,
            "bpm": self.bpm,
            "grid_offset": int(self.grid_offset),
            "key": self.key,
            "lyrics": self.lyrics,
            "presets": {l: self.preset_for(l) for l in LANES},
            "lanes": {k: [asdict(t) for t in v] for k, v in self.lanes.items()},
        }
        self.json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _take(self, lane: str, number: int) -> Take:
        self._check_lane(lane)
        takes = self.lanes[lane]
        if not 1 <= number <= len(takes):
            raise IndexError(f"{lane} has {len(takes)} takes; no take {number}")
        return takes[number - 1]

    @staticmethod
    def _check_lane(lane: str) -> None:
        if lane not in LANES:
            raise ValueError(f"lane must be one of {LANES}, got {lane!r}")

    def preset_for(self, lane: str) -> str:
        self._check_lane(lane)
        return self.presets.get(lane) or lane

    def set_preset(self, lane: str, preset: str) -> None:
        self._check_lane(lane)
        self.presets[lane] = preset
        self.save()

    def raw_path(self, lane: str, number: int) -> Path:
        return self.folder / self._take(lane, number).file

    def take_audio(self, lane: str, number: int) -> np.ndarray:
        """Mono float32 audio of a take as heard: the raw file with its alignment applied."""
        import soundfile as sf
        from .align import apply_shifts
        audio, sr = sf.read(str(self.raw_path(lane, number)), dtype="float32")
        if sr != 48000:
            raise ValueError(f"{self.raw_path(lane, number).name}: expected 48000 Hz, got {sr}")
        return apply_shifts(audio, self._take(lane, number).align)

    def set_take_align(self, lane: str, number: int, segments: list | None) -> None:
        """Store (or clear with None) a take's alignment; its _Processed.wav is now stale."""
        self._take(lane, number).align = [list(map(int, s)) for s in segments] if segments \
            else None
        self.processed_path(lane, number).unlink(missing_ok=True)
        self.save()

    def processed_path(self, lane: str, number: int) -> Path:
        raw = self.raw_path(lane, number)
        return raw.with_name(raw.name.replace("_Raw.wav", "_Processed.wav"))

    def _rename_take(self, take: Take, lane: str, number: int) -> None:
        """Rename a take's Raw (and Processed, if present) to take `number`."""
        old_raw = self.folder / take.file
        old_proc = old_raw.with_name(old_raw.name.replace("_Raw.wav", "_Processed.wav"))
        new_name = f"{lane}_Take_{number:02d}_Raw.wav"
        if old_raw.name == new_name:
            return
        old_raw.rename(self.folder / new_name)
        take.file = new_name
        if old_proc.exists():
            old_proc.rename(self.folder / new_name.replace("_Raw.wav", "_Processed.wav"))

    def delete_take(self, lane: str, number: int) -> DeletedTake:
        """Move a take's Raw and Processed files to _trash/ and renumber the later takes down.

        Renumbering (not tombstones) keeps `<Lane>_Take_NN` contiguous, which add_take and
        the CLI `--take N` rely on. Later takes are renamed on disk, so take numbers shift.
        Returns a record for `restore_take`."""
        take = self._take(lane, number)
        trash = self.folder / TRASH
        trash.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        moved: list[Path | None] = []
        for p in (self.raw_path(lane, number), self.processed_path(lane, number)):
            if p.exists():
                dest = trash / f"{stamp}_{p.name}"
                shutil.move(str(p), str(dest))
                moved.append(dest)
            else:
                moved.append(None)
        takes = self.lanes[lane]
        del takes[number - 1]
        for i in range(number - 1, len(takes)):
            self._rename_take(takes[i], lane, i + 1)
        self.save()
        return DeletedTake(lane, number, take, moved[0], moved[1])

    def restore_take(self, rec: DeletedTake) -> None:
        """Undo `delete_take`: renumber later takes up and move the files back."""
        self._check_lane(rec.lane)
        if rec.raw is None or not rec.raw.exists():
            raise FileNotFoundError(f"trashed take is gone: {rec.raw}")
        takes = self.lanes[rec.lane]
        number = min(rec.number, len(takes) + 1)
        for i in range(len(takes), number - 1, -1):  # last first, so names never collide
            self._rename_take(takes[i - 1], rec.lane, i + 1)
        name = f"{rec.lane}_Take_{number:02d}_Raw.wav"
        shutil.move(str(rec.raw), str(self.folder / name))
        if rec.processed is not None and rec.processed.exists():
            shutil.move(str(rec.processed),
                        str(self.folder / name.replace("_Raw.wav", "_Processed.wav")))
        rec.take.file = name
        takes.insert(number - 1, rec.take)
        self.save()

    # ---- unfinished takes ---------------------------------------------------

    def partial_path(self, lane: str) -> Path:
        """Fresh path for the raw stream of a take about to be recorded."""
        self._check_lane(lane)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return self.folder / PARTIAL / f"{lane}_{stamp}.raw"

    def find_partials(self) -> list[Path]:
        """Leftover partial takes (a crash or kill during recording)."""
        d = self.folder / PARTIAL
        if not d.exists():
            return []
        return sorted(p for p in d.glob("*.raw") if p.with_suffix(".json").exists())

    def recover_partial(self, path: Path) -> list[Take]:
        """Trim count-in and latency off a partial take, split loop passes, save each as the
        next take of its lane, and delete the partial. Returns the new takes (empty if
        nothing was recorded past the count-in)."""
        audio, meta = read_partial(path)
        lane = meta.get("lane", "Lead")
        passes = split_passes(audio, len(audio), int(meta.get("count_in_samples", 0)),
                              int(meta.get("latency_samples", 0)),
                              int(meta.get("region_samples", len(audio))) or len(audio),
                              bool(meta.get("loop", False)), int(meta.get("bar_samples", 1)))
        start = int(meta.get("start_sample", 0))
        takes = [self.add_take(lane, a, start=start) for a in passes if len(a)]
        remove_partial(path)
        return takes

    def add_take(self, lane: str, audio: np.ndarray, dropouts: int = 0,
                 start: int = 0) -> Take:
        """Save mono audio (its sample 0 == beat sample `start`) as the next stacked take."""
        self._check_lane(lane)
        n = len(self.lanes[lane]) + 1
        name = f"{lane}_Take_{n:02d}_Raw.wav"
        save_wav(self.folder / name, audio)
        take = Take(file=name, dropouts=int(dropouts), start=max(int(start), 0),
                    pan=default_pan(lane, n))
        self.lanes[lane].append(take)
        self.save()
        return take

    def list_takes(self, lane: str | None = None) -> list[tuple[str, int, Take]]:
        """(lane, 1-based take number, Take) for one lane or all."""
        lanes = [lane] if lane else list(LANES)
        return [(l, i + 1, t) for l in lanes for i, t in enumerate(self.lanes[l])]

    def set_take_gain(self, lane: str, number: int, gain_db: float) -> None:
        self._take(lane, number).gain_db = float(gain_db)
        self.save()

    def set_take_mute(self, lane: str, number: int, muted: bool) -> None:
        self._take(lane, number).muted = bool(muted)
        self.save()

    def set_take_pan(self, lane: str, number: int, pan: float) -> None:
        self._take(lane, number).pan = float(min(max(pan, -1.0), 1.0))
        self.save()

    def set_take_words(self, lane: str, number: int, words: list | None) -> None:
        """Store (or clear with None) a take's transcript [[start, end, word], ...]."""
        self._take(lane, number).words = [[int(a), int(b), str(w)] for a, b, w in words] \
            if words is not None else None
        self.save()

    def set_key(self, key: str | None) -> None:
        self.key = key or None
        self.save()

    def set_lyrics(self, text: str) -> None:
        self.lyrics = str(text)
        self.save()


def _safe(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", name).strip("_") or "Beat"


def _same_file(a: str | Path, b: str | Path) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return str(a) == str(b)


def find_project(beat_path: str | Path, root: Path | None = None) -> Path | None:
    """Most recently saved project folder under root whose beat is beat_path, any date."""
    root = root or DEFAULT_ROOT
    best: tuple[float, Path] | None = None
    for js in root.glob(f"Project_{_safe(Path(beat_path).stem)}_*/session.json"):
        try:
            if not _same_file(json.loads(js.read_text(encoding="utf-8"))["beat_path"],
                              beat_path):
                continue
        except (OSError, ValueError, KeyError):
            continue
        m = js.stat().st_mtime
        if best is None or m > best[0]:
            best = (m, js.parent)
    return best[1] if best else None


def new_session(beat_path: str | Path, bpm: float, root: Path | None = None,
                date: datetime | None = None, reuse: bool = True) -> Session:
    """Open the latest project for this beat (any date) or create Project_<Beat>_<YYYYMMDD>/.

    reuse=False always creates a new folder, adding _2, _3... if today's name is taken."""
    root = root or DEFAULT_ROOT
    if reuse:
        found = find_project(beat_path, root)
        if found is not None:
            return open_session(found)
    stamp = (date or datetime.now()).strftime("%Y%m%d")
    base = f"Project_{_safe(Path(beat_path).stem)}_{stamp}"
    folder, k = root / base, 2
    while (folder / "session.json").exists():
        folder, k = root / f"{base}_{k}", k + 1
    s = Session(folder, str(beat_path), float(bpm))
    s.save()
    return s


def open_session(folder: str | Path) -> Session:
    folder = Path(folder)
    data = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    lanes = {l: [] for l in LANES}
    for k, v in data["lanes"].items():
        lanes[k] = [Take(**t) for t in v]
    return Session(folder, data["beat_path"], data["bpm"], lanes,
                   dict(data.get("presets", {})), int(data.get("grid_offset", 0)),
                   data.get("key") or None, str(data.get("lyrics") or ""))
