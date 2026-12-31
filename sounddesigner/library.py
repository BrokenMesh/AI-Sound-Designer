from __future__ import annotations

import re
import struct
import zipfile
from pathlib import Path

from .core.audio import FORMATS
from .core.params import SoundError, suggest
from .core.settings import cache_folder, home, read_json, write_json


def index_file() -> Path:
    return home() / "library.json"


def load_index() -> dict:
    return read_json(index_file(), {"folders": [], "sounds": {}})


def wav_header(stream) -> tuple[float, int, int]:
    riff, _, form = struct.unpack("<4sI4s", stream.read(12))
    if riff not in (b"RIFF", b"RF64") or form != b"WAVE":
        return 0.0, 0, 0

    channels = rate = speed = 0
    while True:
        head = stream.read(8)
        if len(head) < 8:
            return 0.0, channels, rate
        name, size = struct.unpack("<4sI", head)
        if name == b"fmt ":
            _, channels, rate, speed = struct.unpack("<HHII", stream.read(size + size % 2)[:12])
        elif name == b"data":
            return size / speed if speed else 0.0, channels, rate
        else:
            stream.read(size + size % 2)


def describe_file(opener, name: str, size: int) -> dict:
    seconds, channels, rate = 0.0, 0, 0
    if name.lower().endswith(".wav"):
        try:
            with opener() as stream:
                seconds, channels, rate = wav_header(stream)
        except (struct.error, zipfile.BadZipFile, OSError):
            pass
    return {"seconds": round(seconds, 2), "channels": channels, "rate": rate, "mb": round(size / 1e6, 2)}


def scan_zip(path: Path) -> dict:
    found = {}
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            if entry.filename.lower().endswith(FORMATS) and "__MACOSX" not in entry.filename:
                found[f"lib:{entry.filename}"] = {
                    "path": str(path), "inside": entry.filename, **describe_file(lambda entry=entry: archive.open(entry), entry.filename, entry.file_size),
                }
    return found


def scan_folder(folder: Path) -> dict:
    found = {}
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in FORMATS:
            label = f"lib:{folder.name}/{path.relative_to(folder).as_posix()}"
            found[label] = {"path": str(path), **describe_file(lambda path=path: path.open("rb"), path.name, path.stat().st_size)}
    return found


def archives(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*.zip"))


def add_folder(folder: Path, sounds: dict) -> None:
    index = load_index()
    if str(folder) not in index["folders"]:
        index["folders"].append(str(folder))
    kept = {name: sound for name, sound in index["sounds"].items() if not Path(sound["path"]).is_relative_to(folder)}
    index["sounds"] = {**kept, **sounds}
    write_json(index_file(), index)


def search(query: str, shortest: float = 0, longest: float = 0, limit: int = 25) -> list[tuple[str, dict]]:
    parts = [part for part in re.split(r"[^a-z0-9]+", query.lower()) if part]
    ranked = []
    for name, sound in load_index()["sounds"].items():
        if (shortest and sound["seconds"] < shortest) or (longest and sound["seconds"] > longest):
            continue
        text = name.lower()
        file_name = text.rsplit("/", 1)[-1]
        score = sum((part in text) + (part in file_name) + bool(re.search(rf"\b{part}\b", file_name.replace("_", " "))) for part in parts)
        matched = sum(part in text for part in parts)
        if matched or not parts:
            ranked.append((-matched, -score, name, sound))
    ranked.sort(key=lambda row: row[:3])

    best = ranked[0][0] if ranked else 0
    return [(name, sound) for matched, _, name, sound in ranked if matched == best][:limit]


def find_sound(name: str) -> dict:
    sounds = load_index()["sounds"]
    if not sounds:
        raise SoundError("the sound library is empty, add a folder with 'sounddesigner library add <folder>'")
    if name not in sounds:
        raise SoundError(f"not in the library: {name}.{suggest(name, sounds) if len(sounds) < 5000 else ''}"[:400])
    return sounds[name]


def extract(name: str) -> Path:
    sound = find_sound(name)
    if "inside" not in sound:
        return Path(sound["path"])

    target = cache_folder("library") / re.sub(r'[<>:"|?*\\]', "_", sound["inside"])
    if target.is_file():
        return target
    if not Path(sound["path"]).is_file():
        raise SoundError(f"the archive is not reachable: {sound['path']}")

    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.resolve().is_relative_to(cache_folder("library").resolve()):
        raise SoundError(f"unsafe path in archive: {sound['inside']}")
    temporary = target.with_name(target.name + ".part")
    with zipfile.ZipFile(sound["path"]) as archive, archive.open(sound["inside"]) as source, temporary.open("wb") as output:
        while chunk := source.read(1 << 20):
            output.write(chunk)
    temporary.replace(target)
    return target
