from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..analysis import analyze
from ..core.audio import write_audio
from ..core.dsp import spectra
from ..core.params import SoundError
from ..core.render import render
from ..core.settings import cache_folder, read_json, write_json

COLUMNS = 260
KEEP_DAYS = 14


@lru_cache(maxsize=1)
def engine_version() -> str:
    package = Path(__file__).parent.parent
    files = sorted([*package.rglob("*.py"), *package.rglob("presets/*.yaml")])
    return hashlib.sha1("".join(f"{path.name}{path.stat().st_mtime_ns}" for path in files).encode()).hexdigest()


def file_stamps(node, folder: Path) -> list[str]:
    if isinstance(node, dict):
        stamps = [stamp for value in node.values() for stamp in file_stamps(value, folder)]
        name = node.get("file")
        if isinstance(name, str) and name and not name.startswith("lib:") and (folder / name).is_file():
            stamps.append(f"{folder / name}{(folder / name).stat().st_mtime_ns}")
        return stamps
    return [stamp for value in node for stamp in file_stamps(value, folder)] if isinstance(node, list) else []


def render_key(sound: dict, folder: Path) -> str:
    silent = ("name", "description", "based_on", "edited_from", "tags")
    content = json.dumps({key: value for key, value in sound.items() if key not in silent}, sort_keys=True, default=str)
    return hashlib.sha1("|".join([engine_version(), str(folder), content, *file_stamps(sound, folder)]).encode()).hexdigest()


def outline(audio: np.ndarray, sr: int) -> dict:
    mono = audio.mean(axis=0)
    edges = np.linspace(0, len(mono), COLUMNS + 1).astype(int)
    parts = [mono[a:max(b, a + 1)] for a, b in zip(edges, edges[1:])]
    size, hop = 1024, max(64, len(mono) // COLUMNS)
    level = spectra(np.pad(mono, size // 2), size, hop)
    freqs = np.fft.rfftfreq(size, 1 / sr)
    center = (level * freqs[:, None]).sum(axis=0) / (level.sum(axis=0) + 1e-9)
    tones = np.clip(np.log2(np.maximum(center, 150) / 150) / np.log2(10000 / 150), 0, 1)
    place = np.linspace(0, len(tones) - 1, COLUMNS).astype(int)
    return {
        "low": [round(float(part.min()), 3) for part in parts], "high": [round(float(part.max()), 3) for part in parts],
        "tones": [round(float(value), 2) for value in tones[place]],
    }


def rendered(sound: dict, folder: Path) -> dict:
    key = render_key(sound, folder)
    facts_path, audio_path = cache_folder("renders") / f"{key}.json", cache_folder("renders") / f"{key}.wav"
    if facts_path.is_file() and audio_path.is_file():
        return read_json(facts_path, {})

    result = render(sound, folder)
    facts = analyze(result.audio, result.sr)
    write_audio(audio_path, result.audio, result.sr)
    summary = {
        "key": key, "seconds": round(result.seconds, 3), "loudness": round(float(facts.get("loudness", -70)), 1),
        "words": facts["words"], "warnings": facts["warnings"], **outline(result.audio, result.sr),
    }
    write_json(facts_path, summary)
    return summary


def rendered_or_problems(sound: dict, folder: Path) -> dict:
    try:
        return rendered(sound, folder)
    except SoundError as error:
        return {"problems": error.problems}
    except (ValueError, TypeError, KeyError, IndexError, FloatingPointError, MemoryError) as error:
        return {"problems": [f"{type(error).__name__}: {error}"]}


def forget_old_renders() -> None:
    limit = time.time() - KEEP_DAYS * 86400
    for path in cache_folder("renders").iterdir():
        if path.suffix in (".wav", ".json") and path.stat().st_mtime < limit:
            path.unlink(missing_ok=True)
