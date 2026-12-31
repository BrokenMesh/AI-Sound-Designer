from __future__ import annotations

from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile

from .dsp import follower, resampled, stereo
from .params import SoundError

FORMATS = (".wav", ".ogg", ".flac", ".mp3", ".aif", ".aiff")


def resolve_file(name: str, folder) -> Path:
    from ..library import extract

    if name.startswith("lib:"):
        return extract(name)

    path = Path(name).expanduser()
    path = path if path.is_absolute() else Path(folder or ".") / path
    if not path.is_file():
        raise SoundError(f"sound file not found: {path}")
    return path


@lru_cache(maxsize=48)
def read_file(path: str, changed: float, sr: int) -> np.ndarray:
    try:
        data, rate = soundfile.read(path, dtype="float64", always_2d=True)
    except soundfile.LibsndfileError as error:
        raise SoundError(f"cannot read {path}: {error}") from None

    audio = data.T
    audio = np.repeat(audio, 2, axis=0) if audio.shape[0] == 1 else audio[:2]
    if rate != sr:
        shared = gcd(rate, sr)
        audio = resampled(audio, sr // shared, rate // shared)
    audio.setflags(write=False)
    return audio


def load_audio(name: str, sr: int, folder=None) -> np.ndarray:
    path = resolve_file(name, folder)
    return read_file(str(path), path.stat().st_mtime, sr)


def find_takes(audio: np.ndarray, sr: int, gap: float = 0.18, floor: float = -42) -> list[tuple[int, int]]:
    level = follower(np.max(np.abs(stereo(audio)), axis=0), 0.001, 0.012, sr)
    loud = level > max(level.max() * 10 ** (floor / 20), 1e-5)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(int), [0]])))
    pairs = [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]

    joined = []
    for start, end in pairs:
        if joined and start - joined[-1][1] < gap * sr:
            joined[-1][1] = end
        else:
            joined.append([start, end])

    margin = int(0.004 * sr)
    return [(max(0, a - margin), min(audio.shape[-1], b + margin)) for a, b in joined if b - a > 0.015 * sr]


def write_audio(path: Path, audio: np.ndarray, sr: int, depth: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(audio, -1, 1).T
    if path.suffix.lower() == ".ogg":
        with soundfile.SoundFile(path, "w", sr, data.shape[1], format="OGG", subtype="VORBIS") as target:
            for start in range(0, len(data), 8192):
                target.write(data[start:start + 8192])
        return
    soundfile.write(path, data, sr, subtype=f"PCM_{depth}")
