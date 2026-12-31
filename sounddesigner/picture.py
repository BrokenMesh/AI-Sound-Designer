from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis import pitch_track
from .core.dsp import spectra, to_db

LEFT, GAP, TITLE = 54, 26, 24
LOW, HIGH = 40, 18000
MARKS = ((50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1k"), (2000, "2k"), (5000, "5k"), (10000, "10k"))
COLORS = np.array([(255, 255, 255), (214, 226, 240), (120, 160, 205), (52, 84, 150), (120, 40, 110), (226, 90, 50), (255, 190, 60)], dtype=float)


def font(size: int):
    return ImageFont.load_default(size)


def colored(values: np.ndarray) -> np.ndarray:
    place = np.clip(values, 0, 1) * (len(COLORS) - 1)
    index = np.minimum(place.astype(int), len(COLORS) - 2)
    part = (place - index)[..., None]
    return (COLORS[index] * (1 - part) + COLORS[index + 1] * part).astype(np.uint8)


def spectrogram(mono: np.ndarray, sr: int, width: int, height: int, seconds: float) -> Image.Image:
    freqs = np.geomspace(HIGH, LOW, height)
    layers = []
    for size in (512, 2048, 8192):
        hop = max(1, min(size // 4, int(seconds * sr / width) + 1))
        level = spectra(np.pad(mono, (size // 2, size)), size, hop)
        moments = np.clip((np.linspace(0, seconds, width) * sr / hop).astype(int), 0, level.shape[1] - 1)
        rows = np.clip(freqs / (sr / size), 0, size // 2 - 1)
        low = rows.astype(int)
        image = level[low] * (1 - (rows - low))[:, None] + level[low + 1] * (rows - low)[:, None]
        layers.append(to_db(image[:, moments] * np.sqrt(size / 2048)))

    where = np.log2(freqs)[:, None]
    fine = np.clip((np.log2(1500) - where) / 1.5, 0, 1)
    coarse = np.clip((where - np.log2(3000)) / 1.5, 0, 1)
    mixed = layers[0] * coarse + layers[2] * fine + layers[1] * (1 - coarse - fine)
    mixed[:, np.linspace(0, seconds, width) > len(mono) / sr] = -200
    return Image.fromarray(colored((mixed - mixed.max() + 72) / 72))


def draw_sound(canvas: Image.Image, top: int, left: int, width: int, height: int, name: str, audio: np.ndarray, sr: int, seconds: float) -> None:
    draw = ImageDraw.Draw(canvas)
    mono = audio.mean(axis=0)
    wave_height = int(height * 0.26)
    draw.text((left, top), f"{name}   {audio.shape[1] / sr:.2f} s", fill=(20, 20, 20), font=font(14))
    top += TITLE

    middle, columns = top + wave_height // 2, int(width * audio.shape[1] / sr / seconds)
    edges = np.linspace(0, audio.shape[1], max(1, columns) + 1).astype(int)
    for column in range(max(1, columns)):
        part = mono[edges[column]:max(edges[column + 1], edges[column] + 1)]
        draw.line([(left + column, middle - part.max() * wave_height / 2), (left + column, middle - part.min() * wave_height / 2)], fill=(52, 84, 150))

    top += wave_height + 4
    tall = height - wave_height - TITLE - 22
    canvas.paste(spectrogram(mono, sr, width, tall, seconds), (left, top))
    draw.rectangle([left, top, left + width, top + tall], outline=(170, 170, 170))

    def row(freq):
        return top + tall * (1 - np.log(freq / LOW) / np.log(HIGH / LOW))

    for freq, label in MARKS:
        draw.line([(left - 4, row(freq)), (left, row(freq))], fill=(120, 120, 120))
        draw.text((left - 8, row(freq)), label, fill=(90, 90, 90), font=font(10), anchor="rm")

    times, pitches, sure = pitch_track(mono, sr)
    for moment, pitch, clear in zip(times, pitches, sure):
        if clear > 0.85 and LOW < pitch < HIGH:
            x, y = left + moment / seconds * width, row(pitch)
            draw.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(0, 150, 90))

    step = next(size for size in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 120) if seconds / size <= max(4, width / 70))
    for index in range(int(seconds / step) + 1):
        x = left + index * step / seconds * width
        draw.line([(x, top + tall), (x, top + tall + 4)], fill=(120, 120, 120))
        draw.text((x, top + tall + 6), f"{index * step:g}", fill=(90, 90, 90), font=font(10), anchor="mt")


def draw_sheet(path: Path, names: list[str], sounds: list[tuple[np.ndarray, int]]) -> Path:
    single = len(sounds) == 1
    columns = 1 if single else 2 if len(sounds) <= 4 else 3
    width, height = (900, 480) if single else (480, 260)
    rows = int(np.ceil(len(sounds) / columns))
    seconds = max(audio.shape[1] / sr for audio, sr in sounds)

    canvas = Image.new("RGB", (columns * (width + LEFT + GAP), rows * (height + GAP)), (255, 255, 255))
    for index, (name, (audio, sr)) in enumerate(zip(names, sounds)):
        left, top = index % columns * (width + LEFT + GAP) + LEFT, index // columns * (height + GAP) + 6
        draw_sound(canvas, top, left, width, height, name, audio, sr, seconds)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path
