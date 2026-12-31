from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as sound_config
from .dsp import db, faded, filtered, panned, peak_normalized, stereo, varispeed
from .loudness import loudness
from .params import SoundError, to_number
from .registry import EFFECTS, SYNTHS, Context, all_values, find_unit, fixed_values, moving_values

MAX_SECONDS = 600
MAX_DEPTH = 6


@dataclass
class Rendered:
    audio: np.ndarray
    sr: int

    @property
    def seconds(self) -> float:
        return self.audio.shape[1] / self.sr


def envelope_length(env: dict | None) -> float | None:
    if not env:
        return None
    if env.get("points"):
        return to_number(env["points"][-1][0])
    if to_number(env.get("sustain") or 0) > 0:
        return None
    if "decay" not in env and "release" not in env:
        return None
    return sum(to_number(env.get(key) or 0) for key in ("attack", "hold", "decay", "release"))


def envelope(env: dict | None, ctx: Context) -> np.ndarray | None:
    if not env:
        return None

    p = fixed_values(sound_config.ENVELOPE, env, ctx.rng)
    if p.points:
        times, levels = zip(*[(to_number(point[0]), to_number(point[1])) for point in p.points])
        return np.interp(ctx.time, times, levels)

    attack, hold, decay = max(p.attack, 0.0003), p.hold, max(p.decay, 0.0003)
    time = ctx.time
    bend = {"natural": 5.0, "linear": 0.01, "sharp": 9.0}[p.shape]

    def falling(moment, length):
        turn = np.clip(moment / length, 0, 1)
        return (np.exp(-bend * turn) - np.exp(-bend)) / (1 - np.exp(-bend))

    level = p.sustain + (1 - p.sustain) * falling(time - attack - hold, decay) if "decay" in env or p.sustain else np.ones(ctx.n)
    level = np.where(time < attack + hold, 1.0, level) * np.clip(time / attack, 0, 1)
    if p.release:
        level = level * np.where(time > ctx.seconds - p.release, falling(time - (ctx.seconds - p.release), p.release), 1.0)
    return level


def natural_length(unit, raw_source: dict, rng) -> float | None:
    if unit.name in ("sample", "preset", "group"):
        return None
    return float(unit.length(fixed_values(unit.params, raw_source, rng))) if unit.length else None


def play_source(source: dict, seconds: float | None, fallback: float, ctx: Context) -> np.ndarray:
    unit = find_unit(SYNTHS, source, "source", "synth")
    wanted = seconds or natural_length(unit, source, ctx.rng) or fallback
    if wanted > MAX_SECONDS:
        raise SoundError(f"{unit.name}: {wanted:.0f} s is too long, the limit is {MAX_SECONDS} s")

    inner = ctx.resized(int(wanted * ctx.sr))
    values = moving_values(fixed_values(unit.params, source, inner.rng), unit.params, source, inner)
    audio = stereo(np.nan_to_num(unit.run(inner, values)))
    if seconds and audio.shape[1] > inner.n:
        audio = faded(audio[:, :inner.n], ctx.sr, 0, 0.004)
    return peak_normalized(audio)


def apply_effects(audio: np.ndarray, effects: list | None, ctx: Context) -> np.ndarray:
    for raw in effects or []:
        if raw.get("skip"):
            continue
        unit = find_unit(EFFECTS, raw, "effect", "effect")
        inner = ctx.resized(audio.shape[1])
        audio = np.nan_to_num(unit.run(inner, audio, all_values(unit.params, raw, inner)))
        if audio.shape[1] > MAX_SECONDS * ctx.sr:
            raise SoundError(f"{unit.name}: the result is longer than {MAX_SECONDS} s")
    return audio


def repeat_plan(raw: dict | None, rng) -> list[tuple[float, float, float]]:
    if not raw:
        return [(0.0, 0.0, 0.0)]

    p = fixed_values(sound_config.REPEAT, raw, rng)
    pitches = p.pitches or [0]
    count = len(p.times) or (max(p.count, len(p.pitches)) if p.pitches and "count" not in raw else p.count)
    plan, moment = [], 0.0
    for index in range(count):
        start = to_number(p.times[index]) if p.times else moment + rng.uniform(-0.5, 0.5) * p.jitter * p.interval * (index > 0)
        pitch = to_number(pitches[index % len(pitches)]) + p.pitch_step * index + rng.uniform(-1, 1) * p.pitch_jitter
        level = p.gain_step * index - rng.random() * p.gain_jitter
        plan.append((max(0.0, start), pitch, level))
        moment += p.interval * p.speedup ** index
    return plan


def render_layer(layer: dict, index: int, fallback: float, ctx: Context) -> list[tuple[int, np.ndarray]]:
    name = str(layer.get("name") or f"{layer['source'].get('type')}{index}")
    label = zlib.crc32(name.encode())
    base = int(ctx.rng.integers(0, 2 ** 31))
    p = fixed_values(sound_config.LAYER, layer, np.random.default_rng([base, label]))
    seconds = p.length or envelope_length(layer.get("env"))

    pieces = []
    for number, (offset, pitch, level) in enumerate(repeat_plan(layer.get("repeat"), np.random.default_rng([base, label, 1]))):
        inner = Context(ctx.sr, ctx.n, np.random.default_rng([base, label, 2, number]), ctx.folder, ctx.depth)
        audio = play_source(layer["source"], seconds, max(0.02, fallback - p.start), inner)
        audio = varispeed(audio, 2 ** ((p.pitch + pitch) / 12))
        shape = envelope(layer.get("env"), inner.resized(audio.shape[1]))
        audio = faded(audio, ctx.sr, 0, 0.003) if shape is None else audio * shape
        pieces.append((int((p.start + offset) * ctx.sr), audio * db(level)))

    first = min(start for start, _ in pieces)
    joined = np.zeros((2, max(start + audio.shape[1] for start, audio in pieces) - first))
    for start, audio in pieces:
        joined[:, start - first:start - first + audio.shape[1]] += audio

    settled = Context(ctx.sr, joined.shape[1], np.random.default_rng([base, label, 3]), ctx.folder, ctx.depth)
    joined = apply_effects(joined, layer.get("effects"), settled)
    moving = moving_values(p, [param for param in sound_config.LAYER if param.movable], layer, settled.resized(joined.shape[1]))
    return first, panned(joined * db(moving.gain), moving.pan)


def render_parts(sound: dict, ctx: Context) -> np.ndarray:
    if ctx.depth > MAX_DEPTH:
        raise SoundError("building blocks are nested too deeply, does one use itself?")

    layers = [layer for layer in sound.get("layers") or [] if not layer.get("mute")]
    if any(layer.get("solo") for layer in layers):
        layers = [layer for layer in layers if layer.get("solo")]
    if not layers:
        return np.zeros((2, max(1, int(0.05 * ctx.sr))))

    fallback = to_number(sound.get("duration") or 0) or ctx.seconds
    base = int(ctx.rng.integers(0, 2 ** 31))
    placed = []
    for index, layer in enumerate(layers):
        inner = Context(ctx.sr, ctx.n, np.random.default_rng(base), ctx.folder, ctx.depth + 1)
        placed.append(render_layer(layer, index, fallback, inner))

    mixed = np.zeros((2, max(start + audio.shape[1] for start, audio in placed)))
    for start, audio in placed:
        mixed[:, start:start + audio.shape[1]] += audio
    return apply_effects(mixed, sound.get("effects"), Context(ctx.sr, mixed.shape[1], np.random.default_rng(base + 1), ctx.folder, ctx.depth))


def looped(audio: np.ndarray, sr: int, blend: float) -> np.ndarray:
    size = min(int(blend * sr), audio.shape[1] // 2)
    if size < 2:
        return audio
    turn = np.linspace(0, np.pi / 2, size)
    result = audio[:, :audio.shape[1] - size].copy()
    result[:, :size] = result[:, :size] * np.sin(turn) + audio[:, -size:] * np.cos(turn)
    return result


def trimmed(audio: np.ndarray, sr: int, floor: float = -66) -> np.ndarray:
    level = np.max(np.abs(audio), axis=0)
    loud = np.flatnonzero(level > level.max() * 10 ** (floor / 20))
    return audio[:, :min(audio.shape[1], loud[-1] + int(0.01 * sr))] if len(loud) else audio


def normalized(audio: np.ndarray, sr: int, target: dict | None) -> np.ndarray:
    target = target or {"peak": -1}
    if "loudness" in target:
        audio = audio * db(to_number(target["loudness"]) - loudness(audio, sr))
        ceiling = db(to_number(target.get("peak", -1)))
        return peak_normalized(audio, ceiling) if np.max(np.abs(audio)) > ceiling else audio
    return peak_normalized(audio, db(to_number(target["peak"])))


def render(sound: dict, folder: Path | str | None = None, seed: int | None = None) -> Rendered:
    problems = sound_config.check_sound(sound, folder)
    if problems:
        raise SoundError(problems)

    ready = sound_config.with_knobs(sound)
    p = fixed_values(sound_config.SOUND, ready, np.random.default_rng(0))
    sr = p.sample_rate
    blend = p.loop if p.duration else 0
    ready = {**ready, "duration": p.duration + blend} if p.duration else ready
    ctx = Context(sr, int((p.duration + blend or 1.0) * sr), np.random.default_rng(p.seed if seed is None else seed), folder)

    audio = render_parts(ready, ctx)
    audio = audio - audio.mean(axis=1, keepdims=True) if p.loop else filtered(audio, "highpass", 12, sr)
    if p.duration:
        n = int((p.duration + blend) * sr)
        audio = np.pad(audio[:, :n], ((0, 0), (0, max(0, n - audio.shape[1]))))
    else:
        audio = trimmed(audio, sr)

    audio = looped(audio, sr, blend or p.loop) if p.loop else faded(audio, sr, 0.0004, min(p.fade_out, audio.shape[1] / sr / 2))
    return Rendered(normalized(audio, sr, ready.get("normalize")), sr)


def render_file(path: Path | str, seed: int | None = None) -> Rendered:
    path = Path(path)
    return render(sound_config.load_sound(path), path.parent, seed)
