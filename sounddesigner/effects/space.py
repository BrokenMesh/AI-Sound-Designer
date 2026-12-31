from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.audio import load_audio
from ..core.dsp import convolved, filtered, padded_sum, panned, pitch_shifted, read_at, stretched, varispeed
from ..core.params import SoundError, choice, flag, moving, number, wander, whole, words
from ..core.registry import effect


@dataclass(frozen=True)
class Space:
    decay: float
    predelay: float
    damping: float
    early: float
    size: float
    low_cut: float


SPACES = {
    "room": Space(0.45, 0.004, 0.45, 1.0, 0.018, 90),
    "bathroom": Space(0.9, 0.003, 0.15, 1.2, 0.012, 160),
    "hall": Space(2.4, 0.022, 0.5, 0.5, 0.06, 80),
    "church": Space(5.0, 0.035, 0.55, 0.3, 0.09, 60),
    "cave": Space(3.2, 0.03, 0.65, 0.9, 0.11, 50),
    "tunnel": Space(2.0, 0.012, 0.35, 1.3, 0.05, 130),
    "street": Space(0.8, 0.028, 0.6, 1.0, 0.09, 120),
    "forest": Space(1.1, 0.03, 0.85, 0.35, 0.14, 150),
    "plate": Space(1.6, 0.0, 0.2, 0.0, 0.01, 140),
    "box": Space(0.12, 0.001, 0.5, 1.4, 0.005, 180),
}


@lru_cache(maxsize=32)
def room_response(sr: int, kind: str, decay: float, damping: float, predelay: float) -> np.ndarray:
    space = SPACES[kind]
    rng = np.random.default_rng(1234)
    n = int(sr * (decay * 1.15 + 0.05))
    time = np.arange(n) / sr
    spectrum = np.fft.rfft(rng.standard_normal((2, n)), axis=1)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    edges = (0, 250, 700, 1800, 4000, 8000, sr)

    tail = np.zeros((2, n))
    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        band = np.fft.irfft(spectrum * ((freqs >= low) & (freqs < high)), n, axis=1)
        tail += band * np.exp(-6.9 * time / (decay * (1 - damping * 0.17 * index)))
    tail *= 1 - np.exp(-time / (space.size * 0.25 + 1e-4))
    tail = filtered(tail, "highpass", space.low_cut, sr)
    tail /= np.sqrt(np.sum(tail ** 2) / 2) + 1e-9

    early = np.zeros((2, n))
    for index in range(14 if space.early else 0):
        place = int(sr * space.size * (0.25 + 2.2 * rng.random() ** 1.3))
        if place < n:
            early[:, place] += rng.choice([-1, 1]) * 0.32 * 0.86 ** index * np.array([rng.uniform(0.3, 1), rng.uniform(0.3, 1)])
    response = tail + filtered(early, "lowpass", 9000 * (1 - 0.6 * damping), sr) * space.early
    return np.pad(response, ((0, 0), (int(predelay * sr), 0)))


@effect(
    "reverb", "space", "Room sound. Places the sound somewhere.",
    choice("space", "room", tuple(SPACES), "kind of place"),
    number("mix", 0.25, 0, 1, "", "amount of room"),
    number("decay", 0, 0, 15, "s", "length of the echo, 0 uses the room's own value"),
    number("damping", -1, -1, 1, "", "soft surfaces swallow highs, -1 uses the room's own value"),
    number("predelay", -1, -1, 0.3, "s", "gap before the room answers, -1 uses the room's own value"),
)
def reverb(ctx, audio, p):
    space = SPACES[p.space]
    decay = p.decay or space.decay
    damping = space.damping if p.damping < 0 else p.damping
    predelay = space.predelay if p.predelay < 0 else p.predelay
    wet = convolved(audio, room_response(ctx.sr, p.space, round(decay, 3), round(damping, 3), round(predelay, 4)))
    return padded_sum(audio * (1 - p.mix * 0.6), wet * p.mix * 0.9)


@effect(
    "convolve", "space", "Uses another recording as room or object. Special textures.",
    words("file", "", "impulse response or any short sound, path or 'lib:...'"),
    number("mix", 0.5, 0, 1, "", "amount of effect"),
)
def convolve(ctx, audio, p):
    if not p.file:
        raise SoundError("convolve: 'file' is missing")
    response = load_audio(p.file, ctx.sr, ctx.folder)[:, :ctx.sr * 12]
    wet = convolved(audio, response / (np.sqrt(np.sum(response ** 2) / 2) + 1e-9))
    return padded_sum(audio * (1 - p.mix), wet * p.mix)


@effect(
    "delay", "space", "Echo.",
    number("time", 0.25, 0.001, 3, "s", "gap between echoes"),
    number("feedback", 0.35, 0, 0.95, "", "how many echoes"),
    number("mix", 0.35, 0, 1, "", "volume of the echoes"),
    number("tone", 4000, 200, 20000, "Hz", "every echo gets duller below this"),
    flag("pingpong", False, "echoes jump between left and right"),
)
def delay(ctx, audio, p):
    gap = max(1, int(p.time * ctx.sr))
    count = 1 if p.feedback < 0.01 else min(200, int(np.ceil(-55 / (20 * np.log10(p.feedback)))) + 1)
    result = np.pad(audio, ((0, 0), (0, gap * count)))
    echo = audio * p.mix
    for index in range(1, count + 1):
        echo = filtered(echo, "lowpass", p.tone, ctx.sr, q=0.6)
        placed = panned(echo.mean(axis=0), -0.8 if index % 2 else 0.8) if p.pingpong else echo
        result[:, gap * index:gap * index + ctx.n] += placed
        echo = echo * p.feedback
    return result


@effect(
    "distance", "space", "Moves the sound away: quieter, duller and more room.",
    number("metres", 15, 0, 500, "m", "distance to the listener"),
    choice("space", "street", tuple(SPACES), "surroundings"),
)
def distance(ctx, audio, p):
    far = p.metres / (p.metres + 25)
    direct = filtered(audio, "lowpass", max(600, 18000 / (1 + p.metres / 18)), ctx.sr, q=0.6)
    direct = filtered(direct, "highpass", 30 + 140 * far, ctx.sr)
    space = SPACES[p.space]
    wet = convolved(direct, room_response(ctx.sr, p.space, space.decay, space.damping, space.predelay))
    return padded_sum(direct * (1 - 0.75 * far), wet * 0.6 * far)


def moved(ctx, audio, delays):
    return np.stack([read_at(channel, np.arange(ctx.n) - lag * ctx.sr) for channel, lag in zip(audio, delays)])


@effect(
    "chorus", "movement", "Several slightly different copies. Wider, softer, dreamy.",
    number("rate", 0.8, 0.05, 10, "/s", "movement speed"),
    number("depth", 0.4, 0, 1, "", "movement strength"),
    whole("copies", 3, 1, 6, "", "number of copies"),
    number("mix", 0.5, 0, 1, "", "amount of effect"),
)
def chorus(ctx, audio, p):
    wet = np.zeros_like(audio)
    for index in range(p.copies):
        turn = 2 * np.pi * (p.rate * (1 + 0.13 * index) * ctx.time + index / p.copies)
        wet += moved(ctx, audio, [0.012 + 0.004 * index + 0.005 * p.depth * np.sin(turn + side) for side in (0, 1.6)])
    return audio * (1 - p.mix * 0.5) + wet * p.mix / np.sqrt(p.copies)


@effect(
    "flanger", "movement", "Jet-like sweeping. Portals, time effects, metal pipes.",
    number("rate", 0.4, 0.02, 10, "/s", "movement speed"),
    number("depth", 0.7, 0, 1, "", "movement strength"),
    number("feedback", 0.5, 0, 0.9, "", "metallic resonance"),
    number("mix", 0.6, 0, 1, "", "amount of effect"),
)
def flanger(ctx, audio, p):
    lag = 0.0006 + 0.006 * p.depth * (0.5 + 0.5 * np.sin(2 * np.pi * p.rate * ctx.time))
    wet, copy = np.zeros_like(audio), audio
    for index in range(1 + int(8 * p.feedback)):
        copy = moved(ctx, copy, [lag, lag * 1.05])
        wet += copy
        copy = copy * p.feedback
    return audio + wet * p.mix


@effect(
    "phaser", "movement", "Soft swirling. Magic, dreams, underwater.",
    number("rate", 0.5, 0.02, 10, "/s", "movement speed"),
    number("low", 300, 40, 5000, "Hz", "lowest point"),
    number("high", 2500, 100, 12000, "Hz", "highest point"),
    whole("stages", 4, 1, 8, "", "strength"),
    number("mix", 0.5, 0, 1, "", "amount of effect"),
)
def phaser(ctx, audio, p):
    sweep = p.low * (p.high / p.low) ** (0.5 + 0.5 * np.sin(2 * np.pi * p.rate * ctx.time))
    return audio * (1 - p.mix) + filtered(audio, "allpass", sweep, ctx.sr, q=0.6, stages=p.stages) * p.mix


@effect(
    "tremolo", "movement", "Volume wobbles.",
    moving("rate", 6, 0.1, 200, "/s", "wobbles per second, above 30 it gets rough"),
    number("depth", 0.6, 0, 1, "", "strength"),
    choice("shape", "sine", ("sine", "square", "saw"), "soft or chopped"),
    number("pan", 0, 0, 1, "", "wobbles between left and right instead"),
)
def tremolo(ctx, audio, p):
    phase = np.cumsum(p.rate) / ctx.sr
    move = {"sine": np.sin(2 * np.pi * phase), "square": np.tanh(8 * np.sin(2 * np.pi * phase)), "saw": 1 - 2 * (phase % 1)}[p.shape]
    level = 1 - p.depth * (0.5 - 0.5 * move)
    other = 1 - p.depth * (0.5 + 0.5 * move)
    return np.stack([audio[0] * level, audio[1] * (level * (1 - p.pan) + other * p.pan)])


@effect(
    "vibrato", "movement", "Pitch wobbles.",
    number("rate", 5.5, 0.1, 40, "/s", "wobbles per second"),
    number("depth", 0.4, 0, 6, "st", "strength in semitones"),
    number("drift", 0, 0, 1, "", "irregular like an old tape"),
)
def vibrato(ctx, audio, p):
    size = p.depth * np.log(2) / 12 / (2 * np.pi * p.rate)
    swing = (1 - p.drift) * np.sin(2 * np.pi * p.rate * ctx.time) + p.drift * 2 * wander(ctx.rng, ctx.n, ctx.sr, p.rate)
    lag = size * (swing + 1 + 2 * p.drift)
    return moved(ctx, audio, [lag, lag])


@effect(
    "doppler", "movement", "Something passes by: pitch falls, volume swells, moves across.",
    number("speed", 20, 1, 340, "m/s", "how fast it passes"),
    number("near", 4, 0.5, 100, "m", "shortest distance"),
    number("moment", 0.5, 0, 1, "", "when it is closest, 0 to 1"),
    choice("direction", "right", ("left", "right"), "where it goes"),
)
def doppler(ctx, audio, p):
    along = (ctx.time - p.moment * ctx.seconds) * p.speed
    gap = np.sqrt(along ** 2 + p.near ** 2)
    warped = moved(ctx, audio, [(gap - gap.min()) / 343] * 2) * np.sqrt(p.near / gap) ** 1.5
    side = along / gap * (1 if p.direction == "right" else -1)
    return panned(warped, side * 0.85)


@effect(
    "width", "space", "Stereo width.",
    number("amount", 1.3, 0, 2, "", "0 is mono, 1 unchanged, 2 very wide"),
    number("haas", 0, 0, 0.03, "s", "tiny delay on one side makes mono sounds wide"),
)
def width(ctx, audio, p):
    if p.haas:
        lag = int(p.haas * ctx.sr)
        audio = np.stack([np.pad(audio[0], (0, lag)), np.pad(audio[1], (lag, 0))])
    middle, side = audio.mean(axis=0), (audio[0] - audio[1]) / 2 * p.amount
    return np.stack([middle + side, middle - side])


@effect(
    "pitch", "time", "Changes the pitch but keeps the length.",
    number("semitones", 3, -36, 36, "st", "up or down"),
    number("mix", 1, 0, 1, "", "blend for a second voice"),
)
def pitch(ctx, audio, p):
    wet = pitch_shifted(audio, p.semitones)
    return padded_sum(audio * (1 - p.mix), wet * p.mix)


@effect("speed", "time", "Tape speed: pitch and length change together.", number("factor", 1.2, 0.05, 8, "", "2 is an octave up and half as long"))
def speed(ctx, audio, p):
    return varispeed(audio, p.factor)


@effect("stretch", "time", "Changes the length but keeps the pitch.", number("factor", 1.5, 0.1, 12, "", "2 is twice as long"))
def stretch(ctx, audio, p):
    return stretched(audio, p.factor)


@effect("reverse", "time", "Plays backwards. Suction, rewind, magic charging.")
def reverse(ctx, audio, p):
    return audio[:, ::-1]


@effect(
    "stutter", "time", "Repeats a small piece. Glitches, malfunctions, broken robots.",
    number("start", 0.1, 0, 30, "s", "which piece"),
    number("size", 0.05, 0.003, 1, "s", "length of the piece"),
    whole("times", 4, 1, 64, "", "repetitions"),
)
def stutter(ctx, audio, p):
    start = min(int(p.start * ctx.sr), ctx.n - 1)
    piece = audio[:, start:start + max(8, int(p.size * ctx.sr))].copy()
    edge = min(piece.shape[1] // 4, 64)
    piece[:, :edge] *= np.linspace(0, 1, edge)
    piece[:, piece.shape[1] - edge:] *= np.linspace(1, 0, edge)
    return np.concatenate([audio[:, :start], np.tile(piece, p.times), audio[:, start + piece.shape[1]:]], axis=1)
