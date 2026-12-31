from dataclasses import dataclass

import numpy as np

from ..core.dsp import blurred, colored_noise, faded, filtered, phase_of
from ..core.params import moving, number, wander, words
from ..core.registry import synth

FRAME = 48
WIDTHS = (80, 100, 140, 220, 300)
FORMANT_LEVELS = (1.0, 0.7, 0.42, 0.25, 0.14)


@dataclass(frozen=True)
class Sound:
    formants: tuple
    length: float
    voice: float = 1.0
    breath: float = 0.0
    hiss: float = 0.0
    hiss_freq: float = 4000
    stop: bool = False


VOWELS = {
    "a": (780, 1220, 2550), "e": (460, 1950, 2600), "i": (290, 2300, 3050), "o": (480, 860, 2450), "u": (320, 760, 2300),
    "ä": (640, 1750, 2500), "ö": (400, 1500, 2300), "ü": (290, 1800, 2250), "@": (520, 1450, 2500),
}
CONSONANTS = {
    "h": Sound((), 0.45, 0.0, 1.0),
    "m": Sound((260, 1000, 2200), 0.6, 0.35),
    "n": Sound((280, 1600, 2600), 0.55, 0.35),
    "l": Sound((360, 1250, 2700), 0.4, 0.6),
    "r": Sound((420, 1150, 1650), 0.4, 0.6),
    "w": Sound((300, 650, 2200), 0.4, 0.6),
    "j": Sound((270, 2150, 3000), 0.35, 0.6),
    "y": Sound((270, 2150, 3000), 0.35, 0.6),
    "s": Sound((), 0.6, 0.0, 0.0, 0.5, 7000),
    "z": Sound((), 0.5, 0.4, 0.0, 0.4, 6500),
    "x": Sound((), 0.7, 0.0, 0.0, 0.7, 2900),
    "f": Sound((), 0.55, 0.0, 0.0, 0.25, 4800),
    "v": Sound((300, 1100, 2300), 0.4, 0.45, 0.0, 0.12, 4500),
    "p": Sound((), 0.4, 0.0, 0.0, 0.7, 900, True),
    "b": Sound((), 0.3, 0.2, 0.0, 0.5, 700, True),
    "t": Sound((), 0.4, 0.0, 0.0, 0.8, 5200, True),
    "d": Sound((), 0.3, 0.2, 0.0, 0.5, 4000, True),
    "k": Sound((), 0.45, 0.0, 0.0, 0.8, 2000, True),
    "g": Sound((), 0.35, 0.2, 0.0, 0.5, 1700, True),
}
SPELLING = (("sch", "x"), ("sh", "x"), ("ch", "x"), ("ck", "k"), ("qu", "kw"), ("c", "k"), ("q", "k"), ("ei", "ai"), ("eu", "oi"), ("oo", "uu"), ("ee", "ii"))


def spoken(say: str) -> list[Sound]:
    text = say.lower()
    for written, heard in SPELLING:
        text = text.replace(written, heard)

    sounds, last = [], VOWELS["@"]
    for index, letter in enumerate(text):
        if letter in VOWELS:
            last = VOWELS[letter]
            sounds.append(Sound(last, 1.0))
        elif letter in CONSONANTS:
            part = CONSONANTS[letter]
            ahead = next((VOWELS[later] for later in text[index:] if later in VOWELS), last)
            sounds.append(Sound(part.formants or ahead, part.length, part.voice, part.breath, part.hiss, part.hiss_freq, part.stop))
        elif letter in " ,.-":
            sounds.append(Sound(last, {" ": 0.5, ",": 1.0, ".": 1.6, "-": 0.25}[letter], 0.0))
    return sounds or [Sound(last, 1.0)]


def glottis(phase: np.ndarray, tension: float) -> np.ndarray:
    turn = phase % 1.0
    opening, closing = 0.48 - 0.12 * tension, 0.22 - 0.13 * tension
    flow = np.where(turn < opening, 0.5 * (1 - np.cos(np.pi * turn / opening)), 0.0)
    falling = (turn >= opening) & (turn < opening + closing)
    flow[falling] = np.cos(np.pi / 2 * (turn[falling] - opening) / closing)
    pressure = np.diff(flow, prepend=flow[0])
    return pressure / (np.max(np.abs(pressure)) + 1e-9)


@synth(
    "voice", "voice", "Speaks and shouts made-up words. Laughs, grunts, jumps, screams, monsters, babble.",
    words("say", "ah", "letters to speak: 'ha ha ha', 'hup', 'oi', 'uuuh', space is a pause"),
    moving("pitch", 160, 30, 1500, "Hz", "man 110, woman 210, child 320, monster 60"),
    number("size", 1, 0.4, 2.2, "", "head size: 0.7 giant, 1 man, 1.17 woman, 1.4 child, 1.8 mouse"),
    number("speed", 7, 0.5, 25, "/s", "sounds per second when no length is given"),
    number("breath", 0.15, 0, 1, "", "airy, 1 is a whisper"),
    number("rough", 0.1, 0, 1, "", "hoarse and growling"),
    number("tension", 0.5, 0, 1, "", "relaxed and dull to pressed and shrill"),
    number("bounce", 0.3, 0, 1, "", "every syllable is accented, good for laughing"),
    number("fall", 2, -12, 24, "st", "pitch falls within every syllable"),
    length=lambda p: sum(sound.length for sound in spoken(p.say)) / p.speed + 0.06,
)
def voice(ctx, p):
    sounds = spoken(p.say)
    lengths = np.array([sound.length for sound in sounds])
    edges = np.concatenate([[0], np.cumsum(lengths)]) / lengths.sum() * (ctx.seconds - 0.03)
    frames = int(np.ceil(ctx.n / FRAME)) + 1
    moment = np.arange(frames) * FRAME / ctx.sr
    which = np.clip(np.searchsorted(edges, moment, side="right") - 1, 0, len(sounds) - 1)
    inside = (moment - edges[which]) / np.maximum(edges[which + 1] - edges[which], 1e-6)

    syllable, since, count = np.zeros(len(sounds), int), np.zeros(len(sounds)), 0
    for index, sound in enumerate(sounds):
        voiced = sound.voice > 0.9
        if voiced and (index == 0 or sounds[index - 1].voice <= 0.9):
            count += 1
            since[index] = edges[index]
        elif voiced:
            since[index] = since[index - 1]
        syllable[index] = count

    def track(values, blur):
        return blurred(np.asarray(values, dtype=float), max(blur * ctx.sr / FRAME, 0.3))

    def full(values):
        return np.interp(np.arange(ctx.n), np.arange(frames) * FRAME, values)

    unit = 1 / p.speed
    ended = moment > edges[-1]
    vowel = np.array([sounds[k].voice > 0.9 for k in which])
    age = np.where(vowel, moment - since[which], 0)
    accent = 1 - p.bounce * np.clip(age / (unit * 1.2), 0, 1) * 0.85
    voicing = track(np.where(ended, 0, [sounds[k].voice for k in which]) * np.where(vowel, accent, 1), 0.009)
    airing = track(np.where(ended, 0, [sounds[k].breath for k in which]), 0.012)

    burst = np.array([
        0.0 if done else sounds[k].hiss * ((u > 0.55) * np.exp(-(u - 0.55) * 7) if sounds[k].stop else np.sin(np.pi * np.clip(u, 0, 1)) ** 0.5)
        for k, u, done in zip(which, inside, ended)
    ])
    hiss_level, hiss_freq = track(burst, 0.002), track([sounds[k].hiss_freq for k in which], 0.004)

    glide = track(-p.fall * np.clip(age / unit, 0, 1.5), 0.01)
    jitter = p.rough * (0.9 * wander(ctx.rng, ctx.n, ctx.sr, 45) + 0.5 * wander(ctx.rng, ctx.n, ctx.sr, 170)) + 0.12 * wander(ctx.rng, ctx.n, ctx.sr, 7)
    phase = phase_of(p.pitch * 2 ** ((full(glide) + jitter) / 12), ctx.sr)
    source = glottis(phase, p.tension)
    if p.rough:
        half = 0.5 + 0.5 * np.cos(np.pi * np.floor(phase)) * np.clip(p.rough * 1.4, 0, 1)
        source = source * (1 - p.rough * 0.65 * half) * (1 + p.rough * 0.8 * wander(ctx.rng, ctx.n, ctx.sr, 90))

    source = filtered(source, "highshelf", 2200, ctx.sr, gain=float(-14 + 20 * p.tension))
    air = colored_noise(ctx.rng, ctx.n, 0.3)
    pulsed_air = air * (0.55 + 0.45 * np.sin(2 * np.pi * phase))
    power = full(voicing)
    excitation = source * power * (1 - 0.92 * p.breath) + pulsed_air * power * p.breath * 0.55 + air * full(airing) * (0.16 + 0.3 * p.breath)

    result = np.zeros(ctx.n)
    top = np.array([list(sounds[k].formants) + [3500, 4500] for k in which])
    for index, (width, level) in enumerate(zip(WIDTHS, FORMANT_LEVELS)):
        center = np.clip(full(track(top[:, index], 0.016)) * p.size, 80, ctx.sr * 0.42)
        sharpness = np.clip(center / (width * p.size ** 0.5 * (1 + 0.6 * p.breath)), 1, 25)
        result += filtered(excitation, "bandpass", center, ctx.sr, q=sharpness) * level * (-1) ** index

    result += filtered(excitation, "lowpass", 260 * p.size, ctx.sr) * 0.25
    fricative = filtered(colored_noise(ctx.rng, ctx.n, 0), "bandpass", np.clip(full(hiss_freq) * p.size ** 0.4, 200, 15000), ctx.sr, q=1.1)
    result = filtered(result + fricative * full(hiss_level) * 0.5, "highpass", float(np.clip(p.pitch.min() * 0.7, 25, 300)), ctx.sr, stages=2)
    return faded(result, ctx.sr, 0.03 if sounds[0].voice > 0.3 else 0.008)
