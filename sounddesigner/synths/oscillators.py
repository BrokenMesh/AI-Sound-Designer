import numpy as np

from ..core.dsp import colored_noise, db, filtered, panned, phase_of, wave
from ..core.params import choice, flag, items, moving, number, whole
from ..core.registry import synth

NOISE_SLOPES = {"white": 0, "pink": 1, "brown": 2, "blue": -1, "violet": -2}


@synth(
    "osc", "tone", "Classic oscillator with unison voices and chords. The base for beeps, pads, basses, lasers.",
    choice("wave", "sine", ("sine", "triangle", "saw", "square"), "waveform"),
    moving("freq", 440, 5, 20000, "Hz", "pitch, note names like C4 work too"),
    moving("width", 0.5, 0.02, 0.98, "", "pulse width of the square wave"),
    whole("voices", 1, 1, 16, "", "stacked detuned copies"),
    number("detune", 12, 0, 200, "cents", "how far the voices are apart"),
    number("spread", 0.6, 0, 1, "", "stereo width of the voices"),
    items("chord", [0], "semitones played together, [0, 4, 7] is a major chord"),
)
def osc(ctx, p):
    result = np.zeros((2, ctx.n))
    places = np.linspace(-1, 1, p.voices) if p.voices > 1 else np.zeros(1)
    for interval in p.chord:
        for place in places:
            freq = np.minimum(p.freq * 2 ** (float(interval) / 12 + place * p.detune / 1200), ctx.sr * 0.45)
            offset = ctx.rng.random() if p.voices > 1 else 0.0
            result += panned(wave(p.wave, phase_of(freq, ctx.sr, offset), freq / ctx.sr, p.width), place * p.spread)
    return result


@synth(
    "additive", "tone", "Sum of harmonics with full control over brightness. Organs, bells, hums, glassy tones.",
    moving("freq", 220, 5, 12000, "Hz", "pitch of the lowest partial"),
    whole("partials", 12, 1, 64, "", "number of harmonics"),
    number("tilt", 6, 0, 24, "dB/oct", "how much quieter high harmonics are"),
    number("even", 1, 0, 1, "", "level of even harmonics, 0 sounds hollow like a clarinet"),
    number("stretch", 0, 0, 0.05, "", "inharmonicity, a little sounds like a piano or a bell"),
    number("fade", 0, 0, 10, "", "high harmonics die away faster"),
    items("levels", [], "own harmonic levels in dB, for example [0, -6, -20]"),
)
def additive(ctx, p):
    levels = p.levels or [-p.tilt * np.log2(k) for k in range(1, p.partials + 1)]
    phase = phase_of(p.freq, ctx.sr)
    result = np.zeros(ctx.n)
    for index, level in enumerate(levels):
        k = index + 1
        ratio = k * np.sqrt(1 + p.stretch * (k * k - 1))
        audible = p.freq * ratio < ctx.sr * 0.45
        amount = db(level) * (p.even if k % 2 == 0 else 1)
        result += amount * audible * np.exp(-ctx.time * p.fade * (k - 1)) * np.sin(2 * np.pi * phase * ratio)
    return result


@synth(
    "fm", "tone", "Frequency modulation. Metallic hits, electric pianos, growls, sci-fi tones.",
    moving("freq", 220, 5, 12000, "Hz", "pitch"),
    number("ratio", 2, 0.05, 20, "", "modulator pitch relative to freq, whole numbers sound harmonic"),
    moving("index", 3, 0, 40, "", "modulation strength, more is brighter"),
    number("ratio2", 1, 0.05, 20, "", "second modulator that shakes the first"),
    moving("index2", 0, 0, 40, "", "strength of the second modulator"),
    number("feedback", 0, 0, 1.5, "", "modulator feeds itself, gets noisy above 1"),
)
def fm(ctx, p):
    phase = 2 * np.pi * phase_of(p.freq, ctx.sr)
    second = p.index2 * np.sin(phase * p.ratio2)
    modulator = np.sin(phase * p.ratio + second)
    for step in range(6 if p.feedback else 0):
        modulator = np.sin(phase * p.ratio + second + p.feedback * modulator)
    return np.sin(phase + p.index * modulator)


@synth(
    "morph", "tone", "Oscillator that glides between waveforms while it plays. Evolving pads and magic.",
    moving("freq", 220, 5, 12000, "Hz", "pitch"),
    moving("shape", 0, 0, 3, "", "0 sine, 1 triangle, 2 saw, 3 square, in between is a blend"),
    whole("voices", 3, 1, 9, "", "stacked detuned copies"),
    number("detune", 8, 0, 100, "cents", "how far the voices are apart"),
    number("spread", 0.7, 0, 1, "", "stereo width of the voices"),
)
def morph(ctx, p):
    result = np.zeros((2, ctx.n))
    places = np.linspace(-1, 1, p.voices) if p.voices > 1 else np.zeros(1)
    for place in places:
        freq = p.freq * 2 ** (place * p.detune / 1200)
        phase = phase_of(freq, ctx.sr, ctx.rng.random() if p.voices > 1 else 0.0)
        for index, shape in enumerate(("sine", "triangle", "saw", "square")):
            weight = np.clip(1 - np.abs(p.shape - index), 0, 1)
            if weight.max() > 0:
                result += panned(weight * wave(shape, phase, freq / ctx.sr), place * p.spread)
    return result


@synth(
    "chip", "tone", "8-bit console sound with arpeggio and stepped pitch. Retro coins, jumps, power-ups.",
    choice("wave", "square", ("square", "triangle", "saw", "noise"), "noise is the console noise channel"),
    moving("freq", 440, 20, 12000, "Hz", "pitch, for noise the grain speed"),
    moving("width", 0.5, 0.05, 0.95, "", "duty cycle, 0.125 is thin, 0.5 is full"),
    items("arp", [0], "semitone steps played one after the other"),
    number("arp_rate", 16, 1, 120, "/s", "arpeggio steps per second"),
    flag("arp_loop", True, "repeat the arpeggio or stay on the last step"),
    number("step_rate", 60, 0, 1000, "/s", "pitch changes only this often, 0 is smooth"),
)
def chip(ctx, p):
    freq = p.freq
    if p.step_rate:
        held = (np.floor(ctx.time * p.step_rate) / p.step_rate * ctx.sr).astype(int)
        freq = freq[np.clip(held, 0, ctx.n - 1)]

    step = np.floor(ctx.time * p.arp_rate).astype(int)
    step = step % len(p.arp) if p.arp_loop else np.minimum(step, len(p.arp) - 1)
    freq = np.minimum(freq * 2 ** (np.array(p.arp, dtype=float)[step] / 12), ctx.sr * 0.45)

    phase = phase_of(freq, ctx.sr)
    if p.wave == "noise":
        count = np.floor(phase * 8).astype(int)
        return ctx.rng.choice([-1.0, 1.0], count.max() + 1)[count]
    if p.wave == "triangle":
        return np.round(wave("triangle", phase, freq / ctx.sr) * 7.5) / 7.5
    return wave(p.wave, phase, freq / ctx.sr, p.width)


@synth(
    "pluck", "tone", "Plucked string. Guitars, harps, rubber bands, twangs.",
    number("freq", 220, 25, 4000, "Hz", "pitch"),
    number("ring", 1.5, 0.02, 12, "s", "how long the string sounds"),
    number("brightness", 0.6, 0, 1, "", "dark finger to sharp pick"),
    number("position", 0.2, 0.02, 0.5, "", "where the string is plucked, near 0 is thin"),
    length=lambda p: min(p.ring * 1.1 + 0.05, 10),
)
def pluck(ctx, p):
    delay = ctx.sr / p.freq - 0.5
    whole_part = int(delay)
    part = delay - whole_part

    burst = colored_noise(ctx.rng, whole_part + 1, 0.0)
    burst = filtered(burst, "lowpass", 300 * 60 ** p.brightness, ctx.sr)
    offset = max(1, int(whole_part * p.position))
    burst = burst - np.roll(burst, offset)

    loss = 10 ** (-3 / (p.freq * p.ring))
    blur = 0.5 - 0.42 * p.brightness
    kernel = np.convolve([1 - blur, blur], [1 - part, part]) * loss
    reach = whole_part + 2
    string = np.zeros(ctx.n + reach)
    string[reach:reach + len(burst)] = burst[:ctx.n]
    for start in range(reach, len(string), whole_part):
        end = min(start + whole_part, len(string))
        for offset, weight in enumerate(kernel):
            string[start:end] += weight * string[start - whole_part - offset:end - whole_part - offset]
    return string[reach:]


@synth(
    "drop", "drum", "Sine that falls in pitch. Kicks, thumps, body hits, sub booms, water plops when it rises.",
    number("top", 180, 10, 8000, "Hz", "start pitch"),
    number("bottom", 50, 10, 8000, "Hz", "end pitch"),
    number("fall", 0.05, 0.002, 3, "s", "how quickly the pitch moves"),
    number("decay", 0.25, 0.01, 6, "s", "how long it sounds"),
    number("click", 0.2, 0, 1, "", "noise tick at the start"),
    number("drive", 0, 0, 1, "", "warm saturation"),
    length=lambda p: p.decay * 1.2 + 0.02,
)
def drop(ctx, p):
    freq = p.bottom + (p.top - p.bottom) * np.exp(-ctx.time / p.fall)
    body = np.sin(2 * np.pi * phase_of(freq, ctx.sr)) * np.exp(-6.9 * ctx.time / p.decay)
    tick = colored_noise(ctx.rng, ctx.n, 0) * np.exp(-ctx.time / 0.0025)
    mixed = body + p.click * filtered(tick, "highpass", 900, ctx.sr) * 2
    return np.tanh(mixed * (1 + 5 * p.drive)) if p.drive else mixed


@synth(
    "noise", "noise", "Steady noise in different colors. Breath, air, hiss, sizzle, the raw material for filters.",
    choice("color", "white", tuple(NOISE_SLOPES), "white is bright, pink natural, brown dark, blue and violet thin"),
    flag("wide", False, "different noise on left and right"),
)
def noise(ctx, p):
    slope = NOISE_SLOPES[p.color]
    if not p.wide:
        return colored_noise(ctx.rng, ctx.n, slope)
    return np.stack([colored_noise(ctx.rng, ctx.n, slope), colored_noise(ctx.rng, ctx.n, slope)])
