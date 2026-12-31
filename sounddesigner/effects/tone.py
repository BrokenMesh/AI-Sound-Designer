import numpy as np

from ..core.dsp import analytic, colored_noise, db, faded, fft_convolved, filtered, follower, peak_normalized, resampled, stereo
from ..core.params import choice, items, moving, number, to_number
from ..core.registry import effect
from ..synths.physical import MATERIALS, mode_table

STAGES = {"soft": 1, "steep": 2, "wall": 4}
VOWEL_FILTERS = {"a": (780, 1220, 2550), "e": (460, 1950, 2600), "i": (290, 2300, 3050), "o": (480, 860, 2450), "u": (320, 760, 2300)}
DEVICES = {
    "phone": (320, 3300, 1400, 5, 1.6), "radio": (260, 4600, 1900, 6, 2.2), "megaphone": (420, 4200, 1700, 11, 4.0),
    "intercom": (450, 2900, 1200, 8, 2.6), "toy": (700, 6500, 2600, 9, 3.0), "laptop": (380, 11000, 2200, 4, 1.2), "old_tv": (180, 5200, 900, 5, 1.5),
}


def register_pass(name: str, text: str, default: float):
    @effect(
        name, "filter", text,
        moving("freq", default, 10, 20000, "Hz", "cutoff"),
        moving("q", 0.707, 0.1, 25, "", "resonance, above 2 it whistles"),
        choice("slope", "soft", tuple(STAGES), "how sharply it cuts"),
    )
    def run(ctx, audio, p):
        return filtered(audio, name, p.freq, ctx.sr, q=p.q, stages=STAGES[p.slope])


register_pass("lowpass", "Removes highs. Duller, farther away, softer.", 2000)
register_pass("highpass", "Removes lows. Thinner, smaller, cleans up rumble.", 120)
register_pass("bandpass", "Keeps only the range around freq.", 1000)
register_pass("notch", "Removes only the range around freq, good against ringing.", 1000)


@effect(
    "eq", "filter", "Raises or lowers one range. Use several for a full equalizer.",
    choice("band", "bell", ("bell", "lowshelf", "highshelf"), "one spot, everything below or everything above"),
    moving("freq", 1000, 20, 20000, "Hz", "where"),
    moving("gain", 3, -36, 24, "dB", "how much"),
    number("q", 1, 0.1, 12, "", "narrower with higher values"),
)
def eq(ctx, audio, p):
    return filtered(audio, p.band, p.freq, ctx.sr, q=p.q, gain=p.gain)


@effect(
    "vowel", "filter", "Makes any sound speak like a mouth. Wah effects and talking monsters.",
    choice("start", "a", tuple(VOWEL_FILTERS), "first vowel"),
    choice("end", "o", tuple(VOWEL_FILTERS), "last vowel"),
    number("size", 1, 0.4, 2.2, "", "head size like in voice"),
    number("mix", 1, 0, 1, "", "amount of effect"),
)
def vowel(ctx, audio, p):
    turn = np.linspace(0, 1, ctx.n)
    wet = np.zeros_like(audio)
    for start, end, level in zip(VOWEL_FILTERS[p.start], VOWEL_FILTERS[p.end], (1, 0.7, 0.45)):
        wet += filtered(audio, "bandpass", (start + (end - start) * turn) * p.size, ctx.sr, q=7.0) * level * 2
    return audio * (1 - p.mix) + wet * p.mix


@effect(
    "body", "filter", "The sound shakes a solid object that rings along. Puts sounds inside boxes, pipes, bottles.",
    choice("material", "wood", tuple(MATERIALS), "what rings along"),
    number("freq", 300, 20, 8000, "Hz", "pitch of the object"),
    number("ring", 0, 0, 6, "s", "how long it rings, 0 uses the material's own value"),
    number("mix", 0.5, 0, 1, "", "amount of effect"),
)
def body(ctx, audio, p):
    ratios, rings, gains = mode_table(MATERIALS[p.material], p.freq, p.ring, 0.6, 0.3, 0.2, ctx.rng)
    time = np.arange(int(ctx.sr * min(rings.max() * 1.1 + 0.01, 6))) / ctx.sr
    response = sum(g * np.sin(2 * np.pi * p.freq * r * time) * np.exp(-6.9 * time / s) for r, s, g in zip(ratios, rings, gains) if p.freq * r < ctx.sr * 0.45)
    wet = fft_convolved(audio, response[None])
    dry = np.pad(audio, ((0, 0), (0, wet.shape[1] - audio.shape[1])))
    return dry * (1 - p.mix) + peak_normalized(wet, np.max(np.abs(audio))) * p.mix


@effect(
    "device", "filter", "Plays the sound through a small speaker.",
    choice("kind", "phone", tuple(DEVICES), "which speaker"),
    number("noise", 0.1, 0, 1, "", "hiss of the connection"),
    number("mix", 1, 0, 1, "", "amount of effect"),
)
def device(ctx, audio, p):
    low, high, center, boost, drive = DEVICES[p.kind]
    top = np.max(np.abs(audio)) + 1e-9
    wet = np.repeat(audio.mean(axis=0, keepdims=True), 2, axis=0) / top
    wet = filtered(filtered(wet, "highpass", low, ctx.sr, stages=2), "bell", center, ctx.sr, q=1.0, gain=float(boost))
    wet = np.tanh(wet * drive) + colored_noise(ctx.rng, ctx.n, 0) * p.noise * 0.12
    return audio * (1 - p.mix) + filtered(wet, "lowpass", high, ctx.sr, stages=2) * top * p.mix


@effect(
    "wall", "filter", "The sound comes from behind something.",
    number("thickness", 0.5, 0, 1, "", "curtain, door, concrete wall"),
)
def wall(ctx, audio, p):
    muffled = filtered(audio, "lowpass", 5000 * 0.03 ** p.thickness, ctx.sr, q=0.6, stages=2)
    return muffled * (1 - 0.5 * p.thickness)


@effect(
    "drive", "distortion", "Distortion from warm to broken.",
    choice("kind", "warm", ("warm", "tube", "hard", "fold", "fuzz"), "character"),
    moving("amount", 0.4, 0, 1, "", "how much"),
    number("mix", 1, 0, 1, "", "amount of effect"),
)
def drive(ctx, audio, p):
    top = np.max(np.abs(audio)) + 1e-9
    push = 1 + 40 * np.repeat(p.amount, 4) ** 2
    loud = resampled(audio / top, 4, 1) * push
    bent = {
        "warm": lambda x: np.tanh(x),
        "tube": lambda x: np.where(x > 0, np.tanh(x), np.tanh(x * 0.6) / 0.8),
        "hard": lambda x: np.clip(x, -1, 1),
        "fold": lambda x: np.sin(x * np.pi / 2),
        "fuzz": lambda x: np.sign(x) * (1 - np.exp(-np.abs(x) * 3)),
    }[p.kind](loud)
    wet = resampled(bent, 1, 4)[:, :ctx.n]
    return audio * (1 - p.mix) + wet * top * p.mix


@effect(
    "crush", "distortion", "Lowers digital quality. Retro consoles, robots, broken electronics.",
    number("bits", 8, 1, 16, "", "volume steps, less is dirtier"),
    moving("rate", 11025, 200, 48000, "Hz", "sample rate, less is more metallic"),
    number("mix", 1, 0, 1, "", "amount of effect"),
)
def crush(ctx, audio, p):
    held = np.floor(np.cumsum(np.minimum(p.rate / ctx.sr, 1))).astype(int)
    first = np.flatnonzero(np.diff(held, prepend=-1))
    rough = audio[:, first[np.searchsorted(first, np.arange(ctx.n), side="right") - 1]]
    steps = 2 ** (p.bits - 1)
    return audio * (1 - p.mix) + np.round(rough * steps) / steps * p.mix


@effect(
    "sub", "distortion", "Adds a deep octave below. More weight for impacts, monsters, engines.",
    number("amount", 0.5, 0, 1, "", "how much"),
    number("freq", 110, 40, 300, "Hz", "highest sub pitch"),
)
def sub(ctx, audio, p):
    low = filtered(audio.mean(axis=0), "lowpass", p.freq * 2, ctx.sr, stages=2)
    flips = np.cumsum((low[1:] >= 0) & (low[:-1] < 0), dtype=int)
    square = np.where(np.concatenate([[0], flips]) % 2 == 0, 1.0, -1.0)
    deep = filtered(square * follower(np.abs(low), 0.003, 0.05, ctx.sr), "lowpass", p.freq, ctx.sr, stages=2)
    return audio + stereo(deep) * p.amount * 2


@effect(
    "ring_mod", "distortion", "Multiplies with a tone. Robots, daleks, metallic aliens.",
    moving("freq", 90, 0.5, 8000, "Hz", "modulation pitch"),
    number("mix", 0.7, 0, 1, "", "amount of effect"),
)
def ring_mod(ctx, audio, p):
    tone = np.sin(2 * np.pi * np.cumsum(p.freq) / ctx.sr)
    return audio * (1 - p.mix) + audio * tone * p.mix


@effect(
    "shift", "distortion", "Moves all frequencies by the same Hz. Harmonic sounds become strange and alien.",
    moving("amount", 80, -4000, 4000, "", "shift in Hz"),
    number("mix", 1, 0, 1, "", "amount of effect"),
)
def shift(ctx, audio, p):
    moved = np.real(analytic(audio) * np.exp(2j * np.pi * np.cumsum(p.amount) / ctx.sr))
    return audio * (1 - p.mix) + moved * p.mix


@effect("gain", "dynamics", "Volume in the middle of an effect chain.", moving("amount", 0, -60, 40, "dB", "louder or quieter"))
def gain(ctx, audio, p):
    return audio * db(p.amount)


@effect(
    "compress", "dynamics", "Evens out loud and quiet parts. Denser, closer, more powerful.",
    number("threshold", -20, -60, 0, "dB", "works above this level"),
    number("ratio", 4, 1, 30, "", "how strongly"),
    number("attack", 0.005, 0.0002, 0.3, "s", "slow attack lets the hit through"),
    number("release", 0.1, 0.005, 2, "s", "time until it lets go"),
    number("makeup", 0, 0, 30, "dB", "volume afterwards"),
)
def compress(ctx, audio, p):
    level = 20 * np.log10(follower(np.max(np.abs(audio), axis=0), 0.0005, 0.02, ctx.sr) + 1e-6)
    cut = np.maximum(level - p.threshold, 0) * (1 - 1 / p.ratio)
    return audio * db(p.makeup - follower(cut, p.attack, p.release, ctx.sr))


@effect(
    "gate", "dynamics", "Silences everything below a level. Cuts noise and tails.",
    number("threshold", -40, -80, 0, "dB", "quieter parts disappear"),
    number("release", 0.05, 0.002, 1, "s", "how softly it closes"),
)
def gate(ctx, audio, p):
    level = follower(np.max(np.abs(audio), axis=0), 0.0005, 0.02, ctx.sr)
    return audio * np.clip(follower((level > db(p.threshold)).astype(float), 0.001, p.release, ctx.sr), 0, 1)


@effect(
    "transient", "dynamics", "Shapes hits: more or less attack, longer or shorter tail.",
    number("attack", 0.5, -1, 1, "", "softer to snappier"),
    number("sustain", 0, -1, 1, "", "drier to longer"),
)
def transient(ctx, audio, p):
    level = np.max(np.abs(audio), axis=0)
    quick, slow = follower(level, 0.001, 0.04, ctx.sr) + 1e-5, follower(level, 0.03, 0.04, ctx.sr) + 1e-5
    held = follower(level, 0.001, 0.4, ctx.sr) + 1e-5
    change = np.clip(20 * np.log10(quick / slow), 0, 24) * p.attack + np.clip(20 * np.log10(held / quick), 0, 24) * p.sustain
    return audio * db(np.clip(change, -30, 24))


@effect(
    "limit", "dynamics", "Stops peaks at a ceiling without audible distortion.",
    number("ceiling", -1, -30, 0, "dB", "highest level"),
    number("push", 0, 0, 30, "dB", "volume before the limiter, makes it louder and denser"),
)
def limit(ctx, audio, p):
    pushed = audio * db(p.push)
    needed = np.minimum(1, db(p.ceiling) / np.maximum(np.max(np.abs(pushed), axis=0), 1e-9))
    width = int(0.004 * ctx.sr) | 1
    lowest = np.lib.stride_tricks.sliding_window_view(np.pad(needed, width - 1, mode="edge"), width).min(axis=1)
    summed = np.cumsum(np.concatenate([[0], lowest]))
    return pushed * (summed[width:] - summed[:-width]) / width


@effect(
    "fade", "dynamics", "Fades in or out.",
    number("in", 0, 0, 60, "s", "length of the fade in"),
    number("out", 0, 0, 60, "s", "length of the fade out"),
)
def fade(ctx, audio, p):
    return faded(audio, ctx.sr, getattr(p, "in"), p.out)


@effect(
    "curve", "dynamics", "Free volume curve over time.",
    items("points", [[0, 1], [1, 0]], "list of [seconds, level 0 to 1]"),
)
def curve(ctx, audio, p):
    times = [to_number(point[0]) for point in p.points]
    return audio * np.interp(ctx.time, times, [to_number(point[1]) for point in p.points])
