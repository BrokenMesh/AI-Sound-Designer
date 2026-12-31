import numpy as np

from ..core.dsp import colored_noise, filtered, panned, phase_of
from ..core.params import choice, moving, number, wander, whole
from ..core.registry import synth


def scatter(ctx, density: np.ndarray) -> np.ndarray:
    hits = ctx.rng.random(ctx.n) < density / ctx.sr
    hits[0] = True
    return np.flatnonzero(hits)


@synth(
    "whoosh", "motion", "Air rushes past. Swings, throws, fast doors, dodges, transitions.",
    number("low", 300, 40, 8000, "Hz", "tone at the edges"),
    number("high", 2200, 60, 14000, "Hz", "tone at the fastest moment"),
    number("peak", 0.5, 0.05, 0.95, "", "when the fastest moment is, 0 to 1"),
    number("sharp", 2, 0.3, 8, "", "short and snappy or long and soft"),
    number("tone", 0.25, 0, 1, "", "whistling, like a thin stick or a blade"),
    number("travel", 0, -1, 1, "", "moves through the stereo field, sign is the direction"),
    length=lambda p: 0.45,
)
def whoosh(ctx, p):
    turn = np.linspace(0, 1, ctx.n)
    swell = np.where(turn < p.peak, turn / p.peak, (1 - turn) / (1 - p.peak))
    swell = np.sin(np.clip(swell, 0, 1) * np.pi / 2)
    freq = p.low * (p.high / p.low) ** (swell ** 1.5)

    air = filtered(colored_noise(ctx.rng, ctx.n, 0.6), "bandpass", freq, ctx.sr, q=0.7 + 1.6 * p.tone)
    whistle = filtered(colored_noise(ctx.rng, ctx.n, 0), "bandpass", freq * 1.5, ctx.sr, q=18.0, stages=2) * 4
    return panned((air + whistle * p.tone) * swell ** (p.sharp * 1.5), (turn * 2 - 1) * p.travel)


@synth(
    "wind", "nature", "Endless wind with gusts. Weather, open windows, high places, ghosts.",
    moving("strength", 0.5, 0, 1, "", "calm to storm"),
    number("gusts", 0.6, 0, 1, "", "how much the wind swells"),
    number("howl", 0.2, 0, 1, "", "whistling around corners"),
    number("freq", 380, 60, 3000, "Hz", "basic tone of the wind"),
)
def wind(ctx, p):
    result = np.zeros((2, ctx.n))
    gust = np.clip(0.5 + 0.5 * p.gusts * (wander(ctx.rng, ctx.n, ctx.sr, 0.45) + 0.5 * wander(ctx.rng, ctx.n, ctx.sr, 1.7)), 0.02, 1)
    force = p.strength * gust * (2 - p.gusts)
    for side in (-1, 1):
        local = np.clip(force * (1 + 0.25 * wander(ctx.rng, ctx.n, ctx.sr, 3)), 0, 2)
        air = filtered(colored_noise(ctx.rng, ctx.n, 1), "lowpass", p.freq * (0.6 + 4 * local), ctx.sr, q=0.6)
        tone = filtered(colored_noise(ctx.rng, ctx.n, 0.5), "bandpass", p.freq * (1.1 + 1.3 * local), ctx.sr, q=22.0, stages=2)
        result += panned(air * (0.1 + local) + tone * p.howl * 5 * local ** 1.5, side * 0.8)
    return result


@synth(
    "water", "nature", "Drops and bubbles. Single drips, streams, boiling, swimming, potions.",
    moving("density", 40, 0.2, 1500, "/s", "bubbles per second"),
    number("low", 350, 60, 6000, "Hz", "deepest bubble"),
    number("high", 2200, 100, 12000, "Hz", "highest bubble"),
    number("rise", 0.5, 0, 3, "", "pitch rises while the bubble bursts, more sounds rounder"),
    number("ring", 1, 0.2, 5, "", "length of the bubbles"),
    number("spread", 0.6, 0, 1, "", "stereo width"),
)
def water(ctx, p):
    result = np.zeros((2, ctx.n))
    for start in scatter(ctx, p.density):
        pitch = np.exp(ctx.rng.uniform(np.log(p.low), np.log(max(p.high, p.low + 1))))
        ring = p.ring * 14 / pitch ** 0.85
        count = min(ctx.n - start, int(ctx.sr * min(ring * 1.2, 0.8)))
        time = np.arange(count) / ctx.sr
        freq = pitch * (1 + p.rise * time / ring)
        shape = np.sin(2 * np.pi * np.cumsum(freq) / ctx.sr) * np.exp(-6.9 * time / ring) * np.minimum(time / 0.0008, 1)
        result[:, start:start + count] += panned(shape * ctx.rng.random() ** 1.5, ctx.rng.uniform(-1, 1) * p.spread)
    return result


@synth(
    "crackle", "nature", "Random pops. Fire, vinyl, electric sparks, radio static, breaking ice.",
    moving("density", 25, 0.2, 4000, "/s", "pops per second"),
    number("freq", 1800, 80, 14000, "Hz", "tone of the pops"),
    number("snap", 0.6, 0, 1, "", "dull thuds to sharp snaps"),
    number("bursts", 0.4, 0, 1, "", "pops arrive in groups"),
    number("spread", 0.5, 0, 1, "", "stereo width"),
)
def crackle(ctx, p):
    crowd = np.clip(1 + p.bursts * 2.5 * wander(ctx.rng, ctx.n, ctx.sr, 5), 0.02, None)
    result = np.zeros((2, ctx.n))
    where = scatter(ctx, p.density * crowd)
    levels = ctx.rng.random(len(where)) ** 3 + 0.03
    group = ctx.rng.integers(0, 6, len(where))

    for index in range(6):
        train = np.zeros(ctx.n)
        mine = group == index
        train[where[mine]] = levels[mine] * ctx.rng.choice([-1, 1], mine.sum())
        tone = float(np.clip(p.freq * 2 ** ctx.rng.uniform(-1, 1), 40, 18000))
        pops = filtered(train, "bandpass", tone, ctx.sr, q=0.5 + 2 * (1 - p.snap)) + train * 0.25 * p.snap
        result += panned(pops, ctx.rng.uniform(-1, 1) * p.spread)
    return result


@synth(
    "chirp", "nature", "Bird and insect calls, also cute robot or creature chatter.",
    number("freq", 3200, 150, 11000, "Hz", "middle pitch"),
    number("range", 7, 0, 30, "st", "pitch difference between the notes"),
    number("sweep", 6, -24, 24, "st", "every note glides by this much"),
    number("rate", 7, 0.5, 60, "/s", "notes per second"),
    number("note", 0.6, 0.05, 1, "", "length of a note inside its slot"),
    number("trill", 0, 0, 80, "Hz", "fast warble inside the notes"),
    number("buzz", 0, 0, 1, "", "raspy like a cricket or a crow"),
    whole("phrase", 5, 1, 32, "", "number of different notes before the pattern repeats"),
    number("rest", 0.2, 0, 0.95, "", "chance that a note is left out"),
)
def chirp(ctx, p):
    slots = int(np.ceil(ctx.seconds * p.rate)) + 1
    pitches = ctx.rng.uniform(-0.5, 0.5, p.phrase) * p.range
    glides = ctx.rng.choice([1.0, 1.0, -0.6, 0.3], p.phrase) * p.sweep
    sizes = ctx.rng.uniform(0.6, 1.0, p.phrase)
    result = np.zeros(ctx.n)

    for slot in range(slots):
        kind = slot % p.phrase
        if slot and ctx.rng.random() < p.rest:
            continue
        start = int(slot / p.rate * ctx.sr)
        count = min(ctx.n - start, int(ctx.sr / p.rate * p.note * sizes[kind]))
        if count < 8:
            continue
        turn = np.linspace(0, 1, count)
        time = np.arange(count) / ctx.sr
        bend = pitches[kind] + glides[kind] * (turn - 0.5) + (1.5 * np.sin(2 * np.pi * p.trill * time) if p.trill else 0)
        freq = np.minimum(p.freq * 2 ** (bend / 12), ctx.sr * 0.4)
        tone = np.sin(2 * np.pi * np.cumsum(freq) / ctx.sr)
        tone = tone * (1 - p.buzz) + p.buzz * np.sign(tone) * (0.5 + 0.5 * np.sin(2 * np.pi * 95 * time))
        result[start:start + count] += tone * np.sin(np.pi * turn) ** 0.7 * sizes[kind]
    return result


@synth(
    "engine", "machine", "Combustion or electric motor. Cars, mopeds, generators, drones, helicopters.",
    choice("kind", "petrol", ("petrol", "diesel", "electric", "rotor"), "type of motor"),
    moving("rpm", 1200, 60, 16000, "rpm", "engine speed"),
    whole("cylinders", 4, 1, 12, "", "ignitions, for rotor the number of blades"),
    moving("load", 0.4, 0, 1, "", "idling to full throttle"),
    number("rough", 0.3, 0, 1, "", "smooth to nearly broken"),
    number("body", 110, 30, 1200, "Hz", "resonance of exhaust and case"),
)
def engine(ctx, p):
    turns = p.rpm / 60 * (1 + 0.03 * p.rough * wander(ctx.rng, ctx.n, ctx.sr, 8))
    fires = p.cylinders / (2 if p.kind in ("petrol", "diesel") else 1)
    phase = phase_of(turns * fires, ctx.sr)
    turn = phase % 1.0

    if p.kind == "electric":
        whine = np.sin(2 * np.pi * phase * 6) + 0.5 * np.sin(2 * np.pi * phase * 12) + 0.3 * np.sin(2 * np.pi * phase * 6.03)
        hum = np.sin(2 * np.pi * phase) + 0.6 * np.sin(4 * np.pi * phase)
        air = filtered(colored_noise(ctx.rng, ctx.n, 0.5), "bandpass", np.clip(turns * 20, 200, 8000), ctx.sr, q=1.0)
        return whine * (0.25 + 0.5 * p.load) + hum * 0.5 + air * (0.4 + p.load + p.rough)

    fire = np.floor(phase).astype(int)
    strength = 1 - p.rough * 0.7 * ctx.rng.random(fire.max() + 1)[fire]
    grit = colored_noise(ctx.rng, ctx.n, 0.4)

    if p.kind == "rotor":
        chop = np.exp(-((turn - 0.5) * 5) ** 2)
        return filtered(grit * 3, "lowpass", 500 + 1500 * p.load, ctx.sr) * chop * strength + 0.8 * np.sin(2 * np.pi * phase) * chop

    snap = 7 if p.kind == "petrol" else 14
    pulse = np.exp(-turn * snap) * strength
    knock = filtered(grit * np.exp(-turn * 40), "bandpass", 2600, ctx.sr, q=1.2) * (1.6 if p.kind == "diesel" else 0.3)
    raw = pulse * (1 + grit * (0.4 + p.load)) - np.mean(pulse)
    exhaust = filtered(raw, "bell", p.body, ctx.sr, q=1.6, gain=10.0)
    exhaust = filtered(exhaust, "lowpass", 350 + 3800 * p.load ** 1.5, ctx.sr)
    return np.tanh(exhaust * (1 + 2.5 * p.load)) + knock
