from dataclasses import dataclass

import numpy as np

from ..core.dsp import colored_noise, fft_convolved, filtered, panned, phase_of
from ..core.params import choice, items, moving, number, wander
from ..core.registry import synth


@dataclass(frozen=True)
class Material:
    ratios: tuple
    ring: float
    damping: float
    softness: float
    contact: float


@dataclass(frozen=True)
class Grain:
    low: float
    high: float
    ring: float
    hiss: float
    hiss_time: float
    modes: int = 3


MATERIALS = {
    "wood": Material((1, 2.57, 4.64, 6.9, 9.2, 12.1), 0.16, 0.9, 0.35, 0.35),
    "metal": Material((1, 1.48, 2.09, 2.56, 3.15, 3.98, 4.73, 5.61, 6.72, 8.1, 9.5, 11.3), 1.6, 0.6, 0.12, 0.15),
    "glass": Material((1, 2.32, 4.25, 6.63, 9.38, 12.2), 0.7, 0.5, 0.14, 0.12),
    "ceramic": Material((1, 1.9, 2.94, 4.3, 5.9, 7.7), 0.3, 0.6, 0.2, 0.25),
    "stone": Material((1, 1.34, 1.83, 2.41, 2.97, 3.7, 4.6, 5.5), 0.07, 0.4, 0.2, 0.7),
    "plastic": Material((1, 1.71, 2.6, 3.6, 4.9), 0.08, 0.5, 0.3, 0.4),
    "rubber": Material((1, 1.5, 2.2), 0.14, 0.9, 1.1, 0.15),
    "bell": Material((0.5, 1, 1.183, 1.506, 2, 2.514, 2.662, 3.011, 4.166, 5.433, 6.796), 4.0, 0.7, 0.25, 0.05),
    "drumskin": Material((1, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156, 3.5, 4.06), 0.4, 0.9, 0.5, 0.25),
    "bamboo": Material((1, 2.8, 5.5, 8.4), 0.12, 0.7, 0.25, 0.3),
    "cardboard": Material((1, 1.6, 2.3, 3.1), 0.06, 0.6, 0.7, 0.8),
    "ice": Material((1, 1.73, 2.72, 3.9, 5.3, 7.1, 9.4), 0.22, 0.35, 0.1, 0.5),
}

GRAINS = {
    "coins": Grain(3200, 9500, 0.22, 0.1, 0.002, 4),
    "keys": Grain(3800, 11000, 0.14, 0.15, 0.002, 4),
    "chain": Grain(1300, 5200, 0.12, 0.25, 0.003, 5),
    "glass": Grain(2600, 9000, 0.18, 0.2, 0.002, 4),
    "gravel": Grain(900, 3800, 0.012, 1.0, 0.005),
    "sand": Grain(3000, 8000, 0.003, 1.0, 0.003, 1),
    "snow": Grain(700, 2600, 0.008, 1.0, 0.007, 2),
    "leaves": Grain(2200, 7500, 0.006, 1.0, 0.009, 2),
    "beads": Grain(2000, 5500, 0.03, 0.3, 0.002),
    "sticks": Grain(500, 2400, 0.045, 0.4, 0.004),
    "bones": Grain(700, 2600, 0.06, 0.3, 0.003),
    "debris": Grain(250, 2200, 0.03, 0.9, 0.012, 4),
}


def mode_table(material: Material, freq: float, ring: float, hardness: float, position: float, rough: float, rng):
    ratios = np.array(material.ratios, dtype=float)
    ratios *= 1 + rough * rng.normal(0, 0.05, len(ratios))
    rings = (ring or material.ring) / np.maximum(ratios, 0.5) ** material.damping
    order = np.arange(1, len(ratios) + 1)
    gains = np.exp(-(ratios - 1) * material.softness * (2.6 - 2.3 * hardness)) * (0.25 + 0.75 * np.abs(np.sin(np.pi * order * position)))
    return ratios, rings, gains


def modal_length(p):
    if p.modes:
        return min(max(float(mode[2]) for mode in p.modes) + 0.05, 10)
    return min((p.ring or MATERIALS[p.material].ring) * 1.1 + 0.03, 10)


@synth(
    "modal", "physical", "Something solid is hit. Wood, metal, glass, stone and more, from a coin to a church bell.",
    choice("material", "wood", tuple(MATERIALS), "what is hit"),
    moving("freq", 400, 20, 12000, "Hz", "pitch of the object, small things are high"),
    number("ring", 0, 0, 12, "s", "how long it rings, 0 uses the material's own value"),
    number("hardness", 0.6, 0, 1, "", "soft mallet to steel hammer"),
    number("position", 0.3, 0.02, 0.5, "", "where it is hit, changes the tone color"),
    number("contact", 1, 0, 4, "", "amount of the dry contact noise"),
    number("rough", 0.2, 0, 1, "", "irregular object, every seed sounds a bit different"),
    items("modes", [], "own resonances [[Hz, dB, seconds], ...], for example from 'analyze'"),
    length=modal_length,
)
def modal(ctx, p):
    material = MATERIALS[p.material]
    if p.modes:
        base = float(p.modes[0][0])
        ratios = np.array([float(mode[0]) for mode in p.modes]) / base
        gains = 10 ** (np.array([float(mode[1]) for mode in p.modes]) / 20)
        rings = np.array([float(mode[2]) for mode in p.modes])
        freq = np.full(ctx.n, base)
    else:
        ratios, rings, gains = mode_table(material, float(p.freq[0]), p.ring, p.hardness, p.position, p.rough, ctx.rng)
        freq = p.freq

    phase = phase_of(freq, ctx.sr)
    body = np.zeros(ctx.n)
    for ratio, ring, gain in zip(ratios, rings, gains):
        if freq.max() * ratio < ctx.sr * 0.45:
            body += gain * np.sin(2 * np.pi * ratio * phase) * np.exp(-6.9 * ctx.time / max(ring, 0.002))

    touch = colored_noise(ctx.rng, ctx.n, 0) * np.exp(-ctx.time / (0.006 - 0.0045 * p.hardness))
    touch = filtered(touch, "lowpass", 700 * 20 ** p.hardness, ctx.sr)
    rise = 1 - np.exp(-ctx.time / (0.0012 * (1.05 - p.hardness) + 1e-5))
    return body * rise + touch * material.contact * p.contact * 3


@synth(
    "drum", "drum", "Drum skin with optional snare wires. Toms, snares, bongos, war drums, dull body hits.",
    number("freq", 120, 25, 1500, "Hz", "pitch of the skin"),
    number("ring", 0.35, 0.02, 4, "s", "how long the skin sounds"),
    number("punch", 0.4, 0, 2, "", "pitch falls after the hit"),
    number("snare", 0, 0, 1, "", "amount of rattling wires"),
    number("snare_ring", 0.18, 0.01, 2, "s", "how long the wires rattle"),
    number("hardness", 0.5, 0, 1, "", "soft hand to hard stick"),
    length=lambda p: max(p.ring, p.snare_ring if p.snare else 0) * 1.1 + 0.03,
)
def drum(ctx, p):
    skin = MATERIALS["drumskin"]
    freq = p.freq * (1 + p.punch * np.exp(-ctx.time / 0.025))
    phase = phase_of(freq, ctx.sr)
    ratios, rings, gains = mode_table(skin, p.freq, p.ring, p.hardness, 0.35, 0.1, ctx.rng)
    body = sum(g * np.sin(2 * np.pi * r * phase) * np.exp(-6.9 * ctx.time / s) for r, s, g in zip(ratios, rings, gains))

    stick = filtered(colored_noise(ctx.rng, ctx.n, 0) * np.exp(-ctx.time / 0.003), "lowpass", 800 * 12 ** p.hardness, ctx.sr)
    wires = filtered(colored_noise(ctx.rng, ctx.n, 0), "bandpass", 4200, ctx.sr, q=0.5) * np.exp(-6.9 * ctx.time / p.snare_ring)
    return body * (1 - 0.6 * p.snare) + stick * 1.5 + wires * p.snare * 8


@synth(
    "cymbal", "drum", "Dense metal shimmer. Hi-hats, cymbals, sizzling plates.",
    number("freq", 520, 100, 3000, "Hz", "size of the plate, low is big"),
    number("ring", 0.3, 0.01, 8, "s", "how long it sounds"),
    number("sizzle", 0.5, 0, 1, "", "noise in the shimmer"),
    number("cut", 5000, 200, 14000, "Hz", "everything below is removed"),
    length=lambda p: p.ring * 1.1 + 0.02,
)
def cymbal(ctx, p):
    metal = np.zeros(ctx.n)
    for ratio in (1.0, 1.342, 1.2312, 1.6532, 1.9523, 2.1523, 2.7, 3.33):
        metal += np.sign(np.sin(2 * np.pi * p.freq * ratio * ctx.time + ctx.rng.random() * 6))
    mixed = metal * (1 - p.sizzle) / 8 + colored_noise(ctx.rng, ctx.n, 0) * p.sizzle * 1.5
    return filtered(mixed, "highpass", p.cut, ctx.sr, stages=2) * np.exp(-6.9 * ctx.time / p.ring)


@synth(
    "particles", "physical", "Many small things collide. Coins, keys, gravel, snow, leaves, debris.",
    choice("material", "gravel", tuple(GRAINS), "what the pieces are made of"),
    moving("density", 120, 0.5, 4000, "/s", "collisions per second"),
    number("size", 1, 0.2, 5, "", "size of the pieces, bigger is deeper"),
    number("variety", 0.7, 0, 1, "", "how different the pieces are"),
    number("spread", 0.5, 0, 1, "", "stereo width"),
    number("dynamics", 0.6, 0, 1, "", "loudness differences between the collisions"),
)
def particles(ctx, p):
    grain = GRAINS[p.material]
    result = np.zeros((2, ctx.n))
    kinds = 10
    length = int(ctx.sr * min(1.5, max(grain.ring, grain.hiss_time * 6) * p.size ** 0.5 * 1.3 + 0.004))
    time = np.arange(length) / ctx.sr

    hits = ctx.rng.random(ctx.n) < p.density / ctx.sr
    hits[min(ctx.n - 1, 2)] = True
    where = np.flatnonzero(hits)
    level = ctx.rng.random(len(where)) ** (1 + 4 * p.dynamics) * 0.9 + 0.1
    kind = ctx.rng.integers(0, kinds, len(where))
    middle = np.sqrt(grain.low * grain.high)

    for index in range(kinds):
        shape = np.zeros(length)
        for mode in range(grain.modes):
            pitch = np.exp(ctx.rng.uniform(np.log(grain.low), np.log(grain.high)))
            pitch = middle * (pitch / middle) ** p.variety / p.size
            if pitch < ctx.sr * 0.45:
                shape += np.sin(2 * np.pi * pitch * time) * np.exp(-6.9 * time / (grain.ring * p.size ** 0.5)) * ctx.rng.uniform(0.4, 1)
        center = np.exp(ctx.rng.uniform(np.log(grain.low), np.log(grain.high))) / p.size
        hiss = filtered(colored_noise(ctx.rng, length, 0), "bandpass", min(center, 18000), ctx.sr, q=0.8) * np.exp(-time / (grain.hiss_time * p.size ** 0.5))
        shape = shape * (1 - 0.7 * grain.hiss) + hiss * grain.hiss * 5

        train = np.zeros(ctx.n)
        mine = kind == index
        train[where[mine]] = level[mine]
        if mine.any():
            result += panned(fft_convolved(train, shape)[:ctx.n], ctx.rng.uniform(-1, 1) * p.spread)
    return result


@synth(
    "friction", "physical", "Things rub and stick. Door creaks, squeaky shoes, brakes, rusty hinges, ropes.",
    moving("rate", 60, 3, 2500, "Hz", "slips per second, slow creaks, above 200 it squeaks"),
    choice("material", "wood", tuple(MATERIALS), "what is resonating"),
    number("freq", 420, 40, 8000, "Hz", "pitch of the resonating body"),
    number("ring", 0, 0, 3, "s", "how long the body rings, 0 uses the material's own value"),
    number("rough", 0.4, 0, 1, "", "irregular slipping"),
    number("hardness", 0.6, 0, 1, "", "dull to sharp"),
)
def friction(ctx, p):
    material = MATERIALS[p.material]
    rate = p.rate * 2 ** (p.rough * (0.7 * wander(ctx.rng, ctx.n, ctx.sr, 6) + 0.5 * wander(ctx.rng, ctx.n, ctx.sr, 40)))
    count = np.floor(phase_of(rate, ctx.sr)).astype(int)
    slips = np.flatnonzero(np.diff(count, prepend=-1) > 0)
    train = np.zeros(ctx.n)
    train[slips] = 1 - p.rough * ctx.rng.random(len(slips)) * 0.9

    ratios, rings, gains = mode_table(material, p.freq, p.ring, p.hardness, 0.3, 0.3, ctx.rng)
    length = int(ctx.sr * min(1.5, rings.max() * 1.1 + 0.005))
    time = np.arange(length) / ctx.sr
    body = sum(
        g * np.sin(2 * np.pi * p.freq * r * time) * np.exp(-6.9 * time / s)
        for r, s, g in zip(ratios, rings, gains) if p.freq * r < ctx.sr * 0.45
    )
    rasp = colored_noise(ctx.rng, length, 0) * np.exp(-time / 0.0015) * p.hardness
    return fft_convolved(train, body + rasp)[:ctx.n]


@synth(
    "rustle", "physical", "Soft material moves. Clothes, paper, bags, bushes, feathers.",
    choice("material", "cloth", ("cloth", "leather", "paper", "plastic", "leaves", "feathers"), "what is moving"),
    moving("speed", 9, 0.5, 80, "/s", "how often the material folds"),
    number("detail", 0.5, 0, 1, "", "fine crackling folds"),
    number("spread", 0.4, 0, 1, "", "stereo width"),
)
def rustle(ctx, p):
    center, q, sharp = {
        "cloth": (1400, 0.4, 0.15), "leather": (700, 0.7, 0.35), "paper": (3800, 0.5, 0.8),
        "plastic": (5200, 0.6, 1.0), "leaves": (4600, 0.4, 0.6), "feathers": (900, 0.35, 0.05),
    }[p.material]

    result = np.zeros((2, ctx.n))
    for side in (-1, 1):
        phase = phase_of(p.speed, ctx.sr, ctx.rng.random() * 9)
        knots = ctx.rng.random(int(phase.max()) + 3) ** 2.2
        index = phase.astype(int)
        u = phase - index
        u = u * u * (3 - 2 * u)
        swell = knots[index] * (1 - u) + knots[index + 1] * u

        folds = np.where(ctx.rng.random(ctx.n) < 900 * p.detail * swell / ctx.sr, ctx.rng.standard_normal(ctx.n), 0)
        folds = filtered(folds, "bandpass", center * 1.6, ctx.sr, q=1.2) * 14 * sharp
        air = filtered(colored_noise(ctx.rng, ctx.n, 0.5), "bandpass", center * (0.7 + 0.6 * swell), ctx.sr, q=q) * swell
        result += panned(air + folds, side * p.spread)
    return result
