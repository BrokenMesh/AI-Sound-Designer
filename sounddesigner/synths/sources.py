import numpy as np

from ..core import presets
from ..core.audio import find_takes, load_audio
from ..core.dsp import colored_noise, faded, panned, read_at, stretched, varispeed
from ..core.params import SoundError, choice, flag, items, moving, number, table, whole, words
from ..core.registry import synth

SAMPLE_HELP = "path next to the sound file, or 'lib:...' from 'sounddesigner library search'"


@synth(
    "sample", "external", "Plays an external recording: your own file or one from the sound library.",
    words("file", "", SAMPLE_HELP),
    whole("take", 0, 0, 500, "", "many files hold several takes, 1 plays the first one only, 0 plays the whole file"),
    number("from", 0, 0, 36000, "s", "start inside the file"),
    number("to", 0, 0, 36000, "s", "end inside the file, 0 is the end"),
    number("speed", 1, 0.05, 8, "", "tape speed, changes pitch and length together"),
    number("stretch", 1, 0.1, 10, "", "changes the length but keeps the pitch"),
    flag("reverse", False, "play backwards"),
    flag("mono", False, "mix both channels together"),
)
def sample(ctx, p):
    audio = cut_sample(p, ctx.sr, ctx.folder)
    if p.mono:
        audio = np.repeat(audio.mean(axis=0, keepdims=True), 2, axis=0)
    if p.reverse:
        audio = audio[:, ::-1]
    return faded(stretched(varispeed(audio, p.speed), p.stretch), ctx.sr, 0.0005, 0.004)


def cut_sample(p, sr: int, folder) -> np.ndarray:
    if not p.file:
        raise SoundError("sample: 'file' is missing")

    audio = load_audio(p.file, sr, folder)
    if p.take:
        takes = find_takes(audio, sr)
        if p.take > len(takes):
            raise SoundError(f"sample: '{p.file}' has only {len(takes)} takes")
        start, end = takes[p.take - 1]
        audio = audio[:, start:end]

    first, last = int(getattr(p, "from") * sr), int(p.to * sr) if p.to else audio.shape[1]
    if first >= min(last, audio.shape[1]):
        raise SoundError(f"sample: nothing left between from and to, the file is {audio.shape[1] / sr:.2f} s long")
    return audio[:, first:last]


@synth(
    "grains", "external", "Cuts a recording or a waveform into tiny pieces and scatters them. Clouds, crowds, textures, freezes.",
    words("file", "", SAMPLE_HELP + ", empty uses 'wave'"),
    choice("wave", "sine", ("sine", "saw", "noise"), "grain content when there is no file"),
    moving("freq", 600, 20, 12000, "Hz", "pitch of the wave grains"),
    moving("density", 40, 1, 500, "/s", "grains per second"),
    number("size", 0.06, 0.002, 1, "s", "length of a grain"),
    moving("place", 0.3, 0, 1, "", "where in the file the grains come from, 0 to 1"),
    number("scatter", 0.1, 0, 1, "", "randomness of the place"),
    number("pitch", 0, -36, 36, "st", "transposition of all grains"),
    number("pitch_spread", 2, 0, 36, "st", "random pitch per grain"),
    number("spread", 0.8, 0, 1, "", "stereo width"),
)
def grains(ctx, p):
    source = load_audio(p.file, ctx.sr, ctx.folder).mean(axis=0) if p.file else None
    result = np.zeros((2, ctx.n))
    size = max(16, int(p.size * ctx.sr))
    window = np.hanning(size)
    starts = np.flatnonzero(np.diff(np.floor(np.cumsum(p.density / ctx.sr)), prepend=-1) > 0)

    for start in starts:
        start = int(np.clip(start + ctx.rng.uniform(-0.5, 0.5) * ctx.sr / p.density[start], 0, ctx.n - 1))
        factor = 2 ** ((p.pitch + ctx.rng.uniform(-1, 1) * p.pitch_spread) / 12)
        if source is not None:
            place = np.clip(p.place[start] + ctx.rng.uniform(-1, 1) * p.scatter, 0, 1) * max(0, len(source) - size * factor - 1)
            piece = read_at(source, place + np.arange(size) * factor)
        elif p.wave == "noise":
            piece = colored_noise(ctx.rng, size, 0)
        else:
            turn = np.arange(size) * p.freq[start] * factor / ctx.sr
            piece = np.sin(2 * np.pi * turn) if p.wave == "sine" else 2 * (turn % 1) - 1
        count = min(size, ctx.n - start)
        result[:, start:start + count] += panned(piece * window, ctx.rng.uniform(-1, 1) * p.spread)[:, :count]
    return result


@synth(
    "preset", "building block", "Uses a ready-made building block, see 'sounddesigner list presets'.",
    words("name", "", "name of the building block"),
    table("knobs", {}, "values for the knobs of the building block"),
)
def preset(ctx, p):
    from ..core.render import render_parts
    return render_parts(presets.load_preset(p.name, p.knobs), ctx)


@synth(
    "group", "building block", "Several layers treated as one, so they share envelope, repeat and effects.",
    items("layers", [], "list of layers, written like the layers of a sound"),
)
def group(ctx, p):
    from ..core.render import render_parts
    return render_parts({"layers": p.layers}, ctx)
