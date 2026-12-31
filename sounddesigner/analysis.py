from __future__ import annotations

import numpy as np

from .core.audio import find_takes
from .core.dsp import filtered, follower, spectra, summits, to_db
from .core.loudness import loudness

BANDS = (("sub", 20, 60), ("bass", 60, 200), ("low mid", 200, 600), ("mid", 600, 2000), ("presence", 2000, 6000), ("air", 6000, 20000))
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_name(freq: float) -> str:
    key = int(round(69 + 12 * np.log2(freq / 440)))
    return f"{NOTE_NAMES[key % 12]}{key // 12 - 1}"


def pitch_track(mono: np.ndarray, sr: int, low: float = 45, high: float = 2400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size, hop = int(sr * 0.05), int(sr * 0.01)
    padded = np.pad(mono, (size // 2, size))
    count = max(1, len(mono) // hop)
    frames = np.stack([padded[k * hop:k * hop + size] for k in range(count)])
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))

    spectrum = np.fft.rfft(frames * np.hanning(size), 2 * size, axis=1)
    similar = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :size // 2]
    window = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(size), 2 * size)) ** 2)[:size // 2]
    similar = similar / (similar[:, :1] + 1e-12) / (window / window[0])

    first, last = int(sr / high), min(int(sr / low), size // 2 - 2)
    pitches, sure = np.zeros(count), np.zeros(count)
    for index in range(count):
        row = similar[index]
        peaks = np.flatnonzero((row[first:last] > row[first - 1:last - 1]) & (row[first:last] >= row[first + 1:last + 1])) + first
        if not len(peaks):
            continue
        best = peaks[np.argmax(row[peaks] > 0.88 * row[peaks].max())]
        a, b, c = row[best - 1:best + 2]
        pitches[index] = sr / (best + 0.5 * (a - c) / (a - 2 * b + c - 1e-12))
        sure[index] = b
    quiet = energy < energy.max() * 0.02
    sure[quiet] = 0
    return np.arange(count) * hop / sr, pitches, np.clip(sure, 0, 1)


def resonances(mono: np.ndarray, sr: int, limit: int = 8) -> list[tuple[float, float, float]]:
    start = int(np.argmax(np.abs(mono)))
    part = mono[start:start + int(sr * 1.5)]
    if len(part) < 1024:
        part = np.pad(part, (0, 1024 - len(part)))
    size = max(16384, len(part))
    spectrum = to_db(np.abs(np.fft.rfft(part * np.exp(-3 * np.arange(len(part)) / len(part)), size)))
    freqs = np.fft.rfftfreq(size, 1 / sr)
    usable = (freqs > 40) & (freqs < 16000)
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(spectrum, 100, mode="edge"), 201)[::8], axis=1).repeat(8)[:len(spectrum)]
    floor = np.where(usable, np.maximum(smooth + 9, spectrum[usable].max() - 45), 999)
    peaks = summits(spectrum, floor, max(2, int(25 / (sr / size))))
    peaks = sorted(peaks, key=lambda peak: -spectrum[peak])[:limit]

    found = []
    for peak in sorted(peaks):
        freq = float(freqs[peak])
        width = max(30.0, freq * 0.05)
        level = to_db(follower(np.abs(filtered(part, "bandpass", freq, sr, q=freq / (2 * width), stages=2)), 0.001, 0.01, sr))
        top = int(np.argmax(level))
        below = np.flatnonzero(level[top:] < level[top] - 20)
        ring = (below[0] / sr if len(below) else len(part) / sr) * 3
        found.append((round(freq, 1), round(float(spectrum[peak] - spectrum[usable].max()), 1), round(float(ring), 3)))
    return found


def spectrum_facts(mono: np.ndarray, sr: int) -> dict:
    size = min(4096, max(256, len(mono)))
    size += size % 2
    freqs = np.fft.rfftfreq(size, 1 / sr)
    power = spectra(np.pad(mono, size // 2), size, size // 4) ** 2
    mean = power.mean(axis=1) + 1e-18
    usable = (freqs > 30) & (freqs < 18000)
    total = mean[usable].sum()
    share = {name: float(mean[(freqs >= low) & (freqs < high)].sum() / total) for name, low, high in BANDS}
    collected = np.cumsum(mean[usable]) / total

    edges = np.unique(np.searchsorted(freqs, np.geomspace(60, 16000, 28)))
    pieces = [power[a:b] + 1e-18 for a, b in zip(edges, edges[1:]) if b - a >= 5]
    energy = np.array([piece.sum(axis=0) for piece in pieces])
    flat = np.array([np.exp(np.mean(np.log(piece), axis=0)) / np.mean(piece, axis=0) for piece in pieces])
    return {
        "brightness": float(np.sum(freqs[usable] * np.sqrt(mean[usable])) / np.sum(np.sqrt(mean[usable]))),
        "rolloff": float(freqs[usable][np.searchsorted(collected, 0.85)]),
        "noisiness": float(np.clip(np.sum(flat * energy) / (power[usable].sum() + 1e-18) / 0.62, 0, 1)),
        "bands": share,
    }


def onsets(mono: np.ndarray, sr: int) -> list[float]:
    quick, slow = follower(np.abs(mono), 0.001, 0.03, sr), follower(np.abs(mono), 0.03, 0.08, sr)
    rise = np.clip(quick - slow * 1.25, 0, None)
    peaks = summits(rise, max(1e-4, 0.12 * quick.max()), int(0.05 * sr))
    return [round(float(peak / sr), 3) for peak in peaks]


def analyze(audio: np.ndarray, sr: int) -> dict:
    mono = audio.mean(axis=0)
    top = float(np.max(np.abs(audio)))
    if top < 1e-6:
        return {"silent": True, "seconds": audio.shape[1] / sr, "warnings": ["the sound is silent"], "words": ["silent"]}

    level = follower(np.max(np.abs(audio), axis=0), 0.0005, 0.02, sr)
    peak_at = int(np.argmax(level))
    head = np.flatnonzero(level > level.max() * 0.03)[0]
    rms = float(np.sqrt(np.mean(audio ** 2)))

    def falls(drop):
        below = np.flatnonzero(level[peak_at:] < level[peak_at] * 10 ** (-drop / 20))
        return float(below[0] / sr) if len(below) else None

    times, pitches, sure = pitch_track(mono, sr)
    tonal = sure > 0.8
    facts = {
        "silent": False, "seconds": audio.shape[1] / sr, "peak": float(to_db(top)), "rms": float(to_db(rms)), "loudness": loudness(audio, sr),
        "crest": float(to_db(top / rms)), "starts": float(head / sr), "attack": float((np.flatnonzero(level > level.max() * 0.7)[0] - head) / sr), "decay20": falls(20), "decay40": falls(40),
        **spectrum_facts(mono, sr),
        "tonal_share": float(np.mean(sure[sure > 0] > 0.8)) if np.any(sure > 0) else 0.0,
        "pitch": pitch_facts(times[tonal], pitches[tonal]) if tonal.sum() >= 3 and np.mean(sure[sure > 0] > 0.8) > 0.25 else None,
        "onsets": onsets(mono, sr), "resonances": resonances(mono, sr), "takes": [(round(a / sr, 3), round((b - a) / sr, 3)) for a, b in find_takes(audio, sr)],
        "width": stereo_width(audio),
    }
    if np.any(sure > 0):
        facts["noisiness"] *= 1 - float(np.mean(sure[sure > 0])) ** 2
    facts["warnings"] = warnings(audio, sr, facts)
    facts["words"] = in_words(facts)
    return facts


def pitch_facts(times: np.ndarray, pitches: np.ndarray) -> dict:
    points = np.linspace(0, len(times) - 1, min(9, len(times))).astype(int)
    return {
        "median": float(np.median(pitches)), "low": float(np.percentile(pitches, 5)), "high": float(np.percentile(pitches, 95)),
        "curve": [(round(float(times[k]), 3), round(float(np.median(pitches[max(0, k - 1):k + 2])), 1)) for k in points],
    }


def stereo_width(audio: np.ndarray) -> float:
    middle, side = (audio[0] + audio[1]) / 2, (audio[0] - audio[1]) / 2
    return float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(middle ** 2)) + 1e-9))


def warnings(audio: np.ndarray, sr: int, facts: dict) -> list[str]:
    found = []
    edge = max(2, int(0.0005 * sr))
    top = np.max(np.abs(audio))
    flat = np.mean(np.abs(audio) > top * 0.999)
    if flat > 0.004 and facts["crest"] < 9:
        found.append("many samples sit exactly at the peak, probably clipping")
    if facts["starts"] > 0.03:
        found.append(f"{facts['starts'] * 1000:.0f} ms before the sound is audible, feels late in a game")
    if np.max(np.abs(audio[:, 0])) > 0.05 * top:
        found.append("starts in the middle of a wave, may click")
    if np.max(np.abs(audio[:, -edge:])) > 0.05 * top:
        found.append("ends abruptly, may click unless it is a loop")
    if abs(audio.mean()) > 0.02:
        found.append("has a DC offset")
    if np.sqrt(np.mean((audio[0] + audio[1]) ** 2)) < 0.4 * np.sqrt(np.mean(audio[0] ** 2 + audio[1] ** 2)):
        found.append("left and right cancel each other in mono")
    if facts["bands"]["sub"] > 0.6:
        found.append("most energy is below 60 Hz, small speakers will not play it")
    if facts["bands"]["presence"] > 0.75 and facts["noisiness"] < 0.3:
        found.append("strong piercing range between 2 and 6 kHz, may hurt when repeated")
    return found


def in_words(facts: dict) -> list[str]:
    def grade(value, *steps):
        return next((word for limit, word in steps if value < limit), steps[-1][1])

    many = float("inf")
    result = [
        grade(facts["seconds"], (0.12, "very short"), (0.5, "short"), (2, "medium long"), (many, "long")),
        grade(facts["brightness"], (500, "dark"), (1500, "warm"), (3500, "neutral"), (6500, "bright"), (many, "very bright")),
        grade(facts["noisiness"], (0.06, "purely tonal"), (0.22, "mostly tonal"), (0.5, "mixed tone and noise"), (many, "noisy")),
        grade(facts["attack"], (0.006, "instant attack"), (0.03, "quick attack"), (0.12, "soft attack"), (many, "slow swell")),
        grade(facts["crest"], (8, "dense and constant"), (16, "balanced dynamics"), (many, "peaky")),
    ]
    count = len(facts["onsets"])
    if count > 1:
        result.append(f"{count} separate hits")
    if facts["pitch"]:
        curve = [value for _, value in facts["pitch"]["curve"]]
        move = 12 * np.log2(curve[-1] / curve[0])
        if abs(move) < 30:
            result.append("steady pitch" if abs(move) < 1.5 else f"pitch {'rises' if move > 0 else 'falls'} {abs(move):.0f} semitones")
    if facts["bands"]["sub"] + facts["bands"]["bass"] > 0.6:
        result.append("bass heavy")
    return result


def report(name: str, facts: dict) -> str:
    if facts["silent"]:
        return f"{name}\n  WARNING: the sound is silent"

    def ms(value):
        return "never" if value is None else f"{value * 1000:.0f} ms"

    lines = [
        name,
        f"  in words    {', '.join(facts['words'])}",
        f"  length      {facts['seconds']:.3f} s",
        f"  level       peak {facts['peak']:.1f} dB, rms {facts['rms']:.1f} dB, loudness {facts['loudness']:.1f} LUFS, crest {facts['crest']:.1f} dB",
        f"  envelope    audible after {ms(facts['starts'])}, attack {ms(facts['attack'])}, -20 dB after {ms(facts['decay20'])}, -40 dB after {ms(facts['decay40'])}",
        f"  tone        center {facts['brightness']:.0f} Hz, 85% below {facts['rolloff']:.0f} Hz, noisiness {facts['noisiness']:.2f} (0 tone, 1 noise)",
        "  bands       " + ", ".join(f"{band} {share * 100:.0f}%" for band, share in facts["bands"].items()),
        f"  stereo      width {facts['width']:.2f} (0 mono)",
    ]
    if facts["pitch"]:
        pitch = facts["pitch"]
        lines.append(f"  pitch       {pitch['median']:.0f} Hz ({note_name(pitch['median'])}), range {pitch['low']:.0f} to {pitch['high']:.0f} Hz, clear {facts['tonal_share'] * 100:.0f}% of the time")
        lines.append("  as points   [" + ", ".join(f"[{moment}, {value}]" for moment, value in pitch["curve"]) + "]")
    if len(facts["onsets"]) > 1:
        lines.append(f"  hits        {len(facts['onsets'])} at " + ", ".join(f"{moment:.2f}" for moment in facts["onsets"][:16]))
    if len(facts["takes"]) > 1:
        lines.append(f"  takes       {len(facts['takes'])} (start, length): " + ", ".join(f"{k + 1}: {a:.2f}, {b:.2f}" for k, (a, b) in enumerate(facts["takes"][:20])))
    if facts["resonances"]:
        lines.append("  as modes    [" + ", ".join(f"[{freq}, {level}, {ring}]" for freq, level, ring in facts["resonances"]) + "]")
    return "\n".join(lines + [f"  WARNING     {warning}" for warning in facts["warnings"]])


def fingerprint(audio: np.ndarray, sr: int) -> np.ndarray:
    mono = audio.mean(axis=0)
    edges = np.geomspace(60, 16000, 17)
    size = 2048
    power = spectra(np.pad(mono, size // 2), size, size // 2)
    freqs = np.fft.rfftfreq(size, 1 / sr)
    bands = np.stack([to_db(np.sqrt(np.mean(power[(freqs >= a) & (freqs < b)] ** 2, axis=0) + 1e-12)) for a, b in zip(edges, edges[1:])])
    bands = np.clip(bands - bands.max(), -60, 0)
    steps = max(1, int(3.0 * sr / (size // 2)))
    return np.pad(bands[:, :steps], ((0, 0), (0, max(0, steps - bands.shape[1]))), constant_values=-60)


def difference(first: np.ndarray, second: np.ndarray) -> float:
    active = (first > -50) | (second > -50)
    return float(np.mean(np.abs(first - second)[active])) if active.any() else 0.0


def comparison(names: list[str], sounds: list[tuple[np.ndarray, int]]) -> str:
    facts = [analyze(audio, sr) for audio, sr in sounds]
    prints = [fingerprint(audio, sr) for audio, sr in sounds]
    size = max(len(name) for name in names) + 2
    lines = [f"{'':{size}}{'length':>8}{'LUFS':>8}{'attack':>9}{'center':>9}{'noisy':>7}{'pitch':>9}{'hits':>6}  in words"]
    for name, fact in zip(names, facts):
        if fact["silent"]:
            lines.append(f"{name:{size}}silent")
            continue
        pitch = f"{fact['pitch']['median']:.0f} Hz" if fact["pitch"] else "-"
        lines.append(
            f"{name:{size}}{fact['seconds']:>6.2f} s{fact['loudness']:>8.1f}{fact['attack'] * 1000:>6.0f} ms{fact['brightness']:>6.0f} Hz{fact['noisiness']:>7.2f}{pitch:>9}{len(fact['onsets']):>6}  "
            + ", ".join(fact["words"]))

    pairs = sorted((difference(prints[a], prints[b]), names[a], names[b]) for a in range(len(names)) for b in range(a + 1, len(names)))
    if pairs:
        lines += ["", "difference in dB per band and moment, below 5 most people hear nearly the same sound", "  most alike:"]
        lines += [f"    {value:5.1f}  {a}  |  {b}" for value, a, b in pairs[:5]]
        lines += [f"  average {np.mean([pair[0] for pair in pairs]):.1f}, largest {pairs[-1][0]:.1f}  {pairs[-1][1]}  |  {pairs[-1][2]}"]
    lines += [f"WARNING {name}: {warning}" for name, fact in zip(names, facts) for warning in fact["warnings"]]
    return "\n".join(lines)
