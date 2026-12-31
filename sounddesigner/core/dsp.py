from __future__ import annotations

import numpy as np

BLOCK = 32


def db(value):
    return 10 ** (np.asarray(value) / 20)


def to_db(value):
    return 20 * np.log10(np.maximum(np.asarray(value, dtype=float), 1e-9))


def stereo(audio: np.ndarray) -> np.ndarray:
    return np.stack([audio, audio]) if audio.ndim == 1 else audio


def peak_normalized(audio: np.ndarray, level: float = 1.0) -> np.ndarray:
    top = np.max(np.abs(audio)) if audio.size else 0
    return audio * (level / top) if top > 1e-9 else audio


def pan_gains(pan):
    angle = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    return np.cos(angle) * np.sqrt(2), np.sin(angle) * np.sqrt(2)


def panned(audio: np.ndarray, pan) -> np.ndarray:
    left, right = pan_gains(pan)
    both = stereo(audio)
    return np.stack([both[0] * left, both[1] * right])


def phase_of(freq: np.ndarray, sr: int, offset: float = 0.0) -> np.ndarray:
    step = freq / sr
    return np.cumsum(step) - step[0] + offset


def step_smoothing(turn: np.ndarray, step: np.ndarray) -> np.ndarray:
    result = np.zeros_like(turn)
    low = turn < step
    t = turn[low] / step[low]
    result[low] = 2 * t - t * t - 1
    high = turn > 1 - step
    t = (turn[high] - 1) / step[high]
    result[high] = t * t + 2 * t + 1
    return result


def wave(shape: str, phase: np.ndarray, step: np.ndarray, width=0.5) -> np.ndarray:
    if shape == "sine":
        return np.sin(2 * np.pi * phase)

    turn = phase % 1.0
    if shape == "triangle":
        return 1 - 4 * np.abs(((turn + 0.25) % 1.0) - 0.5)
    if shape == "saw":
        return 2 * turn - 1 - step_smoothing(turn, step)

    naive = np.where(turn < width, 1.0, -1.0)
    return naive + step_smoothing(turn, step) - step_smoothing((turn + 1 - width) % 1.0, step)


def colored_noise(rng: np.random.Generator, n: int, slope: float) -> np.ndarray:
    white = rng.standard_normal(n)
    if slope == 0 or n < 8:
        return white / 3

    spectrum = np.fft.rfft(white)
    scale = np.arange(len(spectrum), dtype=float)
    scale[0] = 1
    shaped = np.fft.irfft(spectrum * np.maximum(scale, max(1.0, n / 3000)) ** (-slope / 2), n)
    return shaped / (3 * np.std(shaped) + 1e-12)


def biquad(kind: str, freq, q, gain, sr: int) -> np.ndarray:
    freq, q, gain = np.broadcast_arrays(np.asarray(freq, float), np.asarray(q, float), np.asarray(gain, float))
    w = 2 * np.pi * np.clip(freq, 5, sr * 0.49) / sr
    cos, alpha, a = np.cos(w), np.sin(w) / (2 * np.maximum(q, 0.05)), 10 ** (gain / 40)
    one = np.ones_like(w)

    if kind == "lowpass":
        parts = ((1 - cos) / 2, 1 - cos, (1 - cos) / 2, 1 + alpha, -2 * cos, 1 - alpha)
    elif kind == "highpass":
        parts = ((1 + cos) / 2, -(1 + cos), (1 + cos) / 2, 1 + alpha, -2 * cos, 1 - alpha)
    elif kind == "bandpass":
        parts = (alpha, 0 * one, -alpha, 1 + alpha, -2 * cos, 1 - alpha)
    elif kind == "notch":
        parts = (one, -2 * cos, one, 1 + alpha, -2 * cos, 1 - alpha)
    elif kind == "allpass":
        parts = (1 - alpha, -2 * cos, 1 + alpha, 1 + alpha, -2 * cos, 1 - alpha)
    elif kind == "bell":
        parts = (1 + alpha * a, -2 * cos, 1 - alpha * a, 1 + alpha / a, -2 * cos, 1 - alpha / a)
    else:
        root, sign = 2 * np.sqrt(a) * alpha, 1 if kind == "lowshelf" else -1
        parts = (
            a * ((a + 1) - sign * (a - 1) * cos + root), sign * 2 * a * ((a - 1) - sign * (a + 1) * cos), a * ((a + 1) - sign * (a - 1) * cos - root),
            (a + 1) + sign * (a - 1) * cos + root, -sign * 2 * ((a - 1) + sign * (a + 1) * cos), (a + 1) + sign * (a - 1) * cos - root,
        )

    return np.stack(parts, axis=-1) / parts[3][..., None]


def is_still(values) -> bool:
    values = np.asarray(values)
    return values.ndim == 0 or bool(np.ptp(values) < 1e-9 * (1 + abs(float(values[0]))))


def filtered(audio: np.ndarray, kind: str, freq, sr: int, q=0.707, gain=0.0, stages: int = 1) -> np.ndarray:
    from scipy.linalg.blas import dtbsv

    single = audio.ndim == 1
    result = np.array(audio[None] if single else audio, dtype=float)
    n = result.shape[1]
    if n < 3:
        return result[0] if single else result

    still = all(is_still(part) for part in (freq, q, gain))
    shape = (1,) if still else (n,)
    rows = biquad(kind, *[np.broadcast_to(np.ravel(part)[:1] if still else np.asarray(part, float), shape) for part in (freq, q, gain)], sr)
    b0, b1, b2, _, a1, a2 = (np.broadcast_to(rows[:, column], (n,)) for column in range(6))

    band = np.zeros((3, n), order="F")
    band[0], band[1, :-1], band[2, :-2] = 1, a1[1:], a2[2:]
    for _ in range(stages):
        for channel in range(result.shape[0]):
            dry = result[channel]
            mixed = b0 * dry
            mixed[1:] += b1[1:] * dry[:-1]
            mixed[2:] += b2[2:] * dry[:-2]
            result[channel] = dtbsv(2, band, mixed, lower=1, diag=1)
    return result[0] if single else result


def good_size(n: int) -> int:
    best = 1 << int(np.ceil(np.log2(max(n, 1))))
    for three in (3, 9, 27, 5, 15, 45):
        candidate = three << max(0, int(np.ceil(np.log2(max(n / three, 1)))))
        best = min(best, candidate) if candidate >= n else best
    return best


def fft_convolved(audio: np.ndarray, response: np.ndarray) -> np.ndarray:
    n = audio.shape[-1] + response.shape[-1] - 1
    size = good_size(n)
    return np.fft.irfft(np.fft.rfft(audio, size, axis=-1) * np.fft.rfft(response, size, axis=-1), size, axis=-1)[..., :n]


def resampled(audio: np.ndarray, up: int, down: int) -> np.ndarray:
    if up == down:
        return audio
    n = audio.shape[-1]
    margin = down * 64
    size = (good_size(n + 2 * margin) + down - 1) // down * down
    target = size // down * up
    padded = np.pad(audio, [(0, 0)] * (audio.ndim - 1) + [(margin, size - n - margin)])
    spectrum = np.fft.rfft(padded, axis=-1)
    bins = min(spectrum.shape[-1], target // 2 + 1)
    edge = max(2, bins // 50)
    kept = spectrum[..., :bins].copy()
    kept[..., -edge:] *= np.cos(np.linspace(0, np.pi / 2, edge)) ** 2
    start = margin * up // down
    return np.fft.irfft(kept, target, axis=-1)[..., start:start + int(np.ceil(n * up / down))] * up / down


def without_highs(audio: np.ndarray, share: float) -> np.ndarray:
    n = audio.shape[-1]
    spectrum = np.fft.rfft(audio, good_size(n + 512), axis=-1)
    place = np.linspace(0, 1, spectrum.shape[-1])
    return np.fft.irfft(spectrum * np.clip((share - place) / (0.08 * share) + 1, 0, 1), good_size(n + 512), axis=-1)[..., :n]


def analytic(audio: np.ndarray) -> np.ndarray:
    size = good_size(audio.shape[-1] + 1024)
    size += size % 2
    spectrum = np.fft.fft(audio, size, axis=-1)
    spectrum[..., 1:size // 2] *= 2
    spectrum[..., size // 2 + 1:] = 0
    return np.fft.ifft(spectrum, axis=-1)[..., :audio.shape[-1]]


def spectra(mono: np.ndarray, size: int, hop: int) -> np.ndarray:
    mono = np.pad(mono, (0, max(0, size - len(mono))))
    frames = np.lib.stride_tricks.sliding_window_view(mono, size)[::hop]
    window = np.hanning(size + 1)[:-1]
    return np.abs(np.fft.rfft(frames * window, axis=1)).T / window.sum()


def blurred(values: np.ndarray, width: float) -> np.ndarray:
    reach = int(4 * width) + 1
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2)
    return np.convolve(np.pad(values, reach, mode="edge"), kernel / kernel.sum(), mode="valid")


def summits(values: np.ndarray, floor, distance: int) -> list[int]:
    tops = np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:]) & (values[1:-1] > np.broadcast_to(floor, values.shape)[1:-1])) + 1
    chosen = []
    for top in tops[np.argsort(-values[tops])]:
        if all(abs(top - other) >= distance for other in chosen):
            chosen.append(int(top))
    return sorted(chosen)


def follower(level: np.ndarray, attack: float, release: float, sr: int, block: int = BLOCK) -> np.ndarray:
    n = len(level)
    count = int(np.ceil(n / block))
    peaks = np.pad(level, (0, count * block - n)).reshape(count, block).max(axis=1)
    rise = 1 - np.exp(-block / (sr * max(attack, 1e-4)))
    fall = 1 - np.exp(-block / (sr * max(release, 1e-4)))

    tracked, current = np.empty(count), 0.0
    for index, value in enumerate(peaks):
        current += (value - current) * (rise if value > current else fall)
        tracked[index] = current
    return np.interp(np.arange(n), np.arange(count) * block + block / 2, tracked)


def read_at(audio: np.ndarray, position: np.ndarray) -> np.ndarray:
    padded = np.pad(audio, [(0, 0)] * (audio.ndim - 1) + [(2, 3)])
    position = np.clip(position, -1.5, audio.shape[-1] + 0.5) + 2
    index = np.floor(position).astype(int)
    u = position - index
    a, b, c, d = (padded[..., index + offset] for offset in (-1, 0, 1, 2))
    return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))


def varispeed(audio: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1) < 1e-6 or audio.shape[-1] < 4:
        return audio

    source = audio
    if factor > 1.05:
        source = without_highs(audio, min(0.98, 0.95 / factor))
    return read_at(source, np.arange(max(1, int(audio.shape[-1] / factor))) * factor)


def stretched(audio: np.ndarray, factor: float, size: int = 2048) -> np.ndarray:
    if abs(factor - 1) < 1e-4:
        return audio

    hop = size // 4
    window = np.hanning(size + 1)[:-1]
    data = np.pad(stereo(audio), ((0, 0), (size, size * 2)))
    target = int(audio.shape[-1] * factor)
    frames = int((target + 2 * size) / hop)
    bins = np.arange(size // 2 + 1)
    expected = 2 * np.pi * hop * bins / size

    result = np.zeros((2, frames * hop + size))
    weight = np.zeros(frames * hop + size)
    phase = None
    for frame in range(frames):
        start = int(frame * hop / factor)
        if start + size + hop > data.shape[1]:
            break
        now = np.fft.rfft(data[:, start:start + size] * window)
        ahead = np.fft.rfft(data[:, start + hop:start + hop + size] * window)
        phase = np.angle(now) if phase is None else phase
        block = np.fft.irfft(np.abs(now) * np.exp(1j * phase), size)
        drift = np.angle(ahead) - np.angle(now) - expected
        phase = phase + expected + drift - 2 * np.pi * np.round(drift / (2 * np.pi))
        result[:, frame * hop:frame * hop + size] += block * window
        weight[frame * hop:frame * hop + size] += window ** 2

    result /= np.maximum(weight, 1e-3)
    offset = int(size * factor)
    return result[:, offset:offset + target]


def pitch_shifted(audio: np.ndarray, semitones: float) -> np.ndarray:
    if abs(semitones) < 1e-3:
        return audio
    factor = 2 ** (semitones / 12)
    return varispeed(stretched(audio, factor), factor)[..., :audio.shape[-1]]


def convolved(audio: np.ndarray, response: np.ndarray) -> np.ndarray:
    return fft_convolved(stereo(audio), stereo(response))


def padded_sum(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    n = max(first.shape[-1], second.shape[-1])
    return np.pad(first, ((0, 0), (0, n - first.shape[-1]))) + np.pad(second, ((0, 0), (0, n - second.shape[-1])))


def faded(audio: np.ndarray, sr: int, fade_in: float = 0.0, fade_out: float = 0.0) -> np.ndarray:
    result = audio.copy()
    n = audio.shape[-1]
    head, tail = min(n, int(fade_in * sr)), min(n, int(fade_out * sr))
    if head > 1:
        result[..., :head] *= np.sin(np.linspace(0, np.pi / 2, head)) ** 2
    if tail > 1:
        result[..., -tail:] *= np.cos(np.linspace(0, np.pi / 2, tail)) ** 2
    return result
