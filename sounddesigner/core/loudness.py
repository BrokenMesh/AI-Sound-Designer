import numpy as np

from .dsp import filtered

SILENCE = -70.0


def loudness(audio: np.ndarray, sr: int) -> float:
    weighted = filtered(audio, "highshelf", 1681.97, sr, q=0.7072, gain=4.0)
    weighted = filtered(weighted, "highpass", 38.135, sr, q=0.5003)
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if weighted.shape[1] < block:
        weighted = np.pad(weighted, ((0, 0), (0, block - weighted.shape[1])))

    summed = np.concatenate([[0], np.cumsum(np.sum(weighted ** 2, axis=0))])
    starts = np.arange(0, weighted.shape[1] - block + 1, hop)
    power = (summed[starts + block] - summed[starts]) / block

    def level(value):
        return -0.691 + 10 * np.log10(np.maximum(value, 1e-12))

    kept = power[level(power) > SILENCE]
    if not len(kept):
        return SILENCE
    kept = kept[level(kept) > level(kept.mean()) - 10]
    return float(level(kept.mean()))
