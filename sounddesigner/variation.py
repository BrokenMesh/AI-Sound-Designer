from __future__ import annotations

from copy import deepcopy

import numpy as np

from .core.params import Param, to_number
from .core.presets import find_preset
from .core.registry import EFFECTS, SYNTHS

KEEP = ("take", "from", "to", "voices", "cylinders", "phrase", "stages", "copies", "times", "bits")


def moved_number(param: Param, value, amount: float, push: float):
    number = to_number(value, param.unit)
    if param.unit == "Hz":
        number *= 2 ** (push * amount)
    elif param.low == 0 and param.high == 1:
        number += push * amount * 0.5
    else:
        number *= 1 + push * amount * 0.7
    return round(float(np.clip(number, param.low, param.high)), 4)


def moved_value(param: Param, value, amount: float, rng):
    if param.kind not in ("number", "whole") or param.name in KEEP or (isinstance(value, str) and value.startswith("=")):
        return value

    push = rng.uniform(-1, 1)
    if not isinstance(value, dict):
        result = moved_number(param, value, amount, push)
        return int(round(result)) if param.kind == "whole" else result

    result = deepcopy(value)
    for key in ("value", "from", "to"):
        if key in result:
            result[key] = moved_number(param, result[key], amount, push)
    if "points" in result:
        result["points"] = [[moment, moved_number(param, level, amount, push)] for moment, level in result["points"]]
    return result


def moved_knobs(known: dict, knobs: dict, amount: float, rng) -> dict:
    result = dict(knobs)
    for name, knob in known.items():
        value = result.get(name, knob.get("value"))
        if "low" in knob and isinstance(value, (int, float)):
            span = knob["high"] - knob["low"]
            moved = float(np.clip(value + rng.uniform(-1, 1) * amount * span * 0.5, knob["low"], knob["high"]))
            result[name] = int(round(moved)) if isinstance(knob["value"], int) and span >= 3 else round(moved, 3)
    return result


def moved_layer(layer: dict, amount: float, rng) -> dict:
    result = deepcopy(layer)
    source = result["source"]
    if source["type"] == "preset":
        source["knobs"] = moved_knobs(find_preset(source["name"]).get("knobs") or {}, source.get("knobs") or {}, amount, rng)
    elif source["type"] == "group":
        source["layers"] = [moved_layer(inner, amount, rng) for inner in source["layers"]]
    else:
        params = SYNTHS[source["type"]].by_name
        result["source"] = {key: moved_value(params[key], value, amount, rng) if key in params else value for key, value in source.items()}

    result["effects"] = [
        {key: moved_value(EFFECTS[raw["type"]].by_name[key], value, amount * 0.6, rng) if key in EFFECTS[raw["type"]].by_name else value for key, value in raw.items()}
        for raw in result.get("effects") or []
    ]
    if not result["effects"]:
        del result["effects"]
    if len(str(result.get("gain", 0))) and isinstance(result.get("gain", 0), (int, float)):
        result["gain"] = round(float(np.clip(result.get("gain", 0) + rng.uniform(-1, 1) * amount * 5, -80, 24)), 2)
    return result


def vary(sound: dict, amount: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    result = deepcopy(sound)
    result["seed"] = int(rng.integers(1, 100000))
    if sound.get("knobs"):
        for name, value in moved_knobs(sound["knobs"], {}, amount, rng).items():
            result["knobs"][name] = {**sound["knobs"][name], "value": value}
        return result
    result["layers"] = [moved_layer(layer, amount, rng) for layer in sound["layers"]]
    return result
