from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable

import numpy as np

from .params import Param, SoundError, automation, check_value, plain_value, suggest

SYNTHS: dict[str, "Unit"] = {}
EFFECTS: dict[str, "Unit"] = {}


@dataclass
class Unit:
    name: str
    group: str
    text: str
    params: tuple[Param, ...]
    run: Callable
    length: Callable | None = None
    by_name: dict[str, Param] = field(init=False)

    def __post_init__(self):
        self.by_name = {param.name: param for param in self.params}

    def describe(self) -> dict:
        return {"name": self.name, "group": self.group, "text": self.text, "params": [param.describe() for param in self.params]}


class Context:
    def __init__(self, sr: int, n: int, rng: np.random.Generator, folder, depth: int = 0):
        self.sr = sr
        self.n = max(1, int(n))
        self.rng = rng
        self.folder = folder
        self.depth = depth

    @property
    def seconds(self) -> float:
        return self.n / self.sr

    @property
    def time(self) -> np.ndarray:
        return np.arange(self.n) / self.sr

    def resized(self, n: int) -> "Context":
        return Context(self.sr, n, self.rng, self.folder, self.depth)


def synth(name: str, group: str, text: str, *params: Param, length: Callable | None = None):
    def register(run):
        SYNTHS[name] = Unit(name, group, text, params, run, length)
        return run
    return register


def effect(name: str, group: str, text: str, *params: Param):
    def register(run):
        EFFECTS[name] = Unit(name, group, text, params, run)
        return run
    return register


def find_unit(units: dict[str, Unit], raw, path: str, what: str) -> Unit:
    if not isinstance(raw, dict) or "type" not in raw:
        raise SoundError(f"{path}: needs a 'type'")
    if raw["type"] not in units:
        raise SoundError(f"{path}: unknown {what} '{raw['type']}'.{suggest(raw['type'], units)}")
    return units[raw["type"]]


def check_params(params: dict[str, Param], raw: dict, path: str, extra: tuple = ()) -> list[str]:
    problems = []
    for key, value in raw.items():
        if key in extra:
            continue
        if key not in params:
            problems.append(f"{path}: unknown setting '{key}'.{suggest(key, params)}")
            continue
        if value is None:
            continue
        try:
            check_value(params[key], value)
        except ValueError as error:
            problems.append(f"{path}.{key}: {error}")
    return problems


def raw_value(param: Param, raw: dict):
    value = raw.get(param.name)
    return param.default if value is None else value


def fixed_values(params, raw: dict, rng: np.random.Generator) -> SimpleNamespace:
    return SimpleNamespace(**{param.name: plain_value(param, raw_value(param, raw), rng) for param in params if not param.movable})


def moving_values(values: SimpleNamespace, params, raw: dict, ctx: Context) -> SimpleNamespace:
    for param in params:
        if param.movable:
            setattr(values, param.name, automation(param, raw_value(param, raw), ctx.n, ctx.sr, ctx.rng))
    return values


def all_values(params, raw: dict, ctx: Context) -> SimpleNamespace:
    return moving_values(fixed_values(params, raw, ctx.rng), params, raw, ctx)
