from __future__ import annotations

import ast
import difflib
import math
import operator
import re
from dataclasses import dataclass

import numpy as np

NOTE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")
NOTE_STEPS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
CURVES = ("linear", "exp", "smooth", "fast", "slow", "step")
LFO_SHAPES = ("sine", "triangle", "square", "saw", "random")
AUTOMATION_KEYS = ("value", "from", "to", "time", "delay", "curve", "points", "random", "lfo", "wobble")


class SoundError(Exception):
    def __init__(self, problems):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("\n".join(self.problems))


@dataclass(frozen=True)
class Param:
    name: str
    default: object
    low: float | None = None
    high: float | None = None
    unit: str = ""
    text: str = ""
    kind: str = "number"
    choices: tuple = ()
    movable: bool = False

    def describe(self) -> dict:
        return {
            "name": self.name, "default": self.default, "low": self.low, "high": self.high, "unit": self.unit,
            "text": self.text, "kind": self.kind, "choices": list(self.choices), "movable": self.movable,
        }


def number(name, default, low, high, unit="", text=""):
    return Param(name, default, low, high, unit, text)


def moving(name, default, low, high, unit="", text=""):
    return Param(name, default, low, high, unit, text, movable=True)


def whole(name, default, low, high, unit="", text=""):
    return Param(name, default, low, high, unit, text, kind="whole")


def flag(name, default, text=""):
    return Param(name, default, text=text, kind="flag")


def choice(name, default, choices, text=""):
    return Param(name, default, text=text, kind="choice", choices=tuple(choices))


def words(name, default, text=""):
    return Param(name, default, text=text, kind="text")


def items(name, default, text=""):
    return Param(name, default, text=text, kind="list")


def table(name, default, text=""):
    return Param(name, default, text=text, kind="map")


def suggest(name, known) -> str:
    match = difflib.get_close_matches(str(name), [str(k) for k in known], n=1, cutoff=0.5)
    return f" Did you mean '{match[0]}'?" if match else f" Known: {', '.join(str(k) for k in known)}."


def to_number(value, unit="") -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"expected a number, got {value!r}")

    if isinstance(value, str):
        note = NOTE.match(value.strip())
        if note and unit == "Hz":
            step = NOTE_STEPS[note[1].lower()] + {"#": 1, "b": -1, "": 0}[note[2]]
            return 440.0 * 2 ** ((step + 12 * (int(note[3]) + 1) - 69) / 12)

    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"expected a number, got {value!r}") from None

    if not math.isfinite(result):
        raise ValueError("number must be finite")
    return result


def ranged(param: Param, value) -> float:
    result = to_number(value, param.unit)
    if (param.low is not None and result < param.low) or (param.high is not None and result > param.high):
        raise ValueError(f"{result:g}{param.unit} is outside {param.low:g} to {param.high:g}{param.unit}")
    return result


def check_value(param: Param, value) -> None:
    if param.kind in ("number", "whole"):
        if isinstance(value, dict):
            check_automation(param, value)
        else:
            ranged(param, value)
    elif param.kind == "flag" and not isinstance(value, bool):
        raise ValueError(f"expected true or false, got {value!r}")
    elif param.kind == "choice" and value not in param.choices:
        raise ValueError(f"unknown value {value!r}.{suggest(value, param.choices)}")
    elif param.kind == "list" and not isinstance(value, (list, tuple)):
        raise ValueError(f"expected a list, got {value!r}")
    elif param.kind == "map" and not isinstance(value, dict):
        raise ValueError(f"expected key: value pairs, got {value!r}")
    elif param.kind == "text" and (isinstance(value, bool) or not isinstance(value, (str, int, float))):
        raise ValueError(f"expected text, got {value!r}")


def check_automation(param: Param, value: dict) -> None:
    for key in value:
        if key not in AUTOMATION_KEYS:
            raise ValueError(f"unknown automation key '{key}'.{suggest(key, AUTOMATION_KEYS)}")

    if not param.movable and set(value) != {"random"}:
        raise ValueError("this value cannot move over time, use a plain number or {random: [low, high]}")
    if ("from" in value) != ("to" in value):
        raise ValueError("'from' and 'to' belong together")
    if value.get("curve", "linear") not in CURVES:
        raise ValueError(f"unknown curve {value['curve']!r}.{suggest(value['curve'], CURVES)}")

    for key in ("value", "from", "to"):
        if key in value:
            ranged(param, value[key])
    for key in ("time", "delay"):
        if key in value and to_number(value[key]) < 0:
            raise ValueError(f"'{key}' must not be negative")
    if "random" in value:
        if not isinstance(value["random"], (list, tuple)) or len(value["random"]) != 2:
            raise ValueError("'random' needs [low, high]")
        for edge in value["random"]:
            ranged(param, edge)
    if "points" in value:
        check_points(param, value["points"])

    for key, allowed in (("lfo", ("shape", "rate", "depth", "delay", "phase")), ("wobble", ("rate", "depth"))):
        part = value.get(key)
        if part is None:
            continue
        if not isinstance(part, dict) or "rate" not in part or "depth" not in part:
            raise ValueError(f"'{key}' needs at least rate and depth")
        for name in part:
            if name not in allowed:
                raise ValueError(f"unknown {key} key '{name}'.{suggest(name, allowed)}")
        if to_number(part["rate"]) <= 0:
            raise ValueError(f"{key} rate must be above 0")
        to_number(part["depth"])
        if part.get("shape", "sine") not in LFO_SHAPES:
            raise ValueError(f"unknown lfo shape {part['shape']!r}.{suggest(part['shape'], LFO_SHAPES)}")


def check_points(param: Param, points) -> None:
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError("'points' needs a list like [[0, 200], [0.3, 900]]")

    last = -1.0
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("every point needs [time, value]")
        moment = to_number(point[0])
        if moment <= last:
            raise ValueError("point times must rise")
        last = moment
        ranged(param, point[1])


def shape_curve(position: np.ndarray, start: float, end: float, curve: str) -> np.ndarray:
    if curve == "exp" and start > 0 and end > 0:
        return start * (end / start) ** position

    bent = {
        "linear": lambda u: u,
        "exp": lambda u: (np.exp(4 * u) - 1) / (math.exp(4) - 1),
        "smooth": lambda u: u * u * (3 - 2 * u),
        "fast": lambda u: 1 - (1 - u) ** 3,
        "slow": lambda u: u ** 3,
        "step": lambda u: np.floor(u),
    }[curve](position)
    return start + (end - start) * bent


def follow_points(time: np.ndarray, points: list[tuple[float, float]], curve: str) -> np.ndarray:
    result = np.full(len(time), points[-1][1], dtype=float)
    result[time < points[0][0]] = points[0][1]

    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        inside = (time >= t0) & (time < t1)
        result[inside] = shape_curve((time[inside] - t0) / (t1 - t0), v0, v1, curve)
    return result


def wander(rng: np.random.Generator, n: int, sr: int, rate: float) -> np.ndarray:
    knots = max(4, int(n / sr * rate) + 4)
    values = rng.uniform(-1, 1, knots)
    position = np.arange(n) * rate / sr
    index = np.minimum(position.astype(int), knots - 2)
    u = np.clip(position - index, 0, 1)
    u = u * u * (3 - 2 * u)
    return values[index] * (1 - u) + values[index + 1] * u


def lfo_wave(shape: str, phase: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    turn = phase % 1.0
    if shape == "sine":
        return np.sin(2 * np.pi * phase)
    if shape == "triangle":
        return 1 - 4 * np.abs(((turn + 0.25) % 1.0) - 0.5)
    if shape == "square":
        return np.where(turn < 0.5, 1.0, -1.0)
    if shape == "saw":
        return 2 * turn - 1
    steps = np.floor(phase).astype(int)
    return rng.uniform(-1, 1, steps.max() + 1)[steps]


def pick_random(param: Param, edges, rng) -> float:
    low, high = sorted(to_number(edge, param.unit) for edge in edges)
    if param.unit == "Hz" and low > 0:
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return float(rng.uniform(low, high))


def automation(param: Param, value, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    if not isinstance(value, dict):
        return np.full(n, to_number(value, param.unit))

    time = np.arange(n) / sr
    curve = value.get("curve", "exp" if param.unit == "Hz" else "linear")

    if "points" in value:
        base = follow_points(time, [(to_number(t), to_number(v, param.unit)) for t, v in value["points"]], curve)
    elif "from" in value:
        delay = to_number(value.get("delay", 0))
        length = to_number(value["time"]) if "time" in value else n / sr - delay
        ends = [(delay, to_number(value["from"], param.unit)), (delay + max(length, 1e-4), to_number(value["to"], param.unit))]
        base = follow_points(time, ends, curve)
    elif "random" in value:
        base = np.full(n, pick_random(param, value["random"], rng))
    else:
        base = np.full(n, to_number(value.get("value", param.default), param.unit))

    shift = np.zeros(n)
    if value.get("lfo"):
        lfo = value["lfo"]
        moment = np.maximum(time - to_number(lfo.get("delay", 0)), 0)
        wave = lfo_wave(lfo.get("shape", "sine"), moment * to_number(lfo["rate"]) + to_number(lfo.get("phase", 0)), rng)
        shift += to_number(lfo["depth"]) * wave * (time >= to_number(lfo.get("delay", 0)))
    if value.get("wobble"):
        shift += to_number(value["wobble"]["depth"]) * wander(rng, n, sr, to_number(value["wobble"]["rate"]))

    moved = base * 2 ** (shift / 12) if param.unit == "Hz" else base + shift
    return np.clip(moved, param.low, param.high)


def plain_value(param: Param, value, rng: np.random.Generator):
    if param.kind in ("number", "whole"):
        result = pick_random(param, value["random"], rng) if isinstance(value, dict) else to_number(value, param.unit)
        return int(round(result)) if param.kind == "whole" else result
    return str(value) if param.kind == "text" else value


OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
    ast.Lt: operator.lt, ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}
FUNCTIONS = {
    "min": min, "max": max, "abs": abs, "round": round, "sqrt": math.sqrt, "exp": math.exp, "log": math.log,
    "lerp": lambda a, b, t: a + (b - a) * t,
    "glide": lambda a, b, t: a * (b / a) ** t,
    "semitones": lambda s: 2 ** (s / 12),
}


def evaluate(expression: str, names: dict):
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"unknown knob '{node.id}'.{suggest(node.id, names)}")
            return names[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, power = walk(node.left), walk(node.right)
            if abs(power) > 64:
                raise ValueError("exponent is too large")
            return base ** power
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in OPERATORS:
            return OPERATORS[type(node.ops[0])](walk(node.left), walk(node.comparators[0]))
        if isinstance(node, ast.IfExp):
            return walk(node.body) if walk(node.test) else walk(node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            return FUNCTIONS[node.func.id](*[walk(argument) for argument in node.args])
        raise ValueError("only numbers, knobs, + - * / %, comparisons and " + ", ".join(FUNCTIONS) + " are allowed")

    try:
        return walk(ast.parse(expression.strip(), mode="eval"))
    except (SyntaxError, TypeError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(f"cannot calculate '={expression}': {error}") from None
