from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

from . import presets
from .params import SoundError, choice, evaluate, flag, items, moving, number, suggest, to_number, whole, words
from .registry import EFFECTS, SYNTHS, check_params, find_unit

SUFFIX = ".sound.yaml"

LAYER = (
    words("name", "", "short name of the layer"),
    number("start", 0, 0, 600, "s", "when the layer begins"),
    number("length", 0, 0, 600, "s", "how long it plays, 0 uses the natural length"),
    moving("gain", 0, -80, 24, "dB", "volume"),
    moving("pan", 0, -1, 1, "", "left to right"),
    number("pitch", 0, -48, 48, "st", "transposes everything, like tape speed"),
    flag("mute", False, "leave the layer out"),
    flag("solo", False, "play only this layer"),
)
ENVELOPE = (
    number("attack", 0.002, 0, 60, "s", "time to full volume"),
    number("hold", 0, 0, 60, "s", "stays at full volume"),
    number("decay", 0.3, 0, 60, "s", "falls to sustain"),
    number("sustain", 0, 0, 1, "", "level that is held"),
    number("release", 0, 0, 60, "s", "fades out at the end"),
    choice("shape", "natural", ("natural", "linear", "sharp"), "form of the falling parts"),
    items("points", [], "free curve instead: [[seconds, level], ...]"),
)
REPEAT = (
    whole("count", 2, 1, 200, "", "how often"),
    number("interval", 0.2, 0.001, 60, "s", "time between the starts"),
    number("speedup", 1, 0.3, 3, "", "every gap is multiplied by this, 0.8 gets faster like a bouncing ball"),
    number("jitter", 0, 0, 1, "", "irregular timing"),
    items("times", [], "exact start times instead of count and interval"),
    items("pitches", [], "semitones per repeat, a melody: [0, 4, 7, 12]"),
    number("pitch_step", 0, -24, 24, "st", "added with every repeat"),
    number("pitch_jitter", 0, 0, 24, "st", "random pitch per repeat"),
    number("gain_step", 0, -24, 24, "dB", "added with every repeat"),
    number("gain_jitter", 0, 0, 40, "dB", "random volume per repeat"),
)
SOUND = (
    words("name", "", "title of the sound"),
    words("description", "", "what it should sound like and why"),
    words("based_on", "", "file this sound was developed from"),
    words("edited_from", "", "set by the browser editor"),
    number("duration", 0, 0, 600, "s", "exact length, 0 ends when everything has faded"),
    number("loop", 0, 0, 30, "s", "blends the end into the start for this long, makes a seamless loop"),
    number("fade_out", 0.008, 0, 60, "s", "short fade at the very end"),
    whole("sample_rate", 48000, 8000, 96000, "Hz", "quality"),
    whole("seed", 1, 0, 2 ** 31 - 1, "", "another number gives another random take"),
)
SOUND_EXTRA = ("knobs", "layers", "effects", "normalize", "tags")
LAYER_EXTRA = ("source", "env", "effects", "repeat")


def as_dict(params) -> dict:
    return {param.name: param for param in params}


class SoundDumper(yaml.SafeDumper):
    pass


def short_float(dumper, value):
    text = f"{value:.6g}"
    return dumper.represent_scalar("tag:yaml.org,2002:float", text if any(c in text for c in ".en") else text + ".0")


SoundDumper.add_representer(float, short_float)


def to_text(sound: dict) -> str:
    return yaml.dump(sound, Dumper=SoundDumper, sort_keys=False, allow_unicode=True, default_flow_style=None, width=150)


def parse_text(text: str, label: str = "text") -> dict:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise SoundError(f"{label}: not valid YAML: {error}") from None
    if not isinstance(data, dict):
        raise SoundError(f"{label}: a sound starts with 'layers:'")
    return data


def load_sound(path: Path | str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise SoundError(f"sound file not found: {path}")
    return parse_text(path.read_text(encoding="utf-8-sig"), path.name)


def save_sound(path: Path, sound: dict) -> None:
    path.write_text(to_text(sound), encoding="utf-8")


def knob_values(sound: dict) -> dict:
    values = {}
    for name, knob in (sound.get("knobs") or {}).items():
        values[name] = knob.get("value") if isinstance(knob, dict) and "value" in knob and ("low" in knob or "text" in knob or len(knob) == 1) else knob
    return values


def fill_in(node, names: dict):
    if isinstance(node, str) and node.startswith("="):
        return deepcopy(names[node[1:].strip()]) if node[1:].strip() in names else evaluate(node[1:], names)
    if isinstance(node, dict):
        return {key: fill_in(value, names) for key, value in node.items()}
    if isinstance(node, list):
        return [fill_in(value, names) for value in node]
    return node


def with_knobs(sound: dict) -> dict:
    names = knob_values(sound)
    return {key: value if key in ("knobs", "name", "description") else fill_in(value, names) for key, value in sound.items()}


def check_knobs(sound: dict) -> list[str]:
    knobs = sound.get("knobs")
    if knobs is None:
        return []
    if not isinstance(knobs, dict):
        return ["knobs: write them as name: {value: 0.5, low: 0, high: 1, text: what it does}"]

    problems = []
    for name, knob in knobs.items():
        if not str(name).isidentifier():
            problems.append(f"knobs.{name}: use only letters, digits and _")
        elif isinstance(knob, dict) and "value" in knob and isinstance(knob["value"], (int, float)):
            for key, sign in (("low", 1), ("high", -1)):
                try:
                    if key in knob and sign * (to_number(knob["value"]) - to_number(knob[key])) < 0:
                        problems.append(f"knobs.{name}: value {knob['value']} is outside {knob.get('low')} to {knob.get('high')}")
                except ValueError as error:
                    problems.append(f"knobs.{name}.{key}: {error}")
    return problems


def check_effects(effects, path: str) -> list[str]:
    if effects is None:
        return []
    if not isinstance(effects, list):
        return [f"{path}: needs a list of effects"]

    problems = []
    for index, raw in enumerate(effects):
        place = f"{path}[{index}]"
        try:
            unit = find_unit(EFFECTS, raw, place, "effect")
        except SoundError as error:
            problems += error.problems
            continue
        problems += check_params(unit.by_name, raw, f"{place} {unit.name}", ("type", "skip"))
    return problems


def check_layers(layers, path: str) -> list[str]:
    if not isinstance(layers, list) or not layers:
        return [f"{path}: needs at least one layer"]

    problems = []
    for index, layer in enumerate(layers):
        place = f"{path}[{index}]"
        if not isinstance(layer, dict):
            problems.append(f"{place}: a layer needs 'source: {{type: ...}}'")
            continue
        if layer.get("name"):
            place += f" '{layer['name']}'"

        problems += check_params(as_dict(LAYER), layer, place, LAYER_EXTRA)
        for key, params in (("env", ENVELOPE), ("repeat", REPEAT)):
            part = layer.get(key)
            if part is not None and not isinstance(part, dict):
                problems.append(f"{place}.{key}: needs key: value pairs")
            elif part:
                problems += check_params(as_dict(params), part, f"{place}.{key}")
        problems += check_effects(layer.get("effects"), f"{place}.effects")

        try:
            unit = find_unit(SYNTHS, layer.get("source"), f"{place}.source", "synth")
        except SoundError as error:
            problems += error.problems
            continue
        source = layer["source"]
        problems += check_params(unit.by_name, source, f"{place}.source {unit.name}", ("type",))
        if unit.name == "group":
            problems += check_layers(source.get("layers"), f"{place}.source.layers")
        if unit.name == "preset":
            problems += presets.check_preset(source, f"{place}.source")
    return problems


def check_sound(sound: dict, folder=None) -> list[str]:
    if not isinstance(sound, dict):
        return ["a sound starts with 'layers:'"]

    problems = check_knobs(sound)
    if problems:
        return problems
    try:
        ready = with_knobs(sound)
    except ValueError as error:
        return [str(error)]

    problems += check_params(as_dict(SOUND), ready, "sound", SOUND_EXTRA)
    problems += check_layers(ready.get("layers"), "layers")
    problems += check_effects(ready.get("effects"), "effects")

    target = ready.get("normalize")
    if target is not None and (not isinstance(target, dict) or not target or set(target) - {"peak", "loudness"}):
        problems.append("normalize: use {peak: -1} or {loudness: -18}")
    return problems
