from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml

from .params import SoundError, suggest

FOLDER = Path(__file__).parent.parent / "presets"


@lru_cache(maxsize=1)
def all_presets() -> dict[str, dict]:
    found = {}
    for path in sorted(FOLDER.glob("*.yaml")):
        for name, sound in yaml.safe_load(path.read_text(encoding="utf-8")).items():
            found[name] = {**sound, "group": path.stem}
    return found


def find_preset(name: str) -> dict:
    known = all_presets()
    if name not in known:
        raise SoundError(f"unknown building block '{name}'.{suggest(name, known)}")
    return known[name]


def load_preset(name: str, knobs: dict | None = None) -> dict:
    from .config import with_knobs

    sound = {key: deepcopy(value) for key, value in find_preset(name).items() if key != "group"}
    merged = sound.get("knobs") or {}
    for knob, value in (knobs or {}).items():
        merged[knob] = {**merged[knob], "value": value}
    return with_knobs({**sound, "knobs": merged})


def check_preset(source: dict, path: str) -> list[str]:
    from .config import check_effects, check_layers

    try:
        sound = find_preset(source.get("name"))
    except SoundError as error:
        return [f"{path}: {problem}" for problem in error.problems]

    known = sound.get("knobs") or {}
    knobs = source.get("knobs") or {}
    wrong = [f"{path}.knobs: '{source['name']}' has no knob '{knob}'.{suggest(knob, known)}" for knob in knobs if knob not in known]
    for knob, value in knobs.items():
        limits = known.get(knob, {})
        if isinstance(value, (int, float)) and "low" in limits and not limits["low"] <= value <= limits["high"]:
            wrong.append(f"{path}.knobs.{knob}: {value} is outside {limits['low']} to {limits['high']}")
    if wrong:
        return wrong

    try:
        ready = load_preset(source["name"], knobs)
    except (ValueError, SoundError) as error:
        return [f"{path}: {error}"]
    return [f"{path} {problem}" for problem in check_layers(ready.get("layers"), source["name"]) + check_effects(ready.get("effects"), source["name"])]
