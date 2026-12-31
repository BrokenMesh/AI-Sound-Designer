import numpy as np
import pytest

from sounddesigner.core.presets import all_presets
from sounddesigner.core.registry import EFFECTS, SYNTHS
from sounddesigner.core.render import render

NEED_FILES = ("sample", "preset", "group")
BASE = [{"source": {"type": "osc", "wave": "saw"}, "env": {"decay": 0.4}}, {"source": {"type": "noise"}, "env": {"decay": 0.3}}]


def check(sound):
    audio = render(sound).audio
    assert np.all(np.isfinite(audio))
    assert 0.5 < np.max(np.abs(audio)) <= 1.0
    return audio


@pytest.mark.parametrize("name", [name for name in SYNTHS if name not in NEED_FILES])
def test_synth(name):
    sound = {"layers": [{"source": {"type": name}, "length": 0.6}]}
    assert np.array_equal(check(sound), check(sound))


@pytest.mark.parametrize("name", [name for name in EFFECTS if name != "convolve"])
def test_effect(name):
    check({"layers": BASE, "effects": [{"type": name}]})


@pytest.mark.parametrize("name", list(all_presets()))
@pytest.mark.parametrize("edge", ["value", "low", "high"])
def test_preset(name, edge):
    knobs = {knob: part[edge] for knob, part in (all_presets()[name].get("knobs") or {}).items() if edge in part and "low" in part}
    if edge != "value" and not knobs:
        pytest.skip("no knobs")
    check({"layers": [{"source": {"type": "preset", "name": name, "knobs": knobs}}]})
