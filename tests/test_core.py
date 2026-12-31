import numpy as np
import pytest
import soundfile

from sounddesigner.analysis import analyze, difference, fingerprint
from sounddesigner.core.config import SUFFIX, load_sound, parse_text, save_sound, to_text
from sounddesigner.core.dsp import filtered, resampled
from sounddesigner.core.params import SoundError, evaluate
from sounddesigner.core.render import render
from sounddesigner.library import add_folder, extract, scan_folder, search
from sounddesigner.variation import vary

SR = 48000


def tone(freq=440, seconds=0.5, **layer):
    return {"layers": [{"source": {"type": "osc", "freq": freq}, "length": seconds, **layer}]}


def test_filter_matches_direct_calculation():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(2000)
    freq = np.linspace(200, 4000, 2000)
    from sounddesigner.core.dsp import biquad
    rows = biquad("lowpass", freq, 2.0, 0, SR)
    expected = np.zeros(2000)
    for n in range(2000):
        b0, b1, b2, _, a1, a2 = rows[n]
        expected[n] = b0 * noise[n]
        if n > 0:
            expected[n] += b1 * noise[n - 1] - a1 * expected[n - 1]
        if n > 1:
            expected[n] += b2 * noise[n - 2] - a2 * expected[n - 2]
    assert np.allclose(filtered(noise, "lowpass", freq, SR, q=2.0), expected)


def test_lowpass_removes_highs():
    time = np.arange(SR) / SR
    low, high = np.sin(2 * np.pi * 200 * time), np.sin(2 * np.pi * 8000 * time)
    assert np.std(filtered(low, "lowpass", 1000, SR)) > 0.65
    assert np.std(filtered(high, "lowpass", 1000, SR)) < 0.02


def test_resampling_keeps_pitch():
    time = np.arange(44100) / 44100
    result = resampled(np.sin(2 * np.pi * 1000 * time), 160, 147)
    assert len(result) == 48000
    assert np.argmax(np.abs(np.fft.rfft(result))) == pytest.approx(1000, abs=1)


@pytest.mark.parametrize("freq", [110, "A4", 1200])
def test_analysis_finds_pitch(freq):
    result = render(tone(freq))
    assert analyze(result.audio, result.sr)["pitch"]["median"] == pytest.approx(440 if freq == "A4" else freq, rel=0.01)


def test_analysis_separates_noise_and_tone():
    noise, sine = render({"layers": [{"source": {"type": "noise"}, "length": 0.5}]}), render(tone())
    assert analyze(noise.audio, SR)["noisiness"] > 0.6 > 0.1 > analyze(sine.audio, SR)["noisiness"]


def test_analysis_counts_hits():
    sound = {"layers": [{"source": {"type": "modal"}, "repeat": {"count": 4, "interval": 0.3}}]}
    assert len(analyze(render(sound).audio, SR)["onsets"]) == 4


def test_equal_sounds_have_no_difference():
    first, second = render(tone(300)).audio, render(tone(2000)).audio
    assert difference(fingerprint(first, SR), fingerprint(first, SR)) == 0
    assert difference(fingerprint(first, SR), fingerprint(second, SR)) > 8


def test_automation_moves_pitch():
    result = render(tone({"from": 200, "to": 800}, 1.0))
    curve = analyze(result.audio, result.sr)["pitch"]["curve"]
    assert curve[0][1] < 260 and curve[-1][1] > 650


def test_duration_loop_and_loudness():
    sound = {**tone(seconds=3), "duration": 1.5, "loop": 0.3, "normalize": {"loudness": -20}}
    result = render(sound)
    assert result.seconds == pytest.approx(1.5, abs=0.001)
    assert analyze(result.audio, SR)["loudness"] == pytest.approx(-20, abs=0.6)
    assert abs(result.audio[0, 0] - result.audio[0, -1]) < 0.1


def test_seed_changes_noise_only_when_asked():
    sound = {"layers": [{"source": {"type": "noise"}, "length": 0.2}]}
    assert np.array_equal(render(sound).audio, render(sound).audio)
    assert not np.array_equal(render(sound, seed=1).audio, render(sound, seed=2).audio)


def test_mute_and_solo():
    layers = [{"name": "a", "source": {"type": "osc", "freq": 300}, "length": 0.4}, {"name": "b", "source": {"type": "osc", "freq": 900}, "length": 0.4}]
    solo = render({"layers": [layers[0], {**layers[1], "solo": True}]})
    muted = render({"layers": [{**layers[0], "mute": True}, layers[1]]})
    assert analyze(solo.audio, SR)["pitch"]["median"] == pytest.approx(900, rel=0.02)
    assert analyze(muted.audio, SR)["pitch"]["median"] == pytest.approx(900, rel=0.02)


@pytest.mark.parametrize("sound, expected", [
    ({"layers": []}, "at least one layer"),
    ({"layers": [{"source": {"type": "ocs"}}]}, "Did you mean 'osc'"),
    ({"layers": [{"source": {"type": "osc", "frq": 3}}]}, "Did you mean 'freq'"),
    ({"layers": [{"source": {"type": "osc", "freq": 90000}}]}, "outside 5 to 20000Hz"),
    ({"layers": [{"source": {"type": "osc"}, "effects": [{"type": "reverb", "space": "moon"}]}]}, "unknown value 'moon'"),
    ({"layers": [{"source": {"type": "preset", "name": "laugh", "knobs": {"pich": 3}}}]}, "Did you mean 'pitch'"),
    ({"layers": [{"source": {"type": "osc", "freq": "=pitch*2"}}]}, "unknown knob 'pitch'"),
    ({"layers": [{"source": {"type": "osc", "wave": {"from": 1, "to": 2}}}]}, "unknown value"),
])
def test_mistakes_are_explained(sound, expected):
    with pytest.raises(SoundError, match=expected.replace("(", r"\(")):
        render(sound)


def test_expressions():
    assert evaluate("lerp(10, 20, x) + 1", {"x": 0.5}) == 16
    assert evaluate("'a' if x > 1 else 'b'", {"x": 2}) == "a"
    for bad in ("__import__('os')", "x.real", "[1][0]", "2**999", "open('a')"):
        with pytest.raises(ValueError):
            evaluate(bad, {"x": 1})


def test_knobs_reach_the_sound():
    sound = {"knobs": {"height": {"value": 600, "low": 100, "high": 2000}}, "layers": [{"source": {"type": "osc", "freq": "=height"}, "length": 0.4}]}
    assert analyze(render(sound).audio, SR)["pitch"]["median"] == pytest.approx(600, rel=0.01)


def test_text_round_trip(tmp_path):
    sound = {"name": "Tür zu", "layers": [{"source": {"type": "osc", "freq": {"from": 1e-05 + 200, "to": 400}}, "gain": -3.5}]}
    assert parse_text(to_text(sound))["name"] == "Tür zu"
    save_sound(tmp_path / f"a{SUFFIX}", sound)
    assert np.array_equal(render(load_sound(tmp_path / f"a{SUFFIX}")).audio, render(parse_text(to_text(sound))).audio)


def test_variation_stays_valid_and_differs():
    sound = {"layers": [
        {"source": {"type": "preset", "name": "step_wood"}},
        {"source": {"type": "modal", "freq": {"from": 300, "to": 500}}, "effects": [{"type": "lowpass", "freq": 3000}], "env": {"decay": 0.3}},
    ]}
    results = [render(vary(sound, 1.0, seed)).audio for seed in range(12)]
    assert len({audio.tobytes() for audio in results}) == 12
    assert np.array_equal(render(vary(sound, 1.0, 3)).audio, results[3])


def test_external_sounds(tmp_path):
    folder = tmp_path / "pack"
    folder.mkdir()
    time = np.arange(44100) / 44100
    takes = np.concatenate([np.sin(2 * np.pi * freq * time[:8820]) * np.linspace(1, 0, 8820) if freq else np.zeros(13230) for freq in (500, 0, 1000)])
    soundfile.write(folder / "door knock.wav", takes, 44100)
    add_folder(folder, scan_folder(folder))

    name, facts = search("knock door")[0]
    assert name == "lib:pack/door knock.wav" and facts["seconds"] == pytest.approx(0.7)
    assert extract(name) == folder / "door knock.wav"
    second = render({"layers": [{"source": {"type": "sample", "file": name, "take": 2}}]})
    assert analyze(second.audio, SR)["pitch"]["median"] == pytest.approx(1000, rel=0.02)
    spaced = render({"layers": [{"source": {"type": "noise"}, "length": 0.1}], "effects": [{"type": "convolve", "file": name}]})
    assert spaced.seconds > 0.5 and np.all(np.isfinite(spaced.audio))
    with pytest.raises(SoundError, match="only 2 takes"):
        render({"layers": [{"source": {"type": "sample", "file": name, "take": 9}}]})
