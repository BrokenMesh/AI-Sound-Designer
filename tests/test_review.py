import http.client
import json

import pytest

from sounddesigner.core.config import SUFFIX, load_sound, save_sound
from sounddesigner.core.params import SoundError
from sounddesigner.review.board import feedback_report, load_board
from sounddesigner.review.server import Review, serve


@pytest.fixture
def board(tmp_path):
    (tmp_path / "jump").mkdir()
    for index in (1, 2):
        save_sound(tmp_path / "jump" / f"0{index}{SUFFIX}", {"name": f"Jump {index}", "layers": [{"name": "tone", "source": {"type": "osc", "freq": 300 * index}, "length": 0.1}]})
    (tmp_path / "hero.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
    path = tmp_path / "board.yaml"
    path.write_text("title: Hero\ndecisions:\n- {id: jump, title: Jump, image: hero.svg, variants: jump/*.sound.yaml}\n", encoding="utf-8")
    return path


@pytest.fixture
def call(board):
    review = Review(board)
    server = serve(review)
    port = server.server_address[1]

    def request(method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        connection.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json", **(headers or {})})
        reply = connection.getresponse()
        data = reply.read()
        connection.close()
        return reply.status, json.loads(data) if "json" in reply.getheader("Content-Type", "") else data

    request.review = review
    yield request
    server.shutdown()
    server.server_close()


def test_board_and_audio(call):
    status, data = call("GET", "/api/board")
    variants = data["decisions"][0]["variants"]
    assert status == 200 and [variant["name"] for variant in variants] == ["Jump 1", "Jump 2"]
    assert call("GET", f"/audio/{variants[0]['render']['key']}.wav")[1][:4] == b"RIFF"
    assert b"svg" in call("GET", "/image/0/0")[1]
    assert call("GET", "/")[0] == call("GET", "/app.js")[0] == call("GET", "/api/units")[0] == 200


def test_edit_is_saved_next_to_the_original_once(call, board):
    sound = call("GET", "/api/sound?id=jump/01.sound.yaml")[1]["sound"]
    sound["layers"][0]["source"]["freq"] = 777
    created = call("POST", "/api/save", {"id": "jump/01.sound.yaml", "sound": sound, "name": "Mine"})[1]
    assert created["id"] == "jump/01-edit1.sound.yaml" and created["editedFrom"] == "01.sound.yaml"
    assert load_board(board).decisions[0].variants == ["jump/01.sound.yaml", "jump/01-edit1.sound.yaml", "jump/02.sound.yaml"]
    assert load_sound(board.parent / "jump" / "01.sound.yaml")["layers"][0]["source"]["freq"] == 300


def test_feedback_reaches_the_report(call, board):
    sound = call("GET", "/api/sound?id=jump/02.sound.yaml")[1]["sound"]
    sound["layers"][0]["source"]["freq"] = 777
    call("POST", "/api/save", {"id": "jump/02.sound.yaml", "sound": sound, "name": "Mine"})
    answer = {"chosen": ["jump/02-edit1.sound.yaml"], "note": "kürzer", "more": False, "variants": {"jump/01.sound.yaml": {"note": "zu tief", "rating": -1}}}
    call("POST", "/api/finish", {"note": "weicher", "decisions": {"jump": answer}})

    assert call.review.finished.is_set()
    report = feedback_report(load_board(board))
    for part in ("weicher", "chosen: jump/02-edit1", "kürzer", "zu tief", "disliked", "layers[tone].source.freq: 600 -> 777", "3 02-edit1"):
        assert part in report


def test_new_variants_are_marked_in_the_next_round(call, board):
    call("POST", "/api/finish", {"note": "", "decisions": {}})
    save_sound(board.parent / "jump" / f"03{SUFFIX}", {"layers": [{"source": {"type": "osc"}, "length": 0.1}]})
    facts = Review(board).board_facts()["decisions"][0]["variants"]
    assert [variant["fresh"] for variant in facts] == [False, False, True]


def test_broken_variant_is_shown_not_fatal(call, board):
    (board.parent / "jump" / f"04{SUFFIX}").write_text("layers: [{source: {type: nope}}]", encoding="utf-8")
    broken = call("GET", "/api/board")[1]["decisions"][0]["variants"][-1]
    assert "unknown synth 'nope'" in broken["render"]["problems"][0]


@pytest.mark.parametrize("method, path, headers, expected", [
    ("GET", "/api/board", {"Host": "evil.example"}, 403),
    ("POST", "/api/feedback", {"Origin": "http://evil.example"}, 403),
    ("POST", "/api/feedback", {"Content-Type": "text/plain"}, 403),
    ("GET", "/../board.yaml", {}, 404),
    ("GET", "/image/0/7", {}, 404),
    ("GET", "/api/sound?id=../secret.sound.yaml", {}, 400),
])
def test_foreign_requests_are_refused(call, method, path, headers, expected):
    assert call(method, path, {} if method == "POST" else None, headers)[0] == expected


def test_board_mistakes(board):
    board.write_text("decisions:\n- {id: a, variants: none/*.sound.yaml}\n- {id: a, picture: x.png, variants: jump/01.sound.yaml}\n", encoding="utf-8")
    with pytest.raises(SoundError) as error:
        load_board(board)
    text = str(error.value)
    assert "nothing matches" in text and "used twice" in text and "unknown setting 'picture'" in text
