from __future__ import annotations

import json
import mimetypes
import re
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .. import library
from ..core import config
from ..core.params import SoundError
from ..core.presets import all_presets, load_preset
from ..core.registry import EFFECTS, SYNTHS
from ..core.settings import cache_folder
from .board import Board, base_name, load_board
from .renders import forget_old_renders, rendered_or_problems

WEB = Path(__file__).parent / "web"
MAX_BODY = 8_000_000


class Review:
    def __init__(self, path: Path):
        self.board: Board = load_board(path)
        self.finished = threading.Event()
        self.lock = threading.Lock()
        self.seen_before = set(self.board.feedback().get("seen", []))
        self.first_round = not self.seen_before

    def reload(self) -> None:
        self.board = load_board(self.board.path)

    def warm_up(self) -> int:
        variants = [variant for decision in self.board.decisions for variant in decision.variants]
        with ThreadPoolExecutor(4) as pool:
            return sum("problems" in facts["render"] for facts in pool.map(self.variant_facts, variants))

    def variant_facts(self, variant: str) -> dict:
        path = self.board.folder / variant
        try:
            sound = config.load_sound(path)
        except SoundError as error:
            return {"id": variant, "name": path.name, "description": "", "render": {"problems": error.problems}}
        return {
            "id": variant, "name": str(sound.get("name") or path.name.removesuffix(config.SUFFIX)), "description": str(sound.get("description") or ""),
            "basedOn": str(sound.get("based_on") or ""), "editedFrom": str(sound.get("edited_from") or ""),
            "fresh": not self.first_round and variant not in self.seen_before, "render": rendered_or_problems(sound, path.parent),
        }

    def board_facts(self) -> dict:
        self.reload()
        variants = [variant for decision in self.board.decisions for variant in decision.variants]
        with ThreadPoolExecutor(4) as pool:
            facts = dict(zip(variants, pool.map(self.variant_facts, variants)))
        return {
            "title": self.board.title, "description": self.board.description, "message": self.board.message, "feedback": self.board.feedback(),
            "decisions": [{
                "id": decision.id, "title": decision.title, "group": decision.group, "context": decision.context, "message": decision.message, "pick": decision.pick,
                "images": [f"/image/{index}/{place}" for place in range(len(decision.images))], "variants": [facts[variant] for variant in decision.variants],
            } for index, decision in enumerate(self.board.decisions)],
        }

    def store(self, feedback: dict, finish: bool = False) -> dict:
        with self.lock:
            clean = {"note": str(feedback.get("note") or ""), "decisions": feedback.get("decisions") or {}, "seen": sorted(self.seen_before), "finished": None}
            if finish:
                clean["seen"] = sorted({variant for decision in self.board.decisions for variant in decision.variants})
                clean["finished"] = datetime.now().isoformat(timespec="seconds")
            self.board.save_feedback(clean)
        return {"ok": True}

    def save_edit(self, variant: str, sound: dict, name: str) -> dict:
        source = self.board.variant_path(variant)
        problems = config.check_sound(sound, source.parent)
        if problems:
            raise SoundError(problems)

        with self.lock:
            number = 1
            while (target := source.parent / f"{base_name(source)}-edit{number}{config.SUFFIX}").exists():
                number += 1
            ordered = {"name": name, "description": sound.get("description") or "", "edited_from": source.name}
            config.save_sound(target, {**ordered, **{key: value for key, value in sound.items() if key not in ("name", "description", "edited_from", "based_on")}})
        self.reload()
        return self.variant_facts(target.resolve().relative_to(self.board.folder.resolve()).as_posix())


def unit_facts() -> dict:
    return {
        "synths": [unit.describe() for unit in SYNTHS.values()], "effects": [unit.describe() for unit in EFFECTS.values()],
        "presets": [{"name": name, "group": sound["group"], "text": sound.get("description", ""), "knobs": sound.get("knobs") or {}} for name, sound in all_presets().items()],
        "layer": [param.describe() for param in config.LAYER], "env": [param.describe() for param in config.ENVELOPE],
        "repeat": [param.describe() for param in config.REPEAT], "sound": [param.describe() for param in config.SOUND],
    }


def unpacked(layer: dict) -> dict:
    source = layer["source"]
    sound = load_preset(source["name"], source.get("knobs"))
    effects = (sound.get("effects") or []) + (layer.get("effects") or [])
    result = {**layer, "name": layer.get("name") or source["name"], "source": {"type": "group", "layers": sound["layers"]}}
    return {**result, "effects": effects} if effects else result


def make_handler(review: Review):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *arguments):
            return

        def send(self, body: bytes, kind: str, status: int = 200, keep: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if keep else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, status: int = 200):
            self.send(json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"), "application/json; charset=utf-8", status)

        def allowed(self, posting: bool) -> bool:
            port = self.server.server_address[1]
            hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or (origin and origin not in [f"http://{host}" for host in hosts]):
                return False
            return not posting or self.headers.get("Content-Type", "").startswith("application/json")

        def answer(self, action):
            try:
                self.send_json(action())
            except SoundError as error:
                self.send_json({"problems": error.problems}, 400)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                self.send_json({"problems": [f"{type(error).__name__}: {error}"]}, 400)

        def do_GET(self):
            if not self.allowed(False):
                return self.send_json({"problems": ["not allowed"]}, 403)

            address = urlsplit(self.path)
            path, query = unquote(address.path), {key: values[0] for key, values in parse_qs(address.query).items()}
            if path == "/api/board":
                return self.answer(review.board_facts)
            if path == "/api/units":
                return self.answer(unit_facts)
            if path == "/api/sound":
                return self.answer(lambda: {"sound": config.load_sound(review.board.variant_path(query["id"]))})
            if path == "/api/library":
                return self.answer(lambda: [{"id": name, **sound} for name, sound in library.search(query.get("q", ""), limit=40)])

            audio = re.fullmatch(r"/audio/([0-9a-f]{40})\.wav", path)
            image = re.fullmatch(r"/image/(\d+)/(\d+)", path)
            target = None
            if audio:
                target = cache_folder("renders") / f"{audio[1]}.wav"
            elif image and int(image[1]) < len(review.board.decisions) and int(image[2]) < len(review.board.decisions[int(image[1])].images):
                target = review.board.decisions[int(image[1])].images[int(image[2])]
            elif path in ("/", "/app.js", "/editor.js", "/style.css"):
                target = WEB / ("index.html" if path == "/" else path[1:])
            if target is None or not target.is_file():
                return self.send_json({"problems": ["not found"]}, 404)
            kind = {".js": "text/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8", ".wav": "audio/wav"}.get(target.suffix)
            self.send(target.read_bytes(), kind or mimetypes.guess_type(target.name)[0] or "application/octet-stream", keep=bool(audio))

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if not self.allowed(True) or length > MAX_BODY:
                self.close_connection = True
                return self.send_json({"problems": ["not allowed"]}, 403)

            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self.send_json({"problems": ["not valid JSON"]}, 400)

            actions = {
                "/api/render": lambda: rendered_or_problems(data["sound"], review.board.variant_path(data["id"]).parent),
                "/api/text": lambda: {"text": config.to_text(data["sound"])},
                "/api/parse": lambda: {"sound": config.parse_text(data["text"])},
                "/api/unpack": lambda: {"layer": unpacked(data["layer"])},
                "/api/save": lambda: review.save_edit(data["id"], data["sound"], str(data["name"])),
                "/api/feedback": lambda: review.store(data),
                "/api/finish": lambda: review.store(data, finish=True),
            }
            if self.path not in actions:
                return self.send_json({"problems": ["not found"]}, 404)
            self.answer(actions[self.path])
            if self.path == "/api/finish":
                review.finished.set()

    return Handler


def serve(review: Review, port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(review))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run_review(path: Path, port: int = 0, show: bool = True) -> Board:
    forget_old_renders()
    review = Review(path)
    broken = review.warm_up()
    server = serve(review, port)
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    count = sum(len(decision.variants) for decision in review.board.decisions)
    print(f"{review.board.title}: {len(review.board.decisions)} decisions, {count} variants" + (f", {broken} BROKEN, run 'check'" if broken else ""), flush=True)
    print(f"open at {address}, waiting until the user presses 'Send to AI'", flush=True)
    if show:
        webbrowser.open(address)

    while not review.finished.wait(0.5):
        pass
    review.finished.wait(0.3)
    server.shutdown()
    review.reload()
    return review.board
