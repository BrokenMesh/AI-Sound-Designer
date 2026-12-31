from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..core.config import SUFFIX, load_sound
from ..core.params import SoundError, suggest
from ..core.settings import read_json, write_json

BOARD_KEYS = ("title", "description", "message", "decisions")
DECISION_KEYS = ("id", "title", "group", "context", "message", "image", "images", "pick", "variants")
EDIT = re.compile(r"-edit\d+$")


@dataclass
class Decision:
    id: str
    title: str
    group: str
    context: str
    message: str
    pick: int
    images: list[Path]
    variants: list[str]


@dataclass
class Board:
    path: Path
    title: str
    description: str
    message: str
    decisions: list[Decision] = field(default_factory=list)

    @property
    def folder(self) -> Path:
        return self.path.parent

    @property
    def feedback_path(self) -> Path:
        name = self.path.name.removesuffix(".yaml").removesuffix(".yml")
        return self.folder / f"{name}.feedback.json"

    def variant_path(self, variant: str) -> Path:
        if not any(variant in decision.variants for decision in self.decisions):
            raise SoundError(f"not on this board: {variant}")
        return self.folder / variant

    def feedback(self) -> dict:
        return read_json(self.feedback_path, {"note": "", "decisions": {}, "seen": [], "finished": None})

    def save_feedback(self, feedback: dict) -> None:
        write_json(self.feedback_path, feedback)


def base_name(path: Path) -> str:
    return EDIT.sub("", path.name.removesuffix(SUFFIX))


def edit_order(path: Path) -> tuple[str, int]:
    edit = EDIT.search(path.name.removesuffix(SUFFIX))
    return base_name(path), int(edit[0].removeprefix("-edit")) if edit else 0


def find_variants(folder: Path, listed, label: str) -> list[str]:
    patterns = [listed] if isinstance(listed, str) else listed
    if not isinstance(patterns, list) or not patterns:
        raise SoundError(f"{label}: 'variants' needs file names or a pattern like laugh/*{SUFFIX}")

    found: list[Path] = []
    for pattern in patterns:
        matches = sorted(folder.glob(str(pattern)), key=edit_order) if any(sign in str(pattern) for sign in "*?[") else [folder / str(pattern)]
        if not matches:
            raise SoundError(f"{label}: nothing matches {pattern}")
        for path in matches:
            if not path.is_file():
                raise SoundError(f"{label}: file not found: {path}")
            edits = sorted(path.parent.glob(f"{base_name(path)}-edit*{SUFFIX}"), key=edit_order)
            found += [path, *edits]

    return list(dict.fromkeys(path.resolve().relative_to(folder.resolve()).as_posix() for path in found))


def load_board(path: Path | str) -> Board:
    path = Path(path).resolve()
    if not path.is_file():
        raise SoundError(f"board not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise SoundError(f"{path.name}: not valid YAML: {error}") from None
    if not isinstance(data, dict) or not isinstance(data.get("decisions"), list) or not data["decisions"]:
        raise SoundError(f"{path.name}: a board needs 'decisions:' with at least one entry")

    problems = [f"{path.name}: unknown setting '{key}'.{suggest(key, BOARD_KEYS)}" for key in data if key not in BOARD_KEYS]
    board = Board(path, str(data.get("title") or path.stem), str(data.get("description") or ""), str(data.get("message") or ""))
    taken = set()
    for index, raw in enumerate(data["decisions"]):
        label = f"decisions[{index}]"
        if not isinstance(raw, dict) or not raw.get("id"):
            problems.append(f"{label}: needs an 'id'")
            continue
        label += f" '{raw['id']}'"
        problems += [f"{label}: unknown setting '{key}'.{suggest(key, DECISION_KEYS)}" for key in raw if key not in DECISION_KEYS]
        if raw["id"] in taken:
            problems.append(f"{label}: this id is used twice")
        taken.add(raw["id"])

        images = [path.parent / str(image) for image in ([raw["image"]] if raw.get("image") else []) + list(raw.get("images") or [])]
        problems += [f"{label}: image not found: {image}" for image in images if not image.is_file()]
        try:
            variants = find_variants(path.parent, raw.get("variants"), label)
        except (SoundError, ValueError) as error:
            problems.append(str(error))
            continue
        board.decisions.append(Decision(
            str(raw["id"]), str(raw.get("title") or raw["id"]), str(raw.get("group") or ""), str(raw.get("context") or ""), str(raw.get("message") or ""),
            int(raw.get("pick") or 1), images, variants))

    if problems:
        raise SoundError(problems)
    return board


def flatten(node, path: str = "") -> dict[str, object]:
    if isinstance(node, dict):
        parts = {}
        for key, value in node.items():
            parts.update(flatten(value, f"{path}.{key}" if path else str(key)))
        return parts
    if isinstance(node, list) and any(isinstance(item, dict) for item in node):
        parts = {}
        for index, item in enumerate(node):
            label = item.get("name") if isinstance(item, dict) and isinstance(item.get("name"), str) else None
            label = label or (f"{index} {item['type']}" if isinstance(item, dict) and "type" in item else index)
            parts.update(flatten(item, f"{path}[{label}]"))
        return parts
    return {path: node}


def differences(before: dict, after: dict) -> list[str]:
    skip = ("name", "description", "based_on", "edited_from")
    old, new = (flatten({key: value for key, value in sound.items() if key not in skip}) for sound in (before, after))
    lines = [f"{key}: {old[key]} -> {new[key]}" for key in old if key in new and old[key] != new[key]]
    lines += [f"{key}: {old[key]} -> removed" for key in old if key not in new]
    return lines + [f"{key}: added {new[key]}" for key in new if key not in old]


def describe_variant(board: Board, variant: str, entry: dict, chosen: bool) -> list[str]:
    try:
        sound = load_sound(board.folder / variant)
    except SoundError as error:
        return [f"- {variant}: {error}"]

    marks = ["CHOSEN"] if chosen else []
    marks += {1: ["liked"], -1: ["disliked"]}.get(entry.get("rating"), [])
    note = str(entry.get("note") or "").strip()
    edited = sound.get("edited_from")
    if not marks and not note and not edited:
        return []

    lines = [f"- {variant} \"{sound.get('name') or ''}\"" + (f" [{', '.join(marks)}]" if marks else "")]
    if note:
        lines.append(f"  note: {note}")
    if edited:
        lines.append(f"  edited by the user, based on {edited}")
        original = board.folder / Path(variant).parent / str(edited)
        if original.is_file():
            lines += [f"    {line}" for line in differences(load_sound(original), sound)[:40]]
    return lines


def feedback_report(board: Board) -> str:
    feedback = board.feedback()
    lines = [f"# Feedback: {board.title}", f"finished: {feedback.get('finished') or 'not yet, this is an intermediate state'}"]
    if str(feedback.get("note") or "").strip():
        lines += ["", f"General note: {feedback['note'].strip()}"]

    for decision in board.decisions:
        answer = feedback["decisions"].get(decision.id, {})
        chosen = [variant for variant in answer.get("chosen", []) if variant in decision.variants]
        state = f"chosen: {', '.join(chosen)}" if chosen else "nothing chosen"
        lines += ["", f"## {decision.title} ({decision.id})", state + (", WANTS NEW VARIANTS" if answer.get("more") else "")]
        if str(answer.get("note") or "").strip():
            lines.append(f"note: {answer['note'].strip()}")
        lines.append("numbers on screen: " + ", ".join(f"{index} {Path(variant).name.removesuffix(SUFFIX)}" for index, variant in enumerate(decision.variants, 1)))
        for variant in decision.variants:
            lines += describe_variant(board, variant, answer.get("variants", {}).get(variant, {}), variant in chosen)
    return "\n".join(lines)
