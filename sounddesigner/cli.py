from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core.params import SoundError
from .core.presets import all_presets
from .core.registry import EFFECTS, SYNTHS


def sound_files(names: list[str]) -> list[Path]:
    from .core.audio import FORMATS
    from .core.config import SUFFIX

    found = []
    for name in names:
        path = Path(name)
        if name.startswith("lib:"):
            found.append(name)
        elif path.is_dir():
            found += sorted(path.rglob(f"*{SUFFIX}"))
        elif any(sign in name for sign in "*?"):
            found += sorted(item for item in Path(path.anchor or ".").glob(str(path.relative_to(path.anchor))) if item.name.endswith((*FORMATS, ".yaml")))
        else:
            found.append(path)
    if not found:
        raise SoundError("no sound files found")
    return found


def hear(name, sr: int = 48000):
    from .core.audio import FORMATS, load_audio
    from .core.render import render_file

    if isinstance(name, str) or name.suffix.lower() in FORMATS:
        return load_audio(str(name), sr), sr
    try:
        result = render_file(name)
    except SoundError as error:
        raise SoundError([f"{name.name}: {problem}" for problem in error.problems]) from None
    return result.audio, result.sr


def short_name(name) -> str:
    return str(name).replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".sound.yaml")


def param_line(param) -> str:
    limits = "|".join(param.choices) if param.choices else f"{param.low:g}..{param.high:g} {param.unit}".strip() if param.low is not None else param.kind
    return f"  {param.name:13} {str(param.default):9} {limits:28} {'~ ' if param.movable else '  '}{param.text}"


def command_list(args):
    needle = args.search.lower()

    def show(title, rows):
        rows = [row for row in rows if needle in " ".join(row).lower()]
        groups = dict.fromkeys(row[1] for row in rows)
        if rows:
            print(f"{title} ({len(rows)})")
        for group in groups:
            print(f"  {group}")
            for name, _, text in (row for row in rows if row[1] == group):
                print(f"    {name:14} {text}")

    if args.what in ("all", "synths"):
        show("SYNTHS, use as source: {type: ...}", [(unit.name, unit.group, unit.text) for unit in SYNTHS.values()])
    if args.what in ("all", "effects"):
        show("EFFECTS, use in effects: [{type: ...}]", [(unit.name, unit.group, unit.text) for unit in EFFECTS.values()])
    if args.what in ("all", "presets"):
        show("PRESETS, use as source: {type: preset, name: ..., knobs: {...}}", [
            (name, sound["group"], f"{sound.get('description', '')}  [{', '.join(sound.get('knobs') or {})}]") for name, sound in all_presets().items()])


def command_describe(args):
    from .core import config

    tables = {"layer": config.LAYER, "env": config.ENVELOPE, "repeat": config.REPEAT, "sound": config.SOUND}
    for name in args.names:
        found = False
        for kind, units in (("synth", SYNTHS), ("effect", EFFECTS)):
            if name in units:
                found = True
                print(f"{name} ({kind}, {units[name].group}): {units[name].text}")
                print("\n".join(param_line(param) for param in units[name].params))
        if name in tables:
            found = True
            print(f"{name}:")
            print("\n".join(param_line(param) for param in tables[name]))
        if name in all_presets():
            found = True
            sound = {key: value for key, value in all_presets()[name].items() if key != "group"}
            print(f"{name} (preset, {all_presets()[name]['group']})")
            print(config.to_text(sound) if args.full else "\n".join(
                f"  {knob:10} {str(part['value']):8} {str(part.get('low', '')) + '..' + str(part.get('high', '')) if 'low' in part else 'text':14} {part.get('text', '')}"
                for knob, part in (sound.get("knobs") or {}).items()) or "  no knobs")
        if not found:
            from .core.params import suggest
            raise SoundError(f"nothing is called '{name}'.{suggest(name, [*SYNTHS, *EFFECTS, *all_presets(), *tables])}")
        print()
    print("~ means the value can move over time: {from, to, time, curve}, {points: [[s, v], ...]}, {value, lfo: {rate, depth}}, {value, wobble: {rate, depth}}")


def command_check(args):
    from .core.config import check_sound, load_sound

    broken = 0
    for path in sound_files(args.files):
        try:
            problems = check_sound(load_sound(path), path.parent)
        except SoundError as error:
            problems = error.problems
        broken += bool(problems)
        print(f"{'BROKEN' if problems else 'ok    '} {path}" + "".join(f"\n         {problem}" for problem in problems))
    if broken:
        sys.exit(1)


def command_render(args):
    from .core.audio import write_audio
    from .core.render import render_file

    files = sound_files(args.files)
    for path in files:
        for take in range(args.takes):
            result = render_file(path, None if args.takes == 1 else take + 1)
            ending = "" if args.takes == 1 else f"_{take + 1:02}"
            single = args.output and Path(args.output).suffix and len(files) == 1 and args.takes == 1
            target = Path(args.output) if single else Path(args.output or path.parent) / f"{short_name(path)}{ending}.{args.format}"
            write_audio(target, result.audio, result.sr, args.depth)
            print(f"{target}  {result.seconds:.2f} s")


def command_analyze(args):
    from .analysis import analyze, report

    files = sound_files(args.files)
    sounds = [hear(name) for name in files]
    print("\n\n".join(report(short_name(name), analyze(*sound)) for name, sound in zip(files, sounds)))
    if args.image:
        from .picture import draw_sheet
        print(f"\npicture: {draw_sheet(Path(args.image), [short_name(name) for name in files], sounds)}")


def command_compare(args):
    from .analysis import comparison

    files = sound_files(args.files)
    sounds = [hear(name) for name in files]
    names = [short_name(name) for name in files]
    print(comparison(names, sounds))
    if args.image:
        from .picture import draw_sheet
        print(f"\npicture: {draw_sheet(Path(args.image), names, sounds)}")


def command_vary(args):
    from .core.config import SUFFIX, load_sound, save_sound
    from .variation import vary

    source = Path(args.file)
    sound = load_sound(source)
    folder = Path(args.output or source.parent)
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        target = folder / f"{short_name(source)}-v{index + 1:02}{SUFFIX}"
        if target.exists() and not args.force:
            raise SoundError(f"{target} exists already, use --force to replace it")
        save_sound(target, {**vary(sound, args.amount, args.seed + index), "name": f"{sound.get('name') or short_name(source)} {index + 1}", "based_on": source.name})
        print(target)


def command_library(args):
    from . import library

    if args.action == "add":
        for name in args.words:
            folder = Path(name).resolve()
            if not folder.is_dir():
                raise SoundError(f"folder not found: {folder}")
            sounds = library.scan_folder(folder)
            for archive in library.archives(folder):
                print(f"reading {archive.name}", flush=True)
                sounds.update(library.scan_zip(archive))
            library.add_folder(folder, sounds)
            print(f"{len(sounds)} sounds from {folder}")
    elif args.action == "search":
        rows = library.search(" ".join(args.words), args.min, args.max, args.limit)
        for name, sound in rows:
            print(f"{sound['seconds']:7.2f} s  \"{name}\"")
        print(f"{len(rows)} shown. Use as source: {{type: sample, file: \"lib:...\"}}")
    else:
        index = library.load_index()
        print("\n".join(index["folders"]) or "no folders yet, use 'library add <folder>'")
        print(f"{len(index['sounds'])} sounds")


def command_review(args):
    from .review.board import feedback_report
    from .review.server import run_review

    print("\n" + feedback_report(run_review(Path(args.board), args.port, not args.no_open)))


def command_feedback(args):
    from .review.board import feedback_report, load_board
    print(feedback_report(load_board(args.board)))


def command_export(args):
    from .core.audio import write_audio
    from .core.render import render_file
    from .review.board import load_board

    board = load_board(args.board)
    answers = board.feedback()["decisions"]
    open_decisions = []
    for decision in board.decisions:
        chosen = [variant for variant in answers.get(decision.id, {}).get("chosen", []) if variant in decision.variants]
        if not chosen:
            open_decisions.append(decision.id)
        many = len(chosen) * args.takes > 1
        for index, (variant, take) in enumerate((variant, take) for variant in chosen for take in range(args.takes)):
            result = render_file(board.folder / variant, None if args.takes == 1 else take + 1)
            target = Path(args.to) / f"{decision.id}{f'_{index + 1:02}' if many else ''}.{args.format}"
            write_audio(target, result.audio, result.sr, args.depth)
            print(f"{target}  {result.seconds:.2f} s  from {variant}")
    if open_decisions:
        print(f"not decided yet: {', '.join(open_decisions)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sounddesigner", description="Design sounds as text files, analyze them and compare variants in the browser.")
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name, action, text):
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(action_function=action)
        return command

    def add_format(command):
        command.add_argument("--format", choices=("wav", "ogg", "flac"), default="wav")
        command.add_argument("--depth", type=int, choices=(16, 24), default=16, help="bits for wav and flac")
        command.add_argument("--takes", type=int, default=1, help="several random takes of the same sound, against repetition in games")

    command = add("list", command_list, "show synths, effects and presets")
    command.add_argument("what", nargs="?", choices=("all", "synths", "effects", "presets"), default="all")
    command.add_argument("--search", default="", help="show only entries with this word")

    command = add("describe", command_describe, "show all settings of a synth, effect or preset, or of: layer, env, repeat, sound")
    command.add_argument("names", nargs="+")
    command.add_argument("--full", action="store_true", help="print the whole text of a preset")

    command = add("check", command_check, "find mistakes in sound files")
    command.add_argument("files", nargs="+")

    command = add("render", command_render, "write audio files")
    command.add_argument("files", nargs="+")
    command.add_argument("-o", "--output", help="target file or folder")
    add_format(command)

    for name, action, text in (("analyze", command_analyze, "describe sounds in numbers and words"), ("compare", command_compare, "compare several sounds and find duplicates")):
        command = add(name, action, text)
        command.add_argument("files", nargs="+", help="sound files, audio files, folders or lib:...")
        command.add_argument("--image", help="also write a picture with waveform and spectrogram")

    command = add("vary", command_vary, "make random variants of a sound file")
    command.add_argument("file")
    command.add_argument("--count", type=int, default=5)
    command.add_argument("--amount", type=float, default=0.3, help="0.05 nearly the same, 0.3 clearly different, 1 wild")
    command.add_argument("--seed", type=int, default=1)
    command.add_argument("-o", "--output", help="target folder")
    command.add_argument("--force", action="store_true", help="replace existing files")

    command = add("library", command_library, "external sounds: add folders (zip files too), search")
    command.add_argument("action", choices=("add", "search", "info"))
    command.add_argument("words", nargs="*")
    command.add_argument("--min", type=float, default=0, help="shortest length in seconds")
    command.add_argument("--max", type=float, default=0, help="longest length in seconds")
    command.add_argument("--limit", type=int, default=25)

    command = add("review", command_review, "open a board in the browser and wait for the decisions")
    command.add_argument("board")
    command.add_argument("--port", type=int, default=0)
    command.add_argument("--no-open", action="store_true", help="do not open the browser")

    add("feedback", command_feedback, "print choices, notes and edits of a board").add_argument("board")

    command = add("export", command_export, "write the chosen sounds of a board as audio files")
    command.add_argument("board")
    command.add_argument("--to", required=True, help="target folder")
    add_format(command)
    return parser


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    try:
        args.action_function(args)
    except SoundError as error:
        print("\n".join(f"ERROR {problem}" for problem in error.problems), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
