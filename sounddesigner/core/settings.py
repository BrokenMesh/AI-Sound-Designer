import json
import os
from pathlib import Path


def home() -> Path:
    folder = Path(os.environ.get("SOUNDDESIGNER_HOME") or Path.home() / ".sounddesigner")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cache_folder(name: str) -> Path:
    folder = home() / "cache" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def read_json(path: Path, fallback):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else fallback


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
