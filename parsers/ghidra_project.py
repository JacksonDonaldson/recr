"""Locate the latest saved program database in a local Ghidra project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from parsers.base import ParseError


@dataclass(frozen=True)
class _Item:
    storage: str
    file_id: str


def project_directory(location: str) -> Path:
    """Resolve a marker file, repository directory or project stem to the .rep directory."""
    try:
        path = Path(location).expanduser()
    except RuntimeError as exc:
        raise ParseError(f"cannot determine home directory for Ghidra project {location!r}") from exc
    if path.suffix == ".gpr":
        path = path.with_suffix(".rep")
    elif path.suffix != ".rep":
        path = Path(f"{path}.rep")
    # Keep the marker's sibling name even when the repository is a symlink.
    return path.parent.resolve() / path.name


def _add(items: dict[str, _Item], name: str, item: _Item) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]{8,16}", item.storage):
        raise ParseError(f"invalid Ghidra storage ID for {name!r}")
    if name in items:
        raise ParseError(f"duplicate Ghidra project entry {name!r}")
    items[name] = item


def _replay(items: dict[str, _Item], journal: Path) -> None:
    # Ghidra appends changes here between rewrites of ~index.dat.
    text = journal.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise ParseError(f"incomplete Ghidra journal {journal}. Save and close the project")
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split(":")
        match fields:
            case ["IADD", storage, path]:
                _add(items, path, _Item(storage, ""))
            case ["IDSET", path, file_id] if path in items:
                items[path] = _Item(items[path].storage, file_id)
            case ["IDEL", path] if path in items:
                del items[path]
            case ["IMV", old, new] if old in items:
                _add(items, new, items.pop(old))
            case ["FADD", _]:
                pass
            case ["FDEL", folder] | ["FMV", folder, _]:
                for path in list(items):
                    if path.startswith(folder + "/"):
                        item = items.pop(path)
                        if fields[0] == "FMV":
                            _add(items, fields[2] + path[len(folder):], item)
            case _:
                raise ParseError(f"invalid Ghidra journal {journal} at line {number}. Save and close the project")


def _index(data: Path) -> dict[str, _Item]:
    index = data / "~index.dat"
    if not index.is_file():
        raise ParseError(f"local Ghidra project index not found at {index}")
    lines = index.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "VERSION=1":
        raise ParseError(f"expected a version 1 Ghidra project index at {index}")
    if (len(lines) < 4 or lines[1] != "/" or not re.fullmatch(r"NEXT-ID:[0-9a-fA-F]+", lines[-2])
            or not re.fullmatch(r"MD5:[0-9a-fA-F]{32}", lines[-1])):
        raise ParseError(f"incomplete Ghidra project index at {index}")
    items: dict[str, _Item] = {}
    folder = ""
    for number, line in enumerate(lines[1:-2], 2):
        if line.startswith("/"):
            folder = line.rstrip("/")
            continue
        match = re.fullmatch(r"  ([^:]+):([^:/]+)(?::([^:]+))?", line)
        if not match:
            raise ParseError(f"invalid Ghidra project index {index} at line {number}")
        _add(items, f"{folder}/{match[2]}", _Item(match[1], match[3] or ""))
    journal = data / "~journal.dat"
    if journal.is_file():
        _replay(items, journal)
    return items


def _program_folder(data: Path, path: str, item: _Item) -> Path:
    # The storage ID groups sixteen consecutive items per directory.
    directory = data / item.storage[-3:-1]
    properties = directory / f"{item.storage}.prp"
    if not properties.is_file():
        raise ParseError(f"missing Ghidra project item metadata {properties}")
    try:
        root = ET.parse(properties)
    except (ET.ParseError, LookupError, ValueError) as exc:
        raise ParseError(f"invalid Ghidra project item metadata {properties}. {exc}") from exc
    values = {}
    for node in root.iterfind("BASIC_INFO/STATE"):
        key = node.get("NAME")
        if not key or key in values:
            raise ParseError(f"invalid Ghidra project item metadata {properties}")
        values[key] = node.get("VALUE")
    if values.get("CONTENT_TYPE") != "Program" or values.get("FILE_TYPE") != "0":
        raise ParseError(f"Ghidra project entry {path!r} is not a program database")
    parent, _, name = path.rpartition("/")
    if (values.get("NAME") != name or values.get("PARENT") != (parent or "/")
            or item.file_id and values.get("FILE_ID") != item.file_id):
        raise ParseError(f"Ghidra project index for {path!r} disagrees with {properties}")
    return directory / f"~{item.storage}.db"


def locate_database(selector: str) -> Path:
    """Resolve PROGRAM@PROJECT by exact project path or unique basename."""
    program, _, location = selector.partition("@")
    if not location or any(part in ("", ".", "..") for part in program.removeprefix("/").split("/")):
        raise ParseError(f"expected PROGRAM@PROJECT.gpr, received {selector!r}")
    data = project_directory(location) / "idata"
    try:
        items = _index(data)
    except UnicodeDecodeError as exc:
        raise ParseError(f"invalid UTF-8 in Ghidra project index or journal at {data}") from exc
    if "/" in program:
        path = "/" + program.removeprefix("/")
    else:
        matches = sorted(name for name in items if name.endswith("/" + program))
        if len(matches) > 1:
            raise ParseError(f"ambiguous Ghidra program {program!r}. Use an exact path from {', '.join(matches)}")
        path = matches[0] if matches else ""
    if path not in items:
        raise ParseError(f"Ghidra program {program!r} not found in {location}")
    folder = _program_folder(data, path, items[path])
    # Ghidra uses the highest numbered database. Change files and undo
    # history also end in .gbf and can have a newer modification time.
    versions = {
        int(match[1]): file for file in folder.glob("*.gbf")
        if (match := re.fullmatch(r"db\.([1-9][0-9]*)\.gbf", file.name)) and file.is_file()
    }
    if not versions:
        raise ParseError(f"no saved database for Ghidra program {path!r} at {folder}")
    return versions[max(versions)]
