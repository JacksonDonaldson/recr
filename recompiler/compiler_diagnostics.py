"""Translate diagnostics from the compiled translation unit to hook source coordinates."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import re
from unicodedata import combining, east_asian_width


_MARKER = re.compile(r'^# (\d+) "((?:\\.|[^"\\])*)"')
_LOCATION = re.compile(r"^(.+?):(\d+):(?:(\d+):)? ((?:fatal error|error|warning|note): .*)$")
_EXCERPT = re.compile(r"^(\s*(\d+) \| )(.*)$")
_FIXIT = re.compile(r'^fix-it:"(.*)":\{(\d+):(\d+)-(\d+):(\d+)\}:(.*)$')
_POINTER = re.compile(r"^(\s*\| )(.*)$")
_TOKEN = re.compile(rb'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|/\*.*?\*/|//.*|@@?\w+|\w+|\S''')


def _tokens(line: str) -> list[re.Match[bytes]]:
    return [m for m in _TOKEN.finditer(line.encode()) if not m[0].startswith((b"/*", b"//"))]


def _widths(line: str, tabstop: int) -> list[int]:
    """Display offsets at UTF-8 byte boundaries."""
    offsets = [0]
    for char in line:
        width = 1
        if char == "\t":
            width = tabstop - offsets[-1] % tabstop
        elif combining(char):
            width = 0
        elif east_asian_width(char) in ("W", "F"):
            width = 2
        offsets.extend([offsets[-1]] * (len(char.encode()) - 1))
        offsets.append(offsets[-1] + width)
    return offsets


@dataclass
class _Columns:
    # GCC converts offsets in the .i file to display columns using the original
    # file. Clang prints byte columns and draws carets against the .i file.
    before: list[int]
    after: list[int]
    spans: list[tuple[int, int, int, int]]
    byte_columns: bool

    def translate(self, offset: int, *, display: bool | None = None, end: bool = False) -> int:
        cells = not self.byte_columns if display is None else display
        if cells:
            if offset >= self.before[-1]:
                offset += len(self.before) - 1 - self.before[-1]
            else:
                offset = bisect_left(self.before, offset)

        mapped = -1
        for start, stop, left, right in self.spans:
            if start > offset:
                break
            if offset == stop:
                # A suggested insertion may be just past the final token.
                mapped = right
                if end:
                    break
            elif offset < stop:
                if stop - start == right - left:
                    mapped = left + offset - start
                else:
                    mapped = right if end and offset > start else left
                break
        return self.after[mapped] if cells and mapped >= 0 else mapped

    def pointer(self, line: str) -> str:
        parts = []
        position = 0
        for mark in re.finditer(r"[~^]+|\S+", line):
            left = self.translate(mark.start(), display=True)
            right = self.translate(mark.end(), display=True, end=True)
            if left < position:
                continue
            text = mark[0]
            if "~" in text:
                text = "~" * max(1, right - left)
                if "^" in mark[0]:
                    caret = self.translate(mark.start() + mark[0].index("^"), display=True) - left
                    caret = max(0, min(caret, len(text) - 1))
                    text = text[:caret] + "^" + text[caret + 1:]
            parts.append(" " * (left - position) + text)
            position = left + len(text)
        return "".join(parts) or line


def _columns(
    compiled: str, original: str, names: dict[bytes, bytes], clang: bool, tabstop: int, byte_columns: bool,
) -> _Columns:
    old, new = _tokens(compiled), _tokens(original)
    # Preprocessing also normalizes whitespace, removes comments and expands
    # macros. Only map tokens with a counterpart on the original line.
    matcher = SequenceMatcher(None, [names.get(m[0], m[0]) for m in old], [m[0] for m in new])
    spans = []
    for op, i, stop, j, end in matcher.get_opcodes():
        if op == "equal":
            spans.extend((*a.span(), *b.span()) for a, b in zip(old[i:stop], new[j:end]))
        elif op == "replace" and end == j + 1 and re.fullmatch(rb"[a-zA-Z_]\w*", new[j][0]):
            # A single macro identifier between matching tokens.
            spans.append((old[i].start(), old[stop - 1].end(), *new[j].span()))
    after = _widths(original, tabstop)
    return _Columns(_widths(compiled, tabstop) if clang else after, after, spans, clang or byte_columns)


def _compiled_lines(
    unit: str, source: str, prefix: str,
) -> tuple[dict[tuple[str, int], str], dict[tuple[str, int], int]]:
    """Follow line directives in the exact input given to the compiler."""
    file, number = "", 1
    in_source = False
    lines = {}
    physical = {}
    for index, line in enumerate(unit.split("\n"), 1):
        if marker := _MARKER.match(line):
            file = re.sub(r'\\(["\\])', r'\1', marker[2])
            # Retain separate column maps for the two spellings of a hook
            # path when an inline type is emitted on its own.
            in_source = str(Path(file)) == source
            number = int(marker[1])
            continue
        if in_source or prefix in line:
            lines[file, number] = line
            physical[file, index] = number
        number += 1
    return lines, physical


def source_diagnostics(
    output: str, source: Path, text: str, unit: str, prefix: str, hooks: tuple[str, ...],
    forced: frozenset[str], flags: list[str],
) -> str:
    """Restore hook spellings in messages and remap numbered source excerpts."""
    if not output or not hooks:
        return output
    names = {prefix + name: ("@@" if name in forced else "@") + name for name in hooks}
    encoded = {key.encode(): value.encode() for key, value in names.items()}
    identifier = re.compile(rf"\b{re.escape(prefix)}\w+\b")

    def restore(line: str) -> str:
        return identifier.sub(lambda m: names.get(m[0], m[0]), line)

    tabstop, origin, byte_columns = 8, 1, False
    for flag in flags:
        option, _, value = flag.partition("=")
        if option == "-fdiagnostics-column-unit":
            byte_columns = value == "byte"
        elif option == "-ftabstop" and value.isdigit() and 1 <= int(value) <= 100:
            tabstop = int(value)
        elif option == "-fdiagnostics-column-origin" and value.isdigit():
            origin = int(value)

    compiled_lines, physical = _compiled_lines(unit, str(source), prefix)
    originals = text.split("\n")
    lines = output.split("\n")
    clang = bool(re.search(r"(?:errors?|warnings?) generated\.$", output, re.MULTILINE))

    @lru_cache(maxsize=32)
    def coordinates(file: str, row: int) -> tuple[str, _Columns] | None:
        compiled = compiled_lines.get((file, row))
        if not compiled:
            return None
        original = (originals[row - 1] if Path(file) == source and 1 <= row <= len(originals)
                    else restore(compiled))
        return original.expandtabs(tabstop), _columns(compiled, original, encoded, clang, tabstop, byte_columns)

    def fixit(match: re.Match[str]) -> str:
        # Parseable fix-its use byte offsets. Clang reports physical .i rows.
        path, first, start, last, stop, replacement = match.groups()
        points = []
        for number, column in ((first, start), (last, stop)):
            row = physical.get((path, int(number)), int(number)) if clang else int(number)
            entry = coordinates(path, row)
            if not entry:
                return match[0]
            offset = entry[1].translate(int(column) - 1, display=False)
            if offset < 0:
                return match[0]
            points.append(f"{row}:{offset + 1}")
        return f'fix-it:"{Path(path)}":{{{points[0]}-{points[1]}}}:{restore(replacement)}'

    file = ""
    row = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if match := _FIXIT.match(line):
            lines[i] = fixit(match)
            i += 1
            continue
        if location := _LOCATION.match(line):
            file, number, column, message = location.groups()
            row = int(number)
            if column and (entry := coordinates(file, row)):
                offset = entry[1].translate(int(column) - origin)
                if offset >= 0:
                    column = str(offset + origin)
            position = f"{number}:{column}" if column else number
            if "static assertion failed" not in message:
                message = restore(message)
            lines[i] = f"{Path(file)}:{position}: {message}"
            i += 1
            continue

        # A diagnostic can highlight several lines, including lines before
        # the reported location. Use the printed row for each excerpt.
        if excerpt := _EXCERPT.match(line):
            gutter, number, snippet = excerpt.groups()
            entry = coordinates(file, int(number))
        elif (i and _LOCATION.match(lines[i - 1]) and i + 1 < len(lines)
              and re.fullmatch(r"[ ~^]*\^[ ~^]*", lines[i + 1])):
            # Older Clang and GCC without line numbers omit the gutter.
            gutter, snippet = "", line
            entry = coordinates(file, row)
        else:
            lines[i] = restore(line)
            i += 1
            continue

        if entry is None:
            i += 1
            continue
        original, mapping = entry
        if not excerpt and snippet == " " + original:
            gutter = " "
        lines[i] = gutter + original
        i += 1
        if excerpt:
            # GCC may crop the left margin to fit -fmessage-length.
            margin = len(original) - len(snippet) if not clang and original.endswith(snippet) else 0
            while i < len(lines) and (pointer := _POINTER.match(lines[i])):
                lines[i] = pointer[1] + restore(mapping.pointer(" " * margin + pointer[2]))
                i += 1
        else:
            lines[i] = gutter + mapping.pointer(lines[i][len(gutter):])
            i += 1
    return "\n".join(lines)
