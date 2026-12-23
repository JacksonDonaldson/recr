"""Read Ghidra's local buffer files and decode primary database tables."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from parsers.base import ParseError


_MAGIC = bytes.fromhex("2f30312c34292c2a")
_WIDTH = {0: 1, 1: 2, 2: 4, 3: 8, 6: 1, 7: 10}
_STRING, _BINARY = 4, 5


@dataclass
class _Cursor:
    data: bytes
    pos: int = 0

    def take(self, size: int) -> bytes:
        start = self.pos
        self.pos += size
        if size < 0 or self.pos > len(self.data):
            raise ParseError("truncated GBF record or invalid field length")
        return self.data[start:self.pos]

    def integer(self, size: int = 4) -> int:
        return int.from_bytes(self.take(size), "big", signed=True)

    def field(self, kind: int) -> int | str | bytes | None:
        if kind in (_STRING, _BINARY):
            size = self.integer()
            if size == -1:
                return None
            value = self.take(size)
            if kind == _BINARY:
                return value
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ParseError("invalid UTF-8 in GBF string") from exc
        if kind not in _WIDTH:
            raise ParseError(f"unsupported GBF field type {kind}")
        if kind == 7:
            return self.take(10)
        return self.integer(_WIDTH[kind])


@dataclass(frozen=True)
class _Table:
    version: int
    root: int
    key: int
    types: bytes
    columns: tuple[str, ...]
    count: int
    sparse: frozenset[int] = field(init=False)

    def __post_init__(self) -> None:
        kinds, marker, extension = self.types.partition(b"\xff")
        sparse = extension[1:]
        if marker and (
            not extension.startswith(b"\x01") or not sparse
            or max(sparse) >= len(kinds) or len(set(sparse)) != len(sparse)
        ):
            raise ParseError("unsupported GBF schema extension")
        if not all(self.columns) or len(kinds) != len(self.columns) or len(set(self.columns)) != len(kinds):
            raise ParseError("invalid GBF column names")
        object.__setattr__(self, "types", kinds)
        object.__setattr__(self, "sparse", frozenset(sparse))

    def decode(self, cursor: _Cursor) -> dict[str, object]:
        values = [None if i in self.sparse else cursor.field(kind) for i, kind in enumerate(self.types)]
        if self.sparse:
            missing = set(self.sparse)
            for _ in range(cursor.take(1)[0]):
                index = cursor.take(1)[0]
                if index not in missing:
                    raise ParseError("invalid GBF sparse column")
                missing.remove(index)
                values[index] = cursor.field(self.types[index])
        return dict(zip(self.columns, values, strict=True))


class Database:
    """Read a snapshot of one saved GBF, without consulting Java or locking a project."""

    def __init__(self, path: Path) -> None:
        self._data = path.read_bytes()
        header = _Cursor(self._data)
        if header.take(8) != _MAGIC:
            raise ParseError(f"invalid Ghidra GBF magic in {path}")
        header.take(8)  # File ID
        if header.integer() != 1:
            raise ParseError("unsupported GBF header version")
        self._size = header.integer()
        if self._size < 32 or len(self._data) % self._size:
            raise ParseError("invalid GBF page size or truncated file")
        params = _Cursor(self._page(0))
        kind, length, version = params.integer(1), params.integer(), params.integer(1)
        if kind != 9 or not 5 <= length <= len(params.data) - 5 or version != 1:
            raise ParseError("invalid GBF database parameters")
        master = _Table(0, params.integer(), 3, bytes([4, 2, 2, 0, 5, 4, 2, 3, 2]),
                        ("name", "version", "root", "key", "types", "names", "index", "max", "count"), 0)
        self._tables: dict[str, _Table] = {}
        for _, row in self._records(master):
            if row["index"] != -1:
                continue
            name, names, kinds = row["name"], row["names"], row["types"]
            if not name or name in self._tables or not names or not names.endswith(";") or kinds is None:
                raise ParseError("invalid GBF table schema")
            columns = tuple(names[:-1].split(";")[1:])
            self._tables[name] = _Table(row["version"], row["root"], row["key"], kinds, columns, row["count"])

    def _page(self, index: int) -> bytes:
        start = (index + 1) * self._size
        if index < 0 or start >= len(self._data):
            raise ParseError(f"GBF page {index} outside file")
        prefix = _Cursor(self._data, start)
        if prefix.integer(1) != 0 or prefix.integer() != index:
            raise ParseError(f"free or mismatched GBF page {index}")
        return self._data[start + 5:start + self._size]

    def _chain(self, index: int) -> bytes:
        page = _Cursor(self._page(index))
        kind, length = page.integer(1), page.integer()
        if length <= 0 or length > len(self._data):
            raise ParseError("invalid or unsupported GBF chained record length")
        if kind == 9:
            return page.take(length)
        result = bytearray()
        seen = set()
        while len(result) < length:
            if kind != 8 or index in seen:
                raise ParseError("invalid GBF chained index")
            seen.add(index)
            next_index = page.integer()
            while page.pos + 4 <= len(page.data) and len(result) < length:
                child = page.integer()
                data = self._page(child)
                if child in seen or data[0] != 9:
                    raise ParseError("invalid GBF chained data")
                seen.add(child)
                result.extend(data[1:1 + length - len(result)])
            if len(result) < length:
                index = next_index
                page = _Cursor(self._page(index))
                kind = page.integer(1)
                page.integer()
        return bytes(result)

    def _records(self, table: _Table, *, from_refs: bool = False) -> Iterator[tuple[int | str, dict[str, object]]]:
        pending = [table.root]
        visited = set()
        while pending:
            index = pending.pop()
            if index in visited:
                raise ParseError(f"repeated GBF tree page {index}")
            visited.add(index)
            page = _Cursor(self._page(index))
            kind = page.integer(1)
            variable_key = kind in (3, 4)
            if variable_key:
                if page.integer(1) != table.key or table.key != _STRING:
                    raise ParseError("unsupported GBF string key")
            elif kind not in (0, 1, 2, 5, 6, 7) or table.key not in _WIDTH or (kind <= 2 and table.key != 3):
                raise ParseError(f"unsupported GBF node {kind} with key type {table.key}")
            count = page.integer()
            if count <= 0:
                raise ParseError("invalid GBF page record count")
            if kind in (0, 3, 5):
                children = []
                for _ in range(count):
                    page.take(4 if variable_key else _WIDTH[table.key])
                    children.append(page.integer())
                pending.extend(reversed(children))
                continue
            page.take(8)  # Sibling links. Traverse only the parent-child links.
            end = len(page.data)
            for _ in range(count):
                key = None if variable_key else page.field(table.key)
                if kind in (2, 7):
                    row = table.decode(page)
                else:
                    # Slot offsets descend from the end of the page.
                    start, indirect = page.integer(), page.integer(1)
                    if not page.pos <= start < end or indirect not in (0, 1):
                        raise ParseError("invalid GBF leaf slot")
                    record = _Cursor(page.data[start:end])
                    end = start
                    if variable_key:
                        key = record.field(table.key)
                    if indirect:
                        if len(record.data) - record.pos != 4:
                            raise ParseError("invalid GBF indirect record pointer")
                        record = _Cursor(self._chain(record.integer()))
                    row = table.decode(record)
                    # RefListV0 uses the TO REFS schema to write a new FROM REFS
                    # record, including an otherwise unused -1 reference level.
                    if record.pos != len(record.data) and not (from_refs and record.data[record.pos:] == b"\xff"):
                        raise ParseError("inconsistent GBF record size")
                if not isinstance(key, (str, int)):
                    raise ParseError("invalid GBF primary key")
                yield key, row

    def has_table(self, name: str) -> bool:
        return name in self._tables

    def rows(self, table: str, versions: tuple[int, ...]) -> dict[int | str, dict[str, object]]:
        schema = self._tables.get(table)
        if schema is None:
            raise ParseError(f"missing GBF table {table!r}")
        if schema.version not in versions:
            raise ParseError(f"unsupported GBF table {table!r} version {schema.version}")
        rows = {}
        if schema.root != -1:
            for key, values in self._records(schema, from_refs=table == "FROM REFS" and schema.version == 0):
                if key in rows:
                    raise ParseError(f"duplicate key in GBF table {table!r}")
                rows[key] = values
        if len(rows) != schema.count:
            raise ParseError(f"incorrect record count in GBF table {table!r}")
        return rows
