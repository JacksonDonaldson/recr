"""Exercise GBF table storage independently of Ghidra and project discovery."""

from __future__ import annotations

from pathlib import Path
from struct import pack

import pytest

from parsers.base import ParseError
from parsers.gbf import Database


_PAGE = 512
_PAYLOAD = _PAGE - 5


def _blob(data: bytes) -> bytes:
    return pack(">i", len(data)) + data


def _leaf(kind: int, key: bytes, body: bytes, *, indirect: bool = False) -> bytes:
    # Variable-length keys are stored alongside the payload. Fixed keys
    # are stored alongside the slot offset.
    if kind == 4:
        body = key + body
        key = b""
    node = bytes([4, 4]) if kind == 4 else bytes([kind])
    slot = node + pack(">iii", 1, -1, -1) + key + pack(">iB", _PAYLOAD - len(body), indirect)
    return slot.ljust(_PAYLOAD - len(body), b"\0") + body


def _file(path: Path, *pages: bytes, name: str = "fixture", types: bytes = b"\x04",
          columns: str = "Value;", key: int = 3, count: int = 1, version: int = 0) -> Path:
    header = pack(">8sQiiii", bytes.fromhex("2f30312c34292c2a"), 0, 1, _PAGE, -1, 0)
    params = pack(">BiBiq", 9, 13, 1, 1, 0)
    master = (
        _blob(name.encode()) + pack(">iiB", version, 2 if pages else -1, key)
        + _blob(types) + _blob(("Key;" + columns).encode()) + pack(">iqi", -1, 0, count)
    )
    table = _leaf(1, pack(">q", 0), master)
    path.write_bytes(header.ljust(_PAGE, b"\0") + b"".join(
        pack(">Bi", 0, index) + page.ljust(_PAYLOAD, b"\0")
        for index, page in enumerate((params, table, *pages))
    ))
    return path


def test_table_versions_and_counts(tmp_path: Path) -> None:
    path = tmp_path / "db.1.gbf"
    db = Database(_file(path, count=0))
    assert db.rows("fixture", (0,)) == {}
    with pytest.raises(ParseError, match="missing GBF table"):
        db.rows("missing", (0,))
    with pytest.raises(ParseError, match="version"):
        db.rows("fixture", (1,))
    with pytest.raises(ParseError, match="record count"):
        Database(_file(path, count=1)).rows("fixture", (0,))


def test_fixed_records_in_child_pages(tmp_path: Path) -> None:
    interior = pack(">Biqiqi", 0, 2, -2, 3, 13, 4)
    left = pack(">Biiiqqq", 2, 1, -1, 4, -2, -1, 7)
    right = pack(">Biiiqqq", 2, 1, 3, -1, 13, 42, 8)
    path = _file(tmp_path / "db.2.gbf", interior, left, right, count=2,
                 types=b"\x03\x03", columns="To;Value;")
    assert Database(path).rows("fixture", (0,)) == {
        -2: {"To": -1, "Value": 7}, 13: {"To": 42, "Value": 8},
    }


def test_string_and_byte_keys(tmp_path: Path) -> None:
    path = tmp_path / "db.3.gbf"
    node = _leaf(4, _blob(b"Language ID"), _blob(b"x86:LE:64:default"))
    assert Database(_file(path, node, key=4)).rows("fixture", (0,)) == {
        "Language ID": {"Value": "x86:LE:64:default"},
    }
    node = _leaf(6, b"\x02", _blob(b"__cdecl"))
    assert Database(_file(path, node, key=0)).rows("fixture", (0,)) == {2: {"Value": "__cdecl"}}


@pytest.mark.parametrize("indirect", [True, False])
def test_sparse_and_null_fields(tmp_path: Path, indirect: bool) -> None:
    body = _blob("café".encode()) + pack(">iBBq", -1, 1, 2, 17)
    node = _leaf(1, pack(">q", 5), pack(">i", 3) if indirect else body, indirect=indirect)
    chain = (b"\x09" + _blob(body),) if indirect else ()
    path = _file(tmp_path / "db.4.gbf", node, *chain, columns="Name;Offset;Datatype;Comment;",
                 types=bytes([4, 2, 3, 4, 255, 1, 1, 2]))
    assert Database(path).rows("fixture", (0,)) == {
        5: {"Name": "café", "Offset": None, "Datatype": 17, "Comment": None},
    }


def test_chained_binary(tmp_path: Path) -> None:
    data = bytes(range(256)) * 2
    body = _blob(data)
    node = _leaf(1, pack(">q", -1), pack(">i", 3), indirect=True)
    chain = pack(">Biiii", 8, len(body), -1, 4, 5)
    path = _file(tmp_path / "db.5.gbf", node, chain, b"\x09" + body[:_PAYLOAD - 1],
                 b"\x09" + body[_PAYLOAD - 1:], types=b"\x05")
    assert Database(path).rows("fixture", (0,)) == {-1: {"Value": data}}


def test_from_refs_reference_level(tmp_path: Path) -> None:
    node = _leaf(1, pack(">q", 5), pack(">i", 1) + _blob(b"entry") + b"\xff")
    path = tmp_path / "db.6.gbf"
    args = dict(columns="Number of Refs;Ref Data;", types=b"\x02\x05")
    assert Database(_file(path, node, name="FROM REFS", **args)).rows("FROM REFS", (0,)) == {
        5: {"Number of Refs": 1, "Ref Data": b"entry"},
    }
    with pytest.raises(ParseError, match="record size"):
        Database(_file(path, node, **args)).rows("fixture", (0,))


@pytest.mark.parametrize(("page", "error"), [
    (pack(">Biqi", 0, 1, 0, 2), "repeated"),
    (pack(">Biqi", 0, 1, 0, 3), "outside file"),
    (_leaf(1, bytes(8), _blob(b"\xff")), "UTF-8"),
    (_leaf(1, bytes(8), pack(">i", 5)), "truncated"),
    (pack(">BiiiqiB", 1, 1, -1, -1, 1, -1, 0), "leaf slot"),
    (pack(">Bi", 9, 1), "node"),
])
def test_bad_table(tmp_path: Path, page: bytes, error: str) -> None:
    path = _file(tmp_path / "db.7.gbf", page)
    with pytest.raises(ParseError, match=error):
        Database(path).rows("fixture", (0,))


@pytest.mark.parametrize(("offset", "error"), [
    (0, "magic"),
    (19, "header version"),
    (23, "page size"),
    (_PAGE, "free or mismatched"),
    (_PAGE + 10, "parameters"),
])
def test_bad_header(tmp_path: Path, offset: int, error: str) -> None:
    path = _file(tmp_path / "db.8.gbf", count=0)
    contents = bytearray(path.read_bytes())
    contents[offset] ^= 1
    path.write_bytes(contents)
    with pytest.raises(ParseError, match=error):
        Database(path)


@pytest.mark.parametrize(("names", "types", "error"), [
    ("", b"\x03", "column names"),
    (";", b"\x03", "column names"),
    ("A;A;", b"\x03\x04", "column names"),
    ("A", b"\x03", "table schema"),
    ("A;", b"\x03\xff\x01\x01", "schema extension"),
])
def test_invalid_columns(tmp_path: Path, names: str, types: bytes, error: str) -> None:
    with pytest.raises(ParseError, match=error):
        Database(_file(tmp_path / "db.9.gbf", columns=names, types=types, count=0))


def test_duplicate_key(tmp_path: Path) -> None:
    node = pack(">Biiiqqqq", 2, 2, -1, -1, 1, 10, 1, 11)
    path = _file(tmp_path / "db.10.gbf", node, types=b"\x03", count=2)
    with pytest.raises(ParseError, match="duplicate key"):
        Database(path).rows("fixture", (0,))


@pytest.mark.parametrize(("page", "error"), [
    (pack(">Bi", 9, -1), "chained record length"),
    (pack(">Bi", 3, 5), "chained index"),
    (pack(">Biii", 8, 5, -1, 3), "chained data"),
])
def test_invalid_chain(tmp_path: Path, page: bytes, error: str) -> None:
    node = _leaf(1, bytes(8), pack(">i", 3), indirect=True)
    path = _file(tmp_path / "db.11.gbf", node, page)
    with pytest.raises(ParseError, match=error):
        Database(path).rows("fixture", (0,))


def test_invalid_sparse_field(tmp_path: Path) -> None:
    node = _leaf(1, bytes(8), bytes([2, 0, 1, 0, 2]))
    path = _file(tmp_path / "db.12.gbf", node, types=bytes([0, 255, 1, 0]))
    with pytest.raises(ParseError, match="sparse column"):
        Database(path).rows("fixture", (0,))


@pytest.mark.parametrize(("node", "key", "error"), [
    (_leaf(4, _blob(b"key"), _blob(b"x")), 3, "string key"),
    (_leaf(4, pack(">i", -1), _blob(b"x")), 4, "primary key"),
    (_leaf(1, bytes(8), pack(">ii", 3, 1), indirect=True), 3, "record pointer"),
    (pack(">Bi", 1, 0), 3, "page record count"),
])
def test_invalid_leaf(tmp_path: Path, node: bytes, key: int, error: str) -> None:
    path = _file(tmp_path / "db.13.gbf", node, key=key)
    with pytest.raises(ParseError, match=error):
        Database(path).rows("fixture", (0,))


def test_duplicate_child(tmp_path: Path) -> None:
    root = pack(">Biqiqi", 0, 2, 1, 3, 2, 3)
    leaf = _leaf(1, bytes(8), _blob(b"value"))
    path = _file(tmp_path / "db.14.gbf", root, leaf, count=2)
    with pytest.raises(ParseError, match="repeated"):
        Database(path).rows("fixture", (0,))
