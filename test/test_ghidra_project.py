"""Exercise Ghidra's local project index, journal and saved database selection."""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from parsers.base import ParseError
from parsers.ghidra_project import locate_database


@pytest.fixture
def project(tmp_path: Path) -> Path:
    marker = tmp_path / "folder@home" / "work.v1.gpr"
    data = marker.with_suffix(".rep") / "idata"
    data.mkdir(parents=True)
    marker.touch()
    (data / "~index.dat").write_text(
        "VERSION=1\n/\n  00000000:sample.old:abcd\n/bin\n  00000ab2:sample:abcd2\n"
        "NEXT-ID:ab3\nMD5:d41d8cd98f00b204e9800998ecf8427e\n",
        encoding="utf-8",
    )
    _program(data, "00000ab2", "/bin/sample", "abcd2")
    return marker


def _program(data: Path, storage: str, path: str, file_id: str) -> Path:
    folder = data / storage[-3:-1]
    folder.mkdir(exist_ok=True)
    parent, _, name = path.rpartition("/")
    properties = ET.Element("FILE_INFO")
    basic = ET.SubElement(properties, "BASIC_INFO")
    for key, value in {
        "NAME": name, "PARENT": parent or "/", "FILE_ID": file_id, "CONTENT_TYPE": "Program", "FILE_TYPE": "0",
    }.items():
        ET.SubElement(basic, "STATE", NAME=key, TYPE="int" if key == "FILE_TYPE" else "string", VALUE=value)
    ET.ElementTree(properties).write(folder / f"{storage}.prp")
    database = folder / f"~{storage}.db"
    database.mkdir()
    (database / "db.1.gbf").touch()
    return database


def test_saved_version_and_program_path(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project.parents[1])
    folder = project.with_suffix(".rep") / "idata/ab/~00000ab2.db"
    latest = folder / "db.10.gbf"
    latest.touch()
    os.utime(latest, (1, 1))
    for other in ("db.9.gbf", "db.12.gbf.tmp", "ver.11.gbf", "change.11.gbf", "db.bad.gbf"):
        (folder / other).touch()
    for suffix in (".gpr", ".rep", ""):
        path = project.with_suffix(suffix).relative_to(Path.cwd())
        for name in ("bin/sample", "/bin/sample", "sample"):
            assert locate_database(f"{name}@{path}") == latest
    assert (folder / "db.9.gbf").exists()


def test_ambiguous_basename_and_root_path(project: Path) -> None:
    data = project.with_suffix(".rep") / "idata"
    (data / "~journal.dat").write_text("IADD:00000ab3:/sample\n")
    root = _program(data, "00000ab3", "/sample", "root")
    with pytest.raises(ParseError, match="ambiguous.*?/bin/sample, /sample"):
        locate_database(f"sample@{project}")
    assert locate_database(f"/sample@{project}") == root / "db.1.gbf"
    assert locate_database(f"bin/sample@{project}").parent.name == "~00000ab2.db"


def test_journal_rename_and_delete(project: Path) -> None:
    data = project.with_suffix(".rep") / "idata"
    new = _program(data, "00000ab3", "/updated/wc utility", "abcd3")
    journal = data / "~journal.dat"
    before = (
        "FADD:/test\nIADD:00000ab3:/test/program\nIDSET:/test/program:abcd3\n"
        "IMV:/test/program:/test/wc utility\nFMV:/test:/updated\nIDEL:/sample.old\nFDEL:/bin\n"
    )
    journal.write_text(before)
    assert locate_database(f"wc utility@{project}") == new / "db.1.gbf"
    assert journal.read_text() == before
    for name in ("sample", "sample.old", "program", "test/wc utility"):
        with pytest.raises(ParseError, match="not found"):
            locate_database(f"{name}@{project}")


@pytest.mark.parametrize(("field", "value"), [
    ("PARENT", "/wrong"), ("NAME", "sample2"), ("FILE_ID", "abcd"),
    ("CONTENT_TYPE", "DataTypeArchive"), ("FILE_TYPE", "2"),
])
def test_metadata_mismatch(project: Path, field: str, value: str) -> None:
    properties = project.with_suffix(".rep") / "idata/ab/00000ab2.prp"
    tree = ET.parse(properties)
    tree.find(f"BASIC_INFO/STATE[@NAME='{field}']").set("VALUE", value)
    tree.write(properties)
    with pytest.raises(ParseError, match="disagrees|not a program"):
        locate_database(f"sample@{project}")


def test_duplicate_item_metadata(project: Path) -> None:
    properties = project.with_suffix(".rep") / "idata/ab/00000ab2.prp"
    tree = ET.parse(properties)
    ET.SubElement(tree.find("BASIC_INFO"), "STATE", NAME="NAME", TYPE="string", VALUE="sample")
    tree.write(properties)
    with pytest.raises(ParseError, match="invalid Ghidra project item metadata"):
        locate_database(f"sample@{project}")


@pytest.mark.parametrize(("file", "content", "message"), [
    ("~index.dat", "VERSION=2\n", "version 1"),
    ("~index.dat", "VERSION=1\n/\n", "incomplete"),
    ("~journal.dat", "IADD:0000000f:/bin/sample\n", "duplicate"),
    ("~journal.dat", "IADD:../path:/bin/sample2\n", "storage ID"),
    ("~journal.dat", "IDEL:\n", "invalid Ghidra journal"),
    ("~journal.dat", "IDEL:/sample.old", "incomplete Ghidra journal"),
    ("ab/00000ab2.prp", "<FILE_INFO>", "invalid Ghidra project item metadata"),
])
def test_invalid_index_records(project: Path, file: str, content: str, message: str) -> None:
    (project.with_suffix(".rep") / "idata" / file).write_text(content)
    with pytest.raises(ParseError, match=message):
        locate_database(f"sample@{project}")


def test_missing_database_and_marker_errors(project: Path) -> None:
    for selector in ("sample", "@project.gpr", "sample@", "bin/../sample@project.gpr"):
        with pytest.raises(ParseError, match="PROGRAM@PROJECT"):
            locate_database(selector)
    with pytest.raises(ParseError, match="index not found"):
        locate_database(f"sample@{project.parent / 'absent.gpr'}")
    with pytest.raises(ParseError, match="not found"):
        locate_database(f"sam@{project}")
    with pytest.raises(ParseError, match="missing Ghidra project item metadata"):
        locate_database(f"sample.old@{project}")
    (project.with_suffix(".rep") / "idata/ab/~00000ab2.db/db.1.gbf").unlink()
    with pytest.raises(ParseError, match="no saved database"):
        locate_database(f"sample@{project}")
