"""Exercise Ghidra's local project index, journal and saved database selection."""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

import recr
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


def test_project_under_home(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(project.parent))
    assert locate_database(f"sample@~/{project.name}") == locate_database(f"sample@{project}")


def test_unknown_project_home(tmp_path: Path, capsys) -> None:
    location = "~recr_missing_user__no_home/project.gpr"
    selector = f"sample@{location}"
    with pytest.raises(ParseError, match="home directory"):
        locate_database(selector)

    output = tmp_path / "out"
    receipt = tmp_path / "receipt"
    output.write_bytes(b"previous")
    receipt.write_bytes(b"previous receipt")
    for args in (
        ["sample", selector, "sample.re.c", "-o", str(output), "-r", str(receipt)],
        ["--extract-gbf", selector, str(output)],
    ):
        assert recr.main(args) == 1
        error = capsys.readouterr().err
        assert "home directory" in error and location in error and "Traceback" not in error
        assert output.read_bytes() == b"previous"
        assert receipt.read_bytes() == b"previous receipt"


def test_extract_latest(project: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "")
    selector = f"bin/sample@{project}"
    folder = locate_database(selector).parent
    output = tmp_path / "saved program.gbf"
    for name in ("db.9.gbf", "db.10.gbf", "ver.11.gbf", "db.12.gbf.tmp"):
        (folder / name).write_bytes(name.encode() + b"\x00\xff")
    os.utime(folder / "db.10.gbf", (1, 1))
    assert recr.main(["--extract-gbf", selector, str(output)]) == 0
    assert output.read_bytes() == b"db.10.gbf\x00\xff"
    (folder / "db.11.gbf").write_bytes(b"next")
    assert output.read_bytes() == b"db.10.gbf\x00\xff"
    assert recr.main(["--extract-gbf", f"sample@{project.with_suffix('.rep')}", "-o", str(output)]) == 0
    assert output.read_bytes() == b"next"


def test_extract_protects_project(project: Path, tmp_path: Path, capsys) -> None:
    selector = f"sample@{project}"
    source = locate_database(selector)
    source.write_bytes(b"program")
    link = tmp_path / "link"
    link.symlink_to(source.parent, target_is_directory=True)
    inward = tmp_path / "alias.gbf"
    inward.symlink_to(source)
    outward = source.parent / "alias"
    outward.symlink_to(tmp_path, target_is_directory=True)
    for output in (project, source, source.with_name("db.2.gbf"), link / "copy.gbf", inward,
                   outward, link / "alias", outward / "copy.gbf"):
        assert recr.main(["--extract-gbf", selector, str(output)]) == 1
        assert "separate from the Ghidra project" in capsys.readouterr().err
    assert project.read_bytes() == b"" and source.read_bytes() == b"program"
    assert outward.is_symlink() and set(source.parent.iterdir()) == {source, outward}


@pytest.mark.parametrize("linked", ["repository", "idata", "marker"])
def test_extract_linked_project(project: Path, tmp_path: Path, capsys, linked: str) -> None:
    repository = project.with_suffix(".rep")
    index = repository / "idata/~index.dat"
    contents = index.read_bytes()
    entry = {"repository": repository, "idata": repository / "idata", "marker": project}[linked]
    storage = entry.rename(tmp_path / "storage")
    entry.symlink_to(storage, target_is_directory=storage.is_dir())
    selector = f"sample@{project}"
    source = locate_database(selector)
    source.write_bytes(b"program")
    for output in (project, project.resolve(), index, index.resolve(), source.resolve(), repository.resolve() / "copy"):
        assert recr.main(["--extract-gbf", selector, str(output)]) == 1
        assert "separate from the Ghidra project" in capsys.readouterr().err
    assert project.read_bytes() == b"" and index.read_bytes() == contents
    snapshot = tmp_path / "snapshot.gbf"
    assert recr.main(["--extract-gbf", selector, str(snapshot)]) == 0
    assert snapshot.read_bytes() == b"program"


def test_extract_repository_alias(project: Path, tmp_path: Path, capsys) -> None:
    alias = tmp_path / "alias.rep"
    alias.symlink_to(project.with_suffix(".rep"), target_is_directory=True)
    selector = f"sample@{alias}"
    locate_database(selector).write_bytes(b"program")
    assert recr.main(["--extract-gbf", selector, str(project)]) == 1
    assert "separate from the Ghidra project" in capsys.readouterr().err
    assert project.read_bytes() == b""


def test_extract_failure_preserves_snapshot(project: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    output = tmp_path / "saved.gbf"
    output.write_bytes(b"previous")
    assert recr.main(["--extract-gbf", f"missing@{project}", str(output)]) == 1
    assert "not found" in capsys.readouterr().err

    def incomplete(source, destination):
        Path(destination).write_bytes(b"partial")
        raise OSError("copy interrupted")

    monkeypatch.setattr(recr.shutil, "copyfile", incomplete)
    assert recr.main(["--extract-gbf", f"sample@{project}", str(output)]) == 1
    assert "copy interrupted" in capsys.readouterr().err
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("extra", [[], ["out.gbf", "-o", "other.gbf"], ["--plan", "out.gbf"],
                                   ["--template", "out.gbf"], ["out.gbf", "--", "-Os"]])
def test_extract_arguments(project: Path, tmp_path: Path, monkeypatch, extra) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        recr.main(["--extract-gbf", f"sample@{project}", *extra])
    assert error.value.code == 2
    assert not (tmp_path / "out.gbf").exists()
    assert not (tmp_path / "other.gbf").exists()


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
    ("ab/00000ab2.prp", '<?xml version="1.0" encoding="nonesuch"?><FILE_INFO/>', "invalid Ghidra project item metadata"),
    ("ab/00000ab2.prp", '<?xml version="1.0" encoding="shift_jis"?><FILE_INFO/>', "invalid Ghidra project item metadata"),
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
