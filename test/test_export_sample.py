"""Exercise the sample Make target with a stand-in for analyzeHeadless."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest


_HEADLESS = """#!/usr/bin/env python3
from pathlib import Path
import sys

project, name, *args = sys.argv[1:]
project = Path(project)
assert name == "codezip_sample"
assert Path(args[args.index("-import") + 1]) == Path.cwd() / "build/sample"
assert Path(args[args.index("-scriptPath") + 1]) == Path.cwd() / "ghidra_scripts"
post = args.index("-postScript")
assert args[post + 1] == "ExportGhidraXml.java"
xml = Path(args[post + 2])
with open("projects.log", "a") as log:
    print(project, file=log)
if (project / (name + ".gpr")).exists():
    sys.exit(0)
(project / (name + ".gpr")).touch()
mode = Path("mode").read_text()
if mode == "skip":
    sys.exit(0)
data = xml.with_name(xml.name.removesuffix(".xml") + ".bytes")
if mode not in ("missing_bytes", "xml_only"):
    data.write_bytes(b"" if mode == "empty_bytes" else b"new bytes")
xml.write_text({
    "empty": "",
    "truncated": "<PROGRAM>",
    "wrong_root": "<OTHER/>",
    "wrong_bytes": '<PROGRAM><MEMORY_CONTENTS FILE_NAME="other.bytes"/></PROGRAM>',
    "xml_only": "<PROGRAM/>",
}.get(mode, f'<PROGRAM><MEMORY_CONTENTS FILE_NAME="{data.name}"/></PROGRAM>'))
if mode == "error":
    sys.exit(1)
"""


def _setup(directory: Path) -> None:
    source = Path(__file__).parent
    directory.mkdir()
    for name in ("Makefile", "sample.c", "export_sample.py"):
        (directory / name).symlink_to(source / name)
    (directory / "build").mkdir()
    (directory / "build/sample").touch()
    (directory / "python").symlink_to(sys.executable)
    launcher = directory / "ghidra/support/analyzeHeadless"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(_HEADLESS)
    launcher.chmod(0o755)


def _export(directory: Path, output: Path, mode: str) -> subprocess.CompletedProcess[str]:
    (directory / "mode").write_text(mode)
    return subprocess.run([
        "make", "-C", str(directory), "ghidra-xml",
        f"PYTHON={directory / 'python'}",
        f"GHIDRA_HOME={directory / 'ghidra'}", f"GHIDRA_PROJECT_DIR={directory / 'projects'}",
        f"GHIDRA_XML={output}",
    ], capture_output=True, text=True)


@pytest.mark.parametrize("checkout", ["checkout", "checkout with spaces"])
def test_export_isolates_projects_and_refreshes_output(tmp_path: Path, checkout: str) -> None:
    directory = tmp_path / checkout
    _setup(directory)
    projects = directory / "projects"
    projects.mkdir()
    leftover = projects / "codezip_sample.gpr"
    leftover.write_text("old project")
    output = directory / "build/sample_ghidra.xml"
    for _ in range(2):
        output.write_text("old XML")
        result = _export(directory, output, "success")
        assert result.returncode == 0, result.stderr
        assert output.read_text() != "old XML"
        contents = ET.parse(output).find("MEMORY_CONTENTS")
        assert contents is not None
        assert contents.attrib["FILE_NAME"] == "sample_ghidra.bytes"
        assert output.with_suffix(".bytes").read_bytes() == b"new bytes"
    used = (directory / "projects.log").read_text().splitlines()
    assert len(set(used)) == 2
    assert all(Path(path).parent == projects for path in used)
    assert list(projects.iterdir()) == [leftover]
    assert leftover.read_text() == "old project"


def test_custom_export_suffix(tmp_path: Path) -> None:
    directory = tmp_path / "checkout"
    _setup(directory)
    result = _export(directory, Path("build/sample.export"), "success")
    assert result.returncode == 0, result.stderr
    assert (directory / "build/sample.export.bytes").read_bytes() == b"new bytes"


def test_xml_only_export_with_relative_path(tmp_path: Path) -> None:
    directory = tmp_path / "checkout"
    _setup(directory)
    output = Path("build/sample export.xml")
    result = _export(directory, output, "xml_only")
    assert result.returncode == 0, result.stderr
    assert (directory / output).read_text() == "<PROGRAM/>"


@pytest.mark.parametrize(("mode", "message"), [
    ("skip", "Ghidra did not export"),
    ("empty", "Invalid Ghidra XML"),
    ("truncated", "Invalid Ghidra XML"),
    ("wrong_root", "expected <PROGRAM>"),
    ("wrong_bytes", "expected references to sample_ghidra.bytes"),
    ("missing_bytes", "Ghidra did not export sample_ghidra.bytes"),
    ("empty_bytes", "Ghidra did not export sample_ghidra.bytes"),
    ("error", "analyzeHeadless"),
])
def test_failed_export_preserves_previous_files(tmp_path: Path, mode: str, message: str) -> None:
    directory = tmp_path / "checkout"
    _setup(directory)
    output = directory / "build/sample_ghidra.xml"
    output.write_text("old XML")
    output.with_suffix(".bytes").write_bytes(b"old bytes")
    result = _export(directory, output, mode)
    assert result.returncode != 0
    assert message in result.stderr
    assert output.read_text() == "old XML"
    assert output.with_suffix(".bytes").read_bytes() == b"old bytes"
    assert not list((directory / "projects").iterdir())
    assert sorted(p.name for p in output.parent.iterdir()) == [
        "sample", "sample_ghidra.bytes", "sample_ghidra.xml",
    ]
