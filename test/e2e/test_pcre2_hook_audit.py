"""Test audit accounting on a small ELF and Ghidra-style export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest

from audit_pcre2_hooks import _audit, _report
from binary.elf import ELF
import run_e2e


@pytest.mark.parametrize("commit_prototypes", [False, True], ids=["ordinary", "prototypes"])
def test_export_cache_verifies_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit_prototypes: bool,
) -> None:
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    target = run_e2e.Target("x86_64", None, "", None, None, True)
    (tmp_path / "fixture").write_bytes(b"binary")
    key = "fixture.prototypes" if commit_prototypes else "fixture"
    runs = 0

    def export(command: list[str], **_kwargs: object) -> None:
        nonlocal runs
        runs += 1
        output = Path(command[command.index("-postScript") + 2])
        output.write_text(f'<PROGRAM NAME="export{runs}"/>')

    def get_export() -> Path:
        return run_e2e._ghidra_export(layout, target, "fixture", commit_prototypes=commit_prototypes)

    monkeypatch.setattr(run_e2e, "_run", export)
    xml = get_export()
    xml.write_text('<PROGRAM NAME="changed"/>')
    assert get_export().read_text() == '<PROGRAM NAME="export2"/>'
    assert get_export() == xml
    assert runs == 2

    manifest = json.loads(layout.export_manifest.read_text())
    assert manifest[key].pop("xml_sha256") == hashlib.sha256(xml.read_bytes()).hexdigest()
    layout.export_manifest.write_text(json.dumps(manifest))
    assert get_export().read_text() == '<PROGRAM NAME="export3"/>'
    assert get_export() == xml
    assert runs == 3


def test_prototype_export_has_its_own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    (tmp_path / "fixture").write_bytes(b"binary")
    script = tmp_path / "ExportGhidraPrototypes.java"
    script.write_text("original")
    monkeypatch.setattr(run_e2e, "GHIDRA_PROTOTYPE_SCRIPT", script)
    scripts_run = []

    def export(command: list[str], **_kwargs: object) -> None:
        assert Path(command[1]).is_dir()
        assert tmp_path not in Path(command[1]).parents
        script_index = command.index("-postScript") + 1
        scripts_run.append(command[script_index])
        Path(command[script_index + 1]).write_text("<PROGRAM/>")

    monkeypatch.setattr(run_e2e, "_run", export)
    target = run_e2e.Target("x86_64", None, "", None, None, True)
    raw = run_e2e._ghidra_export(layout, target, "fixture")
    committed = run_e2e._ghidra_export(layout, target, "fixture", commit_prototypes=True)
    assert raw.name == "fixture.xml"
    assert committed.name == "fixture.prototypes.xml"
    assert run_e2e._ghidra_export(layout, target, "fixture", commit_prototypes=True) == committed
    script.write_text("changed")
    assert run_e2e._ghidra_export(layout, target, "fixture", commit_prototypes=True) == committed
    assert run_e2e._ghidra_export(layout, target, "fixture") == raw
    assert scripts_run == ["ExportGhidraXml.java", "ExportGhidraPrototypes.java", "ExportGhidraPrototypes.java"]


@pytest.mark.parametrize("reference_offset", [1, 5], ids=["inside-window", "at-resume"])
def test_hook_audit_counts_each_export_record(tmp_path: Path, reference_offset: int) -> None:
    source = tmp_path / "fixture.s"
    source.write_text("""
        .text
        .globl _start
    _start:
        .fill 6, 1, 0x90
        ret
    forced:
        .fill 6, 1, 0x90
    continuation:
        ret
    referenced:
        .fill 6, 1, 0x90
        ret
    spare:
        .fill 32, 1, 0x90
        ret
    unsupported:
        .fill 16, 1, 0x90
        ret
    split:
        .fill 5, 1, 0x90
        jmp split_tail
    split_gap:
        int3
    split_tail:
        ret
    """)
    binary = tmp_path / "fixture"
    subprocess.run(["gcc", "-nostdlib", "-no-pie", str(source), "-o", str(binary)], check=True)
    image = ELF(binary)

    def address(name: str) -> int:
        result = image.symbol_address(name)
        assert result is not None
        return result

    start = address("_start")
    forced = address("forced")
    continuation = address("continuation")
    referenced = address("referenced")
    spare = address("spare")
    unsupported = address("unsupported")
    split, split_gap, split_tail = (address(name) for name in ("split", "split_gap", "split_tail"))

    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:64:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")

    def function(name: str, address: int, size: int, *, declaration: bool = True) -> ET.Element:
        node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{address:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"{address:x}", END=f"{address + size - 1:x}")
        if declaration:
            ET.SubElement(node, "TYPEINFO_CMT").text = f"void {name}(void)"
        return node

    function("_start", start, 7)
    function("forced", forced, 6)
    function("continuation", continuation, 1)
    function("referenced", referenced, 7)
    function("spare", spare, 33, declaration=False)
    node = function("unsupported", unsupported, 17, declaration=False)
    ET.SubElement(node, "TYPEINFO_CMT").text = "void unsupported(opaque_blob value)"
    node = function("split", split, split_gap - split)
    ET.SubElement(node, "ADDRESS_RANGE", START=f"{split_tail:x}", END=f"{split_tail:x}")
    function("switchD_1::caseD_2", spare + 7, 1)
    function("<EXTERNAL>::example", 0x70000000, 1, declaration=False)
    ET.SubElement(
        ET.SubElement(root, "MARKUP"), "MEMORY_REFERENCE",
        ADDRESS=f"{start:x}", TO_ADDRESS=f"{referenced + reference_offset:x}",
    )
    xml = tmp_path / "fixture.xml"
    ET.ElementTree(root).write(xml)

    before = binary.read_bytes(), xml.read_bytes()
    report = _report(_audit(binary, xml))
    assert (binary.read_bytes(), xml.read_bytes()) == before
    assert report["total"] == 9
    assert report["normal"]["hookable"]["count"] == (2 if reference_offset == 1 else 3)
    assert report["forced"]["hookable"]["count"] == (4 if reference_offset == 1 else 5)
    assert report["force_only"] == {
        "count": 2, "percent": 22.22, "by_normal_reason": {
            "extent-fallthrough": {"count": 1, "percent": 11.11},
            "ghidra-noncontiguous-function": {"count": 1, "percent": 11.11},
        },
    }
    records = {entry["name"]: entry for entry in report["entries"]}
    assert records["forced"]["normal"]["reason"] == "extent-fallthrough"
    assert records["forced"]["forced"] is None
    assert records["split"]["normal"]["reason"] == "ghidra-noncontiguous-function"
    assert records["split"]["forced"] is None
    assert records["split"]["export_address"] == f"{split:x}"
    assert records["continuation"]["forced"]["reason"] == "short-entry-window"
    assert records["spare"]["normal"] is records["spare"]["forced"] is None
    assert records["unsupported"]["forced"]["reason"] == "unsupported-prototype"
    assert "void unsupported(opaque_blob value)" in records["unsupported"]["forced"]["diagnostic"]
    assert records["<EXTERNAL>::example"]["export_address"] == "70000000"
    assert report["forced"]["rejected"]["ghidra-external-function"]["count"] == 1
    assert report["forced"]["rejected"]["ghidra-switch-label"]["count"] == 1
    if reference_offset == 1:
        assert records["referenced"]["normal"] == records["referenced"]["forced"]
        assert records["referenced"]["forced"]["reason"] == "entry-reference"
    else:
        assert records["referenced"]["normal"] is records["referenced"]["forced"] is None
