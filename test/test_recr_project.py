"""Compare saved program metadata with an independent Ghidra XML export."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
from shutil import copyfile, copytree
import subprocess

import pytest
import yaml

import recr
from binary.binary import Binary
from parsers import ghidra_xml
from parsers.gbf import Database
from parsers.ghidra_db import read_program
from parsers.ghidra_project import locate_database
from recompiler.docs import documentation
from recompiler.exports import read_exports


@pytest.fixture(scope="module")
def sample_elf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Ghidra 11.0 cannot import DWARF 5. Keep the common test build unchanged.
    binary = tmp_path_factory.mktemp("project-input") / "sample"
    subprocess.run([
        "gcc", "-m64", "-O0", "-gdwarf-4", "-fno-pie", "-no-pie", "-fcf-protection=branch",
        "-Wl,-z,ibtplt,-z,relro", Path(__file__).with_name("sample.c"), "-o", binary,
    ], check=True)
    return binary


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory, sample_elf: Path) -> tuple[str, Path]:
    root = tmp_path_factory.mktemp("ghidra-project")
    xml = root / "sample.xml"
    # Headless compiles the entire script directory. The prototype script
    # uses a decompiler API unavailable in 11.0.
    scripts = root / "scripts"
    scripts.mkdir()
    copyfile(Path(__file__).parent / "ghidra_scripts/ExportGhidraXml.java", scripts / "ExportGhidraXml.java")
    headless = Path(os.environ.get("GHIDRA_HOME", "~/opt/ghidra")).expanduser() / "support/analyzeHeadless"
    subprocess.run([
        headless, root, "saved/bin", "-import", sample_elf,
        "-scriptPath", scripts,
        "-postScript", "ExportGhidraXml.java", xml,
    ], check=True)
    assert xml.is_file(), "Ghidra failed to export the reference XML. Check the headless script log."
    return f"bin/sample@{root}/saved.gpr", xml


def _expected_output(sample: Path, delta: int) -> bytes:
    # GBF-only references can change compaction and placement. Compare the
    # effect of the hook on the sample's total and all other printed fields.
    first, rest = subprocess.check_output([sample], timeout=5).split(b" ", 1)
    total = int(first.removeprefix(b"total="))
    return f"total={total + delta} ".encode() + rest


def test_saved_build(project, sample_elf: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    selector, xml = project
    db = locate_database(selector)
    before = sha256(db.read_bytes()).hexdigest()
    monkeypatch.delenv("GHIDRA_HOME", raising=False)
    monkeypatch.delenv("JAVA_HOME", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    def no_java(command, *args, **kwargs):
        assert Path(command[0]).name not in ("java", "analyzeHeadless")
        return run(command, *args, **kwargs)

    run = subprocess.run
    monkeypatch.setattr(subprocess, "run", no_java)
    binary = str(sample_elf)
    header = tmp_path / "api.h"
    names = ["min_int", "global_string"]
    assert recr.main(["--template", binary, selector, *names, "-o", str(header)]) == 0
    contents = header.read_text()
    assert "extern int min_int(int, int);" in contents and "global_string" in contents
    assert "main(" not in contents
    xml_header = tmp_path / "xml.h"
    assert recr.main(["--template", binary, str(xml), *names, "-o", str(xml_header)]) == 0
    assert xml_header.read_text() == contents
    source = tmp_path / "hooks.re.c"
    source.write_text('#include "api.h"\nint @min_int(int a, int b) { return b; }')
    patched = tmp_path / "out"
    args = [binary, selector, str(source), "-o", str(patched)]
    capsys.readouterr()
    assert recr.main(["--plan", *args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["success"] and "min_int" in report["replacements"]
    assert not patched.exists()
    assert recr.main(args) == 0
    reference = tmp_path / "xml.out"
    assert recr.main([binary, str(xml), str(source), "-o", str(reference)]) == 0
    expected = _expected_output(sample_elf, 9 - 4)
    assert subprocess.check_output([patched], timeout=5) == subprocess.check_output([reference], timeout=5) == expected
    assert sha256(db.read_bytes()).hexdigest() == before


def test_documented_headless_import(sample_elf: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    guide = documentation(["headless"])
    commands = guide.split("```sh\n", 1)[1].split("```", 1)[0]
    mkdir, analyze, extract, inspect = commands.splitlines()
    monkeypatch.chdir(tmp_path)
    copyfile(sample_elf, "program")
    support = Path(os.environ.get("GHIDRA_HOME", "~/opt/ghidra")).expanduser() / "support"
    monkeypatch.setenv("PATH", f"{support}:{os.environ['PATH']}")
    subprocess.run(["sh", "-ec", f"{mkdir}\n{analyze}"], check=True)
    for command in (extract, inspect):
        executable, *args = shlex.split(command)
        assert executable == "recr" and recr.main(args) == 0
    assert Path("program.gbf").read_bytes() == locate_database("program@analysis/project.gpr").read_bytes()
    assert any(line.startswith("min_int ") and "function" in line for line in capsys.readouterr().out.splitlines())


def test_inspect_saved_and_snapshot(project, sample_elf: Path, tmp_path: Path, capsys) -> None:
    selector, _ = project
    snapshot = tmp_path / "program.gbf"
    assert recr.main(["--extract-gbf", selector, str(snapshot)]) == 0
    capsys.readouterr()
    reports = []
    for metadata in (selector, str(snapshot)):
        assert recr.main(["--inspect", str(sample_elf), metadata, "min_int", "global_string", "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        reports.append(report["entries"])
    assert reports[0] == reports[1]
    function, data = reports[0]
    assert function["hook"] == "@" and function["prototype"] == "recorded"
    assert data["kind"] == "symbol" and "global_string" in data["declaration"]
    wrong = tmp_path / "wrong"
    wrong.write_bytes(b"other binary")
    assert recr.main(["--inspect", str(wrong), str(snapshot), "min_int"]) == 1
    assert "SHA-256" in capsys.readouterr().err


def test_snapshot_build(project, sample_elf: Path, tmp_path: Path, capsys) -> None:
    selector, _ = project
    # Work with an independent copy so later saves cannot affect the shared fixture.
    marker = tmp_path / "analysis.gpr"
    marker.touch()
    repository = marker.with_suffix(".rep")
    copytree(Path(selector.partition("@")[2]).with_suffix(".rep"), repository)
    live = f"sample@{marker}"
    snapshot = tmp_path / "sample@v1.gbf"
    assert recr.main(["--extract-gbf", live, str(snapshot)]) == 0
    original = locate_database(live).read_bytes()
    assert snapshot.read_bytes() == original
    hook, output, receipt = [tmp_path / name for name in ("hook.re.c", "out", "receipt")]
    hook.write_text("int @min_int(int a, int b) { return b; }")

    def build(metadata: str):
        args = [str(sample_elf), metadata, str(hook), "-o", str(output), "-r", str(receipt)]
        capsys.readouterr()
        assert recr.main(["--plan", *args]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["success"]
        assert recr.main(args) == 0
        return plan, output.read_bytes(), receipt.read_bytes()

    expected = build(live)
    # A direct path into the project must retain the same output protections.
    data = repository / "idata"
    storage = data.rename(tmp_path / "data")
    data.symlink_to(storage, target_is_directory=True)
    assert recr.main(["--template", str(sample_elf), str(locate_database(live)), "-o", str(marker)]) == 1
    assert "separate from the Ghidra project" in capsys.readouterr().err
    repository.rename(tmp_path / "offline")
    marker.unlink()
    assert build(str(snapshot)) == expected
    header = tmp_path / "api.h"
    assert recr.main(["--template", str(sample_elf), str(snapshot), "min_int", "-o", str(header)]) == 0
    assert "extern int min_int(int, int);" in header.read_text()
    assert recr.main(["--template", str(sample_elf), str(snapshot), "min_int", "-o", str(snapshot)]) == 1
    assert "separate path" in capsys.readouterr().err
    # Receipts are written in place, so another name for the inode matters.
    linked = tmp_path / "linked.yaml"
    linked.hardlink_to(snapshot)
    assert recr.main([str(sample_elf), str(snapshot), str(hook), "-o", str(output), "-r", str(linked)]) == 1
    assert "receipt must use a separate path" in capsys.readouterr().err
    assert snapshot.read_bytes() == original


def test_snapshot_assembly_helper(project, sample_elf: Path, tmp_path: Path, capsys) -> None:
    selector, _ = project
    snapshot = copyfile(locate_database(selector), tmp_path / "program.gbf")
    hook, helper, output = (tmp_path / name for name in ("hooks.re.c", "helper.re.s", "patched"))
    hook.write_text("extern int add_five(int);\nint @min_int(int a, int b) { return add_five(min_int(a, b)); }")
    helper.write_text("""
        .section .text.add_five,"ax",@progbits
        .globl add_five
        .type add_five, @function
    add_five:
        lea 5(%rdi), %eax
        ret
        .size add_five, .-add_five
        .section .note.GNU-stack,"",@progbits
    """)
    args = [str(sample_elf), str(snapshot), str(hook), str(helper), "-o", str(output)]
    for mode in ("--requirements", "--plan"):
        assert recr.main([mode, *args]) == 0
        report = json.loads(capsys.readouterr().out)
        assert [(h["name"], h["source"]) for h in report["hooks"]] == [("min_int", str(hook))]
        assert list(report["trampolines"]) == ["min_int"]
        assert any(s["name"] == ".text.add_five" and s["permissions"] == "rx" for s in report["sections"])
        assert not output.exists()
    assert recr.main(args) == 0
    assert subprocess.check_output([output], timeout=5) == _expected_output(sample_elf, 5)


def test_invalid_snapshot(tmp_path: Path, capsys) -> None:
    snapshot = tmp_path / "bad.gbf"
    output = tmp_path / "api.h"
    output.write_bytes(b"previous")
    args = ["--template", "program", str(snapshot), "-o", str(output)]
    assert recr.main(args) == 1
    assert str(snapshot) in capsys.readouterr().err
    snapshot.write_bytes(b"invalid GBF")
    assert recr.main(args) == 1
    assert "invalid Ghidra GBF magic" in capsys.readouterr().err
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize("standalone", [False, True])
def test_project_identity(project, sample_elf: Path, tmp_path: Path, capsys, standalone: bool) -> None:
    selector, _ = project
    if standalone:
        selector = str(copyfile(locate_database(selector), tmp_path / "standalone.GBF"))
    source, output, receipt = [tmp_path / name for name in ("hook.re.c", "out", "receipt")]
    source.write_text("int @min_int(int a, int b) { return a; }")
    binary = tmp_path / "sample"
    original = sample_elf.read_bytes()
    binary.write_bytes(original)
    args = [str(binary), selector, str(source), "-o", str(output), "-r", str(receipt)]
    assert recr.main(args) == 0
    output.write_bytes(b"previous")
    receipt.write_bytes(b"receipt")
    binary.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert recr.main(args) == 1
    assert "SHA-256" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == (b"previous", b"receipt")


def test_saved_metadata(project, sample_elf: Path) -> None:
    selector, xml = project
    db = locate_database(selector)
    saved = read_program(db)
    expected = ghidra_xml.parse(str(xml))
    parsed = saved.parsed
    assert parsed.isa == expected.isa == "x86_64"
    assert parsed.image_base == expected.image_base

    def functions(records):
        return sorted((f.name, f.start_address, f.length) for f in records)

    assert functions(parsed.functions) == functions(expected.functions)
    assert sorted((s.function.name, s.ranges) for s in parsed.split_functions) == sorted(
        (s.function.name, s.ranges) for s in expected.split_functions
    )
    actual = read_exports(sample_elf, db, parsed.functions, saved=saved, split_functions=parsed.split_functions)
    exported = read_exports(sample_elf, xml, expected.functions, split_functions=expected.split_functions)
    # 11.x records explicit return storage for main, which XML omits.
    # On this LP64 fixture the database resolves size_t to its underlying type.
    declarations = {}
    for entry, text in exported.function_declarations.items():
        if entry[0] == "main" and saved.functions[saved.signatures[entry]]["Flags"] & 0x08:
            assert entry not in actual.function_declarations
            continue
        declarations[entry] = text.replace("size_t", "unsigned long")
    assert actual.function_declarations == declarations
    assert actual.addresses["min_int"] <= actual.references
    assert actual.local_jumps == saved.local_jumps
    assert actual.local_jumps.isdisjoint(actual.references)
    assert actual.local_jumps | actual.references >= saved.references
    assert actual.target == exported.target


def test_saved_external_boundary(project, sample_elf: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    selector, _ = project
    saved = read_program(locate_database(selector))
    key = next(k for (name, _), k in saved.signatures.items() if name == "min_int")
    entry = saved.symbols[key]["Address"]
    rows = Database.rows
    length = 1

    def with_external(db, table, versions):
        records = rows(db, table, versions)
        if table == "Memory Blocks":
            records[-1] = {"Name": "EXTERNAL", "Permissions": 6, "Start Address": entry - 1, "Length": length}
        return records

    monkeypatch.setattr(Database, "rows", with_external)
    hook, binary, receipt = [tmp_path / name for name in ("hook.re.c", "out", "receipt")]
    hook.write_text("int @min_int(int a, int b) { return a; }")
    args = [str(sample_elf), selector, str(hook), "-o", str(binary), "-r", str(receipt)]
    assert recr.main(args) == 0
    before = binary.read_bytes(), receipt.read_bytes()
    length = 2
    assert recr.main(args) == 1
    assert "hook 'min_int' must match exactly one original function, found 0" in capsys.readouterr().err
    assert (binary.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("standalone", [False, True])
def test_saved_raw(project, sample_elf: Path, tmp_path: Path, capsys, standalone: bool) -> None:
    selector, _ = project
    if standalone:
        selector = str(copyfile(locate_database(selector), tmp_path / "standalone.gbf"))
    image = tmp_path / "raw"
    image.write_bytes(sample_elf.read_bytes())
    manifest = tmp_path / "raw.yaml"
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=0x400000, file_offset=0, length=image.stat().st_size)],
    }))
    args = ["--template", str(manifest), selector, "min_*"]
    assert recr.main(args) == 0
    header = (tmp_path / "raw.h").read_text()
    assert "min_int(" in header and "main(" not in header
    image.write_bytes(image.read_bytes() + b"x")
    assert recr.main(args) == 1
    assert "SHA-256" in capsys.readouterr().err
    assert (tmp_path / "raw.h").read_text() == header


def test_saved_outputs(project, sample_elf: Path, capsys) -> None:
    selector, _ = project
    marker = Path(selector.partition("@")[2])
    for path in (marker, marker.with_suffix(".rep") / "recr.h"):
        assert recr.main(["--template", str(sample_elf), selector, "-o", str(path)]) == 1
        assert "separate from the Ghidra project" in capsys.readouterr().err


def test_branching_replacement(project, sample_elf: Path, tmp_path: Path, capsys) -> None:
    selector, xml = project
    source = tmp_path / "hook.re.c"
    source.write_text("int @divide_safe(int a, int b) { return a; }")
    binary = tmp_path / "out"
    receipt = tmp_path / "receipt"
    args = [str(source), "-o", str(binary), "-r", str(receipt)]
    assert recr.main([str(sample_elf), str(xml), *args]) == 0
    # divide_safe(42, 6) and divide_safe(1, 0) now contribute 42 + 1.
    expected = _expected_output(sample_elf, 42 + 1 - 7)
    assert subprocess.check_output([binary], timeout=5) == expected
    assert recr.main([str(sample_elf), selector, *args]) == 0
    assert subprocess.check_output([binary], timeout=5) == expected
    patched = binary.read_bytes()

    # An explicit manifest entry at the same destination must still protect the body.
    saved = read_program(locate_database(selector))
    f = next(f for f in saved.parsed.functions if f.name == "divide_safe")
    dest = min(a for a in saved.references if f.start_address + 5 <= a < f.start_address + f.length)
    manifest = tmp_path / "raw.yaml"
    manifest.write_text(yaml.safe_dump({
        "binary": str(sample_elf), "isa": "x86_64", "entry_points": [dest],
        "regions": [dict(start_address=0x400000, file_offset=0, length=sample_elf.stat().st_size)],
    }))
    before = receipt.read_bytes()
    assert recr.main([str(manifest), selector, *args]) == 1
    assert f"reference into replacement body of 'divide_safe' at {dest:#x}" in capsys.readouterr().err
    assert binary.read_bytes() == patched and receipt.read_bytes() == before


def test_saved_entry_target(project, sample_elf: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    selector, _ = project
    saved = read_program(locate_database(selector))
    fn = next(f for f in saved.parsed.functions if f.name == "min_int")
    monkeypatch.setattr(recr, "read_program", lambda path: saved)
    hook, binary, receipt = [tmp_path / name for name in ("hook.re.c", "out", "receipt")]
    hook.write_text("int @@min_int(int a, int b) { return a; }")
    args = [str(sample_elf), selector, str(hook), "-o", str(binary), "-r", str(receipt)]
    start = fn.start_address
    if Binary(sample_elf).read(start, 4) == bytes.fromhex("f3 0f 1e fa"):
        start += 4
    saved.local_jumps.add(start)
    assert recr.main(args) == 0
    binary.write_bytes(b"original")
    receipt.write_bytes(b"old")
    saved = read_program(locate_database(selector))
    saved.local_jumps.add(start + 1)
    assert recr.main(args) == 1
    assert "reference into its entry window" in capsys.readouterr().err
    assert (binary.read_bytes(), receipt.read_bytes()) == (b"original", b"old")


def test_overlay_project_exports(sample_elf: Path, tmp_path: Path, capsys) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    copyfile(Path(__file__).parent / "ghidra_scripts/ExportGhidraXml.java", scripts / "ExportGhidraXml.java")
    entry = Binary(sample_elf).symbol_address("min_int")
    (scripts / "AddOverlay.java").write_text("""
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.AddressSet;
import ghidra.program.model.symbol.SourceType;

public class AddOverlay extends GhidraScript {
    @Override
    public void run() throws Exception {
        var block = currentProgram.getMemory().createInitializedBlock(
            "bank1", toAddr(getScriptArgs()[0]), 6, (byte)0x90, monitor, true);
        block.setExecute(true);
        currentProgram.getFunctionManager().createFunction("bank_handler", block.getStart(),
            new AddressSet(block.getStart(), block.getEnd()), SourceType.USER_DEFINED);
    }
}
""")
    xml = tmp_path / "banks.xml"
    headless = Path(os.environ.get("GHIDRA_HOME", "~/opt/ghidra")).expanduser() / "support/analyzeHeadless"
    subprocess.run([
        headless, tmp_path, "banks", "-import", sample_elf, "-noanalysis", "-scriptPath", scripts,
        "-postScript", "AddOverlay.java", f"{entry:x}", "-postScript", "ExportGhidraXml.java", xml,
    ], check=True)
    selector = f"sample@{tmp_path}/banks.gpr"
    db = copyfile(locate_database(selector), tmp_path / "banks.gbf")
    for parsed in (ghidra_xml.parse(str(xml)), read_program(db).parsed):
        assert (entry, entry + 6, "bank1") in parsed.overlay_ranges
        assert ("bank_handler", entry) in parsed.overlay_functions
        assert ("min_int", entry) in parsed.overlay_functions
    for metadata in (str(xml), selector, str(db)):
        assert recr.main(["--inspect", "--json", str(sample_elf), metadata, "bank_handler"]) == 0
        row, = json.loads(capsys.readouterr().out)["entries"]
        assert row["normal_error"]["reason"] == row["forced_error"]["reason"] == "ghidra-overlay"
