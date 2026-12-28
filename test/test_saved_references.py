"""Merge saved GBF references with the independent compaction scan."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess

import pytest
import yaml

import recr
from binary.binary import Binary
from ir import Address, Function, Reference
from parsers import ghidra_db
from recompiler import compaction_cache
from recompiler.raw import read_raw_input
from test.test_ghidra_db import ABS, REL, BODY, Tables, _jump


@pytest.fixture
def program(tmp_path: Path, monkeypatch):
    # Only the binary points at 'scanned'. No instruction or pointer refers to 'saved'.
    image = (b"\x90" * 31 + b"\xc3") * 3 + (0x100020).to_bytes(8, "little") + bytes(56)
    (tmp_path / "fw").write_bytes(image)
    manifest = tmp_path / "fw.yaml"
    manifest.write_text(yaml.safe_dump({
        "binary": "fw", "regions": [dict(start_address=0x100000, length=len(image), file_offset=0)],
    }))
    tables = Tables({
        "Program": {"Language ID": {"Value": "x86:LE:64:default"}, "Image Offset": {"Value": "100000"}},
        "Property Table": {"Program Information.Executable SHA256": {"Value": sha256(image).hexdigest()}},
        "ADDRESS MAP": {0: {"Space Name": "ram", "Segment": 0, "Deleted": False}},
        "Built-in datatypes": {1: {"Name": "int"}},
        "Memory Blocks": {}, "Calling Conventions": {}, "Pointers": {}, "Typedefs": {}, "Arrays": {},
        "Composite Data Types": {}, "Function Definitions": {}, "Data": {}, "Thunk Functions": {},
        "Symbols": {}, "Function Data": {}, BODY: {}, "TO REFS": {},
    })
    for index, name in enumerate(("hooked", "scanned", "saved")):
        entry = REL + index * 32
        tables["Symbols"][index + 1] = {"Name": name, "Address": entry, "Symbol Type": 5, "Namespace": 0}
        tables["Function Data"][index + 1] = {"Flags": 48, "Calling Convention ID": 0, "Return DataType ID": 1}
        tables[BODY][entry] = {"To": entry + 31, "Value": index + 1}
    monkeypatch.setattr(ghidra_db, "Database", lambda _: tables)
    monkeypatch.setattr(recr, "locate_database", lambda _: tmp_path / "db.1.gbf")
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: tmp_path / "cache")
    project = tmp_path / "saved.gpr"
    project.touch()
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @hooked(void) { return 1; }")
    binary, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), f"fw@{project}", str(hook), "-o", str(binary), "-r", str(receipt)]
    return tables, args, binary, receipt


def _ref(source: int) -> dict:
    return {"Ref Data": _jump(REL + source, kind=3), "Number of Refs": 1}


def _no_return_image(program, tmp_path: Path, *, split: bool = True) -> None:
    tables, args, *_ = program
    fw = tmp_path / "fw"
    image = bytearray(fw.read_bytes())
    # write_counts ends in CALL 0x100020, through a PLT stub and an
    # artificial thunk to the external function, as in the wc project.
    if split:
        image[5:7] = b"\xeb\x09"
        tables[BODY][REL]["To"] = REL + 6
        tables[BODY][REL + 16] = {"To": REL + 20, "Value": 1}
    else:
        tables[BODY][REL]["To"] = REL + 20
    image[16:21] = bytes.fromhex("e8 0b 00 00 00")
    image[32:38] = bytes.fromhex("ff 25 5a 00 00 00")
    tables[BODY][REL + 32]["To"] = REL + 37
    fw.write_bytes(image)
    tables["Property Table"]["Program Information.Executable SHA256"]["Value"] = sha256(image).hexdigest()
    tables["Symbols"][1]["Name"] = "write_counts"
    tables["Symbols"][2]["Name"] = ""
    tables["Memory Blocks"][1] = {"Start Address": REL + 0x100, "Flags": 16, "Length": 8}
    for key, address in ((4, REL + 0x100), (5, 5 << 60)):
        tables["Symbols"][key] = dict(tables["Symbols"][2], Address=address, Name="__stack_chk_fail")
        tables["Function Data"][key] = dict(tables["Function Data"][2], Flags=0x24 if key == 5 else 0x20)
    tables["Thunk Functions"] = {2: {"Linked Function ID": 4}, 4: {"Linked Function ID": 5}}
    Path(args[2]).write_text("int @write_counts(void) { return 7; }")


@pytest.mark.parametrize("split", [True, False])
def test_no_return_stub(program, tmp_path: Path, capsys, split: bool) -> None:
    tables, args, binary, receipt = program
    _no_return_image(program, tmp_path, split=split)
    saved = ghidra_db.read_program(tmp_path)
    assert saved.parsed.noreturn_entries == {0x100020}
    raw = read_raw_input(Path(args[0]), tmp_path / "db.gbf", saved=saved)
    assert not raw.parsed.split_functions
    assert raw.parsed.noreturn_entries == {0x100020}
    args.append("-Werror=invalid-function-extent")
    assert recr.main(args) == 0, capsys.readouterr().err
    before = binary.read_bytes(), receipt.read_bytes()

    # A flag on an intermediate thunk cannot override a returning terminal.
    tables["Function Data"][2]["Flags"] |= 4
    tables["Function Data"][4]["Flags"] |= 4
    tables["Function Data"][5]["Flags"] = 0x20
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "last instruction at 0x100010 falls through to 0x100015" in error
    assert "callee at 0x100020 may be non-returning" in error and "No Return in Ghidra" in error
    assert ("non-contiguous" in error) == split
    assert before == (binary.read_bytes(), receipt.read_bytes())


def test_no_return_compaction_cache(program, tmp_path: Path, capsys) -> None:
    tables, args, binary, receipt = program
    # Change only the terminal function's flag between otherwise identical builds.
    _no_return_image(program, tmp_path, split=False)
    tables["Thunk Functions"] = {}
    tables["Symbols"][2]["Name"] = "stop"
    tables["Function Data"][2]["Flags"] |= 4
    Path(args[2]).write_text("int @saved(void) { return 7; }")
    args.append("-Werror=invalid-function-extent")
    assert recr.main(args) == 0, capsys.readouterr().err
    before = binary.read_bytes(), receipt.read_bytes()
    tables["Function Data"][2]["Flags"] &= ~4
    assert recr.main(args) == 1
    assert "callee at 0x100020 may be non-returning" in capsys.readouterr().err
    assert before == (binary.read_bytes(), receipt.read_bytes())


def test_live_gap_diagnostic(program, tmp_path: Path, capsys) -> None:
    tables, args, binary, receipt = program
    _no_return_image(program, tmp_path)
    fw = tmp_path / "fw"
    data = bytearray(fw.read_bytes())
    data[10:13] = bytes.fromhex("48 89 c8")
    fw.write_bytes(data)
    tables["Property Table"]["Program Information.Executable SHA256"]["Value"] = sha256(data).hexdigest()
    binary.write_bytes(b"original")
    receipt.write_bytes(b"receipt")
    for options in (args, ["--plan", *args]):
        assert recr.main(options) == 1
        error = capsys.readouterr().err
        assert "gap [0x100007, 0x100010)" in error and "0x10000a" in error and "NOP" in error
        assert (binary.read_bytes(), receipt.read_bytes()) == (b"original", b"receipt")
    header = tmp_path / "api.h"
    assert recr.main(["--template", *args[:2], "write_counts", "-o", str(header)]) == 0
    assert "extern int write_counts(void);" in header.read_text()


def _switch(source: int, flags: int = 0x20, kind: int = 6) -> bytes:
    # RefListV0 switch destinations use the mnemonic operand (-1).
    return _jump(source, flags, kind)[:-1] + b"\xff"


@pytest.mark.parametrize("padding", [True, False])
def test_wc_switch_records(program, tmp_path: Path, padding: bool) -> None:
    tables, args, *_ = program
    # Ghidra 12.2 TO REFS records for the first switch in Debian wc 9.7.
    # The default case is reached by both the bounds check and the dispatch.
    tables["TO REFS"] = {
        REL + 0x4e40: {"Ref Data": bytes.fromhex("2000000000004e2d020200 2000000000004e3a2006ff"),
                       "Number of Refs": 2},
        REL + 0x4e98: {"Ref Data": bytes.fromhex("2000000000004e3a2206ff"), "Number of Refs": 1},
    }
    # Minimal body at the original branch addresses, with one three-byte gap.
    image = bytearray(b"\x90" * 0x4e98 + b"\xc3")
    image[0x4e2d:0x4e2f] = b"\x77\x11"
    image[0x4e3a:0x4e3d] = b"\x3e\xff\xe1"
    image[0x4e3d:0x4e40] = bytes.fromhex("0f 1f 00" if padding else "48 89 c8")
    (tmp_path / "fw").write_bytes(image)
    tables["Property Table"]["Program Information.Executable SHA256"]["Value"] = sha256(image).hexdigest()
    tables["Symbols"] = {1: dict(tables["Symbols"][1], Address=REL + 0x4e20, Name="wc")}
    tables["Function Data"] = {1: tables["Function Data"][1]}
    tables[BODY] = {
        REL + 0x4e20: {"To": REL + 0x4e3c, "Value": 1},
        REL + 0x4e40: {"To": REL + 0x4e98, "Value": 1},
    }
    manifest = Path(args[0])
    doc = yaml.safe_load(manifest.read_text())
    doc["regions"][0]["length"] = len(image)
    manifest.write_text(yaml.safe_dump(doc))
    saved = ghidra_db.read_program(tmp_path)
    assert saved.reference_sources == {0x104e40: {0x104e2d, 0x104e3a}, 0x104e98: {0x104e3a}}
    raw = read_raw_input(manifest, tmp_path / "db.gbf", saved=saved)
    if padding:
        assert raw.parsed.functions[0].alignment_gaps == ((0x104e3d, 0x104e40),)
        assert raw.exports.local_jumps == {0x104e40, 0x104e98}
        assert not raw.exports.references
    else:
        assert raw.parsed.split_functions[0].function.name == "wc"
        assert not raw.exports.local_jumps
        assert raw.exports.references == {0x104e20, 0x104e40, 0x104e98}


def _split_image(tables: Tables, tmp_path: Path) -> None:
    image = bytearray((tmp_path / "fw").read_bytes())
    for index in (0, 2):
        start = index * 32
        # A conditional jump and a computed jump share the first case.
        image[start + 5:start + 9] = bytes.fromhex("74 09 ff e0")
        tables[BODY][REL + start]["To"] = REL + start + 8
        tables[BODY][REL + start + 16] = {"To": REL + start + 31, "Value": index + 1}
    (tmp_path / "fw").write_bytes(image)
    tables["Property Table"]["Program Information.Executable SHA256"]["Value"] = sha256(image).hexdigest()


@pytest.mark.parametrize("kind", ["direct", "computed", "both"])
def test_rejoined_references(program, tmp_path: Path, capsys, kind: str) -> None:
    tables, args, binary, receipt = program
    _split_image(tables, tmp_path)
    refs = tables["TO REFS"]
    for offset in (0, 64):
        edges = []
        if kind != "computed":
            edges.append(_jump(REL + offset + 5, kind=2))
        if kind != "direct":
            edges.append(_switch(REL + offset + 7))
        refs[REL + offset + 16] = {"Ref Data": b"".join(edges), "Number of Refs": len(edges)}
    saved = ghidra_db.read_program(tmp_path)
    raw = read_raw_input(Path(args[0]), tmp_path / "db.gbf", saved=saved)
    assert not raw.parsed.split_functions
    assert raw.exports.target.isa == "x86_64"
    assert raw.exports.local_jumps == {0x100010, 0x100050}
    assert not raw.exports.references
    # Computed branches still need their destinations during compaction.
    assert saved.seed_references(raw.parsed.functions, 0) == (
        set() if kind == "direct" else {0x100000, 0x100040}
    )
    assert saved.references == {0x100010, 0x100050}

    Path(args[2]).write_text("int @@hooked(void) { return 7; }")
    assert recr.main(args) == 0, capsys.readouterr().err
    before = binary.read_bytes(), receipt.read_bytes()
    refs[REL + 16]["Ref Data"] += _jump(REL + 32)
    refs[REL + 16]["Number of Refs"] += 1
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "reference into replacement body of 'hooked' at 0x100010" in error
    assert "unconditional jump from 0x100020" in error and "'scanned'" in error
    if kind != "direct":
        assert "computed jump from 0x100007" in error
    assert (binary.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("extra", [
    _jump(REL + 5, kind=3), _jump(REL + 5, kind=101), _switch(REL + 7, kind=8),
    _switch(REL + 7, flags=0x21), _switch(REL + 32), _switch(REL + 9), _switch(5 << 60), b"", None,
])
def test_mixed_switch_references(program, tmp_path: Path, extra: bytes | None) -> None:
    tables, args, *_ = program
    _split_image(tables, tmp_path)
    tables["TO REFS"] = {
        REL + 16: {"Ref Data": _switch(REL + 7), "Number of Refs": 1},
        ABS + 0x100010: {"Ref Data": extra, "Number of Refs": 1},
    }
    saved = ghidra_db.read_program(tmp_path)
    raw = read_raw_input(Path(args[0]), tmp_path / "db.gbf", saved=saved)
    assert raw.exports.references == {0x100010}
    assert not raw.exports.local_jumps


@pytest.mark.parametrize("flags, kind", [(2, 6), (0x22, 6), (0x20, 12)])
def test_contiguous_switch(program, tmp_path: Path, flags: int, kind: int) -> None:
    tables, args, *_ = program
    edge = _switch(REL + 7, flags, kind)
    for data, count, local in (
        (edge, 1, True),
        (_jump(REL + 5, kind=3) + edge, 2, False),
        (edge + _jump(REL + 5, kind=3), 2, False),
        (edge + b"x", 1, False),
        (edge, 2, False),
    ):
        tables["TO REFS"] = {REL + 16: {"Ref Data": data, "Number of Refs": count}}
        saved = ghidra_db.read_program(tmp_path)
        raw = read_raw_input(Path(args[0]), tmp_path / "db.gbf", saved=saved)
        assert raw.exports.local_jumps == ({0x100010} if local else set())
        assert raw.exports.references == (set() if local else {0x100010})


def test_rejoined_jump_boundaries(program, tmp_path: Path) -> None:
    tables, args, *_ = program
    _split_image(tables, tmp_path)
    # Joining only the lowest body appends it after the two higher functions.
    del tables[BODY][REL + 80]
    tables["TO REFS"] = {
        REL + 16: {"Ref Data": _switch(REL + 7), "Number of Refs": 1},
        REL + 32: {"Ref Data": _switch(REL + 31), "Number of Refs": 1},
        REL + 73: {"Ref Data": _switch(REL + 71), "Number of Refs": 1},
    }
    saved = ghidra_db.read_program(tmp_path)
    raw = read_raw_input(Path(args[0]), tmp_path / "db.gbf", saved=saved)
    assert raw.exports.local_jumps == {0x100010}
    assert raw.exports.references == {0x100020, 0x100049}


def test_switch_entry_and_manifest(program, tmp_path: Path, capsys) -> None:
    tables, args, binary, receipt = program
    _split_image(tables, tmp_path)
    Path(args[2]).write_text("int @@hooked(void) { return 1; }")
    record = {"Ref Data": _switch(REL + 7, flags=0x22), "Number of Refs": 1}
    tables["TO REFS"] = {REL + 16: record}
    assert recr.main(args) == 0, capsys.readouterr().err
    before = binary.read_bytes(), receipt.read_bytes()
    tables["TO REFS"][REL + 1] = record
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "reference into its entry window" in error and "computed jump from 0x100007" in error
    del tables["TO REFS"][REL + 1]
    manifest = Path(args[0])
    doc = yaml.safe_load(manifest.read_text())
    manifest.write_text(yaml.safe_dump(dict(doc, entry_points=[0x100010])))
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "reference into replacement body" in error and "manifest entry" in error
    assert (binary.read_bytes(), receipt.read_bytes()) == before


def test_rejoined_pie_switch(program, tmp_path: Path, capsys) -> None:
    tables, args, binary, receipt = program
    asm, elf = tmp_path / "test.s", tmp_path / "wc"
    asm.write_text("""
        .text
        .global _start
    _start:
        call hooked
        mov %eax, %edi
        mov $60, %eax
        syscall
        ret
    hooked:
        lea tail(%rip), %rax
        xor %ecx, %ecx
    direct:
        jne tail
    dispatch:
        jmp *%rax
    pad:
        .fill 8, 1, 0x90
    tail:
        mov $3, %eax
        ret
    finish:
        ret
    """)
    subprocess.run(["gcc", "-nostdlib", "-pie", asm, "-o", elf], check=True)
    image = Binary(elf)
    start, direct, dispatch, pad, tail, end = (
        image.symbol_address(name) for name in ("hooked", "direct", "dispatch", "pad", "tail", "finish")
    )
    assert image.read(dispatch, 2) == b"\xff\xe0"
    tables["Symbols"] = {1: dict(tables["Symbols"][1], Address=REL + start)}
    tables["Function Data"] = {1: tables["Function Data"][1]}
    tables[BODY] = {
        REL + start: {"To": REL + pad - 1, "Value": 1},
        REL + tail: {"To": REL + end - 1, "Value": 1},
    }
    tables["Property Table"]["Program Information.Executable SHA256"]["Value"] = sha256(elf.read_bytes()).hexdigest()
    tables["TO REFS"] = {
        REL + tail: {"Ref Data": _jump(REL + direct, kind=2) + _switch(REL + dispatch), "Number of Refs": 2},
    }
    args[0] = str(elf)
    Path(args[2]).write_text("int @@hooked(void) { return 7; }")
    assert subprocess.run([elf]).returncode == 3
    assert recr.main(args) == 0, capsys.readouterr().err
    assert subprocess.run([binary]).returncode == 7
    assert binary.stat().st_size == elf.stat().st_size
    before = binary.read_bytes(), receipt.read_bytes()
    tables["TO REFS"][ABS + 0x100000 + tail] = {"Ref Data": _switch(REL + end), "Number of Refs": 1}
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert f"reference into replacement body of 'hooked' at {tail:#x}" in error
    assert f"computed jump from {end:#x}" in error and f"conditional jump from {direct:#x}" in error
    assert (binary.read_bytes(), receipt.read_bytes()) == before


def test_merge_sources_and_bias(program, tmp_path: Path) -> None:
    tables, *_ = program
    refs = tables["TO REFS"]
    refs[REL + 0x40] = _ref(0x20)
    refs[REL + 0x41] = {"Ref Data": None}
    refs[REL + 0x42] = {"Ref Data": _jump(REL + 0x43), "Number of Refs": 1}
    refs[REL + 0x60] = _ref(0x35)
    saved = ghidra_db.read_program(tmp_path)
    fn = Function("saved", 0, 0x40, 32)
    other = Reference(Address.absolute(0x23), Address.absolute(0x40))
    fn.incoming_references.append(other)
    for _ in range(2):
        assert saved.seed_references([fn], 0x100000) == {0x40}
    assert fn.incoming_references == [
        other, Reference(Address.absolute(0x20), Address.absolute(0x40)),
        Reference(Address.unknown_nonlocal(), Address.absolute(0x41)),
    ]


def test_saved_and_scanned_compaction(program, monkeypatch) -> None:
    tables, args, binary, receipt = program
    refs = tables["TO REFS"]
    scan = recr.Uplifter.build_xrefs
    incoming = {}

    def capture(self, **kwargs):
        scan(self, **kwargs)
        incoming.update((f.name, f.incoming_references) for f in self.function_map.values())

    monkeypatch.setattr(recr.Uplifter, "build_xrefs", capture)
    assert recr.main(args) == 0
    assert binary.read_bytes()[32:96] == b"\x90" * 31 + b"\xc3" + b"\xff" * 32
    refs[REL + 0x40] = _ref(0x71)
    refs[REL + 0x20] = _ref(0x60)
    refs[REL + 0x20]["Ref Data"] += _jump(REL + 0x72)
    refs[REL + 0x20]["Number of Refs"] = 2
    assert recr.main(args) == 0
    assert binary.read_bytes()[32:96] == (b"\x90" * 31 + b"\xc3") * 2
    assert incoming["saved"] == [Reference(Address.absolute(0x100071), Address.absolute(0x100040))]
    assert sorted(ref.from_.value for ref in incoming["scanned"]) == [0x100060, 0x100072]
    assert recr.main(args) == 0
    assert not any(r["address"] == 0x100040 for r in yaml.safe_load(receipt.read_text())["freed"])


@pytest.mark.parametrize("start, bad, error, cross_region", [
    (0x80, 0x80, "saved Ghidra reference", False),
    (0x48, 0x40, "protected function 'saved'", False),
    (0x48, 0x40, "protected function 'saved'", True),
])
def test_saved_free_boundary(program, capsys, start, bad, error, cross_region) -> None:
    tables, args, binary, receipt = program
    refs = tables["TO REFS"]
    manifest = Path(args[0])
    doc = yaml.safe_load(manifest.read_text())
    if cross_region:
        doc["regions"] = [
            dict(start_address=0x100000, file_offset=0, length=0x48),
            dict(start_address=0x100048, file_offset=0x48, length=0x58),
        ]
    doc["freed"] = [dict(address=0x100000 + start, length=8, permissions="rx")]
    manifest.write_text(yaml.safe_dump(doc))
    refs[REL + start + 8 if start == 0x80 else REL + 0x3f] = _ref(0x76)
    assert recr.main([*args, "--codezipless"]) == 0
    before = binary.read_bytes(), receipt.read_bytes()
    refs[REL + bad] = _ref(0x76)
    assert recr.main([*args, "--codezipless"]) == 1
    assert error in capsys.readouterr().err
    assert before == (binary.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize(("target", "overlap"), [(0x40, 0x49), (0x5f, 0x47)])
@pytest.mark.parametrize("entry", [0x40, 0x41])
def test_saved_split_free_boundary(program, capsys, target, overlap, entry) -> None:
    tables, args, binary, receipt = program
    tables["Symbols"][3]["Address"] = REL + entry
    tables[BODY][REL + 0x40]["To"] = REL + 0x47
    tables[BODY][REL + 0x50] = {"To": REL + 0x5f, "Value": 3}
    tables["TO REFS"][REL + target] = _ref(0x71)
    manifest = Path(args[0])
    doc = yaml.safe_load(manifest.read_text())

    def build(start):
        doc["freed"] = [dict(address=0x100000 + start, length=8, permissions="rx")]
        manifest.write_text(yaml.safe_dump(doc))
        return recr.main([*args, "--codezipless"])

    assert build(0x48) == 0  # The gap itself is available.
    before = binary.read_bytes(), receipt.read_bytes()
    assert build(overlap) == 1
    reason = "referenced split" if entry == 0x40 else "skipped"
    assert f"overlaps {reason} function 'saved'" in capsys.readouterr().err
    assert before == (binary.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("standalone", [False, True], ids=["project", "gbf"])
@pytest.mark.parametrize("name", ["bank", "RAM"])
def test_saved_overlay_boundary(program, tmp_path: Path, capsys, standalone: bool, name: str) -> None:
    tables, args, binary, receipt = program
    if standalone:
        gbf = tmp_path / "standalone.gbf"
        gbf.touch()
        args[1] = str(gbf)
    bank = REL + (1 << 32) + 0x100000
    tables["ADDRESS MAP"][1] = {"Space Name": name, "Segment": 0, "Deleted": False}
    tables["Overlay Spaces"] = {1: {"Overlay Space Name": name, "Base Space Name": "ram"}}
    block = {"Start Address": bank + 32, "Flags": 5, "Length": 1}
    tables["Memory Blocks"][1] = block
    assert recr.main(args) == 0, capsys.readouterr().err
    before = binary.read_bytes(), receipt.read_bytes()
    block["Start Address"] -= 1
    Path(args[2]).write_text("int @@hooked(void) { return 1; }")
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "Ghidra overlay" in error and name in error and "hooked" in error
    assert (binary.read_bytes(), receipt.read_bytes()) == before
    tables["Overlay Spaces"][1]["Base Space Name"] = "OTHER"
    assert recr.main(args) == 0, capsys.readouterr().err


@pytest.mark.parametrize("overlay_entry", [True, False])
def test_saved_overlay_function(program, tmp_path: Path, capsys, overlay_entry: bool) -> None:
    tables, args, binary, receipt = program
    bank = ABS + (1 << 32) + 0x100060
    tables["ADDRESS MAP"][1] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": "ram"}}
    tables[BODY][bank] = {"To": bank + 1, "Value": 1}
    if overlay_entry:
        tables["Symbols"][1]["Address"] = bank
    assert recr.main(["--inspect", "--json", *args[:2], "hooked"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["normal_error"]["reason"] == row["forced_error"]["reason"] == "ghidra-overlay"
    assert recr.main(args) == 1
    assert "Ghidra overlay" in capsys.readouterr().err
    assert not binary.exists() and not receipt.exists()
    # The other hook and the rest of the saved program remain usable.
    Path(args[2]).write_text("int @scanned(void) { return 3; }")
    assert recr.main(args) == 0, capsys.readouterr().err
    assert binary.read_bytes()[:32] == (tmp_path / "fw").read_bytes()[:32]


def test_saved_other_overlay(program, tmp_path: Path, capsys) -> None:
    tables, args, *_ = program
    bank = ABS + (1 << 32) + 0x100000
    tables["ADDRESS MAP"][1] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": "OTHER"}}
    tables["Symbols"][4] = dict(tables["Symbols"][1], Name="other", Address=bank)
    tables["Function Data"][4] = tables["Function Data"][1]
    tables[BODY][bank] = {"To": bank + 31, "Value": 4}
    parsed = ghidra_db.read_program(tmp_path).parsed
    assert not parsed.skipped_ranges and not parsed.rejected_ghidra_entries
    assert recr.main(args) == 0, capsys.readouterr().err
    Path(args[2]).write_text("int @other(void) { return 1; }")
    assert recr.main(args) == 1
    assert "Ghidra overlay" in capsys.readouterr().err


def test_saved_switch_overlay(program, tmp_path: Path) -> None:
    tables, *_ = program
    tables["Symbols"][3]["Name"] = "caseD_0"
    tables["ADDRESS MAP"][1] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": "ram"}}
    tables["Memory Blocks"][1] = {"Start Address": ABS + (1 << 32) + 0x10005f, "Length": 1}
    assert ghidra_db.read_program(tmp_path).parsed.switch_case_ranges == [(0x100040, 0x100060)]


@pytest.mark.parametrize("field", ["entry", "body"])
def test_saved_overlay_without_block(program, tmp_path: Path, capsys, field: str) -> None:
    tables, args, *_ = program
    bank = ABS + (1 << 32) + 0x10001f
    tables["ADDRESS MAP"][1] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": "ram"}}
    tables["Symbols"][3]["Address"] = bank if field == "entry" else bank + 0x40
    if field == "body":
        tables[BODY][bank] = {"To": bank, "Value": 3}
    assert (0x10001f, 0x100020, "bank") in ghidra_db.read_program(tmp_path).parsed.overlay_ranges
    assert recr.main(args) == 1
    assert "Ghidra overlay" in capsys.readouterr().err
