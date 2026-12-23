"""Merge saved GBF references with the independent compaction scan."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest
import yaml

import recr
from ir import Address, Function, Reference
from parsers import ghidra_db
from recompiler import compaction_cache
from test.test_ghidra_db import REL, BODY, Tables, _jump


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
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @hooked(void) { return 1; }")
    binary, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), "fw@saved.gpr", str(hook), "-o", str(binary), "-r", str(receipt)]
    return tables, args, binary, receipt


def _ref(source: int) -> dict:
    return {"Ref Data": _jump(REL + source, kind=3), "Number of Refs": 1}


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
def test_saved_split_free_boundary(program, capsys, target, overlap) -> None:
    tables, args, binary, receipt = program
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
    assert "overlaps referenced split function 'saved'" in capsys.readouterr().err
    assert before == (binary.read_bytes(), receipt.read_bytes())
