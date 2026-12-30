"""RISC-V address recovery across mappings and logical right shifts."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest
import yaml

from binary.binary import Binary
from binary.raw import RawBinary, Region
from codezip import main
from isa import create_isa
from isa.riscv import native_references, references
from test.isa.riscv_assembly import assemble, binutils, text_bytes
from test.test_recr_riscv import _qemu_command


@pytest.fixture(params=["python", "native"], autouse=True)
def scanner(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    if request.param == "python":
        monkeypatch.setattr(references, "_NATIVE_MIN_BYTES", 1 << 63)
        yield
        return

    scan = native_references.scan
    batches = 0

    def required(*args):
        nonlocal batches
        result = scan(*args)
        assert result is not None
        batches += 1
        return result

    monkeypatch.setattr(native_references, "scan", required)
    monkeypatch.setattr(references, "_NATIVE_MIN_BYTES", 0)
    yield
    assert batches


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("init,use", [
    ("auipc gp,0x20; addi gp,gp,256", "jalr zero,32(gp)"),
    ("nop", "lui t0,0x300; srli t0,t0,4; jalr zero,288(t0)"),
    ("lui gp,0x301; addi gp,gp,0", "srli t0,gp,4; jalr zero,32(t0)"),
], ids=["gp", "srli", "gp-srli"])
def test_cli_keeps_indirect_jump_target(tmp_path: Path, xlen: int, init: str, use: str):
    _check_jump(tmp_path, xlen, init, use)


@pytest.mark.parametrize("xlen,op", [
    (bits, op) for bits in (32, 64) for op in ("sh1add", "sh2add", "sh3add")
] + [(64, op) for op in ("add.uw", "sh1add.uw", "sh2add.uw", "sh3add.uw", "slli.uw")])
def test_zba_jump_target(tmp_path: Path, xlen: int, op: str) -> None:
    shift = int(op[2]) if op.startswith("sh") else 1 if op == "slli.uw" else 0
    calculate = "slli.uw t1,t1,1; add t0,t1,t0" if op == "slli.uw" else f"{op} t0,t1,t0"
    # No other instruction or data word names the destination.
    use = f"lui t0,0x30; li t1,{256 >> shift}; {calculate}; jalr zero,33(t0)"
    _check_jump(tmp_path, xlen, "nop", use, "_zba")


def _check_jump(tmp_path: Path, xlen: int, init: str, use: str, extensions: str = "") -> None:
    obj = assemble(tmp_path, xlen, f"""
        .option norvc
        .global _start
    _start:
        {init}
        j dispatch
        .section .use,"ax"
    dispatch:
        {use}
        .section .targets,"ax"
        .org 0x120
        li a0,42
        li a7,93
        ecall
        ret
        nop
        ret
    """, extensions)
    script = tmp_path / "layout.ld"
    script.write_text("""
        PHDRS { init PT_LOAD FLAGS(5); use PT_LOAD FLAGS(5); targets PT_LOAD FLAGS(5); }
        SECTIONS {
            .text 0x10000 : { *(.text) } :init
            .use 0x20000 : { *(.use) } :use
            .targets 0x30000 : { *(.targets) } :targets
        }
    """)
    original, output = tmp_path / "original", tmp_path / "rewritten"
    binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", "-s", "-T", str(script),
             "-e", "_start", "-o", str(original), str(obj))
    image = Binary(original)
    assert image.symbol_address("__global_pointer$") is None
    assert [start for start, _ in image.mapped_ranges()] == [0x10000, 0x20000, 0x30000]
    assert subprocess.run(_qemu_command(original, xlen), timeout=10).returncode == 42

    # Only the two destinations are exported. The jump must be found by the scan.
    manifest, receipt = tmp_path / "input.yaml", tmp_path / "receipt.yaml"
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{xlen}", functions={
        "live": dict(start_address=0x30120, length=16, file_offset=-1),
        "unused": dict(start_address=0x30130, length=8, file_offset=-1),
    })))
    assert main([str(original), str(manifest), "-o", str(output), "--receipt", str(receipt)]) == 0
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [{"address": 0x30130, "length": 8, "permissions": "rx"}],
    }
    expected = bytearray(original.read_bytes())
    offset = image.virtual_to_file(0x30130)
    expected[offset:offset + 8] = b"\xff" * 8
    assert output.read_bytes() == expected
    assert subprocess.run(_qemu_command(output, xlen), timeout=10).returncode == 42
    _, length = image.mapped_ranges()[1]
    refs = create_isa(f"riscv{xlen}").iter_address_references(
        image, 0x20000, 0x20000 + length, {0x30120, 0x30130},
    )
    assert list(refs) == [(0x20000 + length - 4, 0x30120)]


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("gap", [0, 2])
def test_gp_candidates_across_mappings(tmp_path: Path, xlen: int, gap: int):
    data = text_bytes(assemble(tmp_path, xlen, """
        .option norvc
        auipc gp,3
        addi gp,gp,-32
        jalr zero,32(gp)
        lui gp,0x6
        addi gp,gp,-32
    """))
    path = tmp_path / "gp.bin"
    path.write_bytes(data)
    regions = [Region(0x1000, 0, 8, 5), Region(0x2000, 8, 4, 5),
               Region(0x3000, 12, 4, 5), Region(0x3004 + gap, 16, 4, 5)]
    image = RawBinary(path, regions, {"__global_pointer$": 0x4fe0})
    backend = create_isa(f"riscv{xlen}")

    def hits() -> set[tuple[int, int]]:
        targets = {0x4000, 0x5000, 0x6000, 0x7000}
        return set(backend.iter_address_references(image, 0x2000, 0x2004, targets))

    expected = {(0x2000, 0x5000)}
    if not gap:
        expected.add((0x2000, 0x6000))
    assert hits() == expected | {(0x2000, 0x4000)}
    other = RawBinary(path, regions)
    assert set(backend.iter_address_references(other, 0x2000, 0x2004, {0x5000})) == set()
    assert hits() == expected | {(0x2000, 0x4000)}
    image.write(0x1000, text_bytes(assemble(tmp_path, xlen, "auipc gp,6")))
    assert hits() == expected | {(0x2000, 0x7000)}


@pytest.mark.parametrize("xlen,shift,expected", [
    (32, "srli s0,s0,4", 0x0fffffff),
    (64, "srli s0,s0,4", 0x0fffffffffffffff),
    (64, "srli s0,s0,63", 1),
    (64, "srliw s0,s0,4", 0x0fffffff),
    (64, "srliw s0,s0,0", 0xffffffffffffffff),
    (32, ".option rvc; c.srli s0,31", 1),
    (64, ".option rvc; c.srli s0,63", 1),
    (32, "srai s0,s0,4", None),
    (64, ".option rvc; c.srai s0,4", None),
    (32, ".word 0x02045413", None),  # SRLI with shamt=32 is reserved on RV32.
    (32, ".word 0x0044541b", None),  # SRLIW is RV64-only.
    (64, ".word 0x0204541b", None),  # SRLIW has a five-bit shift count.
    (32, ".2byte 0x9005", None),    # C.SRLI with shamt=33 is reserved for custom use.
])
def test_logical_right_shift(tmp_path: Path, xlen: int, shift: str, expected: int | None):
    data = text_bytes(assemble(tmp_path, xlen, f".option norvc\nli s0,-1\n{shift}"))
    path = tmp_path / "shift.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    targets = {0, 1, 0x7fffffff, 0x0fffffff, 0xffffffff, 0x0fffffffffffffff, 0xffffffffffffffff}
    refs = create_isa(f"riscv{xlen}").iter_address_references(image, 0x1000, 0x1000 + len(data), targets)
    assert {target for pc, target in refs if pc == 0x1004} == (set() if expected is None else {expected})


@pytest.mark.parametrize("xlen,op,expected", [
    (32, "sh3add t0,t0,t1", 1),
    (64, "sh3add t0,t0,t1", 1),
    (64, "sh3add.uw t0,t0,t1", 0x800000001),
    (64, "add.uw t0,t0,t1", 0x100000008),
    (64, "slli.uw t0,t0,32", 0xffffffff00000000),
    (64, "slli.uw t0,t0,63", 0x8000000000000000),
    (32, ".word 0x2062a2bb", None),  # RV64 SH1ADD.UW
    (32, ".word 0x0a02929b", None),  # RV64 SLLI.UW
    (64, ".word 0x2062b2b3", None),  # reserved funct3
])
def test_zba_widths(tmp_path: Path, xlen: int, op: str, expected: int | None) -> None:
    data = text_bytes(assemble(tmp_path, xlen, f".option norvc\nli t0,-1; li t1,9; {op}", "_zba"))
    path = tmp_path / "zba.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    targets = {0, 1, 7, 8, 0x1ffffffff, 0x100000008, 0x800000001, 0xffffffff00000000, 0x8000000000000000}
    refs = create_isa(f"riscv{xlen}").iter_address_references(image, 0x1000, 0x1000 + len(data), targets)
    assert {target for pc, target in refs if pc == 0x1008} == (set() if expected is None else {expected})
