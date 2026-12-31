"""Check corpus coverage and the distinction between candidates and rewrites."""

from __future__ import annotations

from pathlib import Path
import struct

from elftools.elf.elffile import ELFFile
import pytest

from binary.binary import Binary
from binary.raw import RawBinary, Region
from ir import Function
from isa import ISA_REGISTRY
from test.e2e import audit_outlining
from test.e2e.audit_outlining import _compiler_opportunities, audit_family, required_families
from test.e2e.outline_corpus import (
    SPACE, TARGETS, _check_float_results, assembly, families, run_original, target_for, verify_abi,
)
from test.powerpc_toolchain import assemble
from uplifter import Uplifter


def test_audit_variants_cover_the_registry() -> None:
    assert set(ISA_REGISTRY) <= TARGETS.keys()
    assert {t.isa for t in TARGETS.values()} == set(ISA_REGISTRY)
    for isa in ("ppc64", "ppc64le"):
        variant = TARGETS[f"{isa}_elfv1"]
        assert (variant.isa, variant.abi) == (isa, "elfv1")
    for isa, base in (("riscv32", "ilp32"), ("riscv64", "lp64")):
        assert {t.abi for t in TARGETS.values() if t.isa == isa} == {base, base + "f", base + "d"}
    for isa in ("cortex_m4", "cortex_m7", "cortex_m33", "armv7a", "armv7a_thumb"):
        assert {t.abi for t in TARGETS.values() if t.isa == isa} == {"soft", "softfp", "hard"}


@pytest.mark.parametrize("name", TARGETS)
def test_registered_target_has_paired_controls(name):
    target = target_for(name)
    cases = families(target)
    assert required_families(name) <= cases.keys()
    source = assembly(target, 4)
    for family in cases:
        if not family.startswith(("live_", "restore_")) and (family != "bare" or family in required_families(name)):
            assert "live_" + family in cases
            if name.startswith("riscv"):
                assert "live_return_" + family in cases
                if family != "bare":
                    assert "restore_" + family in cases
        for i in range(3):
            assert source.count(f"\n{family}_{i}_begin:\n") == source.count(f"\n{family}_{i}_end:\n") == 1


@pytest.mark.parametrize("isa,little", [("ppc64", False), ("ppc64le", True)])
def test_elfv1_audit_executes_descriptors_and_outlines_code(
    isa: str, little: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(audit_outlining, "BUILD", tmp_path)
    name = f"{isa}_elfv1"
    rows = audit_outlining.audit(name)
    directory = tmp_path / name
    original, rewritten = (directory / f for f in ("original", "rewritten"))
    for wrong in (isa, "ppc64_elfv1" if little else "ppc64le_elfv1"):
        with pytest.raises(ValueError, match="expected PowerPC target"):
            verify_abi(original, wrong)
    with original.open("rb") as stream:
        elf = ELFFile(stream)
        assert (elf.header.e_machine, elf.elfclass, elf.little_endian) == ("EM_PPC64", 64, little)
        assert elf.header.e_type == "ET_EXEC" and not any(elf.iter_segments("PT_DYNAMIC"))
        assert elf.header.e_flags == 1
        opd = elf.get_section_by_name(".opd")
        text = elf.get_section_by_name(".text")
        # The entry and each function pointer select a 24-byte descriptor.
        # Read every code address independently of the audit's symbol lookup.
        entry = elf.header.e_entry - opd["sh_addr"]
        assert 0 <= entry < opd["sh_size"] and entry % 24 == 0
        records = list(struct.iter_unpack("<QQQ" if little else ">QQQ", opd.data()))
        assert len({toc for _, toc, _ in records}) == 1
        for address, toc, env in records:
            assert text["sh_addr"] <= address < text["sh_addr"] + text["sh_size"]
            assert address % 4 == 0 and toc and env == 0
        assert Binary(rewritten).read(opd["sh_addr"], opd["sh_size"]) == opd.data()
        symbols = elf.get_section_by_name(".symtab")
        for family in ("direct", "indirect", "recursive", "O2", "Os", "pic"):
            row, = [r for r in rows if r["family"] == family]
            assert row["rewritten"] > 0 and row["local_entries"] == 0
            for i in range(3):
                symbol, = symbols.get_symbol_by_name(f"{family}_{i}")
                assert elf.get_section(symbol["st_shndx"]).name == ".opd"


@pytest.mark.parametrize("name,wrong", [
    ("cortex_m4_hard", "cortex_m4_softfp"), ("cortex_m7_sp_softfp", "cortex_m7_softfp"),
    ("armv7a_thumb_softfp", "armv7a_thumb"), ("riscv32_ilp32f", "riscv32"),
    ("riscv64_lp64", "riscv64_lp64f"),
])
def test_audit_rejects_wrong_float_abi(name: str, wrong: str, tmp_path: Path) -> None:
    original, _, output = run_original(tmp_path, name, target_for(name))
    with pytest.raises(ValueError, match="ABI"):
        verify_abi(original, wrong)
    corrupt = bytearray(output)
    corrupt[-1] ^= 1
    with pytest.raises(ValueError, match="floating-point arguments"):
        _check_float_results(corrupt)


@pytest.mark.parametrize("count,profitable", [(0, False), (1, True)])
def test_audit_distinguishes_protection_and_profitability(tmp_path, count, profitable):
    # Redirecting a lone BLR breaks even. Adding one word pays for sharing.
    ops = "\n".join(f"addi 3,3,{i}" for i in range(1, count + 1))
    site = assemble(tmp_path, "ppc64le", f"mflr 0\n{ops}\nblr")
    path = tmp_path / "image"
    path.write_bytes(bytes(SPACE) + site * 3)
    base = 0x40000
    image = RawBinary(path, [Region(base, 0, path.stat().st_size, 5)])
    up = Uplifter("ppc64le", image)
    functions = []
    for i in range(3):
        offset = SPACE + len(site) * i
        fn = Function(f"O2_{i}", offset, base + offset, len(site))
        up.uplift_function(fn)
        functions.append(fn)
    assert _compiler_opportunities(functions, up.isa) == (3 if profitable else 0)
    protected = functions[-1].start_address
    row = audit_family(up, "O2", {}, base, {protected: 8})
    assert row["eligible"] == 2 and row["local_entries"] == row["protected_local_entries"] == 1
    assert row["compiler_candidates"] == (2 if profitable else 0)
    assert row["rewritten"] == int(profitable)
    assert row["net_bytes"] == (4 if profitable else 0)
    assert image.read(protected, len(site)) == site
