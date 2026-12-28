"""Check corpus coverage and the distinction between candidates and rewrites."""

from __future__ import annotations

import pytest

from binary.raw import RawBinary, Region
from ir import Function
from isa import ISA_REGISTRY
from test.e2e.audit_outlining import _compiler_opportunities, audit_family, required_families
from test.e2e.outline_corpus import SPACE, assembly, families, target_for
from test.powerpc_toolchain import assemble
from uplifter import Uplifter


@pytest.mark.parametrize("name", ISA_REGISTRY)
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
