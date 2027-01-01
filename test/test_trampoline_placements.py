"""Check relocation and placement independently in three-slot free ranges."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest

from binary.permissions import PermissionRange
from binary.raw import RawBinary, Region
from isa import ISA_REGISTRY, create_isa
from recr import Hook, HookError, _trampoline, _trampoline_at, _trampoline_space_error
from recompiler.placement import Space
from recompiler.target import AARCH64, MIPS_TARGETS, PPC_TARGETS, X86_32, X86_64, Target, arm_target, raw_target
from test.isa.manual_cases import Image


_RV = tuple(raw_target(f"riscv{bits}", {"march": f"rv{bits}ic_zicsr", "abi": abi})
            for bits, abi in ((32, "ilp32"), (64, "lp64")))
_THUMB = ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb")


def _words(target: Target, *words: int) -> str:
    return b"".join(word.to_bytes(4, target.byteorder) for word in words).hex()


_CASES = [
    # JMP rel32, ADR X0, MOV r1,PC (becomes MOVW), MOV.n r7,PC (becomes ADR.n).
    *((t, 0x1000, "e908000000", 0x1100, "e908ffffff", True) for t in (X86_32, X86_64)),
    (AARCH64, 0x1000, "00000010", 0x1100, "00f8ff10", True),
    (AARCH64, 0x1000, "00000010", 0x201000, "00f0ff90", True),
    (AARCH64, 0x1004, "00000010", 0x201000, "800082d2", True),
    (arm_target("armv7a"), 0x1000, "1fff2fe1", 0x1020, "f8ffffea", True),
    (arm_target("armv7a"), 0x2fffff8, "1fff2fe1", 0xfffff8, "02f48fe2", True),
    *((arm_target(name), 0x1002, "ff4600bf", 0x1102, "80e700bf", True) for name in _THUMB),
    *((arm_target(name), 0xfffc, "0ff20008", 0x18002, "4ff48038", True) for name in _THUMB),
    *((arm_target(name), 0xfffffefc, "0ff20008", 0xfffe8002, "6ff0ff08", True) for name in _THUMB),
    *((arm_target(name), 0x1000, "0ff20000", 0x8000, "41f20400", True) for name in _THUMB),
    (arm_target("armv7a"), 0x1000, "0f10a0e1", 0x2004, "081001e3", True),
    (arm_target("armv7a"), 0x1000, "1c000fe2", 0x2004, "0800a0e3", True),
    (arm_target("armv7a"), 0x1000, "1c001fe2", 0x2004, "0800b0e3", True),
    # CMP PC,#0 and TST PC,#255 keep NZCV despite different discarded results.
    (arm_target("armv7a"), 0x1000, "00005fe3", 0x2004, "00005fe3", True),
    (arm_target("armv7a"), 0x1000, "ff001fe3", 0x2004, "ff001fe3", True),
    # TST PC,r1 can exchange operands. TEQ PC,r1,LSL #3 must never set Z.
    (arm_target("armv7a"), 0xF4, "01001fe1", 0x2004, "fc0011e3", True),
    (arm_target("armv7a"), 0x1004, "81013fe1", 0x2004, "81013fe1", False),
    *((arm_target(name), 0x1000, "7f4600bf", 0xF02, "40a700bf", True) for name in _THUMB),
    # BEQ a0,a1,.+20 with a delay slot. The displacement counts words from PC+4.
    *((t, 0x1000, _words(t, 0x10850004, 0), 0x1100, _words(t, 0x1085FFC4, 0), True) for t in MIPS_TARGETS.values()),
    # PADDI r4,0,16,1 must fit both words in one fetch block.
    *((t, 0x1038, _words(t, 0x06100000, 0x38800010), 0x2048, _words(t, 0x0613FFFF, 0x3880F000), True)
      for t in PPC_TARGETS.values()),
    # ADDPCIS r3,0, AUIPC a5,0 and CSRRCI zero,misa,4 must preserve distinct PC residues.
    *((t, 0x1234, _words(t, 0x4C600004), 0x11234, _words(t, 0x4C7FFFC5), False) for t in PPC_TARGETS.values()),
    *((t, 0x1000, "97070000", 0x2000, "97f7ffff", False) for t in _RV),
    *((t, 0x1000, "73701230", 0x1100, "73701230", False) for t in _RV),
    # A32 LSL #12 repeats every 1 MiB. LSRNE #1 becomes SUBNE #1040.
    (arm_target("armv7a"), 0x40C000, "0f16a0e1", 0x50C000, "0f16a0e1", False),
    (arm_target("armv7a"), 0x400000, "af10a011", 0x20040C, "411e4f12", False),
    (arm_target("armv7a"), 0x40C000, "0ff6a0e1", 0x50C000, "0ff6a0e1", False),
    # RRX pc,pc can become EOR pc,pc,pc,RRX for both incoming carries.
    (arm_target("armv7a"), 0x1000, "6ff0a0e1", 0xFF0, "6ff02fe0", False),
    (arm_target("armv7a"), 0x1000, "6f00a0e1", 0xFF0, "6f002fe0", False),
    # ORR pc,pc,#4 can use B in a gap between two ADR displacements.
    (arm_target("armv7a"), 0x400000, "04f08fe3", 0x400410, "fdfeffea", True),
]


def test_placements_cover_registry() -> None:
    assert {target.isa for target, *_ in _CASES} == set(ISA_REGISTRY)


@pytest.mark.parametrize("target,start,source,site,expected,neighbors", _CASES,
                         ids=[f"{t.isa}-{source}" for t, _, source, *_ in _CASES])
def test_trampoline_placements(
    tmp_path: Path, target: Target, start: int, source: str, site: int, expected: str, neighbors: bool,
) -> None:
    isa = create_isa(target.isa, march=target.march)
    code = bytes.fromhex(source)
    if target is AARCH64:
        path = tmp_path / "address.bin"
        path.write_bytes(code)
        image = RawBinary(path, [Region(start, 0, len(code), 5)])
    else:
        image = Image(code, start)
    items = []
    pc = start
    while pc < start + len(code):
        items.append(isa.disassemble(image, pc))
        pc += items[-1].length
    hook = Hook("entry", start, tuple(items), b"")
    size = len(code) + target.jump_size
    addresses = (site - target.alignment, site, site + target.alignment)
    legal = set(addresses) if neighbors else {site}
    for at in addresses:
        only = Space([PermissionRange(at, at + size, 5)])
        assert (_trampoline_space_error(hook, only, isa, target) is None) == (at in legal)
        if at not in legal:
            with pytest.raises(ValueError):
                _trampoline_at(hook, at, isa, target)
            continue
        with pytest.raises(HookError):
            _trampoline(hook, only, isa, target, {at})
        assert _trampoline(hook, only, isa, target).address == at
    assert _trampoline_at(hook, site, isa, target).data[:hook.size] == bytes.fromhex(expected)

    for mask in product((False, True), repeat=3):
        excluded = {at for at, skip in zip(addresses, mask, strict=True) if skip}
        region = PermissionRange(addresses[0], addresses[-1] + size, 5)
        space = Space([region])
        if legal <= excluded:
            with pytest.raises(HookError):
                _trampoline(hook, space, isa, target, excluded)
            assert space.ranges == [region]
        else:
            placed = _trampoline(hook, space, isa, target, excluded)
            assert placed.address in legal - excluded
            assert placed.data == _trampoline_at(hook, placed.address, isa, target).data
