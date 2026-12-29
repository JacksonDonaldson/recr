"""Check mixed-width x86 memory dependencies in emitted outline calls."""

from __future__ import annotations

from pathlib import Path
from struct import pack_into, unpack_from

import pytest
import unicorn
from unicorn import x86_const as x86

from binary.raw import RawBinary, Region
from ir import Function, StateSpaceKind
from optimizers import function_remover, outliner
from uplifter import Uplifter


BASE = 0x410000
PREFIX = bytes.fromhex("83c101 83c202 83c103 83c204")
SUFFIX = bytes.fromhex("83c105 83c106 83c107 83c108")


def _execute(image: bytes, isa: str, sites: range) -> list[tuple[int, int]]:
    """Return EAX and the final pointed-to word for each function."""
    if isa == "x86":
        mode, sp, pc, width = unicorn.UC_MODE_32, x86.UC_X86_REG_ESP, x86.UC_X86_REG_EIP, 4
    else:
        mode, sp, pc, width = unicorn.UC_MODE_64, x86.UC_X86_REG_RSP, x86.UC_X86_REG_RIP, 8
    results = []
    for site in sites:
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, mode)
        cpu.mem_map(BASE, 4096)
        cpu.mem_write(BASE, image)
        cpu.mem_write(BASE + 4096 - width, BASE.to_bytes(width, "little"))
        cpu.reg_write(sp, BASE + 4096 - width)
        cpu.reg_write(x86.UC_X86_REG_EAX, BASE + 0x800)
        cpu.emu_start(BASE + site, BASE, count=32)
        assert cpu.reg_read(pc) == BASE
        assert cpu.reg_read(sp) == BASE + 4096
        word = int.from_bytes(cpu.mem_read(BASE + 0x800, 4), "little")
        results.append((cpu.reg_read(x86.UC_X86_REG_EAX), word))
    return results


# The gap differs across sites. The next operation is common and would
# move ahead of the gap if both accesses were treated as independent.
@pytest.mark.parametrize("isa", ["x86", "x86_64"])
@pytest.mark.parametrize("gaps,common,expected,movable", [
    pytest.param(("c7002a000000", "c7002b000000", "c7002c000000"), "0fb610",
                 [(42, 42), (86, 43), (132, 44)], (), id="store32-load8"),
    pytest.param(("c6002a", "c6002b", "c6002c"), "8b10",
                 [(42, 42), (86, 43), (132, 44)], (), id="store8-load32"),
    # Three encodings of [EAX/RAX] with no displacement, disp8=0 and disp32=0.
    pytest.param(("8b10", "8b5000", "8b9000000000"), "c6002a",
                 [(0, 42)] * 3, (), id="load32-store8"),
    pytest.param(("0fb610", "0fb65000", "0fb69000000000"), "c7002a000000",
                 [(0, 42)] * 3, (), id="load8-store32"),
    pytest.param(("c7002a000000", "c7002b000000", "c7002c000000"), "c640017f",
                 [(6, 0x7f2a), (12, 0x7f2b), (18, 0x7f2c)], (), id="overlapping-stores"),
    pytest.param(("8b18", "8b5800", "8b9800000000"), "0fb610",
                 [(0, 0)] * 3, (1, 2, 3), id="independent-loads"),
    pytest.param(("8b18", "8b5800", "c7002a000000", "c7002b000000"), "0fb610",
                 [(0, 0), (0, 0), (126, 42), (172, 43)], (1, 2), id="mixed-sites"),
])
def test_outline_memory_order(
    tmp_path: Path, isa: str, gaps: tuple[str, ...], common: str,
    expected: list[tuple[int, int]], movable: tuple[int, ...],
) -> None:
    sites = range(0x140, 0x140 + 0x100 * len(gaps), 0x100)
    spare = sites.stop
    image = bytearray(4096)
    shared = bytes.fromhex(common) + SUFFIX
    functions = []
    for i, (site, gap) in enumerate(zip(sites, gaps, strict=True), 1):
        # A pointer table keeps each site live during cross-reference recovery.
        pack_into("<I", image, 4 * i, BASE + site)
        body = PREFIX + bytes.fromhex(gap) + shared + bytes((0x6b, 0xc2, i, 0xc3))
        image[site:site + len(body)] = body
        functions.append(Function(f"f{i}", site, BASE + site, len(body)))
    image[spare:spare + 128] = b"\x90" * 127 + b"\xc3"
    functions.append(Function("unused", spare, BASE + spare, 128))
    path = tmp_path / "image"
    path.write_bytes(image)
    binary = RawBinary(path, [Region(BASE, 0, len(image), 5)])
    up = Uplifter(isa, binary)
    for function in functions:
        up.uplift_function(function, require_terminator=True)
    up.build_xrefs()
    space = function_remover.run_optimizer(binary, up, up.isa)
    assert [(s.start.value, s.size) for s in space] == [(BASE + spare, 128)]
    pairs = [f.basic_blocks[0].instructions[4:6] for f in functions[:-1]]
    outliner.run_optimizer(binary, up, up.isa, space)
    rewritten = binary.image_bytes()
    assert _execute(bytes(image), isa, sites) == expected
    assert _execute(rewritten, isa, sites) == expected

    # A conflicting gap must stay before the call. The contiguous suffix
    # remains profitable even when the prefix cannot join it.
    targets = {}
    for i, (site, gap, pair) in enumerate(zip(sites, gaps, pairs, strict=True), 1):
        can_cross = i in movable
        before = b"" if can_cross else PREFIX + bytes.fromhex(gap)
        after = bytes.fromhex(gap) if can_cross else b""
        call = site + len(before)
        assert rewritten[site:call] == before
        opcode, displacement = unpack_from("<Bi", rewritten, call)
        assert opcode == 0xe8
        resume = call + 5
        continuation = after + bytes((0x6b, 0xc2, i, 0xc3))
        assert rewritten[resume:resume + len(continuation)] == continuation
        target = resume + displacement
        assert targets.setdefault(can_cross, target) == target
        body = (PREFIX if can_cross else b"") + shared + b"\xc3"
        assert rewritten[target:target + len(body)] == body

        gap_op, common_op = pair
        assert sorted(
            state.size for op in pair for state in op.depends_on + op.modifies
            if state.kind is StateSpaceKind.MEMORY
        ) == [1, 4]
        assert outliner.can_swap_instruction([common_op], gap_op, up.isa) is can_cross
        assert outliner.can_swap_instruction([gap_op], common_op, up.isa) is can_cross
