"""Keep local JALR destinations fixed when a register supplies the address."""

from __future__ import annotations

from pathlib import Path

import pytest

from binary.raw import RawBinary, Region
from ir import Address, FreeSpace, Function, InstructionType
from optimizers import outliner
from uplifter import Uplifter


def _words(*words: int) -> bytes:
    return b"".join(word.to_bytes(4, "little") for word in words)


# mv t2,ra and six alternating ADDI and XORI on a0. After the indirect
# jump the same destination is also reachable by a direct branch.
_SAVE = _words(0x8393)
_BODY = _words(0x00550513, 0x00154513, 0x01150513, 0x00354513, 0x01350513, 0x00754513)
_SECOND = _words(0x550533, 0x38093, 0x8067)  # add a0,a0,t0 / mv ra,t2 / ret


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("local", [False, True])
def test_local_return_layout(tmp_path: Path, bits: int, local: bool) -> None:
    """BEQ can be retargeted, but LUI ra,page and JR ra still enter at page << 12."""
    data = bytearray(0x4000)
    functions = []
    for page in (2, 3, 4):
        target = page << 12
        start = target - 40
        # BEQ a0,zero,+36 and the six repeated instructions precede LUI/JR.
        upper = target if local else target + 0x4000
        code = _SAVE + _words(0x02050263) + _BODY + _words(upper | 0xb7, 0x8067) + _SECOND
        offset = start - 0x1000
        data[offset:offset + len(code)] = code
        functions.append(Function(f"fn{page}", offset, start, len(code)))
    path = tmp_path / "image"
    path.write_bytes(data)
    image = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    up = Uplifter(f"riscv{bits}", image)
    for function in functions:
        up.uplift_function(function, require_terminator=True)
    up.build_xrefs(include_interior=True)
    space = [FreeSpace(Address.absolute(0x1400), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    if local:
        for address in (0x2000, 0x3000, 0x4000):
            assert not any(r.start.value <= address < r.start.value + r.size for r in result.free_space)
            assert image.read(address, len(_SECOND)) == _SECOND
        assert bytes(data) == image.read(0x1000, len(data))
    else:
        assert result.selected_matches
        assert sum(r.size for r in result.free_space) > 128


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("sequence,local", [
    ("b7200000 67800000", True),   # LUI ra,2 / JR ra
    ("b7220000 67800200", True),   # LUI t0,2 / JR t0
    ("8960 8280", True),           # C.LUI ra,2 / C.JR ra
    ("8962 8282", True),           # C.LUI t0,2 / C.JR t0
    ("b7200000 8280", True),
    ("8960 67800000", True),
    ("97000000 67800000", True),   # AUIPC ra,0 / JR ra targets the AUIPC
    ("b7200000 13000000 67800000", True),  # Known base across a NOP
    ("b7220000 67800000", False),  # Wrong base
    ("b7300000 67800000", False),  # Another page
    ("b7200000 93800300 67800000", False),  # mv ra,t2 overwrites the base
])
def test_local_return_context(tmp_path: Path, bits: int, sequence: str, local: bool) -> None:
    """Check the call and tail planners without relying on an external reference scan."""
    pair = bytes.fromhex(sequence)
    # BEQ a0,zero,+8, +10, +12 or +16. The target is always 0x2000.
    start = 0x2000 - len(pair) - 4
    code = _words(0x50063 | (4 + len(pair)) << 7) + pair + _SECOND
    path = tmp_path / "image"
    path.write_bytes(code)
    image = RawBinary(path, [Region(start, 0, len(code), 5)])
    up = Uplifter(f"riscv{bits}", image)
    fn = Function("subject", 0, start, len(code))
    up.uplift_function(fn, require_terminator=True)
    ret = fn.basic_blocks[-2].instructions[-1]
    assert ret.type is InstructionType.RET and not ret.flows_to
    assert up.isa.tail_context(fn) is not local
    last = fn.basic_blocks[-1]
    assert bool(up.isa.outline_link_mask(fn, last, last.instructions, 0, 1)) is not local


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("displacement,local", [(-12, False), (-8, True), (1, True), (11, True), (12, False)])
def test_local_call_boundary(tmp_path: Path, bits: int, displacement: int, local: bool) -> None:
    """JALR clears bit zero. Only the entry and the end are outside the movable interior."""
    # BEQ a0,zero,+12 / LUI t0,2 / JALR ra,displacement(t0)
    start = 0x1ff4
    code = _words(0x50663, 0x22b7, (displacement & 0xfff) << 20 | 0x280e7) + _SECOND
    path = tmp_path / "image"
    path.write_bytes(code)
    up = Uplifter(f"riscv{bits}", RawBinary(path, [Region(start, 0, len(code), 5)]))
    fn = Function("caller", 0, start, len(code))
    up.uplift_function(fn, require_terminator=True)
    assert fn.basic_blocks[-2].instructions[-1].type is InstructionType.CALL_INDIRECT
    assert up.isa.tail_context(fn) is not local
