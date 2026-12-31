"""Assembler-backed tests for alternate-link outlining on RV32 and RV64."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from unittest.mock import patch

import pytest
import yaml

from binary.binary import Binary
from binary.raw import RawBinary, Region
import codezip
from ir import Address, FreeSpace, Function, InstructionType, Reference
from isa import create_isa
from isa.riscv import call_targets
from isa.riscv import isa as riscv
from isa.riscv.fetch import word_fetch
from isa.riscv.liveness import ALL, _return_copies, link_transfer, live_block_exits, solve_link_graph, summarize_link_graph
from optimizers import outliner
from parsers.base import ParseResult
from test.e2e.audit_outlining import _compiler_opportunities
from test.isa.riscv_assembly import assemble, binutils, text_bytes
from test.test_recr_riscv import _qemu_command
from uplifter import FunctionExtentError, Uplifter


@pytest.fixture(params=(32, 64))
def fixture_builder(tmp_path: Path, request):
    def build(source: str, names: tuple[str, ...]) -> tuple[Binary, Uplifter, dict[str, Function]]:
        xlen = request.param
        obj = assemble(tmp_path, xlen, ".option norvc\n" + source)
        path = tmp_path / "outline.elf"
        binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", "-e", "0", "-o", str(path), str(obj))
        image = Binary(path)
        uplifter = Uplifter(f"riscv{xlen}", image)
        functions = {}
        for name in names:
            start, end = image.symbol_address(name), image.symbol_address(f"{name}_end")
            assert start is not None and end is not None
            function = Function(name, image.virtual_to_file(start), start, end - start)
            uplifter.uplift_function(function)
            functions[name] = function
        return image, uplifter, functions
    return build


@pytest.mark.parametrize(
    "suffix,expected",
    [
        ("jalr zero,ra,0", False),
        (".option rvc\nc.jr ra", False),
        ("addi a0,t0,1\njalr zero,ra,0", False),
        ("addi t0,zero,7\naddi a0,t0,1\njalr zero,ra,0", True),
        ("addi t0,t0,1\njalr zero,ra,0", False),
        ("jalr zero,t0,0", False),
        ("jalr ra,t0,0\njalr zero,ra,0", False),
        ("jalr ra,t1,0\njalr zero,ra,0", False),
        ("jalr t0,t1,0\njalr zero,ra,0", True),
        ("jalr t0,t0,0\njalr zero,ra,0", False),
        ("ecall\njalr zero,ra,0", False),
        ("lr.w a0,(a1)\nsc.w a0,a2,(a1)\njalr zero,ra,0", False),
        ("1: beq a1,zero,1b\njalr zero,ra,0", False),
        ("1: beq a1,zero,1b\nli t0,1\nret", True),
        ("beqz a1,1f\nli t0,0\nret\n1: ret", False),
        ("beqz a1,1f\nli t0,0\nret\n1: li t0,1\nret", True),
        ("1: beq a1,zero,1b\njalr zero,t0,0", False),
        ("beq a1,zero,1f\naddi t0,zero,0\n1: add a0,a0,t0\njalr zero,ra,0", False),
        ("beq a1,zero,1f\naddi t0,zero,0\n1: addi t0,zero,1\nadd a0,a0,t0\njalr zero,ra,0", True),
        ("jal zero,outside", False),
    ],
)
def test_link_live_at_outline_site(fixture_builder, suffix: str, expected: bool):
    _, uplifter, functions = fixture_builder(
        f"subject:\nadd a0,a0,a1\n{suffix}\nsubject_end:\noutside:\njalr zero,ra,0",
        ("subject",),
    )
    function = functions["subject"]
    block = function.basic_blocks[0]
    mask = uplifter.isa.outline_link_mask(function, block, block.instructions, 0, 1)
    assert bool(mask & (1 << 5)) is expected
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 0, 1) is bool(mask)
    exits = live_block_exits(function, uplifter.isa._definitely_writes_link)
    graph = summarize_link_graph(function, uplifter.isa._definitely_writes_link)
    assert graph is not None
    assert solve_link_graph(graph) == [exits[b.start_location.value] for b in function.basic_blocks]
    for b in function.basic_blocks:
        if b.instructions[-1].type is InstructionType.RET:
            assert exits[b.start_location.value] == 0xffffffe2


@pytest.mark.parametrize("prefix,allowed", [
    ("csrci misa,4", False), ("csrrw a0,misa,a1", False),
    (".option rvc\nc.nop\n.option norvc\ncsrci misa,4", True),
    ("csrci misa,3", True), ("csrsi misa,4", True), ("csrci mscratch,4", True),
])
def test_misa_outline_context(fixture_builder, prefix: str, allowed: bool) -> None:
    """A write that disables C can make a halfword-aligned outline site illegal."""
    _, up, functions = fixture_builder(
        f".balign 4\nsite: {prefix}\nadd a0,a0,a1\nli t0,1\nret\nsite_end:", ("site",),
    )
    fn = functions["site"]
    block, = fn.basic_blocks
    start = len(block.instructions) - 3
    assert up.isa.is_outlinable(block.instructions[start])
    assert up.isa.tail_context(fn) is allowed
    mask = up.isa.outline_link_mask(fn, block, block.instructions, start, 1)
    assert bool(mask & (1 << 5)) is allowed
    assert up.isa.contiguous_outline_links(fn, block)(start, 1) == [mask]
    assert up.isa.can_outline_region(fn, block, block.instructions, start, 1) is allowed


def test_liveness_checks_reordered_suffix(fixture_builder):
    _, uplifter, functions = fixture_builder(
        """
        subject:
            add a0,a0,a1
            addi t0,zero,7
            add a2,a2,t0
            jalr zero,ra,0
        subject_end:
        """,
        ("subject",),
    )
    function = functions["subject"]
    block = function.basic_blocks[0]
    candidate, defines_link, reads_link, ret = block.instructions
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 0, 1)
    reordered = [defines_link, candidate, reads_link, ret]
    assert not uplifter.isa.outline_link_mask(function, block, reordered, 1, 1) & (1 << 5)
    assert uplifter.isa.is_outlinable(defines_link)
    assert uplifter.isa.is_outlinable(reads_link)


_BODY = """
    addi a0,a0,5
    xori a0,a0,1
    addi a0,a0,17
    xori a0,a0,3
    addi a0,a0,19
    xori a0,a0,7
"""


@pytest.mark.parametrize("path", [
    "tail", "pair", "call", "conditional", "return", "return-pair", "return-register",
    "restore", "masked", "unrelated", "alternate", "alternate-masked", "alias", "alias-masked",
])
@pytest.mark.parametrize("tail", [False, True])
def test_misa_interprocedural_outlining(fixture_builder, path: str, tail: bool) -> None:
    """A protected caller or an omitted callee can raise IALIGN before a shared body."""
    clear = "csrci misa,3" if path.endswith("masked") else "csrci misa,4"
    after = "csrsi misa,4" if path == "restore" else ""
    jump = {
        "pair": "tail candidate", "unrelated": "ret",
        "call": "mv t3,ra\njal ra,candidate\ncsrsi misa,4\njr t3",
        "conditional": "beqz a0,2f\ncsrsi misa,4\n2: j candidate",
    }.get(path, "j candidate")
    before = ""
    if path.startswith("return"):
        jump = "ret"
        call = {
            "return": "jal ra,relay", "return-pair": "call relay", "return-register": "lla t4,relay\njalr ra,0(t4)",
        }[path]
        before = f"mv t3,ra\n{call}\nmv ra,t3"
    caller = ""
    if path.startswith("alternate"):
        # The resolved call target is outside this function. An alternate
        # entry at the JALR can also branch to an unknown local target.
        caller = "caller: auipc t1,0\n jalr t1,12(t1)\n j candidate\ncaller_end:"
        jump = "jr t1"
    if path.startswith("alias"):
        jump = "lui t0,%hi(candidate)\n jr t0"
    names = ("writer", "other", "second", "candidate")
    source = f"""
        .balign 4
        .zero 510
        spare: .zero 130
        {caller}
        writer: {clear}
            {after}
            {jump}
        writer_end:
        relay: j writer
    """
    for i, name in enumerate(names[1:]):
        # Only equal suffixes can be shared via tail branches.
        if path.startswith("alias") and name == "candidate":
            source += ".balign 4096\n"
        source += f"""
            {name}: {before if name == "candidate" else ""}
                {"j 1f" if tail else ""}
            1:
                {_BODY}
                {"" if tail else f"li t0,{i + 1}"}
                ret
            {name}_end:
        """
    image, up, functions = fixture_builder(source, (*names, "caller") if caller else names)
    up.build_xrefs()
    candidate = functions["candidate"]
    original = image.read(candidate.start_address, candidate.length)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.run_optimizer(
        image, up, up.isa, space, protected_entries=frozenset({functions["writer"].start_address}),
    )
    assert result.selected_matches
    match, = result.selected_matches
    assert match.is_tail is tail
    safe = path.endswith("masked") or path in ("restore", "unrelated")
    expected = {"other", "second"} | ({"candidate"} if safe else set())
    assert {b.containing_function.name for b in match.blocks} == expected
    if not safe:
        assert image.read(candidate.start_address, candidate.length) == original
    if not tail:
        shared, = result.extracted_instructions
        assert shared.start_location.value % 4 == 2
        assert all(functions[name].basic_blocks[0].instructions[0].type is InstructionType.OUTLINE_RESULT_CALL
                   for name in expected)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("lui,jr,cjr", [(0x20b7, 0x8067, 0x8082), (0x22b7, 0x28067, 0x8282)], ids=["ra", "t0"])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("wrap", [False, True])
def test_misa_return_alias(
    tmp_path: Path, bits: int, lui: int, jr: int, cjr: int, compressed: bool, wrap: bool,
) -> None:
    """A RET is still an exit if another path bypasses the preceding LUI."""
    path = tmp_path / "image"
    base = (1 << bits) - 8 if wrap else 0x1000
    pc = 0 if wrap else 0x1008
    jump = cjr.to_bytes(2, "little") if compressed else jr.to_bytes(4, "little")
    # Keep C enabled until C.JR reaches the writer. For a word JR, the
    # target restores C, so only the independent return can bypass it.
    prefix = 0x13 if compressed else 0x30127073
    target = 0x30127073 if compressed else 0x30126073
    regions = [Region(base, 0, 8, 5), Region(pc, 8, len(jump), 5), Region(0x2000, 8 + len(jump), 8, 5)]
    for upper in (0x2337, lui):  # LUI t1,2 does not supply this jump's base.
        path.write_bytes(prefix.to_bytes(4, "little") + upper.to_bytes(4, "little") + jump
                         + target.to_bytes(4, "little") + bytes.fromhex("67800000"))
        image = RawBinary(path, regions)
        up = Uplifter(f"riscv{bits}", image)
        up.uplift_function(Function("jump", 8, pc, len(jump)))
        item = up.isa.decode_flows(image, pc)
        assert item.type is InstructionType.RET and not item.flows_to
        for functions in ([], up.function_map.values()):
            fetch = word_fetch(up.isa, image, functions, entries=[base])
            if compressed:
                assert (base in fetch.returns_disabled) == (upper == lui)
                assert (0x2004 in fetch.disabled) == (upper == lui)
            else:
                assert base in fetch.returns_disabled
                assert (0x2000 in fetch.disabled) == (upper == lui)
                assert 0x2004 not in fetch.disabled


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("call,upper,jr", [
    (0x0100036f, 0x2337, 0x30067),       # JAL t1, LUI t1,2, JR t1
    (0x01000fef, 0x2fb7, 0xf8067),       # JAL t6, LUI t6,2, JR t6
    (0x0100036f, 0x63090001, 0x30067),   # C.NOP and C.LUI t1,2
    (0x0100036f, 0x2337, 0x300e7),       # JALR ra,0(t1)
    (0x0100036f, 0x2337, 0x302e7),       # JALR t0,0(t1)
], ids=["t1", "t6", "compressed-upper", "ra-link", "t0-link"])
def test_misa_return_bypass(tmp_path: Path, bits: int, call: int, upper: int, jr: int) -> None:
    """An unlisted caller can use a nonstandard link when a jump skips the apparent base."""
    path = tmp_path / "image"
    isa = create_isa(f"riscv{bits}")
    for bypass in (False, True):
        # Either restore C before the LUI or jump directly to JR at
        # 0x101c with the caller's link intact and C disabled.
        route = 0x0080006f if bypass else 0x30126073
        # Writing another link does not force a return to the restore at 0x1020.
        words = (call, 0x30126073, 0x6f, 0x13, 0x30127073, route, upper, jr, 0x30126073, 0x6f, 0x30126073, 0x8067)
        path.write_bytes(b"".join(w.to_bytes(4, "little") for w in words))
        image = RawBinary(path, [Region(0x1000, 0, 40, 5), Region(0x2000, 40, 8, 5)])
        fetch = word_fetch(isa, image, [], entries=[0x1000])
        assert (0x1004 in fetch.disabled) is bypass
        assert (0x2000 in fetch.disabled) is bypass
        assert 0x1008 not in fetch.disabled and 0x2004 not in fetch.disabled


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("compressed", [False, True])
def test_misa_upper_wrap(tmp_path: Path, bits: int, compressed: bool) -> None:
    """An AUIPC at the last word can feed JR or C.JR at zero."""
    path = tmp_path / "image"
    base = (1 << bits) - 8
    if compressed:
        # NOP, AUIPC t1,1, C.JR t1. The target at -4+4096 clears C.
        prefix, jump, target = "13000000 17130000", "0283", 0xffc
        body = "73701230 67800000"
    else:
        # CSRRCI, AUIPC t1,0, JR 12(t1). The target at -4+12 restores C.
        prefix, jump, target = "73701230 17030000", "6700c300", 8
        body = "73601230 67800000"
    size = len(bytes.fromhex(jump))
    path.write_bytes(bytes.fromhex(prefix + jump + body))
    image = RawBinary(path, [Region(base, 0, 8, 5), Region(0, 8, size, 5), Region(target, 8 + size, 8, 5)])
    isa = create_isa(f"riscv{bits}")
    fetch = word_fetch(isa, image, [], entries=[base])
    assert fetch.disabled == ({target + 4} if compressed else {base + 4, 0, target})
    assert call_targets.adjacent_jump_target(image, 0, size, bits) == target


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("jump", ["0293", "e7000300"], ids=["c.jalr", "jalr"])
def test_misa_compressed_lui(tmp_path: Path, bits: int, jump: str) -> None:
    """An omitted caller can return from a writer through a C.LUI pair."""
    assert text_bytes(assemble(tmp_path, bits, ".option rvc\nc.lui t1,2\nc.jalr t1\n")) == bytes.fromhex("0963 0293")
    path = tmp_path / "image"
    isa = create_isa(f"riscv{bits}")
    for high, target in (("0963", 0x2000), ("7d73", (1 << bits) - 4096)):
        # Keep the return PC at 0x1004 for both jump sizes.
        code = bytes.fromhex(high + jump)
        base = 0x1004 - len(code)
        path.write_bytes(code + bytes.fromhex("73601230 6f000000 73701230 67800000"))
        image = RawBinary(path, [Region(base, 0, len(code) + 8, 5), Region(target, len(code) + 8, 8, 5)])
        fetch = word_fetch(isa, image, [], entries=[base, target])
        assert fetch.disabled == {0x1004, target + 4}
        assert base not in fetch.returns_disabled


@pytest.mark.parametrize("bits", [32, 64])
def test_misa_overlapping_lui(tmp_path: Path, bits: int) -> None:
    """The high parcel of LUI t1,0x63090 is also C.LUI t1,2."""
    path = tmp_path / "image"
    path.write_bytes(bytes.fromhex("37030963 e7000300 73601230 6f000000" + "73701230 67800000" * 2))
    image = RawBinary(path, [
        Region(0x1000, 0, 16, 5), Region(0x2000, 16, 8, 5), Region(0x63090000, 24, 8, 5),
    ])
    isa = create_isa(f"riscv{bits}")
    fetch = word_fetch(isa, image, [], entries=[0x1000, 0x1002])
    assert fetch.disabled == {0x1008, 0x2004, 0x63090004}


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("upper", ["b7220000", "8962"], ids=["lui", "c.lui"])
@pytest.mark.parametrize("jump", ["67800200", "8282"], ids=["jr", "c.jr"])
@pytest.mark.parametrize("source", ["listed", "omitted", "wrap", "jump-first", "split"])
def test_adjacent_interior(tmp_path: Path, bits: int, upper: str, jump: str, source: str) -> None:
    """A reachable JR t0 can enter the second instruction of a listed function."""
    path = tmp_path / "image"
    prefix, transfer = bytes.fromhex(upper), bytes.fromhex(jump)
    size = len(prefix) + len(transfer)
    path.write_bytes(prefix + transfer + bytes.fromhex("13000000 13051500 67800000"))
    start = (1 << bits) - len(prefix) if source in ("wrap", "split") else 0x1000
    pc = (start + len(prefix)) % (1 << bits)
    image = RawBinary(path, [
        Region(start, 0, len(prefix), 5), Region(pc, len(prefix), len(transfer), 5), Region(0x1ffc, size, 12, 5),
    ])
    up = Uplifter(f"riscv{bits}", image)
    up.uplift_function(Function("target", size, 0x1ffc, 12))
    if source == "listed":
        up.uplift_function(Function("caller", 0, start, size))
    else:
        if source == "split":
            up.uplift_function(Function("jump", len(prefix), pc, len(transfer)))
        image.entry_points = frozenset((start, pc) if source == "jump-first" else (start,))
    up.build_xrefs()
    assert up.interior_control_flow == {Reference(Address.absolute(pc), Address.absolute(0x2000))}


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("source", ["omitted", "listed", "wrap", "self"])
def test_adjacent_entry(tmp_path: Path, bits: int, source: str) -> None:
    """A jump into a listed entry contributes one reference from the jump itself."""
    path = tmp_path / "image"
    start = {"wrap": (1 << bits) - 4, "self": 0x200c}.get(source, 0x1000)
    pc = (start + 4) % (1 << bits)
    # LUI t0,2 and JR 12(t0) reside in separate executable mappings.
    path.write_bytes(bytes.fromhex("b7220000 6780c200 13051500 67800000"))
    regions = [Region(start, 0, 4, 5), Region(pc, 4, 4, 5)]
    if source != "self":
        regions.append(Region(0x200c, 8, 8, 5))
    image = RawBinary(path, regions)
    image.entry_points = frozenset((start,))
    up = Uplifter(f"riscv{bits}", image)
    target = Function("target", 0 if source == "self" else 8, 0x200c, 8)
    up.uplift_function(target)
    if source == "listed":
        up.uplift_function(Function("caller", 0, start, 8))
    for _ in range(2):
        up.build_xrefs()
        assert target.incoming_references == [Reference(Address.absolute(pc), Address.absolute(0x200c))]
        assert not up.interior_control_flow


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("source", ["omitted", "listed", "data", "resume-wrap", "pair-wrap"])
@pytest.mark.parametrize("indirect,rd", [
    (False, 6), (True, 6), (False, 31), (True, 31), (False, 1), (True, 5), (False, 0), (True, 0),
], ids=["jal-t1", "jalr-t1", "jal-t6", "jalr-t6", "jal-ra", "jalr-t0", "j", "jr"])
def test_adjacent_link(tmp_path: Path, bits: int, source: str, indirect: bool, rd: int) -> None:
    """A JAL or JALR can reach the next pair by returning through any nonzero rd."""
    mask = (1 << bits) - 1
    pc = {"resume-wrap": mask - 3, "pair-wrap": mask - 7}.get(source, 0x1000)
    resume, jump, callee = ((pc + offset) & mask for offset in (4, 8, 16))
    # JAL rd,+16 or AUIPC t1,0 and JALR rd,20(t1), then LUI t0,2 and JR 12(t0).
    prefix = (0x317, 0x01430067 | rd << 7) if indirect else (0x0100006f | rd << 7,)
    start = pc - 4 if indirect else pc
    code = b"".join(w.to_bytes(4, "little") for w in prefix)
    size = len(code)
    path = tmp_path / "image"
    ret = (rd or 1) << 15 | 0x67
    path.write_bytes(code + bytes.fromhex("b7220000 6780c200") + ret.to_bytes(4, "little")
                     + bytes.fromhex("13051500 67800000"))
    image = RawBinary(path, [
        Region(start, 0, size, 4 if source == "data" else 5), Region(resume, size, 4, 5), Region(jump, size + 4, 4, 5),
        Region(callee, size + 8, 4, 5), Region(0x200c, size + 12, 8, 5),
    ])
    image.entry_points = frozenset((start,))
    up = Uplifter(f"riscv{bits}", image)
    target = Function("target", size + 12, 0x200c, 8)
    up.uplift_function(target)
    if source in ("listed", "data"):
        caller = Function("caller", 0, start, size)
        up.uplift_function(caller)
        assert up.isa.tail_context(caller)
    up.build_xrefs()
    reference = Reference(Address.absolute(jump), Address.absolute(0x200c))
    assert target.incoming_references == ([reference] if rd and source != "data" else [])


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("rd", [0, 1, 5, 6, 31])
def test_link_entry(tmp_path: Path, bits: int, listed: bool, wrap: bool, rd: int) -> None:
    """A continuation at an exact entry receives one reference from its link write."""
    start = (1 << bits) - 4 if wrap else 0x1000
    resume = 0 if wrap else 0x1004
    path = tmp_path / "image"
    code = (0x0100006f | rd << 7).to_bytes(4, "little")
    path.write_bytes(code + bytes.fromhex("13051500 67800000"))
    image = RawBinary(path, [Region(start, 0, 4, 5), Region(resume, 4, 8, 5)])
    image.entry_points = frozenset((start,))
    up = Uplifter(f"riscv{bits}", image)
    target = Function("resume", 4, resume, 8)
    up.uplift_function(target)
    if listed:
        up.uplift_function(Function("caller", 0, start, 4))
    for _ in range(2):
        # Isolate known control-flow paths from the two independent sliding scans.
        with (patch.object(up.isa, "iter_address_references", return_value=()),
              patch.object(up.isa, "iter_control_flow_references", return_value=())):
            up.build_xrefs()
        reference = Reference(Address.absolute(start), Address.absolute(resume))
        assert target.incoming_references == ([reference] if rd else [])


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("transfer", [0x0100036f, 0x40400367, 0x00030367], ids=["jal", "absolute", "indirect"])
def test_link_local(tmp_path: Path, bits: int, transfer: int) -> None:
    """Recover the local return region independently of the raw branch's explicit target."""
    path = tmp_path / "image"
    suffix = bytes.fromhex("13051500 93020000 67800000")
    path.write_bytes(transfer.to_bytes(4, "little") + suffix)
    image = RawBinary(path, [Region(0x1000, 0, 16, 5)])
    up = Uplifter(f"riscv{bits}", image)
    caller = Function("caller", 0, 0x1000, 16)
    raw = up.isa.decode_flows(image, 0x1000)
    up.uplift_function(caller, require_terminator=True)
    first, continuation = caller.basic_blocks
    item, = first.instructions
    assert item.type is raw.type is InstructionType.BRANCH
    assert item.flows_to == list(raw.flows_to) and Address.absolute(0x1004) not in item.flows_to
    assert continuation.start_location == Address.absolute(0x1004)
    assert not continuation.instructions[0].flows_from
    assert not up.isa.tail_context(caller)
    assert not up.isa.outline_link_mask(caller, continuation, continuation.instructions, 0, 1)

    # Replacing rd with x0 cannot add a second root through the link.
    if transfer != 0x00030367:
        path.write_bytes((transfer & ~0xf80).to_bytes(4, "little") + suffix)
        up = Uplifter(f"riscv{bits}", RawBinary(path, [Region(0x1000, 0, 16, 5)]))
        with pytest.raises(FunctionExtentError, match="unreachable from entry"):
            up.uplift_function(Function("caller", 0, 0x1000, 16))


@pytest.mark.parametrize("link", ["zero", "t1"])
def test_link_alternate_entry(fixture_builder, link: str) -> None:
    """Only a link can return to an indirect call with its incoming base clobbered."""
    image, up, functions = fixture_builder(f"""
        subject:
        hi: auipc t3,%pcrel_hi(helper)
            beq a0,zero,site
            jal {link},other
        site: jalr ra,%pcrel_lo(hi)(t3)
            li t0,7
            ret
        subject_end:
        helper: ret
        helper_end:
        other: li t3,4
            {"jr t1" if link == "t1" else "ret"}
        other_end:
    """, ("subject", "helper", "other"))
    subject, helper = functions["subject"], functions["helper"]
    site = image.symbol_address("site")
    call = next(i for b in subject.basic_blocks for i in b.instructions if i.address == site)
    assert list(call_targets.indirect_targets(functions.values(), up.isa.xlen)) == [(call, helper.start_address)]
    with up.isa.outline_context(list(functions.values())):
        assert (id(call) in up.isa._call_links.targets) is (link == "zero")
    assert up.isa.tail_context(subject) is (link == "zero")


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("starts", [(0x1000,), (0x1000, 0x1002)])
def test_adjacent_interior_overlap(tmp_path: Path, bits: int, starts: tuple[int, ...]) -> None:
    """Only a known start can turn the upper parcel into a second LUI."""
    path = tmp_path / "image"
    body = "13000000 13051500 67800000"
    path.write_bytes(bytes.fromhex("37030963 67000300" + body * 2))
    image = RawBinary(path, [
        Region(0x1000, 0, 8, 5), Region(0x1ffc, 8, 12, 5), Region(0x6308fffc, 20, 12, 5),
    ])
    image.entry_points = frozenset(starts)
    up = Uplifter(f"riscv{bits}", image)
    up.uplift_function(Function("short", 8, 0x1ffc, 12))
    up.uplift_function(Function("long", 20, 0x6308fffc, 12))
    up.build_xrefs()
    expected = {0x63090000} | ({0x2000} if 0x1002 in starts else set())
    assert up.interior_control_flow == {Reference(Address.absolute(0x1004), Address.absolute(pc)) for pc in expected}


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("march,jump,flags", [
    ("i", "8282", (5, 5)), ("ic", "67800200", (4, 5)), ("ic", "67800200", (5, 4)),
])
def test_adjacent_interior_permissions(
    tmp_path: Path, bits: int, march: str, jump: str, flags: tuple[int, int],
) -> None:
    """A C.JR on a word-only target or a non-executable parcel cannot prove a transfer."""
    path = tmp_path / "image"
    path.write_bytes(bytes.fromhex("b7220000" + jump.ljust(8, "0") + "13000000 13051500 67800000"))
    image = RawBinary(path, [
        Region(0x1000, 0, 4, flags[0]), Region(0x1004, 4, 4, flags[1]), Region(0x1ffc, 8, 12, 5),
    ])
    image.riscv_march = f"rv{bits}{march}"
    up = Uplifter(f"riscv{bits}", image)
    up.uplift_function(Function("target", 8, 0x1ffc, 12))
    if march == "i":
        image.entry_points = frozenset((0x1000,))
        with pytest.raises(ValueError, match="requires zca"):
            up.isa.decode_flows(image, 0x1004)
    else:
        up.uplift_function(Function("caller", 0, 0x1000, 8))
    up.build_xrefs()
    assert not up.interior_control_flow


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("upper,register", [
    (0x6308, 6), (0x6109, 2), (0x6009, 0), (0x6301, 6), (0x6309, 5), (0x4309, 6),
], ids=["load", "addi16sp", "hint", "zero", "other-register", "li"])
def test_misa_compressed_lui_controls(tmp_path: Path, bits: int, upper: int, register: int) -> None:
    """Check C.LUI against adjacent encodings and a mismatched base register."""
    path = tmp_path / "image"
    path.write_bytes(upper.to_bytes(2, "little") + ((register << 15) | 0x67).to_bytes(4, "little"))
    image = RawBinary(path, [Region(0x1000, 0, 6, 5)])
    assert call_targets.adjacent_jump_target(image, 0x1002, 4, bits, 2) is None


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("upper,jalr,ret,links,local", [
    (0x317, 0x00c30367, 0x30067, True, True),    # AUIPC t1, JALR t1,12(t1), JR t1
    (0x1337, 0x00d30367, 0x30067, True, True),   # LUI t1, JALR t1,13(t1) clears bit zero
    (0x317, 0x00c30fe7, 0xf8067, True, True),    # JALR t6,12(t1), JR t6
    (0x317, 0x00c302e7, 0x28067, True, False),   # JALR t0,12(t1), JR t0
    (0x317, 0x00c300e7, 0x08067, True, False),   # JALR ra,12(t1), RET
    (0x317, 0x00c30067, 0x08067, False, True),   # JR 12(t1), no link
], ids=["t1", "lui-odd", "t6", "t0", "ra", "zero"])
def test_misa_jalr_return(
    tmp_path: Path, bits: int, upper: int, jalr: int, ret: int, links: bool, local: bool,
) -> None:
    """Lifting a JALR must retain the callee and the continuation known from its bytes."""
    path = tmp_path / "image"
    # Caller at 0x1000, writer at 0x100c, candidate at 0x1014.
    words = (upper, jalr, 0x00c0006f, 0x30127073, ret, 0x13, 0x8067)
    path.write_bytes(b"".join(w.to_bytes(4, "little") for w in words))
    image = RawBinary(path, [Region(0x1000, 0, 28, 5)])
    up = Uplifter(f"riscv{bits}", image)
    for name, offset, length in (("caller", 0, 12), ("writer", 12, 8), ("candidate", 20, 8)):
        up.uplift_function(Function(name, offset, 0x1000 + offset, length))
    caller = up.function_map[Address.absolute(0x1000)]
    assert caller.has_unk_local_reference() is local
    assert call_targets.adjacent_jump_target(image, 0x1004, 4, bits) == 0x100c
    resume = {0x1008, 0x1014, 0x1018}
    for functions in ([], up.function_map.values()):
        fetch = word_fetch(up.isa, image, functions, entries=[0x1000])
        assert 0x1010 in fetch.disabled
        assert fetch.disabled & resume == (resume if links else set())


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("pair", [False, True])
def test_misa_local_link_return(tmp_path: Path, bits: int, pair: bool) -> None:
    """A local JALR can reach a writer even when the adjacent pair names a safe callee."""
    path = tmp_path / "image"
    # Entering the JALR directly can reach the thunk at 0x100c. It jumps
    # to the writer, which returns through t1 to the jump to 0x1018.
    prefix = (0x317, 0x02030367) if pair else (0x13, 0xe0367)
    words = (*prefix, 0x0100006f, 0x0040006f, 0x30127073, 0x30067, 0x13, 0x8067, 0x30067)
    path.write_bytes(b"".join(w.to_bytes(4, "little") for w in words))
    image = RawBinary(path, [Region(0x1000, 0, 36, 5)])
    up = Uplifter(f"riscv{bits}", image)
    up.uplift_function(Function("caller", 0, 0x1000, 16))
    fetch = word_fetch(up.isa, image, up.function_map.values(), entries=[0x1004])
    assert {0x1008, 0x1014, 0x1018, 0x101c} <= fetch.disabled
    assert 0x1020 not in fetch.disabled


@pytest.mark.parametrize("bits", [32, 64])
def test_misa_jalr_wrap(tmp_path: Path, bits: int) -> None:
    """The same possible link PC must protect a displaced call across address zero."""
    path = tmp_path / "image"
    base = (1 << bits) - 8
    words = (0x317, 0x00c30367, 0x00c0006f, 0x30127073, 0x30067, 0x13, 0x8067)
    path.write_bytes(b"".join(w.to_bytes(4, "little") for w in words))
    image = RawBinary(path, [Region(base, 0, 8, 5), Region(0, 8, 20, 5)])
    isa = create_isa(f"riscv{bits}")
    fetch = word_fetch(isa, image, [], entries=[base])
    assert {0, 8, 12, 16} <= fetch.disabled
    assert fetch.requires_word_replay([isa.disassemble(image, base + 4)])


@pytest.mark.parametrize("bits", [32, 64])
def test_misa_write_after_call(tmp_path: Path, bits: int) -> None:
    """The first write is in the continuation, outside the safe callee."""
    path = tmp_path / "image"
    # MV t1,ra, JAL ra,+12, CSRRCI, JR t1, RET.
    path.write_bytes(bytes.fromhex("13830000 ef00c000 73701230 67000300 67800000"))
    image = RawBinary(path, [Region(0x1000, 0, 20, 5)])
    isa = create_isa(f"riscv{bits}")
    fetch = word_fetch(isa, image, [], entries=[0x1000])
    assert fetch.disabled == {0x100c}
    assert 0x1000 in fetch.returns_disabled
    assert not fetch.requires_word_replay([isa.disassemble(image, 0x1004)])


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("link,exit_reg", [("ra", "ra"), ("t0", "ra"), ("t1", "t1")])
def test_misa_elf_entry(tmp_path: Path, bits: int, link: str, exit_reg: str) -> None:
    """An omitted entry can call a writer through an ordinary or an alternate link."""
    obj = assemble(tmp_path, bits, f"""
        .option norvc
        .global _start
        .balign 4
        _start: mv t2,ra
        call_site: jal {link},writer
        resume: csrsi misa,4
        restored: mv ra,t2
            ret
        writer: csrci misa,4
            jr {exit_reg}
    """)
    path = tmp_path / "caller.elf"
    binutils("ld", "-m", f"elf{bits}lriscv", "--no-relax", "-o", str(path), str(obj))
    image = Binary(path)
    isa = create_isa(f"riscv{bits}")
    site = image.symbol_address("call_site")
    # JAL t1 is a branch in the IR. It still writes a possible return PC.
    expected = InstructionType.BRANCH if link == "t1" else InstructionType.CALL
    assert isa.decode_flows(image, site).type is expected
    fetch = word_fetch(isa, image, [])
    assert image.symbol_address("resume") in fetch.disabled
    assert image.symbol_address("restored") not in fetch.disabled
    # A RET after a call using a different link can bypass the restore.
    assert (site in fetch.returns_disabled) is (link != "ra")


@pytest.mark.parametrize("callee,after,safe", [
    ("ret", "", False),
    ("ret", "li t0,7", True),
    ("ret", "add a0,a0,t0", False),
    ("ret", "li t0,7\nadd a0,a0,t0", True),
    ("add a0,a0,t0\nret", "", False),
    ("addi t0,t0,1\nret", "", False),
    ("li t0,7\nadd a0,a0,t0\nret", "add a0,a0,t0", True),
    ("beqz a0,1f\nli t0,7\n1: ret", "add a0,a0,t0", False),
    ("beqz a0,1f\nli t0,7\nret\n1: li t0,9\nret", "add a0,a0,t0", True),
    ("beqz a0,1f\nret\n1: sw t0,0(sp)\nret", "", False),
    ("1: bnez a0,1b\nret", "", False),
    ("1: bnez a0,1b\nret", "li t0,7", True),
    ("bnez t0,1f\n1: ret", "", False),
    ("jalr zero,t0,0", "", False),
    ("jalr ra,t1,0\nret", "", False),
    ("j outside", "", False),
    ("ecall\nret", "", False),
    ("mv t1,ra\njal ra,leaf\nmv ra,t1\nret", "", False),
    ("mv t1,ra\njal ra,leaf\nmv ra,t1\nret", "li t0,7", True),
    ("mv t1,ra\njal ra,leaf\nmv ra,t1\nret", "add a0,a0,t0", False),
    ("jal ra,callee\nret", "", False),
])
@pytest.mark.usefixtures("call_outlining")
def test_precall_requires_dead_incoming_t0(fixture_builder, callee, after, safe):
    names = ("first", "second", "third")
    source = "".join(
        f"{name}:\nmv t2,ra\n{_BODY}\nadd a0,a0,ra\nadd a0,a0,t1\njal ra,callee\n{after}\nmv ra,t2\nret\n{name}_end:\n"
        for name in names
    )
    source += f"callee:\n{callee}\ncallee_end:\nleaf:\nret\nleaf_end:\noutside:\nret\nspare:\n.zero 128"
    image, up, functions = fixture_builder(source, (*names, "callee", "leaf"))
    starts = [functions[name].start_address for name in names]
    data = [image.read(start, functions["first"].length) for start in starts]
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    if not safe:
        assert not result.selected_matches
        assert [image.read(start, len(data[0])) for start in starts] == data
        return
    match, = result.selected_matches
    shared, = result.extracted_instructions
    # The initial save can be shared, too. Every site pays for a JAL
    # to the shared body and a JAL zero back to the original call.
    assert match.estimated_savings == sum(s.size for s in space) - 128 == 44
    for start, original in zip(starts, data, strict=True):
        assert up.isa.decode_flows(image, start).flows_to == (shared.start_location, Address.absolute(start + 4))
        jump = up.isa.decode_flows(image, start + 4)
        assert jump.type is InstructionType.BRANCH and jump.flows_to == (Address.absolute(start + 36),)
        assert image.read(start + 36, len(original) - 36) == original[36:]


@pytest.mark.parametrize("after,safe", [("", False), ("li t0,7", True), ("add a0,a0,t0", False)])
def test_precall_successor_and_compressed_return(fixture_builder, after, safe):
    _, up, functions = fixture_builder(f"""
        subject:
            addi a0,a0,5
            beqz a0,1f
            .option rvc
            jal ra,helper
        1:  {after}
            ret
        subject_end:
        helper:
            ret
        helper_end:
    """, ("subject", "helper"))
    isa = up.isa
    fn = functions["subject"]
    first, call, _ = fn.basic_blocks
    assert call.instructions[0].type is InstructionType.CALL
    assert functions["helper"].length == 2
    with isa.outline_context(list(functions.values())):
        assert bool(isa.outline_link_mask(fn, first, first.instructions, 0, 1) & (1 << 5)) is safe
        graph = summarize_link_graph(fn, isa._definitely_writes_link, isa._call_links)
        assert graph is not None
        exits = live_block_exits(fn, isa._definitely_writes_link, isa._call_links)
        assert solve_link_graph(graph) == [exits[b.start_location.value] for b in fn.basic_blocks]
    assert not isa.outline_link_mask(fn, first, first.instructions, 0, 1) & (1 << 5)


@pytest.mark.parametrize("transfer,rd,read", [
    ("jal t1,.+16", 6, False), ("jal t6,.+16", 31, False),
    ("jalr t1,12(t1)", 6, True), ("jalr t6,12(t1)", 31, False),
    ("jalr t1,32(zero)", 6, False),
])
def test_nonstandard_link_transfer(fixture_builder, transfer: str, rd: int, read: bool) -> None:
    """An unproven return can observe every input except an overwritten link."""
    _, up, functions = fixture_builder(f"subject: {transfer}\nsubject_end:", ("subject",))
    item = functions["subject"].basic_blocks[0].instructions[0]
    assert item.type is InstructionType.BRANCH
    assert link_transfer(item, up.isa._definitely_writes_link) == (ALL if read else ALL & ~(1 << rd), 0)


@pytest.mark.parametrize("body,safe", [
    ("ret", True),
    ("lui ra,2\nret", False),
    ("auipc ra,1\nnop\nret", False),
    ("lui t4,2\nmv ra,t4\nret", False),
    ("mv t2,ra\nli ra,4\nmv ra,t2\nret", True),
    ("mv t2,ra\nli t2,4\nmv ra,t2\nret", False),
    ("mv t2,ra\naddi ra,t2,4\nret", False),
    ("mv t2,ra\njal ra,leaf\nmv ra,t2\nret", True),
    ("mv t2,ra\njal ra,overwrite\nmv ra,t2\nret", False),
    ("mv t2,ra\njal ra,leaf\nret", False),
    ("mv t2,ra\nbeqz a0,1f\nj 2f\n1: li t2,4\n2: mv ra,t2\nret", False),
    ("mv t2,ra\nbeqz a0,1f\nj 2f\n1: mv t2,ra\n2: mv ra,t2\nret", True),
    ("1: beqz a0,2f\nli ra,4\nj 1b\n2: ret", False),
    (".option rvc\nc.lui ra,2\nc.jr ra", False),
    (".option rvc\nc.mv t2,ra\nc.lui ra,2\nc.mv ra,t2\nc.jr ra", True),
    ("lui t6,2\njr t6", False),
    ("li t0,7\nlui ra,2\nret", True),
])
def test_callee_return_proof(fixture_builder, body: str, safe: bool) -> None:
    """Only a proven return can rely on a later overwrite of the caller's t0."""
    assert _can_borrow_t0(fixture_builder, body) is safe


def _can_borrow_t0(fixture_builder, body: str) -> bool:
    _, up, functions = fixture_builder(f"""
        caller: mv s0,ra
            addi a0,a0,1
            jal ra,callee
            li t0,1
            mv ra,s0
            ret
        caller_end:
        callee: {body}
        callee_end:
        leaf: ret
        leaf_end:
        overwrite: li t2,4
            ret
        overwrite_end:
    """, ("caller", "callee", "leaf", "overwrite"))
    fn = functions["caller"]
    block, = fn.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        mask = up.isa.outline_link_mask(fn, block, block.instructions, 1, 1)
        return bool(mask & (1 << 5))


@pytest.mark.parametrize("fixture_builder", [64], indirect=True)
@pytest.mark.parametrize("save,between,load,safe", [
    (8, "c.sdsp s0,0(sp)", 8, True),
    (0, "c.sdsp s0,8(sp)", 0, True),
    (504, "c.sdsp s0,0(sp)", 504, True),
    (8, "c.sdsp s0,8(sp)", 8, False),
    (8, "sw a0,12(sp)", 8, False),
    (8, "sd a1,0(a0)", 8, False),
    (8, "addi sp,sp,16", 8, False),
    (8, "jal ra,leaf", 8, False),
    (8, "beqz a0,1f\nc.sdsp s0,8(sp)\n1: nop", 8, False),
    (8, "", 0, False), (8, "", 24, False), (8, "", 40, False),
    (8, "", 72, False), (8, "", 136, False), (8, "", 264, False),
    (0, "", 8, False), (24, "", 8, False), (40, "", 8, False),
    (72, "", 8, False), (136, "", 8, False), (264, "", 8, False),
])
def test_callee_stack_copy(fixture_builder, save: int, between: str, load: int, safe: bool) -> None:
    """Only a matching, unmodified full-width stack slot can restore the original ra."""
    body = f""".option rvc
        addi sp,sp,-512
        c.sdsp ra,{save}(sp)
        {between}
        c.ldsp ra,{load}(sp)
        addi sp,sp,512
        ret"""
    assert _can_borrow_t0(fixture_builder, body) is safe


@pytest.mark.parametrize("fixture_builder", [64], indirect=True)
@pytest.mark.parametrize("prefix", ["beqz a0,1f", "lui ra,2", ""])
def test_callee_stack_input(fixture_builder, prefix: str) -> None:
    """The store must be reached with the incoming return PC on each path."""
    body = f""".option rvc
        addi sp,sp,-16
        {prefix}
        c.sdsp ra,8(sp)
    1:  c.ldsp ra,8(sp)
        addi sp,sp,16
        ret"""
    assert _can_borrow_t0(fixture_builder, body) is (not prefix)


@pytest.mark.parametrize("fixture_builder", [64], indirect=True)
def test_callee_stack_offsets(fixture_builder) -> None:
    """Check every store and load field against GNU as, including all unequal pairs."""
    offsets = range(0, 512, 8)
    body = "".join(f"c.sdsp ra,{n}(sp)\nc.ldsp ra,{n}(sp)\n" for n in offsets)
    _, _, functions = fixture_builder(f".option rvc\ncallee:\n{body}ret\ncallee_end:", ("callee",))
    items = functions["callee"].basic_blocks[0].instructions
    assert len(items) == 129
    ra = 1 << 1
    for store, save in zip(offsets, items[:-1:2], strict=True):
        saved = _return_copies(save, ra, 0, 64) & ~ra
        for load, restore in zip(offsets, items[1:-1:2], strict=True):
            assert bool(_return_copies(restore, saved, 0, 64) & ra) is (store == load)


def test_callee_stack_width(fixture_builder) -> None:
    """The RV64 C.SDSP ra,8(sp) encoding is an unrelated FP store on RV32."""
    _, up, functions = fixture_builder("callee: .2byte 0xe406\nret\ncallee_end:", ("callee",))
    store = functions["callee"].basic_blocks[0].instructions[0]
    ra = 1 << 1
    saved = _return_copies(store, ra, 0, up.isa.xlen) & ~ra
    assert bool(saved) is (up.isa.xlen == 64)


@pytest.mark.parametrize("transfer", ["jr t0", ".option rvc\nc.jr t0"])
def test_alternate_return_proof(fixture_builder, transfer: str) -> None:
    """An intact ra cannot prove that a JR through t0 reaches the caller's overwrite."""
    _, up, functions = fixture_builder(f"""
        caller: addi a0,a0,1
            jal ra,callee
            li t6,1
            ret
        caller_end:
        callee: lui t0,2
            {transfer}
        callee_end:
    """, ("caller", "callee"))
    caller = functions["caller"]
    block, = caller.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        assert not up.isa.outline_link_mask(caller, block, block.instructions, 0, 1) & (1 << 31)


@pytest.mark.parametrize("middle", ["mv t2,ra\njal ra,inner\nmv ra,t2\nret", "j inner"])
@pytest.mark.parametrize("after", ["li t0,0", "add a0,a0,t0"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_precall_result_forwarded_through_returns(fixture_builder, middle, after, overwrite):
    _, up, functions = fixture_builder(f"""
        outer:  mv t1,ra
                jal ra,middle
                {after}
                mv ra,t1
                ret
        outer_end:
        middle: {middle}
        middle_end:
        inner:  mv t3,ra
                addi a0,a0,1
                jal ra,helper
                {"li t0,7" if overwrite else ""}
                mv ra,t3
                ret
        inner_end:
        helper: ret
        helper_end:
    """, ("outer", "middle", "inner", "helper"))
    inner = functions["inner"]
    block, = inner.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        assert bool(up.isa.outline_link_mask(inner, block, block.instructions, 1, 1) & (1 << 5)) is overwrite


@pytest.mark.parametrize("count,protected,offset,savings", [
    (3, False, 0, 0), (4, False, 0, 4), (4, True, 0, 0), (4, False, 4, 0),
])
def test_precall_full_match_charges_skips_and_requires_known_entry(fixture_builder, count, protected, offset, savings):
    names = ("first", "second", "third")
    body = "\n".join(f"addi a0,a0,{i + 1}" for i in range(count))
    source = "".join(
        f"{name}:\nmv t{index},ra\n{body}\nadd a0,ra,t{index}\njal ra,callee+{offset}\nmv ra,t{index}\nret\n{name}_end:\n"
        for index, name in enumerate(names, 1)
    )
    source += "callee:\nnop\nli t0,7\nret\ncallee_end:\nspare:\n.zero 128"
    image, up, functions = fixture_builder(source, (*names, "callee"))
    entries = frozenset({functions["callee"].start_address}) if protected else frozenset()
    eligible = [fn for fn in functions.values() if fn.start_address not in entries]
    with up.isa.outline_context(eligible):
        assert _compiler_opportunities(eligible, up.isa) == (3 if savings else 0)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    original = image.image_bytes()
    result = outliner.run_optimizer(image, up, up.isa, space, protected_entries=entries)
    assert result.matches
    assert sum(s.size for s in space) - 128 == savings
    if savings:
        match, = result.selected_matches
        assert not match.is_subset and match.estimated_savings == savings
    else:
        assert not result.selected_matches and image.image_bytes() == original


@pytest.mark.parametrize("setup,expected", [
    pytest.param("lla t3,helper\naddi a1,a1,1", "helper", id="unrelated-write"),
    pytest.param("lla t3,helper\nli t3,0", "zero", id="overwrite"),
    pytest.param("lla t3,helper\nmv t3,a0", None, id="runtime-input"),
    pytest.param("lla t3,helper\nlw t3,0(sp)", None, id="load"),
    pytest.param("lla t3,helper\njal ra,other", None, id="intervening-call"),
    pytest.param("lla t3,helper\nlla t3,other", "other", id="new-target"),
    pytest.param("lla t3,helper\naddi t3,t3,1", "helper", id="clear-low-bit"),
    pytest.param("lla t3,helper\naddi t3,t3,2", None, id="interior-target"),
    pytest.param("lla t1,helper\n.option rvc\nc.mv t3,t1\n.option norvc", "helper", id="compressed-copy"),
    pytest.param("lla t3,helper\nslli t3,t3,4\nbeqz a0,site\nsrli t3,t3,4", None, id="bypass-shift"),
    pytest.param("beqz a0,site\nlla t3,helper", None, id="bypass"),
    pytest.param("beqz a0,1f\nlla t3,helper\nj site\n1: lla t3,helper", "helper", id="agree"),
    pytest.param("beqz a0,1f\nlla t3,other\nj site\n1: lla t3,helper", None, id="disagree"),
    pytest.param("lla t3,helper\n1: bnez a0,1b", "helper", id="loop"),
    pytest.param("lla t3,helper\n1: beqz a0,site\naddi t3,t3,4\nj 1b", None, id="loop-write"),
    pytest.param("beqz a0,1f\njr a1\n1: lla t3,helper", None, id="unknown-local"),
])
def test_indirect_call_paths(fixture_builder, setup: str, expected: str | None):
    image, up, functions = fixture_builder(f"""
        subject:
            addi a0,a0,1
            {setup}
        site:
            jalr ra,0(t3)
            li t0,7
            ret
        subject_end:
        helper: nop
            ret
        helper_end:
        other: add a0,a0,t0
            ret
        other_end:
    """, ("subject", "helper", "other"))
    subject = functions["subject"]
    first = subject.basic_blocks[0]
    pc = image.symbol_address("site")
    site = next(i for b in subject.basic_blocks for i in b.instructions if i.address == pc)
    original = list(site.flows_to)
    # Address zero can be a real entry. A missing base must stay unknown.
    callers = {**functions, "zero": Function("zero", -1, 0, 4)}
    with up.isa.outline_context(list(functions.values()), callers=callers.values()):
        links = up.isa._call_links
        assert links.targets.get(id(site)) == (callers[expected].start_address if expected else None)
        assert bool(up.isa.outline_link_mask(subject, first, first.instructions, 0, 1) & (1 << 5)) is (expected == "helper")
    assert site.type is InstructionType.CALL_INDIRECT and site.flows_to == original


@pytest.mark.parametrize("for_liveness", [False, True])
def test_indirect_targets_at_function_ends_avoid_quadratic_scan(fixture_builder, for_liveness: bool) -> None:
    comparisons = 0

    class Start(int):
        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    count = 64
    names = tuple(f"fn{i}" for i in range(count))
    # Leave each destination outside the function and distinct from the next entry.
    source = "".join(f"{name}: call {name}_end\nret\n{name}_end: ret\n" for name in names)
    _, up, functions = fixture_builder(source, names)
    for fn in functions.values():
        fn.start_address = Start(fn.start_address)

    with patch.object(call_targets, "_function_targets", wraps=call_targets._function_targets) as analyze:
        targets = [target for _, target in call_targets.indirect_targets(
            functions.values(), up.isa.xlen, for_liveness=for_liveness,
        )]
    assert targets == [fn.start_address + fn.length for fn in functions.values()]
    assert analyze.call_count == count * (2 if for_liveness else 1)
    assert comparisons < 4 * count * count.bit_length()


def test_shifted_alternate_entry_keeps_possible_callee(fixture_builder):
    image, up, functions = fixture_builder("""
        subject: j hi
        site: jalr ra,%pcrel_lo(hi)(t3)
            ret
        hi: auipc t3,%pcrel_hi(helper)
            j site
        subject_end:
        helper: ret
        helper_end:
        other: lla t1,site
            slli t1,t1,4
            srli t1,t1,4
            jalr ra,0(t1)
            ret
        other_end:
    """, ("subject", "helper", "other"))
    up.build_xrefs()
    site = image.symbol_address("site")
    helper = functions["helper"]
    assert any(ref.from_ == Address.absolute(site) for ref in helper.incoming_references)
    # The other entry bypasses AUIPC. The outliner cannot assume that the
    # call always reaches helper, even though the normal path reaches it.
    with up.isa.outline_context(list(functions.values())):
        call = next(i for b in functions["subject"].basic_blocks for i in b.instructions if i.address == site)
        assert id(call) not in up.isa._call_links.targets


@pytest.mark.parametrize("bypass", ["none", "branch", "pair", "pointer", "opaque-setup", "opaque-call"])
def test_alternate_entry_to_indirect_call(fixture_builder, bypass: str):
    jump = {"branch": "j site", "pair": "call site\nret"}.get(bypass, "ret")
    pointer = ".word site" if bypass == "pointer" else ""
    _, up, functions = fixture_builder(f"""
        subject:
            addi a0,a0,1
        hi: auipc t3,%pcrel_hi(helper)
        site: jalr ra,%pcrel_lo(hi)(t3)
            li t0,7
            ret
        subject_end:
        helper: ret
        helper_end:
        other: {jump}
        other_end:
        {pointer}
    """, ("subject", "helper", "other"))
    if bypass == "pointer":
        up.build_xrefs(include_interior_pointers=True)
    subject = functions["subject"]
    block, = subject.basic_blocks
    if bypass.startswith("opaque"):
        block.instructions[1 if bypass == "opaque-setup" else 2].context_dependent = True
    with up.isa.outline_context(list(functions.values())):
        assert bool(up.isa.outline_link_mask(subject, block, block.instructions, 0, 1) & (1 << 5)) is (bypass == "none")


@pytest.mark.parametrize("observe", [False, True])
def test_protected_caller_cannot_prove_return_dead(fixture_builder, observe: bool):
    after = "add a0,a0,t0" if observe else "li t0,0"
    _, up, functions = fixture_builder(f"""
        protected: call subject
            {after}
            ret
        protected_end:
        second: jal ra,subject
            li t0,0
            ret
        second_end:
        subject: addi a0,a0,1
            call helper
            ret
        subject_end:
        helper: ret
        helper_end:
    """, ("protected", "second", "subject", "helper"))
    subject = functions["subject"]
    block, = subject.basic_blocks
    eligible = [fn for name, fn in functions.items() if name != "protected"]
    with up.isa.outline_context(eligible, callers=functions.values()):
        assert not up.isa.outline_link_mask(subject, block, block.instructions, 0, 1) & (1 << 5)


@pytest.mark.parametrize("register", ["t0", "t3"])
def test_resolved_jalr_still_reads_base(fixture_builder, register: str):
    _, up, functions = fixture_builder(f"""
        subject: lla {register},helper
            addi a0,a0,1
            jalr ra,0({register})
            li t0,7
            ret
        subject_end:
        helper: ret
        helper_end:
    """, ("subject", "helper"))
    subject = functions["subject"]
    block, = subject.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        assert up.isa._call_links.targets[id(block.instructions[3])] == functions["helper"].start_address
        assert bool(up.isa.outline_link_mask(subject, block, block.instructions, 2, 1) & (1 << 5)) is (register == "t3")


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("setup,low,target", [
    ("auipc t3,0xfffff", -3, 0xffc),
    ("auipc t3,0xffffe", 1, 0),
    ("lui t3,0xfffff", -1, -4098),
    ("li t3,31", -1, 30),
    ("li t3,0", -2, -2),
])
def test_indirect_address_width(tmp_path: Path, xlen: int, setup: str, low: int, target: int):
    obj = assemble(tmp_path, xlen, f".option norvc\n{setup}\njalr ra,{low}(t3)\nret")
    path = tmp_path / "calls.bin"
    binutils("objcopy", "-O", "binary", "-j", ".text", str(obj), str(path))
    destination = target % (1 << xlen)
    image = RawBinary(path, [Region(0x2000, 0, 12, 5)])
    up = Uplifter(f"riscv{xlen}", image)
    subject = Function("subject", 0, 0x2000, 12)
    up.uplift_function(subject)
    with up.isa.outline_context([subject], callers=[Function("target", -1, destination, 4)]):
        site = subject.basic_blocks[0].instructions[1]
        assert up.isa._call_links.targets[id(site)] == destination


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("kind", ["local", "alias", "compressed", "restored", "overwritten"])
def test_cli_redirected_return(tmp_path: Path, bits: int, kind: str) -> None:
    """The redirected callee consumes the distinct t0 set by each caller."""
    names = ("first", "second", "third")
    source = ".option norvc\n.global _start\n_start: li a0,0\n"
    source += "".join(f"jal ra,{name}\n" for name in names)
    source += "li a7,93\necall\nj .\n_start_end:\n"
    for i, name in enumerate(names):
        source += f"{name}: mv s{i},ra\nli t0,{23+i}\n"
        source += "".join(f"addi a0,a0,{n}\n" for n in range(1, 7))
        source += f"jal ra,callee\nli t0,{1+i}\nmv ra,s{i}\nret\n{name}_end:\n"
    tail = "add a0,a0,t0\nmv ra,t2\nret"
    body = {
        "local": f"jal t1,local\n{tail}\nlocal: mv ra,t1\nret",
        "alias": "lui ra,18\nret",
        "compressed": ".option rvc\nc.lui ra,18\nc.jr ra\n.option norvc",
        "restored": "lui ra,18\nmv ra,t2\nret",
        "overwritten": "li t0,13\nlui ra,18\nret",
    }[kind]
    source += f"callee: mv t2,ra\n{body}\ncallee_end:\nspare: .rept 32\nnop\n.endr\nret\nspare_end:\n"
    source += f".balign 4096\nhelper: {tail}\nhelper_end:\n"
    obj = assemble(tmp_path, bits, source)
    original, output, manifest = (tmp_path / name for name in ("original", "rewritten", "input.yaml"))
    binutils("ld", "-m", f"elf{bits}lriscv", "--no-relax", "-Ttext=0x11000", "-o", str(original), str(obj))
    image = Binary(original)
    assert image.symbol_address("helper") == 0x12000
    records = {}
    for name in ("_start", *names, "callee", "helper", "spare"):
        start = image.symbol_address(name)
        records[name] = dict(start_address=start, length=image.symbol_address(name + "_end") - start, file_offset=-1)
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{bits}", functions=records)))
    assert codezip.main([str(original), str(manifest), "-o", str(output)]) == 0
    expected = 63 + {"restored": 0, "overwritten": 39}.get(kind, 72)
    for path in (original, output):
        assert subprocess.run(_qemu_command(path, bits), timeout=10).returncode == expected
    rewritten = Binary(output)
    for name in names:
        word = int.from_bytes(rewritten.read(records[name]["start_address"] + 8, 4), "little")
        assert (word & 0xfff == 0x2ef) is (kind in ("restored", "overwritten"))


@pytest.mark.parametrize("xlen,shift", [
    (32, ""), (64, ""), (32, "srli s0,s0,4"), (64, "srli s0,s0,4"),
    (32, ".option rvc; c.srli s0,4; .option norvc"),
    (64, ".option rvc; c.srli s0,4; .option norvc"),
    (64, "srliw s0,s0,4"),
])
def test_cli_keeps_indirect_callee_across_backward_branch(tmp_path: Path, xlen: int, shift: str):
    # The linked PC fits in 28 bits, so the two shifts preserve the base.
    adjust = f"slli s0,s0,4; {shift}" if shift else ""
    obj = assemble(tmp_path, xlen, f"""
        .option norvc
        .global _start
    _start:
        j hi
    lo: jalr ra,%pcrel_lo(hi)(s0)
        li a7,93
        ecall
        j .
    hi: auipc s0,%pcrel_hi(helper)
        {adjust}
        j lo
    _start_end:
    helper:
        li a0,37
        ret
    helper_end:
    spare:
        nop
        ret
    spare_end:
    """)
    original, output, manifest = (tmp_path / name for name in ("original", "rewritten", "input.yaml"))
    binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", "-o", str(original), str(obj))
    before = Binary(original)
    records = {}
    for name in ("_start", "helper", "spare"):
        start = before.symbol_address(name)
        records[name] = dict(start_address=start, length=before.symbol_address(name + "_end") - start, file_offset=-1)
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{xlen}", functions=records)))
    assert codezip.main([str(original), str(manifest), "-o", str(output)]) == 0
    rewritten = Binary(output)
    helper = records["helper"]["start_address"]
    assert rewritten.read(helper, 8) == before.read(helper, 8)
    assert rewritten.read(records["spare"]["start_address"], 8) == b"\xff" * 8
    for path in (original, output):
        assert subprocess.run(_qemu_command(path, xlen), timeout=10).returncode == 37


_CALLS = {
    "direct": ("jal ra,{target}", ("jal",)),
    "relaxed": (".option push\n.option rvc\n.option relax\ncall {target}\n.option pop", ("jal",)),
    "pair": ("call {target}", ("auipc", "jalr")),
    "register": ("lla t3,{target}\njalr ra,0(t3)", ("auipc", "addi", "jalr")),
    "shifted": (
        "lla t3,{target}\nslli t3,t3,4\nsrli t3,t3,4\njalr ra,0(t3)",
        ("auipc", "addi", "slli", "srli", "jalr"),
    ),
    "compressed": (
        "lui t3,%hi({target})\naddi t3,t3,%lo({target})\n.option rvc\nc.jalr t3\n.option norvc",
        ("lui", "addi", "c.jalr"),
    ),
    "loaded": (
        "lla t4,ptr_{target}\n{load} t3,0(t4)\njalr ra,0(t3)",
        ("auipc", "addi", "{load}", "jalr"),
    ),
}


def _linked_call(disassembly: dict[int, str], pc: int, form: str, xlen: int) -> int:
    """Verify the linked sequence and return the address of the actual call."""
    expected = ("c.jal",) if form == "relaxed" and xlen == 32 else _CALLS[form][1]
    for offset, mnemonic in enumerate(expected):
        assert disassembly[pc + 4 * offset] == mnemonic.format(load="lw" if xlen == 32 else "ld")
    return pc + 4 * (len(expected) - 1)


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("incoming", _CALLS)
@pytest.mark.parametrize("form", ["direct", "shifted", "redirected"])
@pytest.mark.parametrize("read_link", [False, True])
def test_cli_alternate_link_bypasses_overwrite(
    tmp_path: Path, xlen: int, incoming: str, form: str, read_link: bool,
):
    # helper returns through ra straight to _start. It either receives the
    # original ra directly or restores it from t1 before returning.
    names = ("first", "second", "third")
    load = "lw" if xlen == 32 else "ld"
    source = ".option norvc\n.global _start\n_start:\nli s0,37\n"
    for name in names:
        source += _CALLS[incoming][0].format(target=name, load=load) + "\n"
    source += "mv a0,s0\nli a7,93\necall\nj .\n_start_end:\n"
    link = "ra" if form == "redirected" else "t0"
    call = "jal t0,helper" if form == "direct" else f"jalr {link},0(t3)"
    for i, name in enumerate(names):
        setup = "" if form == "direct" else f"lla t3,helper\nslli t3,t3,{i+1}\nsrli t3,t3,{i+1}"
        if form == "redirected":
            setup += "\nmv t1,ra"
        source += f"{name}:\n{setup}\nbody_{name}:\n{_BODY}\n"
        if read_link:
            source += f"add a0,a0,{link}\n"
        source += f"site_{name}: {call}\nli s0,{i}\nret\n{name}_end:\n"
    source += "helper:\n" + ("mv ra,t1\n" if form == "redirected" else "")
    source += "ret\nhelper_end:\nspare: .rept 32\nnop\n.endr\nret\nspare_end:\n"
    if incoming == "loaded":
        width = ".word" if xlen == 32 else ".dword"
        source += ".data\n" + "".join(f"ptr_{name}: {width} {name}\n" for name in names)
    obj = assemble(tmp_path, xlen, source)
    original, output, manifest = (tmp_path / name for name in ("original", "rewritten", "input.yaml"))
    binutils("ld", "-m", f"elf{xlen}lriscv", "--relax", "-o", str(original), str(obj))
    before = Binary(original)
    records = {}
    for name in ("_start", *names, "helper", "spare"):
        start = before.symbol_address(name)
        records[name] = dict(start_address=start, length=before.symbol_address(name + "_end") - start, file_offset=-1)
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{xlen}", functions=records)))
    assert codezip.main([str(original), str(manifest), "-o", str(output)]) == 0
    for path in (original, output):
        assert subprocess.run(_qemu_command(path, xlen), timeout=10).returncode == 37
    rewritten = Binary(output)
    for name in names:
        site = before.symbol_address(f"site_{name}")
        body = before.symbol_address(f"body_{name}")
        assert rewritten.read(site, 4) == before.read(site, 4)
        if read_link:
            assert rewritten.read(body, site - body) == before.read(body, site - body)
        else:
            rd = 1 if link == "ra" else 5
            assert int.from_bytes(rewritten.read(body, 4), "little") & 0xfff == (rd << 7 | 0x6f)


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("link,rd", [("t0", 5), ("t6", 31)])
@pytest.mark.parametrize("incoming", _CALLS)
@pytest.mark.parametrize("outgoing", _CALLS)
@pytest.mark.parametrize("mode", [
    "ignored", "reads", "preserves", "unknown", "outer", "forwarded", "overwrite", "conditional",
    "before_call", "after_call", "caller_overwrite",
])
def test_cli_precall_keeps_observable_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xlen: int, incoming: str, outgoing: str, mode: str,
    link: str, rd: int,
):
    names = ("first", "second", "third")
    load = "lw" if xlen == 32 else "ld"
    incoming_call = _CALLS[incoming][0]
    source = ".option norvc\n.global _start\n_start:\naddi sp,sp,-48\nli a0,0\n"
    outer = "" if mode in ("ignored", "reads", "preserves") else "add a0,a0,t0"
    if mode == "caller_overwrite":
        outer = "li t0,19\n" + outer
    for name in names:
        if mode == "forwarded":
            source += f"jal ra,bridge_{name}\n{outer}\n"
        else:
            source += f"call_{name}:\n{incoming_call.format(target=name, load=load)}\n{outer}\n"
    source += "li t0,0\nli a7,93\necall\nj .\n_start_end:\n"
    functions = ["_start", *names, "helper", "spare"]
    if mode == "forwarded":
        for name in names:
            functions.append(f"bridge_{name}")
            source += f"bridge_{name}:\nmv t1,ra\ncall_{name}:\n{incoming_call.format(target=name, load=load)}\n"
            source += f"mv ra,t1\nret\nbridge_{name}_end:\n"
    before_call = "li t0,11" if mode == "before_call" else ""
    after = {
        "preserves": "add a0,a0,t0\nli t0,13",
        "after_call": "li t0,13",
        "unknown": "li t0,13",
    }.get(mode, "")
    call = _CALLS[outgoing][0].format(target="helper", load=load)
    for i, name in enumerate(names):
        # Keep the call setup registers live across the candidate. Different
        # offsets keep the stores out of the repeated sequence.
        source += f"{name}:\nmv t2,ra\nli t0,37\n{_BODY}\n"
        source += f"sw ra,{12*i}(sp)\nsw t3,{12*i+4}(sp)\nsw t4,{12*i+8}(sp)\n{before_call}\n"
        source += f"inner_{name}:\n{call}\n{after}\nmv ra,t2\nret\n{name}_end:\n"
    # The callee consumes the numeric return address on every invocation.
    effect = {
        "reads": "add a0,a0,t0\nli t0,9",
        "overwrite": "li t0,9",
        "conditional": "bnez t2,1f\nli t0,9\n1:",
    }.get(mode, "")
    source += f"helper:\nadd a0,a0,ra\n{effect}\nret\nhelper_end:\nspare:\n.rept 32\nnop\n.endr\nret\nspare_end:\n"
    pointers = list(names) if incoming == "loaded" else []
    if outgoing == "loaded":
        pointers.append("helper")
    if pointers:
        width = ".word" if xlen == 32 else ".dword"
        source += ".data\n.p2align 3\n" + "".join(f"ptr_{name}: {width} {name}\n" for name in pointers)
    obj = assemble(tmp_path, xlen, source.replace("t0", link))
    original, output, manifest = (tmp_path / name for name in ("original", "rewritten", "input.yaml"))
    # Only the "relaxed" sequence enables relaxation in the assembler.
    binutils("ld", "-m", f"elf{xlen}lriscv", "--relax", "-o", str(original), str(obj))
    before = Binary(original)
    records = {}
    for name in functions:
        if name == "helper" and mode == "unknown":
            continue
        start = before.symbol_address(name)
        length = before.symbol_address(name + "_end") - start
        records[name] = dict(start_address=start, length=length, file_offset=-1)
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{xlen}", functions=records)))

    observed = {}
    analyze = riscv.analyze_calls

    def record_calls(eligible, definite_write, callers, bits):
        lifted = list(callers)
        links = analyze(eligible, definite_write, lifted, bits)
        for fn in lifted:
            for block in fn.basic_blocks:
                for item in block.instructions:
                    if item.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
                        observed[item.address] = item.type, links.targets.get(id(item))
        return links

    monkeypatch.setattr(riscv, "analyze_calls", record_calls)
    assert codezip.main([str(original), str(manifest), "-o", str(output)]) == 0
    rewritten = Binary(output)
    assert original.stat().st_size == output.stat().st_size
    expected = subprocess.run(_qemu_command(original, xlen), timeout=10).returncode
    assert 0 <= expected <= 255
    assert subprocess.run(_qemu_command(output, xlen), timeout=10).returncode == expected

    listing = binutils("objdump", "-d", "-M", "no-aliases", str(original))
    disassembly = {int(pc, 16): op for pc, op in re.findall(r"^\s*([\da-f]+):\s+[\da-f]+\s+(\S+)", listing, re.M)}
    shared = set()
    isa = Uplifter(f"riscv{xlen}", rewritten).isa
    # A local overwrite before the call works even with an unknown callee.
    # A later overwrite also needs proof that the callee cannot read the link.
    unresolved = {"loaded", "shifted"}
    safe = mode == "before_call" or (mode in ("overwrite", "after_call") and outgoing not in unresolved)
    for name in names:
        start, size = records[name]["start_address"], records[name]["length"]
        for pc, form, target in (
            (before.symbol_address("call_" + name), incoming, start),
            (before.symbol_address("inner_" + name), outgoing, None if mode == "unknown" else before.symbol_address("helper")),
        ):
            site = _linked_call(disassembly, pc, form, xlen)
            kind = InstructionType.CALL if form in ("direct", "relaxed") else InstructionType.CALL_INDIRECT
            assert observed[site] == (kind, None if form in unresolved else target)
            length = 2 if disassembly[site].startswith("c.") else 4
            assert rewritten.read(site, length) == before.read(site, length)
        if safe:
            assert int.from_bytes(rewritten.read(start + 8, 4), "little") & 0xfff == (rd << 7 | 0x6f)
            destination = isa.decode_flows(rewritten, start + 8).flows_to[0]
            shared.add(destination)
            assert int.from_bytes(rewritten.read(destination.value + 24, 4), "little") == (rd << 15 | 0x67)
            assert rewritten.read(destination.value, 24) == before.read(start + 8, 24)
        else:
            assert rewritten.read(start, site + length - start) == before.read(start, site + length - start)
        resume = site + length
        end = start + size
        # A non-linking JAL may redirect an exact post-call suffix.
        while resume < end:
            instruction = isa.disassemble(before, resume)
            if rewritten.read(resume, instruction.length) != instruction.original_data:
                word = int.from_bytes(rewritten.read(resume, 4), "little")
                assert word & 0xfff == 0x6f or word & 0xe003 == 0xa001
                target, = isa.decode_flows(rewritten, resume).flows_to
                assert rewritten.read(target.value, end - resume) == before.read(resume, end - resume)
                break
            resume += instruction.length
    assert len(shared) == int(safe)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("offset", [0, 4])
@pytest.mark.parametrize("high", ["1310", "3310"])
def test_removal_preserves_split_marker(tmp_path: Path, bits: int, listed: bool, offset: int, high: str) -> None:
    """Semihosting 1.0 §1.1. The preceding jump contributes bytes to EBREAK - 4."""
    base = 0x400000
    path = tmp_path / "code"
    args = codezip.build_arg_parser().parse_args([str(path), str(tmp_path / "functions.yaml")])
    for shift in (6, 7):
        # JAL x0,+0x30900 supplies the entry marker. JAL x0,+0x30902 lacks it.
        raw = bytes.fromhex("13051500")[:offset]
        raw += bytes.fromhex(f"6f00{high} f001 73001000 1350{shift << 4:02x}40 67800000")
        cut = offset + 4
        path.write_bytes(raw)
        image = RawBinary(path, [Region(base, 0, cut, 5), Region(base + cut, cut, 14, 5)])
        image.riscv_march = f"rv{bits}ic"
        up = Uplifter(f"riscv{bits}", image)
        jump = Function("jump", 0, base, cut)
        up.uplift_function(jump, require_terminator=True)
        up.build_xrefs()
        up.build_xrefs()  # A second scan must not duplicate the implicit read.
        observed = base + cut - 2
        reference = Reference(Address.absolute(base + cut + 2), Address.absolute(observed))
        assert jump.incoming_references == ([reference] if shift == 7 else [])
        assert up.accessed_code == ({observed} if shift == 7 else set())
        assert codezip._protected_interiors(up, {}) == ({base} if shift == 7 else set())
        assert up.isa.tail_context(jump) == (shift != 7)
        functions = [Function("jump", 0, base, cut)]
        if listed:
            functions.append(Function("worker", cut, base + cut, 14))
        parsed = ParseResult(f"riscv{bits}", functions)
        receipt = {}
        assert codezip.run_pipeline(args, binary=image, parsed=parsed, protected_entries=frozenset({base + cut}),
                                    in_memory_receipt=receipt) == 0
        if shift == 7:
            assert not receipt["freed"]
            assert image.image_bytes() == raw
        else:
            assert receipt["freed"] == [dict(address=base, length=cut, permissions="rx")]
            assert image.image_bytes() == b"\xff" * cut + raw[cut:]


@pytest.mark.parametrize("marker", ["shift", "split", "existing"])
@pytest.mark.parametrize("exit_shift", [6, 7])
def test_outlining_preserves_breakpoint(fixture_builder, marker: str, exit_shift: int) -> None:
    """Semihosting 1.0 §1.1. A debugger reads both words adjacent to EBREAK."""
    names = ("first", "second", "third")
    source = ".balign 16\nspare: .zero 256\n"
    for i, name in enumerate(names):
        # Reordering the ADDIs can leave an entry marker next to EBREAK.
        # The same four bytes can straddle a regular and a compressed
        # instruction. Also check the reverse, hiding an existing marker.
        body = [f"addi a0,a0,{n}" for n in range(1, 9)]
        if marker == "shift":
            body[3:3] = [f"li t0,{5 + i}", "slli zero,zero,31" if not i else f"li a2,{90 + i}"]
        else:
            body[3:3] = [".option rvc", f"c.li t0,{5 + i}", ".option norvc"]
            parts = [
                "addi a6,t1,257" if not i or marker == "existing" else f"li a2,{90 + i}",
                ".option rvc", "c.addi4spn a2,sp,204" if not i else "c.addi a1,-1", ".option norvc",
            ]
            offset = len(body) if marker == "existing" else 6
            body[offset:offset] = parts
        body += ["ebreak", f"srai zero,zero,{exit_shift}" if not i else f"addi a3,a3,{80 + i}",
                 f"addi a4,a4,{50 + i}", "ret"]
        source += f"{name}:\n" + "\n".join(body) + f"\n{name}_end:\n"
    image, up, functions = fixture_builder(source, names)
    pc = functions["first"].start_address + 40
    before = image.read(pc - 4, 12)
    entry = "1310f001" if marker == "existing" else "13058500"
    exit_word = "13507040" if exit_shift == 7 else "13506040"
    assert before == bytes.fromhex(f"{entry} 73001000 {exit_word}")
    assert up.isa.tail_context(functions["first"]) == (exit_shift != 7)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 256)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    assert image.read(pc, 8) == before[4:]
    if exit_shift == 7:
        assert image.read(pc - 4, 4) == before[:4]
    assert result.selected_matches
    for name in names:
        first = functions[name].basic_blocks[0].instructions[0]
        assert (first.type is InstructionType.OUTLINE_RESULT_CALL) == (name != "first" or exit_shift == 6)


@pytest.mark.usefixtures("call_outlining")
def test_outline_drops_live_link_site_and_leaves_stack_operands_alone(fixture_builder):
    body = """
        addi sp,sp,-16
        sw a0,4(sp)
        lw a0,4(sp)
        addi a0,a0,3
        addi sp,sp,16
    """
    source = "\n".join(
        f"{name}:\n{body}\n"
        f"{'add a0,a0,t0' if name == 'live' else 'li t0,7'}\n"
        f"jalr zero,ra,0\n{name}_end:\n"
        for name in ("safe_a", "safe_b", "live")
    )
    source += "\nspare:\n.zero 128\n"
    image, uplifter, functions = fixture_builder(source, ("safe_a", "safe_b", "live"))
    live = functions["live"]
    original_live = image.read(live.start_address, live.length)
    safe = functions["safe_a"]
    expected_body = image.read(safe.start_address, safe.length - 8)
    start = image.symbol_address("spare")
    assert start is not None
    free_space = [FreeSpace(Address.absolute(start), 128, "test")]
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, free_space)

    assert result is not None
    assert len(result.selected_matches) == len(result.extracted_instructions) == 1
    shared = result.extracted_instructions[0]
    shared_address = shared.start_location.value
    assert image.read(shared_address, len(expected_body)) == expected_body
    ret = image.read(shared_address + len(expected_body), 4)
    assert ret == bytes.fromhex("67800200")  # jalr zero,0(t0)
    assert [state.name for state in shared.instructions[-1].depends_on] == ["t0"]
    assert image.read(live.start_address, live.length) == original_live
    for name in ("safe_a", "safe_b"):
        call = functions[name].basic_blocks[0].instructions[0]
        assert call.type is InstructionType.OUTLINE_RESULT_CALL
        assert [state.name for state in call.modifies] == ["t0"]
        decoded = uplifter.isa.decode_flows(image, call.address)
        assert decoded.flows_to == (Address.absolute(shared_address), Address.absolute(call.address + 4))
        assert ((int.from_bytes(call.original_data, "little") >> 7) & 31) == 5
    assert sum(space.size for space in free_space) == 128 + 2 * (20 - 4) - (20 + 4)


_REGISTERS = (
    "zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 "
    "s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6"
).split()


@pytest.mark.parametrize("xlen", [32, 64])
def test_link_encodings_against_binutils(tmp_path, xlen):
    isa = create_isa(f"riscv{xlen}")
    registers = [1, *range(5, 32)]
    assert set(isa.outline_registers) == set(registers)
    for rd in (-1, 0, 2, 3, 4, 32):
        with pytest.raises(ValueError):
            isa.make_call_instruction(rd)
        with pytest.raises(ValueError):
            isa.make_return_instruction(rd)

    for data in (b"\x6f\x00\x00\x00", b"\xef\x01\x00\x00", b"\x93\x02\x00\x00", b"\xef\x02"):
        call = isa.make_call_instruction()
        call.original_data = data
        assert not isa.can_encode(call, 0)
        with pytest.raises(ValueError):
            isa.set_instruction_target(call, Address.absolute(0x1000))

    base = 0x400000
    for distance in (-1048576, 1048574):
        source = "\n".join(f"jal x{rd},.{distance:+d}\njalr zero,0(x{rd})" for rd in registers)
        obj = assemble(tmp_path, xlen, ".option norvc\n" + source)
        linked = tmp_path / "links.elf"
        binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", f"-Ttext={base:#x}", "-e", "0",
                 "-o", str(linked), str(obj))
        image = Binary(linked)
        for index, rd in enumerate(registers):
            pc = base + 8 * index
            call = isa.make_call_instruction(rd)
            call.address = pc
            ret = isa.make_return_instruction(rd)
            assert [s.name for s in call.modifies] == [_REGISTERS[rd]]
            assert ret.depends_on == call.modifies
            dest = Address.absolute(pc + distance)
            patched = isa.set_instruction_target(call, dest)
            assert patched.original_data == image.read(pc, 4)
            assert ret.original_data == image.read(pc + 4, 4)
            assert patched.flows_to == [dest, Address.absolute(pc + 4)]
            assert isa.can_encode(patched, pc) and isa.can_encode(ret, pc + 4)
            assert not isa.can_encode(patched, pc + (2 if distance < 0 else -2))
            for bad in (-1048578, 1048576, 1):
                with pytest.raises(ValueError):
                    isa.set_instruction_target(call, Address.absolute(pc + bad))
            # A raw JAL outside the conventional pair has no proven continuation.
            flow = isa.decode_flows(image, pc)
            assert flow.type is (InstructionType.CALL if rd in (1, 5) else InstructionType.BRANCH)
            assert flow.flows_to[0] == dest


def test_link_requires_untouched_register_and_definite_write(fixture_builder):
    names = tuple(f"site{i}" for i in range(32))
    # The candidate must leave even the excluded registers untouched.
    source = "".join(f"{name}: lui zero,1\nli x{i},1\nret\n{name}_end:\n" for i, name in enumerate(names))
    _, up, functions = fixture_builder(source, names)
    for rd, fn in enumerate(functions.values()):
        block, = fn.basic_blocks
        assert up.isa.outline_link_mask(fn, block, block.instructions, 0, 1) == (
            0 if rd in (0, 2, 3, 4) else 1 << rd
        )


@pytest.mark.parametrize("body,after,expected", [
    ("add a0,a0,a5", "li a5,1", 0),
    ("mv a5,a0", "li a5,1", 0),
    ("sw a0,0(sp)", "lw a5,0(a5)", 0),
    ("sw t0,0(sp)", "li a5,1", 1 << 15),
    ("mv t0,a0", "li t0,1\n.option rvc\nc.li a5,1", 1 << 15),
    ("mv t0,a0", "beqz a1,1f\nli a5,1\nret\n1: li a5,2", 1 << 15),
    ("mv t0,a0", "beqz a1,1f\nli a5,1\nret\n1: li t6,1", 0),
    ("mv t0,a0", "1: bnez a1,1b\nli t6,1", 1 << 31),
    ("mv t0,a0", "ecall\nli t6,1", 0),
    ("mv t0,a0", "jalr ra,0(ra)", 0),
    ("mv t0,a0", "jalr ra,0(t1)", 1 << 1),
    ("mv t0,a0", ".option rvc\nc.jalr ra", 0),
    ("mv t0,a0", ".option rvc\nc.jalr t1", 1 << 1),
    ("mv t0,a0", "jalr ra,0(t1)\nli t6,1", 1 << 1),
    ("mv t0,a0", "lr.w a0,(a1)\nsc.w a0,a2,(a1)\nli t6,1", 0),
])
def test_link_choices_on_every_path(fixture_builder, body, after, expected):
    _, up, functions = fixture_builder(f"site: {body}\n{after}\nret\nsite_end:", ("site",))
    fn = functions["site"]
    block = fn.basic_blocks[0]
    assert up.isa.outline_link_mask(fn, block, block.instructions, 0, 1) == expected
    assert up.isa.contiguous_outline_links(fn, block)(0, 1) == [expected]
    assert up.isa.can_outline_region(fn, block, block.instructions, 0, 1) is bool(expected)
    rows = summarize_link_graph(fn, up.isa._definitely_writes_link)
    assert rows is not None
    assert solve_link_graph(rows) == list(live_block_exits(fn, up.isa._definitely_writes_link).values())


@pytest.mark.parametrize("kills,chosen,participants", [
    (("a5", "a5", "a5"), 15, (0, 1, 2)),
    (("t0 a5", "t0 a5", "a5"), 15, (0, 1, 2)),
    (("t0 a5", "t0 a5", "t0 a5"), 5, (0, 1, 2)),
    (("t0 a5", "t0", "a5", "a5"), 15, (0, 2, 3)),
    (("t0", "a5", "t6"), None, ()),
])
def test_common_link_at_profitable_sites(fixture_builder, kills, chosen, participants):
    names = tuple(f"site{i}" for i in range(len(kills)))
    source = ""
    for i, name in enumerate(names):
        writes = "\n".join(f"li {reg},{i + 1}" for reg in kills[i].split())
        source += f"{name}:\n{_BODY}\n{writes}\nret\n{name}_end:\n"
    image, up, functions = fixture_builder(source + "spare: .zero 128", names)
    original = {name: image.read(fn.start_address, fn.length) for name, fn in functions.items()}
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    assert len(result.plans) == int(chosen is not None)
    selected = []
    for i, fn in enumerate(functions.values()):
        pc = fn.start_address
        if i not in participants:
            assert image.read(pc, fn.length) == original[fn.name]
            continue
        call = fn.basic_blocks[0].instructions[0]
        assert call.type is InstructionType.OUTLINE_RESULT_CALL
        assert [s.name for s in call.modifies] == [_REGISTERS[chosen]]
        assert call.flows_to[0] == result.extracted_instructions[0].start_location
        selected.append(call)
        assert (int.from_bytes(image.read(pc, 4), "little") >> 7) & 31 == chosen
    if participants:
        shared, = result.extracted_instructions
        assert all(shared.instructions[-1].depends_on == call.modifies for call in selected)
        assert int.from_bytes(image.read(shared.start_location.value + 24, 4), "little") == (chosen << 15 | 0x67)
        assert sum(s.size for s in space) - 128 == len(participants) * 20 - 28


@pytest.mark.usefixtures("call_outlining")
def test_links_survive_subset_selection_and_placement(fixture_builder):
    # Including the last write in a full match leaves no register available.
    # The two profitable prefixes require different links in the same pass.
    names = ("left", "right", "third", "fourth")
    bodies = (_BODY, _BODY.replace("a0", "t0"))
    source = "".join(f"{name}:\n{bodies[i // 2]}\nli {('a5', 't6')[i // 2]},7\nret\n{name}_end:\n"
                     for i, name in enumerate(names))
    image, up, functions = fixture_builder(source + "spare: .zero 128", names)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.extract_instruction_regions(image, up, up.isa)
    assert len(result.plans) == 2 and all(p.match.is_subset for p in result.plans)
    for match in result.matches:
        plan = outliner.try_generate_replacement_bytes(match, up.isa)
        assert plan is not None and plan.match.is_subset
        expected = "a5" if plan.match.blocks[0].containing_function.name in names[:2] else "t6"
        assert all(r.call.modifies[0].name == expected for r in plan.replacements)
    result = outliner.relink_in_instructions(image, up, up.isa, result, space)
    assert len(result.extracted_instructions) == 2
    for i, fn in enumerate(functions.values()):
        link = (15, 31)[i // 2]
        pc = fn.start_address
        assert int.from_bytes(image.read(pc, 4), "little") & 0xfff == (link << 7 | 0x6f)
        target = up.isa.decode_flows(image, pc).flows_to[0].value
        assert int.from_bytes(image.read(target + 24, 4), "little") == (link << 15 | 0x67)


def test_opaque_instructions_cannot_supply_link_proofs(fixture_builder):
    _, up, functions = fixture_builder("site: add a0,a0,a1\nli a5,7\nret\nsite_end:", ("site",))
    fn = functions["site"]
    block, = fn.basic_blocks
    candidate, write, _ = block.instructions
    candidate.context_dependent = True
    assert not up.isa.is_outlinable(candidate)
    assert not up.isa.can_reorder_across(candidate)
    candidate.context_dependent = False
    write.context_dependent = True
    assert not up.isa.can_outline_region(fn, block, block.instructions, 0, 1)


@pytest.mark.parametrize("fallback", [False, True])
def test_batch_merges_link_masks(fixture_builder, monkeypatch, fallback):
    import gpu

    _, up, functions = fixture_builder("""
        site: add a0,a0,a1
            beqz a0,1f
            li t0,1
            li a5,1
            ret
        1:  li t0,2
            li a5,2
            ret
        site_end:
    """, ("site",))
    fn = functions["site"]
    block = fn.basic_blocks[0]
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(riscv, "_GPU_MIN_BLOCKS_PER_FUNCTION", 1)
    monkeypatch.setattr(riscv, "_GPU_MIN_LINK_BATCH_BLOCKS", 1)

    def solve(rows, offsets):
        assert list(offsets) == [0, 3]
        assert list(rows) == [0, 0, 2, 1, 2, 1, -1, -1, 2, 1, -1, -1]
        return bytes([2, 2, 2]) if fallback else bytes([0, 1, 1])

    monkeypatch.setattr(gpu, "riscv_link_liveness", solve)
    up.isa.prepare_outline_liveness([fn])
    assert up.isa._outline_liveness[id(fn)][1] == live_block_exits(fn, up.isa._definitely_writes_link)
    assert up.isa.outline_link_mask(fn, block, block.instructions, 0, 1) == (1 << 5 | 1 << 15)


def test_nested_callee_proves_different_links_per_path(fixture_builder):
    _, up, functions = fixture_builder("""
        site: add a0,a0,a1
            mv t2,ra
            jal ra,middle
            li t6,1
            mv ra,t2
            ret
        site_end:
        middle: mv t3,ra
            jal ra,leaf
            mv ra,t3
            ret
        middle_end:
        leaf: beqz a0,1f
            li t0,1
            ret
        1:  li t0,2
            add a0,a0,t5
            ret
        leaf_end:
    """, ("site", "middle", "leaf"))
    fn = functions["site"]
    block, = fn.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        mask = up.isa.outline_link_mask(fn, block, block.instructions, 0, 1)
        # t2 and t3 are overwritten by the link saves. t6 passes unchanged
        # through both callees before the continuation overwrites it.
        assert mask == sum(1 << i for i in (5, 7, 28, 31))


def test_link_after_reordering(fixture_builder):
    _, up, functions = fixture_builder("""
        site: addi a0,a0,1
            li a5,7
            addi t0,t0,3
            ret
        site_end:
    """, ("site",))
    fn = functions["site"]
    block, = fn.basic_blocks
    first, write, last, ret = block.instructions
    assert up.isa.outline_link_mask(fn, block, [first, last, write, ret], 0, 2) == 1 << 15
    assert not up.isa.outline_link_mask(fn, block, [write, first, last, ret], 1, 2)


def test_alternate_call_rejects_unencodable_placement(fixture_builder):
    _, uplifter, _ = fixture_builder("nop", ())
    isa = uplifter.isa
    call = isa.make_call_instruction()
    assert isa.can_encode(call, 0x1000)
    with pytest.raises(ValueError):
        isa.set_instruction_target(call, Address.absolute(0x100000))
    with pytest.raises(ValueError):
        isa.set_instruction_target(call, Address.absolute(3))


@pytest.mark.parametrize("start,gap", [(0, 0x310000), (0x100000, 0x310000), (0x100000, 0x1f0000)])
def test_relink_skips_impossible_placements(fixture_builder, monkeypatch, start, gap):
    body = """
        addi a0,a0,1
        addi a1,a1,2
        addi a2,a2,3
        addi a3,a3,4
        li t0,7
        jalr zero,ra,0
    """
    image, uplifter, _ = fixture_builder(
        f".org {start:#x}\nleft:\n{body}\nleft_end:\n"
        f".org {start + gap:#x}\nright:\n{body}\nright_end:\n",
        ("left", "right"),
    )
    result = outliner.extract_instruction_regions(image, uplifter, uplifter.isa)
    assert result is not None and result.plans

    def unexpected_placement(*args):
        pytest.fail("the source extents cannot share any call target")

    monkeypatch.setattr(outliner, "_place_targets", unexpected_placement)
    before = image.image_bytes()
    result = outliner.relink_in_instructions(image, uplifter, uplifter.isa, result, [])
    assert not result.selected_matches
    assert not result.free_space
    assert image.image_bytes() == before


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.usefixtures("call_outlining")
def test_relink_can_place_a_shared_target_across_address_wrap(tmp_path, xlen):
    body = bytes.fromhex("13051500 93852500 13063600 93864600 93020000 67800000")
    path = tmp_path / "wrap.bin"
    path.write_bytes(body * 2 + bytes(128))
    low, high, spare = 0x2000, (1 << xlen) - 0x2000, 0x1000
    image = RawBinary(path, [
        Region(low, 0, len(body), 5), Region(high, len(body), len(body), 5),
        Region(spare, 2 * len(body), 128, 5),
    ])
    uplifter = Uplifter(f"riscv{xlen}", image)
    for name, address in (("low", low), ("high", high)):
        uplifter.uplift_function(Function(name, image.virtual_to_file(address), address, len(body)))

    free = [FreeSpace(Address.absolute(spare), 128, "test")]
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, free)
    assert result is not None and len(result.selected_matches) == 1
    for address in (low, high):
        assert uplifter.isa.decode_flows(image, address).flows_to[0] == Address.absolute(spare)


@pytest.mark.parametrize("xlen,op", [(32, "sh1add"), (64, "sh1add"), (64, "sh1add.uw")])
def test_zba_indirect_call_retains_callee_without_liveness_assumptions(tmp_path, xlen, op):
    obj = assemble(tmp_path, xlen, f"""
        .option norvc
        lui t0,0x30
        li t1,128
        {op} t0,t1,t0
        jalr ra,32(t0)
        ret
    """, "_zba")
    path = tmp_path / "call.bin"
    binutils("objcopy", "-O", "binary", "-j", ".text", str(obj), str(path))
    image = RawBinary(path, [Region(0x2000, 0, 20, 5)])
    image.riscv_march = f"rv{xlen}i_zba"
    up = Uplifter(f"riscv{xlen}", image)
    fn = Function("subject", 0, 0x2000, 20)
    up.uplift_function(fn)
    call = fn.basic_blocks[0].instructions[3]
    assert list(call_targets.indirect_targets([fn], xlen)) == [(call, 0x30120)]
    assert not list(call_targets.indirect_targets([fn], xlen, for_liveness=True))


@pytest.mark.usefixtures("call_outlining")
@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("hint", ["", ".4byte 0x00200033", ".2byte 0x900a"], ids=["none", "ntl.p1", "c.ntl.p1"])
def test_zihintntl_outline_context(tmp_path: Path, bits: int, hint: str) -> None:
    """An actual hint protects its consumer. An unrelated vector instruction stays in place."""
    names = ("first", "second", "third")
    source = """
        .option norvc
        .global _start
    _start:
        addi sp,sp,-16
        sw zero,0(sp)
        vsetivli zero,1,e8,m1,ta,ma
        vmv.v.i v8,0
        vmv.v.i v24,2
        li a0,0
        jal ra,first
        jal ra,second
        jal ra,third
        li a7,93
        ecall
    spare:
        .zero 128
    """
    for i, name in enumerate(names):
        source += f"""
        {name}:
            vadd.vv v8,v8,v24
            {hint}
            lw a1,0(sp)
            add a0,a0,a1
            {_BODY}
            li t0,{i}
            vmv.x.s t1,v8
            add a0,a0,t1
            ret
        {name}_end:
        """
    original, output = tmp_path / "original", tmp_path / "rewritten"
    obj = assemble(tmp_path, bits, source, "v")
    binutils("ld", "-m", f"elf{bits}lriscv", "--no-relax", "-o", str(original), str(obj))
    image = Binary(original)
    # Older assemblers can emit the HINT words without naming the extension.
    image.riscv_march = f"rv{bits}gcv_zihintntl"
    up = Uplifter(f"riscv{bits}", image)
    functions = []
    for name in names:
        start = image.symbol_address(name)
        end = image.symbol_address(name + "_end")
        assert start is not None and end is not None
        fn = Function(name, image.virtual_to_file(start), start, end - start)
        up.uplift_function(fn)
        assert up.isa.tail_context(fn) is (not hint)
        assert (up.isa._outline_exits(fn) is not None) is (not hint)
        functions.append(fn)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    if hint:
        assert not result.selected_matches
        assert image.image_bytes() == original.read_bytes()
    else:
        shared, = result.extracted_instructions
        before = Binary(original)
        for fn in functions:
            assert image.read(fn.start_address, 4) == before.read(fn.start_address, 4)
            call = fn.basic_blocks[0].instructions[1]
            assert call.type is InstructionType.OUTLINE_RESULT_CALL
            assert call.flows_to[0] == shared.start_location
    image.write_to_disk(output)
    for path in (original, output):
        command = _qemu_command(path, bits)
        command[-1:-1] = ["-cpu", f"rv{bits},v=true"]
        # The three vector results 2, 4 and 6 feed the scalar accumulations.
        assert subprocess.run(command, timeout=10).returncode == 134


def test_zicfilp_outline_link_selection(fixture_builder):
    image, up, functions = fixture_builder("""
        subject: add a0,a0,a1
        li t1,2
        li t2,3
        ret
        subject_end:
    """, ("subject",))
    fn = functions["subject"]
    block = fn.basic_blocks[0]
    image.riscv_march = f"rv{up.isa.xlen}ic_zicfilp"
    protected = Uplifter(up.isa.name, image).isa
    for isa, mask in [(up.isa, (1 << 6) | (1 << 7)), (protected, 1 << 7)]:
        assert isa.outline_link_mask(fn, block, block.instructions, 0, 1) == mask
        assert isa.contiguous_outline_links(fn, block)(0, 1) == [mask]
        assert isa.make_return_instruction(7)
    with pytest.raises(ValueError):
        protected.make_return_instruction(6)
    with pytest.raises(ValueError):
        protected.make_call_instruction(6)
