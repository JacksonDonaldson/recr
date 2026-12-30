"""Arm DDI 0406C.c A8.3–4 and DDI 0403E.e A7.7, literal accesses to code."""

from __future__ import annotations

from pathlib import Path

import pytest

from binary.raw import RawBinary, Region
import codezip
from ir import Address, Function, Reference
from isa import create_isa
from parsers.base import ParseResult
from test.isa.test_cortex_m3 import Image, assemble
from uplifter import Uplifter


BASE = 0x8001000
STATES = ("armv7a", "armv7a_thumb")


@pytest.mark.parametrize("name", STATES)
@pytest.mark.parametrize("op,offset,size", [
    ("ldrb r0,", 5, 1), ("ldrsb r0,", -5, 1), ("ldrh r0,", 1, 2), ("ldrsh r0,", -8, 2),
    ("ldr r0,", 3, 4), ("ldr pc,", 4, 4), ("ldrd r0,r1,", -8, 8),
    ("vldr s2,", 4, 4), ("vldr d3,", -4, 8), ("pld ", 8, 0), ("pli ", 4, 0),
])
def test_arm_literal_halfwords(tmp_path: Path, name: str, op: str, offset: int, size: int) -> None:
    """Check every overlapping halfword, even for an odd start or a wrapped effective address."""
    _check_literal_halfwords(tmp_path, name, op, offset, size)


@pytest.mark.parametrize("op,offset,size", [
    ("str r0,", 3, 4), ("str pc,", 4, 4), ("strb r0,", -5, 1), ("strh r0,", 1, 2),
    ("strd r0,r1,", -8, 8), ("vstr s2,", 4, 4), ("vstr d3,", -4, 8),
])
def test_arm_store_halfwords(tmp_path: Path, op: str, offset: int, size: int) -> None:
    """A32 stores through PC must protect every halfword that a store can overwrite."""
    _check_literal_halfwords(tmp_path, "armv7a", op, offset, size)


def _check_literal_halfwords(tmp_path: Path, name: str, op: str, offset: int, size: int) -> None:
    isa = create_isa(name)
    state = ".thumb" if isa.thumb else ".arm"
    raw = assemble(tmp_path, f"{state}\n.fpu vfpv3-d16\n{op}[pc,#{offset}]", "cortex-a9")
    mask = (1 << 32) - 1
    for base in (BASE, 0, (1 << 32) - 12):
        pc = base + (2 if isa.thumb else 0)
        start = (base + (4 if isa.thumb else 8) + offset) & mask
        image = Image(raw, pc)
        item = isa.disassemble(image, pc)
        assert isa.literal_span(item) == ((start, start + size) if size else None)
        targets = {(start + n) & mask for n in range(-3, 11)}
        expected = [(pc, at & mask) for at in range(start & ~1, start + size, 2)] if size else []
        found = list(isa.iter_address_references(image, pc, pc + 1, targets))
        assert found == (expected or [(pc, start & ~1)])
        assert list(isa.iter_literal_references(image, pc, pc + 1, targets)) == expected
        assert list(isa.iter_data_references(image, pc, pc + 1, targets)) == [
            (pc, target, bool(size)) for _, target in found
        ]
        if size:
            for pair in expected:
                assert list(isa.iter_literal_references(image, pc, pc + 1, {pair[1]})) == [pair]
        for cut in range(len(raw)):
            assert not list(isa.iter_literal_references(Image(raw[:cut], pc), pc, pc + 1, targets))


@pytest.mark.parametrize("state", [*STATES, "cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"])
@pytest.mark.parametrize("listed", [True, False])
def test_arm_compaction_preserves_literal(tmp_path: Path, state: str, listed: bool) -> None:
    """The second word of LDRD can be the first word of the next function."""
    # A32 PC+8 with -4 or 0. T32 Align(PC+4,4) with 0 or +4.
    loads = ("d4004fe1", "d000cfe1") if state == "armv7a" else ("dfe90001", "dfe90101")
    _check_compaction(tmp_path, state, listed, loads)


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("stores", [
    ("f4004fe1", "f000cfe1"), ("010b0fed", "000b8fed"), ("010a8fec", "020a8fec"),
])
def test_a32_compaction_preserves_store(
    tmp_path: Path, listed: bool, stores: tuple[str, str],
) -> None:
    """STRD, VSTR D and VSTMIA can overwrite the start of a function via the second stored word."""
    _check_compaction(tmp_path, "armv7a", listed, stores)


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("state,accesses", [
    ("armv7a", ("005e9fed", "015e9fed")),  # LDC from PC+8 or PC+12.
    ("armv7a", ("005e8fed", "015e8fed")),  # STC to PC+8 or PC+12.
    ("armv7a_thumb", ("9fed015e", "9fed025e")),
])
def test_cp14_compaction(tmp_path: Path, listed: bool, state: str, accesses: tuple[str, str]) -> None:
    _check_compaction(tmp_path, state, listed, accesses)


def _check_compaction(tmp_path: Path, state: str, listed: bool, accesses: tuple[str, str]) -> None:
    arm = state == "armv7a"
    path = tmp_path / "image"
    args = codezip.build_arg_parser().parse_args([str(path), str(tmp_path / "functions.yaml")])
    ret = bytes.fromhex("1eff2fe1" if arm else "7047")
    site = bytes.fromhex("0000a0e1" if arm else "4fea0000") + ret  # MOV r0,r0
    for overlap in (False, True):
        caller = bytes.fromhex(accesses[overlap]) + ret
        raw = caller.ljust(12, b"\0") + site
        path.write_bytes(raw)
        image = RawBinary(path, [Region(BASE, 0, len(raw), 5)])
        up = Uplifter(state, image)
        victim = Function("site", 12, BASE + 12, len(site))
        up.uplift_function(victim, require_terminator=True)
        up.build_xrefs()
        touched = {BASE + 12, BASE + 14} if overlap else set()
        assert up.accessed_code == touched
        assert victim.incoming_references == [
            Reference(Address.absolute(BASE), Address.absolute(at)) for at in sorted(touched)
        ]
        assert codezip._protected_interiors(up, {}) == ({BASE + 12} if overlap else set())
        functions = [Function("site", 12, BASE + 12, len(site))]
        if listed:
            functions.insert(0, Function("reader", 0, BASE, len(caller)))
        receipt = {}
        assert codezip.run_pipeline(args, binary=image, parsed=ParseResult(state, functions),
                                    protected_entries=frozenset({BASE}), in_memory_receipt=receipt) == 0
        if overlap:
            assert not receipt["freed"] and image.image_bytes() == raw
        else:
            assert receipt["freed"] == [dict(address=BASE + 12, length=len(site), permissions="rx")]


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("byte", [5, 7])
def test_arm_reads_own_halfword(tmp_path: Path, state: str, byte: int) -> None:
    """A byte load can name either halfword of a non-entry instruction."""
    arm = state == "armv7a"
    # LDRB r0,[pc,#offset] reads an odd byte of MOV r0,r0.
    raw = bytes.fromhex(f"{8 - byte:02x}005fe5 0000a0e1 1eff2fe1" if arm else f"9ff8{byte - 4:02x}00 4fea0000 7047")
    path = tmp_path / "image"
    path.write_bytes(raw)
    image = RawBinary(path, [Region(BASE, 0, len(raw), 5)])
    up = Uplifter(state, image)
    fn = Function("read", 0, BASE, len(raw))
    up.uplift_function(fn, require_terminator=True)
    up.build_xrefs()
    assert up.accessed_code == {BASE + byte - 1}
    assert fn.incoming_references == [Reference(Address.absolute(BASE), Address.absolute(BASE + byte - 1))]
    assert codezip._protected_interiors(up, {}) == {BASE}


@pytest.mark.parametrize("primary", STATES)
def test_mixed_arm_literal_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, primary: str) -> None:
    """An A32 LDRB reads a Thumb entry. A T32 LDRB reads an A32 entry."""
    path = tmp_path / "image"
    args = codezip.build_arg_parser().parse_args([str(path), str(tmp_path / "functions.yaml")])
    # Both addresses are PC + 8. The targets have no other halfwords read.
    raw = bytes.fromhex("0800dfe5 1eff2fe1 9ff80800 70470000 70470000 1eff2fe1")
    path.write_bytes(raw)
    image = RawBinary(path, [Region(BASE, 0, len(raw), 5)])
    functions = [
        Function("thumb", 16, BASE + 16, 2, arm_state="armv7a_thumb"),
        Function("arm", 20, BASE + 20, 4, arm_state="armv7a"),
    ]
    protected = set()
    remove = codezip.function_remover.run_optimizer

    def capture(*args, **kwargs):
        protected.update(kwargs["protected_entries"])
        return remove(*args, **kwargs)

    monkeypatch.setattr(codezip.function_remover, "run_optimizer", capture)
    parsed = ParseResult(primary, functions, arm_mixed=True)
    assert codezip.run_pipeline(args, binary=image, parsed=parsed, in_memory_receipt={}) == 0
    assert protected == {BASE + 16, BASE + 20}
    assert image.image_bytes() == raw


@pytest.mark.parametrize("state,raw", [
    ("armv7a_thumb", "dfe90001"), ("armv7a", "d000cfe1"), ("armv7a", "f000cfe1"), ("armv7a", "000b8fed"),
])
def test_arm_literal_wrap(state: str, raw: str) -> None:
    """LDRD, STRD and VSTR D can span the last and first words of the 32-bit address space."""
    isa = create_isa(state)
    pc = (1 << 32) - (8 if isa.thumb else 12)
    image = Image(bytes.fromhex(raw), pc)
    for at in (0xFFFFFFFC, 0xFFFFFFFE, 0, 2):
        assert list(isa.iter_literal_references(image, pc, pc + 1, {at})) == [(pc, at)]


@pytest.mark.parametrize("source", [
    "none", "declared", "raw", "pointer", "branch", "adr", "arm", "wide", "unknown", "straddle",
])
def test_thumb_literal_alternate_entry(tmp_path: Path, source: str) -> None:
    """CMP.W r3,#0x80000000 ends in the encoding of LDR r7,[pc,#0]."""
    prefix = {"branch": "02e0 00bf", "adr": "01a1 00bf", "arm": "000000ea"}.get(source, "00bf 00bf")
    head = (BASE + 5).to_bytes(4, "little") if source == "pointer" else bytes.fromhex(prefix)
    # BL, or VADD.F32 s30,s0,s2 whose upper halfword starts another wide decode.
    previous = {"wide": "00f0 00f8", "straddle": "30ee 01fa"}.get(source, "00bf")
    ret = "0047" if source == "unknown" else "7047"
    body = bytes.fromhex(f"{previous} b3f1004f 00bf 00bf 00bf {ret}")
    path = tmp_path / "image"
    path.write_bytes(head + body)
    image = RawBinary(path, [Region(BASE - 4, 0, 4 + len(body), 5)])
    if source == "raw":
        image.entry_points = frozenset({BASE + 5})
    up = Uplifter("armv7a_thumb", image)
    fn = Function("cmp", 4, BASE, len(body))
    up.uplift_function(fn, require_terminator=True)
    up.build_xrefs(thumb_entries={BASE + 4} if source == "declared" else set(),
                   arm_decoder=create_isa("armv7a") if source == "arm" else None)
    assert up.accessed_code == (set() if source == "none" else {BASE + 8, BASE + 10})


@pytest.mark.parametrize("encoding,target", [
    ("00bf 004f 00bf 7047", 4),       # Actual LDR T1 after NOP.
    ("b3f1004f 00bf 7047", 4),        # No known preceding instruction.
    ("00bf 00bf 004f 00bf 7047", 8),   # A real load crosses the function boundary.
])
def test_thumb_literal_limits(tmp_path: Path, encoding: str, target: int) -> None:
    path = tmp_path / "image"
    raw = bytes.fromhex(encoding)
    path.write_bytes(raw + bytes.fromhex("7047"))
    image = RawBinary(path, [Region(BASE, 0, len(raw) + 2, 5)])
    up = Uplifter("cortex_m3", image)
    up.uplift_function(Function("reader", 0, BASE, len(raw)), require_terminator=True)
    up.uplift_function(Function("next", len(raw), BASE + len(raw), 2), require_terminator=True)
    up.build_xrefs()
    assert up.accessed_code == {BASE + target, BASE + target + 2}


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("split", [1, 2, 3])
def test_arm_literal_split(tmp_path: Path, state: str, split: int) -> None:
    """A32 and Thumb LDRD across contiguous file-backed regions or a one-byte gap."""
    isa = create_isa(state)
    raw = bytes.fromhex("dfe90101" if isa.thumb else "d000cfe1")
    path = tmp_path / "image"
    path.write_bytes(raw)
    targets = {BASE + offset for offset in (8, 10, 12, 14)}
    for gap in (0, 1):
        image = RawBinary(path, [Region(BASE, 0, split, 5), Region(BASE + split + gap, split, 4 - split, 5)])
        hits = list(isa.iter_literal_references(image, BASE, BASE + split, targets))
        assert hits == ([] if gap else [(BASE, at) for at in sorted(targets)])


@pytest.mark.parametrize("entry", [False, True])
def test_thumb_bl_suffix_and_mov(tmp_path: Path, entry: bool) -> None:
    """BL followed by MOV r3,r0 overlaps the encoding of LDR.W r4,[pc,#0x603]."""
    caller = bytes.fromhex("0068 fcf7dff8 0346 7047")
    callee = bytes.fromhex("00bf 00bf 7047")
    path = tmp_path / "image"
    path.write_bytes(caller + callee)
    data = BASE + 0x60A
    image = RawBinary(path, [Region(BASE, 0, len(caller), 5), Region(data, len(caller), len(callee), 5)])
    up = Uplifter("cortex_m7", image)
    up.uplift_function(Function("reader", 0, BASE, len(caller)), require_terminator=True)
    site = Function("site", len(caller), data, len(callee))
    up.uplift_function(site, require_terminator=True)
    up.build_xrefs(thumb_entries={BASE + 4} if entry else set())
    # Keep the original conservative address scan even when the address
    # does not denote an executed memory read.
    assert site.incoming_references == [
        Reference(Address.absolute(BASE + 4), Address.absolute(at))
        for at in ((data, data + 2, data + 4) if entry else (data,))
    ]
    assert up.accessed_code == ({data, data + 2, data + 4} if entry else set())
    assert codezip._protected_interiors(up, {}) == ({data} if entry else set())


@pytest.mark.parametrize("byte", [12, 14])
def test_arm_mixed_read_and_address(tmp_path: Path, byte: int) -> None:
    """A local ADR following LDRB names the same halfword without reading it."""
    # A32 LDRB and ADD r0,pc,#imm both target the last MOV instruction.
    raw = bytes.fromhex(f"{byte - 8:02x}00dfe5 {byte - 12:02x}008fe2 0000a0e1 0000a0e1 1eff2fe1")
    path = tmp_path / "image"
    path.write_bytes(raw)
    image = RawBinary(path, [Region(BASE, 0, len(raw), 5)])
    up = Uplifter("armv7a", image)
    fn = Function("read", 0, BASE, len(raw))
    up.uplift_function(fn, require_terminator=True)
    up.build_xrefs()
    assert up.accessed_code == {BASE + byte}
    assert fn.incoming_references == [Reference(Address.absolute(BASE), Address.absolute(BASE + byte))]
