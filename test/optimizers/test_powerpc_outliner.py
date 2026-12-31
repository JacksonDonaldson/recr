"""Exercise PowerPC LR liveness and actual shared body placement."""

from __future__ import annotations

from pathlib import Path

import pytest

from binary.raw import RawBinary, Region
from codezip import _protected_interiors
from ir import Address, FreeSpace, Function, InstructionType
from isa import create_isa
from optimizers import outliner
from test.isa.test_powerpc import BASE, Image
from test.powerpc_toolchain import TARGETS, assemble, build, run
from uplifter import Uplifter


_BODY = """
    addi 3,3,17
    mulli 3,3,5
    xor 3,3,4
    slwi 3,3,2
    subf 3,4,3
    ori 3,3,3
"""


def _three_sites(tmp_path: Path, name: str, site: bytes) -> tuple[bytes, RawBinary, Uplifter, list[int]]:
    original = bytes(128) + site * 3
    path = tmp_path / "image"
    path.write_bytes(original)
    image = RawBinary(path, [Region(BASE, 0, len(original), 5)])
    uplifter = Uplifter(name, image)
    starts = [BASE + 128 + i * len(site) for i in range(3)]
    for index, start in enumerate(starts):
        uplifter.uplift_function(Function(str(index), start - BASE, start, len(site)))
    uplifter.build_xrefs()
    return original, image, uplifter, starts


def _execute_logical_sites(tmp_path: Path, name: str, operation: str, offsets: list[int], raw: bytes) -> int:
    # All branches inside the image are relative. Run every copy in
    # sequence, feeding each result into the next invocation.
    calls = "\n".join(f"bl image+{offset}" for offset in offsets)
    # QEMU's PPC64 CPUs implement the low and medium-low priorities.
    # Check PPR32[43:45] after returning from the final OR site.
    observe = name != "ppc32" and operation in ("or 6,6,5", "or 6,6,6")
    initialize = "or 1,1,1" if observe else ""
    read_priority = "mfspr 4,898\nsrwi 4,4,18\nandi. 4,4,7\nxor 3,3,4" if observe else ""
    exe = build(tmp_path, name, f"""
        .global _start
        .p2align 6
    _start:
        li 3,3
        li 4,7
        li 5,2
        li 6,1
        {initialize}
        {calls}
        {read_priority}
        li 0,1
        sc
        b .
        .p2align 6
    image:
        .byte {','.join(map(str, raw))}
    """, "logical.elf")
    return run(name, exe)


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("operation,shared", [
    ("or 6,6,5", True), ("or 6,6,6", False), ("or 31,31,31", False),
    ("or 26,26,26", False), ("ori 31,31,0", False), ("and 0,0,0", False),
])
@pytest.mark.usefixtures("call_outlining")
def test_special_logical_operations_preserve_order(tmp_path: Path, name: str, operation: str, shared: bool) -> None:
    # Power ISA v3.1C II §§3.2,4.3.3 and III §§9.2.1,11.3. The two
    # instructions on either side of the operation cannot pay for a body
    # separately. A single operand change gives an ordinary, shareable OR.
    body = f"addi 3,3,17\nmulli 3,3,5\n{operation}\nxor 3,3,6\nsubf 3,4,3"
    site = assemble(tmp_path, name, f"mflr 0\n{body}\nmtlr 0\nblr")
    original, image, uplifter, starts = _three_sites(tmp_path, name, site)
    space = FreeSpace(Address.absolute(BASE), 128)
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, [space])
    value = 3
    for _ in starts:
        value = ((value + 17) * 5 ^ (3 if shared else 1)) - 7
    if name != "ppc32" and operation in ("or 6,6,5", "or 6,6,6"):
        value ^= 2 if shared else 3  # Book II §3.2, Table 3.1
    offsets = [start - BASE for start in starts]
    for data in (original, image.image_bytes()):
        assert _execute_logical_sites(tmp_path, name, operation, offsets, data) == value % 256
    if not shared:
        assert not result.selected_matches and image.image_bytes() == original
        return
    block, = result.extracted_instructions
    assert image.read(block.start_location.value, 24) == assemble(tmp_path, name, body + "\nblr")
    for start in starts:
        call = uplifter.isa.decode_flows(image, start + 4)
        assert call.type is InstructionType.CALL
        assert call.flows_to == (block.start_location, Address.absolute(start + 8))
        assert image.read(start + 8, 8) == site[-8:]


def _stack_frame(name: str) -> tuple[str, str]:
    if name == "ppc32":
        save, load = "stwu 1,-32(1)\nstw 0,36(1)", "lwz 0,36(1)"
    else:
        save, load = "stdu 1,-32(1)\nstd 0,48(1)", "ld 0,48(1)"
    return f"mflr 0\n{save}", f"{load}\naddi 1,1,32"


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
@pytest.mark.parametrize("selector", [259, 8], ids=["sprg3", "lr"])
@pytest.mark.usefixtures("call_outlining")
def test_spr_after_call_window(tmp_path: Path, name: str, selector: int) -> None:
    # The added BL changes LR, but leaves the user view of SPRG3 intact.
    # Read the low six bits before restoring LR, then use them in the result.
    operation = f"mfspr 4,{selector}"
    tail = assemble(tmp_path, name, f"{operation}\nandi. 4,4,63\nxor 3,3,4\nmtlr 0\nblr")
    site = assemble(tmp_path, name, f"mflr 0\n{_BODY}") + tail
    original, image, up, starts = _three_sites(tmp_path, name, site)
    result = outliner.run_optimizer(image, up, up.isa, [FreeSpace(Address.absolute(BASE), 128)])
    if selector == 8:
        assert not result.selected_matches and image.image_bytes() == original
    else:
        block, = result.extracted_instructions
        assert image.read(block.start_location.value, 28) == assemble(tmp_path, name, _BODY + "\nblr")
        for start in starts:
            call = up.isa.decode_flows(image, start + 4)
            assert call.type is InstructionType.CALL and call.flows_to[0] == block.start_location
            assert image.read(start + 8, len(tail)) == tail
    value, prior = 3, 7
    for i in range(3):
        value = ((((value + 17) * 5 ^ prior) << 2) - prior) | 3
        # The aligned driver executes four LI instructions, then three BLs.
        prior = 20 + 4 * i if selector == 8 else 0
        value ^= prior
    offsets = [start - BASE for start in starts]
    for data in (original, image.image_bytes()):
        assert _execute_logical_sites(tmp_path, name, operation, offsets, data) == value % 256


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("selector", [158, 808], ids=["privileged", "unconditional"])
@pytest.mark.usefixtures("call_outlining")
def test_privileged_noop_blocks_outline(tmp_path: Path, name: str, selector: int) -> None:
    # III p. 1105. The privilege check can interrupt while LR is live.
    # Neither pair of operations beside this instruction pays for a body.
    body = f"addi 3,3,17\nmulli 3,3,5\nmtspr {selector},4\nxor 3,3,6\nsubf 3,4,3"
    site = assemble(tmp_path, name, f"mflr 0\n{body}\nmtlr 0\nblr")
    original, image, up, starts = _three_sites(tmp_path, name, site)
    result = outliner.run_optimizer(image, up, up.isa, [FreeSpace(Address.absolute(BASE), 128)])
    if selector == 158:
        assert not result.selected_matches and image.image_bytes() == original
        return
    block, = result.extracted_instructions
    assert image.read(block.start_location.value, 24) == assemble(tmp_path, name, body + "\nblr")
    for start in starts:
        assert up.isa.decode_flows(image, start + 4).flows_to == (block.start_location, Address.absolute(start + 8))
        assert image.read(start + 8, 8) == site[-8:]


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("reachable", [True, False])
@pytest.mark.parametrize("call", ["", "bl .+1024", "bctrl"], ids=["leaf", "direct", "indirect"])
@pytest.mark.usefixtures("call_outlining")
def test_outline_or_reject_placement(name, reachable, call, tmp_path):
    prefix, suffix = "mflr 0", "mtlr 0\nblr"
    if call:
        save, restore = _stack_frame(name)
        prefix = f"{save}\n{call}"
        suffix = f"{restore}\n{suffix}"
    site = assemble(tmp_path, name, f"{prefix}\n{_BODY}\n{suffix}")
    offset = 16 if call else 4
    original, image, uplifter, starts = _three_sites(tmp_path, name, site)
    for function in uplifter.function_map.values():
        assert all(ref.to.value == function.start_address for ref in function.incoming_references)
    space = BASE if reachable else BASE + (1 << 26)
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, [FreeSpace(Address.absolute(space), 128)])
    if not reachable:
        assert not result.selected_matches and image.image_bytes() == original
        return
    shared, = result.extracted_instructions
    address = shared.start_location.value
    assert image.read(address, 28) == assemble(tmp_path, name, _BODY + "\nblr")
    for start in starts:
        assert image.read(start, offset) == site[:offset]
        flow = uplifter.isa.decode_flows(image, start + offset)
        assert flow.type is InstructionType.CALL
        assert flow.flows_to == (Address.absolute(address), Address.absolute(start + offset + 4))
        tail = site[offset + 24:]
        assert image.read(start + offset + 4, len(tail)) == tail
        assert uplifter.function_map[Address.absolute(start)].length == len(site)


@pytest.mark.parametrize("suffix,safe", [
    ("blr", False), ("mtlr 0\nblr", True), ("mflr 8\nmtlr 0\nblr", False),
    ("beq 1f\nmtlr 0\nblr\n1: blr", False),
    ("beq 1f\nmtlr 0\nblr\n1: mtlr 8\nblr", True),
    ("b .+1024", False), ("bl .+1024\nmtlr 0\nblr", True),
    ("bclrl 20,0\nmtlr 0\nblr", False),
    ("sync\nmflr 8\nmtlr 0\nblr", False),
    (".long 0x7c804154\nmtlr 0\nblr", True),  # addex
    (".long 0x06000000,0x38800000\nmtlr 0\nblr", True),  # paddi
    (".long 0x0613ffff,0x3880ffe8\nmtlr 0\nblr", False),  # paddi to body
    (".long 0x06100000,0x38800004\nmtlr 0\nblr", False),  # paddi to suffix
    (".long 0x0613ffff,0x8080ffe1\nmtlr 0\nblr", False),  # plwz from entry - 3
    (".long 0x0613ffff,0x8080ffe0\nmtlr 0\nblr", True),  # plwz from entry - 4
    (".long 0x4e800461\nmtlr 0\nblr", False),  # bctarl
    ("lwarx 5,0,6\nstwcx. 5,0,6\nmtlr 0\nblr", False),
    ("lis 8,0x401\nori 8,8,8\nmtlr 0\nblr", False),
])
def test_lr_must_be_dead_on_every_path(tmp_path, suffix, safe):
    raw = assemble(tmp_path, "ppc32", f"mflr 0\n{_BODY}\n{suffix}")
    uplifter = Uplifter("ppc32", Image(raw))
    function = Function("site", 0, BASE, len(raw))
    uplifter.uplift_function(function, require_terminator=True)
    block = function.basic_blocks[0]
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 1, 6) == safe
    ends = uplifter.isa.contiguous_outline_ends(block)
    assert [item.address in ends for item in block.instructions[1:7]] == [safe] * 6


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
@pytest.mark.parametrize("offset,safe", [(0, True), (8, False)])
def test_addis_interior_reference_blocks_outlining(tmp_path, name, offset, safe):
    raw = assemble(tmp_path, name, f"""
        mflr 0
        {_BODY}
        li 12,0x1000
        addis 2,12,1
        addi 9,2,{offset}
        mtlr 0
        blr
    """)
    start = 0x11000
    uplifter = Uplifter(name, Image(raw, start))
    function = Function("site", 0, start, len(raw))
    uplifter.uplift_function(function, require_terminator=True)
    block, = function.basic_blocks
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 1, 6) is safe
    assert uplifter.isa.tail_context(function) is safe


def _run_subset_sites(tmp_path, sites):
    original = bytes(1024) + b"".join(sites)
    path = tmp_path / "image"
    path.write_bytes(original)
    image = RawBinary(path, [Region(BASE, 0, len(original), 5)])
    up = Uplifter("ppc32", image)
    starts = []
    start = BASE + 1024
    for i, site in enumerate(sites):
        starts.append(start)
        up.uplift_function(Function(str(i), start - BASE, start, len(site)))
        start += len(site)
    up.build_xrefs()
    result = outliner.run_optimizer(image, up, up.isa, [FreeSpace(Address.absolute(BASE), 1024)])
    return result, image, up.isa, starts


@pytest.mark.parametrize("usable", [0, 1])
@pytest.mark.parametrize("suffix", ["blr", "b 1f\n1: blr", "beq 1f\nmtlr 0\n1: blr"],
                         ids=["local", "successor", "one-live-path"])
@pytest.mark.usefixtures("call_outlining")
def test_live_lr_skips_subset_search(tmp_path, monkeypatch, usable, suffix):
    body = "\n".join(f"addi 3,3,{i}" for i in range(1, 161))
    leaf = assemble(tmp_path, "ppc32", f"{body}\n{suffix}")
    saved = assemble(tmp_path, "ppc32", f"mflr 0\n{body}\nmtlr 0\nblr")
    sites = [leaf] * (3 - usable) + [saved] * usable

    def unexpected_search(*args):
        pytest.fail("enumerated subsets with fewer than two possible sites")

    monkeypatch.setattr(outliner, "_contiguous_orders", unexpected_search)
    result, image, _, _ = _run_subset_sites(tmp_path, sites)
    match, = result.matches
    assert match.block_count == 3 and len(match.encodings) == 160
    assert not result.selected_matches
    assert image.image_bytes() == bytes(1024) + b"".join(sites)


@pytest.mark.parametrize("live_suffix", ["blr", "b 1f\n1: blr"], ids=["local", "successor"])
def test_subset_keeps_local_and_successor_lr_restores(tmp_path, live_suffix):
    # The extra ADDI cannot cross MTLR or MFLR. Only the first two
    # sites restore LR after the common body, one in a successor block.
    sites = [
        assemble(tmp_path, "ppc32", f"mflr 0\n{_BODY}\nmtlr 0\naddi 3,3,42\nblr"),
        assemble(tmp_path, "ppc32", f"addi 3,3,42\nmflr 0\n{_BODY}\nb 1f\n1: mtlr 0\nblr"),
        assemble(tmp_path, "ppc32", f"addi 3,3,42\nmflr 0\n{_BODY}\n{live_suffix}"),
    ]
    result, image, isa, starts = _run_subset_sites(tmp_path, sites)
    match, = result.selected_matches
    assert match.is_subset and match.block_count == 2 and match.estimated_savings == 12
    shared, = result.extracted_instructions
    assert image.read(shared.start_location.value, 28) == assemble(tmp_path, "ppc32", _BODY + "\nblr")
    for start, offset in zip(starts[:2], (4, 8), strict=True):
        call = isa.decode_flows(image, start + offset)
        assert call.type is InstructionType.CALL
        assert call.flows_to == (shared.start_location, Address.absolute(start + offset + 4))
    assert image.read(starts[2], len(sites[2])) == sites[2]


@pytest.mark.parametrize("prefix,suffix,safe", [
    ("bl .+1024\nbctrl", "", True),
    ("bl .-12", "", True),  # Recursion targets the fixed entry.
    ("bl .-8", "", False),
    ("bl .+1024", "beq 1f\nmtlr 0\nblr\n1:", True),
    ("bctrl", "mflr 8", False),
    ("bl .+1024", "beq 1f\nblr\n1:", False),
    ("bl .+1024", "bctrl", True),
    ("bctrl", "bl .+1024", True),
    ("bl .+4", "", False),
    ("bcl 20,31,.+4\nmflr 8", "", False),
    ("bl .+1024\nmflr 8", "", False),
    ("bctrl\nmflr 8", "", False),
    ("sc", "", False),
    ("tw 31,3,4", "", False),
    ("sync", "", True),
    ("isync", "eieio", True),
    ("sync", "lwarx 5,0,6", False),
    ("mfspr 4,26", "mtspr 27,5", True),  # saved exception state
    ("mfspr 4,28", "mtspr 27,5", False),  # CFAR records an inserted branch
    ("mfspr 4,26", "mtspr 29,5", False),  # AMR changes access checks
    ("lwarx 5,0,6,1", "", False),
    ("lwarx 5,0,6\nstwcx. 5,0,6", "", False),
])
def test_calls_and_barriers_around_window(tmp_path, prefix, suffix, safe):
    save, restore = _stack_frame("ppc32")
    raw = assemble(tmp_path, "ppc32", f"{save}\n{prefix}\n{_BODY}\n{restore}\n{suffix}\nmtlr 0\nblr")
    uplifter = Uplifter("ppc32", Image(raw))
    function = Function("site", 0, BASE, len(raw))
    uplifter.uplift_function(function, require_terminator=True)
    # A local BL target can split the prologue before the window.
    address = BASE + 4 * (len(save.splitlines()) + len(prefix.splitlines()))
    block, start = next(
        (b, i) for b in function.basic_blocks for i, item in enumerate(b.instructions)
        if item.address == address
    )
    assert uplifter.isa.can_outline_region(function, block, block.instructions, start, 6) == safe
    assert (block.instructions[start + 5].address in uplifter.isa.contiguous_outline_ends(block)) is safe


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("following", ["bl .+1024", "bctrl", "sync", "isync", "eieio"])
@pytest.mark.usefixtures("call_outlining")
def test_outline_before_fixed_powerpc_instruction(tmp_path, name, following):
    save, restore = _stack_frame(name)
    site = assemble(tmp_path, name, f"{save}\nbl .+1024\n{_BODY}\n{following}\n{restore}\nmtlr 0\nblr")
    path = tmp_path / "image"
    path.write_bytes(bytes(128) + site * 3)
    image = RawBinary(path, [Region(BASE, 0, path.stat().st_size, 5)])
    up = Uplifter(name, image)
    starts = [BASE + 128 + i * len(site) for i in range(3)]
    for start in starts:
        up.uplift_function(Function(str(start), -1, start, len(site)))
    space = [FreeSpace(Address.absolute(BASE), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    match, = result.selected_matches
    shared, = result.extracted_instructions
    assert match.estimated_savings == sum(r.size for r in space) - 128 == 20
    for start in starts:
        assert image.read(start, 16) == site[:16]
        assert up.isa.decode_flows(image, start + 16).flows_to == (shared.start_location, Address.absolute(start + 20))
        skip = up.isa.decode_flows(image, start + 20)
        assert skip.type is InstructionType.BRANCH and skip.flows_to == (Address.absolute(start + 40),)
        assert image.read(start + 40, len(site) - 40) == site[40:]


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("external", [False, True])
@pytest.mark.usefixtures("call_outlining")
def test_prefixed_outline_and_suffix_entry(tmp_path, name, external):
    # PADDI r3,r3,17 and PNOP are independent of the PC. ADDPCIS r5,1
    # after the window needs its original low 16 address bits.
    body = ".long 0x06000000,0x38630011,0x07000000,0\n" + _BODY
    site = assemble(tmp_path, name, f"mflr 0\n{body}\n.long 0x4ca00005\nmtlr 0\nblr")
    starts = [BASE + 192 + i * 64 for i in range(3)]
    path = tmp_path / "image"
    branch = (0x48000000 | (starts[0] + 8 - BASE)).to_bytes(4, create_isa(name).byteorder)
    path.write_bytes((branch if external else bytes(4)) + bytes(188) + site.ljust(64, b"\0") * 3)
    image = RawBinary(path, [Region(BASE, 0, path.stat().st_size, 5)])
    up = Uplifter(name, image)
    for start in starts:
        up.uplift_function(Function(str(start), -1, start, len(site)))
    up.build_xrefs()
    first = up.function_map[Address.absolute(starts[0])]
    assert any(ref.to.value == starts[0] + 8 for ref in first.incoming_references) == external
    if external:
        assert starts[0] in _protected_interiors(up, {})
        return
    # Both endpoints place the first prefix at byte 60. The first valid
    # interior placement is at byte 64.
    result = outliner.run_optimizer(image, up, up.isa, [FreeSpace(Address.absolute(BASE + 60), 108)])
    shared, = result.extracted_instructions
    assert shared.start_location.value == BASE + 64
    assert image.read(shared.start_location.value, 44) == assemble(tmp_path, name, body + "\nblr")
    for start in starts:
        assert up.isa.decode_flows(image, start + 4).flows_to[0] == shared.start_location
        assert up.isa.decode_flows(image, start + 8).flows_to == (Address.absolute(start + 44),)
        assert image.read(start + 44, 12) == site[44:]


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
@pytest.mark.parametrize("local", [0, 8])
@pytest.mark.parametrize("load", [False, True])
def test_external_entry_word_access(tmp_path, name, local, load):
    # A materialized callable address allows an entry jump. A PLBZ observing
    # the same address must see the original first byte of the body.
    suffix = (0x88600000 if load else 0x38600000) | (64 + local)
    prefix = "addis 2,12,1\naddi 2,2,-8" if local else ""
    site = assemble(tmp_path, name, f"{prefix}\n{_BODY}\nblr")
    caller = assemble(tmp_path, name, f".long 0x06100000,{suffix}\nblr")
    path = tmp_path / "image"
    path.write_bytes(caller.ljust(64, b"\0") + site)
    image = RawBinary(path, [Region(BASE, 0, path.stat().st_size, 5)])
    up = Uplifter(name, image)
    up.uplift_function(Function("site", 64, BASE + 64, len(site)))
    up.build_xrefs()
    entries = {BASE + 64: local} if local else {}
    assert up.accessed_code == ({BASE + 64 + local} if load else set())
    assert _protected_interiors(up, entries) == ({BASE + 64} if load else set())
