"""Exercise merged endings with the original stack, link and control flow."""

from __future__ import annotations

from dataclasses import replace

import pytest

from binary.raw import RawBinary, Region
from ir import Address, FreeSpace, Function, InstructionType
from isa import create_isa
from isa.riscv.call_targets import indirect_targets
from optimizers import outliner
from recompiler.patchstream import select_patch_ranges
from test.e2e.audit_outlining import _compiler_opportunities
from uplifter import Uplifter


BASE = 0x400000


def _lift(tmp_path, name, sites):
    data = b"".join(sites)
    path = tmp_path / "tails"
    path.write_bytes(data)
    image = RawBinary(path, [Region(BASE, 0, len(data), 5)])
    up = Uplifter(name, image)
    pc = BASE
    for index, site in enumerate(sites):
        up.uplift_function(Function(str(index), -1, pc, len(site)), require_terminator=True)
        pc += len(site)
    return image, up


@pytest.mark.parametrize("name,raw", [
    ("x86", "83c01f 83c410 5b 5d c3"),
    ("x86_64", "83c01f 4883c410 5b 5d c3"),
    ("x86_64", "0f1f0500000000 c3"),  # SDM vol. 2B NOP ignores its ModR/M operand.
    ("x86_64", "480fb203 83c01f c3"),  # LSS has no interrupt shadow (SDM vol. 3A §7.8.3).
    ("cortex_m3", "1846 0c37 bd46 80bc 7047"),
    ("cortex_m3", "00f10100 00f10200 10bd"),
    ("riscv32", "13051500 13052500 67800000"),
    ("riscv64", "13051500 13052500 8280"),
])
def test_reuse_tail_without_spare_space(tmp_path, name, raw):
    site = bytes.fromhex(raw)
    image, up = _lift(tmp_path, name, [site] * 2)
    space = []
    result = outliner.run_optimizer(image, up, up.isa, space)
    match, = result.selected_matches
    assert match.is_tail
    rewrite, = result.function_rewrites()
    branch = up.isa.disassemble(image, rewrite.start)
    assert branch.type is InstructionType.BRANCH
    if name.startswith("riscv"):
        assert branch.length == (2 if site.endswith(bytes.fromhex("8280")) else 4)
    target, = branch.flows_to
    assert {target.value, rewrite.start} == {BASE, BASE + len(site)}
    assert image.read(target.value, len(site)) == site
    assert sum(r.size for r in space) == match.estimated_savings == len(site) - branch.length
    assert rewrite.shared_blocks == ((target.value, target.value + len(site)),)
    ranges = select_patch_ranges([(rewrite.live_end, rewrite.original_end)], [rewrite])
    assert set(rewrite.shared_blocks) <= ranges
    assert (rewrite.start, rewrite.live_end) in ranges


def test_shared_subgroup_survives_divergent_thumb_site(tmp_path):
    common = bytes.fromhex("00f10100 00f10200 00f10300 0090 7047")
    other = bytes.fromhex("00f10400 0090 7047")
    image, up = _lift(tmp_path, "cortex_m3", [common, common, other])
    space = []
    result = outliner.run_optimizer(image, up, up.isa, space)
    match, = result.selected_matches
    assert match.is_tail and match.block_count == 2
    assert match.estimated_savings == sum(r.size for r in space) == 14
    assert image.read(BASE + 2 * len(common), len(other)) == other


def test_merge_returns_in_same_function(tmp_path):
    # JZ skips the first MOV/ADD/RET. The different MOVs keep the two entries distinct.
    raw = bytes.fromhex("7406 b001 83c007 c3 b002 83c007 c3")
    image, up = _lift(tmp_path, "x86_64", [raw])
    fn, = up.function_map.values()
    space = []
    result = outliner.run_optimizer(image, up, up.isa, space)
    match, = result.selected_matches
    assert match.is_tail and match.estimated_savings == 2
    assert image.read(BASE, 4) == raw[:4]
    assert up.isa.decode_flows(image, BASE + 10).flows_to == (Address.absolute(BASE + 4),)
    assert (fn.start_address, fn.length) == (BASE, len(raw))
    target, = [b for b in fn.basic_blocks if b.start_location.value == BASE + 4]
    assert fn.basic_blocks[-1].instructions[-1].outline_target is target
    assert set(target.instructions[0].flows_from) == {Address.absolute(BASE + i) for i in (2, 10)}
    assert image.read(BASE + 4, 6) == raw[4:10]


def test_reclaim_interior_gap_preserves_later_entry(tmp_path):
    raw = bytes.fromhex("7404 83c007 c3 b001 c3")
    image, up = _lift(tmp_path, "x86_64", [raw[:-2] + b"\x02\xc3", raw])
    space = []
    result = outliner.run_optimizer(image, up, up.isa, space)
    rewrite, = result.function_rewrites()
    assert rewrite.live_end == rewrite.original_end
    assert rewrite.gaps == ((rewrite.start + 4, rewrite.start + 6),)
    assert image.read(rewrite.start + 6, 3) == raw[6:]
    assert image.read(rewrite.start, 2) == raw[:2]
    assert up.isa.decode_flows(image, rewrite.start + 2).flows_to == (Address.absolute(BASE + 2),)
    owner = up.function_map[Address.absolute(BASE)]
    ref, = owner.incoming_references
    assert ref.from_.value == rewrite.start + 2 and ref.to.value == BASE + 2


@pytest.mark.parametrize("same_target", [True, False])
def test_direct_jump_uses_absolute_destination(tmp_path, same_target):
    first = bytes.fromhex("83c007 e930000000")
    second = first if not same_target else bytes.fromhex("83c007 e928000000")

    image, up = _lift(tmp_path, "x86_64", [first, second])
    assert _compiler_opportunities(list(up.function_map.values()), up.isa) == (2 if same_target else 0)
    result = outliner.run_optimizer(image, up, up.isa, [])
    if not same_target:
        assert not result.matches and image.image_bytes() == first + second
        return
    match, = result.selected_matches
    assert match.is_tail and match.estimated_savings == 6
    assert up.isa.decode_flows(image, BASE + 8).flows_to == (Address.absolute(BASE),)
    assert up.isa.decode_flows(image, BASE + 3).flows_to == (Address.absolute(BASE + 56),)


@pytest.mark.parametrize("name,raw", [
    ("x86_64", "488b0500000000 c3"),  # RIP-relative load
    ("x86_64", "0f180500000000 c3"),  # PREFETCHNTA names different bytes at each PC.
    ("x86_64", "83c007 ebfb"),  # local back edge
    ("x86_64", "83c007 7501 c3"),  # conditional exit
    ("x86", "0fb203 83c007 c3"),  # LSS can switch the stack segment and stack-pointer width.
    ("x86", "fb 83c007 c3"),  # STI
    ("x86_64", "8ed0 83c007 c3"),  # MOV SS
    ("x86_64", "66fb 83c007 c3"),  # prefixed STI
    ("riscv64", "2f250510 13051500 67800000"),  # LR.W
])
def test_unsafe_context_or_exit(tmp_path, name, raw):
    site = bytes.fromhex(raw)
    image, up = _lift(tmp_path, name, [site] * 2)
    block = up.function_map[Address.absolute(BASE)].basic_blocks[0]
    if raw == "83c007 ebfb":
        assert up.isa.outline_tail(block) is None
    result = outliner.run_optimizer(image, up, up.isa, [])
    assert not result.matches
    assert image.image_bytes() == site * 2


@pytest.mark.parametrize("reason", ["protected", "entry", "context", "body", "exit", "shape", "bytes", "transfer"])
def test_reject_unsafe_tail(tmp_path, monkeypatch, reason):
    site = bytes.fromhex("83c007 c3")
    image, up = _lift(tmp_path, "x86_64", [site] * 2)
    block, = up.function_map[Address.absolute(BASE)].basic_blocks
    body, end = block.instructions
    if reason == "entry":
        end.flows_from.append(Address.absolute(BASE + 128))
    if reason == "context":
        end.context_dependent = True
    if reason in ("body", "exit", "transfer"):
        check = up.isa.can_encode

        def can_encode(item, pc):
            if reason == "transfer":
                return item.type is not InstructionType.BRANCH and check(item, pc)
            if item.address != pc and item.original_data == (body if reason == "body" else end).original_data:
                return False
            return check(item, pc)

        monkeypatch.setattr(up.isa, "can_encode", can_encode)
    if reason in ("shape", "bytes"):
        move = up.isa.relocate_instruction

        def relocate(item, pc):
            new = move(item, pc)
            if item.original_data == body.original_data:
                if reason == "shape":
                    return replace(new, type=InstructionType.CALL)
                return replace(new, original_data=bytes(item.length))
            return new

        monkeypatch.setattr(up.isa, "relocate_instruction", relocate)
    protected = frozenset([BASE]) if reason == "protected" else frozenset()
    result = outliner.run_optimizer(image, up, up.isa, [], protected_entries=protected)
    assert not result.selected_matches
    assert image.image_bytes() == site * 2
    assert not result.function_rewrites()


@pytest.mark.parametrize("distance,opcode", [(126, 0xeb), (127, 0xe9)])
def test_short_branch_boundary(tmp_path, distance, opcode):
    site = bytes.fromhex("b800000000 c3")
    image, up = _lift(tmp_path, "x86_64", [site, b"\x90" * (distance - len(site) - 1) + b"\xc3", site])
    result = outliner.run_optimizer(image, up, up.isa, [])
    match, = result.selected_matches
    assert image.read(BASE + distance, 1) == bytes([opcode])
    assert match.estimated_savings == (4 if opcode == 0xeb else 1)


@pytest.mark.parametrize("name,code", [
    ("x86_64", "0fb60500000000 83c007 c3"),
    ("x86_64", "488d0501000000 5b5dc3"),
    ("riscv64", "17050000 03454500 13051500 67800000"),
])
def test_tail_read_as_data(tmp_path, name, code):
    site = bytes.fromhex(code)
    image, up = _lift(tmp_path, name, [site] * 2)
    up.build_xrefs()
    result = outliner.run_optimizer(image, up, up.isa, [])
    assert not result.selected_matches
    assert image.image_bytes() == site * 2


@pytest.mark.parametrize("source", ["lifted", "unlisted", "pointer"])
def test_tail_with_external_entry(tmp_path, source):
    site = bytes.fromhex("5b5dc3")
    branch = bytes.fromhex("ebfc")
    if source == "lifted":
        image, up = _lift(tmp_path, "x86_64", [site, site, branch])
    else:
        extra = branch if source == "unlisted" else (BASE + 4).to_bytes(8, "little")
        path = tmp_path / "alternate"
        path.write_bytes(site * 2 + extra)
        image = RawBinary(path, [Region(BASE, 0, path.stat().st_size, 5)])
        up = Uplifter("x86_64", image)
        for i in range(2):
            up.uplift_function(Function(str(i), -1, BASE + 3 * i, 3))
    before = image.image_bytes()
    up.build_xrefs()
    result = outliner.run_optimizer(image, up, up.isa, [])
    assert not result.selected_matches
    assert image.image_bytes() == before


def test_protected_caller_targets_tail_without_scan(tmp_path):
    site = bytes.fromhex("5b5dc3")
    image, up = _lift(tmp_path, "x86_64", [site, site, bytes.fromhex("ebfc")])
    result = outliner.run_optimizer(image, up, up.isa, [], protected_entries=frozenset({BASE + 6}))
    assert not result.matches


def test_distant_site_does_not_block_short_branches(tmp_path):
    site = bytes.fromhex("83c007 c3")
    spacer = b"\x90" * 130 + b"\xc3"
    image, up = _lift(tmp_path, "x86_64", [site, site, spacer, site])
    space = []
    result = outliner.run_optimizer(image, up, up.isa, space)
    match, = result.selected_matches
    assert match.is_tail and match.block_count == 2
    assert sum(s.size for s in space) == 2
    assert image.read(BASE + 4, 2) == bytes.fromhex("ebfa")
    assert image.read(BASE + 8 + len(spacer), len(site)) == site


def test_call_and_tail_straddle_fixed_call(tmp_path):
    site = bytes.fromhex("89f8 83ec20 b801000000 b902000000 bb03000000 ffd2 83c420 be04000000 bf05000000 c3")
    raw = bytes(64) + site * 3
    path = tmp_path / "image"
    path.write_bytes(raw)
    image = RawBinary(path, [Region(BASE, 0, len(raw), 5)])
    up = Uplifter("x86", image)
    starts = [BASE + 64 + i * len(site) for i in range(3)]
    for start in starts:
        up.uplift_function(Function(str(start), -1, start, len(site)), require_terminator=True)
    space = [FreeSpace(Address.absolute(BASE), 64)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    call, tail = sorted(result.plans, key=lambda plan: plan.match.is_tail)
    assert not call.match.is_tail and tail.match.is_tail
    assert tail.retained.start_location.value == starts[1] + 22
    assert tail.retained is up.function_map[Address.absolute(starts[1])].basic_blocks[-1]
    assert sum(s.size for s in space) == 64 + 8 + 24
    for start in starts:
        assert image.read(start + 20, 2) == site[20:22]
        assert up.isa.decode_flows(image, start + 5).type is InstructionType.CALL
        if start != starts[1]:
            assert up.isa.decode_flows(image, start + 22).flows_to == (tail.retained.start_location,)


@pytest.mark.parametrize("fault", ["address", "type", "target", "width", "link"])
def test_invalid_branch_rejected(tmp_path, monkeypatch, fault):
    site = bytes.fromhex("83c007 c3")
    image, up = _lift(tmp_path, "x86_64", [site, site])
    patch = up.isa.set_instruction_target

    def invalid(item, dest):
        branch = patch(item, dest)
        changes = {
            "address": dict(address=BASE + 1),
            "type": dict(type=InstructionType.CALL),
            "target": dict(flows_to=[Address.absolute(BASE + 1)]),
            "width": dict(length=1),
            "link": dict(original_data=bytes.fromhex("7500")),
        }
        return replace(branch, **changes[fault])

    monkeypatch.setattr(up.isa, "set_instruction_target", invalid)
    result = outliner.extract_instruction_regions(image, up, up.isa)
    assert not result.matches
    assert image.image_bytes() == site * 2


@pytest.mark.parametrize("fault", [
    "body-context", "relative", "gap", "flow", "inadmissible", "ret-flow",
    "ret-opcode", "jump-opcode", "unknown", "fallthrough", "multiple",
])
def test_tail_bounds(tmp_path, monkeypatch, fault):
    site = bytes.fromhex("83c007 c3")
    _, up = _lift(tmp_path, "x86_64", [site])
    block, = up.function_map[Address.absolute(BASE)].basic_blocks
    isa = up.isa
    assert isa.outline_tail(block) == (0, 0)
    body, end = block.instructions
    if fault == "body-context":
        body.context_dependent = True
    elif fault == "relative":
        body.type = InstructionType.PC_RELATIVE
    elif fault == "gap":
        # Exercise the generic bounds check independently of x86 fallthrough.
        monkeypatch.setattr(isa, "is_outlinable", lambda item: True)
        body.length -= 1
    elif fault == "flow":
        body.flows_to = []
    elif fault == "inadmissible":
        monkeypatch.setattr(isa, "is_outlinable", lambda item: False)
    elif fault == "ret-flow":
        end.flows_to = [Address.absolute(0)]
    elif fault == "ret-opcode":
        end.original_data = b"\xcb"
    elif fault == "fallthrough":
        end.type = InstructionType.ARITHMETIC
    else:
        end.type = InstructionType.BRANCH
        end.original_data = bytes.fromhex("eb10")
        end.length = 2
        end.flows_to = [Address.absolute(BASE + 32)]
        assert isa.outline_tail(block) == (0, 0)
        if fault == "jump-opcode":
            end.original_data = bytes.fromhex("7510")
        elif fault == "unknown":
            end.flows_to = [Address.unknown_nonlocal()]
        elif fault == "multiple":
            end.flows_to.append(Address.absolute(BASE + 5))
    assert isa.outline_tail(block) is None


@pytest.mark.parametrize("fault", ["address", "target", "opcode", "disagreement"])
def test_relocated_jump_must_agree(tmp_path, monkeypatch, fault):
    first = bytes.fromhex("83c007 e930000000")
    second = bytes.fromhex("83c007 e928000000")
    image, up = _lift(tmp_path, "x86_64", [first, second])
    move = up.isa.relocate_instruction

    def relocate(item, pc):
        relocated = move(item, pc)
        if item.type is not InstructionType.BRANCH or (item.address == pc and fault != "opcode"):
            return relocated
        changes = {
            "address": dict(address=pc + 1),
            "target": dict(flows_to=[Address.absolute(BASE)]),
            "opcode": dict(original_data=bytes.fromhex("e830000000")),
            "disagreement": dict(original_data=item.original_data),
        }
        return replace(relocated, **changes[fault])

    monkeypatch.setattr(up.isa, "relocate_instruction", relocate)
    blocks = tuple(fn.basic_blocks[0] for fn in up.function_map.values())
    with pytest.raises(ValueError):
        outliner.tail_merger.shared_instructions(blocks, 2, BASE, up.isa)
    result = outliner.run_optimizer(image, up, up.isa, [])
    assert not result.selected_matches
    assert image.image_bytes() == first + second


@pytest.mark.parametrize("name,good,bad", [
    ("armv7a", "000000ea", "0000001a"),
    ("armv7a_thumb", "00e0", "00d0"),
    ("cortex_m3", "00f000b8", "00f000f8"),
    ("aarch64", "00000014", "00000094"),
    ("mips32", "08000000 00000000", "08000000 24630001"),
    ("ppc32", "48000000", "48000001"),
    ("riscv32", "01a0", "0120"),
    ("riscv64", "6f000000", "ef000000"),
    ("x86", "eb00", "7400"),
    ("x86_64", "e900000000", "e800000000"),
])
def test_only_non_linking_branch_forms(name, good, bad):
    isa = create_isa(name)
    branch = isa.make_tail_branch()
    for encoded, expected in ((good, True), (bad, False)):
        raw = bytes.fromhex(encoded)
        assert isa.is_tail_jump(replace(branch, original_data=raw, length=len(raw))) is expected

@pytest.mark.parametrize("name", ["riscv32", "riscv64"])
def test_indirect_call_bypasses_start_of_tail(tmp_path, name):
    site = bytes.fromhex("13051500 13052500 67800000")
    # AUIPC t0,0 followed by a jump over a definition of t0. A linear
    # reference scan misses the destination of JALR ra,-12(t0).
    caller = bytes.fromhex("63160500 97020000 6f00c000 93020000 67800000 e78042ff 67800000")
    image, up = _lift(tmp_path, name, [site, site, caller])
    up.build_xrefs()
    (call, target), = indirect_targets(up.function_map.values(), up.isa.xlen)
    assert target == BASE + len(site) + 4
    callee = up.function_map[Address.absolute(BASE + len(site))]
    assert any(ref.from_.value == call.address and ref.to.value == target for ref in callee.incoming_references)
    result = outliner.run_optimizer(image, up, up.isa, [])
    assert not result.selected_matches
    assert image.image_bytes() == site * 2 + caller


@pytest.mark.parametrize("name,raw,reader", [
    ("x86_64", "5b5dc3", "0fb605f6ffffff c3"),
    ("riscv64", "13051500 13052500 67800000", "17050000 034545ff 67800000"),
])
def test_external_read_of_entry_byte(tmp_path, name, raw, reader):
    # Both loads read the first byte of the second function as data.
    site = bytes.fromhex(raw)
    data = bytes.fromhex(reader)
    image, up = _lift(tmp_path, name, [site, site, data])
    up.build_xrefs()
    result = outliner.run_optimizer(image, up, up.isa, [])
    assert not result.selected_matches
    assert image.image_bytes() == site * 2 + data


@pytest.mark.parametrize("fault", ["missing", "moved", "modified"])
def test_retained_tail_must_survive_layout(tmp_path, fault):
    raw = bytes.fromhex("7406 b001 83c007 c3 b002 83c007 c3")
    image, up = _lift(tmp_path, "x86_64", [raw])
    result = outliner.extract_instruction_regions(image, up, up.isa)
    plan, = result.plans
    layout, = result.layouts.values()
    original = plan.retained.instructions[-2]
    pc = original.address
    assert outliner._place_targets([plan], result.layouts, [], up.isa)[1] is None
    if fault == "missing":
        del layout.old_to_new[pc]
    elif fault == "moved":
        layout.old_to_new[pc] = replace(original, address=pc + 1)
    else:
        layout.old_to_new[pc] = replace(original, original_data=bytes(original.length))
    assert outliner._place_targets([plan], result.layouts, [], up.isa) == ([], plan)
    assert image.image_bytes() == raw


@pytest.mark.parametrize("name,good,bad", [
    ("armv7a", "0ef0a0e1", "0ef0a011"),  # MOV pc,lr vs MOVNE
    ("armv7a", "1080bde8", "1040bde8"),  # POP with PC vs LR
    ("armv7a_thumb", "10bd", "10bc"),
    ("cortex_m3", "bde81080", "bde81040"),
    ("riscv32", "8280", "8282"),  # C.JR ra vs C.JR t0
    ("riscv64", "67800000", "67800200"),
    ("x86", "c20400", "ca0400"),  # near vs far return
    ("x86_64", "c3", "cb"),
])
def test_only_supported_returns(name, good, bad):
    isa = create_isa(name)
    for encoded, expected in ((good, True), (bad, False)):
        raw = bytes.fromhex(encoded)
        item = replace(isa.make_return_instruction(), original_data=raw, length=len(raw))
        assert isa.is_tail_return(item) is expected


@pytest.mark.parametrize("name,good,bad", [
    ("aarch64", "e00740a9", "e00340a9"),  # LDP with distinct vs duplicate destinations
    ("cortex_m3", "80bc", "00bc"),  # POP with an empty list is invalid
    ("cortex_m3", "bd46", "b546"),  # MOV sp,r7 vs MOV sp,r6
])
def test_frame_restore_forms(name, good, bad):
    isa = create_isa(name)
    for encoded, expected in ((good, True), (bad, False)):
        raw = bytes.fromhex(encoded)
        item = replace(isa.make_return_instruction(), original_data=raw, length=len(raw))
        assert (isa._tail_operation(item) is not None) is expected


@pytest.mark.parametrize("name", ["riscv32", "riscv64"])
@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("compressed", [False, True])
def test_riscv_tail_retry_excludes_moved_copy(tmp_path, name, count, compressed):
    site = bytes.fromhex("13051500 13052500 " + ("8280" if compressed else "67800000"))
    image, up = _lift(tmp_path, name, [site] * count)
    result = outliner.extract_instruction_regions(image, up, up.isa)
    plan, = result.plans
    owner = plan.retained.containing_function
    blocked = owner.start_address
    # Simulate another extraction moving the chosen ending. No branch
    # may use it. The remaining copies can only save space with >=2 sites.
    layout = outliner._layout_function(owner, {}, up.isa)
    layout.old_to_new[blocked] = replace(layout.old_to_new[blocked], address=blocked - 4)
    result.layouts[id(owner)] = layout
    result = outliner.relink_in_instructions(image, up, up.isa, result, [])
    assert image.read(blocked, len(site)) == site
    if count == 2:
        assert not result.selected_matches and not result.free_space
        assert image.image_bytes() == site * count
        return
    match, = result.selected_matches
    assert match.is_tail and len(match.blocks) == count - 1
    assert sum(r.size for r in result.free_space) == match.estimated_savings == 8 * (count - 2)
    target = match.blocks[match.tail.retained].start_location.value
    assert target != blocked and image.read(target, len(site)) == site
    for i in range(count):
        pc = BASE + i * len(site)
        if pc not in (blocked, target):
            instruction = up.isa.disassemble(image, pc)
            assert instruction.length == (2 if compressed else 4)
            assert instruction.flows_to == [Address.absolute(target)]


@pytest.mark.parametrize("name", ["riscv32", "riscv64"])
def test_riscv_tail_retry_rechecks_reach_and_sources(tmp_path, name):
    site = bytes.fromhex("13051500 13052500 8280")
    offsets = (0, 1400, 2100, 2800)
    path = tmp_path / "tails"
    path.write_bytes(site * len(offsets))
    image = RawBinary(path, [
        Region(BASE + offset, i * len(site), len(site), 5)
        for i, offset in enumerate(offsets)
    ])
    up = Uplifter(name, image)
    for offset in offsets:
        up.uplift_function(Function(str(offset), -1, BASE + offset, len(site)),
                           require_terminator=True)
    result = outliner.extract_instruction_regions(image, up, up.isa)
    plan, = result.plans
    owner = plan.retained.containing_function
    blocked = owner.start_address
    assert blocked == BASE + 1400
    layout = outliner._layout_function(owner, {}, up.isa)
    layout.old_to_new[blocked] = replace(layout.old_to_new[blocked], address=blocked - 4)
    result.layouts[id(owner)] = layout

    # The next candidate at offset 0 is out of C.J range of the last site.
    result = outliner.relink_in_instructions(image, up, up.isa, result, [])
    retry, = result.plans
    target = BASE + 2100
    assert retry.retained.start_location.value == target
    assert [block.start_location.value for block in retry.match.blocks] == [target, BASE + 2800]
    assert retry.match.common_instructions[0].address == target
    assert retry.extracted_instructions[0].address == target
    assert retry.match.tail.exit.address == target + 8
    for offset in offsets[:-1]:
        assert image.read(BASE + offset, len(site)) == site
    jump = up.isa.disassemble(image, BASE + 2800)
    assert jump.length == 2 and jump.flows_to == [Address.absolute(target)]
    assert sum(r.size for r in result.free_space) == 8


@pytest.mark.parametrize("failure", ["moved", "unencodable"])
def test_riscv_tail_retry_requires_valid_target(tmp_path, monkeypatch, failure):
    site = bytes.fromhex("13051500 13052500 67800000")
    image, up = _lift(tmp_path, "riscv64", [site] * 3)
    result = outliner.extract_instruction_regions(image, up, up.isa)
    plan, = result.plans
    owner = plan.retained.containing_function
    result.layouts[id(owner)] = outliner._layout_function(owner, {}, up.isa)
    for block in plan.match.blocks:
        if block is plan.retained or failure == "moved":
            moved = result.layouts[id(block.containing_function)].old_to_new
            pc = block.start_location.value
            moved[pc] = replace(moved[pc], address=pc - 4)
    checked = []
    can_encode = up.isa.can_encode

    def check(item, address):
        if item.type is InstructionType.BRANCH and item.flows_to:
            checked.append(address)
            return False
        return can_encode(item, address)

    monkeypatch.setattr(up.isa, "can_encode", check)
    result = outliner.relink_in_instructions(image, up, up.isa, result, [])
    assert bool(checked) == (failure == "unencodable")
    assert not result.selected_matches and not result.free_space
    assert image.image_bytes() == site * 3
