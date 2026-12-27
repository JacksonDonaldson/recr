"""Compare indexed subset ranking with scalar checks on every contiguous interval."""

from __future__ import annotations

from dataclasses import replace
from random import Random

import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.isa import indexed_outline_skip
from optimizers import outliner, subsets
from test.optimizers.test_outliner import _MemoryBinary, _decode_function


def _sites(name, rng, trial):
    # Keep the first two copies aligned and vary the order, duplicate
    # encodings, fixed instructions and continuation in the other copies.
    for i in range(4):
        values = list(range(1, 10))
        if i >= 2:
            offset = rng.randrange(1, len(values))
            values = values[offset:] + values[:offset]
            if rng.getrandbits(1):
                values.insert(3, values[0])
        if name.startswith("x86"):
            body = [b"\xb8" + n.to_bytes(4, "little") for n in values]
            if i >= 2:
                body.insert(rng.randrange(10), b"\xff\xd2")
            suffix = (b"", b"\xff\xd2", bytes.fromhex("8b4424fc"))[(i + trial) % 3]
            yield b"".join(body) + (suffix if i else b"") + b"\xc3"
        elif name.startswith("riscv"):
            # ADDI a0,a0,n followed by writes that free different links.
            body = [0x50513 | n << 20 for n in values]
            kills = ((5, 15), (15,), (5,), ())[i if trial % 2 else (i + trial) % 4]
            body.extend(0x13 | reg << 7 | (trial + i) << 20 for reg in kills)
            yield b"".join(w.to_bytes(4, "little") for w in [*body, 0x8067])
        else:
            body = [0x38630000 | n for n in values]  # ADDI r3,r3,n
            body.insert(rng.randrange(4, 10), 0x7C0803A6)  # MTLR r0
            if (trial + i) % 3:
                body.append(0x7C0803A6)
            yield b"".join(w.to_bytes(4, "big") for w in [0x7C0802A6, *body, 0x4E800020])


def _identity(candidate):
    if candidate is None:
        return None
    return (
        outliner._match_sort_key(candidate.match), candidate.link,
        tuple(block.start_location.value for block in candidate.match.blocks),
        tuple((w.start, w.links, w.skip.original_data if w.skip else None) for w in candidate.windows),
        tuple(i.original_data for i in candidate.extracted_instructions),
    )


@pytest.mark.parametrize("name", ["x86", "x86_64", "ppc32", "riscv32", "riscv64"])
def test_every_interval_matches_scalar_search(name):
    isa = create_isa(name)
    rng = Random(101)
    call, ret = isa.call_instruction_length(), isa.ret_instruction_length()
    registers = getattr(isa, "outline_registers", ())
    accepted = rejected = 0
    for trial in range(8):
        image = _MemoryBinary()
        functions = [
            _decode_function(isa, image, str(i), 0x1000 + i * 256, data)
            for i, data in enumerate(_sites(name, rng, trial))
        ]
        index = outliner._build_instruction_index(functions, isa)
        match = max(outliner.find_basic_block_matches(index.blocks[0], index, isa), key=lambda m: m.block_count)
        assert match.block_count == 4 and len(match.encodings) == 9

        def encodings(block):
            return index.instructions[index.positions[id(block)]]

        def scalar(block, keys):
            return outliner._outline_window(block, [encodings(block)[k] for k in keys], isa)

        with isa.outline_context(functions):
            indices = {id(b): subsets.BlockIndex(b, encodings(b), isa) for b in match.blocks}
            best = None
            for order, minimum, blocks in outliner._contiguous_orders(match, encodings):
                prefixes = [indices[id(b)].prefixes(order[0], len(order)) for b in blocks]
                for count in range(len(order), minimum - 1, -1):
                    if count == len(match.encodings):
                        continue
                    keys = tuple(order[:count])
                    body = tuple(encodings(blocks[0])[k] for k in keys)
                    length = sum(item.length for item in body)
                    savings = outliner._outline_savings(length, len(blocks), call, ret)
                    if savings <= 0:
                        continue
                    subset = outliner.BasicBlockMatch(blocks, body, frozenset(keys), length, savings, is_subset=True)
                    expected = outliner._find_replacement_sites(subset, isa, lambda *_: keys, scalar)
                    rank = subsets.prefix_rank(prefixes, count, length, call, ret, registers)
                    if expected is None:
                        rejected += 1
                        assert rank is None
                    else:
                        accepted += 1
                        assert rank == outliner._match_sort_key(expected.match)
                        if best is None or rank < outliner._match_sort_key(best.match):
                            best = expected
            actual = outliner._best_subset(match, isa, encodings, scalar)
            assert _identity(actual) == _identity(best)
    assert accepted and rejected


@pytest.mark.parametrize("name,store,load", [
    ("x86", "894424fc", "8b4424fc"),
    ("x86_64", "48894424f8", "488b4424f8"),
])
def test_stack_prefixes_stop_before_covering_store(name, store, load):
    isa = create_isa(name)
    body = bytes.fromhex("b801000000 b902000000")
    for access, expected in [(store, [1, 1, 0, 0]), (load, [0, 0, 0, 0])]:
        code = body + bytes.fromhex(access + " ba03000000 c3")
        fn = _decode_function(isa, _MemoryBinary(), "site", 0x1000, code)
        block, = fn.basic_blocks
        encodings = outliner._first_by_encoding(block, isa, None)
        assert len(encodings) == 4
        prefixes = subsets.BlockIndex(block, encodings, isa).prefixes(body[:5], 4)
        assert prefixes.masks == expected
        assert expected == [isa.can_outline_region(fn, block, block.instructions, 0, n) for n in range(1, 5)]


def test_failed_intervals_do_not_build_windows(monkeypatch):
    isa = create_isa("x86")
    image = _MemoryBinary()
    n = 64
    body = b"".join(b"\xb8" + i.to_bytes(4, "little") for i in range(n))
    code = body + bytes.fromhex("8b4424fc c3")  # Read the proposed return slot.
    functions = [_decode_function(isa, image, str(i), 0x1000 + i * 512, code) for i in range(3)]
    index = outliner._build_instruction_index(functions, isa)
    match, = outliner.find_basic_block_matches(index.blocks[0], index, isa)
    walks = builds = 0
    original_walks, original_build = isa._stack_walks, outliner._find_replacement_sites

    def walk(*args):
        nonlocal walks
        walks += 1
        return original_walks(*args)

    def build(*args):
        nonlocal builds
        builds += 1
        return original_build(*args)

    monkeypatch.setattr(isa, "_stack_walks", walk)
    monkeypatch.setattr(outliner, "_find_replacement_sites", build)
    assert outliner._select_plans([match], isa, index) == []
    assert builds == 1  # Only the original full match.
    assert 0 < walks <= len(functions) * (n + 2)


def test_prefix_template_and_tie_order(monkeypatch):
    isa = create_isa("x86_64")
    image = _MemoryBinary()
    code = b"".join(b"\xb8" + i.to_bytes(4, "little") for i in range(5)) + b"\xc3"
    functions = [_decode_function(isa, image, str(i), 0x1000 + i * 256, code) for i in range(3)]
    index = outliner._build_instruction_index(functions, isa)
    match, = outliner.find_basic_block_matches(index.blocks[0], index, isa)
    adjust = isa.add_extra_stack_space

    def reject_first(item, size):
        if item.address == 0x1000:
            raise ValueError("cannot adjust first template")
        return adjust(item, size)

    # Below the early exit bound, the first interval loses the tie
    # because it needs a later template. All sites can still participate.
    monkeypatch.setattr(isa, "can_outline_region", lambda f, b, items, start, n: n <= 3)
    monkeypatch.setattr(isa, "add_extra_stack_space", reject_first)
    plan = outliner.try_generate_replacement_bytes(match, isa)
    assert plan.match.blocks == tuple(index.blocks)
    assert [r.window_start for r in plan.replacements] == [1, 1, 1]
    # At the absolute savings bound the original search takes the first
    # candidate immediately, even if a later one could have an earlier template.
    monkeypatch.setattr(isa, "can_outline_region", lambda f, b, items, start, n: n <= 4)
    plan = outliner.try_generate_replacement_bytes(match, isa)
    assert [r.window_start for r in plan.replacements] == [0, 0, 0]
    assert plan.match.blocks[0] is index.blocks[1]
    monkeypatch.setattr(isa, "add_extra_stack_space", adjust)
    monkeypatch.setattr(isa, "can_outline_region", lambda f, b, items, start, n: n <= 3)
    plan = outliner.try_generate_replacement_bytes(match, isa)
    assert [r.window_start for r in plan.replacements] == [0, 0, 0]


def test_skip_cache_is_per_resume_and_reencodes_each_source(monkeypatch):
    isa = create_isa("x86")
    code = b"\x90" * 140 + bytes.fromhex("ffd2 c3")
    fn = _decode_function(isa, _MemoryBinary(), "site", 0x1000, code)
    scans = []
    needs = isa._needs_outline_skip

    def record(function, resume):
        scans.append(resume)
        return needs(function, resume)

    monkeypatch.setattr(isa, "_needs_outline_skip", record)

    skip = indexed_outline_skip(isa, fn)
    resume = 0x1000 + 140
    jump = skip(resume - 129, resume)
    assert jump.original_data == bytes.fromhex("eb7f")
    assert skip(resume - 130, resume).original_data == bytes.fromhex("e97d000000")
    with pytest.raises(ValueError, match="no room"):
        skip(resume - 2, resume)
    assert skip(resume - 129, resume + 2) is None
    assert scans == [resume, resume + 2]
    subsets.check_skip(jump, resume - 129, resume)
    for invalid in (
        replace(jump, type=InstructionType.CALL),
        replace(jump, flows_to=[Address.absolute(resume + 1)]),
        replace(jump, length=129),
    ):
        with pytest.raises(ValueError, match="invalid outline skip"):
            subsets.check_skip(invalid, resume - 129, resume)


@pytest.mark.parametrize("skip,expected", [(0, (5, 12)), (4, (15, 12))])
def test_shared_link_prefers_net_savings_then_register_order(skip, expected):
    # Both choices have two 24-byte sites and pay for a shared return.
    t0, a5 = 1 << 5, 1 << 15
    sites = [(t0, skip), (t0 | a5, 0), (a5, 0)]
    assert subsets.best_link((5, 15), sites, 20, 28) == expected


def test_custom_checker_can_select_an_interior_window():
    isa = create_isa("x86_64")
    image = _MemoryBinary()
    keys = [b"\xb8" + i.to_bytes(4, "little") for i in range(6)]
    code = b"".join(keys) + b"\xc3"
    functions = [_decode_function(isa, image, str(i), 0x1000 + i * 256, code) for i in range(3)]
    index = outliner._build_instruction_index(functions, isa)
    match, = outliner.find_basic_block_matches(index.blocks[0], index, isa)

    def find_window(block, order):
        if order != tuple(keys[2:4]):
            return None
        return outliner._outline_window(block, block.instructions[2:4], isa)

    plan = outliner.try_generate_replacement_bytes(match, isa, index=index, find_window=find_window)
    assert plan.match.is_subset and plan.match.estimated_savings == 4
    assert [r.window_start for r in plan.replacements] == [2, 2, 2]
