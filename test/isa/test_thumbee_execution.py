"""Compare ARMv7-A ThumbEE state, control flow and relocation to A9 execution."""

from __future__ import annotations

from itertools import chain

import pytest

from ir import Address, InstructionType as Kind
from isa import create_isa
from test.isa.manual_cases import BASE, Image
from test.isa.thumbee_machine import Machine


def test_thumbee_program() -> None:
    machine = Machine(BASE, ee=False)
    machine.step(bytes.fromhex("bff31f8f"))
    assert machine.ee and machine.pc == BASE + 4
    machine.regs[1:4] = [0x123480ff, 0xfffffff8, 3]
    machine.step(bytes.fromhex("d150"))  # STR R1,[R2,R3,LSL #2], wraps to address 4.
    assert machine.memory == {4: 0xff, 5: 0x80, 6: 0x34, 7: 0x12}
    machine.regs[2] = 0xfffffffe
    machine.step(bytes.fromhex("d45e"))
    assert machine.regs[4] == 0xffff80ff
    machine.step(bytes.fromhex("d45a"))
    assert machine.regs[4] == 0x80ff
    machine.regs[9] = 0xffffff08
    machine.step(bytes.fromhex("f9cf"))
    assert machine.access == (4, 4, "store")
    machine.step(bytes.fromhex("fccd"))
    assert machine.regs[4] == machine.regs[1]
    machine.regs[10] = 0xffffff88
    machine.step(bytes.fromhex("fdcb"))
    assert machine.regs[5] == machine.regs[1]
    machine.regs[2] = 32
    machine.step(bytes.fromhex("d6c9"))
    assert machine.regs[6] == machine.regs[1]
    machine.step(bytes.fromhex("bff30f8f"))
    assert not machine.ee and machine.pc == BASE + 22


def test_thumbee_dispatch() -> None:
    for word, param, handler, linked in (
        (0xc0e1, 7, 1, False), (0xc2fe, 0, 254, False),
        (0xc380, 0, 128, True), (0xc7e2, 31, 2, True),
    ):
        machine = Machine(0xfffffffe)
        machine.step(word.to_bytes(2, "little"))
        assert machine.regs[8] == param and machine.pc == machine.teehbr + handler * 32
        assert machine.regs[14] == int(linked)
    for raw, offset in (("d158", 4), ("d1ca", 8)):
        for passed in (True, False):
            machine = Machine(0xfffffffc, it=4)
            machine.step(bytes.fromhex(raw), passed=passed)
            assert machine.access is None
            if passed and offset == 4:
                assert machine.reads == {2}  # NullCheck precedes evaluation of R3.
            assert machine.pc == (machine.teehbr - offset if passed else 0xfffffffe)
            assert machine.regs[14] == int(passed)
            assert machine.it == (0 if passed else 8)


def test_thumbee_execution() -> None:
    """Sweep A9.4 scaled transfers and every A9.5 halfword, including aliases."""
    thumb = create_isa("armv7a_thumb")
    isa = thumb.thumbee
    names = [f"r{i}" for i in range(13)] + ["sp", "lr"]
    scaled = (range(first, first + 512) for first in (0x5000, 0x5200, 0x5800, 0x5a00, 0x5e00))
    for word in chain(range(0xc000, 0xd000), *scaled):
        raw = word.to_bytes(2, "little")
        image = Image(raw, BASE)
        # Null, ascending and descending operands exercise both outcomes
        # of every non-aliased array check and every null check.
        states = [Machine(BASE, regs=regs) for regs in
                  ([0] * 13 + [16, 0], list(range(1, 16)), list(range(15, 0, -1)))]
        try:
            for cpu in states:
                cpu.step(raw)
        except ValueError:
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(image, BASE)
            continue
        item = isa.disassemble(image, BASE)
        assert tuple(item.flows_to) == isa.decode_flows(image, BASE).flows_to
        reads = {names[r] for cpu in states for r in cpu.reads}
        writes = {names[r] for cpu in states for r in cpu.writes}
        for cpu in states:
            if cpu.access:
                (reads if cpu.access[2] == "load" else writes).add("mem")
        linked = "lr" in writes
        call = linked and all(cpu.regs[14] == BASE + 3 for cpu in states)
        assert item.type is (Kind.CALL_INDIRECT if call else Kind.BRANCH)
        edges = [Address.unknown_nonlocal()]
        if call or any(cpu.pc == BASE + 2 for cpu in states):
            edges.append(Address.absolute(BASE + 2))
        assert item.flows_to == edges, raw.hex()
        if linked:
            reads.add("pc")
            if not call:
                reads.add("xpsr")
                writes.add("xpsr")
        reads.add("system")
        writes.add("pc")
        # The ABI also accounts for effects of the handler after a call.
        actual_reads = {s.name for s in item.depends_on}
        actual_writes = {s.name for s in item.modifies}
        assert (reads <= actual_reads if call else reads == actual_reads), raw.hex()
        assert (writes <= actual_writes if call else writes == actual_writes), raw.hex()
        site = BASE + 0x100
        assert thumb.can_encode(item, site) == (not linked)
        if linked:
            with pytest.raises(ValueError):
                thumb.relocate_instruction(item, site)
        else:
            moved = thumb.relocate_instruction(item, site)
            machine = Machine(site, regs=[0] * 13 + [16, 0])
            machine.step(moved.original_data)
            assert machine == states[0] and moved.thumb_ee
