"""Independent assembled instruction corpus for Cortex-M3 state and flow."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from ir import Address, InstructionType, StateSpace, StateSpaceKind
from isa import create_isa
from isa.isa import DecodedFlow
from test.isa.arm_manual import effects
from test.isa.cortex_m3_cases import GROUPS, Case
from test.isa.test_cortex_m3 import Image


_BASE = 0x08001000
_FLAGS = StateSpace(StateSpaceKind.FLAG, "xpsr", 4)
_MEMORY = StateSpace(StateSpaceKind.MEMORY, "mem", 0)


def _states(text: str, flags: bool = False) -> set[StateSpace]:
    states = {
        {"xpsr": _FLAGS, "mem": _MEMORY}.get(name, StateSpace(StateSpaceKind.REGISTER, name, 4))
        for name in text.split()
    }
    if flags:
        states.add(_FLAGS)
    return states


def _assemble(directory: Path, cases: tuple[Case, ...]) -> tuple[tuple[Case, Image], ...]:
    asm, obj = directory / "corpus.s", directory / "corpus.o"
    lines = [".syntax unified", ".thumb", ".text"]
    for index, case in enumerate(cases):
        lines.extend((".balign 4", f"case_{index}:", case.asm, f".size case_{index}, .-case_{index}"))
    asm.write_text("\n".join(lines) + "\n")
    command = ["arm-none-eabi-as", "-mcpu=cortex-m3", "-mimplicit-it=never", "-o", obj, asm]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    listing = subprocess.run(["arm-none-eabi-objdump", "-d", obj], capture_output=True, text=True, check=True).stdout
    widths = {
        int(match[1], 16): len(match[2].replace(" ", "")) // 2
        for match in re.finditer(r"^\s*([0-9a-f]+):\s+([0-9a-f]{4}(?: [0-9a-f]{4})?)\s+\S", listing, re.M)
    }
    with obj.open("rb") as stream:
        elf = ELFFile(stream)
        symtab = elf.get_section_by_name(".symtab")
        symbols = {symbol.name: (symbol["st_value"], symbol["st_size"]) for symbol in symtab.iter_symbols()}
        data = elf.get_section_by_name(".text").data()
        result = []
        for index, case in enumerate(cases):
            position, length = symbols[f"case_{index}"]
            assert length in (2, 4) and length == widths[position], case.asm
            result.append((case, Image(data[position:position + length], _BASE + position)))
        return tuple(result)


@pytest.fixture(scope="module", params=tuple(GROUPS))
def corpus(request, tmp_path_factory):
    return _assemble(tmp_path_factory.mktemp(f"thumb-{request.param}"), GROUPS[request.param])


def _expected_flows(case: Case, image: Image) -> list[Address]:
    following = Address.absolute(image.base + len(image.data))
    if case.kind is InstructionType.RET:
        return []
    if case.kind is InstructionType.CALL_INDIRECT:
        return [Address.unknown_nonlocal(), following]
    if case.target is None:
        return [Address.unknown_local()] if case.kind is InstructionType.BRANCH else [following]
    target = Address.absolute(image.base + case.target)
    return [target] if case.asm.startswith(("b.n ", "b.w ")) else [target, following]


def test_thumb_corpus_exact_state_and_flow(corpus):
    isa = create_isa("cortex_m3")
    for case, image in corpus:
        instruction = isa.disassemble(image, image.base)
        assert instruction.original_data == image.data, case.asm
        assert instruction.length == len(image.data), case.asm
        assert instruction.type is case.kind, case.asm
        assert set(instruction.depends_on) == _states(case.reads, case.flags), case.asm
        assert set(instruction.modifies) == _states(case.writes, case.flags), case.asm
        assert instruction.flows_from == [], case.asm
        expected = _expected_flows(case, image)
        assert instruction.flows_to == expected, case.asm
        assert isa.decode_flows(image, image.base) == DecodedFlow(
            image.base, len(image.data), case.kind, tuple(expected),
        ), case.asm
        if case.kind is InstructionType.BRANCH:
            continuation = image.base + len(image.data) if len(expected) == 2 else None
            assert isa.fallthrough_target(instruction) == continuation, case.asm


def test_thumb_corpus_rejects_every_proper_prefix(corpus):
    isa = create_isa("cortex_m3")
    for case, image in corpus:
        for size in range(len(image.data)):
            prefix = Image(image.data[:size], image.base)
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError, match="unmapped|truncated"):
                    decode(prefix, prefix.base)


def test_thumb_corpus_relocation(corpus: tuple[tuple[Case, Image], ...], tmp_path: Path) -> None:
    isa = create_isa("cortex_m3")
    rules = [effects("m3", case.asm) for case, _ in corpus]
    changes = tuple(Case(rule.fixup) for rule in rules if rule.fixup)
    adjusted = iter(_assemble(tmp_path, changes) if changes else ())
    for (case, image), rule in zip(corpus, rules, strict=True):
        assert rule.kind == case.kind
        assert rule.reads == {s.name for s in _states(case.reads, case.flags)}, case.asm
        assert rule.writes == {s.name for s in _states(case.writes, case.flags)}, case.asm
        # Check the other halfword alignment on byte-preserving moves.
        address = image.base + (rule.move if rule.fixup else 0x1002)
        instruction = isa.disassemble(image, image.base)
        assert isa.can_encode(instruction, image.base)
        assert isa.required_length(instruction, image.base) == len(image.data)
        assert isa.relocate_instruction(instruction, image.base) == instruction
        if rule.fixed:
            assert not isa.can_encode(instruction, address), case.asm
            with pytest.raises(ValueError):
                isa.required_length(instruction, address)
            with pytest.raises(ValueError):
                isa.relocate_instruction(instruction, address)
            continue

        assert isa.can_encode(instruction, address), case.asm
        assert isa.required_length(instruction, address) == len(image.data), case.asm
        moved = isa.relocate_instruction(instruction, address)
        data = next(adjusted)[1].data if rule.fixup else image.data
        destination = Image(data, address)
        flows = _expected_flows(case, destination)
        if case.target is not None:
            flows[0] = Address.absolute(image.base + case.target)
        assert moved.original_data == data and moved.address == address and moved.length == len(image.data)
        assert moved.flows_to == flows and moved.type == case.kind, case.asm
        assert set(moved.depends_on) == _states(case.reads, case.flags), case.asm
        assert set(moved.modifies) == _states(case.writes, case.flags), case.asm
        assert moved == isa.disassemble(destination, address)
        assert isa.decode_flows(destination, address) == DecodedFlow(address, len(data), case.kind, tuple(flows))


def test_thumb_range_and_reference_recovery(corpus):
    isa = create_isa("cortex_m3")
    start, end = corpus[0][1].base, max(image.base + len(image.data) for _, image in corpus)
    blob = bytearray(end - start)
    for _, image in corpus:
        offset = image.base - start
        blob[offset:offset + len(image.data)] = image.data
    image = Image(bytes(blob), start)
    flows = list(isa.decode_range(image, start, end))
    assert all(flow is None for flow in flows[1::2])
    targets = {row.base + case.target for case, row in corpus if case.target is not None}
    if targets:
        found = set(isa.iter_control_flow_references(image, start, end, targets))
        for case, row in corpus:
            if case.target is not None:
                assert (row.base, row.base + case.target) in found, case.asm
    for case, row in corpus:
        assert flows[row.base - start] == DecodedFlow(
            row.base, len(row.data), case.kind, tuple(_expected_flows(case, row)),
        ), case.asm
