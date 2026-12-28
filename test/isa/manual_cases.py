"""Shared checks for the manual indexes and per-encoding regression goldens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from ir import Address, InstructionType
from isa.isa import DecodedFlow, ISA

DIRECTORY = Path(__file__).with_name("manual")
BASE = 0x400000
MOVE = 32


@dataclass(frozen=True)
class Image:
    data: bytes
    base: int

    def read(self, address: int, length: int) -> bytes:
        offset = address - self.base
        if not 0 <= offset <= len(self.data) - length:
            raise ValueError("read outside instruction")
        return self.data[offset:offset + length]


def lines(name: str) -> list[str]:
    return [line for line in (DIRECTORY / name).read_text().splitlines()
            if line and not line.startswith("#")]


def check_names(expected: set[str], actual: set[str]) -> None:
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing or extra:
        pytest.fail(f"missing forms {missing}, unexpected forms {extra}", pytrace=False)


@dataclass(frozen=True)
class Golden:
    data: bytes
    kind: InstructionType
    targets: str
    relocation: str
    reads: str
    writes: str

    def flows(self, address: int) -> tuple[Address, ...]:
        targets = {
            "+": Address.absolute(address + len(self.data)),
            "?": Address.unknown_local(),
            "*": Address.unknown_nonlocal(),
        }
        return tuple(targets[t] if t in targets else Address.absolute(BASE + int(t))
                     for t in self.targets.split(",") if t != "-")


def goldens(name: str) -> dict[str, Golden]:
    result = {}
    groups = {}
    for line in lines(name + ".golden"):
        if line.startswith("@"):
            key, states = line.split()
            groups[key] = states
            continue
        key, raw, kind, targets, relocation, reads, writes = line.split()
        assert key not in result, key
        result[key] = Golden(bytes.fromhex(raw), InstructionType[kind], targets, relocation,
                             groups.get(reads, reads), groups.get(writes, writes))
    return result


def check_encoding(isa: ISA, label: str, raw: bytes, expected: Golden) -> None:
    """Check one isolated instruction, including re-decoding at the new PC."""
    assert raw == expected.data, label
    image = Image(raw, BASE)
    try:
        item = isa.disassemble(image, BASE)
        flow = isa.decode_flows(image, BASE)
    except ValueError as error:
        pytest.fail(f"{isa.name} rejected {label} ({raw.hex()}): {error}", pytrace=False)
    assert item.original_data == raw and not item.flows_from, label
    assert flow == DecodedFlow(BASE, len(raw), expected.kind, expected.flows(BASE)), label
    assert flow == DecodedFlow(item.address, item.length, item.type, tuple(item.flows_to)), label
    assert (",".join(sorted(s.name for s in item.depends_on)) or "-") == expected.reads, label
    assert (",".join(sorted(s.name for s in item.modifies)) or "-") == expected.writes, label

    destination = BASE + MOVE
    if expected.relocation == "fixed":
        assert not isa.can_encode(item, destination), label
        with pytest.raises(ValueError):
            isa.relocate_instruction(item, destination)
        return

    assert isa.can_encode(item, destination), label
    moved = isa.relocate_instruction(item, destination)
    data = raw if expected.relocation == "=" else bytes.fromhex(expected.relocation)
    assert moved.original_data == data and len(data) == len(raw), label
    assert tuple(moved.flows_to) == expected.flows(destination), label
    assert moved.depends_on == item.depends_on and moved.modifies == item.modifies, label
    assert moved == isa.disassemble(Image(data, destination), destination), label
