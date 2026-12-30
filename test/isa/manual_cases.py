"""Compare both decoder paths and the encoder with an independent manual case."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ir import Address, Instruction, InstructionType
from test.isa.manual_state import check_views

if TYPE_CHECKING:
    from isa.isa import ISA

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
class Expectation:
    """One assembled form and its architectural effects projected onto the IR.

    An integer target is relative to BASE. Only '+' advances with the PC.
    Use '=' for a byte-preserving move, hex for a fixup, or 'fixed' with
    a reason the instruction must retain its PC. Pick a legal displacement
    for movable forms, even when the default move cannot be encoded.
    """

    data: bytes
    kind: InstructionType
    targets: str
    relocation: str
    reads: str
    writes: str
    reason: str = ""
    move: int = MOVE
    unique_targets: bool = False

    def __post_init__(self) -> None:
        if not self.data:
            raise ValueError("a manual case requires an encoding")
        if not self.move:
            raise ValueError("a manual case must test a different PC")
        if self.relocation == "fixed":
            if not self.reason.strip():
                raise ValueError("a fixed instruction requires a reason")
        elif self.reason:
            raise ValueError("a movable instruction cannot have a fixed-position reason")
        elif self.relocation != "=":
            moved = bytes.fromhex(self.relocation)
            if len(moved) != len(self.data):
                raise ValueError("a fixup must preserve the original instruction length")
            if moved == self.data:
                raise ValueError("a fixup must change the encoding at the selected destination")

    def flows(self, address: int, *, origin: int = BASE) -> tuple[Address, ...]:
        """Place the assembled example at origin and execute its copy at address."""
        targets = {
            "+": Address.absolute(address + len(self.data)),
            "?": Address.unknown_local(),
            "*": Address.unknown_nonlocal(),
        }
        flows = tuple(targets[t] if t in targets else Address.absolute(origin + int(t))
                      for t in self.targets.split(",") if t != "-")
        return tuple(dict.fromkeys(flows)) if self.unique_targets else flows


def check_placements(cases: Iterable[Expectation], counts: tuple[int, int, int]) -> None:
    """Check the manual inventory's copy, fixup and fixed totals before decoding."""
    totals = Counter(case.relocation if case.relocation in {"=", "fixed"} else "fixup" for case in cases)
    assert (totals["="], totals["fixup"], totals["fixed"]) == counts


def _decode(isa: ISA, label: str, raw: bytes, pc: int, expected: Expectation, profile: str) -> Instruction:
    from isa.isa import DecodedFlow

    image = Image(raw, pc)
    try:
        item = isa.disassemble(image, pc)
        flow = isa.decode_flows(image, pc)
    except ValueError as error:
        pytest.fail(f"{isa.name} rejected {label} at {pc:#x} ({raw.hex()}): {error}", pytrace=False)
    assert item.original_data == raw and not item.flows_from, label
    wanted = DecodedFlow(pc, len(raw), expected.kind, expected.flows(pc))
    assert flow == wanted, label
    assert flow == DecodedFlow(item.address, item.length, item.type, tuple(item.flows_to)), label
    continuation = pc + len(raw) if "+" in expected.targets.split(",") else None
    assert isa.fallthrough_target(item) == continuation, label
    assert list(isa.decode_range(image, pc, pc + 1)) == [wanted], label
    control = [] if expected.kind in (InstructionType.ARITHMETIC, InstructionType.NOP) else [wanted]
    assert list(isa.decode_control_flow_range(image, pc, pc + 1)) == control, label
    assert (",".join(sorted(s.name for s in item.depends_on)) or "-") == expected.reads, label
    assert (",".join(sorted(s.name for s in item.modifies)) or "-") == expected.writes, label
    check_views(item.depends_on, isa.name, profile, label)
    check_views(item.modifies, isa.name, profile, label)
    return item


def check_prefixes(isa: ISA, label: str, raw: bytes) -> None:
    """Require incomplete encodings to fail before a full or flow-only decode."""
    for length in range(len(raw)):
        prefix = Image(raw[:length], BASE)
        for decode in (isa.disassemble, isa.decode_flows):
            try:
                decode(prefix, BASE)
            except ValueError:
                continue
            pytest.fail(f"{isa.name} {decode.__name__} accepted {length}/{len(raw)} bytes of {label}: {raw.hex()}")


def check_encoding(isa: ISA, label: str, raw: bytes, expected: Expectation, *, profile: str = "") -> None:
    """Exercise original placement, then check a real move or a required refusal."""
    assert raw == expected.data, label
    # Intel checks its prefixes separately because 9B is also a complete
    # FWAIT and can be followed by an incomplete second instruction.
    if not isa.name.startswith("x86"):
        check_prefixes(isa, label, raw)
    item = _decode(isa, label, raw, BASE, expected, profile)
    assert isa.can_encode(item, BASE), label
    assert isa.required_length(item, BASE) == len(raw), label
    assert isa.relocate_instruction(item, BASE) == item, label

    destination = BASE + expected.move
    if expected.relocation == "fixed":
        assert not isa.can_encode(item, destination), (label, expected.reason)
        with pytest.raises(ValueError):
            isa.required_length(item, destination)
        with pytest.raises(ValueError):
            isa.relocate_instruction(item, destination)
        return

    assert isa.can_encode(item, destination), label
    assert isa.required_length(item, destination) == len(raw), label
    moved = isa.relocate_instruction(item, destination)
    data = raw if expected.relocation == "=" else bytes.fromhex(expected.relocation)
    assert moved.original_data == data and len(data) == len(raw), label
    assert moved.depends_on == item.depends_on and moved.modifies == item.modifies, label
    assert moved == _decode(isa, label, data, destination, expected, profile), label
