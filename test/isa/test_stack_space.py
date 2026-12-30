"""x86-64 stack biasing, Intel SDM vol. 2A Tables 2-2, 2-3 and §2.6.

NASM assembles the operand before and after the bias. Check both against
the same SDM operation and address-register set. Only the offset changes.
"""

from __future__ import annotations

import re

import pytest

from ir import Address, Instruction
from isa.x86_64 import X86_64ISA
from test.isa.intel_manual import expectation_for_operands, kind, source_flows
from test.isa.intel_operands import operands, typed
from test.isa.intel_scalar import effects
from test.isa.manual_cases import check_encoding
from test.isa.test_intel_manual import FORMS
from test.isa.test_x86_memory import check_intel_prefixes

VARIANTS = (
    "rsp_disp8",
    "rsp_disp32",
    "esp_disp8",
    "esp_disp32",
    "rbp_disp8",
    "sib_disp8",
    "rbp_zero",
    "sib_zero",
    "rsp_zero",
    "sib_rsp_zero",
)


class _BytesBinary:
    """Minimal Binary stand-in for the disassembler."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self, address: int, length: int) -> bytes:
        return self.data[address : address + length]


def _disassemble(isa: X86_64ISA, data: bytes) -> Instruction:
    return isa.disassemble(_BytesBinary(data), 0)


def _case_bytes(case: dict[str, object], field: str) -> bytes:
    data = bytes.fromhex(case[field])
    return data[int(case["instruction_offset"]) :]


def _state_keys(states) -> set[tuple[object, str]]:
    return {(state.kind, state.name) for state in states}


def _check_effects(ins: Instruction, form: str, assembly: str, data: bytes) -> None:
    # _case_bytes selects the memory instruction after NASM's standalone
    # FWAIT. Only that second, no-wait operation gets a displacement bias.
    if assembly.split()[0] in {"FSAVE", "FSTCW", "FSTENV", "FSTSW"}:
        assert data[0] != 0x9b
        assembly = "FN" + assembly[1:]
    op = operands(64, form, assembly, data)
    reads, writes = effects(op, data)
    assert ins.type is kind(op), assembly
    assert ins.address == 0 and ins.length == len(data), assembly
    assert ins.original_data == data, assembly
    assert ins.flows_from == [], assembly
    assert ins.flows_to == source_flows(form, assembly, 0, len(data)), assembly
    assert _state_keys(ins.modifies) == typed(writes), assembly
    assert _state_keys(ins.depends_on) == typed(reads), assembly


def _explicit_memory_forms() -> set[str]:
    # SDM operand notation, §3.1.1.3. The original NASM corpus chooses
    # the register alternative of r/m. Strings have implicit addresses.
    # The three prefix examples and UD0 use a memory operand by design.
    implicit = {"MOVS", "STOS", "LODS", "CMPS", "SCAS", "INS", "OUTS", "XLAT"}
    memory = re.compile(r"[ ,](?:vm(?:32|64)[xyz]|m(?:\d+|em|ib|\s*$|,))")
    return {"LOCK", "XACQUIRE", "XRELEASE", "UD0"} | {
        form for form in FORMS if form.split()[0] not in implicit and memory.search(form)
    }


def test_stack_cases_cover_explicit_memory_variants(
    intel_cases: dict[str, dict[str, str]],
    stack_cases: dict[str, object],
) -> None:
    explicit = _explicit_memory_forms()
    memory_forms = explicit | {"CALL r/m64", "JMP r/m64"}
    cases = stack_cases["cases"]
    assert stack_cases["memory_forms"] == len(memory_forms) == 296
    assert {form for form, case in intel_cases.items() if "[rbx" in case["assembly"]} == explicit
    # A VSIB operand already has a vector index. It cannot take a second
    # index (the three variants using RAX*4 in the stack fixture).
    variants = {(form, variant) for form in memory_forms for variant in VARIANTS
                if not (variant.startswith("sib_") and re.search(r"vm(?:32|64)[xyz]", form))}
    assert len(cases) == len(variants) == 216 * 10 + 80 * 7
    assert {(case["form"], case["variant"]) for case in cases} == variants


def test_each_explicit_memory_form_has_an_adjustable_case(stack_cases: dict[str, object]) -> None:
    adjustable_forms = {
        case["form"]
        for case in stack_cases["cases"]
        if case["adjustable"]
    }
    assert adjustable_forms == _explicit_memory_forms() | {"CALL r/m64", "JMP r/m64"}


@pytest.mark.parametrize("mnemonic,near,far", [("CALL", 2, 3), ("JMP", 4, 5)])
def test_stack_transfer_selectors(
    mnemonic: str, near: int, far: int,
    intel_cases: dict[str, dict[str, str]], stack_cases: dict[str, object],
) -> None:
    # SDM vol. 2 Group 5. The three far-pointer widths use the same
    # ModR/M.reg field and distinct operand-size encodings.
    prefixes = {"m16:16": b"\x66", "m16:32": b"", "m16:64": b"\x48"}
    for width, prefix in prefixes.items():
        row = intel_cases[f"{mnemonic} {width}"]
        assert bytes.fromhex(row["old"]) == prefix + bytes((0xff, far << 3 | 3))
    for width, prefix in {**prefixes, "r/m64": b""}.items():
        selected = [c for c in stack_cases["cases"] if c["form"] == f"{mnemonic} {width}"]
        assert len(selected) == len(VARIANTS)
        for case in selected:
            for field in ("original", "adjusted"):
                raw = _case_bytes(case, field)
                if case["variant"].startswith("esp"):
                    assert 0x67 in raw[:2], case
                    raw = raw.replace(b"\x67", b"", 1)
                assert raw.startswith(prefix + b"\xff"), case
                assert raw[len(prefix) + 1] >> 3 & 7 == (near if width == "r/m64" else far), case


def test_every_variant_has_cases(stack_cases: dict[str, object]) -> None:
    variants = {case["variant"] for case in stack_cases["cases"]}
    assert variants == set(VARIANTS)


def test_stack_cases_include_vsib_forms(
    intel_cases: dict[str, dict[str, str]],
    stack_cases: dict[str, object],
) -> None:
    vsib_forms = {
        form
        for form, case in intel_cases.items()
        if "[rbx+" in case["assembly"]
    }
    generated_forms = {case["form"] for case in stack_cases["cases"]}

    assert vsib_forms
    assert vsib_forms <= generated_forms


def test_stack_cases_exercise_evex_compressed_disp8(
    stack_cases: dict[str, object],
) -> None:
    reasons = {case["reason"] for case in stack_cases["cases"]}

    assert "evex_compressed" in reasons


@pytest.mark.parametrize("variant", VARIANTS)
def test_unbiased_stack_encodings(
    variant: str, stack_cases: dict[str, object], x86_64_isa: X86_64ISA,
) -> None:
    # Moving with the existing stack pointer is independent of whether
    # the outline call's extra eight bytes can be compensated in place.
    for case in stack_cases["cases"]:
        if case["variant"] != variant:
            continue
        data = bytes.fromhex(case["original"])
        label = f"{case['form']} {variant}"
        assembly = case["assembly"]
        check_intel_prefixes(x86_64_isa, label, data)
        if data.startswith(b"\x9b\x67"):
            # 67H belongs to the memory instruction following WAIT.
            _check_effects(_disassemble(x86_64_isa, data), "WAIT", "WAIT", b"\x9b")
            data = data[1:]
            assembly = "FN" + assembly[1:]
        op = operands(64, case["form"], assembly, data)
        check_encoding(x86_64_isa, label, data, expectation_for_operands(op, data))


@pytest.mark.parametrize("variant", VARIANTS)
def test_adjustable_stack_cases(
    variant: str,
    stack_cases: dict[str, object],
    x86_64_isa: X86_64ISA,
) -> None:
    cases = [
        case
        for case in stack_cases["cases"]
        if case["variant"] == variant and case["adjustable"]
    ]

    for case in cases:
        instruction = _disassemble(
            x86_64_isa, _case_bytes(case, "original")
        )
        _check_effects(instruction, case["form"], case["assembly"], _case_bytes(case, "original"))
        adjusted = x86_64_isa.add_extra_stack_space(instruction, 8)
        _check_effects(adjusted, case["form"], case["assembly"], _case_bytes(case, "adjusted"))
        assert (
            x86_64_isa.is_outlinable(instruction) is case["outlinable"]
        ), case["form"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_unadjustable_stack_cases(
    variant: str,
    stack_cases: dict[str, object],
    x86_64_isa: X86_64ISA,
) -> None:
    cases = [
        case
        for case in stack_cases["cases"]
        if case["variant"] == variant and not case["adjustable"]
    ]

    for case in cases:
        instruction = _disassemble(
            x86_64_isa, _case_bytes(case, "original")
        )
        _check_effects(instruction, case["form"], case["assembly"], _case_bytes(case, "original"))
        assert x86_64_isa.is_outlinable(instruction) is False, case["form"]
        with pytest.raises(ValueError):
            x86_64_isa.add_extra_stack_space(instruction, 8)


@pytest.mark.parametrize(
    "assembly, original, adjusted",
    [
        ("mov eax, [rbp]", "8b4500", "8b4500"),
        ("mov eax, [rbp+rax*4]", "8b448500", "8b448500"),
        ("mov eax, [rsp-0x80]", "8b442480", "8b442488"),
        ("mov eax, [rsp-0x79]", "8b442487", "8b44248f"),
        ("mov eax, [rsp+0x77]", "8b442477", "8b44247f"),
        ("mov eax, [rsp+0x7ffffff0]", "8b8424f0ffffff", "8b8424f8ffffff"),
        ("mov eax, [rsp-0x80000000]", "8b842400000080", "8b842408000080"),
        ("mov eax, [esp+8]", "678b442408", "678b442410"),
        ("mov eax, [ebp+8]", "678b4508", "678b4508"),
        ("lea rax, [rsp+8]", "488d442408", "488d442410"),
        ("mov rax, [rsp+8]", "488b442408", "488b442410"),
        ("mov [rsp+8], rax", "4889442408", "4889442410"),
    ],
)
def test_hand_written_adjustments(
    assembly: str,
    original: str,
    adjusted: str,
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex(original))
    result = x86_64_isa.add_extra_stack_space(instruction, 8)

    _check_effects(instruction, assembly, assembly, bytes.fromhex(original))
    _check_effects(result, assembly, assembly, bytes.fromhex(adjusted))
    assert x86_64_isa.is_outlinable(instruction) is True, assembly


def test_adjustment_preserves_state_effects(x86_64_isa: X86_64ISA) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex("488b442408"))
    adjusted = x86_64_isa.add_extra_stack_space(instruction, 8)

    for ins in (instruction, adjusted):
        assert _state_keys(ins.modifies) == typed({"RAX"})
        assert _state_keys(ins.depends_on) == typed({"RSP", "ram"})


def test_adjustment_preserves_address_and_flows(x86_64_isa: X86_64ISA) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex("488b442408"))
    instruction.address = 0x401000
    instruction.flows_from = [Address.absolute(0x401000)]
    instruction.flows_to = [Address.absolute(0x401005)]

    adjusted = x86_64_isa.add_extra_stack_space(instruction, 8)

    assert adjusted.address == instruction.address == 0x401000
    assert adjusted.flows_from == instruction.flows_from == [Address.absolute(0x401000)]
    assert adjusted.flows_to == instruction.flows_to == [Address.absolute(0x401005)]


@pytest.mark.parametrize(
    "original, pointer_size, adjusted",
    [
        ("8b442408", 1, "8b442409"),
        ("8b442408", 4, "8b44240c"),
        ("8b442408", 16, "8b442418"),
        ("488b4308", 16, "488b4308"),
    ],
)
def test_pointer_size_argument(
    original: str,
    pointer_size: int,
    adjusted: str,
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex(original))
    result = x86_64_isa.add_extra_stack_space(instruction, pointer_size)

    assert result.original_data.hex() == adjusted


def test_moffs_forms_are_outlinable_and_unchanged(
    intel_cases: dict[str, dict[str, str]],
    x86_64_isa: X86_64ISA,
) -> None:
    moffs_forms = {
        form
        for form, case in intel_cases.items()
        if "0x404020" in case["assembly"]
    }
    assert moffs_forms

    for form in moffs_forms:
        data = bytes.fromhex(intel_cases[form]["old"])
        instruction = _disassemble(x86_64_isa, data)
        adjusted = x86_64_isa.add_extra_stack_space(instruction, 8)

        assert x86_64_isa.is_outlinable(instruction) is True, form
        assert adjusted.original_data == data, form


@pytest.mark.parametrize(
    "assembly, original",
    [
        ("mov eax, [rsp]", "8b0424"),
        ("mov eax, [rsp+rax*4]", "8b0484"),
        ("mov eax, [rsp+0x78]", "8b442478"),
        ("mov eax, [rsp+0x7ffffff8]", "8b8424f8ffff7f"),
        ("mov rax, rsp", "4889e0"),
        ("mov [rsp+8], rsp", "4889642408"),
        ("cmp rsp, [rsp+8]", "483b642408"),
        # EVEX disp8 is compressed even when a 67/64 legacy prefix is present.
        ("vmovups zmm0, [esp+0x40]", "6762f17c4810442401"),
        ("vmovups zmm0, fs:[rsp+0x40]", "6462f17c4810442401"),
        # These remain representable as a compressed disp8 after +8, so the
        # guard must reject them even though the raw byte would fit.
        ("vmovss xmm0{k1}, [rsp+0x10]", "62f17e0910442404"),
        ("vmovsd xmm0{k1}, [rsp+0x10]", "62f1ff0910442402"),
        ("vmovss xmm0{k1}, [esp+0x10]", "6762f17e0910442404"),
        ("vmovsd xmm0{k1}, fs:[rsp+0x10]", "6462f1ff0910442402"),
    ],
)
def test_unadjustable_hand_written_cases(
    assembly: str,
    original: str,
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex(original))

    assert x86_64_isa.is_outlinable(instruction) is False, assembly
    with pytest.raises(ValueError):
        x86_64_isa.add_extra_stack_space(instruction, 8)


@pytest.mark.parametrize(
    "assembly, original",
    [
        ("mov rax, [rbx+8]", "488b4308"),
        ("mov eax, ebx", "89d8"),
        ("nop", "90"),
    ],
)
def test_non_stack_instructions_are_unchanged(
    assembly: str,
    original: str,
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex(original))
    result = x86_64_isa.add_extra_stack_space(instruction, 8)

    assert result.original_data == instruction.original_data, assembly
    assert x86_64_isa.is_outlinable(instruction) is True, assembly


@pytest.mark.parametrize("original", ["8b442408", "8b0424", "4889e0"])
def test_zero_pointer_size_is_a_no_op(
    original: str, x86_64_isa: X86_64ISA
) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex(original))
    result = x86_64_isa.add_extra_stack_space(instruction, 0)

    assert result.original_data == instruction.original_data


def test_negative_pointer_size_is_rejected(x86_64_isa: X86_64ISA) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex("8b442408"))

    with pytest.raises(ValueError):
        x86_64_isa.add_extra_stack_space(instruction, -8)


@pytest.mark.parametrize(
    "assembly, original",
    [
        ("ret", "c3"),
        ("call 0x401000", "e800000000"),
        ("jmp 0x401000", "e900000000"),
        ("je 0x401000", "0f8400000000"),
        ("push rbp", "55"),
        ("pop rbp", "5d"),
        ("leave", "c9"),
        ("add rsp, 8", "4883c408"),
        ("mov rsp, rbp", "4889ec"),
        ("int 0x80", "cd80"),
        ("int1", "f1"),
        ("int3", "cc"),
        ("hlt", "f4"),
        ("ud2", "0f0b"),
        ("rsm", "0faa"),
    ],
)
def test_stack_and_control_flow_instructions_are_not_call_outlinable(
    assembly: str,
    original: str,
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _disassemble(x86_64_isa, bytes.fromhex(original))

    assert not x86_64_isa.is_call_outlinable(instruction), assembly
    assert x86_64_isa.is_outlinable(instruction) is (assembly in {"pop rbp", "leave", "add rsp, 8", "mov rsp, rbp"})


@pytest.mark.parametrize("operand", [0, 3, 4, 7])
def test_invpcid_register_selector(operand: int, x86_64_isa: X86_64ISA) -> None:
    # SDM vol. 2A INVPCID. The invalidation type is ModR/M.reg. r/m=4
    # introduces a SIB and does not imply that RSP supplies the type.
    data = bytes.fromhex("660f3882") + bytes([0x44 | (operand << 3), 0x24, 0x10])
    item = _disassemble(x86_64_isa, data)
    assert not x86_64_isa.is_outlinable(item)
    if operand == 4:
        with pytest.raises(ValueError):
            x86_64_isa.add_extra_stack_space(item, 8)
    else:
        assert x86_64_isa.add_extra_stack_space(item, 8).original_data == data[:-1] + b"\x18"
