"""Generate NASM-backed expected encodings for stack-relative instruction forms."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from intel_cases import assemble, convert_form

# ``[rbx`` is the generator's placeholder for a memory operand.  Each variant
# rewrites the opening of that operand and leaves any existing index (for
# example the vector index of a VSIB gather) intact.  Only RSP-relative
# operands change: the outlining call pushes a return address and leaves RBP
# untouched.
VARIANTS = (
    ("rsp_disp8", "[rsp+0x10", "[rsp+0x18"),
    # Use an odd displacement so NASM cannot use EVEX disp8*N compression.
    ("rsp_disp32", "[rsp+0x111", "[rsp+0x119"),
    # A 32-bit address size adds a legacy 0x67 prefix before EVEX.
    ("esp_disp8", "[esp+0x40", "[esp+0x48"),
    ("esp_disp32", "[esp+0x111", "[esp+0x119"),
    ("rbp_disp8", "[rbp+0x10", "[rbp+0x10"),
    ("sib_disp8", "[rsp+rax*4+0x10", "[rsp+rax*4+0x18"),
    ("rbp_zero", "[rbp", "[rbp"),
    ("sib_zero", "[rbp+rax*4", "[rbp+rax*4"),
    ("rsp_zero", "[rsp", "[rsp+8"),
    ("sib_rsp_zero", "[rsp+rax*4", "[rsp+rax*4+8"),
)

# VSIB forms already have an index register, so adding a GPR index would be
# invalid.  The remaining variants exercise the same ModRM/SIB paths.
VSIB_EXCLUDED_VARIANTS = frozenset({"sib_disp8", "sib_zero", "sib_rsp_zero"})

# SDM vol. 2, Operation of the following instructions and the stack and
# unknown-state barriers of ir.md. A control transfer, bounds operation
# or x87 state save cannot be outlined. Cache, descriptor and extended
# context operations have unmodeled effects and conservatively clobber
# all state, including RSP. The same holds for scatter and VSIB prefetch.
# SDM vol. 3A §10.2.5 and vol. 1 §§8.1, 10.2.3 add ordering constraints
# for locked operations and floating-point control/status transfers.
NON_OUTLINABLE_MNEMONICS = frozenset("""
    CALL JMP ENTER IRET LEAVE POP PUSH RET UD0 UD1 UD2 XBEGIN
    BNDCL BNDCN BNDCU BNDLDX BNDMK BNDMOV BNDSTX
    FNSAVE FNSTENV FSAVE FSTENV CLFLUSH CLFLUSHOPT CLWB INVLPG INVPCID
    LGDT LIDT LLDT LTR LMSW LOCK XACQUIRE XRELEASE XCHG
    FSTSW FNSTSW FSTCW FNSTCW FLDCW FLDENV FRSTOR
    LDMXCSR VLDMXCSR STMXCSR VSTMXCSR FXSAVE FXSAVE64 FXRSTOR FXRSTOR64
    XSAVE XSAVEC XSAVEOPT XSAVES XRSTOR XRSTORS
    XSAVE64 XSAVEC64 XSAVEOPT64 XSAVES64 XRSTOR64 XRSTORS64
""".split())


def _expected_outlinable(assembly: str) -> bool:
    # The source inventory uses RBX for the single memory base. No
    # instruction uses RSP as a data operand before the base substitution.
    assert not any(reg in assembly.lower() for reg in ("rsp", "esp")), assembly
    mnemonic = assembly.split()[0]
    # Every supplied base variant of a VSIB instruction uses RSP, ESP
    # or RBP. A vector lane can select the outline call's return slot.
    if "[rbx+" in assembly:
        return False
    return (mnemonic not in NON_OUTLINABLE_MNEMONICS
            and not mnemonic.startswith(("J", "LOOP", "VSCATTER", "VPSCATTER", "VGATHERPF")))


def _is_evex_disp8(data: bytes) -> bool:
    # SDM vol. 2A §§2.1 and 2.6. The address override (if present)
    # precedes the four EVEX bytes, opcode and ModR/M. mod=01 uses disp8*N.
    raw = data.removeprefix(b"\x67")
    return raw[0] == 0x62 and raw[5] >> 6 == 1


def _generate_case(
    form: str, assembly: str, variant: str, base: str, biased: str
) -> dict[str, object]:
    old_line = assembly.replace("[rbx", base)
    new_line = assembly.replace("[rbx", biased)
    original = assemble(old_line, 0)
    expected = assemble(new_line, 0)

    # NASM emits x87 wait forms as a standalone FWAIT (0x9b) followed by the
    # real instruction.  The stack-relative operand belongs to the latter.
    instruction_offset = (
        1
        if len(original) > 1
        and original[:1] == b"\x9b"
        and expected[:1] == b"\x9b"
        else 0
    )
    original_instruction = original[instruction_offset:]
    expected_instruction = expected[instruction_offset:]

    def case(
        *, adjustable: bool, outlinable: bool, reason: str
    ) -> dict[str, object]:
        return {
            "form": form,
            "variant": variant,
            "assembly": old_line,
            "original": original.hex(),
            "adjusted": expected.hex(),
            "instruction_offset": instruction_offset,
            "adjustable": adjustable,
            "outlinable": outlinable,
            "reason": reason,
        }

    if original_instruction == expected_instruction:
        # The variant does not bias this operand (RBP is callee-saved), so
        # EVEX disp8 compression cannot affect the result.
        outlinable = _expected_outlinable(assembly)
        return case(
            adjustable=True,
            outlinable=outlinable,
            reason="" if outlinable else "not_outlinable",
        )

    if assembly.upper().startswith("BNDMK "):
        return case(adjustable=False, outlinable=False, reason="stack_lower_bound")

    if len(original_instruction) != len(expected_instruction):
        return case(
            adjustable=False, outlinable=False, reason="length_changes"
        )

    if _is_evex_disp8(original_instruction):
        return case(
            adjustable=False, outlinable=False, reason="evex_compressed"
        )

    outlinable = _expected_outlinable(assembly)
    return case(
        adjustable=True,
        outlinable=outlinable,
        reason="" if outlinable else "not_outlinable",
    )


def _variants_for(assembly: str) -> tuple[tuple[str, str, str], ...]:
    """Return the variants that can be applied to one memory form."""
    if "[rbx+" not in assembly:
        return VARIANTS
    return tuple(
        variant for variant in VARIANTS if variant[0] not in VSIB_EXCLUDED_VARIANTS
    )


def generate(forms_path: Path, output_path: Path, jobs: int = 8) -> None:
    forms = [
        line.strip()
        for line in forms_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    memory_forms: list[tuple[str, str]] = []
    for form in forms:
        assembly = convert_form(form)
        if form in {"CALL r/m64", "JMP r/m64"}:
            # Keep the stack-based near transfers alongside m16:16,
            # m16:32 and m16:64, which use different Group 5 selectors.
            assembly = form.split()[0] + " [rbx]"
        if assembly is not None and "[rbx" in assembly:
            memory_forms.append((form, assembly))

    tasks = [
        (form, assembly, variant, base, biased)
        for form, assembly in memory_forms
        for variant, base, biased in _variants_for(assembly)
    ]
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        cases = list(executor.map(lambda task: _generate_case(*task), tasks))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "source": forms_path.name,
                "memory_forms": len(memory_forms),
                "cases": cases,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("forms", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    generate(args.forms, args.output, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
