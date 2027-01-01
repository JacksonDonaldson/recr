"""Check canonical state kinds and operand widths from the manuals and ir.md."""

from __future__ import annotations

from functools import cache
import re

from ir import StateSpace, StateSpaceKind as Kind


def _intel_width(name: str, native: int) -> int | None:
    # SDM Vol. 1 §§3.4, 8.1, 9.1, 10.1 and Vol. 2A §3.1.1. Register aliases
    # refer to the full IR register, including for scalar SIMD operations.
    if re.fullmatch(r"[ER](?:AX|BX|CX|DX|SI|DI|SP|BP|IP|8|9|1[0-5])|[CD]R\d+|[FG]S_OFFSET", name):
        return native
    if name in {"FPUInstructionPointer", "FPUDataPointer"}:
        return native
    # SDM vol. 1, Intel AMX palette 1.
    if re.fullmatch(r"TMM[0-7]", name):
        return 1024
    if re.fullmatch(r"ZMM\d+", name) or name == "TILECFG":
        return 64
    if re.fullmatch(r"ST[0-7]", name):
        return 10
    if re.fullmatch(r"(?:MM|K)[0-7]", name) or name in {"XCR0", "SSP", "IA32_PL0_SSP", "IA32_PASID"}:
        return 8
    if name == "IWKey":
        return 49
    if re.fullmatch(r"BND[0-3]", name):
        return 16
    if name in {"BNDCFGS", "BNDCFGU", "BNDSTATUS"}:
        return 8
    if name == "MXCSR":
        return 4
    if name in {"CS", "SS", "ES", "DS", "FS", "GS", "FPUControlWord", "FPUStatusWord", "FPUTagWord",
                "FPUPointerSelector", "FPUDataSelector", "FPULastInstructionOpcode"}:
        return 2
    # Synthetic descriptor views have no single architectural operand size.
    return None


@cache
def _shape(target: str, profile: str, name: str) -> tuple[Kind, int | None]:
    if name in {"nzcv", "xpsr", "cr", "flags"}:
        return Kind.FLAG, 1 if name == "flags" else 4
    if name in {"mem", "memory"}:
        return Kind.MEMORY, 0
    if name in {"ram", "csreg"}:
        # Intel memory accesses have operand-dependent widths, checked
        # separately against mN and the addressing form in test_x86_memory.
        return Kind.MEMORY, 1 if target.startswith("riscv") else None
    if target.startswith("x86"):
        return Kind.REGISTER, _intel_width(name, 4 if target == "x86" else 8)
    if target.startswith("riscv"):
        # I/F/D/Q and V. All floating views share FLEN. VLEN depends on
        # the implementation, and a runtime LMUL can span several registers.
        if name.startswith("f"):
            base, *extensions = profile.split("_")
            if "q" in base:
                return Kind.REGISTER, 16
            if set(base) & {"g", "d", "v"} or set(extensions) & {"zcd", "zve64d"}:
                return Kind.REGISTER, 8
            single = {"zfa", "zcf", "zfh", "zfhmin", "zfbfmin", "zve32f", "zve64f", "zvfbfmin", "zvfbfwma",
                      "zvfh", "zvfhmin"}
            if "f" in base or set(extensions) & single:
                return Kind.REGISTER, 4
            return Kind.REGISTER, 8  # Default ILP32D/LP64D ABI state.
        if name.startswith("v"):
            return Kind.REGISTER, None
        if name in {"RESERVE", "RESERVE_LENGTH"}:
            return Kind.REGISTER, 1
        return Kind.REGISTER, 4 if target == "riscv32" else 8
    if target == "aarch64":
        # Arm DDI 0602. W aliases X, and all SIMD lanes alias V.
        return Kind.REGISTER, 16 if name.startswith("v") else 8
    if target.startswith(("armv7a", "cortex_m")):
        # DDI 0406C.c A2.6 and DDI 0403E.e A2.5. Two S views share D.
        return Kind.REGISTER, 8 if name.startswith("d") else 4
    if target.startswith("ppc"):
        # Power ISA Book I §§3–7 and Book II §3. Both PPR views alias
        # the full register. FPRs alias VSX even on the PPC32 profile.
        if name == "ppr":
            return Kind.REGISTER, 8
        # Book III Table 5.1. A partial view (e.g. TBU, PPR32) still
        # depends on the complete canonical register.
        if name in {"fpscr", "vscr", "vrsave", "dsisr", "pidr", "ctrl", "pspb", "dawrx0", "dawrx1",
                    "pvr", "hdsisr", "lpidr", "pir"} or re.fullmatch(r"pmc[1-6]", name):
            return Kind.REGISTER, 4
        if re.fullmatch(r"(?:f|vs)\d+", name):
            return Kind.REGISTER, 16
        return Kind.REGISTER, 4 if target == "ppc32" and name == "pc" else 8
    raise AssertionError(f"missing canonical register rules for {target}")


def check_views(states: list[StateSpace], target: str, profile: str, label: str) -> None:
    for state in states:
        kind, size = _shape(target, profile, state.name)
        assert state.kind == kind, (label, state)
        if size is not None:
            assert state.size == size, (label, state)
