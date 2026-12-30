"""Intel SDM vol. 1 chapters 3, 8–15 and vol. 2A chapter 2, projected onto ir.md.

Read the concrete registers from the NASM source. The same operation can
have different operands in the original corpus and the opcode-row inventory.
The only substitutions below implement the explicitly indexed alternatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import re

from ir import StateSpaceKind


def registers(prefix: str, count: int) -> set[str]:
    return {prefix + str(i) for i in range(count)}


def native(bits: int, name: str) -> str:
    return ("R" if bits == 64 else "E") + name


@cache
def tracked(bits: int) -> frozenset[str]:
    """Full IR vocabulary for opaque effects and ABI clobbers, independent of decoding.

    Includes reserved slots and the debugger's separate bounds and descriptor
    views (Ghidra 12.2 ia.sinc register declarations). Presence in this set
    does not imply the register is directly addressable in the selected mode.
    """
    assert bits in (32, 64)
    names = {
        "flags", "ram", "CS", "ES", "DS", "SS", "FS", "GS", "FS_OFFSET", "GS_OFFSET",
        "SSP", "IA32_PL0_SSP", "IA32_PL1_SSP", "IA32_PL2_SSP", "BNDCFGS", "BNDCFGU",
        "BNDSTATUS", "XCR0", "MXCSR", "FPUControlWord", "FPUStatusWord", "FPUTagWord",
        "FPUInstructionPointer", "FPUDataPointer", "FPUPointerSelector", "FPUDataSelector",
        "FPULastInstructionOpcode", *registers("ZMM", 32), *registers("MM", 8),
        *registers("K", 8), *registers("ST", 8),
        *(native(bits, n) for n in "AX BX CX DX SI DI SP BP IP".split()),
        *(f"BND{i}{suffix}" for i in range(4) for suffix in ("", "_LB", "_UB")),
        *(n + part for n in ("GDTR", "IDTR", "LDTR", "TR") for part in ("", "_Address", "_Limit")),
    }
    if bits == 64:
        names |= {*(f"R{i}" for i in range(8, 16)), *registers("DR", 16), *registers("CR", 16),
                  "LDTR_Attributes", "TR_Attributes", "TILECFG", *registers("TMM", 8)}
    else:
        names |= {"CR0", "CR2", "CR3", "CR4", *registers("TR", 8), *registers("DR", 8)}
    return frozenset(names)


def typed(names: frozenset[str] | set[str]) -> set[tuple[StateSpaceKind, str]]:
    kinds = {"ram": StateSpaceKind.MEMORY, "flags": StateSpaceKind.FLAG}
    return {(kinds.get(name, StateSpaceKind.REGISTER), name) for name in names}


# System V AMD64 ABI §3.2.1–2 and the extended register arguments specified
# for IA-32 in ir.md. Stack arguments always alias the RAM state.
CALLEE_SAVED = {32: {"EBX", "EBP", "ESI", "EDI"}, 64: {"RBX", "RBP", "R12", "R13", "R14", "R15"}}
ARGUMENTS = {
    32: {"EAX", "ECX", "EDX", "ESP", "ram", *registers("ZMM", 8)},
    64: {"RAX", "RCX", "RDX", "RSI", "RDI", "R8", "R9", "R10", "RSP", "ram", *registers("ZMM", 8)},
}


# NASM db rows pin exact encodings. Resolve them from the named SDM opcode
# and operand tables (vol. 2A Tables 2-1, 2-2 and §2.3/2.6) explicitly.
_DB = {
    "66ff1b": "CALL far word [@]",
    "66ff2b": "JMP far word [@]",
    "f2480f38f0c1": "CRC32 rax, cl",
    "480f03c1": "LSL rax, ecx",
    "488ed8": "MOV ds, ax",
    "62f1fd08d613": "VMOVQ [@], xmm2",
    "c5eb11d9": "VMOVSD xmm1, xmm2, xmm3",
    "62f1ef0811d9": "VMOVSD xmm1, xmm2, xmm3",
    "c5ea11d9": "VMOVSS xmm1, xmm2, xmm3",
    "62f16e0811d9": "VMOVSS xmm1, xmm2, xmm3",
    "62f17d08c5c103": "VPEXTRW eax, xmm1, 3",
    "0f01ee": "RDPKRU",
    "660f01e0": "SMSW ax",
    "480f01e0": "SMSW rax",
    "0f01ef": "WRPKRU",
    "66c7f8fb0f": "XBEGIN $+0x1000",
}


@dataclass(frozen=True)
class Operands:
    bits: int
    name: str
    form: str
    args: tuple[str, ...]
    address: frozenset[str]
    mask: int
    evex: bool
    zero: bool
    far: bool
    sae: bool

    @property
    def wide(self) -> bool:
        return self.bits == 64

    def reg(self, name: str) -> str:
        return native(self.bits, name)

    def states(self, *args: str) -> set[str]:
        result: set[str] = set()
        for arg in args:
            if arg == "MEM":
                result.add("ram")
            elif re.fullmatch(r"[ABCD][HL]", arg):
                result.add(self.reg(arg[0] + "X"))
            elif re.fullmatch(r"[RE]?([ABCD]X|[SB]P|[SD]I|IP)", arg):
                result.add(self.reg(arg[-2:]))
            elif re.fullmatch(r"[XYZ]MM\d+", arg):
                result.add("ZMM" + arg[3:])
            elif not self.wide and arg.startswith("BND") and "MEM" in self.args:
                result.update({arg + "_LB", arg + "_UB"})
            elif arg in tracked(self.bits):
                result.add(arg)
            elif not re.fullmatch(r"(?:\$\+)?(?:0X[0-9A-F]+|\d+)(?::0X[0-9A-F]+)?", arg):
                raise ValueError(f"{self.name}: unsupported Intel operand {arg!r}")
        return result


def _register_three(label: str) -> str:
    """SDM Table 2-2. In these forms reg/mem register three selects BX, MM3, etc."""
    prefix = label.strip().split("/")[0].upper()
    if prefix.startswith(("XMM", "YMM", "ZMM")):
        return prefix[:3] + "3"
    if prefix.startswith(("MM", "BND")):
        return prefix.rstrip("0123456789") + "3"
    if prefix == "REG":
        # PEXTRW r/m16 has a 32-bit zero-extended register alternative.
        return "EBX"
    if prefix.startswith("R"):
        size = re.search(r"\d+", label)
        if size:
            return {"8": "BL", "16": "BX", "32": "EBX", "64": "RBX"}[size[0]]
    raise ValueError(f"unmapped register class {label}")


def _address(bits: int, arg: str) -> set[str]:
    """SDM vol. 2A Tables 2-2, 2-3 and §2.3.12. Parse the NASM address."""
    source = arg.split("[", 1)[1].removesuffix("]")
    states = set()
    for term in source.replace("-", "+").split("+"):
        if term in {"@", "RBX"}:
            states.add(native(bits, "BX"))
        elif bits == 64 and term in {"RSP", "ESP", "RBP", "EBP", "RAX*4"}:
            states.add("R" + term[1:3])
        elif index := re.fullmatch(r"[XYZ]MM(\d+)\*[1248]", term):
            states.add("ZMM" + index[1])
        elif not re.fullmatch(r"(?:QWORD )?(?:0X[0-9A-F]+|\d+)", term):
            raise ValueError(f"unmapped NASM address term {term!r}")
    return states


def operands(bits: int, form: str, assembly: str, data: bytes, variant: str = "") -> Operands:
    if variant not in {"", "reg", "mem", "bcst", "mask", "zero", "sae", "rn", "rd", "ru", "rz"}:
        raise ValueError(f"unknown Intel form variation {variant!r}")
    if assembly.startswith("db "):
        encoded = bytes(int(token, 0) for token in assembly[3:].split(","))
        assembly = _DB[encoded.hex()]
    source = re.sub(r"\{[^}]+\}", "", assembly.upper()).strip()
    words = source.split()
    while words[0] in {"O16", "O64", "XACQUIRE", "XRELEASE", "LOCK"}:
        words.pop(0)
    name = words.pop(0)
    args = [arg.strip() for arg in " ".join(words).split(",")] if words else []
    if variant in {"reg", "mem", "bcst"} or variant == "zero" and args[0].endswith("[@]"):
        labels = form.split(None, 1)[1].split(",")
        index, = (i for i, label in enumerate(labels) if "/m" in label)
        if variant in {"reg", "zero"}:
            assert "[@" in args[index], (form, assembly)
            args[index] = _register_three(labels[index])
        else:
            assert "[" not in args[index], (form, assembly)
            args[index] = "[@]"
    address = set()
    for i, arg in enumerate(args):
        if "[" in arg:
            address |= _address(bits, arg)
            args[i] = "MEM"
        else:
            args[i] = arg.split()[-1]
    # The register exchange of the accumulator with itself is the NOP
    # opcode (SDM XCHG entry). This includes 66H and REX.W aliases.
    if name == "XCHG" and data in (b"\x90", b"\x66\x90", b"\x48\x90"):
        name, args = "NOP", []
    opcode = data.removeprefix(b"\x67")
    evex = opcode[0] == 0x62 and name != "BOUND"
    return Operands(
        bits, name, form, tuple(args), frozenset(address), opcode[3] & 7 if evex else 0,
        evex, evex and bool(opcode[3] & 0x80), " FAR " in source or ":" in source,
        variant in {"sae", "rn", "rd", "ru", "rz"} or "SAE}" in assembly.upper(),
    )
