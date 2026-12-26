"""SLEIGH decoders for 32-bit and 64-bit x86."""

from __future__ import annotations

from pathlib import Path

from ir import Instruction
from isa.sleigher.sleigher import Sleigher
from isa.sleigher.sla import ResolvedConstructor, SlaSpec, _canonical_register_parent

DEFAULT_SPEC_PATH = (
    Path(__file__).resolve().parent.parent / "x86_64" / "ghidra" / "x86-64.sla"
)


class X86Spec(SlaSpec):
    """Control transfers common to both x86 modes."""

    conditional_transfer_mnemonics = frozenset({"XBEGIN"})


class X86Sleigher(Sleigher):
    """Decode x86-64 instructions from the pinned Ghidra SLA specification."""

    spec_type = X86Spec
    context_defaults = {
        "longMode": 1,
        "addrsize": 2,
        "opsize": 1,
        "rexprefix": 0,
    }

    def __init__(self, spec_path: str | Path | None = None) -> None:
        super().__init__(spec_path or DEFAULT_SPEC_PATH)

    def is_eip_relative_lea(self, data: bytes) -> bool:
        # The pinned addr32 LEA constructor describes mod=00 r/m=101 as
        # an absolute imm32. In long mode it uses the next EIP instead.
        if len(data) < 7 or data[-6] != 0x8D or data[-5] & 0xC7 != 5 or 0x67 not in data[:-6]:
            return False
        resolved = self.spec.resolve(data, self.context)
        return resolved is not None and self.spec.mnemonic(resolved).upper() == "LEA"

    def reassemble(self, instruction: Instruction, new_address: int) -> Instruction | None:
        if new_address != instruction.address and self.is_eip_relative_lea(instruction.original_data):
            return None
        return super().reassemble(instruction, new_address)


class X86_32Spec(X86Spec):
    """IA-32 register aliasing, calling convention, and EIP arithmetic."""

    _callee_saved_registers = frozenset({"EBX", "EBP", "ESI", "EDI"})
    # Stack arguments are covered by memory. Include register arguments used
    # by regparm, fastcall, and scalar/vector extensions to the ABI.
    _call_argument_registers = frozenset({"EAX", "ECX", "EDX", "ESP", *(f"ZMM{i}" for i in range(8))})
    _gpr_parents = dict(zip(
        ("RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RSP", "RBP", "RIP"),
        ("EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "ESP", "EBP", "EIP"),
        strict=True,
    ))

    @staticmethod
    def _register_parent(name: str) -> str | None:
        parent = _canonical_register_parent(name)
        return X86_32Spec._gpr_parents.get(parent, parent)

    @staticmethod
    def next_address(address: int, length: int) -> int:
        return (address + length) & 0xFFFFFFFF

    @staticmethod
    def _relative_mask(data: bytes, size: int) -> int:
        if data[-size - 2:-size] == b"\xc7\xf8":
            # XBEGIN sign-extends rel16 to 32 bits without truncating EIP.
            return 0xFFFFFFFF
        for byte in data:
            if byte == 0x66:
                return 0xFFFF
            if byte not in (0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67, 0xF0, 0xF2, 0xF3):
                break
        return 0xFFFF if size == 2 else 0xFFFFFFFF

    def normalize_relative_target(
        self, resolved: ResolvedConstructor, data: bytes, target: int, size: int,
    ) -> int:
        return target & self._relative_mask(data[:resolved.length], size)

    def relative_displacement(
        self, resolved: ResolvedConstructor, data: bytes, target: int, address: int, size: int,
    ) -> int:
        mask = self._relative_mask(data[:resolved.length], size)
        if not 0 <= target <= mask or not 0 <= address <= 0xFFFFFFFF:
            raise ValueError(f"target {target:#x} or source {address:#x} is outside the x86-32 branch address range")
        displacement = (target - self.next_address(address, resolved.length)) & mask
        sign = (mask + 1) >> 1
        return displacement - (mask + 1) if displacement >= sign else displacement


class X86_32Sleigher(Sleigher):
    """Decode protected-mode instructions from Ghidra's x86 (LE, 32-bit) spec."""

    context_defaults = {"addrsize": 1, "opsize": 1}
    spec_type = X86_32Spec

    def __init__(self) -> None:
        super().__init__(DEFAULT_SPEC_PATH.with_name("x86.sla"))
