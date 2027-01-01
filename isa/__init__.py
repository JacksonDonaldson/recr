"""ISA implementations and factory."""

from __future__ import annotations

from isa.aarch64 import AArch64ISA
from isa.armv7a import ARMv7AISA
from isa.cortex_m3.isa import ArmISA, ARMv7AThumbISA, CortexM3ISA, CortexM4ISA, CortexM7ISA, CortexM33ISA
from isa.isa import DecodedFlow, ISA
from isa.mips import MIPS32ISA, MIPS32LEISA, MIPS64ISA, MIPS64LEISA
from isa.powerpc import PPC32ISA, PPC64ISA, PPC64LEISA
from isa.riscv import RISCV32ISA, RISCV64ISA
from isa.x86_32 import X86_32ISA
from isa.x86_64 import X86_64ISA

ISA_REGISTRY = {
    "aarch64": AArch64ISA,
    "cortex_m3": CortexM3ISA,
    "cortex_m4": CortexM4ISA,
    "cortex_m7": CortexM7ISA,
    "cortex_m33": CortexM33ISA,
    "armv7a": ARMv7AISA,
    "armv7a_thumb": ARMv7AThumbISA,
    "mips32": MIPS32ISA,
    "mips32le": MIPS32LEISA,
    "mips64": MIPS64ISA,
    "mips64le": MIPS64LEISA,
    "ppc32": PPC32ISA,
    "ppc64": PPC64ISA,
    "ppc64le": PPC64LEISA,
    "x86": X86_32ISA,
    "x86_64": X86_64ISA,
    "riscv32": RISCV32ISA,
    "riscv64": RISCV64ISA,
}

__all__ = [
    "ArmISA", "ARMv7AISA", "ARMv7AThumbISA", "CortexM4ISA", "CortexM7ISA", "CortexM33ISA",
    "AArch64ISA", "CortexM3ISA", "DecodedFlow", "ISA", "ISA_REGISTRY", "RISCV32ISA", "RISCV64ISA",
    "MIPS32ISA", "MIPS32LEISA", "MIPS64ISA", "MIPS64LEISA",
    "PPC32ISA", "PPC64ISA", "PPC64LEISA", "X86_32ISA", "X86_64ISA", "create_isa",
]


def create_isa(name: str, *, march: str | None = None, fr: int | None = None) -> ISA:
    """Instantiate the ISA implementation registered for ``name``."""
    try:
        isa_class = ISA_REGISTRY[name]
    except KeyError as exc:
        supported = ", ".join(sorted(ISA_REGISTRY))
        raise ValueError(f"unsupported ISA {name!r}; supported: {supported}") from exc
    if issubclass(isa_class, MIPS32ISA):
        return isa_class(march=march, fr=fr)
    if isa_class in (RISCV32ISA, RISCV64ISA):
        return isa_class(march=march)
    return isa_class()
