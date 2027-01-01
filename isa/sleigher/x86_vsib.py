"""Validate x86 vector-indexed memory operands and recover gather state.

Intel SDM vol. 2A §§2.3.12, 2.6 and vol. 2C VGATHER*, VPGATHER*,
VSCATTER* and VPSCATTER*. The stock EVEX constructors use an ordinary
SIB index, losing both the vector register and the V' extension. The
VEX gather templates omit the memory access altogether.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VSIB:
    destination: str
    mask: str
    address: tuple[str, ...]
    evex: bool


def decode_vsib(raw: bytes, ia32: bool) -> VSIB | None:
    data = raw.lstrip(b"\x26\x2e\x36\x3e\x64\x65\x67")
    prefixes = raw[:len(raw) - len(data)]
    if not data or data[0] not in (0xc4, 0x62) or ia32 and 0x67 in prefixes:
        return None
    evex = data[0] == 0x62
    opcode = 4 if evex else 3
    if len(data) < opcode + 3:
        return None
    modrm, sib = data[opcode + 1:opcode + 3]
    if modrm & 7 != 4 or modrm >= 0xc0:
        return None

    # VEX/EVEX extension bits are inverted. Index 4 is a real vector
    # register. The no-base encoding is independent of the B bit.
    extension = data[1] ^ 0xff
    dest = (modrm >> 3) & 7
    index = (sib >> 3) & 7
    base = sib & 7
    if not ia32:
        dest |= (extension & 0x80) >> 4
        index |= (extension & 0x40) >> 3
        base |= (extension & 0x20) >> 2
    vvvv = (~data[2] >> 3) & 15
    if evex:
        mask = data[3] & 7
        if not mask or vvvv or data[3] & 0x90 or data[3] & 0x60 == 0x60:
            return None
        # SDM Tables 2-31, 2-32 and 2-39. In IA-32 the extra R', B and
        # V' bits are ignored, including when checking register overlap.
        if not ia32:
            dest |= extension & 0x10
            index |= (~data[3] & 8) << 1
        if data[opcode] in (0x90, 0x91, 0x92, 0x93) and dest == index:
            return None
        mask_name = f"K{mask}"
    else:
        if ia32:
            vvvv &= 7
        if len({index, dest, vvvv}) != 3:
            return None
        mask_name = f"ZMM{vvvv}"

    address = [f"ZMM{index}"]
    if modrm >> 6 or sib & 7 != 5:
        if base < 8:
            low = ("AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI")[base]
            address.append(("E" if ia32 else "R") + low)
        else:
            address.append(f"R{base}")
    for segment, name in ((0x64, "FS"), (0x65, "GS")):
        if segment in prefixes:
            address.extend((name, f"{name}_OFFSET"))
    return VSIB(f"ZMM{dest}", mask_name, tuple(address), evex)
