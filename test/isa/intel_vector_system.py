"""Independent Intel GFNI, Xeon Phi, system and reserved-field cases."""

from __future__ import annotations

from collections.abc import Iterator

from ir import InstructionType as Kind
from test.isa.intel_encodings import pins, rows_for
from test.isa.intel_extensions import state_names
from test.isa.intel_operands import native, tracked
from test.isa.manual_cases import Expectation


PHI = {
    "V4FMADDPS": "9a", "V4FNMADDPS": "aa", "V4FMADDSS": "9b", "V4FNMADDSS": "ab",
    "VP4DPWSSD": "52", "VP4DPWSSDS": "53",
}
ALU = Kind.ARITHMETIC


def system_cases(bits: int) -> Iterator[tuple[str, Expectation]]:
    opaque = state_names(set(tracked(bits)))
    yield "WRMSRNS", Expectation(
        bytes.fromhex("0f01c6"), ALU, "+", "fixed", opaque, opaque,
        "SDM WRMSRNS has the same MSR selection and TLB invalidation as WRMSR",
    )
    for name, opcode in (("WBNOINVD", "f30f09"), ("XSUSLDTRK", "f20f01e8"), ("XRESLDTRK", "f20f01e9")):
        yield name, Expectation(bytes.fromhex(opcode), ALU, "+", "=", "-", "-")
    if bits == 64:
        yield "CLUI", Expectation(bytes.fromhex("f30f01ee"), ALU, "+", "=", "-", "-")
    # The descriptor read and the opaque translation effects both alias RAM.
    memory = ",".join(sorted([*tracked(bits), "ram"]))
    reg, modrm = ("EAX,[bp+4]", "46") if bits == 32 else ("RAX,[ebp+4]", "45")
    yield "INVPCID " + reg, Expectation(bytes.fromhex("67660f3882" + modrm + "04"), ALU, "+", "=", memory, opaque)


def vector_cases(bits: int) -> Iterator[tuple[str, Expectation]]:
    base = native(bits, "BX")
    # ModR/M.reg = 1, r/m = 3 (or 5 with a signed disp32 of +64).
    for name, opcode, reg in (
        ("GF2P8MULB", "660f38cf", "xmm"), ("VGF2P8MULB", "c4e269cf", "xmm"),
        ("VGF2P8MULB", "c4e26dcf", "ymm"),
        ("VGF2P8MULB", "62f26d08cf", "xmm"), ("VGF2P8MULB", "62f26d28cf", "ymm"),
        ("VGF2P8MULB", "62f26d48cf", "zmm"),
        *((n, "62f25f" + ("08" if n.endswith("SS") else "48") + op,
           "xmm" if n.endswith("SS") else "zmm") for n, op in PHI.items()),
    ):
        reads, writes = set(), {"ZMM1"}
        second = ""
        if name in PHI:
            reads.update({"ZMM1", "ZMM4", "ZMM5", "ZMM6", "ZMM7"})
            second = reg + "4,"
            if name.startswith("V4"):
                reads.add("MXCSR")
                writes.add("MXCSR")
        elif name == "GF2P8MULB":
            reads.add("ZMM1")
        else:
            reads.add("ZMM2")
            second = reg + "2,"
        evex = opcode.startswith("62")
        masks = (("", 0), ("{k2}", 2), ("{k2}{z}", 0x82)) if evex else (("", 0),)
        for mask, field in masks:
            head = bytearray.fromhex(opcode)
            if mask:
                head[3] |= field
            asm = f"{name} {reg}1{mask},{second}"
            if evex and name == "VGF2P8MULB":
                asm = "{evex} " + asm
            sources = reads | ({"K2"} if mask else set())
            if mask == "{k2}":
                sources.add("ZMM1")
            if name not in PHI:
                yield asm + reg + "3", Expectation(bytes(head) + b"\xcb", ALU, "+", "=",
                                                    state_names(sources | {"ZMM3"}), "ZMM1")
            yield asm + f"[{base}]", Expectation(bytes(head) + b"\x0b", ALU, "+", "=",
                                                  state_names(sources | {base, "ram"}), state_names(writes))
            if bits == 64 and not mask:
                data = bytes(head) + bytes.fromhex("0d40000000")
                yield asm + f"[rel $+{64 + len(data)}]", Expectation(
                    data, ALU, "+", head.hex() + "0d20000000", state_names(sources | {"ram"}), state_names(writes),
                )


def invalid_fields(bits: int) -> Iterator[bytes]:
    if bits == 32:
        yield bytes.fromhex("f30f01ee")  # CLUI is long-mode only.
        for ll in (0, 0x20, 0x40):
            yield bytes((0x62, 0xf2, 0x6d, ll, 0xcf, 0xcb))  # EVEX.V' must encode one.
    for raw in ("660f01c6", "66660f01c6", "f00f01c6", "f0f30f09", "f0f20f01e8", "67660f3882c0",
                "62f26d58cfcb", "62f26d58cf0b", "62f26d68cfcb", "62f2ed48cfcb", "c4e2e9cfcb"):
        yield bytes.fromhex(raw)
    for name, op in PHI.items():
        ll = 8 if name.endswith("SS") else 0x48
        if bits == 32:
            yield bytes((0x62, 0xf2, 0x5f, ll ^ 8, int(op, 16), 3))
        for p1, p2, modrm in ((0xdf, ll, 3), (0x5f, ll | 16, 3), (0x5f, ll, 0xc3), (0x5f, ll | 128, 3)):
            yield bytes((0x62, 0xf2, p1, p2, int(op, 16), modrm))
        if ll == 0x48:
            for other in (8, 0x28, 0x68):
                yield bytes((0x62, 0xf2, 0x5f, other, int(op, 16), 3))


def reserved_vex(bits: int) -> Iterator[bytes]:
    """SDM vol. 2A §2.3.5.6. Mutate only unused vvvv, including store directions."""
    encodings = pins(bits)
    rows = [r for r in rows_for(bits) if r.opcode.startswith("VEX.")
            and r.opcode.split(".")[1] not in {"NDS", "NDD", "DDS"}
            # The transcription omits NDS for VPERMPS and some three-mask forms.
            and not r.form.startswith("VPERMPS ") and not (r.form.startswith("K") and "k3" in r.form)]
    assert len(rows) == (216 if bits == 32 else 226)
    for row in rows:
        raw = encodings[row.key]
        # C5 with bit 6 clear starts LDS in IA-32. Exercise C4 independently.
        forms = [raw]
        if raw[0] == 0xc5:
            forms.append(bytes((0xc4, 0x61 | (raw[1] & 128), raw[1] & 127)) + raw[2:])
        for data in forms:
            offset = 1 if data[0] == 0xc5 else 2
            assert data[offset] & 0x78 == 0x78
            for bit in (8, 16, 32, 64):
                if bits == 32 and bit == 64 and offset == 1:
                    continue
                yield data[:offset] + bytes([data[offset] ^ bit]) + data[offset + 1:]
