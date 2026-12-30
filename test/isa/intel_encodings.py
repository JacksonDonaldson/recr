"""Assemble the Intel SDM inventory and its ModR/M and EVEX alternatives.

Only byte encodings belong in intel.bytes. Regenerate from the independent
NASM source in intel.txt with python -m test.isa.intel_encodings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Row:
    number: int
    mode: str
    form: str
    opcode: str
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.number}/{self.form.split()[0]}"


def _row(line: str) -> Row:
    label, opcode, assembly = line.split(" | ")
    number, mode, form = label.split(maxsplit=2)
    return Row(int(number), mode, form, opcode, assembly)


DIRECTORY = Path(__file__).with_name("manual")
INDEX = [_row(line) for line in (DIRECTORY / "intel.txt").read_text().splitlines()
         if line and not line.startswith("#")]
TARGETS = {32: "x86", 64: "x86_64"}


def rows_for(bits: int) -> list[Row]:
    return [row for row in INDEX if row.mode in ("both", str(bits))]


def modrm_offset(data: bytes, bits: int) -> int:
    # Only called on the indexed r/m cases, all with a ModRM byte.
    i = 0
    while data[i] in (0x66, 0x67, 0x9b, 0xf0, 0xf2, 0xf3) or bits == 64 and 0x40 <= data[i] <= 0x4f:
        i += 1
    if data[i] in (0x62, 0xc4, 0xc5) and (bits == 64 or data[i + 1] >= 0xc0):
        return i + {0x62: 5, 0xc4: 4, 0xc5: 3}[data[i]]
    if data[i] == 0x0f:
        return i + (3 if data[i + 1] in (0x38, 0x3a) else 2)
    return i + 1


def _alternatives(bits: int, row: Row, data: bytes) -> dict[str, bytes]:
    if "/m" not in row.form:
        return {}
    # SDM vol. 2A, addressing forms. Use register 3 or [EBX]/[RBX],
    # preserving reg/opcode, immediate, and the exact opcode direction.
    i = modrm_offset(data, bits)
    variant = bytearray(data)
    if data[i] < 0xc0:
        assert data[i] & 0xc7 == 3, row
        variant[i] |= 0xc0
        return {"reg": bytes(variant)}
    variant[i] = (data[i] & 0x38) | 3
    forms = {"mem": bytes(variant)}
    if "bcst" in row.form:
        assert data[0] == 0x62 and not data[3] & 0x10, row
        variant[3] |= 0x10
        forms["bcst"] = bytes(variant)
    return forms


def _decorators(row: Row, data: bytes, operands: dict[str, bytes]) -> dict[str, bytes]:
    if data[0] != 0x62 or not row.opcode.startswith("EVEX"):
        return {}

    def p2(raw: bytes, value: int) -> bytes:
        return raw[:3] + bytes([value]) + raw[4:]

    forms = {}
    if "{k" in row.form and data[3] & 7 == 0:
        forms["mask"] = p2(data, data[3] | 1)
    if "{z}" in row.form:
        # Zeroing requires a register destination, including store-direction
        # encodings whose first operand can also be a register.
        raw = operands["reg"] if "/m" in row.form.split(",")[0] and data[5] < 0xc0 else data
        forms["zero"] = p2(raw, raw[3] | 0x81)
    if "{sae}" in row.form or "{er}" in row.form:
        # With a register source, EVEX.b selects SAE or embedded rounding.
        # In the latter case L'L encodes RC in place of vector length.
        modes = ("sae",) if "{sae}" in row.form else ("rn", "rd", "ru", "rz")
        for rc, mode in enumerate(modes):
            forms[mode] = p2(data, (data[3] & 0x9f) | 0x10 | (rc << 5))
    return forms


def assemble(bits: int, tmp_path: Path) -> dict[str, bytes]:
    rows = rows_for(bits)
    result = {}
    # One length byte and up to 15 instruction bytes per slot. Relative
    # operands use NASM's $ so each case is independent of its slot number.
    source, output = tmp_path / "intel.asm", tmp_path / "intel.bin"
    program = [f"bits {bits}"]
    for row in rows:
        line = row.assembly.replace("@", "ebx" if bits == 32 else "rbx")
        if bits == 64 and "moffs" in row.form:
            line = line.replace("[0x", "[qword 0x")
        program.extend((f"db end{row.number} - $ - 1", line, f"end{row.number}:", "align 16, db 0"))
    source.write_text("\n".join(program) + "\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    data = output.read_bytes()
    assert len(data) == 16 * len(rows)
    for i, row in enumerate(rows):
        slot = data[16 * i:16 * i + 16]
        raw = slot[1:1 + slot[0]]
        result[row.key] = raw
        variants = _alternatives(bits, row, raw)
        variants.update(_decorators(row, raw, variants))
        for name, variant in variants.items():
            result[row.key + "/" + name] = variant
    return result


def pins(bits: int) -> dict[str, bytes]:
    encodings = {}
    for line in (DIRECTORY / "intel.bytes").read_text().splitlines():
        if line.startswith("#"):
            continue
        key, ia32, long_mode = line.split()
        value = ia32 if bits == 32 or long_mode == "=" else long_mode
        if value != "-":
            assert key not in encodings, key
            encodings[key] = bytes.fromhex(value)
    return encodings


def main() -> None:
    with TemporaryDirectory() as directory:
        ia32 = assemble(32, Path(directory))
        long_mode = assemble(64, Path(directory))
    print("# intel.txt row/form, IA-32, Intel 64. = repeats IA-32, - is unavailable.")
    for key in sorted(ia32.keys() | long_mode.keys(), key=lambda k: (int(k.split("/")[0]), k)):
        first, second = ia32.get(key), long_mode.get(key)
        print(key, first.hex() if first else "-", "=" if second == first else second.hex() if second else "-")


if __name__ == "__main__":
    main()
