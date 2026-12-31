"""Verify Intel extension forms, XBEGIN, operand constraints and fixups."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from ir import Address, InstructionType as Kind, StateSpaceKind
from isa import create_isa
from test.isa.intel_encodings import TARGETS
from test.isa.intel_extensions import (
    CONFIG, DOT_PRODUCTS, RELATIVE, extensions, invalid_forms, invalid_vmx_forms, relative_forms, state_names,
    tdx_forms, vmx_forms,
)
from test.isa.intel_operands import native
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements, check_prefixes


@pytest.mark.parametrize("bits", TARGETS)
def test_extension_assemblies(bits: int, tmp_path: Path) -> None:
    rows = list(extensions(bits))
    cases = rows + (list(relative_forms()) if bits == 64 else [])
    assert len({label.split()[0] for label, _ in cases}) == (12 if bits == 32 else 29)
    check_placements((case for _, case in cases), (11, 0, 1) if bits == 32 else (29, 8, 1))
    lines = [f"BITS {bits}"]
    expected = bytearray()
    for line, case in rows:
        lines.append(line)
        expected.extend(case.data)
    if bits == 64:
        for (label, *_), (line, case) in zip(RELATIVE, relative_forms(), strict=True):
            lines.extend((line, label.format(delta=0x40 + len(case.data) - case.move)))
            expected.extend(case.data + bytes.fromhex(case.relocation))
    source, output = tmp_path / "extensions.asm", tmp_path / "extensions.bin"
    source.write_text("\n".join(lines) + "\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    assert output.read_bytes() == expected


@pytest.mark.parametrize("bits", TARGETS)
def test_vmx_assemblies(bits: int, tmp_path: Path) -> None:
    cases = list(vmx_forms(bits))
    assert {label.split()[0] for label, _ in cases} == set(
        "GETSEC INVEPT INVVPID VMCALL VMCLEAR VMFUNC VMLAUNCH VMPTRLD VMPTRST VMREAD "
        "VMRESUME VMWRITE VMXOFF VMXON".split()
    )
    check_placements((case for _, case in cases), (11, 0 if bits == 32 else 8, 5))
    lines, expected = [f"BITS {bits}"], bytearray()
    for label, case in cases:
        lines.append(label)
        expected.extend(case.data)
        if "[rel" in label:
            lines.append(label.replace(f"$+{64 + len(case.data)}", f"$+{64 + len(case.data) - case.move}"))
            expected.extend(bytes.fromhex(case.relocation))
    source, binary = tmp_path / "vmx.asm", tmp_path / "vmx.bin"
    source.write_text("\n".join(lines) + "\n")
    subprocess.run(["nasm", "-Werror", "-f", "bin", source, "-o", binary], check=True)
    assert binary.read_bytes() == expected


@pytest.mark.parametrize("bits", TARGETS)
def test_tdx_assemblies(bits: int, tmp_path: Path) -> None:
    # NASM 3.02 treats these bare mnemonics as labels. Use GNU as.
    forms = list(tdx_forms(bits))
    assert len({name for name, _ in forms}) == (1 if bits == 32 else 4)
    check_placements((case for _, case in forms), (0, 0, 1) if bits == 32 else (1, 0, 3))
    source = "\n".join(name for name, _ in forms) + "\n"
    obj, raw = tmp_path / "tdx.o", tmp_path / "tdx.bin"
    subprocess.run(["as", f"--{bits}", "-o", obj], input=source, text=True, check=True)
    subprocess.run(["objcopy", "-O", "binary", "-j", ".text", obj, raw], check=True)
    assert raw.read_bytes() == b"".join(case.data for _, case in forms)


@pytest.mark.parametrize("bits,label,case", [
    *((bits, label, case) for bits in TARGETS for label, case in extensions(bits)),
    *((bits, label, case) for bits in TARGETS for label, case in vmx_forms(bits)),
    *((bits, label, case) for bits in TARGETS for label, case in tdx_forms(bits)),
    *((64, label, case) for label, case in relative_forms()),
])
def test_extension_forms(bits: int, label: str, case: Expectation) -> None:
    isa = create_isa(TARGETS[bits])
    check_prefixes(isa, label, case.data)
    check_encoding(isa, label, case.data, case)
    item = isa.disassemble(Image(case.data, BASE), BASE)
    assert isa._mnemonic(item) == label.split()[0]
    for candidate in (item, replace(item, depends_on=[], modifies=[])):
        assert not isa.can_reorder_across(candidate)
        assert not isa.is_outlinable(candidate)
        assert not isa.is_call_outlinable(candidate)
    name = label.split()[0]
    if name == "VMFUNC":
        assert [s.size for s in item.depends_on if s.kind is StateSpaceKind.MEMORY] == [8]
    if "[" in label and name in {"INVEPT", "INVVPID", "VMREAD", "VMWRITE", "VMCLEAR", "VMXON", "VMPTRLD", "VMPTRST"}:
        width = {"VMREAD": bits // 8, "VMWRITE": bits // 8, "INVEPT": 16, "INVVPID": 16}.get(name, 8)
        access = item.modifies if name in {"VMREAD", "VMPTRST"} else item.depends_on
        assert [s.size for s in access if s.kind is StateSpaceKind.MEMORY and s.size > 1] == [width]
    if label.startswith(("LDTILECFG", "STTILECFG", "MOVDIRI", "WRSS", "WRUSS")):
        width = 64 if "TILECFG" in label else 4 if label.endswith(("EAX", "ECX", "R8D")) else 8
        assert [s.size for s in item.depends_on + item.modifies if s.kind is StateSpaceKind.MEMORY] == [width]
    if label.startswith("INCSSP"):
        width = 4 if label.startswith("INCSSPD") else 8
        assert [s.size for s in item.depends_on if s.kind is StateSpaceKind.MEMORY] == [width]
    if label.startswith(("RSTORSSP", "SAVEPREVSSP", "SETSSBSY", "CLRSSBSY")):
        save = label == "SAVEPREVSSP"
        assert sorted(s.size for s in item.depends_on if s.kind is StateSpaceKind.MEMORY) == (
            [4, 8] if save and bits == 32 else [8]
        )
        assert sorted(s.size for s in item.modifies if s.kind is StateSpaceKind.MEMORY) == ([4, 8] if save else [8])


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("opcode,modrm", [("01", 0x2c), ("ae", 0x34)])
def test_shadow_token_address(bits: int, opcode: str, modrm: int) -> None:
    # A segment override and a scaled index both contribute to the
    # token address. CLRSSBSY clears SSP without consuming its old value.
    isa = create_isa(TARGETS[bits])
    head = bytes.fromhex("f30f" + opcode)
    raw = b"\x64" + head + bytes((modrm, 0x9f))
    reads = {"CR4", "FS", "FS_OFFSET", native(bits, "DI"), native(bits, "BX"), "ram"}
    if opcode == "01":
        reads.add("SSP")
    check_encoding(isa, raw.hex(), raw, Expectation(
        raw, Kind.ARITHMETIC, "+", "=", state_names(reads), "SSP,flags,ram",
    ))
    stack = head + bytes((modrm | 0x40, 0x24, 0xf8))
    item = isa.disassemble(Image(stack, BASE), BASE)
    assert isa._stack_access(item).ranges is None


@pytest.mark.parametrize("bits", TARGETS)
def test_direct_store_and_shadow_registers(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    registers = [native(bits, stem) for stem in ("AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI")]
    if bits == 64:
        registers.extend(f"R{i}" for i in range(8, 16))
    for n, register in enumerate(registers):
        for width in range(4, bits // 8 + 1, 4):
            w = 8 if width == 8 else 0
            for load in (True, False):
                # RDSSP extends r/m with B, MOVDIRI extends reg with R.
                rex = w | ((1 if load else 4) if n >= 8 else 0)
                prefix = bytes((0x40 + rex,)) if rex else b""
                if load:
                    raw = b"\xf3" + prefix + bytes((15, 30, 0xc8 | (n & 7)))
                    reads, writes = {"CR4", register, "SSP"}, {register}
                    name = "RDSSPD" if width == 4 else "RDSSPQ"
                else:
                    raw = prefix + bytes((15, 56, 249, 3 | ((n & 7) << 3)))
                    reads, writes = {register, native(bits, "BX")}, {"ram"}
                    name = "MOVDIRI"
                item = isa.disassemble(Image(raw, BASE), BASE)
                assert isa._mnemonic(item) == name, raw.hex()
                case = Expectation(raw, Kind.ARITHMETIC, "+", "=", state_names(reads), state_names(writes))
                check_encoding(isa, raw.hex(), raw, case)
                assert not isa.can_reorder_across(item)
                if not load:
                    assert item.modifies[0].size == width


@pytest.mark.parametrize("bits", TARGETS)
def test_invalid_extension_operands(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    for raw in invalid_forms(bits):
        image = Image(raw + b"\x90" * 15, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None], raw.hex()
        for decode in (isa.decode_flows, isa.disassemble):
            with pytest.raises(ValueError):
                decode(image, BASE)


@pytest.mark.parametrize("bits", TARGETS)
def test_invalid_vmx_operands(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    rejected = []
    for raw in invalid_vmx_forms(bits):
        image = Image(raw + bytes(15), BASE)
        for decode in (isa.decode_flows, isa.disassemble):
            try:
                decode(image, BASE)
            except ValueError:
                continue
            rejected.append((raw.hex(), decode.__name__))
    assert not rejected


@pytest.mark.parametrize("bits", TARGETS)
def test_vmx_neighbours(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    for raw, mnemonic in [
        ("0fc7f0", "RDRAND"), ("0fc7f8", "RDSEED"), ("f30fc7f8", "RDPID"),
        ("660f78c10800", "EXTRQ"), ("f20f78c10800", "INSERTQ"),
        ("660f79c1", "EXTRQ"), ("f20f79c1", "INSERTQ"),
    ]:
        data = bytes.fromhex(raw)
        item = isa.disassemble(Image(data, BASE), BASE)
        assert item.original_data == data and isa._mnemonic(item) == mnemonic
    # These bytes in a MOV immediate do not switch page tables.
    data = bytes.fromhex("b8900f01d4")
    check_encoding(isa, "MOV", data, Expectation(data, Kind.ARITHMETIC, "+", "=", "-", native(bits, "AX")))
    assert isa.is_outlinable(isa.disassemble(Image(data, BASE), BASE))


@pytest.mark.parametrize("bits", TARGETS)
def test_vmx_return_slot(bits: int) -> None:
    """VMfail can leave a VMREAD destination intact. VMPTRST writes even without a current VMCS."""
    isa = create_isa(TARGETS[bits])
    for opcode, width, definite in (("0f784424", bits // 8, False), ("0fc77c24", 8, True)):
        raw = bytes.fromhex(opcode) + bytes([256 - width])
        item = isa.disassemble(Image(raw, BASE), BASE)
        access = isa._stack_access(item)
        assert access.ranges == [(native(bits, "SP"), -width, width)]
        assert not access.reads and access.writes is definite


@pytest.mark.parametrize("bits", TARGETS)
def test_vmx_register_operands(bits: int) -> None:
    """VMREAD and VMWRITE use the native register size, including without REX.W."""
    isa = create_isa(TARGETS[bits])
    regs = [native(bits, stem) for stem in "AX CX DX BX SP BP SI DI".split()]
    if bits == 64:
        regs.extend(f"R{i}" for i in range(8, 16))
    for reg, field in enumerate(regs):
        for rm, value in enumerate(regs):
            rex = ((reg >> 3) << 2) | (rm >> 3)
            prefix = bytes([0x40 | rex]) if rex else b""
            for op, reads, writes in ((0x78, {field}, {value, "flags"}), (0x79, {field, value}, {"flags"})):
                raw = prefix + bytes([15, op, 0xc0 | ((reg & 7) << 3) | (rm & 7)])
                check_encoding(isa, raw.hex(), raw, Expectation(
                    raw, Kind.ARITHMETIC, "+", "=", state_names(reads), state_names(writes),
                ))


@pytest.mark.parametrize("bits", TARGETS)
def test_neighbouring_selectors(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    for raw, mnemonic in [
        ("8cc8", "MOV"), ("8ed8", "MOV"), ("8e18", "MOV"),
        ("0fc708", "CMPXCHG8B"), ("0f1ec8", "NOP"), ("f30f1efb", "ENDBR32"),
        ("660f38f6cb", "ADCX"), ("f30f38f6cb", "ADOX"),
    ]:
        data = bytes.fromhex(raw)
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa._mnemonic(item) == mnemonic
        assert item.length == len(data)


@pytest.mark.parametrize("name,operation", DOT_PRODUCTS.items())
def test_tile_register_triples(name: str, operation: str) -> None:
    """Table 1-67, AMX-E4 requires three distinct tile names."""
    isa = create_isa("x86_64")
    pp, opcode = bytes.fromhex(operation)
    for dest in range(8):
        for src1 in range(8):
            for src2 in range(8):
                raw = bytes((0xc4, 0xe2, (pp & 3) | ((15 - src2) << 3), opcode, 0xc0 | (dest << 3) | src1))
                image = Image(raw, BASE)
                if len({dest, src1, src2}) < 3:
                    for decode in (isa.disassemble, isa.decode_flows):
                        with pytest.raises(ValueError):
                            decode(image, BASE)
                    continue
                item = isa.disassemble(image, BASE)
                assert isa._mnemonic(item) == name, raw.hex()
                assert {s.name for s in item.modifies} == {CONFIG, f"TMM{dest}"}
                assert {s.name for s in item.depends_on} == {CONFIG, f"TMM{dest}", f"TMM{src1}", f"TMM{src2}"}


@pytest.mark.parametrize("raw,registers", [
    ("c4e27b4b3c24", {"RSP"}),          # absent index means a zero stride
    ("c4827b4b7ce578", {"R13", "R12"}), # VEX.X selects stride R12
    ("c4e27b4b3c8d78563412", {"RCX"}),   # no base
    ("6467c4e27b4b7c4810", {"FS", "FS_OFFSET", "RAX", "RCX"}),
])
def test_tile_sib_address(raw: str, registers: set[str]) -> None:
    data = bytes.fromhex(raw)
    isa = create_isa("x86_64")
    check_prefixes(isa, raw, data)
    check_encoding(isa, raw, data, Expectation(
        data, Kind.ARITHMETIC, "+", "=", state_names(registers | {CONFIG, "TMM7", "ram"}), "TILECFG,TMM7",
    ))


@pytest.mark.parametrize("pp", ["7a", "7b", "79"])
def test_tile_rows_are_not_contiguous_stack_slots(pp: str) -> None:
    # A stride based on RCX can be negative. Even without an index
    # the row width is dynamic, so a write cannot kill a return slot.
    isa = create_isa("x86_64")
    for sib in ("0c", "24"):
        raw = bytes.fromhex(f"c4e2{pp}4b4c{sib}10")
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert isa._stack_access(item).ranges is None
        assert isa._accesses_below_rsp(item, 0, None)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("write_user", [False, True])
def test_shadow_write_does_not_kill_ordinary_slot(bits: int, write_user: bool) -> None:
    # Shadow stack stores cannot prove an ordinary return slot dead.
    prefix = b"\x66" if write_user else b""
    if bits == 64:
        prefix += b"\x48"
    data = prefix + bytes((15, 56, 245 if write_user else 246, 0x44, 0x24, 256 - bits // 8))
    isa = create_isa(TARGETS[bits])
    item = isa.disassemble(Image(data, BASE), BASE)
    assert [s.size for s in item.modifies] == [bits // 8]
    assert isa._stack_access(item).ranges is None


@pytest.mark.parametrize("head", [
    *(entry[1] for entry in RELATIVE),
    *(case.data[:-4].hex() for label, case in vmx_forms(64) if "[rel" in label),
])
def test_relative_extension_limits(head: str) -> None:
    isa = create_isa("x86_64")
    pc = 1 << 33
    for override in (False, True):
        prefix = (b"\x67" if override else b"") + bytes.fromhex(head)
        raw = prefix + bytes(4)
        item = isa.disassemble(Image(raw, pc), pc)
        for distance in (-(1 << 31) - 1, -(1 << 31), (1 << 31) - 1, 1 << 31):
            destination = pc - distance
            valid = override or -(1 << 31) <= distance < 1 << 31
            assert isa.can_encode(item, destination) is valid
            if valid:
                assert isa.required_length(item, destination) == len(raw)
                moved = isa.relocate_instruction(item, destination)
                expected = prefix + (distance & 0xffffffff).to_bytes(4, "little")
                assert moved == isa.disassemble(Image(expected, destination), destination)
                assert moved.modifies == item.modifies and moved.depends_on == item.depends_on
            else:
                with pytest.raises(ValueError):
                    isa.required_length(item, destination)
                with pytest.raises(ValueError):
                    isa.relocate_instruction(item, destination)


@pytest.mark.parametrize("word", [False, True])
def test_ia32_xbegin_relocation(word: bool) -> None:
    # SDM XBEGIN. Rel16 sign-extends without truncating the target to IP.
    # Rel32 reaches the entire EIP space. Exercise both zero crossings.
    isa = create_isa("x86")
    prefix = bytes.fromhex("66c7f8" if word else "c7f8")
    size = 2 if word else 4
    width = 8 * size
    raw = prefix + bytes(size)
    pc = BASE + 1
    item = isa.disassemble(Image(raw, pc), pc)
    assert not isa.is_outlinable(item)
    assert not isa.can_reorder_across(item)
    target = pc + len(raw)
    for delta in (-0x80000000, -32769, -32768, 32767, 32768, 0x7fffffff):
        destination = (pc - delta) & 0xffffffff
        valid = not word or -32768 <= delta <= 32767
        assert isa.can_encode(item, destination) is valid
        if valid:
            assert isa.required_length(item, destination) == len(raw)
            moved = isa.relocate_instruction(item, destination)
            expected = prefix + (delta % (1 << width)).to_bytes(size, "little")
            assert moved == isa.disassemble(Image(expected, destination), destination)
            assert moved.flows_to == [Address.absolute(target), Address.absolute(destination + len(raw))]
            assert moved.type is Kind.BRANCH
            assert moved.modifies == item.modifies and moved.depends_on == item.depends_on
        else:
            with pytest.raises(ValueError):
                isa.required_length(item, destination)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, destination)
    # The same small displacement can cross EIP=0 in either direction.
    for origin, destination, encoded in ((0xfffffff0, 0x10, -32), (0x10, 0xfffffff0, 32)):
        item = isa.disassemble(Image(raw, origin), origin)
        assert isa.can_encode(item, destination)
        moved = isa.relocate_instruction(item, destination)
        assert moved.original_data == prefix + encoded.to_bytes(size, "little", signed=True)
        assert moved.flows_to[0] == Address.absolute(origin + len(raw))


@pytest.mark.parametrize("bits", TARGETS)
def test_prefixed_enclu_stays_fixed(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    raw = bytes.fromhex("670f01d7")
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert item.type is Kind.BRANCH
    assert item.flows_to == [Address.unknown_local(), Address.absolute(BASE + len(raw))]
    assert not isa.can_encode(item, BASE + 1)
    assert not isa.can_reorder_across(item)
    with pytest.raises(ValueError):
        isa.required_length(item, BASE + 1)
    with pytest.raises(ValueError):
        isa.relocate_instruction(item, BASE + 1)
