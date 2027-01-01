"""Intel SDM operand, relocation and ordering regressions for both x86 modes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from ir import Address, InstructionType as Kind, StateSpaceKind
from isa import create_isa
from isa.sleigher.x86_vsib import decode_vsib
from isa.x86_64 import X86_64ISA
from optimizers.outliner import can_swap_instruction
from test.isa.intel_encodings import TARGETS
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_prefixes


def test_ia32_vex3_source_uses_low_three_bits() -> None:
    """Intel SDM vol. 2A §2.3.5.6. C4 VEX ignores the high selector bit in IA-32."""
    for bits, high in ((32, "ZMM2"), (64, "ZMM10")):
        isa = create_isa(TARGETS[bits])
        for raw, source in (("c4e16858cb", "ZMM2"), ("c4e12858cb", high)):
            data = bytes.fromhex(raw)
            case = Expectation(data, Kind.ARITHMETIC, "+", "=", f"MXCSR,{source},ZMM3", "MXCSR,ZMM1")
            check_prefixes(isa, "VADDPS", data)
            check_encoding(isa, "VADDPS", data, case)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("opcode", ["4a", "4b", "4c"], ids=["VBLENDVPS", "VBLENDVPD", "VPBLENDVB"])
@pytest.mark.parametrize("width", [128, 256])
def test_vex_blend_mask(bits: int, opcode: str, width: int) -> None:
    """SDM vol. 2, /is4. The mask selector ignores imm8[7] only in IA-32."""
    isa = create_isa(TARGETS[bits])
    writer = isa.disassemble(Image(bytes.fromhex("c5f828e5"), BASE - 4), BASE - 4)  # VMOVAPS xmm4,xmm5
    for vvvv in (2, 10):
        source = "ZMM2" if bits == 32 else f"ZMM{vvvv}"
        head = f"c4e3{((15 - vvvv) << 3) | (5 if width == 256 else 1):02x}{opcode}"
        for imm in ("40", "cf"):
            mask = "ZMM4" if bits == 32 or imm == "40" else "ZMM12"
            for operand, rhs in (("cb", "ZMM3"), ("0d40000000", "ram")):
                data = bytes.fromhex(head + operand + imm)
                moved = head + "0d20000000" + imm if rhs == "ram" and bits == 64 else "="
                reads = ",".join(sorted((source, rhs, mask)))
                check_prefixes(isa, data.hex(), data)
                check_encoding(isa, data.hex(), data, Expectation(data, Kind.ARITHMETIC, "+", moved, reads, "ZMM1"))
                blend = isa.disassemble(Image(data, BASE), BASE)
                assert can_swap_instruction([writer], blend, isa) == (mask != "ZMM4")


@pytest.mark.parametrize("raw,label,reads,writes", [
    ("c4e228f2cb", "ANDN", "EBX,EDX", "ECX,flags"),
    ("c4e26998cb", "VFMADD132PS", "MXCSR,ZMM1,ZMM2,ZMM3", "MXCSR,ZMM1"),
    ("c4e22998cb", "VFMADD132PS", "MXCSR,ZMM1,ZMM2,ZMM3", "MXCSR,ZMM1"),
    ("c4e2a998cb", "VFMADD132PD", "MXCSR,ZMM1,ZMM2,ZMM3", "MXCSR,ZMM1"),
])
def test_ia32_vex3_register_selectors(raw: str, label: str, reads: str, writes: str) -> None:
    isa = create_isa("x86")
    data = bytes.fromhex(raw)
    assert isa._mnemonic(isa.disassemble(Image(data, BASE), BASE)) == label
    check_encoding(isa, label, data, Expectation(data, Kind.ARITHMETIC, "+", "=", reads, writes))


@pytest.mark.parametrize("opcode", ["92", "93"], ids=["dword-index", "qword-index"])
@pytest.mark.parametrize("selector,mask", [("61", "ZMM3"), ("21", "ZMM3"), ("29", None), ("31", None)])
def test_ia32_vex3_gather_mask(opcode: str, selector: str, mask: str | None) -> None:
    isa = create_isa("x86")
    data = bytes.fromhex(f"c4e2{selector}{opcode}0c10")
    fields = decode_vsib(data, ia32=True)
    if mask is None:
        assert fields is None
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(data, BASE), BASE)
        return
    assert fields is not None and fields.mask == mask
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.length == isa.decode_flows(Image(data, BASE), BASE).length == len(data)
    assert isa.can_encode(item, BASE + 32)
    assert isa.relocate_instruction(item, BASE + 32).original_data == data


def test_ia32_vex3_gather_qpd_high_mask_bit() -> None:
    isa = create_isa("x86")
    raw = bytes.fromhex("c4e2a9930cdb")
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert isa._mnemonic(item) == "VGATHERQPD"
    fields = decode_vsib(raw, ia32=True)
    assert fields is not None and fields.mask == "ZMM2"
    assert isa.can_encode(item, BASE + 32)
    assert isa.relocate_instruction(item, BASE + 32).original_data == raw


@pytest.mark.parametrize("prefix,mnemonic", [("f2", "ENQCMD"), ("f3", "ENQCMDS")])
@pytest.mark.parametrize("bits", TARGETS)
def test_enqueue_device_write(bits: int, prefix: str, mnemonic: str) -> None:
    """Intel SDM vol. 2A ENQCMD and ENQCMDS. A failed enqueue can write nothing."""
    isa = create_isa(TARGETS[bits])
    ax, bx = ("EAX", "EBX") if bits == 32 else ("RAX", "RBX")
    data = bytes.fromhex(prefix + "0f38f803")
    implicit = "IA32_PASID" if mnemonic == "ENQCMD" else "CS"
    reads = ",".join(sorted({ax, bx, "ram", implicit} | ({"ES"} if bits == 32 else set())))
    case = Expectation(data, Kind.ARITHMETIC, "+", "=", reads, "flags,ram")
    check_encoding(isa, mnemonic, data, case)
    check_prefixes(isa, mnemonic, data)
    enqueue = isa.disassemble(Image(data, BASE), BASE)
    assert isa._mnemonic(enqueue) == mnemonic
    assert [s.size for s in enqueue.depends_on if s.name == "ram"] == [64]
    assert [s.size for s in enqueue.modifies if s.kind is StateSpaceKind.MEMORY] == [64]
    read_at = BASE + len(data)
    read = isa.disassemble(Image(bytes.fromhex("8b08"), read_at), read_at)
    assert not can_swap_instruction([read], enqueue, isa)
    assert not isa.can_reorder_across(enqueue)
    assert not isa.is_outlinable(enqueue)
    stack = bytes.fromhex(prefix + "0f38f84424f8")
    stack_enqueue = isa.disassemble(Image(stack, BASE), BASE)
    access = isa._stack_access(stack_enqueue)
    assert access.reads and not access.writes
    register = bytes.fromhex(prefix + "0f38f8c3")
    if bits == 64:
        # The register alternative selects a separate user MSR instruction.
        assert isa._mnemonic(isa.disassemble(Image(register, BASE), BASE)) == (
            "URDMSR" if mnemonic == "ENQCMD" else "UWRMSR")
        invalid_forms = ()
    else:
        invalid_forms = (register,)
    for invalid in (*invalid_forms, bytes.fromhex("f0" + prefix + "0f38f803")):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(invalid, BASE), BASE)
    if bits == 32:
        # 67H selects a 16-bit destination offset and [BP+DI] as the source.
        addr16 = bytes.fromhex("67" + prefix + "0f38f803")
        reads = ",".join(sorted({"EAX", "EBP", "EDI", "ES", "SS", "ram", implicit}))
        check_encoding(isa, mnemonic, addr16, Expectation(addr16, Kind.ARITHMETIC, "+", "=", reads, "flags,ram"))
    else:
        # 67H uses EIP-relative addressing. The REX.W bit is immaterial.
        for rex in ("", "48"):
            head = f"67{prefix}{rex}0f38f805"
            raw = bytes.fromhex(head + "40000000")
            reads = ",".join(sorted({"RAX", "ram", implicit}))
            check_encoding(isa, mnemonic, raw,
                           Expectation(raw, Kind.ARITHMETIC, "+", head + "20000000", reads, "flags,ram"))


@pytest.mark.parametrize("bits", TARGETS)
def test_implicit_system_state_clobbers(bits: int) -> None:
    """ir.md requires unknown calls and opaque operations to clobber all volatile state."""
    isa = create_isa(TARGETS[bits])
    for raw in ("ffd0", "0fa2"):  # CALL through (E/R)AX and opaque CPUID
        item = isa.disassemble(Image(bytes.fromhex(raw), BASE), BASE)
        assert {"IA32_PASID", "IWKey"} <= {s.name for s in item.modifies}
        if raw == "0fa2":
            assert {"IA32_PASID", "IWKey"} <= {s.name for s in item.depends_on}


@pytest.mark.parametrize("prefix", ["", "67"])
def test_bndmk_rejects_instruction_pointer_base(prefix: str) -> None:
    """Intel SDM vol. 2A BNDMK forbids an instruction-pointer-relative address."""
    isa = create_isa("x86_64")
    good = bytes.fromhex(prefix + "f30f1b00")
    case = Expectation(good, Kind.ARITHMETIC, "+", "=", "RAX", "BND0")
    check_encoding(isa, "BNDMK [AX]", good, case)
    sib = bytes.fromhex(prefix + "f30f1b042501000000")
    check_encoding(isa, "BNDMK [disp32]", sib,
                   Expectation(sib, Kind.ARITHMETIC, "+", "=", "-", "BND0"))
    bad = bytes.fromhex(prefix + "f30f1b0501000000")
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(bad, BASE), BASE)


MPX_OPCODES = ("0f1a", "0f1b", "f30f1b", "660f1a", "660f1b", "f30f1a", "f20f1a", "f20f1b")


def invalid_mpx_forms(bits: int) -> Iterator[str]:
    for opcode in MPX_OPCODES:
        for modrm in ("03", "c3"):
            if modrm == "c3" and opcode in ("0f1a", "0f1b", "f30f1b"):
                continue  # Legacy NOP, no bounds operand.
            if bits == 32:
                yield "67" + opcode + modrm  # 16-bit addressing
            else:
                yield opcode[:-4] + "44" + opcode[-4:] + modrm  # BND8
                if modrm == "c3" and opcode.startswith("66"):
                    yield "6641" + opcode[-4:] + modrm  # BND11 as the second bounds register


@pytest.mark.parametrize("bits", TARGETS)
def test_mpx_address_and_register_limits(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    for raw in invalid_mpx_forms(bits):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(bytes.fromhex(raw), BASE), BASE)
    if bits == 64:
        for opcode in MPX_OPCODES:
            # REX.B may extend a base register, including under addr32.
            for prefix in ("", "67"):
                raw = bytes.fromhex(prefix + opcode[:-4] + "41" + opcode[-4:] + "03")
                item = isa.disassemble(Image(raw, BASE), BASE)
                assert "R11" in {s.name for s in item.depends_on}
                assert isa.can_encode(item, BASE + 32)
                assert isa.relocate_instruction(item, BASE + 32).original_data == raw


@pytest.mark.parametrize("bits", TARGETS)
def test_mpx_register_nops(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    for opcode in ("0f1a", "0f1b", "f30f1b"):
        for rex in (("", "48") if bits == 64 else ("",)):
            raw = bytes.fromhex(opcode[:-4] + rex + opcode[-4:] + "c3")
            check_prefixes(isa, raw.hex(), raw)
            check_encoding(isa, raw.hex(), raw, Expectation(raw, Kind.NOP, "+", "=", "-", "-"))


def test_x86_64_shared_body_rip_operand_intersection() -> None:
    isa = X86_64ISA()
    base = 0x140000000
    # Both encodings are at their respective signed disp32 limits.
    # The second MOV needs a higher start and the first needs a lower
    # start, so each free-range endpoint alone is insufficient.
    first = bytes.fromhex("488b0500000080")
    second = bytes.fromhex("488b0dffffff7f")
    items = [isa.disassemble(Image(raw, at), at) for raw, at in ((first, base), (second, base + 7))]
    for start in (base - 1, base, base + 1):
        assert all(isa.can_encode(item, start + offset) for item, offset in zip(items, (0, 7))) == (start == base)
    assert list(isa.outline_body_starts(items, base - 1, base + 1, None)) == [base]


def test_x86_64_shared_body_wrapped_rel32_reach() -> None:
    isa = X86_64ISA()
    limit = 1 << 64
    site = limit - 16
    wrap_low, wrap_high = 0x7ffffff4, limit - 0x8000000b
    assert isa.outline_call_target_intervals(site, site) == ((0, wrap_low), (wrap_high, limit - 1))
    call = isa._sleigher.parse(bytes.fromhex("e800000000"), site)
    assert call is not None
    for target, displacement in ((wrap_low, "ffffff7f"), (wrap_high, "00000080")):
        assert isa.set_instruction_target(call, Address.absolute(target)).original_data.hex() == "e8" + displacement
    for target in (wrap_low + 1, wrap_high - 1):
        with pytest.raises(ValueError, match="does not fit"):
            isa.set_instruction_target(call, Address.absolute(target))


def extension_cases(bits: int) -> Iterator[tuple[str, Expectation, int]]:
    """Intel SDM AES*KL and AVX-VNNI-INT8 encodings, with and without RIP."""
    bx = "ebx" if bits == 32 else "rbx"
    for i, name in enumerate(("aesenc128kl", "aesdec128kl", "aesenc256kl", "aesdec256kl")):
        op = f"f30f38{0xdc + i:02x}"
        width = 48 if i < 2 else 64
        reads, writes = "CR0,CR4,CS,IWKey,ZMM0,ram", "ZMM0,flags"
        data = bytes.fromhex(op + "03")
        yield (f"{name} xmm0,[{bx}]",
               Expectation(data, Kind.ARITHMETIC, "+", "=", ",".join(sorted((*reads.split(","), bx.upper()))),
                           writes), width)
        if bits == 64:
            head = op + "05"
            data = bytes.fromhex(head + "40000000")
            yield (f"{name} xmm0,[rel $+73]",
                   Expectation(data, Kind.ARITHMETIC, "+", head + "20000000", reads, writes), width)
    for pp, stem in ((3, "ss"), (2, "su"), (0, "uu")):
        for saturation in (False, True):
            name = f"vpdpb{stem}d" + ("s" if saturation else "")
            for wide, register in ((False, "xmm"), (True, "ymm")):
                # VEX.vvvv encodes ~2, L selects the vector length.
                op = f"c4e2{0x68 | (wide << 2) | pp:02x}{0x50 + saturation:02x}"
                asm = f"{{vex}} {name} {register}1,{register}2,"
                data = bytes.fromhex(op + "cb")
                yield asm + register + "3", Expectation(data, Kind.ARITHMETIC, "+", "=", "ZMM1,ZMM2,ZMM3", "ZMM1"), 0
                width = 32 if wide else 16
                data = bytes.fromhex(op + "0b")
                yield (asm + f"[{bx}]",
                       Expectation(data, Kind.ARITHMETIC, "+", "=", f"{bx.upper()},ZMM1,ZMM2,ram", "ZMM1"), width)
                if bits == 64:
                    head = op + "0d"
                    data = bytes.fromhex(head + "40000000")
                    yield (asm + "[rel $+73]",
                           Expectation(data, Kind.ARITHMETIC, "+", head + "20000000", "ZMM1,ZMM2,ram", "ZMM1"), width)


@pytest.mark.parametrize("bits", TARGETS)
def test_new_x86_forms(bits: int, tmp_path: Path) -> None:
    """Check independent NASM bytes, implicit state and real moves."""
    isa = create_isa(TARGETS[bits])
    source, output = tmp_path / "new.asm", tmp_path / "new.bin"
    for asm, case, width in extension_cases(bits):
        data, moved = case.data, case.relocation
        program = [f"BITS {bits}", asm]
        if moved != "=":
            program.append(asm.replace("$+73", "$+41"))
        source.write_text("\n".join(program) + "\n")
        subprocess.run(["nasm", "-Werror", "-f", "bin", source, "-o", output], check=True)
        assert output.read_bytes() == data + (b"" if moved == "=" else bytes.fromhex(moved)), asm
        out_of_range = (BASE + 0x80000041,) if moved != "=" else ()
        check_encoding(isa, asm, data, case, rejected=out_of_range)
        check_prefixes(isa, asm, data)
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa._mnemonic(item) == asm.replace("{vex} ", "").split()[0].upper()
        assert [s.size for s in item.depends_on if s.name == "ram"] == ([width] if width else [])


@pytest.mark.parametrize("prefix", ["", "67"], ids=["RIP", "EIP"])
def test_extension_displacement_limits(prefix: str) -> None:
    isa = create_isa("x86_64")
    origin = 0x180000000
    cases = [(asm, case) for asm, case, _ in extension_cases(64) if case.relocation != "="]
    for op, name, implicit in (("f2", "ENQCMD", "IA32_PASID"), ("f3", "ENQCMDS", "CS")):
        head = op + "0f38f805"
        raw = bytes.fromhex(head + "40000000")
        cases.append((name, Expectation(raw, Kind.ARITHMETIC, "+", head + "20000000",
                                        f"{implicit},RAX,ram", "flags,ram")))
    for label, case in cases:
        data = bytes.fromhex(prefix) + case.data
        # Original displacement is +64. One step past either signed
        # limit, EIP wraps and RIP can no longer reach the target.
        for move, limit, beyond, wrapped in (
            (64 - 0x7fffffff, "ffffff7f", 64 - 0x80000000, "00000080"),
            (64 + 0x80000000, "00000080", 64 + 0x80000001, "ffffff7f"),
        ):
            head = data[:-4].hex()
            bound = replace(case, data=data, relocation=head + limit, move=move)
            check_encoding(isa, label, data, bound, origin=origin, rejected=() if prefix else (origin + beyond,))
            if prefix:
                wrap = replace(bound, relocation=head + wrapped, move=beyond)
                check_encoding(isa, label, data, wrap, origin=origin)


INVALID_EXTENSION_FORMS = ("f30f38dcc3", "f0f30f38dc03", "c4e2ef50cb", "66c4e26f50cb")


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("invalid", INVALID_EXTENSION_FORMS)
def test_invalid_new_x86_forms(bits: int, invalid: str) -> None:
    isa = create_isa(TARGETS[bits])
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(bytes.fromhex(invalid), BASE), BASE)


@pytest.mark.parametrize("bits", TARGETS)
def test_key_locker_reads_cs_once_with_segment_override(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    raw = bytes.fromhex("2ef30f38dc03")
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert isa._mnemonic(item) == "AESENC128KL"
    assert [s.name for s in item.depends_on].count("CS") == 1


@pytest.mark.parametrize("opcode", ["0f1a", "0f1b"], ids=["BNDLDX", "BNDSTX"])
@pytest.mark.parametrize("prefix", ["", "67"])
def test_mpx_table_address(opcode: str, prefix: str) -> None:
    isa = create_isa("x86_64")
    relative = bytes.fromhex(prefix + opcode + "0501000000")
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(relative, BASE), BASE)
    # A displacement without a base is legal in IA-32 and with a SIB.
    for bits, suffix in ((32, "05"), (64, "0425")):
        if bits == 32 and prefix:
            continue
        raw = bytes.fromhex(prefix + opcode + suffix + "01000000")
        load = opcode == "0f1a"
        reads = "BNDCFGS,BNDCFGU,CS,ram" if load else "BND0,BNDCFGS,BNDCFGU,CS,ram"
        writes = "BND0,BNDSTATUS" if load else "BNDSTATUS,ram"
        target = create_isa(TARGETS[bits])
        check_encoding(target, raw.hex(), raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, writes))
        item = target.disassemble(Image(raw, BASE), BASE)
        word = bits // 8
        assert [s.size for s in item.depends_on if s.name == "ram"] == [3 * word if load else word]
        assert [s.size for s in item.modifies if s.name == "ram"] == ([] if load else [3 * word])


@pytest.mark.parametrize("prefix", ["", "67"])
def test_bndmk_sib_no_index(prefix: str) -> None:
    isa = create_isa("x86_64")
    for rex, reads in (("", "RBX"), ("42", "R12,RBX")):
        for disp in ("00", "01"):
            raw = bytes.fromhex(prefix + "f3" + rex + "0f1b4423" + disp)
            check_encoding(isa, raw.hex(), raw,
                           Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, "BND0"))


@pytest.mark.parametrize("bits", TARGETS)
def test_mpx_bounds_dependencies(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    make = isa.disassemble(Image(bytes.fromhex("f30f1b03"), BASE), BASE)
    for index in (0, 2):
        raw = bytes.fromhex("660f1a") + bytes([0xc8 + index])  # BNDMOV BND1,BNDn
        move = isa.disassemble(Image(raw, BASE + 4), BASE + 4)
        assert can_swap_instruction([make], move, isa) == (index != 0)
    assert [(s.name, s.size) for s in make.modifies] == [("BND0", 16)]


@pytest.mark.parametrize("bits", TARGETS)
def test_mpx_segment_override(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    bx = "EBX" if bits == 32 else "RBX"
    for opcode in ("f30f1b", "0f1a", "0f1b"):
        raw = bytes.fromhex("64" + opcode + "03")
        item = isa.disassemble(Image(raw, BASE), BASE)
        reads = {s.name for s in item.depends_on}
        # BNDMK computes bounds like LEA. Bounds tables use a linear address.
        if opcode == "f30f1b":
            assert reads == {bx}
        else:
            assert {bx, "FS", "FS_OFFSET"} <= reads
