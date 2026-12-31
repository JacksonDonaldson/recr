"""RISC-V profile selection and extension semantics."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.isa import DecodedFlow, ISA
from test.isa.manual_cases import Expectation, check_encoding, check_names, check_placements, lines
from test.isa.riscv_assembly import binutils, text_bytes
from test.isa.riscv_listing import (
    VECTOR_FP_PROFILES, ZVE_PROFILES, ZVKB, ZVKB_COMPOSITES, ZV_COMPOSITES, ZV_CRYPTO,
    supplement_listing, vector_fp_cases, zve_cases,
)
from test.isa.riscv_manual import extension_case, extension_variants, scalar_case, vector_crypto_cases
from test.isa.test_riscv import Image


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("encoding,kind,reads,writes", [
    ("42b8", "ARITHMETIC", {"sp", "ra"}, {"ram", "sp"}),
    ("42ba", "ARITHMETIC", {"sp", "ram"}, {"sp", "ra"}),
    ("42be", "RET", {"sp", "ram"}, {"sp", "ra"}),
    ("42bc", "RET", {"sp", "ram"}, {"sp", "ra", "a0"}),
    ("26ac", "ARITHMETIC", {"a0", "a1"}, {"s0", "s1"}),
    ("66ac", "ARITHMETIC", {"s0", "s1"}, {"a0", "a1"}),
])
def test_zcmp_or_double_store(bits, encoding, kind, reads, writes):
    image = Image(bytes.fromhex(encoding))
    profile = f"rv{bits}i2p1_m2p0_zca1p0_zcmp1p0"
    isa = create_isa(f"riscv{bits}", march=profile)
    inst = isa.disassemble(image, image.base)
    assert inst.type.name == kind
    assert {s.name for s in inst.depends_on} == reads
    assert {s.name for s in inst.modifies} == writes
    assert inst.flows_to == ([] if kind == "RET" else [Address.absolute(image.base + 2)])
    assert isa.decode_flows(image, image.base).type is inst.type
    assert isa.can_encode(inst, image.base)
    if encoding in ("26ac", "66ac"):
        assert isa.can_encode(inst, image.base + 2)
        assert isa.relocate_instruction(inst, image.base + 2).original_data == image.data
    else:
        assert not isa.can_encode(inst, image.base + 2)
    assert not isa.is_outlinable(inst)
    other = create_isa(f"riscv{bits}", march=f"rv{bits}gc").disassemble(image, image.base)
    assert other.type is InstructionType.ARITHMETIC
    assert [s.name for s in other.modifies] == ["ram"]
    assert "sp" in {s.name for s in other.depends_on}


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("op", [0x42000053, 0xd2000053, 0xd2100053])
def test_widening_rounding_modes(bits, op):
    isa = create_isa(f"riscv{bits}")
    for rm in range(8):
        image = Image((op | rm << 12 | 11 << 15 | 10 << 7).to_bytes(4, "little"))
        if rm in (5, 6):
            with pytest.raises(ValueError):
                isa.disassemble(image, image.base)
        else:
            inst = isa.disassemble(image, image.base)
            assert {s.name for s in inst.modifies} == {"fa0", "csreg"}
            assert isa.can_encode(inst, image.base + 4)


def _examples(bits: int) -> list[tuple[str, str, bytes]]:
    result = []
    for line in lines("riscv_extensions.txt"):
        width, arch, encoding, assembly = line.split(" ", 3)
        if width in (str(bits), "both"):
            result.append((arch, assembly, bytes.fromhex(encoding)))
    return result


@pytest.mark.parametrize("bits,total,expanded,vector_forms", [(32, 618, 1389, 371), (64, 631, 1438, 375)])
def test_extension_inventory(bits: int, total: int, expanded: int, vector_forms: int) -> None:
    examples = _examples(bits)
    assert len(examples) == total
    listing = supplement_listing(bits)
    check_names(set(listing), {arch for arch, _, _ in examples})
    for arch, entries in listing.items():
        check_names(entries, {asm.split()[0] for group, asm, _ in examples if group == arch})
    assert len(listing["gcv"]) == vector_forms
    assert len(listing["i_zvbb"]) == 16 and len(listing["i_zvkb"]) == 9
    profiles = {arch: create_isa(f"riscv{bits}", march=f"rv{bits}{arch}") for arch in listing}
    cases = {}
    for arch, asm, pin in examples:
        for assembly, raw in extension_variants(asm, pin):
            assert (arch, raw) not in cases, assembly
            cases[arch, raw] = assembly, extension_case(bits, arch, assembly, raw)
    assert len(cases) == expanded
    check_placements((case for _, case in cases.values()), (1368, 0, 21) if bits == 32 else (1417, 0, 21))
    for (arch, raw), (assembly, expected) in cases.items():
        isa = profiles[arch]
        check_encoding(isa, assembly, raw, expected, profile=arch)
        if expected.relocation == "fixed":
            inst = isa.disassemble(Image(raw), 0x1000)
            assert not isa.is_outlinable(inst) and not isa.can_reorder_across(inst), assembly


@pytest.mark.parametrize("bits", [32, 64])
def test_gnu_extension_encodings(bits: int, tmp_path: Path) -> None:
    # Older assemblers lack some of these mnemonics. The pinned inventory
    # above always exercises every form, independently of toolchain version.
    version = binutils("as", "--version").splitlines()[0].split()[-1]
    major, minor = (int(n) for n in version.split(".")[:2])
    batches = defaultdict(list)
    for arch, asm, pin in _examples(bits):
        if (major, minor) < (2, 47) and arch != "gcv":
            continue
        for assembly, raw in extension_variants(asm, pin):
            batches[arch, len(raw)].append((raw, assembly))
    if subset := batches.get(("i_zvkb", 4)):
        for extension, _ in ZVKB_COMPOSITES:
            group = list(subset)
            group.extend((raw, label) for label, raw, legal in vector_crypto_cases(extension) if legal)
            batches[f"i_{extension}", 4] = group
    if (major, minor) >= (2, 47):
        for extensions, width in ZVE_PROFILES:
            # GNU as 2.47 needs the implied integer vector profile spelled out.
            for label, raw, legal in zve_cases(bits, extensions, width):
                if legal:
                    batches[f"i_zve{width}x_{extensions}", 4].append((raw, label))
        for arch in VECTOR_FP_PROFILES:
            # GNU as 2.47 needs Zvfbfwma's Zvfbfmin dependency spelled out.
            march = "i_zvfbfmin_zvfbfwma" if arch == "i_zvfbfwma" else arch
            for label, raw, legal in vector_fp_cases(arch):
                if legal:
                    batches[march, 4].append((raw, label))
    for (arch, size), rows in batches.items():
        src, obj = tmp_path / "input.s", tmp_path / "input.o"
        src.write_text((".option norvc\n" if size == 4 else "") + "".join(f"{asm}\n" for _, asm in rows))
        # Keep the minimum profile intact. Hard-float calling conventions
        # require scalar F or D, independent of the vector register width.
        base, *extensions = arch.split("_")
        if "g" in base or "d" in base or "zve64d" in extensions:
            suffixes = ("", "f", "d")
        elif set(extensions) & {"zve32f", "zve64f", "zvfh", "zvfhmin", "zvfbfmin"}:
            suffixes = ("", "f")
        else:
            suffixes = ("",)
        for suffix in suffixes:
            abi = ("ilp32" if bits == 32 else "lp64") + suffix
            binutils("as", f"-march=rv{bits}{arch}", f"-mabi={abi}", "-mno-relax", "-o", str(obj), str(src))
            assert text_bytes(obj, abi=abi) == b"".join(raw for raw, _ in rows), (arch, abi)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("arch,encoding", [
    ("i", "0100"), ("i", "3385c502"), ("i", "2fa5c500"), ("i", "732500c0"),
    ("i", "0f100000"), ("i", "5385c528"), ("i", "33a5c520"), ("im", "33d5c50e"),
    ("gc", "577488c1"), ("gc", "2f95c500"), ("gc", "2fa5c528"), ("gc", "53048805"),
    ("gc", "074488e1"), ("gc", "530418f0"), ("gc", "73008817"), ("gc", "7300d000"),
    ("gc", "0f201800"), ("gc", "73002070"), ("gc", "7344c881"), ("gc", "8081"),
    ("i_zca", "42b8"), ("i_zca", "0ea0"), ("i_zca", "8160"), ("i_zcmp", "32b8"),
    ("i_zcmp", "22ac"), ("i_zcb", "c19d"), ("i_zcb", "e59d"), ("i_zcb", "e99d"),
    ("i_zfinx", "07250500"), ("i_zfinx", "538505e0"), ("i_zfinx", "5385c52a"),
    ("gcv", "57008801"), ("i_zve32x", "57148813"), ("i_zve32f", "07740802"),
    ("gcv", "878488e2"), ("gcv", "d7b4839f"), ("gcv", "878f08e0"),
    ("ia_zacas", "2f148829"), ("ia_zabha", "2f148829"),
])
def test_disabled_or_reserved(bits, arch, encoding):
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    image = Image(bytes.fromhex(encoding) + bytes(4))
    with pytest.raises(ValueError):
        isa.disassemble(image, image.base)
    with pytest.raises(ValueError):
        isa.decode_flows(image, image.base)
    assert next(isa.decode_range(image, image.base, image.base + 4)) is None


@pytest.mark.parametrize("march", [
    "rv64gc_zcmp", "rv64gc_zcmt", "rv32imfc_zclsd", "rv64i_zilsd", "rv64i_zcf",
    "rv32if_zfinx", "rv64g_zdinx", "rv32i_zcd_zce",
])
def test_incompatible_profiles(march):
    with pytest.raises(ValueError, match="incompatible"):
        create_isa("riscv" + march[2:4], march=march)


@pytest.mark.parametrize("bits,arch,encoding,reads,writes", [
    (32, "i_zfinx", "5385c528", "a1 a2 csreg", "a0 csreg"),
    (64, "i_zfinx", "5385c528", "a1 a2 csreg", "a0 csreg"),
    (32, "i_zdinx", "53048803", "a6 a7 s8 s9 csreg", "s0 s1 csreg"),
    (64, "i_zdinx", "53048803", "a6 s8 csreg", "s0 csreg"),
    (32, "i_zdinx", "53000002", "csreg", "csreg"),
    (32, "i_zhinx", "53048805", "a6 s8 csreg", "s0 csreg"),
    (64, "i_zhinxmin", "53042840", "a6 csreg", "s0 csreg"),
    (32, "i_zilsd", "03b50500", "a1 ram", "a0 a1"),
    (32, "i_zclsd", "8061", "a1 ram", "s0 s1"),
    (32, "ifc", "8061", "a1 ram", "fs0"),
    (32, "i_zclsd", "0265", "sp ram", "a0 a1"),
    (32, "ifc", "0265", "sp ram", "fa0"),
    (64, "ia_zacas", "2f400028", "ram", "ram"),
    (64, "ia_zabha", "2f95c500", "a1 a2 ram", "a0 ram"),
    (64, "ia_zacas", "2fa5c528", "a0 a1 a2 ram", "a0 ram"),
])
def test_register_files(bits, arch, encoding, reads, writes):
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    item = isa.disassemble(Image(bytes.fromhex(encoding)), 0x1000)
    assert {s.name for s in item.depends_on} == set(reads.split())
    assert {s.name for s in item.modifies} == set(writes.split())


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("op,encoding,fp,integer,f_read,f_write,x_read,x_write", [
    ("fmin.s", "5385c528", "if", "i_zfinx", "csreg,fa1,fa2", "csreg,fa0", "a1,a2,csreg", "a0,csreg"),
    ("fclass.s", "539505e0", "if", "i_zfinx", "fa1", "a0", "a1", "a0"),
    ("fcvt.s.w", "538505d0", "if", "i_zfinx", "a1,csreg", "csreg,fa0", "a1,csreg", "a0,csreg"),
    ("fadd.h", "53048805", "if_zfh", "i_zhinx", "csreg,fa6,fs8", "csreg,fs0", "a6,csreg,s8", "csreg,s0"),
    ("fadd.d", "53048803", "id", "i_zdinx", "csreg,fa6,fs8", "csreg,fs0", "a6,csreg,s8", "csreg,s0"),
])
def test_fp_register_file_moves(
    bits: int, op: str, encoding: str, fp: str, integer: str, f_read: str, f_write: str, x_read: str, x_write: str,
) -> None:
    # Unprivileged §26.1. The fields select registers by number. In
    # RV32Zdinx, each double occupies an aligned pair of X registers.
    if op == "fadd.d" and bits == 32:
        x_read, x_write = "a6,a7,csreg,s8,s9", "csreg,s0,s1"
    _check_fp_profiles(bits, op, encoding, (fp, f_read, f_write), (integer, x_read, x_write))


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("op,encoding,reads,writes", [
    ("fmin.s", "5385c528", "csreg,fa1,fa2", "csreg,fa0"),
    ("c.fld", "8825", "a1,ram", "fa0"),
    ("c.fsd", "88a5", "a1,fa0", "ram"),
    ("c.fldsp", "2225", "ram,sp", "fa0"),
    ("c.fsdsp", "2aa4", "fa0,sp", "ram"),
])
def test_fp_width_moves(bits: int, op: str, encoding: str, reads: str, writes: str) -> None:
    # D and Q, NaN boxing. A narrow operand aliases the entire FLEN
    # register, including in a compressed transfer.
    _check_fp_profiles(bits, op, encoding, ("idc", reads, writes), ("iqc", reads, writes))
    if op == "fmin.s":
        _check_fp_profiles(bits, op, encoding, ("if", reads, writes), ("id", reads, writes))


@pytest.mark.parametrize("op,encoding,reads,writes", [
    ("c.flw", "8865", "a1,ram", "fa0"),
    ("c.fsw", "88e5", "a1,fa0", "ram"),
    ("c.flwsp", "2265", "ram,sp", "fa0"),
    ("c.fswsp", "2ae4", "fa0,sp", "ram"),
])
def test_rv32_zcf_moves(op: str, encoding: str, reads: str, writes: str) -> None:
    _check_fp_profiles(32, op, encoding, ("ifc", reads, writes), ("idc", reads, writes))
    _check_fp_profiles(32, op, encoding, ("ifc", reads, writes), ("iqc", reads, writes))


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("raw,rv32,rv64", [
    ("8865", "c.flw fa0,8(a1)", "c.ld a0,8(a1)"),
    ("88e5", "c.fsw fa0,8(a1)", "c.sd a0,8(a1)"),
    ("2265", "c.flwsp fa0,8(sp)", "c.ldsp a0,8(sp)"),
    ("2ae4", "c.fswsp fa0,8(sp)", "c.sdsp a0,8(sp)"),
    ("13051000", "addi a0,zero,1", "addi a0,zero,1"),
    ("2320a000", "sw a0,0(zero)", "sw a0,0(zero)"),
])
def test_xlen_register_moves(bits: int, raw: str, rv32: str, rv64: str) -> None:
    # C 2.0, load/store encoding tables. Zcf and the RV64 integer forms
    # share bytes. Even when the mnemonic agrees, an XLEN register view
    # can change on just the read or just the write side (RV32I/RV64I).
    image = Image(bytes.fromhex(raw))
    source = create_isa(f"riscv{bits}", march=f"rv{bits}gc")
    other_bits = 64 if bits == 32 else 32
    other = create_isa(f"riscv{other_bits}", march=f"rv{other_bits}gc")
    op = rv32 if bits == 32 else rv64
    expected = scalar_case(op, image.data, image.data)
    check_encoding(source, op, image.data, expected, profile="gc")
    item = source.disassemble(image, image.base)
    native = other.disassemble(image, image.base)
    for pc in (image.base, image.base + expected.move):
        assert other.can_encode(native, pc)
        assert not other.can_encode(item, pc)
        with pytest.raises(ValueError, match="reinterpret"):
            other.required_length(item, pc)
        with pytest.raises(ValueError, match="reinterpret"):
            other.relocate_instruction(item, pc)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("op,encoding", [
    ("jal ra,.+64", "ef000004"), ("jalr ra,0(ra)", "e7800000"),
    ("c.jalr a1", "8295"), ("c.jr ra", "8280"), ("fence iorw,iorw", "0f00f00f"),
    ("vfmv.f.s fs0,v24", "57148043"), ("vfmv.s.f v8,fa6", "57540842"),
])
def test_implicit_fp_width_moves(bits: int, op: str, encoding: str) -> None:
    # The psABI call/return projection, full IR barriers and V scalar
    # operands all use the same canonical FP state as F/D/Q instructions.
    raw = bytes.fromhex(encoding)
    if op.startswith("v"):
        expected = extension_case(bits, "gcv", op, raw)
    else:
        # The JAL target remains 64 bytes past the original instruction.
        expected = scalar_case(op, raw, bytes.fromhex("ef000002") if op.startswith("jal ") else raw)
    _check_profile_moves(bits, op, ("gcv", expected), ("gqcv", expected))
    if op.startswith("v"):
        # Zve32f and Zve64f need only F. The integer element width
        # alone cannot determine the width of the scalar FP file.
        for small in ("i_zve32f", "i_zve64f"):
            _check_profile_moves(bits, op, (small, expected), ("i_zve64d", expected))
    else:
        _check_profile_moves(bits, op, ("ifc", expected), ("idc", expected))


def _check_fp_profiles(
    bits: int, op: str, encoding: str, left: tuple[str, str, str], right: tuple[str, str, str],
) -> None:
    def case(arch: str, reads: str, writes: str) -> tuple[str, Expectation]:
        return arch, Expectation(bytes.fromhex(encoding), InstructionType.ARITHMETIC, "+", "=", reads, writes)

    _check_profile_moves(bits, op, case(*left), case(*right))


def _check_profile_moves(
    bits: int, op: str, left: tuple[str, Expectation], right: tuple[str, Expectation],
) -> None:
    for (arch, expected), (other, _) in ((left, right), (right, left)):
        image = Image(expected.data)
        source = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
        check_encoding(source, op, image.data, expected, profile=arch)
        item = source.disassemble(image, image.base)
        # Extra unrelated extensions do not change this operation.
        compatible = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}_zba")
        wrong = create_isa(f"riscv{bits}", march=f"rv{bits}{other}")
        for pc in (image.base, image.base + expected.move):
            assert compatible.can_encode(item, pc)
            data = image.data if pc == image.base or expected.relocation == "=" else bytes.fromhex(expected.relocation)
            assert compatible.relocate_instruction(item, pc) == compatible.disassemble(Image(data, pc), pc)
            # Prime the encoder cache with identical bytes and addresses.
            assert wrong.can_encode(wrong.disassemble(image, image.base), pc)
            assert not wrong.can_encode(item, pc), (op, arch, other)
            with pytest.raises(ValueError, match="reinterpret"):
                wrong.required_length(item, pc)
            with pytest.raises(ValueError, match="reinterpret"):
                wrong.relocate_instruction(item, pc)


@pytest.mark.parametrize("bits,arch,encoding", [
    (32, "i_zdinx", "d3048803"), (32, "i_zdinx", "53848803"), (32, "i_zdinx", "53049803"),
    (32, "i_zilsd", "83b50500"), (32, "i_zilsd", "23b0b500"),
    (32, "i_zclsd", "0260"), (32, "i_zclsd", "8461"), (32, "i_zclsd", "2ee0"),
    (32, "ia_zacas", "af348829"), (32, "ia_zacas", "2f349829"),
    (64, "ia_zacas", "af448829"), (64, "ia_zacas", "2f449829"),
])
def test_invalid_register_pairs(bits, arch, encoding):
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    with pytest.raises(ValueError):
        isa.disassemble(Image(bytes.fromhex(encoding)), 0x1000)


@pytest.mark.parametrize("bits", [32, 64])
def test_elf_architecture_selection(tmp_path, bits):
    from binary.binary import Binary
    from uplifter import Uplifter

    source, obj, elf = (tmp_path / file for file in ("sample.s", "sample.o", "sample"))
    for arch, body, kind in [
        ("im_zca_zcmp", "cm.push {ra},-16; cm.popret {ra},16", InstructionType.RET),
        ("gc", ".2byte 0xb842,0xbe42", InstructionType.ARITHMETIC),
        ("i", ".option rvc; c.nop; c.jr ra", InstructionType.RET),
    ]:
        source.write_text(f".text\n.global _start\n_start: {body}\n")
        binutils("as", f"-march=rv{bits}{arch}", "-o", str(obj), str(source))
        binutils("ld", "-m", f"elf{bits}lriscv", "-o", str(elf), str(obj))
        image = Binary(elf)
        assert image.riscv_march.startswith(f"rv{bits}i")
        isa = Uplifter(f"riscv{bits}", image).isa
        assert ("zcmp" in isa.extensions.names) == ("zcmp" in arch)
        pc = image.symbol_address("_start") + 2
        assert isa.disassemble(image, pc).type is kind
        assert isa.decode_flows(image, pc).type is kind


@pytest.mark.parametrize("bits", [32, 64])
def test_legacy_and_extension_flow_paths(bits):
    for arch, encoding, kind in [
        ("i", "17000000", InstructionType.PC_RELATIVE),
        ("i_zicfilp", "17000000", InstructionType.ARITHMETIC),
        ("ic", "0ea0", None),
        ("gc", "0ea0", InstructionType.ARITHMETIC),
        ("i_zcmt", "0ea0", InstructionType.BRANCH),
        ("i_zcmt", "02a1", InstructionType.CALL_INDIRECT),
        ("i_zcmp", "42be", InstructionType.RET),
        ("i", "0100", None),
    ]:
        isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
        raw = bytes.fromhex(encoding)
        image = Image(raw + bytes(4))
        following = Address.absolute(image.base + len(raw))
        targets = {
            InstructionType.RET: (),
            InstructionType.BRANCH: (Address.unknown_local(),),
            InstructionType.CALL_INDIRECT: (Address.unknown_nonlocal(), following),
        }.get(kind, (following,))
        expected = DecodedFlow(image.base, len(raw), kind, targets) if kind else None
        assert next(isa.decode_range(image, image.base, image.base + 4)) == expected
        gpu = isa._gpu_flow(image.base, int.from_bytes(raw, "little"), len(raw) | (3 << 8) if len(raw) == 4 else 2, 0)
        assert gpu == expected
        if expected:
            assert isa.decode_flows(image, image.base) == expected
        else:
            with pytest.raises(ValueError):
                isa.decode_flows(image, image.base)
        if arch == "i":
            with pytest.raises(ValueError):
                isa.decode_flows(image, image.base + 2)


def test_quad_register_aliasing():
    isa = create_isa("riscv64", march="rv64gqc")
    for encoding in ["53048807", "53048803", "53048801", "0020", "ef000000"]:
        item = isa.disassemble(Image(bytes.fromhex(encoding)), 0x1000)
        floats = [s for s in item.modifies if s.name.startswith("f")]
        assert floats and all(s.size == 16 for s in floats)


@pytest.mark.parametrize("encoding", ["07748807", "27748807", "0774880f", "2774880f"])
def test_vector_index_width(encoding):
    image = Image(bytes.fromhex(encoding))
    rv32 = create_isa("riscv32", march="rv32gcv")
    with pytest.raises(ValueError):
        rv32.disassemble(image, image.base)
    rv64 = create_isa("riscv64", march="rv64gcv")
    item = rv64.disassemble(image, image.base)
    assert rv64.can_encode(item, image.base + 4)
    assert not rv64.can_reorder_across(item)


@pytest.mark.parametrize("profile,encoding", [
    ("i_zve32x", "57048801"),  # masked vadd
    ("i_zve32f", "57148813"), ("i_zve64x", "07740802"),
    ("i_zvfbfmin", "577488c1"), ("gcv", "07040862"),  # four fields
    ("gcv", "57208801"),  # masked reduction
])
def test_vector_groups(profile, encoding):
    isa = create_isa("riscv64", march="rv64" + profile)
    image = Image(bytes.fromhex(encoding))
    item = isa.disassemble(image, image.base)
    assert "csreg" in {s.name for s in item.depends_on}
    assert isa.can_encode(item, image.base + 4)
    moved = isa.relocate_instruction(item, image.base + 4)
    assert moved.original_data == image.data
    assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)


def _reserved_vector(isa: ISA, data: bytes) -> None:
    image = Image(data)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, image.base)
    assert list(isa.decode_range(image, image.base, image.base + 1)) == [None], data.hex()


@pytest.mark.parametrize("bits", [32, 64])
def test_vector_bitmanip_profiles(bits: int) -> None:
    """Zvbb includes Zvkb. Neither V alone nor the default profile includes either."""
    name = f"riscv{bits}"
    full = create_isa(name, march=f"rv{bits}gcv_zvbb1p0")
    subset = create_isa(name, march=f"rv{bits}i_zvkb1p0")
    base = create_isa(name)
    for arch, asm, pin in _examples(bits):
        if arch != "i_zvbb":
            continue
        for label, raw in extension_variants(asm, pin):
            item = full.disassemble(Image(raw), 0x1000)
            assert item.context_dependent and not full.is_outlinable(item), label
            assert not full.can_reorder_across(item), label
            # V0 as a destination is valid only when vm=1.
            if label.endswith(",v0.t"):
                _reserved_vector(full, (int.from_bytes(raw, "little") & ~(31 << 7)).to_bytes(4, "little"))
            disabled = [base]
            if label.split()[0] not in ZVKB:
                disabled.append(subset)
            for isa in disabled:
                _reserved_vector(isa, raw)
                assert not isa.can_encode(item, 0x1010), label
                with pytest.raises(ValueError):
                    isa.required_length(item, 0x1010)
                with pytest.raises(ValueError):
                    isa.relocate_instruction(item, 0x1010)

    # A minimal profile implies Zve32x. Its scalar x0 operands have no
    # state, and the vector destination may coincide with its source.
    for extension in ("zvkb", "zvbb"):
        arch = "i_" + extension
        isa = create_isa(name, march=f"rv{bits}{arch}")
        for label, encoding in (("vadd.vv v8,v24,v16", "57048803"), ("vror.vx v0,v0,zero", "57400052")):
            raw = bytes.fromhex(encoding)
            check_encoding(isa, label, raw, extension_case(bits, arch, label, raw), profile=arch)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("extension,wide", ZVKB_COMPOSITES)
def test_vector_bitmanip_composites(bits: int, extension: str, wide: bool) -> None:
    """Check the implied Zvkb forms and element widths with and without versions."""
    for version in ("", "1p0"):
        arch = f"i_{extension}{version}"
        isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
        for profile, asm, pin in _examples(bits):
            if profile != "i_zvbb":
                continue
            for label, raw in extension_variants(asm, pin):
                if label.split()[0] in ZVKB:
                    check_encoding(isa, label, raw, extension_case(bits, arch, label, raw), profile=arch)
                else:
                    _reserved_vector(isa, raw)
        raw = bytes.fromhex("07740802")
        if wide:
            label = "vle64.v v8,(a6)"
            check_encoding(isa, label, raw, extension_case(bits, arch, label, raw), profile=arch)
        else:
            _reserved_vector(isa, raw)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("arch,wide", [
    ("i_zve32x", False), ("i_zve32f", False), ("i_zvbb", False), ("i_zvkb", False),
    ("i_zve64x", True), ("i_zve64f", True), ("i_zve64d", True), ("i_zvkb_zve64x", True),
])
def test_vector_integer_extension_width(bits: int, arch: str, wide: bool) -> None:
    """V §29.11.3 and Table 19. The smallest VF8 source has eight bits."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    full = create_isa(f"riscv{bits}", march=f"rv{bits}gcv")
    for _, asm, pin in _examples(bits):
        if not asm.startswith(("vzext.", "vsext.")):
            continue
        for mask in (False, True):
            raw = (int.from_bytes(pin, "little") & ~(mask << 25)).to_bytes(4, "little")
            label = asm + (",v0.t" if mask else "")
            if ".vf8" not in asm or wide:
                check_encoding(isa, label, raw, extension_case(bits, arch, label, raw), profile=arch)
                continue
            _reserved_vector(isa, raw)
            item = full.disassemble(Image(raw), 0x1000)
            assert not isa.can_encode(item, 0x1010)
            with pytest.raises(ValueError):
                isa.required_length(item, 0x1010)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, 0x1010)


def _check_vector_profile(
    bits: int, arch: str, full: ISA, cases: list[tuple[str, bytes, bool]],
) -> None:
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    for label, raw, legal in cases:
        if legal:
            check_encoding(isa, label, raw, extension_case(bits, arch, label, raw), profile=arch)
            continue
        _reserved_vector(isa, raw)
        item = full.disassemble(Image(raw), 0x1000)
        for pc in (0x1000, 0x1010):
            assert not isa.can_encode(item, pc), label
            with pytest.raises(ValueError):
                isa.required_length(item, pc)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, pc)


@pytest.mark.parametrize("bits", [32, 64])
def test_vector_crypto_operands(bits: int) -> None:
    """§31.1.5. An identical starting register proves a group overlap for every LMUL."""
    arch = "i_zvknc_zvksg"
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    base = create_isa(f"riscv{bits}", march=f"rv{bits}gcv")
    for label, raw, _ in vector_crypto_cases("zvkt"):
        _reserved_vector(base, raw)
        item = isa.disassemble(Image(raw), 0x1000)
        assert item.context_dependent and not isa.is_outlinable(item) and not isa.can_reorder_across(item)
        op, operands = label.split()
        word = int.from_bytes(raw, "little")
        if op in ZV_CRYPTO["zvbc"]:
            if label.endswith(",v0.t"):
                for shift in ((7, 20, 15) if op.endswith(".vv") else (7, 20)):
                    _reserved_vector(isa, (word & ~(31 << shift)).to_bytes(4, "little"))
            continue
        _reserved_vector(isa, (word & ~(1 << 25)).to_bytes(4, "little"))
        for source in ("v24", "v16"):
            if source not in operands.split(","):
                continue
            overlap = label.replace(source, "v8")
            shift = 20 if source == "v24" else 15
            changed = ((word & ~(31 << shift)) | 8 << shift).to_bytes(4, "little")
            if op.startswith("vsha2") or (source == "v24" and (op.endswith(".vs") or op.startswith("vsm3"))):
                _reserved_vector(isa, changed)
            else:
                check_encoding(isa, overlap, changed, extension_case(bits, arch, overlap, changed), profile=arch)
    for code, valid in ((0x28, {0, 1, 2, 3, 16, 17}), (0x29, {0, 1, 2, 3, 7, 16})):
        for selector in set(range(32)) - valid:
            word = code << 26 | 1 << 25 | 24 << 20 | selector << 15 | 0x2477
            _reserved_vector(isa, word.to_bytes(4, "little"))


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("extension", [*ZV_CRYPTO, *ZV_COMPOSITES, "zvkt", "zvbb", "zvkb"])
def test_vector_crypto_profiles(bits: int, extension: str) -> None:
    full = create_isa(f"riscv{bits}", march=f"rv{bits}i_zvknc_zvksg")
    cases = vector_crypto_cases(extension)
    for arch in (f"i_{extension}", f"i2p1_{extension}1p0"):
        _check_vector_profile(bits, arch, full, cases)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("extensions,width", ZVE_PROFILES)
def test_vector_integer_dependencies(bits: int, extensions: str, width: int) -> None:
    full = create_isa(f"riscv{bits}", march=f"rv{bits}gcv_zvbb")
    cases = zve_cases(bits, extensions, width)
    versioned = "_".join(name + "1p0" for name in extensions.split("_"))
    for arch in (f"i_{extensions}", f"i2p1_{versioned}"):
        _check_vector_profile(bits, arch, full, cases)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("arch", VECTOR_FP_PROFILES)
def test_vector_fp_widths(bits: int, arch: str) -> None:
    # Match the scalar register width so a FLEN mismatch cannot mask a
    # missing profile check in the encoder for .vf and .wf instructions.
    base = "gcv" if arch in ("i_zve64x", "id_zve64f", "i_zve64d", "gcv") else "i_zvfh"
    full = create_isa(f"riscv{bits}", march=f"rv{bits}{base}_zvfbfwma")
    _check_vector_profile(bits, arch, full, vector_fp_cases(arch))


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("arch", ["i_zvfhmin", "i_zvfh"])
def test_zvfh_dependencies(bits: int, arch: str) -> None:
    """Both imply Zve32f. Only Zvfh also implies scalar Zfhmin."""
    for version in ("", "1p0"):
        isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}{version}")
        for label, encoding in (
            ("vadd.vv v8,v24,v16", "57048803"), ("vfadd.vf v8,v24,fa6", "57548803"),
            ("flh fs0,-488(a6)", "071488e1"), ("fmv.x.h s0,fa6", "530408e4"),
        ):
            raw = bytes.fromhex(encoding)
            if arch == "i_zvfhmin" and label.startswith("f"):
                _reserved_vector(isa, raw)
            else:
                check_encoding(isa, label, raw, extension_case(bits, arch, label, raw), profile=arch)
        _reserved_vector(isa, bytes.fromhex("53048805"))  # FADD.H needs full scalar Zfh.


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("mask", [False, True])
def test_vector_widening_overlap(bits: int, mask: bool) -> None:
    """V §30.1.5.2 permits a narrower source only at the high end of a wider group."""
    arch = "gcv_zvbb_zvfbfmin_zvfbfwma"
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    for group, asm, pin in _examples(bits):
        op, _, operands = asm.partition(" ")
        if not op.startswith(("vw", "vfw", "vsext.", "vzext.")):
            continue
        # The pins use v8 for vd, v24 for vs2 and v16 for vector vs1.
        # A scalar reduction result can alias either source. The .w
        # forms use the result width for vs2.
        assert operands.startswith("v8,") and "v24" in operands
        word = int.from_bytes(pin, "little")
        if mask:
            word &= ~(1 << 25)
        for position, register in ((20, "v24"), (15, "v16")):
            if register not in operands:
                continue
            template = word & ~(31 << position)
            source = 8
            if not op.endswith(".vs") and not (register == "v24" and ".w" in op):
                _reserved_vector(isa, (template | 8 << position).to_bytes(4, "little"))
                # For EMUL=1 an extension by four or eight places the
                # high end of the destination at v11 or v15.
                factor = int(op[-1]) if op.startswith(("vzext.", "vsext.")) else 2
                source += factor - 1
            raw = (template | source << position).to_bytes(4, "little")
            label = asm.replace(register, f"v{source}") + (",v0.t" if mask else "")
            check_encoding(isa, label, raw, extension_case(bits, group, label, raw), profile=arch)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("op,valid,reserved", [
    # A single register cannot supply two different EEWs. A mask reads
    # one bit per element. Equal scalar and vector register numbers are OK.
    ("vwadd.wv v8,v24,v16", "572488d7", "57248cd7"),
    ("vnclip.wv v8,v24,v16", "570488bf", "57048cbf"),
    ("vwredsum.vs v8,v24,v16", "570488c7", "57048cc7"),
    ("vfwredosum.vs v8,v24,v16", "571488cf", "57148ccf"),
    ("vcompress.vm v8,v24,v16", "5724885f", "57248c5f"),
    ("vwsll.vv v8,v24,v16,v0.t", "570488d5", "570480d5"),
    ("vandn.vx v8,v24,zero,v0.t", "57448005", "57440004"),
    ("vse8.v v8,(a6),v0.t", "27040800", "27000800"),
    ("vmerge.vvm v8,v24,v16,v0", "5704885d", "5704085c"),
    ("vadc.vvm v8,v24,v16,v0", "57048841", "57048041"),
])
def test_vector_source_widths(bits: int, op: str, valid: str, reserved: str) -> None:
    arch = "gcv_zvbb"
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    raw = bytes.fromhex(valid)
    check_encoding(isa, op, raw, extension_case(bits, arch, op, raw), profile=arch)
    _reserved_vector(isa, bytes.fromhex(reserved))


@pytest.mark.parametrize("bits", [32, 64])
def test_vector_legal_aliases(bits: int) -> None:
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}gcv")
    for op, encoding in (
        ("vcpop.m s0,v0,v0.t", "57240840"),  # Both uses of v0 read mask bits.
        ("vredsum.vs v8,v24,v24", "57248c03"),
        ("vwaddu.wx v8,v8,s0", "576484d2"),
    ):
        raw = bytes.fromhex(encoding)
        check_encoding(isa, op, raw, extension_case(bits, "gcv", op, raw), profile="gcv")


@pytest.mark.parametrize("profile,encoding", [
    ("i_zicfilp", "17000000"), ("i_zicfiss", "734010ce"),
    ("i_zihintntl", "33002000"), ("ic_zihintntl", "0a90"),
])
def test_context_excludes_outlining(tmp_path, profile, encoding):
    from binary.raw import RawBinary, Region
    from ir import Function
    from uplifter import Uplifter

    data = bytes.fromhex(encoding + "0325010067800000")
    path = tmp_path / "context.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    image.riscv_march = f"rv64{profile}"
    up = Uplifter("riscv64", image)
    fn = Function("subject", 0, 0x1000, len(data))
    up.uplift_function(fn)
    assert not up.isa.tail_context(fn)
    assert up.isa._outline_exits(fn) is None


@pytest.mark.parametrize("bits", [32, 64])
def test_reencoding_rechecks_extension_and_kind(bits):
    from dataclasses import replace

    base = create_isa(f"riscv{bits}", march=f"rv{bits}i")
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}i_zba")
    image = Image(bytes.fromhex("33a5c520"))
    item = isa.disassemble(image, image.base)
    assert isa.is_outlinable(item)
    assert isa.can_encode(item, image.base + 4)
    assert not isa.can_encode(item, image.base + 2)
    assert not base.can_encode(item, image.base + 4)
    assert not isa.can_encode(replace(item, length=2), image.base)
    assert not isa.can_encode(replace(item, type=InstructionType.BRANCH), image.base)
    with pytest.raises(ValueError):
        isa.set_instruction_target(item, Address.absolute(0x2000))


@pytest.mark.parametrize("bits", [32, 64])
def test_zcmp_register_list_boundaries(bits):
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}i_zce")
    for rlist, count in [(4, 0), (5, 1), (14, 10), (15, 12)]:
        image = Image((0xbe02 | rlist << 4).to_bytes(2, "little"))
        item = isa.disassemble(image, image.base)
        assert {s.name for s in item.modifies} == {"sp", "ra", *(f"s{i}" for i in range(count))}
    for index in [0, 31, 32, 255]:
        image = Image((0xa002 | index << 2).to_bytes(2, "little"))
        item = isa.disassemble(image, image.base)
        assert item.type is (InstructionType.BRANCH if index < 32 else InstructionType.CALL_INDIRECT)


@pytest.mark.parametrize("bits", [32, 64])
def test_may_be_operations_and_hints(bits):
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}i_zimop_zcmop")
    for encoding in ("734010ce", "73c0c2cd", "8160", "8162"):
        item = isa.disassemble(Image(bytes.fromhex(encoding)), 0x1000)
        assert "ram" not in {s.name for s in item.modifies + item.depends_on}
    bf = create_isa(f"riscv{bits}", march=f"rv{bits}i_zfbfmin")
    for encoding in ("071488e1", "271488e1", "530408e4", "530408f4"):
        assert bf.disassemble(Image(bytes.fromhex(encoding)), 0x1000).length == 4
    with pytest.raises(ValueError):
        bf.disassemble(Image(bytes.fromhex("53042840")), 0x1000)


@pytest.mark.parametrize("encoding", [
    "57048832", "5744883a", "5724885e", "57248852", "57a48052",
    "57048433", "5724845f", "5754883a", "5764883a",
])
def test_disjoint_vector_operands(encoding):
    isa = create_isa("riscv64", march="rv64gcv")
    image = Image(bytes.fromhex(encoding))
    with pytest.raises(ValueError, match="overlap"):
        isa.disassemble(image, image.base)


@pytest.mark.parametrize("bits", [32, 64])
def test_no_implicit_zcmop_or_embedded_profile(bits):
    with pytest.raises(ValueError, match="embedded"):
        create_isa(f"riscv{bits}", march=f"rv{bits}e")
    image = Image(bytes.fromhex("8160"))
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic_zicfiss")
    with pytest.raises(ValueError):
        isa.disassemble(image, image.base)
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic_zicfiss_zcmop")
    item = isa.disassemble(image, image.base)
    assert {s.name for s in item.modifies} == {"csreg", "ram"}


@pytest.mark.parametrize("arch,encoding", [("i_zcmp", "42b8"), ("i_zcmp", "26ac"), ("i_zclsd", "8061")])
def test_overlapping_encodings_cannot_change_profile(arch, encoding):
    image = Image(bytes.fromhex(encoding))
    isa = create_isa("riscv32", march="rv32" + arch)
    item = isa.disassemble(image, image.base)
    other = create_isa("riscv32", march="rv32gc")
    assert not other.can_encode(item, item.address + 4)
    with pytest.raises(ValueError):
        other.relocate_instruction(item, item.address + 4)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("mop", [1, 3], ids=["unordered", "ordered"])
def test_indexed_segment_load_overlap(bits: int, mop: int) -> None:
    # V, vector indexed segment loads. Even fractional LMUL needs one
    # register per field. For LMUL=1, EEW=SEW=8 the neighbours are legal.
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}gcv")
    for nf in range(8):
        for index in range(7, 10 + nf):
            for opcode in (0x07, 0x27):  # LOAD-FP and STORE-FP
                word = nf << 29 | mop << 26 | 1 << 25 | index << 20 | 10 << 15 | 8 << 7 | opcode
                image = Image(word.to_bytes(4, "little"))
                if opcode == 0x07 and nf and 8 <= index <= 8 + nf:
                    for decode in (isa.disassemble, isa.decode_flows):
                        with pytest.raises(ValueError, match="overlap"):
                            decode(image, image.base)
                else:
                    inst = isa.disassemble(image, image.base)
                    assert inst.type is InstructionType.ARITHMETIC
                    assert isa.decode_flows(image, image.base).length == 4
                    assert isa.can_encode(inst, image.base + 4)
                    assert not isa.is_outlinable(inst) and not isa.can_reorder_across(inst)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("load", [True, False], ids=["acquire", "release"])
def test_zalasr_fields(bits: int, load: bool) -> None:
    # Zalasr v1.0 §§16.1.2–3. A load reserves rs2 and requires aq.
    # A store reserves rd and requires rl. Widths above XLEN are reserved.
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}i_zalasr")
    base = create_isa(f"riscv{bits}")
    for width in range(8):
        for order in range(4):
            for reserved in (0, 1, 31):
                regs = reserved << 20 | 8 << 7 if load else 8 << 20 | reserved << 7
                word = (6 if load else 7) << 27 | order << 25 | regs | 16 << 15 | width << 12 | 0x2F
                image = Image(word.to_bytes(4, "little"))
                legal = width < (3 if bits == 32 else 4) and not reserved and order & (2 if load else 1)
                for decode in (base.disassemble, base.decode_flows):
                    with pytest.raises(ValueError):
                        decode(image, image.base)
                if not legal:
                    for decode in (isa.disassemble, isa.decode_flows):
                        with pytest.raises(ValueError):
                            decode(image, image.base)
                    continue
                item = isa.disassemble(image, image.base)
                assert {s.name for s in item.depends_on} == ({"a6", "ram"} if load else {"a6", "s0"})
                assert {s.name for s in item.modifies} == ({"s0"} if load else {"ram"})
                assert not isa.can_reorder_across(item) and not isa.is_outlinable(item)
                assert isa.can_encode(item, image.base + 4)
                assert isa.relocate_instruction(item, image.base + 4).original_data == image.data


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("encoding", ["734010ce", "73c0c2cd", "8160", "8162"])
def test_shadow_stack_and_mop_are_not_interchangeable(bits: int, encoding: str) -> None:
    # Zimop assigns no source dependencies to a bare MOP. Zicfiss uses
    # the same bits for accesses to the shadow stack and its pointer.
    image = Image(bytes.fromhex(encoding))
    profile = f"rv{bits}i_zimop_zcmop"
    mop = create_isa(f"riscv{bits}", march=profile)
    shadow = create_isa(f"riscv{bits}", march=profile + "_zicfiss")
    ordinary = mop.disassemble(image, image.base)
    protected = shadow.disassemble(image, image.base)
    assert not ordinary.depends_on and not ordinary.modifies
    assert not mop.can_reorder_across(ordinary) and not mop.is_outlinable(ordinary)
    assert mop.can_encode(ordinary, image.base + 4)
    assert "csreg" in {state.name for state in protected.depends_on}
    for other, item in ((mop, protected), (shadow, ordinary)):
        assert not other.can_encode(item, image.base + 4)
        with pytest.raises(ValueError):
            other.required_length(item, image.base + 4)
        with pytest.raises(ValueError):
            other.relocate_instruction(item, image.base + 4)
