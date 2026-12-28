"""RISC-V profile selection and extension semantics."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest

from ir import Address, InstructionType
from isa import create_isa
from test.isa.manual_cases import Golden, check_encoding, lines
from test.isa.test_riscv import Image, binutils, text_bytes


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


def _states(value: str) -> str:
    states = set(value.split(","))
    if value in ("ALL", "VOL"):
        states = {
            "ra", "ram", "csreg", "RESERVE", "RESERVE_ADDRESS", "RESERVE_LENGTH", "V",
            *(f"a{i}" for i in range(8)), *(f"t{i}" for i in range(7)),
            *(f"fa{i}" for i in range(8)), *(f"fs{i}" for i in range(12)), *(f"ft{i}" for i in range(12)),
        }
        if value == "ALL":
            states.update({"sp", "gp", "tp", *(f"s{i}" for i in range(12))})
    if "V" in states:
        states.remove("V")
        states.update(f"v{i}" for i in range(32))
    return ",".join(sorted(states))


@pytest.mark.parametrize("bits,total,vector_forms", [(32, 553, 371), (64, 562, 375)])
def test_extension_inventory(bits: int, total: int, vector_forms: int) -> None:
    profiles = {}
    cases = set()
    for line in lines("riscv_extensions.txt"):
        width, arch, encoding, relocation, reads, writes, assembly = line.split(" ", 6)
        if width not in (str(bits), "both"):
            continue
        if arch not in profiles:
            profiles[arch] = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
        isa = profiles[arch]
        raw = bytes.fromhex(encoding)
        mnemonic = assembly.split()[0]
        cases.add((arch, encoding))
        kind, targets = InstructionType.ARITHMETIC, "+"
        if mnemonic in ("cm.popret", "cm.popretz", "mnret"):
            kind, targets = InstructionType.RET, "-"
        elif mnemonic == "cm.jt":
            kind, targets = InstructionType.BRANCH, "?"
        elif mnemonic == "cm.jalt":
            kind, targets = InstructionType.CALL_INDIRECT, "*,+"
        check_encoding(isa, assembly, raw, Golden(raw, kind, targets, relocation, _states(reads), _states(writes)))
        inst = isa.disassemble(Image(raw), 0x1000)
        assert isa.can_encode(inst, inst.address)
        if relocation == "fixed":
            assert not isa.is_outlinable(inst) and not isa.can_reorder_across(inst), assembly
        for length in range(len(raw)):
            with pytest.raises(ValueError):
                isa.disassemble(Image(raw[:length]), 0x1000)
    assert len(cases) == total
    assert sum(arch == "gcv" for arch, _ in cases) == vector_forms


@pytest.mark.parametrize("bits", [32, 64])
def test_gnu_extension_encodings(bits: int, tmp_path: Path) -> None:
    # Older assemblers lack some of these mnemonics. The pinned inventory
    # above always exercises every form, independently of toolchain version.
    version = binutils("as", "--version").splitlines()[0].split()[-1]
    major, minor = (int(n) for n in version.split(".")[:2])
    batches = defaultdict(list)
    for line in lines("riscv_extensions.txt"):
        width, arch, encoding, _, _, _, assembly = line.split(" ", 6)
        if width in (str(bits), "both"):
            if (major, minor) < (2, 47) and arch != "gcv":
                continue
            batches[arch, len(encoding)].append((bytes.fromhex(encoding), assembly))
    for (arch, size), rows in batches.items():
        src, obj = tmp_path / "input.s", tmp_path / "input.o"
        src.write_text((".option norvc\n" if size == 8 else "") + "".join(f"{asm}\n" for _, asm in rows))
        binutils("as", f"-march=rv{bits}{arch}", "-mno-relax", "-o", str(obj), str(src))
        assert text_bytes(obj) == b"".join(raw for raw, _ in rows), arch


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
        flow = next(isa.decode_range(image, image.base, image.base + 4))
        assert (flow.type if flow else None) is kind
        gpu = isa._gpu_flow(image.base, int.from_bytes(raw, "little"), len(raw) | (3 << 8) if len(raw) == 4 else 2, 0)
        assert gpu == flow
        if flow:
            assert isa.decode_flows(image, image.base) == flow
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
    assert rv64.disassemble(image, image.base).context_dependent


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
    assert item.context_dependent and not isa.can_encode(item, image.base + 4)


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


@pytest.mark.parametrize("arch,encoding", [("i_zcmp", "42b8"), ("i_zclsd", "8061")])
def test_fixed_instruction_cannot_move_under_a_different_profile(arch, encoding):
    image = Image(bytes.fromhex(encoding))
    isa = create_isa("riscv32", march="rv32" + arch)
    item = isa.disassemble(image, image.base)
    other = create_isa("riscv32", march="rv32gc")
    assert not other.can_encode(item, item.address + 4)
    with pytest.raises(ValueError):
        other.relocate_instruction(item, item.address + 4)
