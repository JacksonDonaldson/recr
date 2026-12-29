"""Power ISA v3.1C Appendix H across both word sizes and ELF ABIs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from ir import Address, Instruction, InstructionType as Kind
from isa import create_isa
from isa.isa import DecodedFlow, ISA
from isa.powerpc.opcodes import OPCODES, lookup
from test.isa.manual_cases import BASE, Image, check_names, lines


INDEX = [line.split(maxsplit=4) for line in lines("power31.txt")]


def test_appendix_h() -> None:
    entries = {name: ref.split("/")[0] for ref, name, *_ in INDEX}
    assert Counter(entries.values()) == {"I": 1120, "II": 27, "III": 37}
    names = {asm.split()[0] for *_, asm in INDEX}
    assert len(names) == len(INDEX) == 1406
    for entry in entries:
        base = entry.split("[")[0]
        if entry.endswith("[l][a]"):
            variants = {"", "l", "a", "la"}
        else:
            variants = {"", entry[-2]} if "[" in entry else {""}
        assert {base + suffix for suffix in variants} <= names, entry
    assert len({name for _, name, _, raw, _ in INDEX if len(raw) == 16}) == 64
    check_names({entry.split("[")[0] for entry in entries}, {op.name for op in OPCODES})
    for index, left in enumerate(OPCODES):
        for right in OPCODES[index + 1:]:
            if (left.value > 0xffffffff) != (right.value > 0xffffffff):
                continue
            assert (left.value ^ right.value) & left.mask & right.mask, (left.name, right.name)


def _states(bits: int) -> dict[str, tuple[bool, str, str]]:
    groups = {}
    for line in lines("power31.states"):
        states, cases = line.split(" | ")
        width, placement, reads, writes = states.split()
        if width in ("both", str(bits)):
            for case in cases.split():
                assert case not in groups, case
                groups[case] = placement == "fixed", reads, writes
    return groups


def _expected_flow(name: str, length: int) -> DecodedFlow:
    following = Address.absolute(BASE + length)
    if name in ("b", "ba", "bl", "bla", "bc", "bca", "bcl", "bcla"):
        target = Address.absolute(64 if name.endswith("a") else BASE + 64)
        kind = Kind.CALL if "l" in name else Kind.BRANCH
        targets = (target,) if name in ("b", "ba") else (target, following)
    elif name in ("bcctr", "bclr", "bctar"):
        kind, targets = Kind.BRANCH, (Address.unknown_local(), following)
    elif name in ("bcctrl", "bclrl", "bctarl", "sc", "scv", "tw", "twi", "td", "tdi", "hashchk", "hashchkp"):
        kind, targets = Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), following)
    elif name in ("rfebb", "rfid", "hrfid", "urfid", "rfscv"):
        kind, targets = Kind.RET, ()
    else:
        kind = {"pnop": Kind.NOP, "addpcis": Kind.PC_RELATIVE}.get(name, Kind.ARITHMETIC)
        targets = (following,)
    return DecodedFlow(BASE, length, kind, targets)


def _assemble(tmp_path: Path, target: str, rows: list[list[str]]) -> bytes:
    source, obj = tmp_path / "all.s", tmp_path / "all.o"
    abi = 0 if target == "ppc32" else 1 if target == "elfv1" else 2
    code = [".text"]
    if abi:
        code.append(f".abiversion {abi}")
    for _, _, _, raw, asm in rows:
        # Recent CPU modes silently replace the original MFTB with MFSPR.
        if asm.startswith("mftb "):
            code.extend([".machine push", ".machine ppc", asm, ".machine pop"])
        elif target == "ppc64le" and asm.split()[0] in {"lmw", "stmw", "lswi", "lswx", "stswi", "stswx"}:
            # GNU as only accepts these mnemonics in big-endian mode.
            code.append(f".long 0x{raw}")
        else:
            code.append(asm)
        code.append(".balign 8")
    source.write_text("\n".join(code) + "\n")
    subprocess.run(["powerpc64-linux-gnu-as", "-a64" if abi else "-a32",
                    "-mlittle" if target == "ppc64le" else "-mbig", "-mpower10", "-many",
                    "-o", obj, source], check=True)
    with obj.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.header["e_flags"] & 3 == abi
        return elf.get_section_by_name(".text").data()


def _words(isa: ISA, *words: int) -> bytes:
    return b"".join(w.to_bytes(4, isa.byteorder) for w in words)


@pytest.mark.parametrize("target", ["ppc32", "elfv1", "ppc64", "ppc64le"])
def test_all_instructions(tmp_path: Path, target: str) -> None:
    isa = create_isa("ppc64" if target == "elfv1" else target)
    rows = [r for r in INDEX if isa.bits == 64 or r[2] == "both"]
    assert len(rows) == (1406 if isa.bits == 64 else 1273)
    assert len({r[1] for r in rows}) == (1184 if isa.bits == 64 else 1085)
    states = _states(isa.bits)
    check_names({r[-1].split()[0] for r in rows}, set(states))
    assert sum(not fixed for fixed, _, _ in states.values()) == (1353 if isa.bits == 64 else 1235)
    code = _assemble(tmp_path, target, rows)
    assert len(code) == 8 * len(rows)
    for index, (ref, entry, _, raw, asm) in enumerate(rows):
        data = _words(isa, *(int(raw[j:j + 8], 16) for j in range(0, len(raw), 8)))
        assert code[index * 8:index * 8 + len(data)] == data, (ref, asm)
    for index, (ref, entry, _, raw, asm) in enumerate(rows):
        name = asm.split()[0]
        assert lookup(int(raw, 16), isa.bits == 64).name == entry.split("[")[0], asm
        data = code[index * 8:index * 8 + len(raw) // 2]
        image = Image(data, BASE)
        try:
            item = isa.disassemble(image, BASE)
        except ValueError as error:
            pytest.fail(f"{target} rejected {ref} {asm} ({raw}): {error}")
        fixed, reads, writes = states[name]
        assert (",".join(r.name for r in item.depends_on) or "-") == reads, asm
        assert (",".join(r.name for r in item.modifies) or "-") == writes, asm
        assert item.context_dependent == fixed, asm
        destination = BASE + (65536 if name == "addpcis" else 8)
        assert isa.can_encode(item, destination) == (not fixed), asm
        if fixed:
            assert not isa.is_outlinable(item), asm
            with pytest.raises(ValueError):
                isa.required_length(item, destination)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, destination)
        else:
            assert isa.required_length(item, destination) == len(data)
            moved = isa.relocate_instruction(item, destination)
            assert moved == isa.disassemble(Image(moved.original_data, destination), destination), asm
            if name in ("b", "bc"):
                assert moved.flows_to[0] == item.flows_to[0]
            elif name != "addpcis":
                assert moved.original_data == data, asm
            assert isa.can_encode(moved, BASE) and isa.relocate_instruction(moved, BASE) == item, asm
        assert item.original_data == data and item.length == len(data), (ref, asm)
        flow = isa.decode_flows(image, BASE)
        assert flow == _expected_flow(name, len(data)), asm
        assert flow == DecodedFlow(BASE, len(data), item.type, tuple(item.flows_to)), asm
        assert isa.can_encode(item, BASE) and isa.required_length(item, BASE) == len(data)
        assert isa.relocate_instruction(item, BASE) == item
        for cut in range(len(data)):
            with pytest.raises(ValueError):
                isa.disassemble(Image(data[:cut], BASE), BASE)
    image = Image(code, BASE)
    end = BASE + len(code)
    assert list(isa.decode_range(image, BASE, end)) == list(ISA.decode_range(isa, image, BASE, end))
    assert list(isa.decode_control_flow_range(image, BASE, end)) == list(ISA.decode_control_flow_range(isa, image, BASE, end))


@pytest.mark.parametrize("target", ["ppc32", "ppc64", "ppc64le"])
def test_prefixed_boundaries(target: str) -> None:
    isa = create_isa(target)
    data = _words(isa, 0x0613FFFF, 0x3880FFF8)  # paddi r4,0,-8,1
    addr = BASE + 56
    image = Image(data, addr)
    item = isa.disassemble(image, addr)
    assert item.type is Kind.PC_RELATIVE
    assert {r.name for r in item.depends_on} == {"pc"}
    assert item.flows_to == [Address.absolute(addr + 8)]
    assert isa.fallthrough_target(item) == addr + 8
    assert list(isa.iter_address_references(image, addr, addr + 4, {addr - 8})) == [(addr, addr - 8)]
    assert isa.can_encode(item, addr - 4)
    assert isa.relocate_instruction(item, addr - 4).original_data == _words(isa, 0x0613FFFF, 0x3880FFFC)
    for bad in (addr + 2, addr + 4, -4, 1 << isa.bits):
        assert not isa.can_encode(item, bad)
        with pytest.raises(ValueError):
            isa.required_length(item, bad)
        with pytest.raises(ValueError):
            isa.relocate_instruction(item, bad)
    with pytest.raises(ValueError):
        isa.disassemble(Image(data, addr + 4), addr + 4)


@pytest.mark.parametrize("valid,invalid", [
    ((0x06100000, 0x38800004), (0x06100000, 0x38810004)),  # PC-relative RA
    ((0x06000000, 0x38800004), (0x06000000, 0x48800004)),  # wrong suffix
    ((0x07000000, 0x4C00012C), (0x07000000, 0x4E800020)),  # PNOP permits ISYNC
    ((0x07000000, 0x44000000), (0x07000000, 0x44000002)),  # unassigned suffix vs SC
    ((0x07000000, 0x7C010124), (0x07000000, 0x7C000124)),  # MTMSR with L=1 vs L=0
    ((0x07000000, 0x00000000), (0x07000000, 0x00000200)),  # attention
    ((0x7C8205E6,), (0x7C8305E6,)),  # DARN selector
    ((0x7C804154,), (0x7C804354,)),  # ADDEX carry selector
    ((0x7C980026,), (0x7C9C0026,)),  # MFOCRF selects exactly one field
    ((0x7C86448C,), (0x7C864C8C,)),  # LWAT function 8 vs 9
    ((0x7C863D8C,), (0x7C86458C,)),  # STWAT function 7 vs 8
    ((0x7C8644AA,), (0x7C8544AA,)),  # LSWI overwrites its address
    ((0xB8200000,), (0xB8000000,)),  # LMW includes r0
    ((0x7C2044AA,), (0x7C0044AA,)),  # LSWI includes r0
    ((0x7C86442A,), (0x7C84442A,)),  # LSWX overlaps RA
    ((0x7C86442A,), (0x7C86242A,)),  # LSWX overlaps RB
    ((0x7C8645A4,), (0x7C8045A4,)),  # HASHST with RA=0
    ((0x7C864564,), (0x7C804564,)),  # HASHCHKP with RA=0
    ((0x7C8A4224,), (0x7C8E4224,)),  # TLBIEL group invalidation
    ((0xE0860010,), (0xE0840010,)),  # LQ overlaps RA
    ((0x7C864228,), (0x7C862228,)),  # LQARX overlaps RB
    ((0xF8860006,), (0xF8A60006,)),  # STQ allows DS=1, requires even RS
    ((0xFC864004,), (0xFC874004,)),  # DADDQ requires register pairs
    ((0xFC864004,), (0xFC864804,)),  # odd FRB
    ((0xED8641D8,), (0xED8741D8,)),  # XVF64GER needs an even XA
    ((0xED8641D8,), (0xED8C41D8,)),  # XA must not alias ACC3
    ((0xED8641D8,), (0xED8661D8,)),  # XB must not alias ACC3
])
def test_operand_constraints(valid: tuple[int, ...], invalid: tuple[int, ...]) -> None:
    isa = create_isa("ppc64")
    isa.disassemble(Image(_words(isa, *valid), BASE), BASE)
    image = Image(_words(isa, *invalid), BASE)
    with pytest.raises(ValueError):
        isa.disassemble(image, BASE)
    with pytest.raises(ValueError):
        isa.decode_flows(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]


@pytest.mark.parametrize("target", ["ppc64", "ppc64le"])
def test_register_aliases_and_transfers(target: str) -> None:
    isa = create_isa(target)

    def decode(*words: int) -> Instruction:
        return isa.disassemble(Image(_words(isa, *words), BASE), BASE)

    # mtTAR r4 followed by bctar and bctarl with BO=20 (ignore CR/CTR).
    move = decode(0x7C8FCBA6)
    branch, call = decode(0x4E800460), decode(0x4E800461)
    assert move.modifies == branch.depends_on == [isa.state.spr(815)]
    assert branch.flows_to == [Address.unknown_local()]
    assert isa.fallthrough_target(branch) is None
    assert call.flows_to == [Address.unknown_nonlocal(), Address.absolute(BASE + 4)]
    assert isa.state.lr in call.modifies and isa.state.spr(815) in call.depends_on
    assert not isa.call_may_be_skipped(call) and isa.call_may_be_skipped(decode(0x4C860461))

    image = Image(_words(isa, 0x4E800461, 0x7C8802A6), BASE)  # bctarl / mflr r4
    assert list(isa.iter_address_references(image, BASE, BASE + 8, {BASE + 4})) == [(BASE + 4, BASE + 4)]

    # A high VSR bit in each of XT/XA/XB and a vector pair crossing into VS32+.
    add = decode(0xF0864107)
    assert {r.name for r in add.depends_on} == {"vs38", "vs40", "fpscr"}
    assert {r.name for r in add.modifies} == {"vs36", "fpscr"}
    assert decode(0x18A60000).modifies == list(isa.state.vector[36:38])
    assert decode(0x04000000, 0xCC86000C).modifies == [isa.state.vector[36]]
    matrix = decode(0x079000FC, 0xED8641D6)
    assert {r.name for r in matrix.depends_on} == {
        "fpscr", "vs12", "vs13", "vs14", "vs15", "vs38", "vs39", "vs40",
    }


@pytest.mark.parametrize("target", ["ppc32", "ppc64", "ppc64le"])
def test_constructed_addresses(target: str) -> None:
    isa = create_isa(target)
    # PADDI r4,0,-0x10004,1 then ADDI r4,r4,8. The suffix is itself a
    # legal ADDI, so scanning that word must not lose the PC-relative base.
    data = _words(isa, 0x0613FFFE, 0x3880FFFC, 0x38840008, 0x4CA00005, 0x38A50008)
    expected = [(BASE, BASE - 0x10004), (BASE + 8, BASE - 0xfffc),
                (BASE + 12, BASE + 0x10010), (BASE + 16, BASE + 0x10018)]
    targets = {value for _, value in expected}
    assert list(isa.iter_address_references(Image(data, BASE), BASE, BASE + len(data), targets)) == expected


def test_native_ppc32_profile() -> None:
    isa = create_isa("ppc32")
    for _, _, width, raw, asm in INDEX:
        if width == "64":
            with pytest.raises(ValueError, match="invalid PowerPC instruction"):
                isa.disassemble(Image(bytes.fromhex(raw), BASE), BASE)


@pytest.mark.parametrize("target", ["ppc64", "ppc64le"])
def test_displacement_load_references(target: str) -> None:
    isa = create_isa(target)
    # PC-relative PLD, PLXV with RA from LI, LQ and LXV with DQ offsets.
    data = _words(isa, 0x04100001, 0xE4800004, 0x38C01000, 0x06000000,
                  0x38860004, 0x04000000, 0xC8860010, 0xE0860020, 0xF4860039)
    image = Image(data, BASE)
    expected = [(BASE, BASE + 0x10004), (BASE + 12, 0x1004), (BASE + 20, 0x1010),
                (BASE + 28, 0x1020), (BASE + 32, 0x1030)]
    hits = list(isa.iter_address_references(image, BASE, BASE + len(data), {x[1] for x in expected}))
    assert all(pair in hits for pair in expected)
    load = isa.disassemble(image, BASE)
    assert load.type is Kind.PC_RELATIVE and load.length == 8
    assert {r.name for r in load.depends_on} == {"pc", "memory"}
    assert load.modifies == [isa.state.gpr[4]]


@pytest.mark.parametrize("target", ["ppc32", "ppc64", "ppc64le"])
def test_pnop_preserves_register_and_link_candidates(target: str) -> None:
    isa = create_isa(target)
    # PNOP's suffixes also decode as LI r4,0x3000 and MTLR r0 on direct
    # entry. Neither executes on the prefixed path.
    data = _words(isa, 0x38802000, 0x07000000, 0x38803000, 0x38840020,
                  0x48000005, 0x07000000, 0x7C0803A6, 0x7CA802A6)
    targets = {0x2020, 0x3020, BASE + 20}
    hits = isa.iter_address_references(Image(data, BASE), BASE, BASE + len(data), targets)
    assert list(hits) == [(BASE + 12, 0x2020), (BASE + 12, 0x3020), (BASE + 28, BASE + 20)]


@pytest.mark.parametrize("prefix,suffix", [
    (0x0790C0FF, 0xED864158), (0x0790C0FF, 0xED864150), (0x0790F0FF, 0xED864318),
])
def test_saturating_matrix_status(prefix: int, suffix: int) -> None:
    isa = create_isa("ppc64")
    for data in (_words(isa, suffix), _words(isa, prefix, suffix)):
        item = isa.disassemble(Image(data, BASE), BASE)
        assert "vscr" in {s.name for s in item.depends_on}
        assert "vscr" in {s.name for s in item.modifies}


@pytest.mark.parametrize("prefix", [0x07000000, 0x06000000])
def test_prefixed_address_combinations(prefix: int) -> None:
    isa = create_isa("ppc64")
    # PNOP + independently entered ORI, or PADDI + independently
    # entered ADDI. Each pair doubles the possible values of r4.
    words = [0x38800000, 0x60000000]
    for i in range(13):
        if prefix == 0x07000000:
            words.extend([prefix, 0x60840000 | (1 << i)])
        else:
            words.extend([prefix | (1 << i), 0x38840000])
    data = _words(isa, *words)
    image = Image(data, BASE)
    value = 4095 if prefix == 0x07000000 else 4095 << 16
    assert value in {v for _, v in isa.iter_address_references(image, BASE, BASE + len(data) - 8, {value})}
    with pytest.raises(ValueError, match="too many possible PowerPC base addresses"):
        list(isa.iter_address_references(image, BASE, BASE + len(data), {value}))


def test_ppc32_vsx_operations_move_without_entering_call_windows() -> None:
    isa = create_isa("ppc32")
    for word in (0x7C864698, 0xF0864410):  # lxvd2x and xxland
        item = isa.disassemble(Image(_words(isa, word), BASE), BASE)
        assert not item.context_dependent and isa.can_encode(item, BASE + 4)
        assert not isa.is_outlinable(item)
        assert isa.relocate_instruction(item, BASE + 4).original_data == item.original_data


@pytest.mark.parametrize("name", ["ppc32", "ppc64", "ppc64le"])
def test_pc_relative_prefixes(tmp_path: Path, name: str) -> None:
    isa = create_isa(name)
    rows = [r for r in INDEX if len(r[3]) == 16 and (r[1] == "paddi" or r[1].startswith(("pl", "pst")))]
    assert len(rows) == 25
    rows = [r for r in rows if isa.bits == 64 or r[2] == "both"]
    # GNU as supplies both encodings independently, including sign changes,
    # carries between the words and the two extreme signed D34 offsets.
    high = 1 << 33
    for before, after in ((8, -8), (-65540, 65540), (high - 9, high - 1), (-high + 8, -high)):
        cases = []
        for row in rows:
            mnemonic = row[1]
            for disp in (before, after):
                operands = f"4,0,{disp},1" if mnemonic == "paddi" else f"4,{disp}(0),1"
                cases.append([*row[:4], f"{mnemonic} {operands}"])
        data = _assemble(tmp_path, name, cases)
        for index, row in enumerate(rows):
            source, destination = BASE, BASE + before - after
            raw, expected = data[index * 16:index * 16 + 8], data[index * 16 + 8:index * 16 + 16]
            item = isa.disassemble(Image(raw, source), source)
            assert item.type is Kind.PC_RELATIVE and isa.state.pc in item.depends_on, row
            assert isa.can_encode(item, destination) and isa.required_length(item, destination) == 8
            moved = isa.relocate_instruction(item, destination)
            assert moved.original_data == expected, row
            assert moved == isa.disassemble(Image(expected, destination), destination)
            assert moved.flows_to == [Address.absolute(destination + 8)]
            target = (source + before) & ((1 << isa.bits) - 1)
            hits = isa.iter_address_references(Image(expected, destination), destination, destination + 8, {target})
            assert (destination, target) in list(hits)
            if isa.bits == 64 and after in (-high, high - 1):
                outside = destination + (8 if after < 0 else -8)
                assert not isa.can_encode(item, outside), row
                with pytest.raises(ValueError, match="out of range"):
                    isa.relocate_instruction(item, outside)


@pytest.mark.parametrize("name", ["ppc32", "ppc64", "ppc64le"])
def test_addpcis_relocation(tmp_path: Path, name: str) -> None:
    isa = create_isa(name)
    values = [-32768, -32767, -65, -1, 0, 1, 62, 63, 64, 32766, 32767]
    data = _assemble(tmp_path, name, [["", "", "", "", f"addpcis 31,{v}"] for v in values])
    words = {v: data[8 * i:8 * i + 4] for i, v in enumerate(values)}
    source = 0x80001234
    for imm, raw in words.items():
        item = isa.disassemble(Image(raw, source), source)
        assert not isa.is_outlinable(item)
        assert item.type is Kind.PC_RELATIVE and item.depends_on == [isa.state.pc]
        rejected = [source + 4, source - 4, source + 65532]
        for delta in (-1, 1):
            new_imm = imm - delta
            destination = source + delta * 65536
            if not -32768 <= new_imm <= 32767:
                if isa.bits == 64:
                    rejected.append(destination)
                    continue
                new_imm -= 65536 if new_imm > 0 else -65536
            if new_imm not in words:
                continue
            assert isa.can_encode(item, destination) and isa.required_length(item, destination) == 4
            moved = isa.relocate_instruction(item, destination)
            assert moved.original_data == words[new_imm]
            assert moved == isa.disassemble(Image(words[new_imm], destination), destination)
            target = (source + 4 + imm * 65536) & ((1 << isa.bits) - 1)
            hits = isa.iter_address_references(Image(moved.original_data, destination), destination,
                                               destination + 4, {target})
            assert list(hits) == [(destination, target)]
        for bad in rejected:
            assert not isa.can_encode(item, bad)
            with pytest.raises(ValueError):
                isa.required_length(item, bad)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, bad)


@pytest.mark.parametrize("number,read,write", [
    (256, True, True), (268, True, False), (269, True, False), (272, True, True),
    (275, True, True), (287, True, False), (815, True, True), (1023, False, False),
])
def test_spr_context(number: int, read: bool, write: bool) -> None:
    isa = create_isa("ppc64")
    for opcode, allowed in ((0x7C8002A6, read), (0x7C8002E6, read), (0x7C8003A6, write)):
        data = _words(isa, opcode | ((number & 31) << 16) | ((number >> 5) << 11))
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa.can_encode(item, BASE + 8) == allowed
        assert not isa.is_outlinable(item)


@pytest.mark.parametrize("word,noop", [
    (0x0C030001, True), (0x0C830001, False), (0x0C430000, True), (0x0C430001, False),
    (0x0823FFFF, True), (0x0823FFFE, False), (0x7C032008, True), (0x7C831808, False),
    (0x7D031808, True), (0x7D032008, False), (0x7F631888, True), (0x7FE31888, False),
])
def test_nontrapping_operands(word: int, noop: bool) -> None:
    isa = create_isa("ppc64")
    image = Image(_words(isa, word), BASE)
    item = isa.disassemble(image, BASE)
    assert item.type is (Kind.NOP if noop else Kind.CALL_INDIRECT)
    assert isa.decode_flows(image, BASE).type is item.type
    assert isa.can_encode(item, BASE + 8) == noop
    if noop:
        assert item.depends_on == item.modifies == []
        assert isa.relocate_instruction(item, BASE + 8).flows_to == [Address.absolute(BASE + 12)]


@pytest.mark.parametrize("number", [807, 808, 809, 810, 811, 812])
def test_reserved_noop_sprs(number: int) -> None:
    isa = create_isa("ppc64")
    for opcode in (0x7C8002A6, 0x7C8002E6, 0x7C8003A6):
        word = opcode | ((number & 31) << 16) | ((number >> 5) << 11)
        item = isa.disassemble(Image(_words(isa, word), BASE), BASE)
        noop = 808 <= number <= 811
        assert (item.type is Kind.NOP) == noop
        assert isa.can_encode(item, BASE + 4) == noop
        if noop:
            assert item.depends_on == item.modifies == []


@pytest.mark.parametrize("name", ["ppc32", "ppc64", "ppc64le"])
@pytest.mark.parametrize("words", [(0x4C600004,), (0x06100000, 0x38600008)])
def test_undefined_next_address(name: str, words: tuple[int, ...]) -> None:
    isa = create_isa(name)
    data = _words(isa, *words)
    last = (1 << isa.bits) - len(data)
    item = isa.disassemble(Image(data, last - 65536), last - 65536)
    assert isa.can_encode(item, last - 131072)
    assert not isa.can_encode(item, last)
    with pytest.raises(ValueError, match="undefined"):
        isa.relocate_instruction(item, last)
    at_end = isa.disassemble(Image(data, last), last)
    assert isa.can_encode(at_end, last)
    assert not isa.can_encode(at_end, last - 65536)


@pytest.mark.parametrize("spr", [8, 9, 815])
def test_indirect_suffix_target(spr: int) -> None:
    isa = create_isa("ppc64le")
    mtspr = 0x7C8003A6 | ((spr & 31) << 16) | ((spr >> 5) << 11)
    data = _words(isa, 0x06100000, 0x38800005, mtspr)
    assert (BASE + 8, BASE + 4) in isa.iter_address_references(Image(data, BASE), BASE, BASE + 12, {BASE + 4})


@pytest.mark.parametrize("word,width", [
    (0x88630003, 1), (0xA0630003, 2), (0x80630003, 4), (0xD8630003, 8),
    (0xBBC30003, 8), (0xE0830000, 16), (0xE4830000, 16), (0xE4830002, 8),
    (0xE4830003, 4), (0xE8830000, 8), (0xE8830002, 4), (0xF4830001, 16),
    (0xF8830000, 8), (0xF8830002, 16), (0x18830000, 32),
])
def test_materialized_access_span(word: int, width: int) -> None:
    isa = create_isa("ppc64")
    # ADDPCIS r3,0 stores BASE+4. Displacement-form operations use a
    # byte offset of 3, while the DS and DQ cases have zero displacement.
    data = _words(isa, 0x4C600004, word)
    targets = set(range(BASE, BASE + 44, 4))
    first = BASE + 4 + (3 if word >> 26 in range(32, 56) else 0)
    expected = set(range(BASE + 4, first + width, 4))
    for size in (4, 8):
        hits = isa.iter_data_references(Image(data, BASE), BASE, BASE + size, targets)
        assert {addr for _, addr, access in hits if access} == expected


@pytest.mark.parametrize("name", ["ppc32", "ppc64", "ppc64le"])
@pytest.mark.parametrize("words", [
    (0x06100000, 0x38600040, 0x88630001),  # PADDI / LBZ
    (0x4C600004, 0x06000000, 0x8863003C),  # ADDPCIS / PLBZ
    (0x06100000, 0x38600040, 0x06000000, 0x88630001),  # PADDI / PLBZ
    (0x06100000, 0x38600040, 0x7C6018AE),  # PADDI / LBZX
])
def test_consumer_across_prefix_split(name: str, words: tuple[int, ...]) -> None:
    isa = create_isa(name)
    raw = _words(isa, *words)
    target = BASE + 64
    for end in range(BASE + 4, BASE + len(raw) + 1, 4):
        hits = isa.iter_data_references(Image(raw, BASE), BASE, end, {target})
        assert any(access and addr == target and BASE <= source < end for source, addr, access in hits)
    truncated = Image(raw[:-1], BASE)
    assert not any(access for _, _, access in isa.iter_data_references(truncated, BASE, BASE + 4, {target}))


@pytest.mark.parametrize("index,access", [(0x7CA320AE, False), (0x7CA320EE, True)])
def test_indexed_update(index: int, access: bool) -> None:
    isa = create_isa("ppc64")
    # PADDI r3,0,16,1 / LI r4,-4 / LBZ[U]X r5,r3,r4 / LBZ r3,-12(r3)
    raw = _words(isa, 0x06100000, 0x38600010, 0x3880FFFC, index, 0x8863FFF4)
    hits = list(isa.iter_data_references(Image(raw, BASE), BASE, BASE + len(raw), {BASE, BASE + 12}))
    assert (BASE + 12, BASE + 12, True) in hits
    assert ((BASE + 16, BASE, True) in hits) == access


def test_indexed_alignment_and_limit() -> None:
    isa = create_isa("ppc64")
    # LVX loads the aligned vector containing the indexed byte address.
    data = _words(isa, 0x06100000, 0x3860000F, 0x7C8018CE)
    hits = list(isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {BASE, BASE + 16}))
    assert hits == [(BASE + 8, BASE, True)]
    # Independent suffix paths yield 64 values for r4. Combining two
    # 64-element sets is legal. A seventh prefix doubles each input.
    for n in (6, 7):
        words = [0x38800000, 0x60000000]
        for i in range(n):
            words.extend([0x07000000, 0x60840000 | (1 << i)])
        words.extend([0x7C852378, 0x7CC428AE])  # MR r5,r4 / LBZX r6,r4,r5
        data = _words(isa, *words)
        refs = isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {0})
        if n == 6:
            assert any(access for _, _, access in refs)
        else:
            with pytest.raises(ValueError, match="too many possible PowerPC index addresses"):
                list(refs)


@pytest.mark.parametrize("move", [0x7C6802A6, 0x7C6802E6])
def test_link_alias_memory_access(move: int) -> None:
    isa = create_isa("ppc64")
    raw = _words(isa, 0x48000005, move, 0x8863003C)
    hits = isa.iter_data_references(Image(raw, BASE), BASE, BASE + len(raw), {BASE + 64})
    assert list(hits) == [(BASE + 8, BASE + 64, True)]


def test_update_suffix_keeps_prefixed_base() -> None:
    isa = create_isa("ppc64")
    # PADDI / PLWA (LHZU on separate entry) / LBZ
    data = _words(isa, 0x06100000, 0x38600040, 0x04000000, 0xA4830010, 0x88630001)
    targets = {BASE + 64, BASE + 80}
    hits = isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), targets)
    assert {addr for source, addr, access in hits if source == BASE + 16 and access} == targets
    words = [0x38600000, 0x60000000]
    for i in range(13):
        words.extend([0x04000000, 0xA4830000 | (1 << i)])
    data = _words(isa, *words)
    with pytest.raises(ValueError, match="too many possible PowerPC base addresses"):
        list(isa.iter_address_references(Image(data, BASE), BASE, BASE + len(data), {0}))


@pytest.mark.parametrize("opcode,selector,offset,width", [
    (0x4AA, 8, 0, 8), (0x5AA, 0, 0, 32),  # LSWI / STSWI
    (0x21A, 8, 0, 16), (0x35A, 8, 0, 16),  # LXVL / STXVLL
    (0x48C, 16, 0, 4), (0x48C, 28, -4, 8), (0x4CC, 25, 0, 16),  # LWAT / LDAT
    (0x58C, 24, 0, 8), (0x5CC, 0, 0, 8),  # STWAT / STDAT
])
def test_base_only_access(opcode: int, selector: int, offset: int, width: int) -> None:
    isa = create_isa("ppc64")
    data = _words(isa, 0x06100000, 0x38C00040, 0x7C860000 | selector << 11 | opcode)
    targets = set(range(BASE + 56, BASE + 104, 4))
    hits = isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), targets)
    first = BASE + 64 + offset
    assert {target for _, target, access in hits if access} == set(range(first, first + width, 4))


@pytest.mark.parametrize("name", ["ppc32", "ppc64", "ppc64le"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("bypass", [False, True])
def test_loaded_base_lifetime(name: str, indexed: bool, bypass: bool) -> None:
    isa = create_isa(name)
    # PADDI r7,0,64,1 / [BEQ to consumer] / LD or LWZ r7,0(r6) /
    # unrelated LWZ / LBZ r3,0(r7) or LBZX r3,0,r7.
    load = 0xE8E60000 if isa.bits == 64 else 0x80E60000
    consumer = 0x7C6038AE if indexed else 0x88670000
    data = _words(isa, 0x06100000, 0x38E00040, 0x4182000C if bypass else 0x60000000,
                  load, 0x810A001C, consumer)
    target = BASE + 64
    hits = list(isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {target}))
    assert (BASE, target, False) in hits
    assert ((BASE + 20, target, True) in hits) == bypass


@pytest.mark.parametrize("word", [0x80E70000, 0xE8E70000])
def test_load_into_own_base(word: int) -> None:
    isa = create_isa("ppc64")
    data = _words(isa, 0x06100000, 0x38E00040, word, 0x88670000)
    hits = list(isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {BASE + 64}))
    assert hits == [(BASE, BASE + 64, False), (BASE + 8, BASE + 64, True)]


def test_branch_join_across_load_and_gap() -> None:
    isa = create_isa("ppc64")
    # LI r7,64 / BEQ to second BEQ / LI r7,80 / BEQ to LBZ / LD r7,0(r6).
    data = _words(isa, 0x38E00040, 0x41820008, 0x38E00050, 0x41820008, 0xE8E60000, 0x88670004)
    for end in (BASE + 20, BASE + 24):
        hits = isa.iter_data_references(Image(data, BASE), BASE, end, {68, 84})
        assert list(hits) == [(end - 4, 68, True), (end - 4, 84, True)]
    # No pending branch state can cross an unmapped word.
    words = [(BASE, 0x38E00040), (BASE + 4, 0x41820008), (BASE + 12, 0x88670004)]
    assert not list(isa._constructions(words, {68}))


@pytest.mark.parametrize("name", ["ppc32", "ppc64", "ppc64le"])
@pytest.mark.parametrize("spr", [8, 9, 815])
def test_branch_join_adjacent_consumer(name: str, spr: int) -> None:
    isa = create_isa(name)
    mtspr = 0x7D8003A6 | ((spr & 31) << 16) | ((spr >> 5) << 11)
    # LI r12,0x5679 / BEQ to MTSPR / LI r12,0x6789 / MTSPR spr,r12
    data = _words(isa, 0x39805679, 0x41820008, 0x39806789, mtspr)
    for end in (BASE + 12, BASE + 16):
        hits = isa.iter_data_references(Image(data, BASE), BASE, end, {0x5678, 0x6788})
        assert list(hits) == [(end - 4, 0x5678, False), (end - 4, 0x6788, False)]


def test_branch_join_register_copy() -> None:
    isa = create_isa("ppc64")
    # LI r7,64 / MR r8,r7 / BEQ / LI r7,80 / BNE to the same join.
    # The PNOP suffix, entered separately, would copy an unknown r9 to r7.
    data = _words(isa, 0x38E00040, 0x7CE83B78, 0x4182000C, 0x38E00050, 0x40820004,
                  0x07000000, 0x61270000, 0x88670004, 0x88680004)
    hits = isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {68, 84})
    assert list(hits) == [(BASE + 28, 68, True), (BASE + 28, 84, True), (BASE + 32, 68, True)]


def test_branch_join_limit() -> None:
    isa = create_isa("ppc64")
    # Each branch can independently bypass an ADDI, doubling the set.
    words = [0x38E00000]
    for i in range(12):
        words.extend((0x41820008, 0x38E70000 | (1 << i)))
    data = _words(isa, *words, 0x88672000)  # LBZ r3,8192(r7)
    targets = {8192, 8193, 12287}
    hits = isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), targets)
    assert list(hits) == [(BASE + 100, target, True) for target in sorted(targets)]
    data = _words(isa, *words, 0x41820008, 0x38E71000, 0x88672000)
    with pytest.raises(ValueError, match="too many possible PowerPC base addresses"):
        list(isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {8192}))


def test_base_restore_only_for_ambiguous_paths() -> None:
    isa = create_isa("ppc64")
    for replacement in (0x60000000, 0x38E00001):
        # A control transfer can end the linear path, but a new LI has
        # already replaced the older address for the subsequent scan.
        data = _words(isa, 0x06100000, 0x38E00040, 0xE8E60000, replacement, 0x4E800020, 0x88670000)
        hits = list(isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {BASE + 64}))
        assert ((BASE + 20, BASE + 64, True) in hits) == (replacement == 0x60000000)
    # A PNOP suffix can be entered separately. The PNOP path leaves r7 intact.
    data = _words(isa, 0x06100000, 0x38E00040, 0x07000000, 0xE8E60000, 0x88670000)
    hits = list(isa.iter_data_references(Image(data, BASE), BASE, BASE + len(data), {BASE + 64}))
    assert (BASE + 16, BASE + 64, True) in hits
