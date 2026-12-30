"""GNU-assembled RISC-V fixtures with independent state and relocation oracles."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
import re

import pytest
import yaml

from ir import Address, InstructionType, StateSpaceKind
from isa import create_isa
from isa.isa import DecodedFlow
from isa.sleigher.sla import OP_INT_AND, SlaSpec
from test.isa.riscv_assembly import assemble, binutils, text_bytes
from test.isa.riscv_manual import parcel_references


@dataclass(frozen=True)
class Image:
    data: bytes
    base: int = 0x1000
    gp: int | None = None

    def read(self, address: int, length: int) -> bytes:
        offset = address - self.base
        if offset < 0 or offset + length > len(self.data):
            raise ValueError("unmapped")
        return self.data[offset:offset + length]

    def symbol_address(self, name: str) -> int | None:
        assert name == "__global_pointer$"
        return self.gp

    def mapped_ranges(self) -> list[tuple[int, int]]:
        return [(self.base, len(self.data))]

    def image_revision(self) -> int:
        return 0


@dataclass(frozen=True)
class Effects:
    asm: str
    writes: str
    reads: str
    relocated_asm: str | None = None


_BASE = (
    Effects("lui a0,0x12345", "a0", ""),
    Effects("auipc a0,0xfffff", "a0", "", "auipc a0,0xffffe"),
    Effects("srai a0,a1,7", "a0", "a1"),
    Effects("andi a0,a1,-31", "a0", "a1"),
    Effects("add zero,a0,a1", "", "a0 a1"),
    Effects("addi a7,zero,-1", "a7", ""),
    Effects("addi zero,zero,0", "", ""),
    Effects("lb a0,12(gp)", "a0", "gp ram"),
    Effects("lhu a0,-112(s0)", "a0", "s0 ram"),
    Effects("lw zero,4(sp)", "", "sp ram"),
    Effects("sw a0,-2048(a7)", "ram", "a0 a7"),
    Effects("sb zero,2047(zero)", "ram", ""),
    Effects("flw fa0,8(a5)", "fa0", "a5 ram"),
    Effects("fld ft11,-2048(a5)", "ft11", "a5 ram"),
    Effects("fsw fs11,2047(sp)", "ram", "fs11 sp"),
    Effects("fsd fa1,-8(sp)", "ram", "fa1 sp"),
    Effects("fsgnj.d fa0,fa1,fa2", "fa0", "fa1 fa2"),
    Effects("fclass.s a0,fa1", "a0", "fa1"),
    Effects("fclass.d a0,fa1", "a0", "fa1"),
    Effects("fmv.w.x fa0,a1", "fa0", "a1"),
    Effects("csrrw a0,mscratch,a1", "a0 csreg", "a1 csreg"),
    Effects("csrrw zero,mscratch,a1", "csreg", "a1"),
    Effects("csrrs a0,mscratch,zero", "a0", "csreg"),
    Effects("csrrc a0,mscratch,a1", "a0 csreg", "a1 csreg"),
    Effects("csrrwi zero,mscratch,3", "csreg", ""),
    Effects("csrsi mscratch,3", "csreg", "csreg"),
    Effects("csrrci a0,mscratch,0", "a0", "csreg"),
    Effects("csrrci a0,mscratch,31", "a0 csreg", "csreg"),
    Effects("c.nop", "", ""),
    Effects("c.li a0,-10", "a0", ""),
    Effects("c.addi s0,-11", "s0", "s0"),
    Effects("c.lui a0,0xfffea", "a0", ""),
    Effects("c.addi4spn a0,sp,256", "a0", "sp"),
    Effects("c.addi16sp sp,-128", "sp", "sp"),
    Effects("c.slli a0,31", "a0", "a0"),
    Effects("c.srli a0,31", "a0", "a0"),
    Effects("c.srai a0,31", "a0", "a0"),
    Effects("c.andi a0,-32", "a0", "a0"),
    Effects("c.add a0,t3", "a0", "a0 t3"),
    Effects("c.mv a0,t3", "a0", "t3"),
    Effects("c.and a0,a1", "a0", "a0 a1"),
    Effects("c.lw a0,76(a1)", "a0", "a1 ram"),
    Effects("c.sw a0,124(a1)", "ram", "a0 a1"),
    Effects("c.lwsp a0,140(sp)", "a0", "sp ram"),
    Effects("c.swsp a0,144(sp)", "ram", "a0 sp"),
    Effects("c.fld fa0,248(a1)", "fa0", "a1 ram"),
    Effects("c.fldsp ft11,504(sp)", "ft11", "sp ram"),
    Effects("c.fsd fa1,248(a1)", "ram", "fa1 a1"),
    Effects("c.fsdsp fa0,488(sp)", "ram", "fa0 sp"),
)

_RV64 = (
    Effects("addiw a0,a1,-2048", "a0", "a1"),
    Effects("ld a0,8(tp)", "a0", "tp ram"),
    Effects("lwu a0,-8(a1)", "a0", "a1 ram"),
    Effects("sd a0,2040(a1)", "ram", "a0 a1"),
    Effects("c.addiw a0,-8", "a0", "a0"),
    Effects("c.addw a0,a1", "a0", "a0 a1"),
    Effects("c.subw a0,a1", "a0", "a0 a1"),
    Effects("c.ld a0,248(a1)", "a0", "a1 ram"),
    Effects("c.ldsp t6,504(sp)", "t6", "sp ram"),
    Effects("c.sd a0,248(a1)", "ram", "a0 a1"),
    Effects("c.sdsp a0,504(sp)", "ram", "a0 sp"),
    Effects("c.slli a0,63", "a0", "a0"),
    Effects("c.srli a0,63", "a0", "a0"),
    Effects("c.srai a0,63", "a0", "a0"),
    Effects("fmv.d.x ft11,a1", "ft11", "a1"),
)

_RV32 = (
    Effects("c.flw fa0,124(a1)", "fa0", "a1 ram"),
    Effects("c.flwsp ft11,252(sp)", "ft11", "sp ram"),
    Effects("c.fsw fa1,124(a1)", "ram", "fa1 a1"),
    Effects("c.fswsp fa0,252(sp)", "ram", "fa0 sp"),
)

_INTEGER = (
    *(Effects(f"{mnemonic} a0,a1,-2048", "a0", "a1")
      for mnemonic in ("addi", "slti", "sltiu", "xori", "ori", "andi")),
    *(Effects(f"{mnemonic} a0,a1,a2", "a0", "a1 a2")
      for mnemonic in ("mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu")),
)
_INTEGER_WORD = (
    *(Effects(f"{mnemonic} a0,a1,31", "a0", "a1") for mnemonic in ("slliw", "srliw", "sraiw")),
    *(Effects(f"{mnemonic} a0,a1,a2", "a0", "a1 a2") for mnemonic in (
        "addw", "subw", "sllw", "srlw", "sraw", "mulw", "divw", "divuw", "remw", "remuw",
    )),
)

_AMO_OPS = ("add", "xor", "and", "or", "min", "max", "minu", "maxu", "swap")
_RESERVATION = "RESERVE RESERVE_ADDRESS RESERVE_LENGTH"


def _atomic_effects(width: str) -> tuple[Effects, ...]:
    return (
        Effects(f"lr.{width}.aq a0,(a1)", f"a0 {_RESERVATION}", "a1 ram"),
        Effects(f"sc.{width}.rl a0,a2,(a1)", f"a0 ram {_RESERVATION}", f"a1 a2 {_RESERVATION}"),
        *(Effects(f"amo{op}.{width}{order} a0,a2,(a1)", "a0 ram", "a1 a2 ram")
          for op in _AMO_OPS for order in ("", ".aq", ".rl", ".aqrl")),
        Effects(f"amoadd.{width} zero,a2,(a1)", "ram", "a1 a2 ram"),
        Effects(f"amoswap.{width} a0,zero,(a1)", "a0 ram", "a1 ram"),
    )


_ROUNDING = ("rne", "rtz", "rdn", "rup", "rmm", "dyn")
_FLOAT = (
    *(Effects(f"f{op}.{fmt} fa0,fa1,fa2,{rm}", "fa0 csreg", "fa1 fa2 csreg")
      for fmt in ("s", "d") for op in ("add", "sub", "mul", "div") for rm in _ROUNDING),
    *(Effects(f"f{op}.{fmt} fa0,fa1,fa2,fa3,rne", "fa0 csreg", "fa1 fa2 fa3 csreg")
      for fmt in ("s", "d") for op in ("madd", "msub", "nmadd", "nmsub")),
    *(Effects(f"fsqrt.{fmt} fa0,fa1,dyn", "fa0 csreg", "fa1 csreg") for fmt in ("s", "d")),
    *(Effects(f"f{op}.{fmt} a0,fa1,fa2", "a0 csreg", "fa1 fa2 csreg")
      for fmt in ("s", "d") for op in ("eq", "lt", "le")),
    *(Effects(f"fcvt.s.d ft11,fs11,{rm}", "ft11 csreg", "fs11 csreg") for rm in _ROUNDING),
    Effects("fcvt.d.s ft11,fs11", "ft11 csreg", "fs11 csreg"),
    Effects("fcvt.w.s zero,fa1,dyn", "csreg", "fa1 csreg"),
    Effects("fcvt.s.w fa0,zero,dyn", "fa0 csreg", "csreg"),
)


def _integer_float_conversions(int_formats: tuple[str, ...]) -> tuple[Effects, ...]:
    # Exact 32-bit integer to double conversions take no rounding operand in GNU assembly.
    rounding_operands = tuple(f",{mode}" for mode in _ROUNDING)
    return (
        *(Effects(f"fcvt.{integer}.{fp} a0,ft11,{rm}", "a0 csreg", "ft11 csreg")
          for integer in int_formats for fp in ("s", "d") for rm in _ROUNDING),
        *(Effects(f"fcvt.s.{integer} ft11,a7,{rm}", "ft11 csreg", "a7 csreg")
          for integer in int_formats for rm in _ROUNDING),
        *(Effects(f"fcvt.d.{integer} ft11,a7{rm}", "ft11 csreg", "a7 csreg")
          for integer in int_formats
          for rm in (("",) if integer in ("w", "wu") else rounding_operands)),
    )


_GPRS = (
    "zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 "
    "s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6"
).split()

# Sweep every architectural field value with different source and destination
# register indices so a swapped operand field cannot accidentally pass.
_ALU = ("add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and")
_REGISTER_SWEEP = tuple(
    Effects(
        f"{mnemonic} {rd},{rs1},{rs2}", "" if rd == "zero" else rd,
        " ".join(r for r in (rs1, rs2) if r != "zero"),
    )
    for mnemonic in _ALU
    for i, rd in enumerate(_GPRS)
    for rs1, rs2 in [(_GPRS[(i + 7) % 32], _GPRS[(i + 13) % 32])]
)

_MEMORY_SWEEP = tuple(
    Effects(
        f"{mnemonic} {reg},{offset}({base})",
        ("" if reg == "zero" else reg) if load else "ram",
        " ".join(name for name in (base, "ram" if load else reg) if name != "zero"),
    )
    for mnemonic in ("lb", "lbu", "lh", "lhu", "lw", "sb", "sh", "sw")
    for load in [mnemonic.startswith("l")]
    for i, reg in enumerate(_GPRS)
    for base in [_GPRS[(i + 5) % 32]]
    for offset in (-2048, -1, 0, 2047)
)

_COMPRESSED_SWEEP = tuple(
    Effects(f"{mnemonic} {rd},{rs2}", rd, f"{rd} {rs2}")
    for mnemonic in ("c.and", "c.or", "c.xor", "c.sub")
    for rd in _GPRS[8:16]
    for rs2 in _GPRS[8:16]
)


@pytest.fixture(scope="module", params=[32, 64])
def backend(request):
    return create_isa(f"riscv{request.param}")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory, backend):
    xlen = backend.xlen
    shifts = tuple(
        Effects(f"{mnemonic} a0,a1,{xlen - 1}", "a0", "a1")
        for mnemonic in ("slli", "srli", "srai")
    )
    width_specific = _RV32 if xlen == 32 else (
        _RV64 + _INTEGER_WORD + _atomic_effects("d") + _integer_float_conversions(("l", "lu"))
    )
    expected = (
        _BASE + _INTEGER + _FLOAT + _atomic_effects("w") + _integer_float_conversions(("w", "wu"))
        + shifts + width_specific + _REGISTER_SWEEP + _MEMORY_SWEEP + _COMPRESSED_SWEEP
    )

    def source(instructions: Iterable[str]) -> str:
        return "\n".join(
            f".option {'rvc' if asm.startswith('c.') else 'norvc'}\ncase_{index}:\n{asm}"
            for index, asm in enumerate(instructions)
        )

    obj = assemble(tmp_path_factory.mktemp("riscv"), xlen, source(row.asm for row in expected))
    listing = binutils("objdump", "-d", "-M", "no-aliases", str(obj))
    # GNU's instruction boundaries come from the encoded object independently.
    records = re.findall(r"^\s*([0-9a-f]+):\s+([0-9a-f]{4,8})\s+\S+", listing, re.M)
    assert len(records) == len(expected)
    cases = tuple(
        (row, int(offset, 16), len(encoding) // 2)
        for row, (offset, encoding) in zip(expected, records)
    )
    image = Image(text_bytes(obj))
    shift = 0x1000
    relocated_source = source(row.relocated_asm or row.asm for row in expected)
    relocated = assemble(tmp_path_factory.mktemp("riscv-relocated"), xlen, f".org {shift}\n{relocated_source}")
    return cases, image, Image(text_bytes(relocated)[shift:], image.base + shift)


def test_corpus_state_and_flow(backend, corpus):
    cases, image, _ = corpus
    for row, offset, length in cases:
        address = image.base + offset
        actual = backend.disassemble(image, address)
        assert actual.original_data == image.read(address, length), row.asm
        assert actual.length == length, row.asm
        assert {s.name for s in actual.modifies} == set(row.writes.split()), row.asm
        assert {s.name for s in actual.depends_on} == set(row.reads.split()), row.asm
        for state in actual.modifies + actual.depends_on:
            if state.name in _GPRS or state.name == "RESERVE_ADDRESS":
                assert state.kind is StateSpaceKind.REGISTER and state.size == backend.pointer_size
            elif state.name.startswith("f"):
                assert state.kind is StateSpaceKind.REGISTER and state.size == 8
            elif state.name in ("RESERVE", "RESERVE_LENGTH"):
                assert state.kind is StateSpaceKind.REGISTER and state.size == 1
            else:
                assert state.kind is StateSpaceKind.MEMORY and state.size == 1
        kind = InstructionType.ARITHMETIC
        if row.asm in ("addi zero,zero,0", "c.nop"):
            kind = InstructionType.NOP
        elif row.asm.startswith("auipc "):
            kind = InstructionType.PC_RELATIVE
        following = Address.absolute(address + length)
        assert actual.type is kind and actual.flows_from == [], row.asm
        assert actual.flows_to == [following], row.asm
        assert backend.decode_flows(image, address) == DecodedFlow(address, length, kind, (following,))


def test_corpus_relocation_matches_assembler(backend, corpus):
    cases, original, expected = corpus
    assert len(original.data) == len(expected.data)
    for row, offset, length in cases:
        instruction = backend.disassemble(original, original.base + offset)
        address = expected.base + offset
        assert backend.can_encode(instruction, address), row.asm
        assert backend.required_length(instruction, address) == length, row.asm
        moved = backend.relocate_instruction(instruction, address)
        assert moved.original_data == expected.read(address, length), row.asm
        assert moved.flows_to == [Address.absolute(address + length)], row.asm
        assert moved == backend.disassemble(expected, address), row.asm


def test_corpus_rejects_every_proper_prefix(backend, corpus):
    cases, image, _ = corpus
    for row, offset, length in cases:
        address = image.base + offset
        for truncated in range(length):
            partial = Image(image.read(address, truncated), address)
            with pytest.raises(ValueError):
                backend.disassemble(partial, address)
            with pytest.raises(ValueError):
                backend.decode_flows(partial, address)


_INVALID = {
    "c-unimp": "0000",
    "c-addi4spn-zero-immediate": "0400",
    "c-addi16sp-zero-immediate": "0161",
    "c-lui-zero-immediate": "8165",
    "c-lwsp-zero-destination": "0240",
    "c-jr-zero-source": "0280",
    "c-word-reserved-function": "419c",
    "48-bit-length": "1f0000000000",
    "64-bit-length": "3f00000000000000",
    "80-bit-length": "7f000000000000000000",
    "reserved-length": "ffffffff",
    "load-reserved-width": "03750500",
    "store-reserved-width": "23d0a500",
    "slli-reserved-upper-immediate": "13950540",
    "srli-reserved-upper-immediate": "13d50510",
    "lr-nonzero-rs2": "2fa5c510",
    "amo-reserved-width": "2f95c500",
    "amo-reserved-function": "2fa5c528",
    "csr-reserved-function": "73c50534",
}
for name, word, fields in (
    ("jalr-funct3", 0x000580E7, range(1, 8)),
    ("branch-funct3", 0x00B50063, (2, 3)),
    ("fdiv-s-rounding", 0x18C58553, (5, 6)),
    ("fdiv-d-rounding", 0x1AC58553, (5, 6)),
    ("fcvt-w-s-rounding", 0xC0058553, (5, 6)),
    ("fcvt-s-w-rounding", 0xD0058553, (5, 6)),
):
    for field in fields:
        _INVALID[f"{name}-{field}"] = (word | (field << 12)).to_bytes(4, "little").hex()


@pytest.mark.parametrize("encoding", _INVALID.values(), ids=_INVALID.keys())
def test_invalid_encodings(backend, encoding):
    image = Image(bytes.fromhex(encoding))
    with pytest.raises(ValueError):
        backend.disassemble(image, image.base)
    with pytest.raises(ValueError):
        backend.decode_flows(image, image.base)


@pytest.mark.parametrize("xlen,encoding", [
    pytest.param(32, "8215", id="rv32-c-slli-shift-32"),
    pytest.param(32, "0190", id="rv32-c-srli-shift-32"),
    pytest.param(32, "0194", id="rv32-c-srai-shift-32"),
    pytest.param(32, "019c", id="rv32-c-subw"),
    pytest.param(32, "13950502", id="rv32-slli-shift-32"),
    pytest.param(32, "03b50500", id="rv32-ld"),
    pytest.param(32, "23b0a500", id="rv32-sd"),
    pytest.param(32, "2fb5c500", id="rv32-amoadd-d"),
    pytest.param(64, "0260", id="rv64-c-ldsp-zero-destination"),
    pytest.param(64, "0520", id="rv64-c-addiw-zero-destination"),
])
def test_encoding_valid_only_at_other_xlen(xlen: int, encoding: str) -> None:
    image = Image(bytes.fromhex(encoding))
    backend = create_isa(f"riscv{xlen}")
    with pytest.raises(ValueError):
        backend.disassemble(image, image.base)
    with pytest.raises(ValueError):
        backend.decode_flows(image, image.base)
    other = create_isa("riscv64" if xlen == 32 else "riscv32")
    assert other.disassemble(image, image.base).length == len(image.data)
    assert other.decode_flows(image, image.base).length == len(image.data)


@pytest.mark.parametrize("encoding", ["3ba5c500", "1b950502"], ids=["op32-funct3", "slliw-shift-32"])
def test_reserved_rv64_word_encodings(encoding: str) -> None:
    image = Image(bytes.fromhex(encoding))
    backend = create_isa("riscv64")
    with pytest.raises(ValueError):
        backend.disassemble(image, image.base)
    with pytest.raises(ValueError):
        backend.decode_flows(image, image.base)


@pytest.mark.parametrize("funct3", [2, 3, 4, 6, 7])
def test_rv64_op_imm_32_fields(funct3: int) -> None:
    """RV64I and B 1.0 use only funct3 000, 001 and 101 for OP-IMM-32."""
    backend = create_isa("riscv64")
    for imm in (0, 31, 32, 0x7ff, 0x800, 0xc9a, 0xfff):
        # ADDIW s4,s0,imm. Changing funct3 alone must reject even a
        # previously decoded instruction offered to the encoder.
        base = imm << 20 | 8 << 15 | 20 << 7 | 0x1b
        valid = Image(base.to_bytes(4, "little"))
        item = backend.disassemble(valid, valid.base)
        assert item.type is InstructionType.ARITHMETIC
        assert [s.name for s in item.depends_on] == ["s0"]
        assert [s.name for s in item.modifies] == ["s4"]
        dest = valid.base + 4
        assert backend.can_encode(item, dest) and backend.required_length(item, dest) == 4
        assert backend.relocate_instruction(item, dest).original_data == valid.data
        invalid = Image((base | funct3 << 12).to_bytes(4, "little"))
        with pytest.raises(ValueError):
            backend.disassemble(invalid, invalid.base)
        with pytest.raises(ValueError):
            backend.decode_flows(invalid, invalid.base)
        assert list(backend.decode_range(invalid, invalid.base, invalid.base + 1)) == [None]
        malformed = replace(item, original_data=invalid.data)
        for pc in (valid.base, dest):
            assert not backend.can_encode(malformed, pc)
            with pytest.raises(ValueError):
                backend.required_length(malformed, pc)
            with pytest.raises(ValueError):
                backend.relocate_instruction(malformed, pc)


def test_same_bytes_different_xlen():
    image = Image(bytes.fromhex("8525"))  # RV32 C.JAL, RV64 C.ADDIW a1,1
    assert create_isa("riscv32").disassemble(image, image.base).type is InstructionType.CALL
    word = create_isa("riscv64").disassemble(image, image.base)
    assert word.type is InstructionType.ARITHMETIC
    assert [state.name for state in word.modifies] == ["a1"]


@pytest.mark.parametrize(
    "encoding,kind,targets",
    [
        ("ef000001", InstructionType.CALL, [0x1010, 0x1004]),
        ("ef020001", InstructionType.CALL, [0x1010, 0x1004]),
        ("6f030001", InstructionType.BRANCH, [0x1010]),
        ("e310b5fe", InstructionType.BRANCH, [0x0FE0, 0x1004]),
        ("8280", InstructionType.RET, []),
        ("8282", InstructionType.RET, []),
        ("67800200", InstructionType.RET, []),
        ("8285", InstructionType.BRANCH, [Address.unknown_local()]),
        ("8295", InstructionType.CALL_INDIRECT, [Address.unknown_nonlocal(), 0x1002]),
        ("e7003501", InstructionType.CALL_INDIRECT, [Address.unknown_nonlocal(), 0x1004]),
        ("67003001", InstructionType.BRANCH, [0x12]),
        ("73000000", InstructionType.CALL_INDIRECT, [Address.unknown_nonlocal(), 0x1004]),
        ("0290", InstructionType.CALL_INDIRECT, [Address.unknown_nonlocal(), 0x1002]),
        ("73002030", InstructionType.RET, []),
    ],
)
def test_control_flow(backend, encoding, kind, targets):
    image = Image(bytes.fromhex(encoding))
    expected = tuple(t if isinstance(t, Address) else Address.absolute(t) for t in targets)
    actual = backend.decode_flows(image, image.base)
    assert actual == DecodedFlow(image.base, len(image.data), kind, expected)
    instruction = backend.disassemble(image, image.base)
    assert instruction.type is kind and list(expected) == instruction.flows_to


def test_abi_transfer_state(backend):
    image = Image(bytes.fromhex("8295"))
    call = backend.disassemble(image, image.base)
    writes = {state.name for state in call.modifies}
    reads = {state.name for state in call.depends_on}
    assert {"a0", "fa0", "t0", "ra", "ram", "csreg"} <= writes
    assert not {"sp", "s0", "s11", "gp", "tp", "zero"} & writes
    assert {"a0", "a7", "fa0", "fa7", "sp", "a1", "ram"} <= reads
    ret = backend.disassemble(Image(bytes.fromhex("8282")), 0x1000)
    assert {state.name for state in ret.depends_on} == {"t0"}


@pytest.mark.xfail(strict=True, reason="Ghidra 12.2 C.JALR P-code omits the target low-bit mask")
def test_pinned_ghidra_compressed_jalr_masks_target(backend):
    data = bytes.fromhex("8295")
    resolved = backend.spec.resolve(data, backend.context)
    assert resolved is not None
    assert backend.spec.mnemonic(resolved) == "c.jalr"
    assert OP_INT_AND in {op.opcode for op, _ in backend.spec._semantic_ops(resolved)}


@pytest.mark.xfail(strict=True, reason="Ghidra 12.2 FCLASS.S omits its GPR destination")
def test_pinned_ghidra_fclass_models_destination(backend):
    image = Image(bytes.fromhex("539505e0"))
    resolved = backend.spec.resolve(image.data, backend.context)
    flow = backend.decode_flows(image, image.base)
    writes, _ = SlaSpec._compute_state_effects(
        backend.spec, image.data, flow, resolved, image.base,
    )
    assert {state.name for state in writes} == {"a0"}


def test_vector_register_groups_are_conservative(backend, tmp_path):
    obj = assemble(tmp_path, backend.xlen, "vadd.vv v10,v12,v11", "v")
    image = Image(text_bytes(obj))
    instruction = backend.disassemble(image, image.base)
    assert {s.name for s in instruction.modifies} == {"csreg", *(f"v{i}" for i in range(32))}
    assert instruction.modifies == instruction.depends_on
    assert backend.can_encode(instruction, image.base + 2)
    assert backend.relocate_instruction(instruction, image.base + 2).original_data == image.data
    assert not backend.is_outlinable(instruction) and not backend.can_reorder_across(instruction)


def test_atomic_instructions_are_rewrite_barriers(backend, tmp_path):
    cases = _atomic_effects("w")
    if backend.xlen == 64:
        cases += _atomic_effects("d")
    source = "\n".join(row.asm for row in cases)
    obj = assemble(tmp_path, backend.xlen, source)
    image = Image(text_bytes(obj))
    for index, row in enumerate(cases):
        instruction = backend.disassemble(image, image.base + index * 4)
        assert not backend.can_reorder_across(instruction), row.asm
        assert not backend.is_outlinable(instruction), row.asm


_DIRECT_BRANCHES = (
    *((f"{mnemonic} a0,a1,", 0x00B50063 | funct3 << 12, 4096, True)
      for mnemonic, funct3 in (("beq", 0), ("bne", 1), ("blt", 4), ("bge", 5), ("bltu", 6), ("bgeu", 7))),
    ("jal zero,", 0x006F, 1048576, False),
    ("jal ra,", 0x00EF, 1048576, True),
    ("jal t0,", 0x02EF, 1048576, True),
    ("c.beqz a0,", 0xC101, 256, True),
    ("c.bnez a1,", 0xE181, 256, True),
    ("c.j", 0xA001, 2048, False),
    ("c.jal", 0x2001, 2048, True),
)


@pytest.mark.parametrize(
    "xlen,asm,word,reach,fallthrough",
    [
        pytest.param(xlen, asm, word, reach, fallthrough, id=f"rv{xlen}-{asm.strip(',').replace(' ', '-')}")
        for xlen in (32, 64) for asm, word, reach, fallthrough in _DIRECT_BRANCHES
        if xlen == 32 or asm != "c.jal"
    ],
)
def test_relocation_against_gnu_assembler(
    tmp_path: Path, xlen: int, asm: str, word: int, reach: int, fallthrough: bool,
) -> None:
    backend = create_isa(f"riscv{xlen}")
    compressed = asm.startswith("c.")
    length = 2 if compressed else 4
    mode = "rvc" if compressed else "norvc"
    image = Image(word.to_bytes(length, "little"), 0x400000)
    instruction = backend.disassemble(image, image.base)
    kind = InstructionType.CALL if asm in ("jal ra,", "jal t0,", "c.jal") else InstructionType.BRANCH
    assert instruction.type is kind
    for displacement in (-reach, -2, 2, 4, reach - 2):
        origin = image.base - displacement
        obj = assemble(tmp_path, xlen, f".option {mode}\n{asm} .{displacement:+d}")
        linked = tmp_path / "fixture.elf"
        binutils(
            "ld", "-m", f"elf{xlen}lriscv", "--no-relax",
            f"-Ttext={origin:#x}", "-e", "0", "-o", str(linked), str(obj),
        )
        expected = Image(text_bytes(linked), origin)
        targets = [Address.absolute(image.base)]
        if fallthrough and displacement != length:
            targets.append(Address.absolute(origin + length))
        assert backend.decode_flows(expected, origin) == DecodedFlow(origin, length, kind, tuple(targets))
        retargeted = backend.set_instruction_target(instruction, Address.absolute(image.base + displacement))
        assert retargeted.original_data == expected.data
        assert retargeted.flows_to == [Address.absolute(target.value + displacement) for target in targets]
        if kind is InstructionType.CALL and displacement == length:
            # This placement would make a normal return re-enter the callee.
            assert not backend.can_encode(instruction, origin)
            with pytest.raises(ValueError):
                backend.required_length(instruction, origin)
            with pytest.raises(ValueError):
                backend.relocate_instruction(instruction, origin)
            continue
        assert backend.can_encode(instruction, origin)
        assert backend.required_length(instruction, origin) == length
        relocated = backend.relocate_instruction(instruction, origin)
        assert relocated.original_data == expected.data
        assert relocated.type is kind and relocated.flows_to == targets

    for displacement in (-reach - 2, reach):
        origin = image.base - displacement
        assert not backend.can_encode(instruction, origin)
        with pytest.raises(ValueError):
            backend.relocate_instruction(instruction, origin)
        with pytest.raises(ValueError):
            backend.required_length(instruction, origin)
        with pytest.raises(ValueError):
            backend.set_instruction_target(instruction, Address.absolute(image.base + displacement))
    assert not backend.can_encode(instruction, image.base + 1)
    with pytest.raises(ValueError):
        backend.set_instruction_target(instruction, Address.absolute(image.base + 1))
    with pytest.raises(ValueError):
        backend.set_instruction_target(instruction, Address.unknown_nonlocal())


def test_auipc_relocation(backend):
    origin = 0x1280
    image = Image(bytes.fromhex("1735ffff"), origin)  # AUIPC a0,-13 pages
    instruction = backend.disassemble(image, origin)
    assert instruction.type is InstructionType.PC_RELATIVE
    assert backend.can_encode(instruction, origin + 0x2000)
    assert backend.required_length(instruction, origin + 0x2000) == 4
    relocated = backend.relocate_instruction(instruction, origin + 0x2000)
    assert relocated.original_data == bytes.fromhex("1715ffff")
    assert relocated.flows_to == [Address.absolute(origin + 0x2004)]
    assert not backend.can_encode(instruction, origin + 2)
    with pytest.raises(ValueError):
        backend.set_instruction_target(instruction, Address.absolute(origin))


def test_rv32_flow_wraps_at_xlen():
    image = Image(bytes.fromhex("ef008000"), 0xFFFFFFFC)
    decoded = create_isa("riscv32").decode_flows(image, image.base)
    assert decoded.flows_to == (Address.absolute(4), Address.absolute(0))


def test_range_parity_and_pointer_widths(backend):
    # C 2.0, Tables for Quadrants 0 and 1, and the J-type immediate.
    # The high halfword of JAL is itself C.ADDI4SPN with nzuimm=128.
    image = Image(bytes.fromhex("ff0100ef0000010100"), 0x1001)
    start, end = image.base, image.base + len(image.data)
    expected = {
        0x1002: DecodedFlow(0x1002, 2, InstructionType.NOP, (Address.absolute(0x1004),)),
        0x1004: DecodedFlow(0x1004, 4, InstructionType.CALL, (Address.absolute(0x1014), Address.absolute(0x1008))),
        0x1006: DecodedFlow(0x1006, 2, InstructionType.ARITHMETIC, (Address.absolute(0x1008),)),
        0x1008: DecodedFlow(0x1008, 2, InstructionType.NOP, (Address.absolute(0x100a),)),
    }
    for address, flow in expected.items():
        assert backend.decode_flows(image, address) == flow
    assert list(backend.decode_range(image, start, end)) == [expected.get(pc) for pc in range(start, end)]
    assert backend.try_interpret_as_pointer(image, end - 4) == {Address.absolute(0x00010100)}
    assert backend.try_interpret_as_pointer(image, end - 3) == set()


@pytest.mark.parametrize("mixed_widths", [False, True])
def test_batched_pointer_scan_matches_scalar_at_range_boundaries(backend, mixed_widths):
    wide = 0x1234567800002000
    image = Image(b"\x7f" + wide.to_bytes(8, "little") + (0x3000).to_bytes(4, "little"))
    targets = {0x2000, 0x3000} | ({wide} if mixed_widths else set())
    matches = {(0x1001, 0x2000), (0x1009, 0x3000)}
    if mixed_widths and backend.pointer_size == 8:
        matches.add((0x1001, wide))
    for start, end in ((0x1000, 0x100D), (0x1000, 0x100A), (0x0FFF, 0x1003)):
        expected = {(pc, pointer) for pc, pointer in matches if start <= pc < end}
        assert {(pc, p.value) for pc in range(start, end)
                for p in backend.try_interpret_as_pointer(image, pc) if p.value in targets} == expected
        found = list(backend.iter_pointer_references(image, start, end, targets))
        assert sorted(found) == sorted(expected)


def test_batched_decode_skips_malformed_forms_and_reads_across_scan_end(backend):
    # The 48-bit prefix, zero parcels and trailing byte are invalid.
    # ADDI x0,x0,0 and JAL x1,. are the only two valid instruction starts.
    image = Image(bytes.fromhex("1f0013000000ef00000013"))
    starts = {
        0x1002: DecodedFlow(0x1002, 4, InstructionType.NOP, (Address.absolute(0x1006),)),
        0x1006: DecodedFlow(0x1006, 4, InstructionType.CALL, (Address.absolute(0x1006), Address.absolute(0x100a))),
    }
    for pc in range(0x0fff, 0x100b):
        if pc in starts:
            assert backend.decode_flows(image, pc) == starts[pc]
        else:
            with pytest.raises(ValueError):
                backend.decode_flows(image, pc)
    for start, end in ((0x1000, 0x100B), (0x1000, 0x1008), (0x0FFF, 0x1003)):
        assert list(backend.decode_range(image, start, end)) == [starts.get(pc) for pc in range(start, end)]


def test_targeted_control_flow_scan_matches_full_decode(backend):
    image = Image(bytes.fromhex("63040000 6700c0ff ef004000 01a0 1f00"))
    far = (1 << (backend.pointer_size * 8)) - 4
    assert list(backend.iter_control_flow_references(
        image, 0x1000, 0x1010, {0x1004, 0x1008, 0x100C, far},
    )) == [(0x1000, 0x1008), (0x1000, 0x1004), (0x1004, far), (0x100C, 0x100C)]

    # Visit every possible first parcel, including reserved encodings and
    # starts of four-byte instructions.
    corpus = b"".join(word.to_bytes(2, "little") for word in range(1 << 16))
    image = Image(corpus)
    targets = {0, far, *range(image.base, image.base + len(corpus), 46)}
    for start, end in (
        (image.base, image.base + len(corpus) - 1),
        (image.base + 1, image.base + 0x800),
        (image.base - 1, image.base + 16),
    ):
        found = list(backend.iter_control_flow_references(image, start, end, targets))
        expected = [(pc, target) for pc in range(max(start + (start & 1), image.base), end, 2)
                    for target in parcel_references(corpus[pc - image.base:pc - image.base + 4],
                                                    pc, backend.pointer_size * 8)
                    if target in targets]
        assert found == expected


def test_riscv_pipeline_keeps_materialized_addresses(tmp_path, backend):
    from binary.binary import Binary
    from codezip import main
    from input_parser import parse_re_file
    from uplifter import Uplifter

    obj = assemble(tmp_path, backend.xlen, """
        .global _start
        .option norvc
    _start:
    high:
        auipc t1,%pcrel_hi(callback)
        addi t2,zero,7
    low:
        addi a0,t1,%pcrel_lo(high)
        jalr ra,a0,0
    absolute_hi:
        lui t1,%hi(absolute_target)
    absolute_low:
        jalr ra,t1,%lo(absolute_target)
        addi a0,zero,0
        addi a7,zero,93
        ecall
    startup_end:
        .option rvc
        .p2align 6
    callback:
        c.jr ra
    callback_end:
        .p2align 6
    absolute_target:
        c.jr ra
    absolute_target_end:
        .p2align 6
    unused:
        c.jr ra
    unused_end:
    """)
    path = tmp_path / "fixture.elf"
    binutils("ld", "-m", f"elf{backend.xlen}lriscv", "--no-relax", "-e", "_start", "-o", str(path), str(obj))
    image = Binary(path)
    entries = {name: image.symbol_address(name) for name in ("_start", "callback", "absolute_target", "unused")}
    assert all(entries.values())
    export = tmp_path / "fixture.xml"
    ranges = []
    for name, address in entries.items():
        end = image.symbol_address("startup_end" if name == "_start" else f"{name}_end")
        ranges.append(
            f'<FUNCTION NAME="{name}" ENTRY_POINT="ram:{address:x}">'
            f'<ADDRESS_RANGE START="ram:{address:x}" END="ram:{end - 1:x}"/>'
            '</FUNCTION>'
        )
    export.write_text(
        '<PROGRAM><PROCESSOR NAME="RISCV" '
        f'LANGUAGE_PROVIDER="RISCV:LE:{backend.xlen}:default:gcc"/>'
        f'<FUNCTIONS>{"".join(ranges)}</FUNCTIONS></PROGRAM>'
    )
    parsed = parse_re_file(str(export))
    uplifter = Uplifter(parsed.isa, image)
    for function in parsed.functions:
        uplifter.uplift_function(function)
    uplifter.build_xrefs()
    for name, site in (("callback", "low"), ("absolute_target", "absolute_low")):
        function = uplifter.function_map[Address.absolute(entries[name])]
        assert Address.absolute(image.symbol_address(site)) in [ref.from_ for ref in function.incoming_references]

    output, receipt = tmp_path / "output.elf", tmp_path / "receipt.yaml"
    assert main([str(path), str(export), "-o", str(output), "--receipt", str(receipt)]) == 0
    unused = entries["unused"]
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [{"address": unused, "length": 2, "permissions": "rx"}],
    }
    patched = bytearray(path.read_bytes())
    offset = image.virtual_to_file(unused)
    patched[offset:offset + 2] = b"\xff\xff"
    assert output.read_bytes() == patched


def test_reference_scan_recovers_stripped_gp_and_an_odd_indirect_target(tmp_path, backend):
    obj = assemble(tmp_path, backend.xlen, """
        .option norvc
        auipc gp,1
        addi gp,gp,32
        jalr zero,ra,0
        addi a0,gp,64
        .option rvc
        c.lui s0,0x8
        c.addi s0,19
        c.jr s0
    """)
    # Prepend a byte in the mapped image and start the scan at the odd address.
    image = Image(b"\xff" + text_bytes(obj), 0x0FFF)
    refs = set(backend.iter_address_references(image, image.base, 0x1016, {0x2060, 0x8012}))
    assert (0x100C, 0x2060) in refs
    assert (0x1014, 0x8012) in refs


def test_gp_initializer_requires_complete_aligned_pair(tmp_path, backend):
    from isa.riscv.references import global_pointer_values

    pair = text_bytes(assemble(tmp_path, backend.xlen, ".option norvc\nlui gp,0x80000\naddi gp,gp,32"))
    mask = (1 << backend.xlen) - 1
    assert global_pointer_values(Image(pair), mask) == {(-0x80000000 + 32) & mask}
    assert not global_pointer_values(Image(pair, base=0x1001), mask)
    assert not global_pointer_values(Image(pair[:-1]), mask)
    assert not global_pointer_values(Image(pair[4:]), mask)


def test_cached_jalr_flow_uses_a_fixed_target_and_moving_fallthrough(tmp_path, backend):
    obj = assemble(tmp_path, backend.xlen, ".option norvc\njalr ra,260(zero)")
    data = text_bytes(obj)
    for base, targets in ((0x100, (0x104,)), (0x200, (0x104, 0x204)), (0x100, (0x104,))):
        flow = backend.decode_flows(Image(data, base), base)
        assert flow.type is InstructionType.CALL_INDIRECT
        assert flow.flows_to == tuple(map(Address.absolute, targets))


def test_native_reference_scan_preserves_memory_and_gp_results(tmp_path, backend):
    from isa.riscv import native_references, references

    obj = assemble(tmp_path, backend.xlen, """
        .option norvc
        auipc gp,0
        addi gp,gp,64
        lw a0,0(gp)
        addi a0,a0,3
        sw a0,4(gp)
        jalr zero,a0,0
        .option rvc
        c.lui s0,0x8
        c.addi s0,19
        c.jr s0
        .org 64
        .word -4, 0
    """)
    image = Image(b"\xff" + text_bytes(obj), 0x0FFF)
    mask = (1 << backend.xlen) - 1
    targets = frozenset({0x1040, 0x1044, 0x8012, 0x8013, mask, mask - 1, mask - 3})
    gp = references.global_pointer_values(image, mask)
    assert gp == {0x1040}
    expected = set(references._scan(
        image, memoryview(image.data), image.base, image.base + len(image.data),
        targets, backend.xlen, gp,
    ))
    native = native_references.scan(image, image.data, image.base, targets, backend.xlen, gp)
    assert native is not None
    assert len(native) == len(set(native))
    assert set(native) == expected
    assert {(0x1008, 0x1040), (0x1008, mask - 3), (0x1010, 0x1044), (0x1014, mask - 1)} <= expected


@pytest.mark.parametrize("count", [128, 129])
def test_native_reference_scan_defers_excess_gp_candidates(monkeypatch, count):
    from isa.riscv import native_references, references

    # JALR zero,0(gp) can reach every base from the later AUIPC + ADDI pairs.
    jump = bytes.fromhex("67800100")
    image = Image(jump + bytes.fromhex("97010000 93810100") * count)
    targets = frozenset(range(image.base + 4, image.base + len(image.data), 8))
    assert native_references.library() is not None
    gp = references.global_pointer_values(image, (1 << 64) - 1)
    assert gp == targets
    expected = {(image.base, target) for target in targets}
    native = native_references.scan(image, jump, image.base, targets, 64, gp)
    if count == 128:
        assert native is not None and set(native) == expected
    else:
        assert native is None
    monkeypatch.setattr(references, "_NATIVE_MIN_BYTES", 0)
    assert set(references.scan(image, image.base, image.base + 4, targets, 64, gp)) == expected

    # The upper parcel of ADDI is also C.MV a0,gp. Joining both streams
    # must keep the later JALR zero,0(a0) as a reference source.
    code = Image(bytes.fromhex("13050e85 67000500"))
    hits = references.scan(code, code.base, code.base + 8, targets, 64, gp)
    assert {target for source, target in hits if source == code.base + 4} == targets


@pytest.mark.parametrize("gap", [0, 2])
def test_native_reference_load_spans_adjacent_regions(tmp_path, gap):
    from binary.raw import RawBinary, Region
    from isa.riscv import native_references

    # lw a0,0(gp) reads a negative word split between two regions.
    code = bytes.fromhex("03a50100")
    path = tmp_path / "image.bin"
    path.write_bytes(code + bytes.fromhex("78 56 34 f2"))
    binary = RawBinary(path, [Region(0x1000, 0, 4, 5), Region(0x2000, 4, 2, 4), Region(0x2002 + gap, 6, 2, 4)])
    target = 0xfffffffff2345678
    updated = 0xffffffffff345678
    targets = {0x2000, target, updated}
    cache = native_references.ImageCache()
    gp = frozenset({0x2000})
    result = native_references.scan(binary, code, 0x1000, targets, 64, gp, cache)
    assert result is not None
    expected = {(0x1000, 0x2000)}
    assert set(result) == (expected if gap else expected | {(0x1000, target)})

    binary.write(0x2002 + gap, b"\x34\xff")
    result = native_references.scan(binary, code, 0x1000, targets, 64, gp, cache)
    assert result is not None
    assert set(result) == (expected if gap else expected | {(0x1000, updated)})


@pytest.mark.parametrize("memory,write", [("lw a0,68(a1)", False), ("sw a0,68(a1)", True)])
def test_moving_auipc_preserves_following_memory_address(tmp_path, backend, memory, write):
    obj = assemble(tmp_path, backend.xlen, f".option norvc\nauipc a1,2\n{memory}")
    image = Image(text_bytes(obj))
    upper = backend.disassemble(image, image.base)
    memory_bytes = image.data[4:]
    target = 0x3044  # 0x1000 + (2 << 12) + 68
    new_address = image.base + 0x1000
    assert backend.can_encode(upper, new_address)
    moved = backend.relocate_instruction(upper, new_address)
    moved_image = Image(moved.original_data + memory_bytes, new_address)
    for source in (image, moved_image):
        references = backend.iter_address_references(
            source, source.base, source.base + len(source.data), {target},
        )
        assert (source.base + 4, target) in references
        instruction = backend.disassemble(source, source.base + 4)
        effects = instruction.modifies if write else instruction.depends_on
        assert "ram" in {state.name for state in effects}
