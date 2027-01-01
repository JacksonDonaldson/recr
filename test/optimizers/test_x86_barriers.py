"""Intel SDM vol. 3A §§10.2.5, 10.3, vol. 1 §§3.3.7, 8.1, 10.2.3 and vol. 2 flag effects."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest
import unicorn
from unicorn import x86_const as x86

from binary.elf import ELF
from binary.raw import RawBinary, Region
from ir import Address, FreeSpace, Function
from optimizers import outliner
from test.isa.intel_extensions import extensions
from uplifter import Uplifter


SITES = (0x1000, 0x1100, 0x1200)
SHARED = 0x3000
ADDITIONS = bytes.fromhex("83c001 83c002 83c003")
# Only the second common instruction and the three additions must cross
# the gap. At the other two sites the gap is a MOV to a disjoint register.
# Each site has a unique final ADD.
STORE, LOAD = "c70701000000", "8b06"
SET, ADDSS = "b801000000", "f30f58c1"
MOV = "bb03000000"
MOVD = "660f6ec7"  # XMM0 <- EDI


def _lift(tmp_path: Path, name: str, programs: list[bytes]) -> tuple[RawBinary, Uplifter]:
    path = tmp_path / "ordering.bin"
    path.write_bytes(b"".join(p.ljust(256, b"\0") for p in programs).ljust(0x2100, b"\0"))
    binary = RawBinary(path, [Region(0x1000, 0, 0x2100, 5)])
    up = Uplifter(name, binary)
    functions = [Function(f"f{i}", pc - 0x1000, pc, len(programs[i])) for i, pc in enumerate(SITES)]
    up.isa.prepare_disassembly(binary, functions)
    for fn in functions:
        up.uplift_function(fn, require_terminator=True)
    up.build_xrefs()
    return binary, up


def _execute(name: str, image: bytes, pc: int) -> tuple[int, list[str]]:
    """Observe rounding and program order. Unicorn cannot prove inter-core ordering."""
    cpu, sp, ip, width = _machine(name, image)
    cpu.reg_write(x86.UC_X86_REG_EDI, 0x4100)
    cpu.reg_write(x86.UC_X86_REG_ESI, 0x4200)
    cpu.reg_write(x86.UC_X86_REG_CR4, 0x600)
    # 1 + 2**-24 is exactly halfway between two adjacent binary32 values.
    cpu.reg_write(x86.UC_X86_REG_XMM0, 0x3f800000)
    cpu.reg_write(x86.UC_X86_REG_XMM1, 0x33800000)
    cpu.reg_write(x86.UC_X86_REG_MXCSR, 0x1f80)  # nearest, ties to even
    cpu.mem_write(0x4100, b"\x80\x5f\0\0")       # toward +infinity
    trace = []

    def record(uc: unicorn.Uc, address: int, size: int, _: object) -> None:
        trace.append(uc.mem_read(address, size).hex())

    cpu.hook_add(unicorn.UC_HOOK_CODE, record)
    cpu.emu_start(pc, 0x4f00, count=24)
    assert cpu.reg_read(ip) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
    return cpu.reg_read(x86.UC_X86_REG_XMM0), trace


@pytest.mark.parametrize("name,first,gap,last,safe", [
    (name, first, gap, last, safe) for name in ("x86", "x86_64")
    for first, gap, last, safe in (
        # SDM vol. 2A, ENDBR32/64. A second landing pad can be inside a function.
        (SET, "f30f1efb" if name == "x86" else "f30f1efa", ADDSS, False),
        (SET, "2ef30f1efb" if name == "x86" else "2ef30f1efa", ADDSS, False),
        (STORE, "0faef0", LOAD, False), (STORE, MOV, LOAD, True),  # MFENCE
        ("8b87cc000000", "0faee8", LOAD, False), ("8b87cc000000", MOV, LOAD, True),  # LFENCE
        (STORE, "0faef8", "8906", False), (STORE, MOV, "8906", True),  # SFENCE
        (STORE, "0f08", LOAD, False), (STORE, "0f09", LOAD, False),  # INVD, WBINVD
        (STORE, "0fa2", LOAD, False), (STORE, "0f01e8", LOAD, False),  # CPUID, SERIALIZE
        ("bf01000000", "0f22da", LOAD, False), ("bf01000000", MOV, LOAD, True),  # MOV CR3
        # XGETBV(1) can observe whether SSE state is still initial.
        ("bf01000000", "0f01d0", MOVD, False), ("bf01000000", MOV, MOVD, True),
        (SET, "0fae17", ADDSS, False), (SET, "0fae1f", ADDSS, False),  # LDMXCSR, STMXCSR
        (SET, "c5f8ae17", ADDSS, False), (SET, "c5f8ae1f", ADDSS, False),
        (SET, "f30f58dc", ADDSS, False),  # ADDSS xmm3, xmm4 can set sticky exception flags
        (SET, "0f57d2", ADDSS, True),     # XORPS xmm2, xmm2
        (SET, MOV, ADDSS, True),
        (SET, "f30f1ec9", ADDSS, False),  # RDSSPD ECX
        (SET, "0f38f90b", ADDSS, False),  # MOVDIRI [RBX], ECX
    )
] + [("x86_64", SET, gap, "d8c1", safe) for gap, safe in (
    ("d92f", False), ("d93f", False), ("9bd93f", False), (MOV, True),  # FADD, FLDCW or (F)STCW
)] + [("x86_64", SET, gap, ADDSS, False) for gap in (
    "c4e27b4b0c0a", "c4e26a5cc1", "c4e27849c0",  # TILELOADD, TDPBF16PS, TILERELEASE
)])
def test_gap_ordering(tmp_path: Path, name: str, first: str, gap: str, last: str, safe: bool) -> None:
    gaps = [bytes.fromhex(raw) for raw in (gap, "bb01000000", "bb02000000")]
    # Use ESI for the XGETBV family so EDX:EAX does not hide the missing
    # XINUSE dependency (SDM vol. 2C p. 5-573).
    reg = 0xc6 if last == MOVD else 0xc0
    additions = b"".join(bytes((0x83, reg, n)) for n in (1, 2, 3))
    ends = [bytes((0x83, reg, n, 0xc3)) for n in (0x10, 0x20, 0x30)]
    body = bytes.fromhex(first + last) + additions
    code = [bytes.fromhex(first) + mid + bytes.fromhex(last) + additions + end
            for mid, end in zip(gaps, ends, strict=True)]
    binary, up = _lift(tmp_path, name, code)
    original = binary.image_bytes()
    items = up.function_map[Address.absolute(SITES[0])].basic_blocks[0].instructions
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    for image in (original, binary.image_bytes()):
        for i, pc in enumerate(SITES):
            # Privileged operations and VEX control transfers are checked
            # structurally below. Exercise actual fence paths and rounding.
            if i == 0 and not safe and gap not in {"0faee8", "0faef0", "0faef8", "0fae17", "0fae1f", "f30f58dc"}:
                continue
            value, trace = _execute(name, image, pc)
            if last == ADDSS:
                assert value == (0x3f800001 if i == 0 and gap == "0fae17" else 0x3f800000)
            if i == 0 and not safe:
                assert trace[:3] == [first, gap, last]

    assert outliner.can_swap_instruction([items[2]], items[1], up.isa) is safe
    assert outliner.can_swap_instruction([items[1]], items[2], up.isa) is safe
    match, = result.selected_matches
    assert not match.is_tail and len(match.blocks) == (3 if safe else 2)
    assert binary.read(SHARED, len(body) + 1) == body + b"\xc3"
    for i, pc in enumerate(SITES):
        if i == 0 and not safe:
            assert binary.read(pc, len(code[i])) == code[i]
        else:
            call = b"\xe8" + (SHARED - pc - 5).to_bytes(4, "little")
            expected = call + gaps[i] + ends[i]
            assert binary.read(pc, len(expected)) == expected


@pytest.mark.parametrize("name,prefix,suffix", [
    ("x86", "f30f1eca", "8b42fc"), ("x86", "", "f30f1eca 8b42fc"),
    ("x86_64", "f3480f1eca", "488b42f8"), ("x86_64", "", "f3480f1eca 488b42f8"),
    ("x86_64", "f30f1eca", "488b42f8"), ("x86_64", "", "f30f1eca 488b42f8"),
] + [(name, prefix, suffix) for name in ("x86", "x86_64") for prefix, suffix in (
    ("0f38f603", "8b03"),  # WRSSD [RBX],EAX and a read through the same base
    ("f30fae37", "f30f01e8"),  # CLRSSBSY clears SSP before SETSSBSY
)])
def test_shadow_stack_outline_call(
    tmp_path: Path, name: str, prefix: str, suffix: str,
) -> None:
    """SDM vol. 2 CALL and RET. A popped shadow-stack slot retains its contents."""
    body = "83c101 83c102 83c103 83c104 83c105" if prefix == "0f38f603" else "83c301 83c302 83c303 83c304 83c305"
    programs = [bytes.fromhex(prefix + body + suffix + f"83c0{n} c3") for n in (10, 20, 30)]
    binary, up = _lift(tmp_path, name, programs)
    original = binary.image_bytes()
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    assert not result.selected_matches
    assert binary.image_bytes() == original
    for fn in up.function_map.values():
        block, = fn.basic_blocks
        start = int(bool(prefix))
        region = block, block.instructions, start, 5
        assert not up.isa.can_outline_region(fn, *region)
        assert up.isa._check_outline_regions({}, [region]) == [False]
        assert up.isa.contiguous_outline_limit(fn, block, start, start + 5) == start


@pytest.mark.parametrize("name,read,load", [
    ("x86", "f30f1eca", "8b42fc"), ("x86_64", "f3480f1eca", "488b42f8"),
])
@pytest.mark.parametrize("early", [True, False])
def test_shadow_stack_other_block(tmp_path: Path, name: str, read: str, load: str, early: bool) -> None:
    """The address can escape before the candidate or be recovered in its successor."""
    branch = bytes.fromhex("7501 90")
    prefix = bytes.fromhex(read) + branch if early else b""
    suffix = bytes.fromhex(load) if early else branch + bytes.fromhex(read + load)
    program = prefix + ADDITIONS + suffix + b"\xc3"
    _, up = _lift(tmp_path, name, [program] * 3)
    for fn in up.function_map.values():
        block = next(b for b in fn.basic_blocks if b.start_location.value == fn.start_address + len(prefix))
        assert not up.isa.can_outline_region(fn, block, block.instructions, 0, 3)


@pytest.mark.parametrize("bits,opcode", [
    (bits, case.data) for bits in (32, 64) for label, case in extensions(bits)
    if label.startswith(("RDSSP", "INCSSP", "WRSS", "WRUSS", "RSTORSSP", "SAVEPREVSSP", "SETSSBSY", "CLRSSBSY"))
])
def test_shadow_stack_nonlinking_tail(tmp_path: Path, bits: int, opcode: bytes) -> None:
    """Every explicit SSP interaction excludes CALL. A JMP preserves both stacks."""
    program = opcode + ADDITIONS + b"\xc3"
    binary, up = _lift(tmp_path, "x86" if bits == 32 else "x86_64", [program] * 3)
    for fn in up.function_map.values():
        block, = fn.basic_blocks
        assert not up.isa.can_outline_region(fn, block, block.instructions, 1, 3)
        assert up.isa.tail_context(fn)
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    match, = result.selected_matches
    assert match.is_tail
    for pc in SITES:
        assert binary.read(pc, len(opcode)) == opcode
        assert binary.read(pc + len(opcode), 1) == (b"\x83" if pc == SITES[1] else b"\xe9")


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("gap,whole,include", [
    ("0faef0", False, False), ("0fae17", False, False), ("0f01d1", False, False),
    ("0f22c0", True, False), ("0f22da", True, False), ("0f22e0", True, False),
    ("0f30", True, False), ("0f22d0", False, False), (MOV, False, True),
    ("0f01d4", True, False), ("0f78c1", False, False), ("0f79c1", False, False),
    ("0f01c6", True, False), ("b8900f01c6", False, True),  # WRMSRNS vs a MOV immediate.
    ("f30f09", False, False), ("f20f01e8", False, False), ("f20f01e9", False, False),
    ("b8900f01d4", False, True),   # VMFUNC bytes inside a MOV immediate.
    ("0f21e3", False, False), ("0f21eb", False, False),  # DR4/DR5 can raise #UD
    ("0f21f3", False, True), ("0f21fb", False, True),    # DR6/DR7
])
def test_barrier_and_shared_tail(
    tmp_path: Path, name: str, gap: str, whole: bool, include: bool,
) -> None:
    """A fetch-changing write excludes the function. Other barriers stop the shared suffix."""
    prefix = bytes.fromhex(SET + gap)
    tail = bytes.fromhex(LOAD) + ADDITIONS + b"\xc3"
    program = prefix + tail
    binary, up = _lift(tmp_path, name, [program] * 3)
    original = binary.image_bytes()
    for fn in up.function_map.values():
        block, = fn.basic_blocks
        assert up.isa.tail_context(fn) is not whole
        region = (block, block.instructions, 2, 4)
        assert up.isa.can_outline_region(fn, *region) is not whole
        assert up.isa._check_outline_regions({}, [region]) == [not whole]
        assert up.isa.contiguous_outline_limit(fn, block, 2, 6) == (2 if whole else 6)
        assert up.isa.outline_tail(block) == (0 if include else 2, 5)
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    if whole:
        assert not result.selected_matches and binary.image_bytes() == original
        return
    match, = result.selected_matches
    assert match.is_tail
    shared = program if include else tail
    assert match.common_length == len(shared) - 1
    # The central site retains the original tail. Neither neighbor
    # can reach it with a short jump (each is 256 bytes away).
    target = SITES[1] + (0 if include else len(prefix))
    assert binary.read(target, len(shared)) == shared
    for pc in SITES:
        if not include:
            assert binary.read(pc, len(prefix)) == prefix
            pc += len(prefix)
        if pc != target:
            branch = b"\xe9" + (target - pc - 5).to_bytes(4, "little", signed=True)
            assert binary.read(pc, 5) == branch


@pytest.mark.parametrize("entry", [0x1000, 0x1001, 0x1003])
def test_x87_loader_entry(tmp_path: Path, entry: int) -> None:
    """The ELF entry can select a different stream inside MOV EAX,imm32."""
    source, obj = tmp_path / "entry.s", tmp_path / "entry.o"
    script, path = tmp_path / "entry.ld", tmp_path / "image"
    # SDM vol. 2A FNSTENV [RDI] is D9 /6, followed here by RET.
    source.write_text(".text\nmov $0x90c337d9,%eax\nret\nfld1\nret\n")
    subprocess.run(["as", "--64", source, "-o", obj], check=True)
    # Keep the headers unmapped so e_entry cannot also act as a scanned pointer.
    script.write_text("PHDRS { code PT_LOAD FLAGS(5); } SECTIONS { . = 0x1000; .text : { *(.text) } :code }")
    subprocess.run(["ld", "-e", hex(entry), "-T", script, obj, "-o", path], check=True)
    image = ELF(path)
    assert image.loader_metadata.entry_points == {entry}
    assert image.read(0x1000, 9) == bytes.fromhex("b8 d937c390 c3 d9e8 c3")
    up = Uplifter("x86_64", image)
    up.uplift_function(Function("observer", -1, 0x1000, 6))
    writer = Function("writer", -1, 0x1006, 3)
    up.uplift_function(writer)
    fld = writer.basic_blocks[0].instructions[0]
    assert up.isa.can_encode(fld, 0x1006)
    assert up.isa.can_encode(fld, 0x2000) == (entry != 0x1001)


@pytest.mark.parametrize("prepare", [True, False])
@pytest.mark.parametrize("source,offset,saved", [
    ("jump", 4, True), ("jump", 3, True), ("jump", 2, True), ("pointer", 4, True),
    ("lea", 4, True), ("lea-split", 4, True), ("entry", 4, True), ("indirect", 4, True),
    ("long", 2, True), ("jump", 0, False), ("entry", 6, False), ("stop", 2, False),
])
def test_x87_alternate_entry(tmp_path: Path, prepare: bool, source: str, offset: int, saved: bool) -> None:
    """SDM vol. 1 §8.1.8 and vol. 2A FNSTENV. Another entry can expose a saved PC."""
    # FLD1 followed by seven changes of sign. The final FCHS records PC+14.
    body = bytes.fromhex("d9e8" + "d9e0" * 7 + "c3")
    # MOV RAX,imm64 contains NOP, a CS prefix, FNSTENV [RDI] and RET.
    # Executing MOV from the normal entry never interprets those bytes.
    observer = bytes.fromhex("48b8 902ed937c3909090" + ("ffe6" if source == "indirect" else "c3"))
    if source == "stop":
        observer = bytes.fromhex("48b8 90c3d937c3909090 c3")  # RET before FNSTENV
    elif source == "long":
        # At +2 a 15-byte MOV to FS:[EAX+EAX+0x90909000] ends just before
        # FNSTENV. At +16 B8 instead consumes the save in another MOV.
        observer = bytes.fromhex("48b8 64666748 c78400 00909090 909090b8 d937c390 c3")
    target = 0x1300 + offset
    if source == "jump":
        caller = b"\xe9" + (target - 0x1405).to_bytes(4, "little", signed=True)
    elif source.startswith("lea"):
        caller = b"\x48\x8d\x05" + (target - 0x1407).to_bytes(4, "little", signed=True) + b"\xff\xe0"
    elif source == "pointer":
        caller = b"\x48\xb8" + target.to_bytes(8, "little") + b"\xff\xe0"
    else:
        caller = b""

    path = tmp_path / "x87.bin"
    original = b"".join(p.ljust(256, b"\0") for p in [body] * 3 + [observer, caller]).ljust(0x2100, b"\0")
    path.write_bytes(original)
    regions = [Region(0x1000, 0, len(original), 5)]
    if source == "lea-split":
        regions = [Region(0x1000, 0, 0x403, 5), Region(0x1403, 0x403, len(original) - 0x403, 5)]
    binary = RawBinary(path, regions)
    if not caller and source != "indirect":
        binary.entry_points = frozenset({target})
    up = Uplifter("x86_64", binary)
    functions = [Function(f"f{i}", pc - 0x1000, pc, len(body)) for i, pc in enumerate(SITES)]
    functions.append(Function("observer", 0x300, 0x1300, len(observer)))
    if prepare:
        up.isa.prepare_disassembly(binary, functions)
    for function in functions:
        up.uplift_function(function, require_terminator=True)
    up.build_xrefs()
    item = functions[0].basic_blocks[0].instructions[7]
    assert item.address == 0x100e and item.original_data == bytes.fromhex("d9e0")
    # The original instruction boundaries are valid until the first write.
    assert up.isa.can_encode(item, SHARED) is not saved
    if saved:
        with pytest.raises(ValueError):
            up.isa.required_length(item, SHARED)
        with pytest.raises(ValueError):
            up.isa.relocate_instruction(item, SHARED)
    else:
        assert up.isa.required_length(item, SHARED) == 2
        assert up.isa.relocate_instruction(item, SHARED).original_data == item.original_data

    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    entry = 0x1400 if caller else 0x1300 if source == "indirect" else target
    for image in (original, binary.image_bytes()):
        for pc in SITES:
            cpu, sp, ip, width = _machine("x86_64", image)
            cpu.reg_write(x86.UC_X86_REG_EDI, 0x4100)
            cpu.reg_write(x86.UC_X86_REG_ESI, target)
            if source == "long":
                cpu.reg_write(x86.UC_X86_REG_EAX, ((0x4200 - 0x90909000) & 0xffffffff) // 2)
            for start in (pc, entry):
                cpu.reg_write(sp, 0x4ff0)
                cpu.emu_start(start, 0x4f00, count=24)
                assert cpu.reg_read(ip) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
            assert int.from_bytes(cpu.mem_read(0x410c, 4), "little") == (pc + 14 if saved else 0)
    assert bool(result.selected_matches) is not saved
    if saved:
        assert binary.image_bytes() == original


@pytest.mark.parametrize("split", [False, True])
def test_ia32_x87_adjacent_elf_segments(tmp_path: Path, split: bool) -> None:
    """CALL and POP still form an entry address when a LOAD segment ends between them."""
    source, obj = tmp_path / "entry.s", tmp_path / "entry.o"
    script, path = tmp_path / "entry.ld", tmp_path / "image"
    source.write_text("""
        .text
        fld1
        ret
        .org 0x300
        mov $0x90c337d9,%eax
        ret
        .org 0xffb
        call next
        .section .next,"ax"
    next:
        pop %eax
        add $-0xcff,%eax
        jmp *%eax
    """)
    second = "next PT_LOAD FLAGS(5);" if split else ""
    script.write_text(f"""
        PHDRS {{ code PT_LOAD FLAGS(5); {second} }}
        SECTIONS {{
            /DISCARD/ : {{ *(.note*) }}
            . = 0x8048000;
            .text : {{ *(.text) }} :code
            .next : {{ *(.next) }} :{"next" if split else "code"}
        }}
    """)
    subprocess.run(["as", "--32", source, "-o", obj], check=True)
    subprocess.run(["ld", "-m", "elf_i386", "--build-id=none", "-e", "0x8048ffb",
                    "-T", script, obj, "-o", path], check=True)
    image = ELF(path)
    assert len(image.executable_file_ranges()) == (2 if split else 1)
    assert image.read(0x8048ffb, 13) == bytes.fromhex("e800000000 58 0501f3ffff ffe0")
    up = Uplifter("x86", image)
    up.uplift_function(Function("observer", -1, 0x8048300, 6))
    fld = up.isa.disassemble(image, 0x8048000)
    assert not up.isa.can_encode(fld, 0x8048100)


@pytest.mark.parametrize("offset", [1, 3])
def test_ia32_x87_pc_relative_entry(tmp_path: Path, offset: int) -> None:
    """CALL/POP forms a pointer to FNSTENV or to the RET inside a MOV immediate."""
    body = bytes.fromhex("d9e8" + "d9e0" * 7 + "c3")
    observer = bytes.fromhex("b8 d937c390 c3")
    target = 0x1300 + offset
    caller = bytes.fromhex("e800000000 58 05") + (target - 0x1405).to_bytes(4, "little", signed=True) + b"\xff\xe0"
    path = tmp_path / "entry.bin"
    programs = [body] * 3 + [observer, caller]
    path.write_bytes(b"".join(p.ljust(256, b"\0") for p in programs).ljust(0x2100, b"\0"))
    binary = RawBinary(path, [Region(0x1000, 0, 0x2100, 5)])
    up = Uplifter("x86", binary)
    for pc in SITES:
        up.uplift_function(Function(str(pc), pc - 0x1000, pc, len(body)))
    up.uplift_function(Function("observer", 0x300, 0x1300, len(observer)))
    up.build_xrefs()
    original = binary.image_bytes()
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    assert bool(result.selected_matches) == (offset == 3)
    if offset == 1:
        assert binary.image_bytes() == original
    for image in (original, binary.image_bytes()):
        for pc in SITES:
            cpu, sp, ip, width = _machine("x86", image)
            cpu.reg_write(x86.UC_X86_REG_EDI, 0x4100)
            for start in (pc, 0x1400):
                cpu.reg_write(sp, 0x4ff0)
                cpu.emu_start(start, 0x4f00, count=24)
                assert cpu.reg_read(ip) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
            assert int.from_bytes(cpu.mem_read(0x410c, 4), "little") == (pc + 14 if offset == 1 else 0)


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("opcode,older,top,round_up,expected,condition", [
    # SDM FPREM and FPREM1. Quotients 3 and 4 set Q2,Q1,Q0 in C0,C3,C1.
    ("d9f8", 0x40000000, 0x40e00000, True, 0x3f800000, 0x4200),
    ("d9f5", 0x40000000, 0x40e00000, False, 0xbf800000, 0x0100),
    # FRNDINT(1.25), then FADD(1, 2**-24) with single precision selected.
    ("d9fc", 0, 0x3fa00000, False, 0x3f800000, None),
    ("d9fc", 0, 0x3fa00000, True, 0x40000000, None),
    ("d8c1", 0x3f800000, 0x33800000, False, 0x3f800000, None),
    ("d8c1", 0x3f800000, 0x33800000, True, 0x3f800001, None),
])
def test_x87_shared_arithmetic(
    tmp_path: Path, name: str, opcode: str, older: int, top: int, round_up: bool,
    expected: int, condition: int | None,
) -> None:
    """Observe control and status across a real outline call in both modes."""
    prefix = bytes.fromhex("dbe3 d92a")  # FNINIT, FLDCW [EDX/RDX]
    body = bytes.fromhex("d98700010000 d98600010000 " + opcode)  # FLD twice
    suffix = bytes.fromhex("dfe0 d91f")  # FNSTSW AX, FSTP dword [EDI/RDI]
    ends = [suffix + bytes((0x83, 0xc1, n, 0xc3)) for n in (1, 2, 3)]
    binary, up = _lift(tmp_path, name, [prefix + body + end for end in ends])
    original = binary.image_bytes()
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    match, = result.selected_matches
    assert not match.is_tail and binary.read(SHARED, len(body) + 1) == body + b"\xc3"
    for pc, end in zip(SITES, ends, strict=True):
        call = b"\xe8" + (SHARED - pc - len(prefix) - 5).to_bytes(4, "little")
        assert binary.read(pc, len(prefix) + 5 + len(end)) == prefix + call + end

    for image in (original, binary.image_bytes()):
        for pc in SITES:
            cpu, sp, ip, width = _machine(name, image)
            cpu.reg_write(x86.UC_X86_REG_EDI, 0x4100)
            cpu.reg_write(x86.UC_X86_REG_ESI, 0x4300)
            cpu.reg_write(x86.UC_X86_REG_EDX, 0x4500)
            cpu.mem_write(0x4200, older.to_bytes(4, "little"))
            cpu.mem_write(0x4400, top.to_bytes(4, "little"))
            cpu.mem_write(0x4500, (0x087f if round_up else 0x007f).to_bytes(2, "little"))
            cpu.emu_start(pc, 0x4f00, count=24)
            assert cpu.reg_read(ip) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
            assert cpu.mem_read(0x4100, 4) == expected.to_bytes(4, "little")
            if condition is not None:
                assert cpu.reg_read(x86.UC_X86_REG_AX) & 0x4700 == condition


@pytest.mark.parametrize("name,gap,operation,safe,tags", [
    (name, gap, op, safe, tags) for name in ("x86", "x86_64")
    for gap, op, safe, tags in (
        ("0f77", "0f60c1", False, 0xff),    # EMMS, PUNPCKLBW mm0,mm1
        ("0f77", "660f60c1", True, 0),      # XMM version
        ("0f77", "0f6fc1", False, 0xff),    # MOVQ mm0,mm1
        ("0f77", "f30f7ec1", True, 0),      # MOVQ xmm0,xmm1
        ("0f77", "0f6ec0", False, 0xff),    # MOVD mm0,eax
        ("0f77", "0f7f07", False, 0xff),    # MOVQ [EDI/RDI],mm0
        ("0f6fc1", "0f77", False, 0),       # EMMS last
        ("660f60d3", "0f6fc1", True, 0xff), # MMX can cross unrelated XMM work
        ("660f6eca", "f20fd6c1", False, 0xff),  # MOVD xmm1,edx feeds MOVDQ2Q mm0,xmm1
        ("660f6ec2", "f20fd6c1", True, 0xff),   # MOVD xmm0,edx is independent
    )
] + [
    ("x86_64", "0f77", "d9e8", False, 0x80),  # FLD1 pushes into physical slot 7
    ("x86_64", "0f77", "d9f7", False, 0),     # FINCSTP changes TOP while preserving all tags
])
def test_mmx_outline_order(
    tmp_path: Path, name: str, gap: str, operation: str, safe: bool, tags: int,
) -> None:
    """SDM vol. 3A Table 14-2 and vol. 2A FXSAVE. Observe occupied physical slots."""
    prefix = bytes.fromhex("dbe3")  # FNINIT
    first, last = bytes.fromhex(SET), bytes.fromhex(operation) + ADDITIONS
    gaps = [bytes.fromhex(raw) for raw in (gap, "bb01000000", "bb02000000")]
    ends = [bytes((0x83, 0xc0, n, 0xc3)) for n in (0x10, 0x20, 0x30)]
    programs = [prefix + first + mid + last + end for mid, end in zip(gaps, ends, strict=True)]
    binary, up = _lift(tmp_path, name, programs)
    original = binary.image_bytes()
    items = up.function_map[Address.absolute(SITES[0])].basic_blocks[0].instructions
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    for image in (original, binary.image_bytes()):
        for start in SITES:
            cpu, sp, ip, width = _machine(name, image)
            cpu.reg_write(x86.UC_X86_REG_CR4, 0x600)
            cpu.reg_write(x86.UC_X86_REG_EDI, 0x4100)
            cpu.reg_write(x86.UC_X86_REG_EDX, 1)
            cpu.reg_write(x86.UC_X86_REG_XMM1, 7)
            # Read the abridged FTW in the caller after RET. The code
            # under test contains no instruction observing the saved FIP.
            cpu.mem_write(0x4f00, bytes.fromhex("0fae07"))  # FXSAVE [EDI/RDI]
            cpu.emu_start(start, 0x4f03, count=24)
            assert cpu.reg_read(ip) == 0x4f03 and cpu.reg_read(sp) == 0x4ff0 + width
            assert cpu.mem_read(0x4104, 1)[0] == tags
            if operation == "f20fd6c1":
                # TOP=0 makes MM0 the low 64 bits of saved ST(0).
                value = 1 if start == SITES[0] and gap == "660f6eca" else 7
                assert cpu.mem_read(0x4120, 8) == value.to_bytes(8, "little")

    mid, op = items[2:4]
    assert outliner.can_swap_instruction([op], mid, up.isa) is safe
    assert outliner.can_swap_instruction([mid], op, up.isa) is safe
    match, = result.selected_matches
    assert not match.is_tail and len(match.blocks) == (3 if safe else 2)
    body = first + last + b"\xc3"
    assert binary.read(SHARED, len(body)) == body
    for i, pc in enumerate(SITES):
        if not i and not safe:
            assert binary.read(pc, len(programs[i])) == programs[i]
        else:
            call = b"\xe8" + (SHARED - pc - len(prefix) - 5).to_bytes(4, "little")
            expected = prefix + call + gaps[i] + ends[i]
            assert binary.read(pc, len(expected)) == expected


@pytest.mark.parametrize("name,gap", [
    (name, gap) for name in ("x86", "x86_64") for gap in ("MOV", "DIV", "IDIV", "read-DR")
] + [("x86_64", "read-CR8"), ("x86_64", "write-CR8")])
def test_compare_after_flag_clobber(name: str, gap: str, tmp_path: Path, call_outlining) -> None:
    """SDM vol. 2 DIV, IDIV, MOV, CMP and SETcc. Only the comparison defines ZF."""
    # The two common instructions make a profitable body only if CMP
    # can move before the gap. Each site returns the comparison in a
    # different low byte, preventing a separate match on CMP and SETE.
    first, compare = bytes.fromhex("bf03000000"), bytes.fromhex("81fe01000000")
    gaps, eax = {
        "MOV": (("89c8", "89d8", "89f8"), 3),    # MOV EAX, ECX/EBX/EDI
        "DIV": (("f7f1", "f7f3", "f7f7"), 7),
        "IDIV": (("f7f9", "f7fb", "f7ff"), 7),
        "read-DR": (("0f21c0", "0f21c8", "0f21d0"), 2),  # MOV EAX/RAX, DR0/DR1/DR2
        "read-CR8": (("440f20c2", "4c0f20c2", "66440f20c2"), 21),  # MOV RDX, CR8
        "write-CR8": (("440f22c1", "440f22c3", "440f22c7"), 21),   # MOV CR8, RCX/RBX/RDI
    }[gap]
    middles = [bytes.fromhex(raw) for raw in gaps]
    ends = [bytes([0x0f, 0x94, 0xc0 | dest, 0xc3]) for dest in (1, 3, 2)]
    code = [first + mid + compare + end for mid, end in zip(middles, ends, strict=True)]
    binary, up = _lift(tmp_path, name, code)
    original = binary.image_bytes()
    pairs = [up.function_map[Address.absolute(pc)].basic_blocks[0].instructions[:3] for pc in SITES]
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    assert result.matches
    movable = gap == "MOV"
    if movable:
        match, = result.selected_matches
        shared = first + compare + b"\xc3"
        assert not match.is_tail and binary.read(SHARED, len(shared)) == shared
        for pc, mid, end in zip(SITES, middles, ends, strict=True):
            call = b"\xe8" + (SHARED - pc - 5).to_bytes(4, "little")
            expected = call + mid + end
            assert binary.read(pc, len(expected)) == expected
    else:
        assert not result.selected_matches and binary.image_bytes() == original
    for i, (move, operand, cmp) in enumerate(pairs):
        # Only the third gap can need EDI, supplied by the first MOV.
        reads_edi = i == 2 and gap not in {"read-DR", "read-CR8"}
        assert outliner.can_swap_instruction([move], operand, up.isa) is not reads_edi
        assert outliner.can_swap_instruction([cmp], operand, up.isa) is movable
    for program in (original, binary.image_bytes()):
        _check_compare_results(program, name, eax)


def _machine(name: str, program: bytes) -> tuple[unicorn.Uc, int, int, int]:
    if name == "x86":
        mode, sp, pc, width = unicorn.UC_MODE_32, x86.UC_X86_REG_ESP, x86.UC_X86_REG_EIP, 4
    else:
        mode, sp, pc, width = unicorn.UC_MODE_64, x86.UC_X86_REG_RSP, x86.UC_X86_REG_RIP, 8
    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, mode)
    cpu.mem_map(0x1000, 0x4000)
    cpu.mem_write(0x1000, program)
    cpu.reg_write(sp, 0x4ff0)
    cpu.mem_write(0x4ff0, (0x4f00).to_bytes(width, "little"))
    return cpu, sp, pc, width


def _execute_slot(image: bytes, start: int, rsp: int, segment: int) -> unicorn.Uc:
    """Map both the 64-bit stack and its low 32-bit alias for a 67H access."""
    cpu, sp, ip, width = _machine("x86_64", image)
    cpu.mem_map(0x100004000, 0x1000)
    cpu.reg_write(sp, rsp)
    cpu.mem_write(rsp, (0x4f00).to_bytes(width, "little"))
    cpu.reg_write(x86.UC_X86_REG_FS_BASE, segment)
    cpu.reg_write(x86.UC_X86_REG_GS_BASE, segment)
    cpu.reg_write(x86.UC_X86_REG_RDI, 0x4100)
    cpu.reg_write(x86.UC_X86_REG_RAX, 0xaa)
    cpu.reg_write(x86.UC_X86_REG_RCX, 0)
    cpu.emu_start(start, 0x4f00, count=24)
    assert cpu.reg_read(ip) == 0x4f00 and cpu.reg_read(sp) == rsp + width
    return cpu


@pytest.mark.parametrize("opcode,target", [
    ("e8", 0x2000), ("ffd7", None), ("ff15", 0x2010),
], ids=["direct", "indirect", "rip-memory"])
def test_original_call_observes_return_rip(tmp_path: Path, opcode: str, target: int | None) -> None:
    """SDM vol. 2A CALL. An ordinary returning callee may read [RSP] as data."""
    body = bytes.fromhex("83c101 83c202 83c603 83c104 83c205 83c606")
    helper = 0x2000
    op = bytes.fromhex(opcode)
    calls = []
    for start in SITES:
        following = start + len(body) + len(op) + 4
        calls.append(op if target is None else op + (target - following).to_bytes(4, "little"))
    binary, up = _lift(tmp_path, "x86_64", [body + call + b"\xc3" for call in calls])
    binary.write(helper, bytes.fromhex("488b0424 c3"))
    binary.write(0x2010, helper.to_bytes(8, "little"))
    original = binary.image_bytes()
    space = [FreeSpace(Address.absolute(SHARED), 256)]
    result = outliner.run_optimizer(binary, up, up.isa, space)
    for image in (original, binary.image_bytes()):
        for start, call in zip(SITES, calls, strict=True):
            cpu, sp, ip, width = _machine("x86_64", image)
            cpu.reg_write(x86.UC_X86_REG_RDI, helper)
            cpu.emu_start(start, 0x4f00, count=24)
            assert cpu.reg_read(ip) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
            assert cpu.reg_read(x86.UC_X86_REG_RAX) == start + len(body) + len(call)

    match, = result.selected_matches
    assert match.estimated_savings == sum(s.size for s in space) - 256 == 14
    assert binary.read(SHARED, len(body) + 1) == body + b"\xc3"
    for start, call in zip(SITES, calls, strict=True):
        assert binary.read(start, 5) == b"\xe8" + (SHARED - start - 5).to_bytes(4, "little")
        assert binary.read(start + 5, 2) == bytes.fromhex("eb0b")
        assert binary.read(start + len(body), len(call) + 1) == call + b"\xc3"


def _check_call_window(
    tmp_path: Path, before: bytes, ends: list[bytes], returns: list[int], safe: bool, *, skip: bool = False,
) -> None:
    body = ADDITIONS + bytes.fromhex("83c004 83c005")
    binary, up = _lift(tmp_path, "x86_64", [before + body + end for end in ends])
    original = binary.image_bytes()
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    for image in (original, binary.image_bytes()):
        for start, expected in zip(SITES, returns, strict=True):
            cpu, sp, ip, width = _machine("x86_64", image)
            cpu.emu_start(start, 0x4f00, count=24)
            assert cpu.reg_read(ip) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
            assert cpu.reg_read(x86.UC_X86_REG_RAX) == expected

    if not safe:
        assert not result.selected_matches and binary.image_bytes() == original
        return
    match, = result.selected_matches
    assert not match.is_tail and binary.read(SHARED, len(body) + 1) == body + b"\xc3"
    for start, end in zip(SITES, ends, strict=True):
        call = b"\xe8" + (SHARED - start - len(before) - 5).to_bytes(4, "little")
        if skip:
            assert binary.read(start, len(before) + 7) == before + call + bytes.fromhex("eb08")
            assert binary.read(start + len(before) + len(body), len(end)) == end
        else:
            assert binary.read(start, len(before) + 5 + len(end)) == before + call + end


@pytest.mark.parametrize("prefix", ["", "67"])
@pytest.mark.parametrize("pop", [False, True])
def test_call_next_saved_rip(tmp_path: Path, prefix: str, pop: bool) -> None:
    """SDM vol. 2A CALL. The temporary link overlaps [RBP-8] only after POP."""
    prologue = bytes.fromhex("55 4889e5 " + prefix + "e800000000")
    before = prologue + (b"\x58" if pop else b"")
    # Read the saved RIP after the candidate, then overwrite the slot with PUSH.
    # Distinct ADDs bound the common window and prevent a shared epilogue.
    ends = [bytes.fromhex(f"83c00{i} 488b45f8 50 83c20{i} c9 c3") for i in (1, 2, 3)]
    _check_call_window(tmp_path, before, ends, [start + len(prologue) for start in SITES], not pop)


@pytest.mark.parametrize("helper", [False, True])
def test_call_next_after_outline_window(tmp_path: Path, helper: bool) -> None:
    """An earlier outline must preserve both CALL helper / RET and CALL next / POP."""
    # Distinct helper bodies keep the tail merger out of this test.
    ends = []
    returns = []
    for i, start in enumerate(SITES, 1):
        tail = f"e801000000 c3 b82{i}000000 c3" if helper else "e800000000 58 c3"
        ends.append(bytes.fromhex(f"83c20{i} " + tail))
        returns.append(0x20 + i if helper else start + 6 * 3 + 5)
    _check_call_window(tmp_path, b"", ends, returns, True, skip=True)


@pytest.mark.parametrize("before", ["e800000000 58", "6a2a 58"], ids=["call-next", "push"])
@pytest.mark.parametrize("adjust", ["4883ec08", "4883c4f8", "4881ec08000000"])
@pytest.mark.parametrize("store,safe", [
    ("", False), ("c74424042a000000", False), ("48c704242a000000", True),
])
def test_adjust_reexposes_stack_slot(
    tmp_path: Path, before: str, adjust: str, store: str, safe: bool,
) -> None:
    """SDM ADD, SUB and POP. Only an eight-byte write completely covers the saved slot."""
    ends = [bytes.fromhex(f"83c00{i} {adjust} {store} 58 83c20{i} c3") for i in (1, 2, 3)]
    # A partial store writes only the high dword. The old low dword remains visible.
    saved = [pc + 5 if before.startswith("e8") else 42 for pc in SITES]
    returns = [42] * len(SITES) if safe else [((42 << 32) if store else 0) | low for low in saved]
    _check_call_window(tmp_path, bytes.fromhex(before), ends, returns, safe)


@pytest.mark.parametrize("read,expected,safe", [("488b0424", 42, True), ("488b442408", 11, False)])
def test_successor_reexposes_stack_slot(tmp_path: Path, read: str, expected: int, safe: bool) -> None:
    """SUB RSP,16 in a successor block exposes [RSP+8] to an earlier outline call."""
    before = bytes.fromhex("6a0b 6a2a 58 59")  # [RSP-8] = 11 and [RSP-16] = 42.
    ends = [bytes.fromhex(f"83c00{i} eb00 4883ec10 {read} 4883c410 83c20{i} c3") for i in (1, 2, 3)]
    _check_call_window(tmp_path, before, ends, [expected] * len(SITES), safe)


@pytest.mark.parametrize("restore,expected", [
    ("4889ec 58 4889c5", 0),      # MOV RSP,RBP / POP RAX / restore RBP.
    ("c9 31c0 85ed 0f94c0", 1),  # LEAVE / compare restored EBP with zero.
])
@pytest.mark.parametrize("overwrite", [False, True])
def test_frame_reexposes_stack_slot(tmp_path: Path, restore: str, expected: int, overwrite: bool) -> None:
    """MOV RSP,RBP and LEAVE can lower the stack pointer before reading the old frame."""
    before = bytes.fromhex("55 4889e5 59")  # Save RBP and pop it into RCX, keeping RBP = RSP-8.
    push = "51" if overwrite else ""
    ends = [bytes.fromhex(f"83c00{i} {push} {restore} 83c20{i} c3") for i in (1, 2, 3)]
    _check_call_window(tmp_path, before, ends, [expected] * len(SITES), overwrite)


@pytest.mark.parametrize("before,after,expected,safe", [
    # PUSH 5 / POP RAX leaves 5 below the pointer pushed immediately before it.
    # POP RSP replaces the incremented pointer with that saved address.
    *[("68e04f0000 6a05 58", pop + " 58 4883c408", 5, False)
      for pop in ("5c", "8fc4", "488fc4")],
    # POP RBP replaces the frame base before MOV RAX,[RBP].
    *[("55 4889e5 68d84f0000 6a05 58", pop + " 488b4500 5d", 5, False)
      for pop in ("5d", "8fc5", "488fc5")],
    # REX.B selects R12 or R13 instead. Preserve the callee-saved register.
    ("4154 6a2a", "418fc4 4489e0 415c", 42, True),
    ("4155 6a2a", "418fc5 4489e8 415d", 42, True),
])
def test_pop_register_outline(
    tmp_path: Path, before: str, after: str, expected: int, safe: bool,
) -> None:
    """SDM POP. Check both register encodings and observe the selected stack word."""
    ends = [bytes.fromhex(f"83c00{i} {after} 83c20{i} c3") for i in (1, 2, 3)]
    _check_call_window(tmp_path, bytes.fromhex(before), ends, [expected] * len(SITES), safe)


@pytest.mark.parametrize("before,after,expected,safe", [
    # The explicit write uses post-POP RSP. Only -16 covers the saved slot.
    ("6a2a 6a05 58", "8f4424f0 488b4424f0", 42, True),
    ("6a2a 6a05 58", "8f4424f8 488b4424f0", 5, False),
    # POP [RSP] writes the word above its source.
    ("6a0b 6a2a 58 59", "4883ec10 8f0424 58", 42, True),
    # The implicit read uses pre-POP RSP, even if the write hits the same slot.
    ("6a2a 58", "4883ec08 8f4424f8 488b4424f8", 42, False),
    ("6a2a 58", "4883ec08 8f4424f0 488b4424f0", 42, False),
    ("55 4889e5 6a2a 58", "4883ec08 8f45f8 488b45f8 5d", 42, False),
    # SUB RSP,12 exposes the low dword as the high half of POP's source.
    ("6a2a 58", "4883ec0c 8f4424fc 4883c404 488b4424f8", 42 << 32, False),
    # Unlike a disjoint POP destination, ADD reads its write destination.
    ("6a2a 58", "48834424f801 488b4424f8", 43, False),
])
def test_pop_memory_outline(
    tmp_path: Path, before: str, after: str, expected: int, safe: bool,
) -> None:
    """SDM POP r/m64. The source must be read before a covering write can kill a slot."""
    ends = [bytes.fromhex(f"83c00{i} {after} 83c20{i} c3") for i in (1, 2, 3)]
    _check_call_window(tmp_path, bytes.fromhex(before), ends, [expected] * len(SITES), safe)


@pytest.mark.parametrize("frame", [False, True], ids=["rsp", "rbp"])
@pytest.mark.parametrize("override", ["", "36", "64", "65", "67", "6467", "6765"])
def test_stack_slot_overwrite(tmp_path: Path, frame: bool, override: str) -> None:
    """SDM vol. 1 §§3.3.7, 3.7.4.1. Only a store to the actual slot kills its value."""
    before = bytes.fromhex(("55 4889e5 " if frame else "") + "48897c24f8")  # [RSP-8] = RDI
    body = bytes.fromhex("48894708 48894710 48894718 48894720 48894728")
    store = "488945f8" if frame else "48894424f8"  # [RBP-8] or [RSP-8] = RAX
    after = bytes.fromhex(override + store + " 488b4424f8" + (" 5d" if frame else ""))
    ends = [after + bytes((0x83, 0xc1, n, 0xc3)) for n in (1, 2, 3)]
    code = [before + body + end for end in ends]
    binary, up = _lift(tmp_path, "x86_64", code)
    original = binary.image_bytes()
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])

    # 67H truncates the offset before adding the *full* segment base.
    # Keep both the low and high targets mapped to observe a wrong write.
    slot = 0x1000043f8
    target = slot & 0xffffffff if "67" in override else slot
    if "64" in override or "65" in override:
        target += 0x800
    expected = 0xaa if target == slot else 0x4100
    for image in (original, binary.image_bytes()):
        for n, start in enumerate(SITES, 1):
            cpu = _execute_slot(image, start, slot + (16 if frame else 8), 0x800)
            assert cpu.reg_read(x86.UC_X86_REG_RAX) == expected
            assert cpu.reg_read(x86.UC_X86_REG_RCX) == n
            assert cpu.mem_read(target, 8) == (0xaa).to_bytes(8, "little")
            assert cpu.mem_read(slot, 8) == expected.to_bytes(8, "little")

    if target != slot:
        assert not result.selected_matches and binary.image_bytes() == original
        return
    match, = result.selected_matches
    assert not match.is_tail and binary.read(SHARED, len(body) + 1) == body + b"\xc3"
    for start, end in zip(SITES, ends, strict=True):
        call = b"\xe8" + (SHARED - start - len(before) - 5).to_bytes(4, "little")
        assert binary.read(start, len(before) + 5 + len(end)) == before + call + end


@pytest.mark.parametrize("prefix", ["64", "65", "6467", "6765"])
def test_segmented_positive_offset(tmp_path: Path, prefix: str) -> None:
    """SDM vol. 1 §3.3.7. Only the first site's positive offset reaches the call slot."""
    body = bytes.fromhex("48894708 48894710 48894718 48894720 48894728")
    # MOV [base+disp],RDI then MOV RAX,[base+disp] across the proposed call.
    # Distinct displacements keep those two instructions outside the match.
    pairs = [(bytes.fromhex(p + "48897c24" + d), bytes.fromhex(p + "488b4424" + d + "c3"))
             for p, d in ((prefix, "10"), ("", "08"), ("", "18"))]
    code = [before + body + after for before, after in pairs]
    binary, up = _lift(tmp_path, "x86_64", code)
    original = binary.image_bytes()
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    rsp = 0x100004400
    # With 67H the high word is first lost, then supplied by the segment
    # base. In either case the linear address is RSP + 16 - 24.
    segment = (1 << (32 if "67" in prefix else 64)) - 24
    for image in (original, binary.image_bytes()):
        for start in SITES:
            cpu = _execute_slot(image, start, rsp, segment)
            assert cpu.reg_read(x86.UC_X86_REG_RAX) == 0x4100

    match, = result.selected_matches
    assert not match.is_tail and len(match.blocks) == 2
    assert binary.read(SITES[0], len(code[0])) == code[0]
    assert binary.read(SHARED, len(body) + 1) == body + b"\xc3"
    for start, (before, after) in zip(SITES[1:], pairs[1:], strict=True):
        call = b"\xe8" + (SHARED - start - len(before) - 5).to_bytes(4, "little")
        assert binary.read(start, len(before) + 5 + len(after)) == before + call + after


@pytest.mark.parametrize("load", ["488b442410", "488b4510"], ids=["rsp", "rbp"])
@pytest.mark.parametrize("prefix", ["", "36", "64", "65", "67"])
def test_stack_slot_override_walk(tmp_path: Path, load: str, prefix: str) -> None:
    """SDM vol. 1 §3.3.7. A positive displacement alone cannot prove the slot clear."""
    flat = prefix in {"", "36"}
    # Establish RBP = RSP. No operation explicitly addresses below that
    # point except the covering store in the last case.
    read = prefix + load
    body = "48894708 48894710 48894718"
    for before, window, after, safe, below in (
        (read, body, "", True, not flat),          # Read before the call
        ("", read + body, "", flat, not flat),      # Inside the window
        ("", body, read, flat, not flat),           # After the call
        ("", body, "eb00" + read, flat, not flat),  # Successor block
        ("", body, "48894424f8" + read, True, True),  # Prior store kills the slot
    ):
        prologue = bytes.fromhex("55 4889e5" + before)
        data = prologue + bytes.fromhex(window + after + "5d c3")
        _, up = _lift(tmp_path, "x86_64", [data] * 3)
        fn = up.function_map[Address.absolute(SITES[0])]
        block = fn.basic_blocks[0]
        start = 3 if before else 2
        count = 3 if window == body else 4
        assert block.instructions[start].address == SITES[0] + len(prologue)
        site = block, block.instructions, start, count
        assert up.isa.uses_red_zone(fn) is below, data.hex()
        assert up.isa.can_outline_region(fn, *site) is safe, data.hex()
        assert up.isa._check_outline_regions({}, [site]) == [safe]
        assert up.isa.contiguous_outline_limit(fn, block, start, start + count) == (start + count if safe else start)


def _check_compare_results(program: bytes, name: str, eax: int) -> None:
    """Observe both ZF outcomes through SETE. No value is assumed for undefined flags."""
    outputs = (x86.UC_X86_REG_CL, x86.UC_X86_REG_BL, x86.UC_X86_REG_DL)
    for start, output in zip(SITES, outputs, strict=True):
        for value in (0, 1):
            cpu, sp, pc, width = _machine(name, program)
            cpu.reg_write(x86.UC_X86_REG_EDX, 0)
            cpu.reg_write(x86.UC_X86_REG_EAX, 21)
            cpu.reg_write(x86.UC_X86_REG_ESI, value)
            cpu.reg_write(x86.UC_X86_REG_ECX, 3)
            cpu.reg_write(x86.UC_X86_REG_EBX, 3)
            for dr in (x86.UC_X86_REG_DR0, x86.UC_X86_REG_DR1, x86.UC_X86_REG_DR2):
                cpu.reg_write(dr, 2)
            cpu.emu_start(start, 0x4f00, count=16)
            assert cpu.reg_read(pc) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
            assert cpu.reg_read(x86.UC_X86_REG_EAX) == eax
            assert cpu.reg_read(output) == value


@pytest.mark.parametrize("name", ["x86", "x86_64"])
def test_fxch_status_word_dependency(name: str, tmp_path: Path) -> None:
    """SDM FXCH clears C1, FNSTSW AX observes C1 and MOV leaves it intact."""
    _, up = _lift(tmp_path, name, [bytes.fromhex("d9cb dfe0 89c3 c3")] * len(SITES))
    fn = up.function_map[Address.absolute(SITES[0])]
    exchange, observe, move, _ = fn.basic_blocks[0].instructions
    # Check the data dependency independently of x87 control and FIP barriers.
    assert not outliner.can_swap_instruction([exchange], observe)
    assert outliner.can_swap_instruction([exchange], move)
    assert not outliner.can_swap_instruction([exchange], observe, up.isa)


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("selector", [4, 5, 6, 7])
@pytest.mark.parametrize("write", [False, True])
def test_debug_alias_execution(tmp_path: Path, name: str, selector: int, write: bool) -> None:
    """SDM vol. 2B pp. 4-43–44. Check both CR4.DE settings before and after sharing a tail."""
    actual = {4: 6, 5: 7, 6: 6, 7: 7}[selector]
    transfer = bytes([0x0f, 0x23 if write else 0x21, 0xc3 | selector << 3])
    # Read back the actual DR6 or DR7 after a write. On a read, use EBX.
    observe = bytes([0x0f, 0x21, 0xc0 | actual << 3]) if write else b"\x89\xd8"
    code = bytes.fromhex(SET) + transfer + observe + ADDITIONS + b"\xc3"
    binary, up = _lift(tmp_path, name, [code] * len(SITES))
    original = binary.image_bytes()
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(SHARED), 256)])
    match, = result.selected_matches
    assert match.is_tail
    for program in (original, binary.image_bytes()):
        for start in SITES:
            for de in (0, 8):
                cpu, sp, pc, width = _machine(name, program)
                cpu.reg_write(x86.UC_X86_REG_CR4, cpu.reg_read(x86.UC_X86_REG_CR4) & ~8 | de)
                cpu.reg_write(x86.UC_X86_REG_DR6, 0xffff0ff0)
                cpu.reg_write(x86.UC_X86_REG_DR7, 0x400)
                value = 0xffff0ff1 if actual == 6 else 0x500
                cpu.reg_write(x86.UC_X86_REG_EBX, value)
                if de and selector in (4, 5):
                    with pytest.raises(unicorn.UcError) as trap:
                        cpu.emu_start(start, 0x4f00, count=16)
                    assert trap.value.errno == unicorn.UC_ERR_INSN_INVALID
                    assert cpu.reg_read(pc) == start + 5
                    continue
                cpu.emu_start(start, 0x4f00, count=16)
                expected = value if write else (0xffff0ff0 if actual == 6 else 0x400)
                assert cpu.reg_read(pc) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
                assert cpu.reg_read(x86.UC_X86_REG_EAX) == (expected + 6) & 0xffffffff
