"""Check x87 instruction-pointer observations across the original and extension."""

from __future__ import annotations

from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest
import unicorn
from unicorn import x86_const as x86
import yaml

from binary.elf import ELF
from binary.permissions import PermissionRange
from isa.x86_64 import X86_64ISA
from recr import main
from recompiler import compaction_cache
from recompiler.placement import Object, Section, Space, Symbol, place


BASE = 0x400000
RETURN = 0x500000
STACK = RETURN + 0x100
ENVIRONMENT = RETURN + 0x200
# Intel SDM vol. 1 §8.1.8 and vol. 2B FNSTENV. The saved FIP is four bytes
# at offset 12 in the 28-byte environment written with default operand size.
FIP_OFFSET = 12


def _raw_build(
    tmp_path: Path, code: bytes, functions: dict[str, dict[str, int | str]],
    freed: dict[int, int], *, isa: str = "x86_64", compact: bool = False, symbols: dict[str, int] | None = None,
) -> tuple[list[str], Path, Path, Path]:
    image, manifest, extension = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    image.write_bytes(code)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name,
        "isa": isa,
        "regions": [dict(start_address=BASE, file_offset=0, length=len(code), permissions="rx")],
        "functions": functions,
        "symbols": {name: dict(address=address) for name, address in (symbols or {}).items()},
        "freed": [dict(address=BASE + offset, length=size, permissions="rx") for offset, size in freed.items()],
    }))
    arguments = [str(manifest), str(extension), "--cc", "gcc", "-o", str(output), "-r", str(receipt)]
    if not compact:
        arguments.append("--codezipless")
    return arguments, extension, output, receipt


def _environment_pointer(code: bytes, *entries: int, isa: str = "x86_64") -> int:
    if isa == "x86":
        mode, ip, sp, width = unicorn.UC_MODE_32, x86.UC_X86_REG_EIP, x86.UC_X86_REG_ESP, 4
    else:
        mode, ip, sp, width = unicorn.UC_MODE_64, x86.UC_X86_REG_RIP, x86.UC_X86_REG_RSP, 8
    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, mode)
    cpu.mem_map(BASE, 0x1000)
    cpu.mem_map(RETURN, 0x1000)
    cpu.mem_write(BASE, code)
    cpu.mem_write(STACK, RETURN.to_bytes(width, "little"))
    if width == 4:
        cpu.mem_write(STACK + width, ENVIRONMENT.to_bytes(width, "little"))
    for address in entries:
        if width == 8:
            cpu.reg_write(x86.UC_X86_REG_RDI, ENVIRONMENT)
        cpu.reg_write(sp, STACK)
        cpu.emu_start(address, RETURN, count=128)
        assert cpu.reg_read(ip) == RETURN
        assert cpu.reg_read(sp) == STACK + width
    return int.from_bytes(cpu.mem_read(ENVIRONMENT + FIP_OFFSET, 4), "little")


def _write_extension_writer(path: Path, instruction: str = "fld1") -> None:
    path.write_text(rf'''
        __attribute__((naked)) void @writer(void) {{
            __asm__(".byte 0xeb,0x00\n {instruction}\n .rept 9\n nop\n .endr\n ret");
            __builtin_unreachable();
        }}
    ''')


def _jump_target(data: bytes, source: int) -> int:
    assert data[0] == 0xE9
    return source + 5 + int.from_bytes(data[1:5], "little", signed=True)


@pytest.mark.parametrize("observer", ["immediate", "other-immediate", "listed", "unlisted", "declared", "control"])
def test_original_x87_save_pins_split_extension(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], observer: str,
) -> None:
    """Promoting JMP rel8 to rel32 must preserve the FIP seen by original code."""
    functions = {"writer": dict(start_address=BASE, length=6, declaration="void writer(void);")}
    # FNSTENV [RDI], RET. MOV EAX,imm32 in the original hook entry contains
    # the same save encoding, but executing the MOV does not observe FIP.
    save = bytes.fromhex({
        "immediate": "c3",
        "other-immediate": "b8d9370000c3",
        "declared": "b8d937c300c3",
    }.get(observer, "d937c3"))
    if observer != "unlisted":
        functions["save"] = dict(start_address=BASE + 0x40, length=len(save))
    original_writer = bytes.fromhex("b801000000c3" if observer == "other-immediate" else "b8d9370000c3")
    code = original_writer.ljust(0x40, b"\x00") + save
    symbols = {}
    observer_entry = BASE + 0x40
    if observer == "declared":
        # LEA names the normal MOV boundary. INC selects the manifest entry.
        code = code.ljust(0x80, b"\x00") + bytes.fromhex("488d05b9ffffff 48ffc0 ffe0")
        symbols["alternate_save_entry"] = BASE + 0x41
        observer_entry = BASE + 0x80
    arguments, extension, output, receipt = _raw_build(
        tmp_path, code.ljust(0x300, b"\x00"), functions, {0x100: 12, 0x200: 12}, symbols=symbols,
    )
    _write_extension_writer(extension, "fnstsw %ax" if observer == "control" else "fld1")
    output.write_bytes(b"old output")
    receipt.write_bytes(b"old receipt")
    result = main(arguments)
    diagnostic = capsys.readouterr().err
    blocked = observer in ("listed", "unlisted", "declared")
    if result == 0:
        patched = output.read_bytes()
        entry = _jump_target(patched, BASE)
        offset = entry - BASE
        assert offset in (0x100, 0x200)
        if blocked:
            # An intact section has FLD1 at entry+2. The old split emits it
            # at entry+5, which the original helper actually saves.
            saved = _environment_pointer(patched, BASE, observer_entry)
            assert saved == entry + 2, f"FNSTENV saved {saved:#x} for extension entry {entry:#x}"
        else:
            operation = "dfe0" if observer == "control" else "d9e8"
            assert patched[offset:offset + 7] == bytes.fromhex(f"e900000000 {operation}")
    if not blocked:
        assert result == 0, diagnostic
    else:
        assert result == 1
        assert "cannot encode split instruction d9 e8" in diagnostic
        assert output.read_bytes() == b"old output"
        assert receipt.read_bytes() == b"old receipt"


@pytest.mark.parametrize("observed", [False, True], ids=["unobserved", "observed"])
def test_x87_split_distinguishes_section_offset_from_virtual_address(observed: bool) -> None:
    """Section-relative offset 8 does not guarantee an unchanged absolute FIP."""
    # JMP rel8 skips INT3 and reaches FLD1. It expands to JMP rel32 in the
    # high slot. INT3 keeps offset 7 so its separate relocation check passes.
    code = bytes.fromhex("9090909090 eb01 cc d9e8 909090 c3")
    section = Section(".text", code, 6, 1)
    space = Space([PermissionRange(7, 16, 5), PermissionRange(100, 110, 5)])
    isa = X86_64ISA()
    isa.preserve_x87_pointer = observed
    arguments = (Object({1: section}, {}), space, {}, isa)
    entries = {Symbol("hook", 1, 0): BASE}
    if observed:
        with pytest.raises(ValueError, match="cannot encode split instruction d9 e8"):
            place(*arguments, hook_entries=entries)
    else:
        first, second = place(*arguments, hook_entries=entries)
        assert (first.address, second.address) == (100, 7)
        assert _jump_target(first.data[5:], 105) == 8
        assert second.data == bytes.fromhex("cc d9e8 909090 c3")


def test_original_x87_save_uses_intact_elf_growth(tmp_path: Path) -> None:
    """The original ELF prints the FIP recorded by the inserted writer."""
    source, image, export, extension, output, receipt = (
        tmp_path / name for name in ("image.S", "image", "image.xml", "hook.re.c", "output", "receipt")
    )
    source.write_text(r"""
        .text
        .globl _start
        _start:
            lea environment(%rip), %rdi
            call writer
            call save
            mov $1, %eax
            mov $1, %edi
            lea environment+12(%rip), %rsi
            mov $4, %edx
            syscall
            xor %edi, %edi
            mov $60, %eax
            syscall

        .macro function name
            .p2align 7,0xcc
            .type \name, @function
            \name:
        .endm
        .macro endfunc name
            .size \name, . - \name
        .endm
        function writer
            mov $1, %eax
            ret
        endfunc writer
        function save
            fnstenv (%rdi)
            ret
        endfunc save
        .section .spare_a,"ax",@progbits
        .byte 0xcc
        function spare_a
            .fill 11,1,0x90
            ret
        endfunc spare_a
        .section .spare_b,"ax",@progbits
        .byte 0xcc
        function spare_b
            .fill 11,1,0x90
            ret
        endfunc spare_b

        .bss
        .align 16
        environment: .zero 28
    """)
    subprocess.run([
        "gcc", "-nostdlib", "-static", "-no-pie",
        "-Wl,--build-id=none,--section-start=.spare_a=0x500000,--section-start=.spare_b=0x510000",
        source, "-o", image,
    ], check=True, capture_output=True)
    symbols = {}
    with image.open("rb") as stream:
        for symbol in ELFFile(stream).get_section_by_name(".symtab").iter_symbols():
            if symbol["st_info"]["type"] == "STT_FUNC":
                symbols[symbol.name] = symbol["st_value"], symbol["st_size"]
    records = []
    for name, (entry, size) in symbols.items():
        typeinfo = "<TYPEINFO_CMT>void writer(void)</TYPEINFO_CMT>" if name == "writer" else ""
        records.append(f'''
            <FUNCTION NAME="{name}" ENTRY_POINT="{entry:x}">
              <ADDRESS_RANGE START="{entry:x}" END="{entry + size - 1:x}"/>
              {typeinfo}
            </FUNCTION>
        ''')
    export.write_text(f'''
        <PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
          <FUNCTIONS>{"".join(records)}</FUNCTIONS>
        </PROGRAM>
    ''')
    _write_extension_writer(extension)
    assert main([str(image), str(export), str(extension), "-o", str(output), "-r", str(receipt)]) == 0
    elf = ELF(output)
    entry = symbols["writer"][0]
    destination = _jump_target(elf.read(entry, 5), entry)
    saved = int.from_bytes(subprocess.check_output([output], timeout=10), "little")
    assert saved == destination + 2, f"FNSTENV saved {saved:#x} for extension entry {destination:#x}"
    assert elf.read(destination, 14) == bytes.fromhex("eb00 d9e8") + b"\x90" * 9 + b"\xc3"
    assert all(not lo <= destination < hi for lo, hi in ELF(image).executable_file_ranges())
    freed = yaml.safe_load(receipt.read_text())["freed"]
    assert all(
        any(region["address"] == symbols[name][0] and region["length"] == 12 for region in freed)
        for name in ("spare_a", "spare_b")
    )


@pytest.mark.parametrize("isa", ["x86", "x86_64"])
@pytest.mark.parametrize("save", ["fnstcw", "fnstenv"])
def test_extension_x87_save_pins_original_hook_window(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], save: str, isa: str,
) -> None:
    """A returning trampoline would shift the FIP recorded by original FLD1."""
    writer = bytes.fromhex("d9e8 909090 b807000000 c3")
    functions = {"writer": dict(start_address=BASE, length=len(writer),
                                declaration="long writer(unsigned char *env);")}
    arguments, extension, output, receipt = _raw_build(
        tmp_path, writer.ljust(0x300, b"\x00"), functions, {0x100: 512}, isa=isa,
    )
    extension.write_text(f'''
        long @writer(unsigned char *env) {{
            long value = writer(env);
            __asm__ volatile("{save} (%0)" : : "r"(env) : "memory");
            return value + 1;
        }}
    ''')
    output.write_bytes(b"old output")
    receipt.write_bytes(b"old receipt")
    result = main(arguments)
    diagnostic = capsys.readouterr().err
    if save == "fnstcw":
        assert result == 0, diagnostic
        assert _environment_pointer(output.read_bytes(), BASE, isa=isa) == 0
    else:
        if result == 0:
            saved = _environment_pointer(output.read_bytes(), BASE, isa=isa)
            assert saved == BASE, f"FNSTENV saved the trampoline address {saved:#x}"
        assert result == 1
        assert "FPU state save can observe" in diagnostic
        assert output.read_bytes() == b"old output"
        assert receipt.read_bytes() == b"old receipt"


def test_ia32_x87_observer_in_original_operand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An i386 REL addend can enter FNSTENV [EDI] inside an original MOV immediate."""
    writer = bytes.fromhex("d9e8 909090 b8d937c300 c3")
    functions = {"writer": dict(start_address=BASE, length=len(writer),
                                declaration="long writer(unsigned char *env);")}
    arguments, extension, output, receipt = _raw_build(
        tmp_path, writer.ljust(0x300, b"\x00"), functions, {0x100: 512},
        isa="x86", symbols={"observe": BASE + 5},
    )
    extension.write_text("""
        extern unsigned char observe[];
        long @writer(unsigned char *env) {
            long value = writer(env);
            __asm__ volatile("call observe+1" : : "D"(env) : "memory");
            return value + 1;
        }
    """)
    output.write_bytes(b"old output")
    receipt.write_bytes(b"old receipt")
    result = main(arguments)
    diagnostic = capsys.readouterr().err
    if result == 0:
        saved = _environment_pointer(output.read_bytes(), BASE, isa="x86")
        assert saved == BASE, f"FNSTENV reached through the import saved {saved:#x}"
    assert result == 1
    assert "FPU state save can observe" in diagnostic
    assert output.read_bytes() == b"old output"
    assert receipt.read_bytes() == b"old receipt"


@pytest.mark.parametrize("addend", [0, 1, "table"])
def test_x87_observer_reached_through_extension_import(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], addend: int | str,
) -> None:
    """A resolved import may enter an original instruction at an alternate boundary."""
    # FLD1, three NOPs, MOV EAX,imm32, RET. The manifest symbol enters
    # MOV's immediate at FNSTENV [RDI], RET, beyond the trampoline window.
    writer = bytes.fromhex("d9e8 909090 b8d937c300 c3")
    functions = {"writer": dict(start_address=BASE, length=len(writer),
                                declaration="long writer(unsigned char *env);")}
    arguments, extension, output, receipt = _raw_build(
        tmp_path, writer.ljust(0x300, b"\x00"), functions, {0x100: 512},
        symbols={"observe": BASE + 6 - int(bool(addend))},
    )
    address = f'__asm__("leaq observe+{addend}(%%rip), %0" : "=r"(save));'
    if addend == "table":
        # A skipped E9 immediately before the table can make a speculative
        # decoder mistake the PC32 field for a JMP displacement.
        address = r'''
            long delta;
            __asm__("leaq 2f(%%rip), %0\n movslq (%0), %1\n addq %1, %0\n jmp 3f\n "
                    ".byte 0xe9\n 2: .long observe+1-.\n 3:" : "=&r"(save), "=&r"(delta));
        '''
    extension.write_text(f"""
        extern unsigned char observe[];
        long @writer(unsigned char *env) {{
            long value = writer(env);
            void (*save)(unsigned char *);
            {address}
            save(env);
            return value + 1;
        }}
    """)
    assert _environment_pointer(writer, BASE, BASE + 6) == BASE
    output.write_bytes(b"old output")
    receipt.write_bytes(b"old receipt")
    result = main(arguments)
    diagnostic = capsys.readouterr().err
    if result == 0:
        saved = _environment_pointer(output.read_bytes(), BASE)
        assert saved == BASE, f"FNSTENV reached through the import saved {saved:#x}"
    assert result == 1
    assert "FPU state save can observe" in diagnostic
    assert output.read_bytes() == b"old output"
    assert receipt.read_bytes() == b"old receipt"


def test_x87_extension_observer_reached_through_relative_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """An extension table can address a save in a separate executable section."""
    writer = bytes.fromhex("d9e8 909090 b807000000 c3")
    functions = {"writer": dict(start_address=BASE, length=len(writer),
                                declaration="long writer(unsigned char *env);")}
    arguments, extension, output, receipt = _raw_build(
        tmp_path, writer.ljust(0x300, b"\x00"), functions, {0x100: 512},
    )
    extension.write_text(r'''
        __asm__(".pushsection .text.local_observer,\"ax\",@progbits\n"
                "local_observer: .byte 0xb8,0xd9,0x37,0xc3,0,0xc3\n .popsection");
        long @writer(unsigned char *env) {
            long value = writer(env);
            void (*save)(unsigned char *);
            long delta;
            __asm__("leaq 2f(%%rip), %0\n movslq (%0), %1\n addq %1, %0\n jmp 3f\n "
                    ".byte 0xe9\n 2: .long local_observer+1-.\n 3:" : "=&r"(save), "=&r"(delta));
            save(env);
            return value + 1;
        }
    ''')
    output.write_bytes(b"old output")
    receipt.write_bytes(b"old receipt")
    result = main(arguments)
    diagnostic = capsys.readouterr().err
    if result == 0:
        saved = _environment_pointer(output.read_bytes(), BASE)
        assert saved == BASE, f"FNSTENV reached through the extension table saved {saved:#x}"
    assert result == 1
    assert "FPU state save can observe" in diagnostic
    assert output.read_bytes() == b"old output"
    assert receipt.read_bytes() == b"old receipt"


def test_x87_observer_reached_through_original_trampoline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """A relocation can refer to the save in a MOV immediate replayed by a trampoline."""
    writer = bytes.fromhex("d9e8 b8d937c300 c3")
    functions = {"writer": dict(start_address=BASE, length=len(writer),
                                declaration="long writer(unsigned char *env);")}
    arguments, extension, output, receipt = _raw_build(
        tmp_path, writer.ljust(0x300, b"\x00"), functions, {0x100: 512},
    )
    extension.write_text("""
        long @writer(unsigned char *env) {
            long value = writer(env);
            void (*save)(unsigned char *);
            __asm__("leaq writer+3(%%rip), %0" : "=r"(save));
            save(env);
            return value + 1;
        }
    """)
    assert _environment_pointer(writer, BASE, BASE + 3) == BASE
    output.write_bytes(b"old output")
    receipt.write_bytes(b"old receipt")
    result = main(arguments)
    diagnostic = capsys.readouterr().err
    if result == 0:
        saved = _environment_pointer(output.read_bytes(), BASE)
        assert saved == BASE, f"FNSTENV saved the trampoline address {saved:#x}"
    assert result == 1
    assert "FPU state save can observe" in diagnostic
    assert output.read_bytes() == b"old output"
    assert receipt.read_bytes() == b"old receipt"


@pytest.mark.parametrize("isa", ["x86", "x86_64"])
@pytest.mark.parametrize("warm_cache", [False, True], ids=["cold", "warm"])
def test_extension_x87_save_pins_original_outlining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, warm_cache: bool, isa: str,
) -> None:
    """An extension observer also constrains compaction before placement."""
    cache_path = tmp_path / "compaction-cache"
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: cache_path)
    original = bytearray(0xA00)
    original[:6] = bytes.fromhex("b801000000c3")
    functions = {"save": dict(start_address=BASE, length=6, declaration="void save(unsigned char *env);")}
    # Each function records the address of its final FCHS at +14. An
    # unlisted caller keeps all three functions live through compaction.
    writer = bytes.fromhex("d9e8" + "d9e0" * 7 + "c3")
    sites = (0x100, 0x200, 0x300)
    for index, offset in enumerate(sites):
        original[offset:offset + len(writer)] = writer
        functions[f"writer{index}"] = dict(start_address=BASE + offset, length=len(writer))
        call = 0x400 + index * 5
        original[call:call + 5] = b"\xe8" + (offset - call - 5).to_bytes(4, "little", signed=True)
    original[0x40F] = 0xC3
    arguments, extension, output, _ = _raw_build(tmp_path, bytes(original), functions, {0x600: 512}, compact=True, isa=isa)

    def write_extension(op: str) -> None:
        extension.write_text(f'''
            void @save(unsigned char *env) {{
                __asm__ volatile("{op} (%0)" : : "r"(env) : "memory");
            }}
        ''')

    if warm_cache:
        write_extension("fnstcw")
        assert main(arguments) == 0
        control = output.read_bytes()
        assert any(control[offset:offset + len(writer)] != writer for offset in sites)
        assert list(cache_path.glob("*.json"))
    write_extension("fnstenv")
    assert main(arguments) == 0
    patched = output.read_bytes()
    for offset in sites:
        assert _environment_pointer(patched, BASE + offset, BASE, isa=isa) == BASE + offset + 14
        assert patched[offset:offset + len(writer)] == writer
