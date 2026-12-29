#!/usr/bin/env python3
"""Exercise recr against upstream pcre2test on ELF and PE targets."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from struct import Struct, pack_into, unpack_from
from zlib import crc32

from elftools.elf.elffile import ELFFile
import yaml

from run_e2e import (
    Layout, PCRE2_COMMIT, PROJECT_ROOT, X86_LAYOUT, Target, _checkout, _fail, _ghidra_export,
    _git_head, _layout, _prepare_dirs, _read_receipt, _run, _target, _verify_codezipped,
    mips_flags, pcre2_cmake_flags, powerpc_flags,
)
from arm_pcre2 import PROFILES, arm_compiler, join_thumb_aliases
import cache
import elfv1_musl
from binary.binary import Binary
from binary.pe import GUARD_CF, GUARD_FUNCTION_TABLE, LOAD_CONFIG, GuardCF, PE
from binary.permissions import format_permissions
from binary.raw import RawBinary, Region
from test import mips_toolchain, powerpc_toolchain

HERE = Path(__file__).resolve().parent
PE_CFG = "pe-x86_64-cfg"
PE_DLLS = ("pe-x86_64-dll", PE_CFG)
PE_ARCHES = ("pe-x86_64", "pe-x86_64-aslr", *PE_DLLS)
ELF_ARCHES = ("x86_64", "x86", "riscv32", "riscv64", *PROFILES, "aarch64")
ARCHES = (*ELF_ARCHES, *mips_toolchain.TARGETS, *powerpc_toolchain.RECR_PCRE2_TARGETS, *PE_ARCHES)
RV32_FLAGS = ("-march=rv32imafdc", "-mabi=ilp32d")
QEMU_RUNNERS = {
    **{arch: (f"{arch.upper()}_QEMU", f"qemu-{cpu}") for arch, cpu in mips_toolchain.TARGETS.items()},
    "ppc32": ("PPC32_QEMU", "qemu-ppc"),
    powerpc_toolchain.ELFV1: ("PPC64_ELFV1_QEMU", "qemu-ppc64"),
    powerpc_toolchain.ELFV1_LE: ("PPC64LE_ELFV1_QEMU", "qemu-ppc64le"),
    "ppc64": ("PPC64_QEMU", "qemu-ppc64"),
    "ppc64le": ("PPC64LE_QEMU", "qemu-ppc64le"),
    "x86": ("X86_QEMU", "qemu-i386"),
    "riscv32": ("RISCV32_QEMU", "qemu-riscv32"),
    "riscv64": ("RISCV64_QEMU", "qemu-riscv64"),
    "aarch64": ("AARCH64_QEMU", "qemu-aarch64"),
}
SYMBOL_LANGUAGES = {
    "x86": "x86:LE:32:default:gcc",
    "riscv32": "RISCV:LE:32:default:gcc",
    "aarch64": "AARCH64:LE:64:v8A:default",
    "ppc32": "PowerPC:BE:32:default:default",
    powerpc_toolchain.ELFV1: "PowerPC:BE:64:default:default",
    powerpc_toolchain.ELFV1_LE: "PowerPC:LE:64:default:default",
    "ppc64": "PowerPC:BE:64:default:default",
    "ppc64le": "PowerPC:LE:64:default:default",
    **{arch: f"MIPS:{'LE' if arch.endswith('le') else 'BE'}:{arch[4:6]}:default:gcc"
       for arch in mips_toolchain.TARGETS},
    **{arch: "x86:LE:64:default:windows" for arch in PE_ARCHES},
}
HOOKS = {
    "pcre2_match_8": "void *, const uint8_t *, size_t, size_t, uint32_t, void *, void *",
    "pcre2_dfa_match_8": "void *, const uint8_t *, size_t, size_t, uint32_t, void *, void *, int *, size_t",
}
PATTERN = "/^(recr-tag|untouched)$/"
# Subject, matcher, original result, patched result. The countdown persists
# across both matchers and across newly compiled patterns.
CASES = (
    (("recr-tag", False, True, True), ("untouched", False, True, True),
     ("other", False, False, False)),
    (("recr-tag", True, True, False), ("untouched", True, True, True),
     ("recr-tag", True, True, True)),
    (("recr-tag", False, True, False), ("recr-tag", False, True, True),
     ("untouched", False, True, True)),
)
SPARES = (
    "recr_pcre2_spare_code",
    "recr_pcre2_spare_data_a", "recr_pcre2_spare_data_b", "recr_pcre2_spare_data_c",
)
OVECTOR_COUNT = "pcre2_get_ovector_count_8"
PERIOD = "recr_pcre2_period"
INTERVAL = "recr_pcre2_interval"


def _case_lines(patched: bool | None) -> bytes:
    lines = []
    for block in CASES:
        lines.append(PATTERN)
        for subject, dfa, original_match, patched_match in block:
            lines.append(subject + (r"\=dfa" if dfa else ""))
            if patched is not None:
                matched = patched_match if patched else original_match
                if matched:
                    lines.append(f" 0: {subject}")
                    if not dfa:
                        lines.append(f" 1: {subject}")
                else:
                    lines.append("No match")
        lines.append("")
    return ("\n".join(lines) + "\n").encode()


def _runner(arch: str) -> str:
    variable, name = QEMU_RUNNERS[arch]
    if arch in powerpc_toolchain.ELFV1_TARGETS and not os.environ.get(variable):
        return _runner(arch.removesuffix("_elfv1"))
    command = os.environ.get(variable) or shutil.which(name + "-static") or shutil.which(name)
    if not command:
        _fail(f"set {variable} to a {name} executable")
    return command


def _pcre2test(layout: Layout, arch: str) -> Path:
    suffix = ".dll" if arch in PE_DLLS else ".exe" if arch in PE_ARCHES else ""
    return layout.source / f"pcre2test{suffix}"


def _is_zig(compiler: list[str]) -> bool:
    return compiler[0] == os.environ.get("ZIG") or Path(compiler[0]).name == "zig"


def _build(layout: Layout, arch: str) -> tuple[Path, list[str], tuple[str, ...]]:
    arm = arch in PROFILES
    x86 = arch == "x86"
    rv32 = arch == "riscv32"
    rv64 = arch == "riscv64"
    aarch64 = arch == "aarch64"
    mips = arch in mips_toolchain.TARGETS
    powerpc = arch in powerpc_toolchain.RECR_PCRE2_TARGETS
    pe = arch in PE_ARCHES
    if pe:
        compiler = shlex.split(os.environ.get("MINGW64_CC", "x86_64-w64-mingw32-gcc"))
        target_flags = ()
        cmake_compiler = compiler
    elif arm:
        compiler = shlex.split(arm_compiler(arch))
        target_flags = PROFILES[arch].flags
        cmake_compiler = compiler
    elif rv32:
        compiler = shlex.split(os.environ.get("RISCV32_CC", "riscv64-linux-gnu-gcc"))
        target_flags = RV32_FLAGS
        cmake_compiler = [os.environ.get("ZIG", "zig"), "cc", "-target", "riscv32-linux-musl"]
    elif mips:
        compiler = cmake_compiler = mips_toolchain.compiler(arch)
        target_flags = mips_flags(arch)
    elif powerpc:
        compiler = cmake_compiler = powerpc_toolchain.compiler(arch)
        target_flags = powerpc_flags(arch, compiler)
    elif x86:
        compiler = ["gcc"]
        target_flags = ("-m32",)
        cmake_compiler = shlex.split(_target(arch).compiler)
    else:
        compiler = shlex.split(_target(arch).compiler)
        target_flags = ("-mno-relax",) if rv64 else ()
        cmake_compiler = compiler

    # Hook entry validation requires every local branch to have a known target.
    flags = ("-O0", "-g", "-fno-inline", "-fno-pie", "-fno-pic", "-fno-jump-tables")
    build_flags = (*flags, *target_flags)
    runtime = None
    if arch == powerpc_toolchain.ELFV1_LE:
        runtime = elfv1_musl.build(layout, compiler, target_flags)
        build_flags += ("-nostdinc", "-isystem", str(runtime / "include"))
    if rv32:
        # Zig's debug instrumentation adds a final non-returning call to some
        # functions and pushes the matchers outside a single JAL's reach.
        build_flags = (*flags, "-mno-relax", "-fno-stack-protector", "-fno-sanitize=all")
    elif aarch64 or x86:
        build_flags = (*flags, "-fno-stack-protector", "-fno-sanitize=all")
    elif mips or powerpc:
        build_flags = (*build_flags, "-fno-stack-protector", "-fno-sanitize=all")
    options = []
    if arch != "x86_64":
        options += ["-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY"]
    if arm:
        options += ["-DCMAKE_SYSTEM_NAME=Generic", *PROFILES[arch].cmake_options()]
    elif pe:
        options += ["-DCMAKE_SYSTEM_NAME=Windows", "-DCMAKE_SYSTEM_PROCESSOR=x86_64"]
    elif arch != "x86_64":
        options += ["-DCMAKE_SYSTEM_NAME=Linux", f"-DCMAKE_SYSTEM_PROCESSOR={arch}"]
    build = layout.root / "build"
    _run([
        "cmake", "-S", str(layout.source), "-B", str(build),
        f"-DCMAKE_C_COMPILER={';'.join(cmake_compiler)}",
        pcre2_cmake_flags(build_flags, arm=arm), *options,
        "-DPCRE2_BUILD_TESTS=OFF", "-DPCRE2_BUILD_PCRE2GREP=OFF",
        # We link pcre2test ourselves, without the optional interactive shell.
        "-DPCRE2_SUPPORT_LIBREADLINE=OFF",
        "-DPCRE2_SUPPORT_JIT=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_STATIC_LIBS=ON",
    ], cwd=layout.root, log_name="configure.log", logs=layout.logs)
    _run([
        "cmake", "--build", str(build), "--target", "pcre2-8-static", "pcre2-posix-static",
        "--parallel", "4",
    ], cwd=layout.root, log_name="build.log", logs=layout.logs)

    spare = build / "space.o"
    # Moving the soft Thumb spare out of .text makes ld insert a conditional
    # branch veneer in newlib that straddles two Thumb mapping symbols.
    separate_spares = arm and not PROFILES[arch].cortex and arch != "armv7a_thumb"
    assembly = "recr_pcre2_pe_space.S" if pe else "recr_pcre2_space.S"
    _run([
        *compiler, *target_flags, *(["-DRECR_SEPARATE_SPARES"] if separate_spares else []),
        "-c", str(HERE / assembly), "-o", str(spare),
    ], cwd=layout.root, log_name="space.log", logs=layout.logs)
    output = _pcre2test(layout, arch)
    link = ["-no-pie"]
    if pe:
        if arch in PE_DLLS:
            # Export-all would publish the spare labels and prevent reclamation.
            exports = build / "pcre2test.def"
            exports.write_text("EXPORTS\nrecr_pcre2_main\npcre2_match_8\n")
            link = ["-shared", "-Wl,--image-base,0x185000000,--dynamicbase", "-Dmain=recr_pcre2_main", str(exports)]
            _run([*compiler, str(HERE / "recr_pcre2_pe_loader.c"), "-o", str(layout.source / "loader.exe")],
                 cwd=layout.root, log_name="loader.log", logs=layout.logs)
        else:
            link = (["-Wl,--disable-dynamicbase,--disable-reloc-section"] if arch == "pe-x86_64"
                    else ["-Wl,--dynamicbase"])
        # Keep both sets of spare functions away from common immediates
        # and displacements that also look like RVAs into their bodies.
        image_base = 0x185000000 if arch in PE_DLLS else 0x140000000
        link += [
            f"-Wl,--section-start,.recrx={image_base + 0x5555000:#x}",
            f"-Wl,--section-start,.recrw={image_base + 0x555a000:#x}",
        ]
        if arch == PE_CFG:
            link.append(str(HERE / "recr_pcre2_pe_cfg.S"))
    elif arm:
        link += [
            *PROFILES[arch].runtime(compiler), "-nostartfiles", "--specs=nosys.specs", f"-Wl,-T,{HERE / 'cortex_m3.ld'}",
            str(HERE / "recr_pcre2_cortex_io.c"),
        ]
        if separate_spares:
            # A byte sequence in the ARM-state FP builds looks like a
            # pointer to 0x080cfce0, inside the soft build's spare.
            spare_start = 0x080cf400 if PROFILES[arch].isa == "armv7a" and PROFILES[arch].fpu else 0x080cfc60
            link += [f"-Wl,--section-start,.recrx={spare_start:#x}"]
    elif rv32 or aarch64 or x86 or mips or powerpc:
        link += ["-static"]
        if x86 and _is_zig(cmake_compiler):
            link += ["-Wl,--image-base=0x8048000"]
        elif arch == "ppc32" and _is_zig(cmake_compiler):
            # Use the PPC64 image base to keep low constants out of the spares.
            link += ["-Wl,--image-base=0x1000000"]
    elif rv64:
        link += ["-Wl,--no-relax"]
    if runtime:
        link += ["-nostdlib", str(runtime / "crt1.o")]
    _run([
        *cmake_compiler, *build_flags, *link, "-DHAVE_CONFIG_H", *(["-DPCRE2_STATIC"] if pe else []),
        "-I", str(build / "interface"), "-I", str(build / "src"),
        str(layout.source / "src/pcre2test.c"), str(spare),
        str(build / "libpcre2-posix.a"), str(build / "libpcre2-8.a"),
        *([str(runtime / "libc.a")] if runtime else []), "-o", str(output),
    ], cwd=layout.root, log_name="link.log", logs=layout.logs)
    if arch == PE_CFG:
        _enable_cfg(output, compiler)
    return output, compiler, target_flags


def _enable_cfg(binary: Path, compiler: list[str]) -> None:
    # GNU ld links the RVAs and VA relocations in the fixture. Supply the
    # load configuration directory and DllCharacteristics that MS link adds.
    image = PE(binary)
    config, _ = _pe_symbols(binary, compiler)["_load_config_used"]
    data = bytearray(binary.read_bytes())
    optional = unpack_from("<I", data, 0x3c)[0] + 24
    pack_into("<H", data, optional + 70, image.dll_flags | GUARD_CF)
    pack_into("<II", data, optional + 112 + LOAD_CONFIG * 8, config - image.image_base, 192)
    binary.write_bytes(data)
    image = PE(binary)
    image.update_checksum()
    image.write_to_disk(binary)


def _source(arch: str) -> Layout:
    layout = _layout(f"recr-pcre2/{arch}")
    _prepare_dirs(layout)
    if not layout.source.exists():
        for cached in (_layout(arch), _layout("recr-pcre2/x86_64"), X86_LAYOUT):
            if not (cached.source / ".git").is_dir() or _git_head(cached) != PCRE2_COMMIT:
                continue
            _run([
                "git", "clone", "--no-local", str(cached.source), str(layout.source),
            ], cwd=layout.root, log_name="git-clone.log", logs=layout.logs)
            break
    _checkout(layout)
    return layout


def _pe_symbols(binary: Path, compiler: list[str]) -> dict[str, tuple[int, int]]:
    nm = subprocess.check_output([*compiler, "-print-prog-name=nm"], text=True).strip()
    output = subprocess.check_output([nm, "--defined-only", str(binary)], text=True)
    addresses = {fields[2]: int(fields[0], 16) for line in output.splitlines()
                 if len(fields := line.split()) == 3}
    image = PE(binary)
    sizes = {image.image_base + start: end - start for start, end, _ in image.runtime_functions}
    return {name: (address, addresses.get(name + "_end", address + sizes.get(address, 0)) - address)
            for name, address in addresses.items()}


def _symbols(binary: Path) -> dict[str, tuple[int, int]]:
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        opd = elf.get_section_index(".opd")
        descriptors = elf.get_section(opd) if opd is not None else None
        data = descriptors.data() if descriptors else b""
        symbols = {}
        for symbol in elf.get_section_by_name(".symtab").iter_symbols():
            if not symbol.name or symbol["st_shndx"] == "SHN_UNDEF":
                continue
            start = symbol["st_value"]
            if descriptors and symbol["st_shndx"] == opd and symbol["st_info"]["type"] == "STT_FUNC":
                # Ghidra exports code addresses. GNU ELFv1 symbols name the descriptor.
                offset = start - descriptors["sh_addr"]
                start, = unpack_from("<Q" if elf.little_endian else ">Q", data, offset)
            symbols[symbol.name] = start, symbol["st_size"]
        return symbols


def _typed_export(layout: Layout, binary: Path, arch: str, compiler: list[str],
                  flags: tuple[str, ...]) -> Path:
    arm = arch in PROFILES
    pe = arch in PE_ARCHES
    bias = 0x10000000 if pe else 0
    symbols = _pe_symbols(binary, compiler) if pe else _symbols(binary)
    path = layout.results / "pcre2test.typed.xml"
    if arch in SYMBOL_LANGUAGES:
        # Use exact symbol extents for the hooks and spares. This avoids
        # decompiling the several megabytes of statically linked Zig runtime.
        root = ET.Element("PROGRAM")
        ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER=SYMBOL_LANGUAGES[arch])
        if pe:
            # Exercise exports analyzed at a different image base.
            root.set("IMAGE_BASE", f"{PE(binary).image_base + bias:x}")
        ET.SubElement(root, "DATA")
        ET.SubElement(root, "SYMBOL_TABLE")
        ET.SubElement(root, "FUNCTIONS")
        symbol_extents = (*HOOKS, OVECTOR_COUNT, *SPARES, *(("recr_pcre2_spare_tables",) if pe else ()))
        if arch == PE_CFG:
            symbol_extents += ("recr_cfg_suppressed",)
        export = path
    else:
        target = Target(arch, None, "", None, None, True)
        export = _ghidra_export(layout, target, binary.name, processor=PROFILES[arch].processor if arm else None)
        if arm and PROFILES[arch].isa == "armv7a_thumb":
            export = join_thumb_aliases(export, binary)
        root = ET.parse(export).getroot()
        # The spare functions' exact extents include the entire NOP run.
        symbol_extents = SPARES
        if arch == "x86_64":
            symbol_extents += (INTERVAL,)
    functions = root.find("FUNCTIONS")

    def xml_address(value: str) -> int:
        return int(value.split(":")[-1], 16)

    if arm:
        # Newlib aliases can use a different name for the same Thumb entry.
        # Ghidra sometimes exports the tag as a one-byte function.
        entries = {xml_address(node.attrib["ENTRY_POINT"]) for node in functions}
        for node in list(functions):
            entry = xml_address(node.attrib["ENTRY_POINT"])
            symbol = symbols.get(node.attrib["NAME"])
            ranges = node.findall("ADDRESS_RANGE")
            if (entry & 1 and entry - 1 in entries and symbol and symbol[0] == entry
                    and len(ranges) == 1
                    and xml_address(ranges[0].attrib["START"]) == entry
                    and xml_address(ranges[0].attrib["END"]) == entry):
                functions.remove(node)

    def address(name: str) -> str:
        start = symbols[name][0]
        if arm and name != PERIOD:
            start &= ~1
        return f"{start + bias:08x}"

    ppc64 = Binary(binary) if arch in ("ppc64", "ppc64le") else None
    for name in symbol_extents:
        start, length = symbols[name]
        # LLVM includes a minimal traceback table in PPC64 function sizes.
        if ppc64 and length >= 16 and ppc64.read(start + length - 12, 12) == bytes(12):
            length -= 12
        start = start & ~1 if arm else start
        for node in functions.findall(f"FUNCTION[@NAME='{name}']"):
            functions.remove(node)
        function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=address(name))
        if not length:
            _fail(f"no extent for {name} in {binary}")
        ET.SubElement(function, "ADDRESS_RANGE", START=address(name), END=f"{start + bias + length - 1:x}")

    # Recr resolves typedefs globally while Ghidra exports multiple size_t
    # typedefs on ARM. Use the compiler's concrete ABI types here.
    size_type, uint32_type = "size_t", "uint32_t"
    if not pe:
        macros = subprocess.run(
            [*compiler, *flags, "-E", "-P", "-x", "c", "-"],
            input="__SIZE_TYPE__\n__UINT32_TYPE__\n", text=True, capture_output=True, check=True,
        ).stdout.splitlines()
        size_type, uint32_type = (value.replace("long unsigned", "unsigned long") for value in macros)

    # Recr's C import generator handles scalar and pointer types. Project PCRE2's
    # opaque handles to ABI-equivalent void pointers while retaining the address
    # and analyzed extent from Ghidra.
    for name, parameters in HOOKS.items():
        start = int(address(name), 16)
        matches = [node for node in functions.findall(f"FUNCTION[@NAME='{name}']")
                   if xml_address(node.attrib["ENTRY_POINT"]) == start]
        if len(matches) != 1:
            _fail(f"{export} has {len(matches)} entries for {name} at {start:#x}")
        function, = matches
        comment = function.find("TYPEINFO_CMT")
        if comment is None:
            comment = ET.SubElement(function, "TYPEINFO_CMT")
        parameters = parameters.replace("size_t", size_type).replace("uint32_t", uint32_type)
        comment.text = f"int {name}({parameters})"
        return_type = function.find("RETURN_TYPE")
        if return_type is None:
            return_type = ET.SubElement(function, "RETURN_TYPE")
        return_type.set("DATATYPE", "int")

    table = root.find("SYMBOL_TABLE")
    node = table.find(f"SYMBOL[@NAME='{PERIOD}']")
    if node is None:
        node = ET.SubElement(table, "SYMBOL", NAME=PERIOD, ADDRESS=address(PERIOD))
    data = root.find("DATA")
    entry = node.attrib["ADDRESS"]
    definition = data.find(f"DEFINED_DATA[@ADDRESS='{entry}']")
    if definition is None:
        definition = ET.SubElement(data, "DEFINED_DATA", ADDRESS=entry)
    definition.set("DATATYPE", "unsigned int")

    if pe:
        imported = ET.SubElement(functions, "FUNCTION", NAME="<EXTERNAL>::GetLastError", ENTRY_POINT="EXTERNAL:1")
        ET.SubElement(imported, "RETURN_TYPE", DATATYPE="DWORD")
        ET.SubElement(imported, "TYPEINFO_CMT").text = "DWORD GetLastError(void)"
    ET.ElementTree(root).write(path, encoding="utf-8")
    return path


def _arm_output(binary: Path, source: bytes, arch: str) -> tuple[int, bytes, bytes]:
    from unicorn import UC_HOOK_CODE
    from unicorn.arm_const import (
        UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2,
        UC_ARM_REG_R3, UC_ARM_REG_SP,
    )

    machine = PROFILES[arch].machine()
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        for segment in elf.iter_segments():
            if segment["p_type"] == "PT_LOAD" and segment["p_filesz"]:
                machine.mem_write(segment["p_vaddr"], segment.data())
        entry = elf.header.e_entry
    symbols = _symbols(binary)
    done = symbols["_exit"][0] & ~1
    io_entry = symbols["cortex_io"][0] & ~1
    streams = {1: bytearray(), 2: bytearray()}

    def io(cpu, _address, _size, _user_data):
        nonlocal source
        operation, fd, address, size = (
            cpu.reg_read(register)
            for register in (UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3)
        )
        if operation == 0 and fd == 0:
            chunk, source = source[:size], source[size:]
            if chunk:
                cpu.mem_write(address, chunk)
            count = len(chunk)
        elif operation == 1 and fd in streams:
            streams[fd].extend(cpu.mem_read(address, size))
            count = size
        else:
            _fail(f"unexpected {arch} I/O operation {operation} on fd {fd}")
        cpu.reg_write(UC_ARM_REG_R0, count)
        cpu.reg_write(UC_ARM_REG_PC, cpu.reg_read(UC_ARM_REG_LR))

    machine.hook_add(UC_HOOK_CODE, io, begin=io_entry, end=io_entry)
    machine.reg_write(UC_ARM_REG_SP, symbols["__stack_top"][0])
    machine.emu_start(entry, done, timeout=30_000_000)
    if machine.reg_read(UC_ARM_REG_PC) != done:
        _fail(f"{binary} did not finish the {arch} workload")
    return machine.reg_read(UC_ARM_REG_R0), bytes(streams[1]), bytes(streams[2])


def _execute(binary: Path, arch: str, source: bytes, *, expected_status: int = 0) -> bytes:
    if arch in PROFILES:
        status, stdout, stderr = _arm_output(binary, source, arch)
    else:
        runner = []
        if arch in QEMU_RUNNERS:
            runner.append(_runner(arch))
        if arch == "riscv64":
            runner.extend(("-L", str(_target(arch).sysroot)))
        program = [binary]
        env = None
        if arch in PE_ARCHES:
            runner = shlex.split(os.environ.get("WINE64", "wine"))
            if arch in PE_DLLS:
                program.insert(0, _layout(f"recr-pcre2/{arch}").source / "loader.exe")
            env = {**os.environ, "WINEDEBUG": "-all", "WINEDLLOVERRIDES": os.environ.get("WINEDLLOVERRIDES", "winemenubuilder.exe=d")}
        result = subprocess.run([*runner, *program, "-q", "-"], input=source,
                                capture_output=True, timeout=90 if env else 30, env=env)
        status, stdout, stderr = result.returncode, result.stdout, result.stderr
    if status != expected_status or stderr:
        _fail(f"{binary} returned {status} (expected {expected_status}), stderr {stderr!r}\n{stdout[-1000:]!r}")
    return stdout.replace(b"\r\n", b"\n") if arch in PE_ARCHES else stdout


def _check_output(binary: Path, arch: str, *, patched: bool) -> None:
    actual = _execute(binary, arch, _case_lines(None))
    expected = _case_lines(patched)
    if actual != expected:
        _fail(f"{binary} transcript differs\n"
              f"Expected stdout:\n{expected.decode()}Actual stdout:\n{actual.decode(errors='replace')}")


def _check_powerpc_hooks(binary: Path, output: Path) -> None:
    """Verify the code patch separately from the ABI-specific entry metadata."""
    original, patched = Binary(binary), Binary(output)
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        order = "little" if elf.little_endian else "big"
        symbols = elf.get_section_by_name(".symtab")
        opd = elf.get_section_by_name(".opd")
        if opd and patched.read(opd["sh_addr"], opd["sh_size"]) != opd.data():
            _fail(f"{output} changed the ELFv1 descriptors")
        for name in HOOKS:
            symbol, = symbols.get_symbol_by_name(name)
            start = symbol["st_value"]
            local = 0
            if opd:
                if symbol["st_shndx"] != elf.get_section_index(".opd"):
                    _fail(f"{binary} lacks the ELFv1 descriptor for {name}")
                start = int.from_bytes(original.read(start, 8), order)
            elif elf.elfclass == 64:
                if symbol["st_other"]["local"] != 3:
                    _fail(f"{binary} lacks the expected +8 ELFv2 local entry for {name}")
                local = 8
                if patched.read(start, local) != original.read(start, local):
                    _fail(f"{output} changed the global entry for {name}")
            branch = int.from_bytes(patched.read(start + local, 4), order)
            if branch & 0xfc000003 != 0x48000000:
                _fail(f"{output} lacks a relative B at the {name} hook site")


def _check_interval_patch(binary: Path, output: Path) -> None:
    """Follow the three rel32 jumps in the x86-64 image independently of recr."""
    patched = Binary(output)
    entry = _symbols(binary)[INTERVAL][0]

    def destination(address: int) -> int:
        opcode, displacement = unpack_from("<Bi", patched.read(address, 5))
        if opcode != 0xe9:
            _fail(f"missing interval jump at {address:#x} in {output}")
        return address + 5 + displacement

    handler = destination(entry)
    if patched.read(handler, 3) != bytes.fromhex("8d 7f 01"):
        _fail(f"interval jump did not reach adjust_interval in {output}")
    trampoline = destination(handler + 3)
    if patched.read(trampoline, 5) != Binary(binary).read(entry, 5):
        _fail(f"interval trampoline did not replay the displaced instructions in {output}")
    if destination(trampoline + 5) != entry + 5 or patched.read(entry + 5, 1) != b"\xc3":
        _fail(f"interval trampoline did not return to the original ret in {output}")


def _replay(binary: Path, patched: Path, stream: Path, receipt: Path, bits: int) -> None:
    image = Binary(binary)
    data = stream.read_bytes()
    word = bits // 8
    word_format = "I" if bits == 32 else "Q"
    header = Struct(f"<{word_format}{word_format}")
    check = Struct(f"<{word_format}{word_format}I")
    offset = 0
    marker = b"\xff" * word
    checked_ranges = []
    while data[offset:offset + word] != marker:
        address, length, expected = check.unpack_from(data, offset)
        if not length or crc32(image.read(address, length)) != expected:
            _fail(f"CRC32 mismatch at {address:#x} in {stream}")
        checked_ranges.append((address, length))
        offset += check.size
    offset += word

    ranges = []
    while data[offset:offset + word] != marker:
        address, length = header.unpack_from(data, offset)
        offset += header.size
        replacement = data[offset:offset + length]
        if not 0 < length == len(replacement) or any(
            left == right for left, right in zip(image.read(address, length), replacement, strict=True)
        ):
            _fail(f"invalid patch stream record at {address:#x} in {stream}")
        image.write(address, replacement)
        ranges.append((address, length))
        offset += length
    if checked_ranges != ranges:
        _fail(f"CRC32 records and diff records in {stream} cover different ranges")
    if data[offset:] != marker or _read_receipt(receipt) != ([], ranges):
        _fail(f"{stream} and {receipt} disagree")
    if image.image_bytes() != patched.read_bytes():
        _fail(f"replaying {stream} did not reproduce {patched}")


def _extension_inputs(layout: Layout, compiler: list[str], flags: tuple[str, ...]) -> list[str]:
    objects = {}
    for name in ("next", "subject"):
        obj = layout.root / f"{name}.o"
        _run([
            *compiler, *flags, "-ffreestanding", "-fno-pic", "-fno-pie",
            "-Os", "-ffunction-sections", "-c", str(HERE / f"recr_pcre2_{name}.c"), "-o", str(obj),
        ], cwd=layout.root, log_name=f"extension-{name}.log", logs=layout.logs)
        objects[name] = obj
    archive = layout.root / "libsubject.a"
    ar = ([compiler[0], "ar"] if _is_zig(compiler) else
          [subprocess.check_output([*compiler, "-print-prog-name=ar"], text=True).strip()])
    _run([*ar, "rcs", str(archive), str(objects["subject"])],
         cwd=layout.root, log_name="extension-archive.log", logs=layout.logs)
    return ["--", *flags, "-DPCRE2_ERROR_NOMATCH=-1", str(objects["next"]), str(archive)]


def _run_recr(
    layout: Layout, inputs: list[str], extension: list[str], output: Path, receipt: Path, *,
    backend: str | None, log_name: str, patch: Path | None = None,
) -> None:
    """Compare fresh builds on the same linked image, including its PE timestamps."""
    paths = {"-o": output, "-r": receipt}
    if patch is not None:
        paths["--patchstream"] = patch

    def run(script: Path, flags: list[str], directory: Path, log: str) -> None:
        outputs = [arg for flag, path in paths.items() for arg in (flag, str(directory / path.name))]
        # Both commands already start fresh processes. Set up their cold
        # environments here so neither relaunches and loses the CPU overrides.
        with cache.cold_environment() if backend else nullcontext() as env:
            cold = ["--cold-cache"] if backend else []
            _run([sys.executable, str(script), *inputs, *flags, *cold, *outputs, *extension],
                 cwd=layout.root, log_name=log, logs=layout.logs, env=env)

    flags = [f"--{backend}"] if backend else []
    run(PROJECT_ROOT / "recr.py", flags, layout.results, log_name)
    if backend:
        reference = layout.results / "cpu"
        reference.mkdir(exist_ok=True)
        run(HERE / "recr_cpu.py", [], reference, "cpu-" + log_name)
        for path in paths.values():
            expected = reference / path.name
            if path.read_bytes() != expected.read_bytes():
                _fail(f"{backend} output {path} differs from the CPU reference {expected}")


def _check(layout: Layout, arch: str, *, backend: str | None) -> None:
    binary, compiler, flags = _build(layout, arch)
    if arch in PROFILES:
        PROFILES[arch].verify(binary)
    if arch in powerpc_toolchain.RECR_PCRE2_TARGETS:
        with binary.open("rb") as stream:
            powerpc_toolchain.verify_abi(ELFFile(stream), arch)
    _check_output(binary, arch, patched=False)
    control = (layout.source / "testdata/testinput1").read_bytes()
    expected = _execute(binary, arch, control)
    if len(expected.splitlines()) < 7000:
        _fail(f"{binary} did not process the upstream control input")
    export = _typed_export(layout, binary, arch, compiler, flags)
    if arch in PE_ARCHES:
        compacted = layout.results / ("pcre2test.codezip" + binary.suffix)
        compacted_receipt = layout.results / "pcre2test.codezip.yaml"
        _run([sys.executable, str(PROJECT_ROOT / "codezip.py"), str(binary), str(export),
              "-o", str(compacted), "--receipt", str(compacted_receipt)],
             cwd=layout.root, log_name="codezip.log", logs=layout.logs)
        if not _verify_codezipped(binary, compacted, compacted_receipt)[0]:
            _fail(f"{compacted} did not reclaim space")
        _check_output(compacted, arch, patched=False)
        if _execute(compacted, arch, control) != expected:
            _fail(f"{compacted} changed the upstream control output")
    extension = _extension_inputs(layout, compiler, flags)
    if arch == "x86_64":
        extension.append("-DRECR_TEST_INTERVAL")
    if arch in PE_ARCHES:
        extension.append("-DRECR_TEST_PE")
    if arch == PE_CFG:
        extension.append("-DRECR_TEST_CFG")
    output = layout.results / ("pcre2test.recr" + (binary.suffix if arch in PE_ARCHES else ""))
    receipt = layout.results / "pcre2test.receipt.yaml"
    patch = layout.results / "pcre2test.patch"
    inputs = [
        str(binary), str(export), str(HERE / "recr_pcre2.re.c"),
        *([str(HERE / "recr_pcre2.re.s")] if arch == "x86_64" else []),
        *([str(HERE / "recr_pcre2_ppc64.re.s")] if arch in ("ppc64", "ppc64le") else []),
        *(["--cc", shlex.join(compiler)] if arch != PE_CFG else []),
    ]
    if arch in PE_ARCHES:
        full = layout.results / ("pcre2test.full" + binary.suffix)
        full_receipt = layout.results / "pcre2test.full.yaml"
        _run_recr(layout, inputs, extension, full, full_receipt, backend=backend, log_name="recr-full.log")
        if not _verify_codezipped(binary, full, full_receipt)[0] or PE(full).update_checksum():
            _fail(f"{full} has no remaining cleared space or has an invalid checksum")
        _check_output(full, arch, patched=True)
        if _execute(full, arch, control) != expected:
            _fail(f"{full} changed the upstream control output")
    _run_recr(layout, inputs, extension, output, receipt, backend=backend, log_name="recr.log", patch=patch)
    _verify_codezipped(binary, output, receipt)
    bits = 32 if arch in ("x86", "riscv32", *PROFILES, "mips32", "mips32le", "ppc32") else 64
    _replay(binary, output, patch, receipt, bits)
    if arch == "x86_64":
        _check_interval_patch(binary, output)
    if arch in powerpc_toolchain.RECR_PCRE2_TARGETS:
        _check_powerpc_hooks(binary, output)
    if arch in PE_ARCHES:
        original, hooked = PE(binary), PE(output)
        relocatable = arch != "pe-x86_64"
        if original.position_independent != relocatable or hooked.position_independent != relocatable:
            _fail(f"{output} did not preserve the expected base relocation mode")
        if not set(original.runtime_functions) < set(hooked.runtime_functions):
            _fail(f"{output} lost original unwind entries or has no extension unwind entries")
        if relocatable and not original.base_relocations.items() < hooked.base_relocations.items():
            _fail(f"{output} lost original base relocations or has no extension base relocations")
        if hooked.update_checksum():
            _fail(f"{output} has an invalid PE checksum")
        if arch == PE_CFG:
            cfg_before, cfg_after = original.guard_cf, hooked.guard_cf
            if not cfg_before.function_entries.items() < cfg_after.function_entries.items():
                _fail(f"{output} did not preserve the original CFG entries or register new targets")
            if cfg_before.flags != cfg_after.flags or len(cfg_after.function_entries) != len(cfg_before.function_entries) + 1:
                _fail(f"{output} changed the CFG policy or registered unnecessary targets")
            compacted_cfg = PE(compacted).guard_cf
            if compacted_cfg.function_entries != cfg_before.function_entries:
                _fail(f"{compacted} changed the CFG function table")
            compacted_image = PE(compacted)
            for rva in cfg_before.function_entries:
                address = original.image_base + rva
                if compacted_image.read(address, 6) != original.read(address, 6):
                    _fail(f"{compacted} changed an existing guarded target")
            _check_cfg_dispatch(hooked, cfg_after, cfg_before, layout, arch)
    _check_output(output, arch, patched=True)
    if _execute(output, arch, control) != expected:
        _fail(f"{output} changed the upstream control output")
    if arch in PROFILES:
        _check_raw(layout, binary, compiler, extension, arch=arch, backend=backend)
    print(f"PASS: {arch} upstream pcre2test stdout and patch replay")


def _check_cfg_dispatch(hooked: PE, after: GuardCF, before: GuardCF, layout: Layout, arch: str) -> None:
    """The Wine fixture's fallback terminates if the new target is suppressed."""
    target, = after.function_entries.keys() - before.function_entries.keys()
    table, = unpack_from("<Q", hooked.read(after.address + GUARD_FUNCTION_TABLE, 8))
    entry = list(after.function_entries).index(target)
    hooked.write(table + entry * (4 + after.extra_bytes) + 4, b"\x01")
    hooked.update_checksum()
    rejected = layout.results / "pcre2test.cfg-suppressed.dll"
    hooked.write_to_disk(rejected)
    _execute(rejected, arch, _case_lines(None), expected_status=23)



def _spare_ranges(symbols: dict[str, tuple[int, int]], regions: list[Region]) -> list[dict[str, int | str]]:
    ranges = []
    for name in SPARES:
        value, length = symbols[name]
        address = value & ~1
        region, = (r for r in regions if r.start_address <= address and address + length <= r.end_address)
        ranges.append(dict(address=address, length=length, permissions=format_permissions(region.flags)))
    return ranges


def _check_raw(
    layout: Layout, binary: Path, compiler: list[str], extension: list[str], *, arch: str, backend: str | None,
) -> None:
    """Feed recr a headerless ARM image, then rewrap its segments for Unicorn."""
    profile = PROFILES[arch]
    symbols = _symbols(binary)
    image = bytearray()
    regions = []
    file_regions = []
    mappings = []
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        for segment in elf.iter_segments("PT_LOAD"):
            address, size, memory, flags = (
                segment[key] for key in ("p_vaddr", "p_filesz", "p_memsz", "p_flags")
            )
            permissions = format_permissions(flags)
            if size:
                regions.append(dict(start_address=address, length=size,
                                    file_offset=len(image), permissions=permissions))
                file_regions.append(Region(address, len(image), size, flags))
                mappings.append((len(image), segment["p_offset"], size))
                image.extend(segment.data())
            if memory > size:
                regions.append(dict(start_address=address + size, length=memory - size,
                                    permissions=permissions))

    raw = layout.results / "pcre2test.bin"
    raw.write_bytes(image)
    functions = {}
    signatures = {name: f"int {name}({parameters});" for name, parameters in HOOKS.items()}
    signatures[OVECTOR_COUNT] = f"uint32_t {OVECTOR_COUNT}(void *);"
    # Include the code that materializes the heap limit in both input formats.
    for name in (*signatures, *SPARES, "_sbrk", *(("cortex_entry",) if profile.mixed else ())):
        address, length = symbols[name]
        functions[name] = dict(start_address=address & ~1, length=length)
        if profile.mixed:
            functions[name]["state"] = "thumb" if address & 1 else "arm"
        if name in signatures:
            functions[name]["declaration"] = signatures[name]
    document = {
        "binary": raw.name,
        "isa": profile.isa,
        "arm": profile.raw_abi,
        "regions": regions,
        "entry_points": [symbols["cortex_entry"][0]],
        "functions": functions,
        "symbols": {PERIOD: dict(address=symbols[PERIOD][0], declaration=f"extern unsigned int {PERIOD};")},
    }
    for mode, options in (("raw", []), ("codezipless", ["--codezipless"])):
        # Only newly reclaimed space is filled with 0xff during compaction.
        manifest = raw.with_suffix(f".{mode}.input.yaml")
        space = {"freed": _spare_ranges(symbols, file_regions)} if mode == "codezipless" else {}
        manifest.write_text(yaml.safe_dump({**document, **space}))
        output = layout.results / f"pcre2test.{mode}.bin"
        receipt = output.with_suffix(".yaml")
        inputs = [str(manifest), str(HERE / "recr_pcre2.re.c"), "--cc", shlex.join(compiler), *options]
        _run_recr(layout, inputs, extension, output, receipt, backend=backend if mode == "raw" else None,
                  log_name=f"recr-{mode}.log")

        patched = output.read_bytes()
        if len(patched) != len(image):
            _fail(f"{output} changed the raw image size")
        mapped = RawBinary(raw, file_regions)
        freed, modified = _read_receipt(receipt)
        if not freed or not modified:
            _fail(f"{receipt} must contain both remaining placement space and modified bytes")
        for address, length in freed:
            if mode == "raw":
                mapped.write(address, b"\xff" * length)
        for address, length in modified:
            offset = mapped.virtual_to_file(address)
            mapped.write(address, patched[offset:offset + length])
        if mapped.image_bytes() != patched:
            _fail(f"{output} changed bytes outside the ranges in {receipt}")

        wrapped = bytearray(binary.read_bytes())
        for raw_offset, elf_offset, size in mappings:
            wrapped[elf_offset:elf_offset + size] = patched[raw_offset:raw_offset + size]
        executable = output.with_suffix(".elf")
        executable.write_bytes(wrapped)
        _check_output(executable, arch, patched=True)



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHES, action="append",
                        help=f"target to test (repeatable, defaults to {', '.join(ELF_ARCHES)})")
    backends = parser.add_mutually_exclusive_group()
    for name in ("CUDA", "Vulkan"):
        backends.add_argument(f"--{name.lower()}", action="store_const", dest="backend", const=name.lower(),
                             help=f"require {name} during compaction")
    args = parser.parse_args()
    for arch in args.arch or ELF_ARCHES:
        _check(_source(arch), arch, backend=args.backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
