#!/usr/bin/env python3
"""Exercise recr against upstream pcre2test on four architectures."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from struct import Struct

from elftools.elf.elffile import ELFFile
import yaml

from run_e2e import (
    Layout, PCRE2_COMMIT, PROJECT_ROOT, X86_LAYOUT, Target, _checkout, _fail, _ghidra_export,
    _git_head, _layout, _prepare_dirs, _read_receipt, _run, _target, _verify_codezipped,
)
from binary.binary import Binary
from binary.raw import RawBinary, Region

HERE = Path(__file__).resolve().parent
ARCHES = ("x86_64", "riscv32", "riscv64", "cortex_m3")
ARM_FLAGS = ("-mcpu=cortex-m3", "-mthumb", "-mfloat-abi=soft", "-mpure-code")
RV32_FLAGS = ("-march=rv32imafdc", "-mabi=ilp32d")
RISC_RUNNERS = {
    "riscv32": ("RISCV32_QEMU", "qemu-riscv32"),
    "riscv64": ("RISCV64_QEMU", "qemu-riscv64"),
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
    variable, name = RISC_RUNNERS[arch]
    command = os.environ.get(variable) or shutil.which(name + "-static") or shutil.which(name)
    if not command:
        _fail(f"set {variable} to a {name} executable")
    return command


def _build(layout: Layout, arch: str) -> tuple[Path, list[str], tuple[str, ...]]:
    arm = arch == "cortex_m3"
    rv32 = arch == "riscv32"
    rv64 = arch == "riscv64"
    if arm:
        compiler = shlex.split(os.environ.get("CORTEX_M3_CC", "arm-none-eabi-gcc"))
        target_flags = ARM_FLAGS
        cmake_compiler = compiler
    elif rv32:
        compiler = shlex.split(os.environ.get("RISCV32_CC", "riscv64-linux-gnu-gcc"))
        target_flags = RV32_FLAGS
        cmake_compiler = [os.environ.get("ZIG", "zig"), "cc", "-target", "riscv32-linux-musl"]
    else:
        compiler = shlex.split(_target(arch).compiler)
        target_flags = ("-mno-relax",) if rv64 else ()
        cmake_compiler = compiler

    # Hook entry validation requires every local branch to have a known target.
    flags = ("-O0", "-g", "-fno-inline", "-fno-pie", "-fno-pic", "-fno-jump-tables")
    build_flags = (*flags, *target_flags)
    if rv32:
        # Zig's debug instrumentation adds a final non-returning call to some
        # functions and pushes the matchers outside a single JAL's reach.
        build_flags = (*flags, "-mno-relax", "-fno-stack-protector", "-fno-sanitize=all")
    options = []
    if arm or rv32 or rv64:
        options += ["-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY"]
    if arm:
        options += ["-DCMAKE_SYSTEM_NAME=Generic"]
    elif rv32 or rv64:
        options += ["-DCMAKE_SYSTEM_NAME=Linux", f"-DCMAKE_SYSTEM_PROCESSOR={arch}"]
    build = layout.root / "build"
    _run([
        "cmake", "-S", str(layout.source), "-B", str(build),
        f"-DCMAKE_C_COMPILER={';'.join(cmake_compiler)}",
        f"-DCMAKE_C_FLAGS={shlex.join(build_flags)}", *options,
        "-DPCRE2_BUILD_TESTS=OFF", "-DPCRE2_BUILD_PCRE2GREP=OFF",
        "-DPCRE2_SUPPORT_JIT=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_STATIC_LIBS=ON",
    ], cwd=layout.root, log_name="configure.log", logs=layout.logs)
    _run([
        "cmake", "--build", str(build), "--target", "pcre2-8-static", "pcre2-posix-static",
        "--parallel", "4",
    ], cwd=layout.root, log_name="build.log", logs=layout.logs)

    spare = build / "space.o"
    _run([
        *compiler, *target_flags, "-c", str(HERE / "recr_pcre2_space.S"), "-o", str(spare),
    ], cwd=layout.root, log_name="space.log", logs=layout.logs)
    output = layout.source / "pcre2test"
    link = ["-no-pie"]
    if arm:
        link += [
            "-nostartfiles", "--specs=nosys.specs", f"-Wl,-T,{HERE / 'cortex_m3.ld'}",
            str(HERE / "recr_pcre2_cortex_io.c"),
        ]
    elif rv32:
        link += ["-static"]
    elif rv64:
        link += ["-Wl,--no-relax"]
    _run([
        *cmake_compiler, *build_flags, *link, "-DHAVE_CONFIG_H",
        "-I", str(build / "interface"), "-I", str(build / "src"),
        str(layout.source / "src/pcre2test.c"), str(spare),
        str(build / "libpcre2-posix.a"), str(build / "libpcre2-8.a"),
        "-o", str(output),
    ], cwd=layout.root, log_name="link.log", logs=layout.logs)
    return output, compiler, target_flags


def _source(arch: str) -> Layout:
    layout = _layout(f"recr-pcre2/{arch}")
    _prepare_dirs(layout)
    if not layout.source.exists():
        for cached in (_layout("recr-pcre2/x86_64"), X86_LAYOUT):
            if not (cached.source / ".git").is_dir() or _git_head(cached) != PCRE2_COMMIT:
                continue
            _run([
                "git", "clone", "--no-local", str(cached.source), str(layout.source),
            ], cwd=layout.root, log_name="git-clone.log", logs=layout.logs)
            break
    _checkout(layout)
    return layout


def _symbols(binary: Path) -> dict[str, tuple[int, int]]:
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        return {
            symbol.name: (symbol["st_value"], symbol["st_size"])
            for symbol in elf.get_section_by_name(".symtab").iter_symbols()
            if symbol.name and symbol["st_shndx"] != "SHN_UNDEF"
        }


def _typed_export(layout: Layout, binary: Path, arch: str, compiler: list[str],
                  flags: tuple[str, ...]) -> Path:
    arm = arch == "cortex_m3"
    symbols = _symbols(binary)
    path = layout.results / "pcre2test.typed.xml"
    if arch == "riscv32":
        # Use exact symbol extents for the hooks and spares. This avoids
        # decompiling the several megabytes of statically linked Zig runtime.
        root = ET.Element("PROGRAM")
        ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="RISCV:LE:32:default:gcc")
        ET.SubElement(root, "DATA")
        ET.SubElement(root, "SYMBOL_TABLE")
        ET.SubElement(root, "FUNCTIONS")
        symbol_extents = (*HOOKS, OVECTOR_COUNT, *SPARES)
        export = path
    else:
        target = Target(arch, None, "", None, None, True)
        export = _ghidra_export(layout, target, binary.name, processor="ARM:LE:32:Cortex" if arm else None)
        root = ET.parse(export).getroot()
        # The spare functions' exact extents include the entire NOP run.
        symbol_extents = SPARES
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
        return f"{start:08x}"

    for name in symbol_extents:
        start, length = symbols[name]
        start = start & ~1 if arm else start
        for node in functions.findall(f"FUNCTION[@NAME='{name}']"):
            functions.remove(node)
        function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=address(name))
        ET.SubElement(function, "ADDRESS_RANGE", START=address(name), END=f"{start + length - 1:x}")

    # Recr resolves typedefs globally while Ghidra exports multiple size_t
    # typedefs on Cortex-M3. Use the compiler's concrete ABI types here.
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

    ET.ElementTree(root).write(path, encoding="utf-8")
    return path


def _cortex_output(binary: Path, source: bytes) -> tuple[int, bytes, bytes]:
    from unicorn import Uc, UC_ARCH_ARM, UC_HOOK_CODE, UC_MODE_MCLASS, UC_MODE_THUMB
    from unicorn.arm_const import (
        UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2,
        UC_ARM_REG_R3, UC_ARM_REG_SP, UC_CPU_ARM_CORTEX_M3,
    )

    machine = Uc(UC_ARCH_ARM, UC_MODE_MCLASS | UC_MODE_THUMB)
    machine.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M3)
    machine.mem_map(0x08000000, 16 * 1024 * 1024)
    machine.mem_map(0x20000000, 32 * 1024 * 1024)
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
            _fail(f"unexpected Cortex-M3 I/O operation {operation} on fd {fd}")
        cpu.reg_write(UC_ARM_REG_R0, count)
        cpu.reg_write(UC_ARM_REG_PC, cpu.reg_read(UC_ARM_REG_LR))

    machine.hook_add(UC_HOOK_CODE, io, begin=io_entry, end=io_entry)
    machine.reg_write(UC_ARM_REG_SP, symbols["__stack_top"][0])
    machine.emu_start(entry, done, timeout=30_000_000)
    if machine.reg_read(UC_ARM_REG_PC) != done:
        _fail(f"{binary} did not finish the Cortex-M3 workload")
    return machine.reg_read(UC_ARM_REG_R0), bytes(streams[1]), bytes(streams[2])


def _execute(binary: Path, arch: str, source: bytes) -> bytes:
    if arch == "cortex_m3":
        status, stdout, stderr = _cortex_output(binary, source)
    else:
        runner = []
        if arch in RISC_RUNNERS:
            runner.append(_runner(arch))
        if arch == "riscv64":
            runner.extend(("-L", str(_target(arch).sysroot)))
        result = subprocess.run([*runner, binary, "-q", "-"], input=source,
                                capture_output=True, timeout=30)
        status, stdout, stderr = result.returncode, result.stdout, result.stderr
    if status or stderr:
        _fail(f"{binary} returned {status}, stderr {stderr!r}\n{stdout[-1000:]!r}")
    return stdout


def _check_output(binary: Path, arch: str, *, patched: bool) -> None:
    actual = _execute(binary, arch, _case_lines(None))
    expected = _case_lines(patched)
    if actual != expected:
        _fail(f"{binary} transcript differs\n"
              f"Expected stdout:\n{expected.decode()}Actual stdout:\n{actual.decode(errors='replace')}")


def _replay(binary: Path, patched: Path, stream: Path, receipt: Path, bits: int) -> None:
    image = Binary(binary)
    data = stream.read_bytes()
    word = bits // 8
    header = Struct("<II" if bits == 32 else "<QQ")
    offset = 0
    ranges = []
    marker = b"\xff" * word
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
    _run(["ar", "rcs", str(archive), str(objects["subject"])],
         cwd=layout.root, log_name="extension-archive.log", logs=layout.logs)
    return ["--", *flags, "-DPCRE2_ERROR_NOMATCH=-1", str(objects["next"]), str(archive)]


def _check(layout: Layout, arch: str, *, cuda: bool) -> None:
    binary, compiler, flags = _build(layout, arch)
    _check_output(binary, arch, patched=False)
    control = (layout.source / "testdata/testinput1").read_bytes()
    expected = _execute(binary, arch, control)
    if len(expected.splitlines()) < 7000:
        _fail(f"{binary} did not process the upstream control input")
    export = _typed_export(layout, binary, arch, compiler, flags)
    extension = _extension_inputs(layout, compiler, flags)
    output = layout.results / "pcre2test.recr"
    receipt = layout.results / "pcre2test.receipt.yaml"
    patch = layout.results / "pcre2test.patch"
    command = [
        sys.executable, str(PROJECT_ROOT / "recr.py"), str(binary), str(export),
        str(HERE / "recr_pcre2.rec"), "--cc", shlex.join(compiler),
        "-o", str(output), "-r", str(receipt), "--patchstream", str(patch),
        *(["--cuda"] if cuda else []), *extension,
    ]
    _run(command, cwd=layout.root, log_name="recr.log", logs=layout.logs)
    _verify_codezipped(binary, output, receipt)
    _replay(binary, output, patch, receipt, 32 if arch in ("riscv32", "cortex_m3") else 64)
    _check_output(output, arch, patched=True)
    if _execute(output, arch, control) != expected:
        _fail(f"{output} changed the upstream control output")
    if arch == "cortex_m3":
        _check_raw(layout, binary, compiler, extension)
    print(f"PASS: {arch} upstream pcre2test stdout and patch replay")


def _check_raw(layout: Layout, binary: Path, compiler: list[str], extension: list[str]) -> None:
    """Feed recr a headerless Cortex image, then rewrap its segments for Unicorn."""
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
            permissions = "r" + ("w" if flags & 2 else "") + ("x" if flags & 1 else "")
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
    for name in (*signatures, *SPARES):
        address, length = symbols[name]
        functions[name] = dict(start_address=address & ~1, length=length)
        if name in signatures:
            functions[name]["declaration"] = signatures[name]
    manifest = raw.with_suffix(".yaml")
    manifest.write_text(yaml.safe_dump({
        "binary": raw.name,
        "isa": "cortex_m3",
        "regions": regions,
        "entry_points": [symbols["cortex_entry"][0]],
        "functions": functions,
        "symbols": {PERIOD: dict(address=symbols[PERIOD][0], declaration=f"extern unsigned int {PERIOD};")},
        "freed": [dict(address=symbols[name][0] & ~1, length=symbols[name][1]) for name in SPARES],
    }))
    for mode, options in (("raw", []), ("codezipless", ["--codezipless"])):
        output = layout.results / f"pcre2test.{mode}.bin"
        receipt = output.with_suffix(".yaml")
        _run([
            sys.executable, str(PROJECT_ROOT / "recr.py"), str(manifest),
            str(HERE / "recr_pcre2.rec"), "--cc", shlex.join(compiler),
            "-o", str(output), "-r", str(receipt), *options, *extension,
        ], cwd=layout.root, log_name=f"recr-{mode}.log", logs=layout.logs)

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
        _check_output(executable, "cortex_m3", patched=True)



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHES, action="append",
                        help="architecture to test (repeatable, defaults to all four)")
    parser.add_argument("--cuda", action="store_true",
                        help="require CUDA on x86-64 and RISC-V")
    args = parser.parse_args()
    for arch in args.arch or ARCHES:
        _check(_source(arch), arch, cuda=args.cuda and arch != "cortex_m3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
