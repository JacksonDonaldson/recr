#!/usr/bin/env python3
"""Run pinned pcre2 on the host and on ARM firmware before and after codezip."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys

from elftools.elf.elffile import ELFFile

from grep_corpus import _subjects, _testdata_files, extract
from run_e2e import (
    PCRE2_COMMIT, Binary, Layout, Target, X86_LAYOUT, _checkout, _fail, _ghidra_export, _git_head,
    _layout, _parse_export, _prepare_dirs, _run, _verify_codezipped, _write_json, pcre2_cmake_flags,
    PROJECT_ROOT,
)
from arm_pcre2 import PROFILES, arm_compiler, join_thumb_aliases
from ir import Address, InstructionType
from isa import create_isa
from test.e2e.compactness import add_raise_minima, check_compactness


_HERE = Path(__file__).resolve().parent
_NAME = "cortex_m3"
# (pattern, subject, options). These cases also check the host oracle's first results.
_SEEDS = (
    (b"^(a+)(b+)$", b"aaabb", 0),
    (b"^(a+)(b+)$", b"bbaa", 0),
    (b"(", b"", 0),
    (rb"^\p{Greek}+$", "αβγ".encode(), 1),
)


def _collect(source: Path) -> dict[tuple[bytes, bytes, int], None]:
    cases = dict.fromkeys(_SEEDS)
    for path in _testdata_files(source):
        current = None
        subjects = 0
        for line in path.read_bytes().split(b"\n"):
            if line.startswith(b"/"):
                if current is not None and not subjects:
                    cases[current.text, b"abc ABC 0123456789", int(current.mode == "utf")] = None
                current = next(iter(extract(line, path.name)), None)
                subjects = 0
                continue
            if current is None or subjects >= 4:
                continue
            data = line.lstrip(b" \t").partition(b"\\=")[0]
            for subject in _subjects(data, utf=current.mode == "utf"):
                cases[current.text, subject, int(current.mode == "utf")] = None
                subjects += 1
        if current is not None and not subjects:
            cases[current.text, b"abc ABC 0123456789", int(current.mode == "utf")] = None
    return cases


def _c_string(data: bytes) -> str:
    return '"' + "".join(f"\\x{byte:02x}" for byte in data) + '"'


def _build(layout: Layout, compiler: str, *, arch: str | None = None) -> Path:
    name = "arm" if arch else "host"
    build = layout.root / name
    flags = ("-O0", "-g", "-fno-inline", "-fno-pic", "-fno-pie")
    configure = []
    if arch:
        flags += PROFILES[arch].flags
        configure.extend(PROFILES[arch].cmake_options())
        configure.extend(("-DCMAKE_SYSTEM_NAME=Generic", "-DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY"))
    _run([
        "cmake", "-S", str(layout.source), "-B", str(build),
        f"-DCMAKE_C_COMPILER={compiler}", pcre2_cmake_flags(flags, arm=arch is not None),
        "-DPCRE2_BUILD_TESTS=OFF", "-DPCRE2_BUILD_PCRE2GREP=OFF", "-DPCRE2_SUPPORT_JIT=OFF",
        "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_STATIC_LIBS=ON", *configure,
    ], cwd=layout.root, log_name=f"configure-{name}.log", logs=layout.logs)
    _run([
        "cmake", "--build", str(build), "--target", "pcre2-8-static", "--parallel", "4",
    ], cwd=layout.root, log_name=f"build-{name}.log", logs=layout.logs)

    options = ["-no-pie"]
    output = layout.source / ("pcre2-firmware" if arch else "pcre2-oracle")
    if arch:
        if PROFILES[arch].mixed:
            # Keep the three Thumb sites away from potential ARM MOVW targets.
            options.extend(("-DMIXED_ARM", "-Wl,--section-start,.outline=0x080fe800"))
        options.extend((
            *PROFILES[arch].runtime([compiler]), "-DCORTEX_M3", "-nostartfiles", "--specs=nosys.specs",
            "-Wl,-u,pcre2_jit_compile_8",
            f"-Wl,-T,{_HERE / 'cortex_m3.ld'}",
        ))
    _run([
        compiler, *flags, *options, "-I", str(build / "interface"), "-I", str(layout.root),
        str(_HERE / "cortex_m3_pcre2.c"), str(build / "libpcre2-8.a"), "-o", str(output),
    ], cwd=layout.root, log_name=f"link-{name}.log", logs=layout.logs)
    return output


def _emulate(path: Path, arch: str) -> bytes:
    from unicorn.arm_const import UC_ARM_REG_PC, UC_ARM_REG_SP

    machine = PROFILES[arch].machine()
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        for segment in elf.iter_segments():
            if segment["p_type"] == "PT_LOAD" and segment["p_filesz"]:
                machine.mem_write(segment["p_vaddr"], segment.data())
        symbols = elf.get_section_by_name(".symtab")
        entries = {symbol.name: symbol.entry for symbol in symbols.iter_symbols()}
        entry = elf.header.e_entry
    done = entries["cortex_done"]["st_value"] & ~1
    machine.reg_write(UC_ARM_REG_SP, entries["__stack_top"]["st_value"])
    machine.emu_start(entry, done, timeout=180_000_000)
    if machine.reg_read(UC_ARM_REG_PC) != done:
        _fail(f"{path.name} did not finish the pcre2 workload")
    count = int.from_bytes(machine.mem_read(entries["cortex_words"]["st_value"], 4), "little")
    buffer = entries["cortex_results"]
    if not 0 < count * 4 <= buffer["st_size"]:
        _fail(f"{path.name} reported an invalid result word count {count}")
    return bytes(machine.mem_read(buffer["st_value"], count * 4))


def _compare(expected: bytes, actual: bytes, description: str) -> None:
    if expected != actual:
        first = next((i // 4 for i, (x, y) in enumerate(zip(expected, actual)) if x != y), None)
        _fail(f"{description} differs (first differing word {first}, "
              f"expected {len(expected)} bytes, got {len(actual)})")


def _verify_outline(firmware: Path, output: Path, arch: str) -> None:
    isa = create_isa(PROFILES[arch].isa)
    with firmware.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        sites = [
            (symbols.get_symbol_by_name(f"cortex_outline_{name}")[0]["st_value"] & ~1) + (2 if isa.thumb else 4)
            for name in "abc"
        ]
    binary = Binary(output)
    targets = set()
    for address in sites:
        call = isa.decode_flows(binary, address)
        if call.type is not InstructionType.CALL or call.flows_to[1] != Address.absolute(address + 4):
            _fail(f"expected a {arch} outline call with its continuation at {address:#x}")
        targets.add(call.flows_to[0].value)
    if len(targets) != 1:
        _fail(f"the {arch} outline calls did not share a body")


def _host_comparable(data: bytes, cases: int) -> tuple[tuple[int, ...], ...]:
    """Normalize resource limits for comparisons across different pointer widths."""
    # PCRE2_ERROR_DFA_WSSIZE, MATCHLIMIT, DEPTHLIMIT, and HEAPLIMIT can differ
    # when the DFA matcher allocates recursion frames on 32-bit and 64-bit hosts.
    resource_status = {-43, -47, -53, -63}
    words = iter(struct.iter_unpack("<i", data))
    records = []
    for _ in range(cases):
        (error,), (offset,) = next(words), next(words)
        record = [error, offset]
        if not error:
            for _ in range(2):
                status, = next(words)
                record.append(-63 if status in resource_status else status)
                record.extend(next(words)[0] for _ in range(max(0, status) * 2))
        records.append(tuple(record))
    if next(words, None) is not None:
        _fail("pcre2 produced records beyond the end of the input corpus")
    return tuple(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=PROFILES, default=_NAME)
    add_raise_minima(parser)
    args = parser.parse_args(argv)
    try:
        import unicorn
    except ImportError:
        _fail("install Unicorn with python -m pip install 'unicorn>=2,<3' to run the ARM workload")
    arch = args.arch
    profile = PROFILES[arch]
    layout = _layout(arch)
    _prepare_dirs(layout)
    if not layout.source.exists() and X86_LAYOUT.source.is_dir() and _git_head(X86_LAYOUT) == PCRE2_COMMIT:
        _run([
            "git", "clone", "--no-local", str(X86_LAYOUT.source), str(layout.source),
        ], cwd=layout.root, log_name="git-clone.log", logs=layout.logs)
    _checkout(layout)
    cases = _collect(layout.source)
    if len(cases) < 1000:
        _fail(f"expected the full pcre2 testdata corpus, found only {len(cases)} inputs")
    (layout.root / "cortex_m3_corpus.inc").write_text("".join(
        f"{{{_c_string(pattern)}, {_c_string(subject)}, {'PCRE2_UTF' if utf else '0'}}},\n"
        for pattern, subject, utf in cases
    ))
    host = _build(layout, os.environ.get("CC", "cc"))
    compiler = arm_compiler(arch)
    firmware = _build(layout, compiler, arch=arch)
    profile.verify(firmware)
    expected = subprocess.run([host], check=True, capture_output=True, timeout=180).stdout
    # The first pattern matches the whole subject and captures its two groups.
    if tuple(int.from_bytes(expected[i:i + 4], "little") for i in range(0, 36, 4)) != (
        0, 0, 3, 0, 5, 0, 3, 3, 5,
    ):
        _fail("native pcre2 did not return the expected opening capture vector")
    print(f"running {len(cases)} pcre2 cases in Unicorn {profile.cpu} mode", flush=True)
    original = _emulate(firmware, arch)
    host_records = _host_comparable(expected, len(cases))
    arm_records = _host_comparable(original, len(cases))
    for index, (host_record, arm_record) in enumerate(zip(host_records, arm_records, strict=True)):
        if host_record != arm_record:
            _fail(f"original firmware differs from native pcre2 on case {index + 1}. "
                  f"Expected {host_record}, got {arm_record}")

    target = Target(arch, None, compiler, None, None, True)
    export = _ghidra_export(layout, target, firmware.name, processor=profile.processor)
    if profile.isa == "armv7a_thumb":
        export = join_thumb_aliases(export, firmware)
    functions = _parse_export(export, target, expected_isa="cortex_m3" if profile.cortex else "armv7a")
    output = layout.results / f"{firmware.name}.codezip"
    receipt = layout.results / "receipt.yaml"
    _run([
        sys.executable, str(PROJECT_ROOT / "codezip.py"), str(firmware), str(export),
        "-o", str(output), "--receipt", str(receipt),
    ], cwd=layout.root, log_name="codezip.log", logs=layout.logs)
    freed, ranges, modified = _verify_codezipped(firmware, output, receipt)
    if not freed:
        _fail(f"the {arch} workload reclaimed no space")
    _verify_outline(firmware, output, arch)
    _compare(original, _emulate(output, arch), "compacted firmware output from original firmware")
    _write_json(layout.results / "summary.json", {
        "arch": arch, "float_abi": profile.abi, "cases": len(cases), "commit": PCRE2_COMMIT,
        "emulator": f"Unicorn {unicorn.__version__}",
        "functions": functions, "freed_bytes": freed, "freed_ranges": ranges,
        "modified_ranges": modified, "result_words": len(original) // 4, "outline_sites": 3,
    })
    check_compactness({f"{arch}/{firmware.name}": (firmware, freed)}, raise_minima=args.raise_minima)
    print(f"PASS: {len(cases)} pcre2 cases, {freed} bytes reclaimed in {ranges} ranges")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
