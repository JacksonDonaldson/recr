"""Check PCRE2 build options, upstream test selection and the Windows import."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shlex
import subprocess
import xml.etree.ElementTree as ET
from types import ModuleType, SimpleNamespace

import pytest

from arm_pcre2 import PROFILES, arm_compiler, join_thumb_aliases
import run_cortex_m3
import run_e2e
import run_recr_pcre2
from binary.raw import Region
from recompiler.exports import read_ghidra_exports
from recompiler.target import X86_64


@pytest.mark.parametrize("difference", [None, "-o", "-r", "--patchstream"])
def test_accelerated_recr_requires_identical_outputs(
    difference: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_e2e, "BUILD_ROOT", tmp_path)
    layout = run_e2e._layout("x86_64")
    layout.results.mkdir(parents=True)
    commands = []

    def build(command: list[str], **kwargs: object) -> None:
        commands.append(command)
        for flag in ("-o", "-r", "--patchstream"):
            path = Path(command[command.index(flag) + 1])
            changed = flag == difference and "--vulkan" in command
            path.write_bytes(flag.encode() + bytes([changed]))

    monkeypatch.setattr(run_recr_pcre2, "_run", build)
    output, receipt, patch = (layout.results / name for name in ("binary", "receipt", "patch"))

    def compare() -> None:
        run_recr_pcre2._run_recr(
            layout, ["image", "metadata", "hooks.re.c"], ["--", "subject.o"], output, receipt,
            backend="vulkan", log_name="recr.log", patch=patch,
        )

    if difference is None:
        compare()
    else:
        with pytest.raises(SystemExit, match="1"):
            compare()
        changed = {"-o": output, "-r": receipt, "--patchstream": patch}[difference]
        assert f"output {changed} differs from the CPU reference" in capsys.readouterr().err
    accelerated, cpu = commands
    assert accelerated[2:5] == cpu[2:5] == ["image", "metadata", "hooks.re.c"]
    assert accelerated[-2:] == cpu[-2:] == ["--", "subject.o"]
    assert "--vulkan" in accelerated and "--cold-cache" in accelerated
    assert Path(cpu[1]).name == "recr_cpu.py"
    assert "--vulkan" not in cpu and "--cuda" not in cpu


@pytest.mark.parametrize(("arch", "selector"), [
    ("mips32", "~3"), ("mips64le", "~3"),
    ("x86", "~3"), ("riscv32", "~3"), ("aarch64", "~3"),
    ("x86_64", ""), ("riscv64", ""),
])
def test_only_musl_skips_run_test_french_locale(
    arch: str, selector: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(f"{arch.upper()}_CC", raising=False)
    monkeypatch.setattr(run_e2e, "BUILD_ROOT", tmp_path)
    layout = run_e2e._layout(arch)
    (layout.source / "testdata").mkdir(parents=True)
    expected = layout.source / "testdata" / "grepoutput"
    original = b"pcre2grep: Failed to set locale locale.bad (obtained from LC_CTYPE)\nRC=2\n"
    expected.write_bytes(original)
    # Automake appends this variable to every test invocation.
    (layout.source / "Makefile").write_text(
        "check: RunTest.log RunGrepTest.log pcre2posix_test.log\n"
        "\t@echo 'Testsuite summary for PCRE2'\n"
        "\t@printf '%s\\n' '# PASS: 3' '# FAIL: 0' '# ERROR: 0' '# XPASS: 0'\n"
        "%.log:\n"
        "\t@printf '%s' $(AM_TESTS_FD_REDIRECT) > $@\n"
    )
    run_e2e._run_check(layout, run_e2e._target(arch), "check.log")
    assert (layout.source / "RunTest.log").read_text() == selector
    assert (layout.source / "RunGrepTest.log").read_bytes() == b""
    assert (layout.source / "pcre2posix_test.log").read_bytes() == b""
    assert expected.read_bytes() == original


@pytest.mark.parametrize(("runner", "arch"), [
    *((runner, arch) for runner in (run_cortex_m3, run_recr_pcre2) for arch in ("x86_64", *PROFILES)),
    (run_recr_pcre2, "riscv64"),
])
def test_pcre2_library_build_flags(
    runner: ModuleType, arch: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_e2e, "BUILD_ROOT", tmp_path)
    commands: list[list[str]] = []

    def record(command: list[str], **kwargs: object) -> None:
        commands.append(command)

    monkeypatch.setattr(runner, "_run", record)
    arm = arch in PROFILES
    if arch == "armv7a":
        def runtime(command: list[str], **kwargs: object) -> str:
            assert "-march=armv4t" in command and "-marm" in command
            return "/runtime/" + command[-1].split("=")[1]

        monkeypatch.setattr(subprocess, "check_output", runtime)
    layout = run_e2e._layout(arch)
    if runner is run_cortex_m3:
        runner._build(layout, "arm-none-eabi-gcc" if arm else "cc", arch=arch if arm else None)
    else:
        _, _, target_flags = runner._build(layout, arch)
        assert "-Wno-error=incompatible-pointer-types" not in target_flags
        assert "-DPCRE2_SUPPORT_LIBREADLINE=OFF" in commands[0]

    flag = "-Wno-error=incompatible-pointer-types"
    config = next(arg for arg in commands[0] if arg.startswith("-DCMAKE_C_FLAGS="))
    flags = shlex.split(config.split("=", 1)[1])
    assert (flag in flags) == arm
    if arm:
        assert set(PROFILES[arch].flags) <= set(flags)
        assert ("-marm" in flags) == (arch == "armv7a")
        assert ("-mpure-code" in flags) == arch.startswith("cortex_")
        assert ("-mfloat-abi=hard" in flags) == (arch in {"cortex_m4f", "cortex_m7", "cortex_m33"})
        assert any(arg.endswith("/arm_mixed.cmake") for arg in commands[0]) == (arch == "armv7a_mixed")
        assert ("-L/runtime" in commands[-1]) == (arch == "armv7a")
    assert all(flag not in command for command in commands[1:])


def test_arm_make_targets_cover_both_runners() -> None:
    def commands(*targets: str) -> list[tuple[str, str]]:
        output = subprocess.check_output(
            ["make", "-s", "--no-print-directory", "-C", str(run_e2e.TEST_DIR), "PYTHON=echo", *targets],
            text=True,
        )
        return [(Path(script).name, arch) for script, _, arch, *_ in map(shlex.split, output.splitlines())]

    corpus = [("run_cortex_m3.py", arch) for arch in PROFILES]
    assert commands(*(f"e2e-{arch.replace('_', '-')}" for arch in PROFILES)) == corpus
    assert commands("e2e-arm-pcre2") == [
        (script, arch) for arch in PROFILES for script in ("run_cortex_m3.py", "run_recr_pcre2.py")
    ]


def test_mixed_matchers_and_thumb_extent(tmp_path: Path) -> None:
    firmware = tmp_path / "firmware"
    source = tmp_path / "fixture.S"
    source.write_text("""
        .syntax unified
        .arm
        .global pcre2_match_8
        .type pcre2_match_8, %function
        pcre2_match_8: bx lr
        .size pcre2_match_8, . - pcre2_match_8
        .thumb
        .global pcre2_dfa_match_8
        .thumb_func
        pcre2_dfa_match_8: bx lr
        .size pcre2_dfa_match_8, . - pcre2_dfa_match_8
    """)
    profile = PROFILES["armv7a_mixed"]
    subprocess.run([arm_compiler("armv7a_mixed"), *profile.flags, "-nostdlib", "-Ttext=0x8000",
                    "-Wl,-e,pcre2_dfa_match_8", str(source), "-o", str(firmware)], check=True)
    profile.verify(firmware)
    with pytest.raises(ValueError, match="matcher states"):
        PROFILES["armv7a_thumb"].verify(firmware)
    with pytest.raises(ValueError, match="ABI"):
        replace(profile, abi="hard").verify(firmware)

    export = tmp_path / "fixture.xml"
    root = ET.Element("PROGRAM")
    functions = ET.SubElement(root, "FUNCTIONS")
    for address, name in (("8000", "pcre2_match_8"), ("8001", "pcre2_match_8"),
                          ("8004", "pcre2_dfa_match_8"), ("8005", "alias")):
        node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=address)
        ET.SubElement(node, "ADDRESS_RANGE", START=address, END=address)
    ET.ElementTree(root).write(export)
    assert join_thumb_aliases(export, firmware) == export
    node.set("NAME", "pcre2_dfa_match_8")
    ET.ElementTree(root).write(export)
    joined = join_thumb_aliases(export, firmware)
    assert joined != export and len(ET.parse(export).find("FUNCTIONS")) == 4
    ranges = ET.parse(joined).findall("FUNCTIONS/FUNCTION/ADDRESS_RANGE")
    assert [(item.get("START"), item.get("END")) for item in ranges] == [
        ("8000", "8000"), ("8001", "8001"), ("8004", "8005"),
    ]


def test_cortex_spares_inherit_their_elf_permissions() -> None:
    names = run_recr_pcre2.SPARES
    addresses = (0x1000, 0x2000, 0x2010, 0x2020)
    symbols = {name: (start | 1, 16) for name, start in zip(names, addresses, strict=True)}
    regions = [Region(0x1000, 0, 16, 5), Region(0x2000, 16, 48, 7)]
    assert run_recr_pcre2._spare_ranges(symbols, regions) == [
        {"address": address, "length": 16, "permissions": "rx" if address == 0x1000 else "rwx"}
        for address in addresses
    ]


def test_pe_export_resolves_get_last_error_from_the_iat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = 0x140000000
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    names = (
        *run_recr_pcre2.HOOKS, *run_recr_pcre2.SPARES, run_recr_pcre2.PERIOD,
        run_recr_pcre2.OVECTOR_COUNT, "recr_pcre2_spare_tables",
    )
    symbols = {name: (base + 0x1000 + i * 16, 16) for i, name in enumerate(names)}
    monkeypatch.setattr(run_recr_pcre2, "_pe_symbols", lambda *_: symbols)
    monkeypatch.setattr(run_recr_pcre2, "PE", lambda _: SimpleNamespace(image_base=base))
    xml = run_recr_pcre2._typed_export(layout, tmp_path / "fixture.exe", "pe-x86_64", [], ())
    target = replace(X86_64, pe_image_base=base)
    slot = base + 0x4000
    exports = read_ghidra_exports(xml, [], [], target, dll_imports={"GetLastError": {slot}})
    assert exports.addresses["__imp_GetLastError"] == {slot}
    assert exports.declarations["GetLastError"] == (
        "extern __attribute__((dllimport)) unsigned long GetLastError(void);"
    )
    assert "GetLastError" not in read_ghidra_exports(xml, [], [], target).declarations

@pytest.mark.parametrize("arch,cpu,abi", [
    ("mips32", "mips", "musleabihf"), ("mips32le", "mipsel", "musleabihf"),
    ("mips64", "mips64", "muslabi64"), ("mips64le", "mips64el", "muslabi64"),
])
def test_mips_pcre2_targets(arch, cpu, abi, monkeypatch):
    monkeypatch.delenv(f"{arch.upper()}_CC", raising=False)
    monkeypatch.setenv("ZIG", "zig")
    monkeypatch.setenv(f"{arch.upper()}_QEMU", f"/bin/qemu-{cpu}")
    target = run_e2e._target(arch)
    assert target.compiler == f"zig cc -target {cpu}-linux-{abi}"
    assert target.runner == run_recr_pcre2._runner(arch) == f"/bin/qemu-{cpu}"
    assert target.real_name("pcre2grep") == f"pcre2grep.{arch}"
    assert target.configure_host == f"{cpu}-linux-musl"
    assert "-static" in target.ldflags
    assert not any(flag.startswith("-Wl,-T,") for flag in target.ldflags)
    assert ("-Wl,--image-base=0x1000000" in target.ldflags) == ("32" in arch)
    assert {"-mno-abicalls", "-fno-pic", "-G0", f"-march={arch[:6]}r2"} <= set(target.cflags)
