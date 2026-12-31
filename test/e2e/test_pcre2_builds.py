"""Check PCRE2 build options, upstream test selection and the Windows import."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from types import ModuleType, SimpleNamespace

from elftools.elf.elffile import ELFFile
import pytest

from arm_pcre2 import PROFILES, arm_compiler, join_thumb_aliases
import cache
import codezip
import gpu
import recr
import run_cortex_m3
import run_e2e
import run_recr_pcre2
from binary.binary import Binary
from binary.raw import Region
from recompiler.exports import read_ghidra_exports
from recompiler.target import X86_64
from test import powerpc_toolchain
from test.e2e.powerpc_pcre2 import check_decoding, pcre2_export


@pytest.mark.parametrize("backend", ["vulkan", "cuda"])
@pytest.mark.parametrize("difference", [None, "-o", "-r", "--patchstream"])
def test_accelerated_recr_requires_identical_outputs(
    backend: str, difference: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_e2e, "BUILD_ROOT", tmp_path)
    layout = run_e2e._layout("x86_64")
    layout.results.mkdir(parents=True)
    commands = []
    environments = []

    def build(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        env = kwargs.get("env")
        assert isinstance(env, dict)
        assert Path(env["TMPDIR"]).is_dir()
        environments.append(env)
        for flag in ("-o", "-r", "--patchstream"):
            path = Path(command[command.index(flag) + 1])
            changed = flag == difference and f"--{backend}" in command
            path.write_bytes(flag.encode() + bytes([changed]))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", build)
    output, receipt, patch = (layout.results / name for name in ("binary", "receipt", "patch"))

    def compare() -> None:
        run_recr_pcre2._run_recr(
            layout, ["image", "metadata", "hooks.re.c"], ["--", "subject.o"], output, receipt,
            backend=backend, log_name="recr.log", patch=patch,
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
    assert f"--{backend}" in accelerated and "--cold-cache" in accelerated
    assert Path(cpu[1]).name == "recr_cpu.py"
    assert "--vulkan" not in cpu and "--cuda" not in cpu
    assert "--cold-cache" in cpu
    assert environments[0]["TMPDIR"] != environments[1]["TMPDIR"]
    for env in environments:
        assert env["_RECR_COLD_CACHE"] == env["CCACHE_DISABLE"] == env["CUDA_CACHE_DISABLE"] == "1"
        assert Path(env["SCCACHE_DIR"]) == Path(env["TMPDIR"]) / "sccache"
        assert not Path(env["TMPDIR"]).exists()


@pytest.mark.parametrize("prepared", [False, True])
def test_recr_cpu_cold_launch(prepared: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = run_recr_pcre2.HERE / "recr_cpu.py"
    argv = [str(script), "image", "metadata.xml", "hooks.re.c", "--cold-cache", "-o", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(cache, "PERSISTENT", True)
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(codezip, "prepare_cuda", lambda: pytest.fail("CPU build prepared CUDA"))
    if prepared:
        monkeypatch.setenv("_RECR_COLD_CACHE", "1")
    else:
        monkeypatch.delenv("_RECR_COLD_CACHE", raising=False)
    calls = []

    def launch(command, *, env):
        assert command == [sys.executable, *argv]
        assert env["_RECR_COLD_CACHE"] == "1"
        calls.append("relaunch")
        return subprocess.CompletedProcess(command, 0)

    def build(*args):
        assert not cache.PERSISTENT and not gpu.available()
        codezip.prepare_cuda()
        calls.append("build")

    monkeypatch.setattr(subprocess, "run", launch)
    monkeypatch.setattr(recr, "_build", build)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 0
    assert calls == (["build"] if prepared else ["relaunch"])


@pytest.mark.parametrize(("arch", "selector"), [
    ("mips32", "~3"), ("mips64le", "~3"),
    ("ppc32", "~3"), ("ppc64", "~3"), ("ppc64le", "~3"), ("ppc64_elfv1", ""), ("ppc64le_elfv1", "~3"),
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
    a32 = arch in {"armv7a", "armv7a_softfp", "armv7a_hard"}
    if a32:
        def runtime(command: list[str], **kwargs: object) -> str:
            runtime_arch = "armv4t" if arch == "armv7a" else "armv5te+fp"
            assert {f"-march={runtime_arch}", "-marm", f"-mfloat-abi={PROFILES[arch].abi}"} <= set(command)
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
        assert ("-marm" in flags) == a32
        assert ("-mpure-code" in flags) == arch.startswith("cortex_")
        hard = arch.endswith("_hard") or arch in {"cortex_m4f", "cortex_m7", "cortex_m33"}
        expected = "hard" if hard else "softfp" if arch.endswith("_softfp") else "soft"
        assert f"-mfloat-abi={expected}" in flags
        mixed = arch.startswith("armv7a_mixed")
        assert any(arg.endswith("/arm_mixed.cmake") for arg in commands[0]) == mixed
        assert ("-L/runtime" in commands[-1]) == a32
        if runner is run_recr_pcre2:
            assert ("-DRECR_SEPARATE_SPARES" in commands[2]) == (a32 or mixed or arch.startswith("armv7a_thumb_"))
    assert all(flag not in command for command in commands[1:])


def test_arm_profile_matrix() -> None:
    abis = {"soft", "softfp", "hard"}
    for cpu in ("cortex_m4", "cortex_m7", "cortex_m33", "armv7a", "armv7a_thumb"):
        assert {p.abi for p in PROFILES.values() if p.isa == cpu and not p.mixed} == abis
    assert {p.abi for p in PROFILES.values() if p.mixed} == abis
    assert {(p.abi, p.fpu) for p in PROFILES.values() if p.isa == "cortex_m7" and p.fpu} == {
        (abi, fpu) for abi in ("softfp", "hard") for fpu in ("fpv5-d16", "fpv5-sp-d16")
    }


@pytest.mark.parametrize("arch", PROFILES)
def test_linked_arm_profile(arch: str, tmp_path: Path) -> None:
    profile = PROFILES[arch]
    fixture = tmp_path / "matchers.c"
    fixture.write_text(
        ('__attribute__((target("arm"))) ' if profile.mixed else "")
        + "int pcre2_match_8(void) { return 1; }\n"
          "int pcre2_dfa_match_8(void) { return 2; }\n"
    )
    binary = tmp_path / "matchers"
    subprocess.run([arm_compiler(arch), *profile.flags, "-nostdlib", "-Wl,-e,pcre2_dfa_match_8",
                    str(fixture), "-o", str(binary)], check=True)
    profile.verify(binary)
    assert profile.raw_abi == {
        "float_abi": profile.abi, **({"single_only": True} if arch.startswith("cortex_m7_sp_") else {}),
    }
    with pytest.raises(ValueError, match="ABI"):
        replace(profile, abi="soft" if profile.abi == "softfp" else "softfp").verify(binary)
    if profile.isa == "cortex_m7" and profile.fpu:
        other = "fpv5-d16" if profile.fpu == "fpv5-sp-d16" else "fpv5-sp-d16"
        with pytest.raises(ValueError, match="ABI"):
            replace(profile, fpu=other).verify(binary)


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


@pytest.mark.parametrize("arch,cpu,compiler", [
    ("ppc32", "ppc", "zig cc -target powerpc-linux-musleabihf"),
    ("ppc64", "ppc64", "zig cc -target powerpc64-linux-musl"),
    ("ppc64le", "ppc64le", "zig cc -target powerpc64le-linux-musl"),
    ("ppc64_elfv1", "ppc64", "powerpc64-linux-gnu-gcc"),
])
def test_powerpc_pcre2_targets(arch: str, cpu: str, compiler: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(f"{arch.upper()}_CC", raising=False)
    monkeypatch.delenv("PPC64_ELFV1_QEMU", raising=False)
    monkeypatch.setenv("ZIG", "zig")
    monkeypatch.setenv(arch.removesuffix("_elfv1").upper() + "_QEMU", f"/bin/qemu-{cpu}")
    target = run_e2e._target(arch)
    assert target.compiler == compiler
    assert target.runner == f"/bin/qemu-{cpu}"
    assert "-static" in target.ldflags and "-no-pie" in target.ldflags
    if arch != "ppc32":
        assert ("-mabi=elfv1" if arch == "ppc64_elfv1" else "-mabi=elfv2") in target.cflags
    if arch == "ppc64_elfv1":
        assert "-all-static" in target.make_flags[0]
        assert target.configure_host == "powerpc64-linux-gnu"
        monkeypatch.setenv("PPC64_ELFV1_CC", "sdk-gcc -m64")
        assert run_e2e._target(arch).compiler == "sdk-gcc -m64"
        monkeypatch.delenv("PPC64_ELFV1_CC")
    assert arch in run_recr_pcre2.ARCHES and arch not in run_recr_pcre2.ELF_ARCHES
    assert run_recr_pcre2._runner(arch) == target.runner
    commands = []
    monkeypatch.setattr(run_recr_pcre2, "_run", lambda command, **kwargs: commands.append(command))
    _, driver, flags = run_recr_pcre2._build(run_e2e._layout(arch), arch)
    assert driver == shlex.split(compiler)
    if arch == powerpc_toolchain.ELFV1:
        assert flags == ("-mabi=elfv1", "-mcpu=powerpc64", "-mtraceback=no",
                         "-fno-unwind-tables", "-fno-asynchronous-unwind-tables")
        monkeypatch.setenv("PPC64_ELFV1_QEMU", "custom-ppc64")
        assert run_recr_pcre2._runner(arch) == "custom-ppc64"
    else:
        assert flags == (() if arch == "ppc32" else ("-mabi=elfv2",))
    assert f"-DCMAKE_C_COMPILER={';'.join(driver)}" in commands[0]
    config = next(arg for arg in commands[0] if arg.startswith("-DCMAKE_C_FLAGS="))
    required = {"-fno-pic", "-fno-pie", "-fno-jump-tables", "-fno-stack-protector", "-fno-sanitize=all", *flags}
    assert required <= set(shlex.split(config.split("=", 1)[1]))
    assert required | {"-static", "-no-pie"} <= set(commands[-1])
    assert ("-Wl,--image-base=0x1000000" in commands[-1]) == (arch == "ppc32")
    if arch in ("ppc64", "ppc64le"):
        monkeypatch.setenv(f"{arch.upper()}_CC", f"{powerpc_toolchain.TARGETS[arch]}-linux-gnu-gcc")
        assert "-mtraceback=no" in run_e2e._target(arch).cflags
        assert "-mtraceback=no" in run_recr_pcre2._build(run_e2e._layout(arch), arch)[2]


def test_little_endian_elfv1_pcre2_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arch = powerpc_toolchain.ELFV1_LE
    assert arch in run_e2e.ARCHES and arch in run_e2e.MIPS_AND_POWERPC
    assert arch in run_recr_pcre2.ARCHES and arch not in run_recr_pcre2.ELF_ARCHES
    monkeypatch.delenv("PPC64LE_ELFV1_CC", raising=False)
    monkeypatch.delenv("PPC64LE_ELFV1_QEMU", raising=False)
    monkeypatch.setenv("PPC64_ELFV1_CC", "sdk-gcc -m64")
    monkeypatch.setenv("PPC64LE_QEMU", "qemu-le")
    assert powerpc_toolchain.compiler(arch) == ["sdk-gcc", "-m64"]
    assert run_recr_pcre2._runner(arch) == powerpc_toolchain.emulator(arch) == "qemu-le"
    monkeypatch.setenv("PPC64LE_ELFV1_CC", "le-gcc")
    monkeypatch.setenv("PPC64LE_ELFV1_QEMU", "custom-le")
    assert run_recr_pcre2._runner(arch) == powerpc_toolchain.emulator(arch) == "custom-le"
    target = run_e2e._target(arch)
    assert target.configure_host == "powerpc64le-linux-musl"
    assert target.compiler == "le-gcc" and target.runner == "custom-le"
    assert {"-mabi=elfv1", "-mlittle-endian", "-mlong-double-64"} <= set(target.cflags)
    assert {"-no-pie", "-static"} <= set(target.ldflags)
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    commands = []
    monkeypatch.setattr(run_recr_pcre2, "_run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(run_recr_pcre2.elfv1_musl, "build", lambda *args: tmp_path)
    _, driver, flags = run_recr_pcre2._build(layout, arch)
    assert driver == ["le-gcc"]
    assert {"-mabi=elfv1", "-mlittle-endian", "-mlong-double-64"} <= set(flags)
    link = commands[-1]
    assert {*flags, "-static", "-no-pie", "-nostdlib", "-nostdinc", str(tmp_path / "include")} <= set(link)
    assert link.index(str(tmp_path / "crt1.o")) < link.index(str(tmp_path / "build/libpcre2-8.a")) < link.index(
        str(tmp_path / "libc.a")
    )


def test_little_endian_elfv1_compaction_uses_musl_and_rejects_elfv2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    arch = "ppc64le_elfv1"
    monkeypatch.setattr(run_e2e, "BUILD_ROOT", tmp_path)
    monkeypatch.setenv("PPC64LE_ELFV1_CC", "sdk-gcc -m64")
    layout = run_e2e._layout(arch)
    layout.source.mkdir(parents=True)
    (layout.source / "configure").touch()
    runtime = layout.root / "musl"
    wrong = powerpc_toolchain.build(tmp_path, "ppc64le", ".globl _start\n_start: blr\n", "elfv2")
    commands = []

    def build_musl(paths: run_e2e.Layout, compiler: list[str], flags: tuple[str, ...]) -> Path:
        assert paths == layout and compiler == ["sdk-gcc", "-m64"]
        assert {"-mabi=elfv1", "-mlittle-endian", "-mlong-double-64", "-fasynchronous-unwind-tables"} <= set(flags)
        assert "-fno-unwind-tables" not in flags and "-fno-asynchronous-unwind-tables" not in flags
        return runtime

    def run(command: list[str], **kwargs: object) -> None:
        commands.append(command)
        if command[0] == "make" and command[1].startswith("-j"):
            for name in run_e2e.PROGRAMS:
                (layout.source / name).write_bytes(wrong.read_bytes())

    monkeypatch.setattr(run_recr_pcre2.elfv1_musl, "build", build_musl)
    monkeypatch.setattr(run_e2e, "_check_tools", lambda *_: None)
    monkeypatch.setattr(run_e2e, "_checkout", lambda *_: None)
    monkeypatch.setattr(run_e2e, "_run", run)
    monkeypatch.setattr(run_e2e, "_run_check", lambda *_: pytest.fail("ELFv2 reached the ELFv1 suite"))
    with pytest.raises(ValueError, match="expected PowerPC target ppc64le_elfv1, got ppc64le"):
        run_e2e.main(["--arch", arch])
    configure, clean, make = commands
    assert clean == ["make", "clean"]
    assert "--host=powerpc64le-linux-musl" in configure
    cflags = next(arg for arg in configure if arg.startswith("CFLAGS="))
    assert "-fno-unwind-tables -fno-asynchronous-unwind-tables" in cflags
    assert f"-nostdinc -isystem {runtime / 'include'}" in cflags
    link = f"LDFLAGS=-no-pie -static -nostdlib -Wl,{runtime / 'crt1.o'}"
    assert link in configure and link + " -all-static" in make
    assert f"LIBS={runtime / 'libc.a'}" in configure
    assert run_e2e._read_json(layout.baseline_manifest)["build"]["libs"] == [str(runtime / "libc.a")]


@pytest.mark.parametrize("cached", [True, False])
def test_elfv1_musl_checksum(
    cached: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    archive = tmp_path / "musl-1.2.5.tar.gz"
    if cached:
        archive.write_bytes(b"not the pinned archive")

    def download(command: list[str], **kwargs: object) -> None:
        assert command[0] == "curl" and not cached
        Path(command[-1]).write_bytes(b"incomplete download")

    monkeypatch.setattr(run_recr_pcre2.elfv1_musl, "_run", download)
    with pytest.raises(SystemExit):
        run_recr_pcre2.elfv1_musl.build(layout, ["gcc"], ())
    assert "unexpected SHA-256" in capsys.readouterr().err
    assert archive.exists() == cached


def test_powerpc_recr_versioned_zig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PPC32_CC", raising=False)
    monkeypatch.setenv("ZIG", "zig-0.17.1")
    commands = []
    monkeypatch.setattr(run_recr_pcre2, "_run", lambda command, **kwargs: commands.append(command))
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "ar")
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    _, compiler, flags = run_recr_pcre2._build(layout, "ppc32")
    link = commands[-1]
    run_recr_pcre2._extension_inputs(layout, compiler, flags)
    assert "-Wl,--image-base=0x1000000" in link
    assert commands[-1][:3] == ["zig-0.17.1", "ar", "rcs"]


def test_powerpc_make_targets() -> None:
    output = subprocess.check_output([
        "make", "-s", "--no-print-directory", "-C", str(run_e2e.TEST_DIR), "PYTHON=echo",
        "e2e-powerpc-pcre2", "e2e-recr-powerpc-pcre2", "VULKAN=1", "RAISE_MINIMA=1",
    ], text=True)
    assert [shlex.split(line) for line in output.splitlines()] == [
        [str(run_e2e.TEST_DIR / "e2e/run_e2e.py"), "--arch", arch, "--vulkan", "--raise-minima"]
        for arch in ("ppc32", "ppc64", "ppc64le", "ppc64_elfv1", "ppc64le_elfv1")
    ] + [[str(run_e2e.TEST_DIR / "e2e/run_recr_pcre2.py"), "--arch", "ppc32", "--arch", "ppc64",
          "--arch", "ppc64le", "--arch", "ppc64_elfv1", "--arch", "ppc64le_elfv1", "--vulkan"]]


@pytest.mark.parametrize("arch", ["ppc32", "ppc64", "ppc64le"])
def test_powerpc_matcher_export_and_hooks(
    arch: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(f"{arch.upper()}_CC", raising=False)
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    compiler = powerpc_toolchain.compiler(arch)
    wide = arch != "ppc32"
    flags = ("-mabi=elfv2",) if wide else ()
    source = ".global _start\n_start: blr\n"
    for name in run_recr_pcre2.HOOKS:
        source += f".globl {name}\n.type {name},@function\n{name}:\n"
        if wide:
            source += f"addis 2,12,1\naddi 2,2,-8\n.localentry {name},8\n"
        source += "nop\nblr\n"
        if wide:
            source += ".space 12\n"
        source += f".size {name},.-{name}\n"
    source += """
        .global pcre2_get_ovector_count_8
        pcre2_get_ovector_count_8: blr
        .size pcre2_get_ovector_count_8,4
    """
    binary = powerpc_toolchain.build(
        tmp_path, arch, source, "pcre2test", *flags, str(run_recr_pcre2.HERE / "recr_pcre2_space.S"),
    )
    xml = run_recr_pcre2._typed_export(layout, binary, arch, compiler, flags)
    parsed = run_e2e.parse_re_file(str(xml))
    assert parsed.isa == arch
    symbols = run_recr_pcre2._symbols(binary)
    extents = {f.name: (f.start_address, f.length) for f in parsed.functions}
    assert extents == {
        **{name: (symbols[name][0], 16 if wide else 8) for name in run_recr_pcre2.HOOKS},
        **{name: symbols[name] for name in (*run_recr_pcre2.SPARES, run_recr_pcre2.OVECTOR_COUNT)},
    }
    root = ET.parse(xml)
    endian = "LE" if arch == "ppc64le" else "BE"
    language = f"PowerPC:{endian}:{64 if wide else 32}:default:default"
    assert root.find("PROCESSOR").get("LANGUAGE_PROVIDER") == language
    size = "unsigned long int" if wide else "unsigned int"
    signature = root.findtext("FUNCTIONS/FUNCTION[@NAME='pcre2_dfa_match_8']/TYPEINFO_CMT")
    assert signature == (f"int pcre2_dfa_match_8(void *, const uint8_t *, {size}, {size}, unsigned int, "
                         f"void *, void *, int *, {size})")
    period = root.find("SYMBOL_TABLE/SYMBOL[@NAME='recr_pcre2_period']")
    assert int(period.get("ADDRESS"), 16) == symbols[run_recr_pcre2.PERIOD][0]

    output = tmp_path / "hooked"
    image = Binary(binary)
    order = "little" if arch.endswith("le") else "big"
    for name in run_recr_pcre2.HOOKS:
        start = symbols[name][0]
        image.write(start + (8 if wide else 0), (0x48000004).to_bytes(4, order))
    image.write_to_disk(output)
    run_recr_pcre2._check_powerpc_hooks(binary, output)
    # BL would overwrite the return address before the hook gets control.
    image.write(symbols["pcre2_match_8"][0] + (8 if wide else 0), (0x48000005).to_bytes(4, order))
    image.write_to_disk(output)
    with pytest.raises(SystemExit):
        run_recr_pcre2._check_powerpc_hooks(binary, output)
    assert "lacks a relative B" in capsys.readouterr().err
    if wide:
        image.write(symbols["pcre2_match_8"][0] + 8, (0x48000004).to_bytes(4, order))
        image.write(symbols["pcre2_dfa_match_8"][0], bytes(4))
        image.write_to_disk(output)
        with pytest.raises(SystemExit):
            run_recr_pcre2._check_powerpc_hooks(binary, output)
        assert "changed the global entry for pcre2_dfa_match_8" in capsys.readouterr().err
        missing = powerpc_toolchain.build(
            tmp_path, arch, source.replace(".localentry pcre2_match_8,8", ""), "missing", *flags,
        )
        with pytest.raises(SystemExit):
            run_recr_pcre2._check_powerpc_hooks(missing, missing)
        assert "lacks the expected +8 ELFv2 local entry for pcre2_match_8" in capsys.readouterr().err
    monkeypatch.setattr(run_recr_pcre2, "_build", lambda *_: (binary, compiler, flags))
    with pytest.raises(ValueError, match="expected PowerPC target"):
        run_recr_pcre2._check(layout, "ppc32" if wide else "ppc64", backend=None)


@pytest.mark.parametrize("arch", powerpc_toolchain.ELFV1_TARGETS)
def test_elfv1_matcher_export_and_hooks(arch: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    order = "little" if arch == powerpc_toolchain.ELFV1_LE else "big"
    compiler = powerpc_toolchain.compiler(arch)
    flags = run_e2e.powerpc_flags(arch, compiler)
    layout = run_e2e.Layout(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    source, binary, output = (tmp_path / name for name in ("match.c", "input", "patched"))
    names = (*run_recr_pcre2.HOOKS, run_recr_pcre2.OVECTOR_COUNT)
    source.write_text("void _start(void) {}\n" + "".join(f"int {name}(void) {{ return 1; }}\n" for name in names))
    subprocess.run([*compiler, *flags, "-nostdlib", "-no-pie", "-static", source,
                    run_recr_pcre2.HERE / "recr_pcre2_space.S", "-o", binary], check=True)
    xml = run_recr_pcre2._typed_export(layout, binary, arch, compiler, flags)
    parsed = run_e2e.parse_re_file(str(xml))
    assert parsed.isa == arch.removesuffix("_elfv1")
    extents = {f.name: (f.start_address, f.length) for f in parsed.functions}
    image = Binary(binary)
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        powerpc_toolchain.verify_abi(elf, arch)
        for wrong in set(powerpc_toolchain.PCRE2_TARGETS) - {arch}:
            with pytest.raises(ValueError, match="expected PowerPC target"):
                powerpc_toolchain.verify_abi(elf, wrong)
        symbols = elf.get_section_by_name(".symtab")
        for name in (*names, *run_recr_pcre2.SPARES):
            symbol, = symbols.get_symbol_by_name(name)
            address = symbol["st_value"]
            if name in names:
                address = int.from_bytes(image.read(address, 8), order)
            assert extents[name] == (address, symbol["st_size"])
    for name in run_recr_pcre2.HOOKS:
        image.write(extents[name][0], (0x48000004).to_bytes(4, order))
    image.write_to_disk(output)
    run_recr_pcre2._check_powerpc_hooks(binary, output)
    image.write(image.symbol_address(names[0]) + 8, bytes(8))
    image.write_to_disk(output)
    with pytest.raises(SystemExit):
        run_recr_pcre2._check_powerpc_hooks(binary, output)
    assert "changed the ELFv1 descriptors" in capsys.readouterr().err
    # A receipt must not authorize changes to descriptors, even if it
    # accounts for every changed byte in the file.
    image = Binary(binary)
    toc = image.symbol_address(names[0]) + 8
    image.write(toc, bytes(8))
    image.write_to_disk(output)
    receipt = tmp_path / "receipt.yaml"
    receipt.write_text(f"freed: []\nmodified:\n- address: {toc:#x}\n  length: 0x8\n")
    with pytest.raises(SystemExit):
        run_e2e._verify_codezipped(binary, output, receipt)
    assert "changed the ELFv1 descriptors" in capsys.readouterr().err


@pytest.mark.parametrize("empty", ["plain", "utf"])
def test_elfv1_grep_corpus_requires_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], empty: str,
) -> None:
    monkeypatch.setattr(run_e2e, "BUILD_ROOT", tmp_path)
    layout = run_e2e._layout("ppc64_elfv1")
    layout.source.mkdir(parents=True)
    target = run_e2e._target("ppc64_elfv1")
    for name in run_e2e.PROGRAMS:
        (layout.source / name).write_bytes(b"fixture")
    run_e2e._install_wrappers(layout, target)
    assert "LC_ALL=" not in (layout.source / "pcre2grep").read_text()
    patterns = {mode: tmp_path / mode for mode in ("plain", "utf")}
    for mode, path in patterns.items():
        path.write_bytes(b"\n" if mode == empty else b"pattern\n")

    def build(source: Path, root: Path, executable: Path, *, reference_image: Path):
        assert "LC_ALL=C exec" in executable.read_text()
        assert reference_image == source / "pcre2grep.ppc64_elfv1"
        return run_e2e.grep_corpus.Corpus(root, patterns, {})

    monkeypatch.setattr(run_e2e.grep_corpus, "build", build)
    monkeypatch.setattr(run_e2e.grep_corpus, "capture", lambda *_: {})
    with pytest.raises(SystemExit):
        run_e2e._grep_corpus_baseline(layout, target)
    assert f"no {empty} patterns" in capsys.readouterr().err


def test_powerpc_export_requires_complete_matcher_and_excludes_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fixture checks LLVM's 12-byte traceback record.
    monkeypatch.delenv("PPC64_CC", raising=False)
    source, runtime, binary = (tmp_path / name for name in ("pcre2_demo.c", "runtime.c", "image"))
    source.write_text("extern int value; int pcre2_match_8(void) { return value; }\n")
    runtime.write_text("int value; void _start(void) {}\n")
    subprocess.run([*powerpc_toolchain.compiler("ppc64"), "-mabi=elfv2", "-static", "-nostdlib", "-O0",
                    "-g", "-fno-pic", "-fno-stack-protector", "-fno-sanitize=all",
                    str(source), str(runtime), "-o", str(binary)], check=True)
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        powerpc_toolchain.verify_abi(elf, "ppc64")
        for wrong in ("ppc32", "ppc64le", "ppc64_elfv1"):
            with pytest.raises(ValueError, match="expected PowerPC"):
                powerpc_toolchain.verify_abi(elf, wrong)
        symbols = elf.get_section_by_name(".symtab")
        matcher, = symbols.get_symbol_by_name("pcre2_match_8")
        other, = symbols.get_symbol_by_name("_start")
    start = matcher["st_value"]
    assert matcher["st_other"]["local"] == 3
    end = start + matcher["st_size"] - 12
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="PowerPC:BE:64:default")
    functions = ET.SubElement(root, "FUNCTIONS")
    export = tmp_path / "full.xml"
    for name, first, stop in (
        ("runtime", other["st_value"], other["st_value"] + other["st_size"] - 12),
        ("pcre2_match_8", start, start + 8), (".pcre2_match_8", start + 8, end),
    ):
        node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{first:x}")
        span = ET.SubElement(node, "ADDRESS_RANGE", START=f"{first:x}", END=f"{stop - 1:x}")
    ET.ElementTree(root).write(export)
    original = export.read_bytes()
    assert check_decoding(binary, export) == (end - start + other["st_size"] - 12) // 4
    selected = pcre2_export(binary, export)
    assert export.read_bytes() == original
    assert run_e2e._parse_export(selected, run_e2e._target("ppc64")) == 1
    fn, = run_e2e.parse_re_file(str(selected)).functions
    assert (fn.name, fn.start_address, fn.length) == ("pcre2_match_8", start, end - start)
    # A bad word in the runtime must still fail even though the compaction
    # export only retains the matcher.
    with binary.open("rb") as stream:
        offset, = ELFFile(stream).address_offsets(other["st_value"])
    broken = tmp_path / "broken"
    data = bytearray(binary.read_bytes())
    data[offset:offset + 4] = bytes(4)
    broken.write_bytes(data)
    with pytest.raises(ValueError, match=f"failed to decode {other['st_value']:#x}"):
        check_decoding(broken, export)
    span.set("END", f"{end - 5:x}")
    ET.ElementTree(root).write(export)
    with pytest.raises(ValueError, match="complete PCRE2 matcher"):
        pcre2_export(binary, export)
