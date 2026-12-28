"""Check installer decisions without downloading packages or invoking sudo."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from input_parser import ParseError
from test import check_setup
from test.e2e import outline_corpus


INSTALLER = Path(__file__).resolve().parents[1] / "install.sh"


def _run(command: str, *args: str) -> subprocess.CompletedProcess[str]:
    script = 'sudo() { echo "$@"; }\nsource "$1"\nshift\n' + command
    return subprocess.run(
        ["bash", "-c", script, "test-install", str(INSTALLER), *args],
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("distribution", ["fedora", "debian", "ubuntu"])
def test_package_selection(distribution: str) -> None:
    result = _run("ID=$1 install_packages", distribution)
    assert result.returncode == 0, result.stderr
    commands = result.stdout.splitlines()
    packages = commands[-1].split()
    if distribution == "fedora":
        assert packages[:2] == ["dnf", "install"]
        assert {"arm-none-eabi-newlib", "qemu-user-static-ppc", "java-25-openjdk-devel"} <= set(packages)
    else:
        assert commands[0] == "apt-get update"
        assert packages[:2] == ["apt-get", "install"]
        assert {"libnewlib-arm-none-eabi", "libc6-dev-riscv64-cross", "qemu-user"} <= set(packages)
        assert "gcc-multilib" not in packages
    assert {"binutils-powerpc64-linux-gnu", "cmake", "clang", "wine", "podman", "passt"} <= set(packages)
    assert "cuda" not in result.stdout


def test_unsupported_distribution_stops_before_sudo() -> None:
    result = _run("ID=unknown install_packages")
    assert result.returncode != 0
    assert "Unsupported distribution" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize(("version", "accepted"), [
    ("2.16.01", False), ("2.16.02", True), ("3.02", True),
])
def test_nasm_version(version: str, accepted: bool) -> None:
    result = _run('nasm() { echo "NASM version $version"; }\nversion=$1 nasm_supported', version)
    assert result.returncode == int(not accepted), result.stderr


def test_bad_archive_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    archive.write_bytes(b"wrong content")
    result = _run(
        'download "$1" "$2" "$3"\necho accepted',
        archive.as_uri(), "0" * 64, str(tmp_path / "download"),
    )
    assert result.returncode != 0
    assert "accepted" not in result.stdout
    assert (tmp_path / "download").read_bytes() == archive.read_bytes()


def test_powerpc_compiler_override_and_fallback(tmp_path: Path) -> None:
    result = _run("""
        tmp=$1
        install_bootlin() { echo "$1"; }
        powerpc64-linux-gnu-gcc() { cat >/dev/null; return "$status"; }
        status=0
        PPC64_ELFV1_CC="my-compiler -m64"
        configure_powerpc
        echo "$PPC64_ELFV1_CC"
        unset PPC64_ELFV1_CC
        configure_powerpc
        echo "$PPC64_ELFV1_CC"
        unset PPC64_ELFV1_CC
        status=1
        configure_powerpc
        echo "$PPC64_ELFV1_CC"
    """, str(tmp_path))
    assert result.returncode == 0, result.stderr
    override, system, release, path = result.stdout.splitlines()
    assert override == "my-compiler -m64"
    assert system == "powerpc64-linux-gnu-gcc"
    assert release.startswith("powerpc64-power8--glibc--stable-")
    assert path.endswith(f"/opt/{release}/bin/powerpc64-linux-gcc")


def test_powerpc_sdk_relocates_only_shipped_files(tmp_path: Path) -> None:
    result = _run("""
        HOME=$1
        tmp=$1/tmp
        release=powerpc64-test--glibc--stable
        mkdir -p "$HOME/opt" "$tmp" "$HOME/$release/share/buildroot"
        cd "$HOME"
        echo './relocate-sdk.sh' > "$release/share/buildroot/sdk-relocs"
        echo './bin/absent' >> "$release/share/buildroot/sdk-relocs"
        printf '%s\\n' '#!/bin/sh' 'cat "$(dirname "$0")/share/buildroot/sdk-relocs"' > "$release/relocate-sdk.sh"
        chmod +x "$release/relocate-sdk.sh"
        download() { tar -cJf "$3" "$release"; }
        install_bootlin "$release" unused
    """, str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["./relocate-sdk.sh"]


def test_check_rejects_empty_qemu_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PPC32_QEMU", "true")
    monkeypatch.setattr(outline_corpus, "build", lambda directory, target: (directory / "original", 12))
    monkeypatch.setattr(outline_corpus, "verify_abi", lambda *_: None)
    with pytest.raises(RuntimeError, match="ppc32: true returned 0 bytes, expected 12"):
        outline_corpus.run_original(tmp_path, "ppc32", outline_corpus.target_for("ppc32"))


@pytest.mark.parametrize("output", [b"recr\n", b""])
def test_check_rv64_libc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: bytes,
) -> None:
    monkeypatch.setenv("RISCV64_CC", "gcc '--sysroot=/test sdk'")
    monkeypatch.setenv("RISCV64_SYSROOT", "/test sdk")

    def compile_probe(command: list, *, check: bool) -> None:
        assert check
        assert command == [
            "gcc", "--sysroot=/test sdk", "-march=rv64gc", "-mabi=lp64d",
            tmp_path / "probe.c", "-o", tmp_path / "rv64",
        ]

    def run_probe(command: list, *, timeout: int) -> bytes:
        assert command == ["qemu", "-L", "/test sdk", tmp_path / "rv64"]
        return output

    monkeypatch.setattr(subprocess, "run", compile_probe)
    monkeypatch.setattr(subprocess, "check_output", run_probe)
    if output:
        check_setup.check_riscv64(tmp_path, "qemu")
    else:
        with pytest.raises(RuntimeError, match="Unexpected RV64 libc output"):
            check_setup.check_riscv64(tmp_path, "qemu")


@pytest.mark.parametrize("fixture", [None, "sample_riscv64_ghidra.xml", "sample_ghidra.xml"])
def test_check_ghidra_requires_a_usable_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fixture: str | None,
) -> None:
    monkeypatch.setenv("GHIDRA_HOME", str(tmp_path))

    def headless(command: list, **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert command[0] == tmp_path / "support/analyzeHeadless"
        assert command[command.index("-import") + 1] == tmp_path / "probe"
        script = command.index("-postScript") + 1
        assert command[script] == "ExportGhidraXml.java"
        if fixture:
            command[script + 1].write_bytes((INSTALLER.parent / "test/fixtures" / fixture).read_bytes())
        return subprocess.CompletedProcess(command, 0, stdout="postscript log")

    monkeypatch.setattr(subprocess, "run", headless)
    if fixture == "sample_ghidra.xml":
        check_setup.check_ghidra(tmp_path)
        assert not capsys.readouterr().err
    else:
        with pytest.raises(ParseError if fixture is None else RuntimeError):
            check_setup.check_ghidra(tmp_path)
        assert "postscript log" in capsys.readouterr().err
