"""Check installer decisions without downloading packages or invoking sudo."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest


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
