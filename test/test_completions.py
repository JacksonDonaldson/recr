"""Check packaged completions against the CLI and exercise shell registration."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from completions import generate
from recompiler import docs


CASES = {
    "recr --ins": "recr --inspect",
    "recr --extr": "recr --extract-gbf",
    "recr --isa riscv6": "recr --isa riscv64",
    "recr --isa=riscv6": "recr --isa=riscv64",
    "recr --docs headl": "recr --docs headless",
    "recr --docs inspect headl": "recr --docs inspect headless",
    "recr -Wno-miss": "recr -Wno-missing-prototype",
    "recr -Wno-error=miss": "recr -Wno-error=missing-prototype",
    "recr -Wall -Wno-miss": "recr -Wall -Wno-missing-prototype",
    "recr --extract-gbf image@ana": "recr --extract-gbf image@analysis.gpr",
    "recr image image@ana": "recr image image@analysis.gpr",
    "recr image image@directory/pro": "recr image image@directory/project.gpr",
    "recr image met": "recr image metadata.gbf",
    "recr -Werror=missing-prototype image met": "recr -Werror=missing-prototype image metadata.gbf",
    "recr --hook-entry main=0x4000 image met": "recr --hook-entry main=0x4000 image metadata.gbf",
    "recr firmware.yaml hoo": "recr firmware.yaml hooks.re.c",
    "recr image metadata.gbf hooks.re.c hel": "recr image metadata.gbf hooks.re.c helper.re.s",
    "recr image metadata.gbf hooks.re.c -- arc": "recr image metadata.gbf hooks.re.c -- archive.a",
    "codezip --rep": "codezip --report-outline-matches",
    "codezip -Werror=inter": "codezip -Werror=interior-control-flow",
    "codezip image fir": "codezip image firmware.yaml",
    "codezip -Wall image fir": "codezip -Wall image firmware.yaml",
}
NO_MATCH = (
    "recr image metadata.gbf hooks.re.c -- --ins",
    "recr image metadata.gbf hooks.re.c -- --docs headl",
    "codezip -Wno-miss",
)


def test_scripts_are_current() -> None:
    for path, script in generate.scripts():
        assert path.read_text(encoding="utf-8") == script, f"Run python -m completions.generate for {path.name}"


def test_shell_install_paths() -> None:
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((generate.DIRECTORY.parent / "pyproject.toml").read_text(encoding="utf-8"))
    data = project["tool"]["setuptools"]["data-files"]
    for command in project["project"]["scripts"]:
        assert f"completions/{command}.bash" in data["share/bash-completion/completions"]
        assert f"completions/_{command}" in data["share/zsh/site-functions"]
        assert f"completions/{command}.fish" in data["share/fish/vendor_completions.d"]


def test_suggested_pages_are_valid() -> None:
    for selector in generate._pages():
        assert docs.documentation([selector])


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "test checkout"
    root.mkdir()
    (root / "completions").symlink_to(generate.DIRECTORY, target_is_directory=True)
    for name in ("analysis.gpr", "metadata.gbf", "firmware.yaml", "hooks.re.c", "helper.re.s", "archive.a"):
        (root / name).touch()
    (root / "directory").mkdir()
    (root / "directory/project.gpr").touch()
    return root


def _test_env(root: Path) -> None:
    (root / ".venv/bin").mkdir(parents=True)
    (root / ".venv/bin/activate").write_text('VIRTUAL_ENV="$PWD/.venv"\n')
    subprocess.run([
        "bash", "-c", 'source "$1"; ID=fedora GHIDRA_HOME=x RISCV64_CC=x RISCV64_SYSROOT=x '
        'PPC64_ELFV1_CC=x write_test_env', "test", generate.DIRECTORY.parent / "install.sh",
    ], cwd=root, check=True)


def test_noninteractive_activation(checkout: Path) -> None:
    _test_env(checkout)
    subprocess.run([
        "bash", "-ec", "complete -W original recr; source .venv/test-env; complete -p recr | grep -q original",
    ], cwd=checkout, check=True)


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_interactive_activation(shell: str, checkout: Path) -> None:
    if not shutil.which(shell):
        pytest.skip(f"{shell} is unavailable")
    _test_env(checkout)
    if shell == "bash":
        command = ["bash", "--noprofile", "--norc", "-i"]
        lines = ["bind 'set editing-mode emacs'"]
    else:
        command = ["zsh", "-d", "-i"]
        lines = ["bindkey -e; autoload -Uz compinit; compinit -D -u"]
    lines.append("source .venv/test-env")
    # Press Tab, then use Ctrl-A to prepend echo so neither CLI runs.
    for line in (*CASES, *NO_MATCH):
        keys = line.replace("directory/", "dir\t").replace("--docs inspect", "--doc\tinspect")
        lines.append(keys + "\t\x01echo ")
    lines.append("exit")
    master, slave = os.openpty()
    try:
        os.write(master, ("\n".join(lines) + "\n").encode())
        result = subprocess.run(
            command, stdin=slave, capture_output=True, text=True, cwd=checkout,
            env=dict(os.environ, TERM="dumb", HOME=str(checkout), INPUTRC=os.devnull, HISTFILE=os.devnull),
            start_new_session=True, timeout=15, check=True,
        )
    finally:
        os.close(master)
        os.close(slave)
    assert result.stdout.splitlines() == [*CASES.values(), *NO_MATCH], result.stderr


def test_fish_autoload(checkout: Path) -> None:
    if not shutil.which("fish"):
        pytest.skip("fish is unavailable")
    result = subprocess.run([
        "fish", "--no-config", "-c",
        'set -p fish_complete_path "$PWD/completions"; for line in $argv; '
        'echo BEGIN; complete -C "$line" | string split -f1 \\t; end; true',
        *CASES, *NO_MATCH,
    ], cwd=checkout, env=dict(os.environ, HOME=str(checkout)), capture_output=True, text=True, check=True)
    outputs = result.stdout.split("BEGIN\n")[1:]
    for line, output in zip((*CASES, *NO_MATCH), outputs, strict=True):
        if line in NO_MATCH:
            assert not output, line
        else:
            assert CASES[line].split()[-1] in output.splitlines(), (line, output, result.stderr)
