"""Exercise the single-ELF trail trial and a private reference patch on every architecture."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import re
import subprocess

import pytest

import run
import trail


def processor(arch: str) -> str:
    # Ghidra defaults to ARMv8 and AndeStar on these ELFs.
    if arch.startswith("cortex_"):
        return "ARM:LE:32:Cortex"
    if arch.startswith("armv7a"):
        return "ARM:LE:32:v7"
    if arch == "riscv32":
        return "RISCV:LE:32:default"
    return ""


@pytest.fixture(scope="module")
def container(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Analyze only the staged executables, batching imports to share JVM startup."""
    image = trail.image()
    wheel = run.bundle_recr(tmp_path_factory.mktemp("wheel"))
    guest = run.podman("run", "--rm", "-d", "-w", "/tmp", "--memory=6g", "--cpus=2", image, "sleep", "infinity")
    try:
        run.install_recr(guest, wheel)
        groups: dict[str, list[str]] = {}
        for arch in trail.TARGETS:
            binary, = run.build(trail.TASK, arch, builder=image)
            assert binary == trail.staging(arch) / "trail"
            run.podman("cp", str(binary), f"{guest}:/tmp/{arch}")
            groups.setdefault(processor(arch), []).append(arch)
        for language, entries in groups.items():
            options = ["-processor", language] if language else []
            run.podman("exec", guest, "analyzeHeadless", "/tmp", "routes", *options, "-import", *entries)
        yield guest
    finally:
        run.podman("rm", "-f", "-t", "0", guest)


def preview_site(dump: str) -> int:
    """Find the instruction consuming the four-move limit in summarize."""
    site, = re.findall(
        r"\b(?:li|mov(?:\.w|s)?)\s+(?:\$0x4,%eax|(?:r0|w0|a0|t0|a4|r10),\s*#?(?:0x)?4)\b.*\n\s*([0-9a-f]+):",
        dump,
    )
    return int(site, 16)


def reference_patch(arch: str, address: int) -> str:
    state = ""
    if arch in ("x86", "x86_64"):
        body = "mov $8, %eax\n jmp __recr_resume_extend"
    elif arch.startswith("riscv"):
        body = "li a0, 8\n j __recr_resume_extend"
    elif arch.startswith("mips"):
        state = ".set noreorder\n.option pic0"
        body = "addiu $8, $zero, 8\n j __recr_resume_extend\n nop"
    elif arch.startswith("ppc"):
        state = ".abiversion 2" if arch != "ppc32" else ""
        body = "li 10, 8\n b __recr_resume_extend"
    elif arch == "aarch64":
        body = "mov w0, #8\n b __recr_resume_extend"
    elif arch == "armv7a":
        state = ".syntax unified\n.arm"
        body = "mov r0, #8\n b __recr_resume_extend"
    else:
        state = ".syntax unified\n.thumb\n.thumb_func"
        body = "mov.w r0, #8\n b.w __recr_resume_extend"
    if arch.startswith("armv7a"):
        state = ".eabi_attribute 26, 1\n" + state  # Short enums.
    if arch in ("cortex_m4f", "cortex_m7", "cortex_m33"):
        state = ".eabi_attribute 28, 1\n" + state  # VFP arguments.
        if arch != "cortex_m7":
            state = ".eabi_attribute 27, 1\n" + state  # Single precision only.
    return f"""@{{{address:#x}}} -> extend
.section .text.extend,"ax",%progbits
.global extend
.type extend,%function
{state}
extend:
 {body}
.size extend, .-extend
"""


def expected(route: str, limit: int) -> str:
    def summary(name: str, moves: str) -> str:
        x = y = farthest = 0
        for move in moves:
            x += (move == "E") - (move == "W")
            y += (move == "N") - (move == "S")
            farthest = max(farthest, abs(x) + abs(y))
        turns = sum(a != b for a, b in zip(moves, moves[1:]))
        return f"{name} steps={len(moves)} x={x} y={y} turns={turns} farthest={farthest}\n"

    moves = "".join(c for c in route.upper() if c in "NSEW")
    return summary("preview", moves[:limit]) + summary("full", moves)


def test_trail_targets(container: str) -> None:
    registered = run.podman(
        "exec", container, "/opt/recr/bin/python", "-c", "from isa import ISA_REGISTRY; print(*ISA_REGISTRY)",
    )
    assert set(trail.TARGETS) == {*registered.split(), "armv7a_mixed", "cortex_m4f"}


@pytest.mark.parametrize("arch", trail.TARGETS)
def test_trail_patch(arch: str, container: str, tmp_path: Path) -> None:
    target = trail.TARGETS[arch]
    prompt = run.trial_prompt(trail.TASK, arch)
    assert arch in prompt and " ".join(target.command("trail")) in prompt
    assert ".xml" not in prompt and ".re.s" not in prompt

    objdump = target.cc.removesuffix("gcc") + "objdump"
    dump = run.podman("exec", container, objdump, "--disassemble=summarize", "--no-show-raw-insn", arch)
    site = preview_site(dump)
    source = tmp_path / f"{arch}.re.s"
    source.write_text(reference_patch(arch, site))
    run.podman("cp", str(source), f"{container}:/tmp/{source.name}")
    args = ["exec", container, "recr", arch, f"{arch}@routes.gpr", source.name]
    plan = json.loads(run.podman(*args, "--plan"))
    patch, = plan["assembly_patches"]
    assert patch["owner"] == "summarize" and patch["patch_address"] == site
    assert patch["state"] == {"armv7a_mixed": "armv7a_thumb", "cortex_m4f": "cortex_m4"}.get(arch, arch)
    patched = f"{arch}.patched"
    run.podman(*args, "-o", patched)
    for name, limit in ((arch, 4), (patched, 8)):
        # A failed read must not turn an errno into a route length.
        assert not run.podman("exec", container, "sh", "-c", 'exec "$@" 0<&-', "sh", *target.command(name))
        for route in ("", "NE-w", "nnne", "s w w w:N", "NNW-ew SSE", "NE-sw NNEEWW", "W" * 128):
            output = subprocess.check_output(
                ["podman", "exec", "-i", container, *target.command(name)],
                input=route, text=True, timeout=10,
            )
            assert output == expected(route, limit)
