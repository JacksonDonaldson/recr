"""Check shortest-path results, shared bodies and receipts under PowerPC QEMU."""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from elftools.elf.elffile import ELFFile
import yaml

from run_e2e import BUILD_ROOT, GHIDRA_SCRIPT_DIR, PROJECT_ROOT, _ghidra_headless, _verify_codezipped
import codezip
import gpu
from binary.binary import Binary
from ir import InstructionType
from isa import create_isa
from test.e2e.compactness import add_raise_minima, check_compactness
from test.powerpc_toolchain import TARGETS, compiler, emulator


def export(binary: Path, manifest: Path, name: str) -> dict[str, int]:
    records = {}
    image = Binary(binary)
    with binary.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        for symbol in symbols.iter_symbols():
            if symbol["st_info"]["type"] != "STT_FUNC" or not symbol["st_size"]:
                continue
            start, size = symbol["st_value"], symbol["st_size"]
            # LLVM includes a minimal traceback table after the last BLR
            # in the ELFv2 C function symbol. Keep it outside code extents.
            if name != "ppc32" and size >= 16 and image.read(start + size - 12, 12) == bytes(12):
                size -= 12
            records[symbol.name] = {"start_address": start, "length": size, "file_offset": -1}
    manifest.write_text(yaml.safe_dump({"isa": name, "functions": records}))
    return {key: record["start_address"] for key, record in records.items()}


def prepare_recr(name: str, binary: Path, project: Path, output: Path, receipt: Path) -> list[str | Path]:
    """Export the graph once and prepare a repeatable hook build."""
    directory = binary.parent
    hook = directory / "routes.re.c"
    hook.write_text("void @routes(void) { routes(); routes(); }\n")
    xml = project / "routes.xml"
    with (directory / "ghidra.log").open("wb") as log:
        subprocess.run([
            _ghidra_headless(), project, "routes", "-import", binary, "-scriptPath", GHIDRA_SCRIPT_DIR,
            "-postScript", "ExportGhidraXml.java", xml, "-analysisTimeoutPerFile", "300", "-deleteProject",
        ], stdout=log, stderr=subprocess.STDOUT, check=True)
    return [
        sys.executable, PROJECT_ROOT / "recr.py", binary, xml, hook, "--cc", shlex.join(compiler(name)),
        "-o", output, "-r", receipt,
    ]


def check_recr(name: str, binary: Path, expected: bytes, *, vulkan: bool) -> None:
    directory = binary.parent
    output = directory / "routes.recr"
    # Ghidra rejects project paths containing hidden directories.
    with TemporaryDirectory() as project:
        command = prepare_recr(name, binary, Path(project), output, directory / "recr.yaml")
        if vulkan:
            command.extend(["--vulkan", "--cold-cache"])
        subprocess.run(command, check=True)
    if (binary.stat().st_size != output.stat().st_size
            or subprocess.check_output([emulator(name), output], cwd=directory, timeout=30) != expected * 2):
        raise RuntimeError(f"{name} hook failed to run the original workload twice")
    print(f"{name} verified global entry hook and two calls to the original")


def build_routes(name: str, binary: Path, *extra_sources: Path) -> None:
    source = Path(__file__).parent
    subprocess.run([
        *compiler(name), "-fno-pic", "-ffreestanding", "-fno-stack-protector", "-fno-unwind-tables",
        "-fno-asynchronous-unwind-tables", "-fno-builtin", "-Os", "-g", "-nostdlib", "-static",
        source / "powerpc_routes.c", source / "powerpc_outline.S", *extra_sources, "-o", binary,
    ], check=True)


def check(name: str, *, recr: bool, vulkan: bool) -> tuple[Path, int]:
    directory = BUILD_ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    binary, output, manifest, receipt = (directory / path for path in (
        "routes", "routes.codezip", "functions.yaml", "receipt.yaml",
    ))
    build_routes(name, binary)
    addresses = export(binary, manifest, name)
    expected = subprocess.check_output([emulator(name), binary], cwd=directory, timeout=30)
    if len(expected) != 12 * 48 * 48 * 4:
        raise RuntimeError(f"{name} incomplete baseline output")
    options = [str(binary), str(manifest), "-o", str(output), "-r", str(receipt)]
    if vulkan:
        with gpu.require_backend("vulkan"):
            if codezip.main(options):
                raise RuntimeError(f"{name} Vulkan compaction failed")
    else:
        subprocess.run([sys.executable, PROJECT_ROOT / "codezip.py", *options], check=True)
    free, _, modified = _verify_codezipped(binary, output, receipt)
    if not free or not modified:
        raise RuntimeError(f"{name} expected both free and modified ranges")
    isa = create_isa(name)
    original, image = Binary(binary), Binary(output)
    targets = set()
    for site, offset in (("cost_a", 20), ("cost_b", 20), ("cost_c", 32)):
        start = addresses[site]
        # Keep the frame setup and original call in place. The seven shared
        # instructions shrink to one BL immediately before the frame teardown.
        if image.read(start, offset) != original.read(start, offset):
            raise RuntimeError(f"{name} changed the prologue or first call at {site}")
        if image.read(start + offset + 4, 16) != original.read(start + offset + 28, 16):
            raise RuntimeError(f"{name} changed the stack or LR restore at {site}")
        call = isa.disassemble(image, start + offset)
        if call.type != InstructionType.CALL:
            raise RuntimeError(f"{name} missing outline call at {site}")
        targets.add(call.flows_to[0].value)
    if len(targets) != 1 or isa.disassemble(image, targets.pop() + 28).type != InstructionType.RET:
        raise RuntimeError(f"{name} expected a shared body ending in BLR")
    if subprocess.check_output([emulator(name), output], cwd=directory, timeout=30) != expected:
        raise RuntimeError(f"{name} shortest-path results changed")
    print(f"{name} verified {len(expected) // 4} distances, three outline calls and {free} free bytes")
    if recr:
        check_recr(name, binary, expected, vulkan=vulkan)
    return binary, free


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recr", action="store_true", help="also test callable originals with a Ghidra export")
    parser.add_argument("--vulkan", action="store_true", help="require Vulkan scans for fresh compaction")
    add_raise_minima(parser)
    args = parser.parse_args()
    results = {f"{name}/routes": check(name, recr=args.recr, vulkan=args.vulkan) for name in TARGETS}
    check_compactness(results, raise_minima=args.raise_minima)
