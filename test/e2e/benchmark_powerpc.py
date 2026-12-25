"""Compare CPU and Vulkan compaction on the same PowerPC graph executables."""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from run_powerpc import build_routes, export, prepare_recr
import codezip
import gpu
from binary.binary import Binary
from test.powerpc_toolchain import TARGETS, emulator
from uplifter import Uplifter


def benchmark(name: str, directory: Path, extra_kib: int, repeats: int, *, recr: bool) -> None:
    binary, manifest, output, receipt = (directory / path for path in (
        "routes", "functions.yaml", "out", "receipt.yaml",
    ))
    sources = []
    if extra_kib:
        data = directory / "data.bin"
        payload = Random(42).randbytes(1024 * extra_kib)
        data.write_bytes(payload)
        source = directory / "data.S"
        source.write_text(f'.section .rodata.benchmark,"aR",@progbits\nbenchmark_data:\n.incbin "{data}"\n')
        sources.append(source)
    build_routes(name, binary, *sources)
    image = Binary(binary)
    mapped = sum(size for _, size in image.mapped_ranges())
    if extra_kib:
        address = image.symbol_address("benchmark_data")
        if address is None or image.read(address, len(payload)) != payload:
            raise RuntimeError(f"{name} benchmark data is missing or changed")
    expected = subprocess.check_output([emulator(name), binary], timeout=30)
    if recr:
        command = prepare_recr(name, binary, directory, output, receipt)
        expected *= 2
    else:
        export(binary, manifest, name)
        options = codezip.build_arg_parser().parse_args([
            str(binary), str(manifest), "-o", str(output), "-r", str(receipt),
        ])
    reference = None
    samples = {"cpu": [], "vulkan": []}
    scans = {"cpu": [], "vulkan": []}
    build_xrefs = Uplifter.build_xrefs

    def timed_scan(self: Uplifter, **kwargs) -> None:
        start = perf_counter()
        build_xrefs(self, **kwargs)
        scans[backend].append(1000 * (perf_counter() - start))

    # Warm both paths once. Alternate order and create a fresh image for
    # every run so shader uploads and target preparation are included.
    for i in range(repeats + 1):
        for backend in (("cpu", "vulkan") if i % 2 == 0 else ("vulkan", "cpu")):
            if recr:
                args = command + (["--vulkan"] if backend == "vulkan" else [])
                start = perf_counter()
                result = subprocess.run(args, capture_output=True)
                if result.returncode:
                    raise RuntimeError(result.stderr.decode())
            else:
                context = (gpu.require_backend("vulkan") if backend == "vulkan"
                           else patch.object(gpu, "available", lambda: False))
                with context, patch.object(Uplifter, "build_xrefs", timed_scan):
                    start = perf_counter()
                    if codezip.run_pipeline(options):
                        raise RuntimeError(f"{name} {backend} compaction failed")
            samples[backend].append(1000 * (perf_counter() - start))
            artifacts = output.read_bytes(), receipt.read_bytes()
            if reference is None:
                reference = artifacts
            if artifacts != reference:
                raise RuntimeError(f"{name} {backend} output or receipt mismatch")
            if i == 0 and subprocess.check_output([emulator(name), output], timeout=30) != expected:
                raise RuntimeError(f"{name} {backend} shortest-path results changed")

    stages = {"recr": samples} if recr else {"xrefs": scans, "compaction": samples}
    for stage, timings in stages.items():
        cpu, vulkan = (median(values[1:]) for values in timings.values())
        print(f"{name:7} {mapped:7} mapped bytes  {stage:10}  CPU {cpu:8.2f} ms  "
              f"Vulkan {vulkan:7.2f} ms  {cpu / vulkan:5.2f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recr", action="store_true", help="time fresh recr processes using a Ghidra export")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--extra-kib", type=int, nargs="+", default=[0, 256])
    args = parser.parse_args()
    if args.repeats <= 0 or min(args.extra_kib) < 0:
        parser.error("expected positive repeats and nonnegative data sizes")
    with gpu.use_backend("vulkan", required=True):
        gpu.available()
        print(f"{gpu.device_name()}, medians of {args.repeats} runs after warmup", flush=True)
    for size in args.extra_kib:
        for target in TARGETS:
            with TemporaryDirectory() as tmp:
                benchmark(target, Path(tmp), size, args.repeats, recr=args.recr)
