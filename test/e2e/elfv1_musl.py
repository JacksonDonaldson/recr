"""Build the static little-endian ELFv1 runtime for upstream PCRE2."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import shlex
import subprocess
import tempfile

from test.e2e.run_e2e import Layout, Target, _fail, _run, _sha256
from test.powerpc_toolchain import elfv1_flags


_RELEASE = "musl-1.2.5"
_SHA256 = "a9a118bbe84d8764da0ea0d28b3ab3fae8477fc7e4085d90102b8596fc7c75e4"
_CRT = Path(__file__).with_name("ppc64le_elfv1") / "crt_arch.h"


def compaction_target(layout: Layout, target: Target) -> Target:
    """Use the fixture for both configure probes and the libtool link."""
    compiler = shlex.split(target.compiler)
    # Preserve libc unwind coverage. With no records GNU ld leaves an empty
    # .eh_frame outside PT_LOAD, so codezip cannot establish coverage.
    runtime = build(layout, compiler, (*elfv1_flags(target.name), "-fasynchronous-unwind-tables"))
    # Pass crt1 through the linker driver. LIBS places libc after the objects
    # and PCRE2 archives that reference it, including during configure.
    return replace(
        target,
        cflags=(*target.cflags, "-nostdinc", "-isystem", str(runtime / "include")),
        ldflags=(*target.ldflags, "-nostdlib", f"-Wl,{runtime / 'crt1.o'}"),
        libs=(str(runtime / "libc.a"),),
    )


def build(layout: Layout, compiler: list[str], flags: tuple[str, ...]) -> Path:
    # The SDK ships big-endian glibc. Recompile musl's C sources with the
    # target ABI, overriding its ELFv2 process entry for this static test.
    cc = shlex.join([*compiler, *flags, "-fno-pie", "-fno-pic", "-fno-stack-protector", f"-I{_CRT.parent}"])
    key = hashlib.sha256((cc + _SHA256 + _sha256(_CRT)).encode()).hexdigest()[:16]
    runtime = layout.root / f"musl-{key}"
    if runtime.is_dir():
        return runtime
    archive = layout.root / f"{_RELEASE}.tar.gz"
    with tempfile.TemporaryDirectory(dir=layout.root) as temp:
        work = Path(temp)
        source = archive if archive.is_file() else work / archive.name
        if source != archive:
            _run(["curl", "-fsSL", "--retry", "3", f"https://musl.libc.org/releases/{archive.name}", "-o", str(source)],
                 cwd=work, log_name="musl-download.log", logs=layout.logs)
        if _sha256(source) != _SHA256:
            _fail(f"unexpected SHA-256 for {archive}")
        if source != archive:
            source.replace(archive)
        _run(["tar", "-xzf", str(archive)], cwd=work, log_name="musl-extract.log", logs=layout.logs)
        tools = [
            f"{name.upper()}=" + subprocess.check_output([*compiler, f"-print-prog-name={name}"], text=True).strip()
            for name in ("ar", "ranlib")
        ]
        _run([
            "make", "-j4", "ARCH=powerpc64", f"CC={cc}", "CFLAGS_AUTO=-O2 -pipe", *tools,
            f"prefix={work}/runtime", "lib/libc.a", "lib/crt1.o", "install-headers",
        ], cwd=work / _RELEASE, log_name="musl-build.log", logs=layout.logs)
        for name in ("crt1.o", "libc.a"):
            (work / _RELEASE / "lib" / name).rename(work / "runtime" / name)
        (work / "runtime").rename(runtime)
    return runtime
