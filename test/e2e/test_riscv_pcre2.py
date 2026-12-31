"""Check the RISC-V PCRE2 compiler, runtime and linked ABI for each width."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

from elftools.elf.elffile import ELFFile
import pytest

import run_e2e
from test.e2e.outline_corpus import TARGETS


@pytest.mark.parametrize("bits,base", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("suffix,flags", [("", 0), ("f", 2), ("d", 4)])
def test_linked_abi(bits: int, base: str, suffix: str, flags: int, tmp_path: Path) -> None:
    isa = f"riscv{bits}"
    abi = base + suffix
    arch = isa if suffix == "d" else f"{isa}_{abi}"
    assert arch in run_e2e.ARCHES
    target = run_e2e._target(arch)
    assert target.name == arch
    assert TARGETS[arch].abi == abi
    assert target.runner
    source = tmp_path / "subject.c"
    source.write_text(r"""
#include <setjmp.h>
static jmp_buf env;
#if defined(__riscv_float_abi_single)
typedef unsigned int fp_bits;
#define LOAD "flw"
#define STORE "fsw"
#elif defined(__riscv_float_abi_double)
typedef unsigned long long fp_bits;
#define LOAD "fld"
#define STORE "fsd"
#endif
extern float convert(double d, float f);
int main(void) {
#ifndef __riscv_float_abi_soft
    // Check both ends of the callee-saved FP area and the actual ABI_FLEN.
    static const fp_bits first = (fp_bits)0x4001234545aa55a3ULL;
    static const fp_bits last = (fp_bits)0x404562133fccaa55ULL;
    __asm__ volatile(LOAD " fs0, %0\n" LOAD " fs11, %1"
                     : : "m"(first), "m"(last) : "fs0", "fs11");
#endif
    if (!setjmp(env)) {
#ifndef __riscv_float_abi_soft
        __asm__ volatile("fmv.w.x fs0, zero\nfmv.w.x fs11, zero" : : : "fs0", "fs11");
#endif
        longjmp(env, 1);
    }
#ifndef __riscv_float_abi_soft
    fp_bits a, b;
    __asm__ volatile(STORE " fs0, %0\n" STORE " fs11, %1" : "=m"(a), "=m"(b));
    if (first != a || last != b) return 2;
#endif
    return convert(2.5, 1.25f) != 3.75f;
}
""")
    other = tmp_path / "other.c"
    other.write_text("float convert(double d, float f) { return d + f; }\n")
    output = tmp_path / "probe"
    with run_e2e.riscv_pcre2.build_env(arch) as env:
        subprocess.run([*shlex.split(target.compiler), *target.cflags, str(source), str(other),
                        *target.ldflags, "-o", str(output)], env=env, check=True)
    with output.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.elfclass == bits and elf["e_flags"] & 14 == flags
        run_e2e.riscv_pcre2.verify_abi(elf, arch)
        for mismatch in run_e2e.riscv_pcre2.ABIS:
            if mismatch != arch:
                with pytest.raises(ValueError, match="ABI"):
                    run_e2e.riscv_pcre2.verify_abi(elf, mismatch)
        for key, wrong in (("e_machine", "EM_ARM"), ("e_flags", flags | 8)):
            with pytest.MonkeyPatch.context() as patch:
                patch.setitem(elf.header, key, wrong)
                with pytest.raises(ValueError, match="ABI"):
                    run_e2e.riscv_pcre2.verify_abi(elf, arch)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(elf, "little_endian", False)
            with pytest.raises(ValueError, match="ABI"):
                run_e2e.riscv_pcre2.verify_abi(elf, arch)
    runner = shlex.split(target.runner)
    if target.sysroot:
        runner.extend(("-L", str(target.sysroot)))
    subprocess.run([*runner, str(output)], check=True)
