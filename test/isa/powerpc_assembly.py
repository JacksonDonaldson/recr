"""Check Power ISA manual examples with GNU as in their declared ELF ABI."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile

from test.isa.manual_cases import Expectation, lines
from test.isa.powerpc_manual import TARGETS, expectation, spr_cases, target_bytes


INDEX = [line.split(maxsplit=4) for line in lines("power31.txt")]


def assemble_gnu(
    path: Path, target: str, rows: Iterable[tuple[str, str]], *, alignment: int = 8,
) -> bytes:
    assert target in TARGETS
    source, obj = path / "manual.s", path / "manual.o"
    abi = 0 if target == "ppc32" else 1 if target.endswith("_elfv1") else 2
    little = target.removesuffix("_elfv1") == "ppc64le"
    code = [".text"]
    if abi:
        code.append(f".abiversion {abi}")
    for asm, raw in rows:
        # Recent CPU modes silently replace the original MFTB with MFSPR.
        if asm.startswith("mftb "):
            code.extend([".machine push", ".machine ppc", asm, ".machine pop"])
        elif little and asm.split()[0] in {"lmw", "stmw", "lswi", "lswx", "stswi", "stswx"}:
            # GNU as only accepts these mnemonics in big-endian mode.
            code.append(f".long 0x{raw}")
        else:
            code.append(asm)
        code.append(f".balign {alignment}")
    source.write_text("\n".join(code) + "\n")
    subprocess.run(["powerpc64-linux-gnu-as", "-a64" if abi else "-a32",
                    "-mlittle" if little else "-mbig", "-mpower10", "-many",
                    "-o", obj, source], check=True)
    with obj.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.header["e_machine"] == ("EM_PPC64" if abi else "EM_PPC")
        assert elf.elfclass == (64 if abi else 32)
        assert elf.little_endian == little
        assert elf.header["e_flags"] & 3 == abi
        return elf.get_section_by_name(".text").data()


def assembled_appendix(
    path: Path, target: str,
) -> tuple[bytes, list[list[str]], list[Expectation]]:
    rows = [r for r in INDEX if r[2] == "both" or target != "ppc32"]
    data = assemble_gnu(path, target, ((asm, raw) for _, _, _, raw, asm in rows))
    assert len(data) == 8 * len(rows)
    cases = [expectation(asm, raw, target) for _, _, _, raw, asm in rows]
    for i, case in enumerate(cases):
        assert case.data == data[8 * i:8 * i + len(case.data)], rows[i]
    return data, rows, cases


def assembled_sprs(path: Path, target: str) -> list[tuple[str, Expectation]]:
    cases = spr_cases(target)
    # Book II p. 1032. GNU as accepts MFTB only for TBR 268 and 269. For
    # the other words check every bit against MFSPR except the XO difference.
    direct = [(label, case) for label, case in cases
              if not label.startswith("mftb ") or label in ("mftb 4,268", "mftb 4,269")]
    data = assemble_gnu(path, target, ((label, "") for label, _ in direct), alignment=4)
    assert len(data) == 4 * len(direct) == 4 * 2050
    for i, (label, case) in enumerate(direct):
        assert case.data == data[4 * i:4 * i + 4], label
    mask = target_bytes("00000040", target)
    for n, (label, case) in enumerate(cases[1024:2048]):
        assert label == f"mftb 4,{n}"
        assert case.data == bytes(x ^ y for x, y in zip(data[4 * n:4 * n + 4], mask, strict=True)), label
    return cases
