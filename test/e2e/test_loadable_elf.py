"""Execute compacted and hooked ELF images under the system loader."""

from pathlib import Path
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.elf import ELF
from test.test_recr_riscv import RISCV64_CC, _qemu_command


ROOT = Path(__file__).resolve().parents[2]

PROGRAM = r"""
#include <dlfcn.h>
#include <stdio.h>

extern int shared_add(int);
extern int shared_apply(int (*)(int), int);
int adjustment = 2;

static void __attribute__((constructor)) init(void) { adjustment += 3; }
static int indirect(int n) { return n * 2; }
static int callback(int n) { return n + 11; }
static int (*volatile saved)(int) = callback;
int published(int n) { return n + 7; }
int target(int n, int unused) { return n + adjustment; }

static void __attribute__((used)) spare(void) {
    __asm__ volatile(".rept 384; nop; .endr");
}

int main(void) {
    int (*public_entry)(int) = dlsym(RTLD_DEFAULT, "published");
    if (!public_entry) return 1;
    printf("%d %d %d %d %p\n", shared_add(target(3, 0)),
           shared_apply(indirect, 4), saved(4), public_entry(4), (void *)main);
    return 0;
}
"""


def run(*args: str | Path) -> str:
    result = subprocess.run(args, text=True, capture_output=True)
    assert result.returncode == 0, f"{args}: {result.returncode}\n{result.stdout}\n{result.stderr}"
    return result.stdout


def write_export(binary: Path, path: Path, bias: int, language: str) -> None:
    root = ET.Element("PROGRAM", IMAGE_BASE=f"{bias or 0x400000:x}")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER=language)
    functions = ET.SubElement(root, "FUNCTIONS")
    data = ET.SubElement(root, "DATA")
    symbols = ET.SubElement(root, "SYMBOL_TABLE")
    with binary.open("rb") as stream:
        symtab = ELFFile(stream).get_section_by_name(".symtab")
        for name in ("target", "init", "indirect", "callback", "published", "spare", "main"):
            symbol, = symtab.get_symbol_by_name(name)
            start = symbol["st_value"] + bias
            end = start + symbol["st_size"] - 1
            function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
            ET.SubElement(function, "ADDRESS_RANGE", START=f"{start:x}", END=f"{end:x}")
            if name in ("target", "callback"):
                ET.SubElement(function, "RETURN_TYPE", DATATYPE="int")
                arguments = "int n, int unused" if name == "target" else "int n"
                ET.SubElement(function, "TYPEINFO_CMT").text = f"int {name}({arguments})"
        symbol, = symtab.get_symbol_by_name("adjustment")
        address = f"{symbol['st_value'] + bias:x}"
        ET.SubElement(data, "DEFINED_DATA", ADDRESS=address, DATATYPE="int")
        ET.SubElement(symbols, "SYMBOL", NAME="adjustment", ADDRESS=address)
    ET.ElementTree(root).write(path)


def check_receipt(original: ELF, rewritten: ELF, path: Path) -> None:
    receipt = yaml.safe_load(path.read_text())
    assert receipt["freed"]
    allowed = set()
    for kind in ("freed", "modified"):
        for item in receipt.get(kind, []):
            address, size = item["address"], item["length"]
            offset = original.virtual_to_file(address)
            allowed.update(range(offset, offset + size))
            if kind == "freed":
                assert rewritten.read(address, size) == b"\xff" * size
    assert len(original.image_bytes()) == len(rewritten.image_bytes())
    assert all(before == after or offset in allowed for offset, (before, after) in enumerate(
        zip(original.image_bytes(), rewritten.image_bytes()),
    ))


@pytest.mark.parametrize(("machine", "link"), [
    ("x86_64", "exec"), ("x86_64", "pie"), ("x86_64", "pie-relr"), ("x86_64", "shared"),
    ("riscv64", "pie"),
])
def test_dynamic_elf_compaction_and_hooks(tmp_path: Path, machine: str, link: str) -> None:
    riscv = machine == "riscv64"
    cc = RISCV64_CC if riscv else ["gcc"]
    language = "RISCV:LE:64:default" if riscv else "x86:LE:64:default"
    shared = tmp_path / "shared.c"
    shared.write_text("""
        int shared_add(int n) { return n + 10; }
        int shared_apply(int (*f)(int), int n) { return f(n); }
    """)
    run(*cc, "-fPIC", "-shared", shared, "-o", tmp_path / "libfixture.so")
    source = tmp_path / "program.c"
    source.write_text(PROGRAM)
    binary = tmp_path / "input"
    pie = link != "exec"
    flags = ["-fPIE", "-pie"] if pie else ["-fno-pie", "-no-pie"]
    if link == "shared":
        flags = ["-fPIC", "-shared"]
    if link == "pie-relr":
        flags.append("-Wl,-z,pack-relative-relocs")
    if not riscv:
        flags.append("-Wl,-z,ibtplt")
    run(
        *cc, "-O0", "-fno-omit-frame-pointer", "-Wl,--export-dynamic-symbol=published",
        *flags, source, f"-L{tmp_path}", "-lfixture", "-Wl,-rpath,$ORIGIN", "-ldl", "-o", binary,
    )
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.header.e_type == ("ET_DYN" if pie else "ET_EXEC")
        assert any(elf.iter_segments(type="PT_INTERP")) == (link != "shared")
        if link == "pie-relr":
            assert elf.get_section_by_name(".relr.dyn") is not None
    export = tmp_path / "input.xml"
    write_export(binary, export, 0x100000 if pie else 0, language)
    original = ELF(binary)
    loader_entries = ["init", "published"]
    if pie:
        loader_entries.append("callback")
    assert {original.symbol_address(name) for name in loader_entries} <= original.loader_metadata.targets

    launcher = []
    if link == "shared":
        runner = tmp_path / "runner.c"
        runner.write_text("""
            #include <dlfcn.h>
            int main(int argc, char **argv) {
                if (argc != 2) return 1;
                void *image = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
                int (*entry)(void) = image ? dlsym(image, "main") : 0;
                return entry ? entry() : 2;
            }
        """)
        executable = tmp_path / "runner"
        run("gcc", runner, "-ldl", "-o", executable)
        launcher.append(executable)

    def check_output(path: Path, first: int) -> None:
        command = _qemu_command(path, 64) if riscv else [*launcher, path]
        *values, runtime_main = run(*command).split()
        assert values == [str(first), "8", "15", "11"]
        assert (int(runtime_main, 16) != original.symbol_address("main")) == pie

    check_output(binary, 18)
    compacted, receipt = tmp_path / "compacted", tmp_path / "codezip.yaml"
    run(sys.executable, ROOT / "codezip.py", binary, export, "-o", compacted, "--receipt", receipt)
    check_receipt(original, ELF(compacted), receipt)
    check_output(compacted, 18)
    assert ELF(compacted).read(original.symbol_address("spare"), 1) == b"\xff"

    hook = tmp_path / "test.re.c"
    hook.write_text("""
        extern int shared_add(int);
        int @target(int n, int unused) {
            int (*volatile fn)(int) = callback;
            return shared_add(target(n, unused) + adjustment + fn(n));
        }
    """)
    patched, receipt = tmp_path / "patched", tmp_path / "recr.yaml"
    recr = [sys.executable, ROOT / "recr.py", binary, export, hook, "--cc", shlex.join(cc), "-o", patched]
    run(*recr, "--receipt", receipt)
    check_receipt(original, ELF(patched), receipt)
    check_output(patched, 47)

    if link in ("pie", "shared") and not riscv:
        hook.write_text("""
            static volatile int value __attribute__((aligned(65536))) = 6;
            int @target(int n, int unused) {
                unsigned long volatile address = (unsigned long)&value;
                return (address & 65535) ? 0 : target(n, unused) + value;
            }
        """)
        run(*recr, "--receipt", receipt)
        with patched.open("rb") as stream:
            elf = ELFFile(stream)
            section = elf.get_section_by_name(".data2")
            segment, = [s for s in elf.iter_segments(type="PT_LOAD") if s.section_in_segment(section)]
            assert segment["p_align"] >= 65536
            assert (segment["p_vaddr"] - segment["p_offset"]) % segment["p_align"] == 0
        check_output(patched, 24)

    if pie:
        hook.write_text("""
            static int (*volatile absolute)(int, int) = target;
            int @target(int n, int unused) { return absolute(n, unused); }
        """)
        before = patched.read_bytes()
        result = subprocess.run(
            recr, text=True, capture_output=True,
        )
        assert result.returncode == 1
        assert "requires a load-time relocation in a position-independent ELF" in result.stderr
        assert patched.read_bytes() == before
