"""Exercise ELFv1 code entries, function pointers and the shared r2 convention."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shlex
from struct import pack_into, unpack_from
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest

from binary.binary import Binary
from recr import main
from recompiler import powerpc, powerpc_elfv1
from recompiler.c_types import CType
from recompiler.parameter_storage import _different, _locations
from recompiler.placement import Fragment, Object, Relocation, Section, Symbol
from recompiler.target import PPC64, PPC64LE, Target, powerpc_target
from test.powerpc_toolchain import ELFV1, ELFV1_LE, ELFV1_TARGETS, compiler, run


_ABI = powerpc_elfv1.Descriptors(0x100000000, {0x1000: 0x2000, 0x1100: 0x2018}, ((0x3000, 0x3004),))


@pytest.fixture(params=ELFV1_TARGETS)
def arch(request: pytest.FixtureRequest) -> str:
    return request.param


def _cc(arch: str) -> list[str]:
    return [*compiler(arch), "-mabi=elfv1", "-mlittle-endian" if arch == ELFV1_LE else "-mbig-endian"]


@pytest.fixture
def program(tmp_path: Path, arch: str) -> Path:
    source, binary = tmp_path / "main.c", tmp_path / "program"
    source.write_text("""
        volatile int bias = 3;
        int transform(int x) { return x + bias; }
        int other(int x) { return x * bias; }
        int (*volatile indirect)(int) = transform;
        void _start(void) {
            int result = transform(1) + indirect(2);
            __asm__ volatile("mr 3,%0; li 0,1; sc" :: "r"(result) : "r0", "r3", "memory");
            __builtin_unreachable();
        }
    """)
    subprocess.run([*_cc(arch), "-mtraceback=no", "-fno-pie", "-fno-pic",
                    "-static", "-nostdlib", "-no-pie", "-O0", "-fno-asynchronous-unwind-tables",
                    "-fno-unwind-tables", source, "-o", binary], check=True)
    root = ET.Element("PROGRAM")
    endian = "LE" if arch == ELFV1_LE else "BE"
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER=f"PowerPC:{endian}:64:default:default")
    functions = ET.SubElement(root, "FUNCTIONS")
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name(".symtab")
        opd = elf.get_section_by_name(".opd")
        for name in ("transform", "other"):
            symbol, = symbols.get_symbol_by_name(name)
            entry, = unpack_from("<Q" if arch == ELFV1_LE else ">Q", opd.data(), symbol["st_value"] - opd["sh_addr"])
            f = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{entry:x}")
            ET.SubElement(f, "ADDRESS_RANGE", START=f"{entry:x}", END=f"{entry + symbol['st_size'] - 1:x}")
            ET.SubElement(f, "TYPEINFO_CMT").text = f"int {name}(int)"
    ET.ElementTree(root).write(tmp_path / "functions.xml")
    return binary


def _args(program: Path, arch: str) -> list[str]:
    root = program.parent
    hook = root / "hook.re.c"
    hook.write_text("""
        extern int other(int);
        static volatile int value = 1;
        __attribute__((noinline)) static int helper(int x) { return x + value; }
        int @transform(int x) {
            int (*volatile original)(int) = transform;
            int (*volatile imported)(int) = other;
            int (*volatile local)(int) = helper;
            return transform(x) + original(x) + other(x) + imported(x) + helper(x) + local(x);
        }
    """)
    return [str(program), str(root / "functions.xml"), str(hook), "--cc", shlex.join(compiler(arch)),
            "-o", str(root / "out"), "-r", str(root / "receipt")]


@pytest.mark.parametrize("flags", [0, 1])
def test_elfv1_direct_and_indirect_calls(program: Path, arch: str, flags: int, capsys: pytest.CaptureFixture[str]) -> None:
    endian = "<" if arch == ELFV1_LE else ">"
    data = bytearray(program.read_bytes())
    pack_into(endian + "I", data, 48, flags)
    program.write_bytes(data)
    assert run(arch, program) == 9
    image = Binary(program)
    descriptor = image.symbol_address("transform")
    entry, toc, env = unpack_from(endian + "QQQ", image.read(descriptor, 24))
    with program.open("rb") as stream:
        target = powerpc_target(ELFFile(stream))
    assert target.isa == arch.removesuffix("_elfv1")
    assert target.elfv1.by_entry[entry] == descriptor and target.elfv1.toc == toc and env == 0
    assert "-mabi=elfv1" in target.compiler_flags
    assert ("-mlittle-endian" in target.compiler_flags) == (arch == ELFV1_LE)
    args = _args(program, arch)
    for mode in ("--requirements", "--plan"):
        assert main([mode, *args]) == 0
        plan = json.loads(capsys.readouterr().out)
        hook, = plan["hooks"]
        assert hook["entry"] == hook["patch_address"] == entry
        assert hook["calls_original"]
        pointers, = [s for s in plan["sections"] if s["name"] == ".opd.trampolines"]
        assert pointers["size"] == 24
    assert main(args) == 0
    output = program.parent / "out"
    assert output.stat().st_size > program.stat().st_size
    patched = Binary(output)
    assert patched.read(descriptor, 24) == image.read(descriptor, 24)
    assert int.from_bytes(patched.read(entry, 4), target.byteorder) & 0xfc000003 == 0x48000000
    assert run(arch, output) == 2 * ((4 + 3 + 2) + (5 + 6 + 3))


@pytest.mark.parametrize(("fault", "message"), [
    ("pie", "static non-PIE executable"),
    ("no-table", "requires ELFv2 without .opd"),
    ("flags", "requires ELFv2 without .opd"),
    ("type", "mapped ELFv1 .opd"),
    ("permissions", "mapped ELFv1 .opd"),
    ("alignment", "mapped ELFv1 .opd"),
    ("empty", "mapped ELFv1 .opd"),
    ("short", "mapped ELFv1 .opd"),
    ("mapping", "mapped ELFv1 .opd"),
    ("unaligned", "invalid code entry"),
    ("data", "invalid code entry"),
    ("duplicate", "ambiguous ELFv1 descriptors"),
    ("toc", "single aligned TOC"),
    ("unaligned-toc", "single aligned TOC"),
    ("environment", "unsupported ELFv1 environment"),
    ("missing", "ELFv1 import 'other' lacks a function descriptor"),
    ("symbol", "ELFv1 import 'other' lacks a function descriptor"),
])
def test_elfv1_rejects_invalid_input(program: Path, arch: str, fault: str, message: str, capsys: pytest.CaptureFixture[str]) -> None:
    args = _args(program, arch)
    with program.open("rb") as stream:
        elf = ELFFile(stream)
        opd = elf.get_section_by_name(".opd")
        offset = opd["sh_offset"]
        header = elf["e_shoff"] + elf.get_section_index(".opd") * elf["e_shentsize"]
        symbol, = elf.get_section_by_name(".symtab").get_symbol_by_name("other")
        other = offset + symbol["st_value"] - opd["sh_addr"]
    endian = "<" if arch == ELFV1_LE else ">"
    data = bytearray(program.read_bytes())
    entry, toc = unpack_from(endian + "QQ", data, offset)
    changes = {
        "pie": (16, "H", 3),
        "no-table": (header, "I", 0),
        "flags": (48, "I", 2),
        "type": (header + 4, "I", 8),  # SHT_NOBITS
        "permissions": (header + 8, "Q", 7),
        "alignment": (header + 16, "Q", opd["sh_addr"] + 1),
        "empty": (header + 32, "Q", 0),
        "short": (header + 32, "Q", opd["sh_size"] - 8),
        "mapping": (header + 24, "Q", offset - 8),
        "unaligned": (offset, "Q", entry + 1),
        "data": (offset, "Q", opd["sh_addr"]),
        "duplicate": (offset + 24, "Q", entry),
        "toc": (offset + 32, "Q", toc + 8),
        "unaligned-toc": (offset + 8, "Q", toc + 1),
        "environment": (offset + 16, "Q", 8),
        "missing": (other, "Q", unpack_from(endian + "Q", data, other)[0] + 4),
    }
    if fault == "symbol":
        xml = ET.parse(args[1])
        functions = xml.find("FUNCTIONS")
        other_function = functions.find("FUNCTION[@NAME='other']")
        functions.remove(other_function)
        symbols = ET.SubElement(xml.getroot(), "SYMBOL_TABLE")
        ET.SubElement(symbols, "SYMBOL", NAME="other", ADDRESS=other_function.get("ENTRY_POINT"))
        xml.write(args[1])
        fault = "missing"
    field, fmt, value = changes[fault]
    pack_into(endian + fmt, data, field, value)
    if fault == "alignment":
        pack_into(endian + "Q", data, header + 24, offset + 1)
        pack_into(endian + "Q", data, header + 32, opd["sh_size"] - 24)
    if fault == "missing":
        hook = Path(args[2])
        hook.write_text(hook.read_text().replace("other(x) + imported(x)", "imported(x)"))
    if fault == "unaligned-toc":
        for descriptor in range(offset, offset + opd["sh_size"], 24):
            pack_into(endian + "Q", data, descriptor + 8, toc + 1)
    program.write_bytes(data)
    output, receipt = program.parent / "out", program.parent / "receipt"
    output.write_bytes(b"old")
    receipt.write_bytes(b"previous")
    assert main(args) == 1
    assert message in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == (b"old", b"previous")


def test_elfv1_rejects_dynamic_executable(program: Path, arch: str, capsys: pytest.CaptureFixture[str]) -> None:
    # ET_EXEC alone does not establish that the executable is static.
    library = program.parent / "libfixture.so"
    subprocess.run([*_cc(arch), "-nostdlib", "-shared", "-fPIC", "-x", "c", "-", "-o", library],
                   input=b"int fixture;", check=True)
    subprocess.run([*_cc(arch), "-nostdlib", "-no-pie", "-Wl,--no-as-needed", program.parent / "main.c",
                    library, "-o", program], check=True)
    with program.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.header.e_type == "ET_EXEC" and any(elf.iter_segments("PT_DYNAMIC"))
    args = _args(program, arch)
    assert main(args) == 1
    assert "static non-PIE executable" in capsys.readouterr().err
    assert not (program.parent / "out").exists() and not (program.parent / "receipt").exists()


@pytest.mark.parametrize(("base", "order", "low_word"), [(PPC64, "BE", 4), (PPC64LE, "LE", 0)])
def test_elfv1_parameter_area(base: Target, order: str, low_word: int) -> None:
    args = [({}, CType.from_scalar("int"))] * 9
    for target, offset in ((replace(base, flags=1, elfv1=_ABI), 112), (base, 96)):
        locations = list(_locations(target, args, [], variadic=False, language=f"PowerPC:{order}:64:default"))
        assert [s.register for s in locations] == [*(f"r{i}" for i in range(3, 11)), None]
        assert locations[-1].offset == offset
        assert not _different(f"Stack[{offset + low_word:#x}]:4", locations[-1], target)
        assert _different(f"Stack[{offset + 4 - low_word:#x}]:4", locations[-1], target)


@pytest.mark.parametrize(("kind", "delta", "expected"), [
    (50, 0x7fff, 0), (50, 0x8000, 1), (50, -0x8001, 0xffff),
    (50, 0x7fff7fff, 0x7fff), (50, -0x80008000, 0x8000),
    (48, -0x8001, 0x7fff), (48, 0x8000, 0x8000), (64, -4, 0xfffe),
    (50, 0x7fff8000, "out of range"), (48, -0x80008001, "out of range"), (64, 2, "unaligned"),
])
@pytest.mark.parametrize("base", [PPC64, PPC64LE], ids=["be", "le"])
def test_elfv1_toc_fields(kind: int, delta: int, expected: int | str, base: Target) -> None:
    target = replace(base, flags=1, elfv1=_ABI)
    offset = 2 if base.byteorder == "big" else 0
    word = {50: 0x3d220000, 48: 0x39290000, 64: 0xe8690002}[kind]
    data = word.to_bytes(4, base.byteorder)
    text = Section(".text", data, 6, 4, fragments=[Fragment(0x1000, bytearray(data))])
    r = Relocation(offset, kind, Symbol("data", "SHN_ABS", _ABI.toc + delta), 0)
    with pytest.raises(ValueError, match="unsupported PowerPC relocation"):
        powerpc.validate_relocation(text, r, base)
    with pytest.raises(ValueError, match="instruction field"):
        powerpc.validate_relocation(text, replace(r, offset=2 - offset), target)
    with pytest.raises(ValueError, match="instruction field"):
        powerpc.validate_relocation(replace(text, flags=2), r, target)
    if base == PPC64LE:
        with pytest.raises(ValueError, match="instruction field"):
            powerpc.validate_relocation(replace(text, data=data[:2]), r, target)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            powerpc.apply(text, r, lambda s, a: s.offset + a, target)
        assert text.fragments[0].data == data
    else:
        powerpc.apply(text, r, lambda s, a: s.offset + a, target)
        assert text.fragments[0].data == (word & 0xffff0000 | expected).to_bytes(4, base.byteorder)


@pytest.mark.parametrize("fault", [
    "executable", "alignment", "environment", "short", "missing", "code-field", "code-kind", "code-section",
    "code-data", "unaligned", "outside", "toc-field", "toc-kind", "toc-addend", "toc-symbol", "symbol", "branch",
])
def test_elfv1_extension_descriptor(fault: str) -> None:
    code = Relocation(0, 38, Symbol("", 1, 0), 0)
    toc = Relocation(8, 51, Symbol("", "SHN_UNDEF", 0), 0)
    symbol = Symbol("func", 2, 0)
    text = Section(".text", bytes(8), 6, 4, [Relocation(0, 10, symbol, 0)])
    opd = Section(".opd", bytes(24), 3, 8, [code, toc])
    if fault == "executable":
        opd.flags |= 4
    elif fault == "alignment":
        opd.alignment = 4
    elif fault == "environment":
        opd.data = bytes(23) + b"\x01"
    elif fault == "short":
        opd.data = bytes(25)
    elif fault == "missing":
        opd.relocations.pop()
    elif fault == "symbol":
        symbol = replace(symbol, offset=8)
    elif fault == "branch":
        text.relocations[0] = replace(text.relocations[0], addend=8)
    else:
        invalid = {
            "code-field": replace(code, offset=4), "code-kind": replace(code, kind=44),
            "code-section": replace(code, symbol=Symbol("", 3, 0)),
            "code-data": replace(code, symbol=Symbol("", 2, 0)),
            "unaligned": replace(code, addend=1), "outside": replace(code, addend=8),
            "toc-field": replace(toc, offset=16), "toc-kind": replace(toc, kind=38),
            "toc-addend": replace(toc, addend=8), "toc-symbol": replace(toc, symbol=symbol),
        }
        opd.relocations[int(fault.startswith("toc-"))] = invalid[fault]
    with pytest.raises(ValueError, match="ELFv1 extension"):
        powerpc_elfv1.resolve_entries(Object({1: text, 2: opd}, {"func": symbol}), _ABI)


def test_elfv1_descriptor_aliases() -> None:
    imports = {"original": 0x1000, "alias": 0x1000, "other": 0x1100, "data": 0x3000}
    relocations = [Relocation(i * 8, 38, Symbol(name, "SHN_UNDEF", 0), 0) for i, name in enumerate(imports)]
    obj = Object({1: Section(".data", bytes(32), 3, 8, relocations)}, {})
    functions = set(imports) - {"data"}
    powerpc_elfv1.bind_imports(obj, _ABI, imports, functions, {"original"}, {"alias": "original"})
    assert [r.symbol for r in relocations] == [
        Symbol("original", 2, 0), Symbol("original", 2, 0), Symbol("other", "SHN_ABS", 0x2018),
        Symbol("data", "SHN_UNDEF", 0),
    ]
    assert obj.sections[2].data == bytes(24)
    assert obj.sections[2].relocations == [
        Relocation(0, 38, Symbol("original", "SHN_UNDEF", 0), 0),
        Relocation(8, 38, Symbol(".TOC.", "SHN_ABS", _ABI.toc), 0),
    ]
    imports["mislabeled"] = 0x3000
    functions.add("mislabeled")
    for kind, name, addend, message in [
        (10, "data", 0, "lacks"), (38, "mislabeled", 0, "lacks"), (38, "other", 8, "addend"),
    ]:
        obj.sections[1].relocations = [Relocation(0, kind, Symbol(name, "SHN_UNDEF", 0), addend)]
        with pytest.raises(ValueError, match=message):
            powerpc_elfv1.bind_imports(obj, _ABI, imports, functions, set(), {})


def test_elfv1_object_abi(tmp_path: Path, arch: str) -> None:
    source, obj = tmp_path / "body.c", tmp_path / "body.o"
    source.write_text("int body(void) { return 1; }")
    subprocess.run([*_cc(arch), "-c", source, "-o", obj], check=True)
    endian = "<" if arch == ELFV1_LE else ">"
    native, opposite = (PPC64LE, PPC64) if arch == ELFV1_LE else (PPC64, PPC64LE)
    target = replace(native, flags=1, elfv1=_ABI)
    data = bytearray(obj.read_bytes())
    with obj.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        body = next(i for i, s in enumerate(symbols.iter_symbols()) if s.name == "body")
        other = symbols["sh_offset"] + body * symbols["sh_entsize"] + 5
    for flags in (0, 1):
        pack_into(endian + "I", data, 48, flags)
        obj.write_bytes(data)
        with pytest.raises(ValueError, match="matching the ppc64"):
            Object.read(obj, replace(opposite, flags=1, elfv1=_ABI))
        extension = Object.read(obj, target)
        assert extension.sections[extension.symbols["body"].section].flags & 4
    pack_into(endian + "I", data, 48, 2)
    obj.write_bytes(data)
    for wrong in (target, native):
        with pytest.raises(ValueError, match=f"matching the {native.isa} ABI"):
            Object.read(obj, wrong)
    pack_into(endian + "I", data, 48, 1)
    for local in (1, 3):
        data[other] = local << 5
        obj.write_bytes(data)
        with pytest.raises(ValueError, match="unsupported PowerPC64 local entry"):
            Object.read(obj, target)


@pytest.mark.parametrize("prefix", [False, True])
def test_elfv1_descriptor_inside_hook(program: Path, arch: str, prefix: bool, capsys: pytest.CaptureFixture[str]) -> None:
    args = _args(program, arch)
    image = Binary(program)
    order = "little" if arch == ELFV1_LE else "big"
    start = int.from_bytes(image.read(image.symbol_address("transform"), 8), order)
    descriptor = image.symbol_address("other")
    image.write(descriptor, (start + 4).to_bytes(8, order))
    if prefix:
        # A second callable entry at the suffix of PADDI is still live under @@.
        image.write(start, b"".join(w.to_bytes(4, order) for w in (0x06100000, 0x38600010)))
    image.write_to_disk(program)
    xml = ET.parse(args[1])
    functions = xml.find("FUNCTIONS")
    functions.remove(functions.find("FUNCTION[@NAME='other']"))
    xml.write(args[1])
    marker = "@@" if prefix else "@"
    Path(args[2]).write_text(f"int {marker}transform(int x) {{ return 1; }}")
    output, receipt = program.parent / "out", program.parent / "receipt"
    output.write_bytes(b"old")
    receipt.write_bytes(b"previous")
    assert main(args) == 1
    message = capsys.readouterr().err
    assert ("reference into its entry window" if prefix else "reference into replacement body") in message
    assert f"ELFv1 descriptor at {descriptor:#x}" in message
    assert (output.read_bytes(), receipt.read_bytes()) == (b"old", b"previous")
