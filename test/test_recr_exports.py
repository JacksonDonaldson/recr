"""Check the metadata passed from Ghidra exports to recr."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from parsers import ghidra_xml
from recompiler.exports import Segment, read_ghidra_exports
from recompiler.ghidra_types import GhidraTypes
from recompiler.target import AARCH64, X86_32, X86_64, Target


@pytest.mark.parametrize(("target", "quad", "wide_pointer"), [
    (X86_32, "__float128", "struct recr_uint128 *"),
    (Target("riscv32", "EM_RISCV", 32, flags=5, march="rv32gc"), "long double", "struct recr_uint128 *"),
    (AARCH64, "long double", "unsigned __int128 *"),
])
def test_ghidra_zig_scalars_use_target_abi(target: Target, quad: str, wide_pointer: str) -> None:
    types = GhidraTypes(ET.fromstring("""<PROGRAM><DATATYPES>
        <TYPE_DEF NAME="f16" NAMESPACE="/DWARF" DATATYPE="float2" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="f128" NAMESPACE="/DWARF" DATATYPE="float16" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="f80" NAMESPACE="/DWARF" DATATYPE="float10" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="u128" NAMESPACE="/DWARF" DATATYPE="uint16" DATATYPE_NAMESPACE="/" />
        <ENUM NAME="compiler_rt.comparef.Order" NAMESPACE="/DWARF/comparef.zig" SIZE="0x4">
          <ENUM_ENTRY NAME="lt" VALUE="-0x1" />
          <ENUM_ENTRY NAME="eq" VALUE="0x0" />
          <ENUM_ENTRY NAME="gt" VALUE="0x1" />
        </ENUM>
    </DATATYPES></PROGRAM>"""), target)
    assert types.resolve("f16").render() == "_Float16"
    assert types.resolve("f128").render() == quad
    assert types.resolve("compiler_rt.comparef.Order").render() == "int32_t"
    assert types.resolve("?*u128").render() == wide_pointer
    assert types.resolve("f80") is None
    if target.bits == 32:
        assert types.resolve("u128") is None


def test_ghidra_win64_uses_header_types_for_conflicting_typedefs() -> None:
    program = ET.fromstring("""<PROGRAM><DATATYPES>
        <TYPE_DEF NAME="DWORD" NAMESPACE="/DWARF" DATATYPE="uint" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="DWORD" NAMESPACE="/WinDef.h" DATATYPE="ulong" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="PDWORD" NAMESPACE="/DWARF/minwindef.h" DATATYPE="DWORD *" DATATYPE_NAMESPACE="/DWARF" />
        <TYPE_DEF NAME="PDWORD" NAMESPACE="/WinDef.h" DATATYPE="DWORD *" DATATYPE_NAMESPACE="/WinDef.h" />
        <TYPE_DEF NAME="__time64_t" NAMESPACE="/DWARF" DATATYPE="sqword" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="__time64_t" NAMESPACE="/crtdefs.h" DATATYPE="longlong" DATATYPE_NAMESPACE="/" />
    </DATATYPES></PROGRAM>""")
    pe_types = GhidraTypes(program, replace(X86_64, pe_image_base=0x140000000))
    elf_types = GhidraTypes(program, X86_64)
    assert pe_types.resolve("DWORD", "/DWARF").render() == "unsigned long"
    assert pe_types.resolve("PDWORD").render() == "unsigned long *"
    assert pe_types.resolve("__time64_t").render() == "long long"
    assert pe_types.resolve("_onexit_t").render("callback") == "int (* callback)(void)"
    assert elf_types.resolve("DWORD") is None


def test_ghidra_win64_mingw_format_union_requires_the_exported_layout() -> None:
    program = ET.fromstring("""<PROGRAM><DATATYPES>
      <UNION NAME="__pformat_fpreg_t" NAMESPACE="/DWARF/mingw_pformat.c" SIZE="0x10">
        <MEMBER NAME="__pformat_fpreg_double_t" DATATYPE="double" OFFSET="0x0" SIZE="0x8" />
        <MEMBER NAME="__pformat_fpreg_ldouble_t" DATATYPE="long double" OFFSET="0x0" SIZE="0x10" />
        <MEMBER NAME="field_2" DATATYPE="anon_struct_16_2_b02704d6_for___pformat_fpreg_t_2" OFFSET="0x0" SIZE="0x10" />
        <MEMBER NAME="__pformat_fpreg_bitmap" DATATYPE="wchar_t[5]" OFFSET="0x0" SIZE="0xa" />
        <MEMBER NAME="__pformat_fpreg_bits" DATATYPE="ulong" OFFSET="0x0" SIZE="0x4" />
      </UNION>
    </DATATYPES></PROGRAM>""")
    target = replace(X86_64, pe_image_base=0x140000000)
    datatype = GhidraTypes(program, target).resolve("__pformat_fpreg_t")
    assert datatype is not None
    assert datatype.render("value") == "union recr_pformat_fpreg value"
    definition, = datatype.definitions
    assert "unsigned short __pformat_fpreg_bitmap[5];" in definition
    assert "_Alignof(union recr_pformat_fpreg) == 16" in definition
    assert GhidraTypes(program, X86_64).resolve("__pformat_fpreg_t") is None

    member = program.find("DATATYPES/UNION/MEMBER[@NAME='__pformat_fpreg_bitmap']")
    member.set("SIZE", "0x8")
    assert GhidraTypes(program, target).resolve("__pformat_fpreg_t") is None


def test_ghidra_zig_aggregate_with_nested_type_name(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="AARCH64:LE:64:v8A" />
      <DATATYPES>
        <STRUCTURE NAME="compiler_rt.complexAbi(f32,compiler_rt.hardFloatAbi(f32)).Abi"
                   NAMESPACE="/DWARF/compiler_rt.zig/compiler_rt.complexAbi(f32,compiler_rt.hardFloatAbi(f32))"
                   SIZE="0x8">
          <MEMBER NAME="real" DATATYPE="f32" OFFSET="0x0" SIZE="0x4" />
          <MEMBER NAME="imag" DATATYPE="f32" OFFSET="0x4" SIZE="0x4" />
        </STRUCTURE>
        <STRUCTURE NAME="compiler_rt.f80__struct_0.Abi" NAMESPACE="/DWARF/compiler_rt.zig/compiler_rt.f80__struct_0"
                   SIZE="0x10">
          <MEMBER NAME="mantissa" DATATYPE="u64" OFFSET="0x0" SIZE="0x8" />
          <MEMBER NAME="exponent" DATATYPE="u16" OFFSET="0x8" SIZE="0x2" />
        </STRUCTURE>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="convert" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f" />
          <RETURN_TYPE DATATYPE="compiler_rt.f80__struct_0.Abi *"
                       DATATYPE_NAMESPACE="/DWARF/compiler_rt.zig/compiler_rt.f80__struct_0" SIZE="0x4" />
          <TYPEINFO_CMT>compiler_rt.f80__struct_0.Abi convert(compiler_rt.complexAbi(f32,compiler_rt.hardFloatAbi(f32)).Abi input)</TYPEINFO_CMT>
          <REGISTER_VAR NAME="__return_storage_ptr__" REGISTER="a0"
                        DATATYPE="compiler_rt.f80__struct_0.Abi *"
                        DATATYPE_NAMESPACE="/DWARF/compiler_rt.zig/compiler_rt.f80__struct_0" />
        </FUNCTION>
        <FUNCTION NAME="__addxf3" ENTRY_POINT="1010">
          <ADDRESS_RANGE START="1010" END="101f" />
          <RETURN_TYPE DATATYPE="void" DATATYPE_NAMESPACE="/" SIZE="0x0" />
          <TYPEINFO_CMT>void __addxf3(compiler_rt.f80__struct_0.Abi a, compiler_rt.f80__struct_0.Abi b)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="__atomic_load_16" ENTRY_POINT="1020">
          <ADDRESS_RANGE START="1020" END="102f" />
          <RETURN_TYPE DATATYPE="void" DATATYPE_NAMESPACE="/" SIZE="0x0" />
          <TYPEINFO_CMT>void __atomic_load_16(uint16 * src)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    functions = ghidra_xml.parse(str(xml)).functions
    program = ET.parse(xml).getroot()
    target = Target("riscv32", "EM_RISCV", 32, flags=5, march="rv32gc")
    key = ("convert", 0x1000)
    exports = read_ghidra_exports(xml, functions, [], target, program=program)
    declaration = exports.function_declarations[key]
    assert "struct recr_f80_abi { uint64_t mantissa; uint16_t exponent; };" in declaration
    assert "struct recr_complex_f32 { float real; float imag; };" in declaration
    assert declaration.endswith("extern struct recr_f80_abi convert(struct recr_complex_f32);")
    assert exports.declarations["convert"] == declaration
    assert ("__addxf3", 0x1010) in exports.unsupported_hook_prototypes
    assert "__addxf3" not in exports.declarations
    assert ("__atomic_load_16", 0x1020) in exports.unsupported_hook_prototypes
    assert "__atomic_load_16" not in exports.declarations

    for node in program.findall("FUNCTIONS/FUNCTION")[1:]:
        node.remove(node.find("TYPEINFO_CMT"))
    program.find("DATATYPES/STRUCTURE/MEMBER[@NAME='imag']").set("OFFSET", "0x3")
    exports = read_ghidra_exports(xml, functions, [], target, program=program)
    assert key in exports.unsupported_hook_prototypes
    assert not exports.missing_hook_prototypes


@pytest.mark.parametrize(("destinations", "expected"), [
    pytest.param(None, set(), id="no-markup"),
    pytest.param((), set(), id="empty-markup"),
    pytest.param(("ram:80001000",), {0x80001000}, id="single-reference"),
    pytest.param(("80001000", "ram:80001004", "ram:80001000"), {0x80001000, 0x80001004}, id="duplicates"),
    pytest.param(("ram:80001000", None), {0x80001000}, id="missing-destination"),
])
def test_ghidra_references_preserve_target(
    tmp_path: Path, destinations: tuple[str | None, ...] | None, expected: set[int],
) -> None:
    root = ET.Element("PROGRAM")
    if destinations is not None:
        markup = ET.SubElement(root, "MARKUP")
        for index, destination in enumerate(destinations):
            reference = ET.SubElement(markup, "MEMORY_REFERENCE", ADDRESS=f"ram:{0x80000000 + 4 * index:x}")
            if destination is not None:
                reference.set("TO_ADDRESS", destination)
    xml = tmp_path / "firmware.xml"
    ET.ElementTree(root).write(xml)

    target = Target("riscv64", "EM_RISCV", 64, flags=5, march="rv64gc")
    exports = read_ghidra_exports(xml, [], [], target)

    assert exports.references == expected
    assert exports.target is target


def test_ghidra_namespaced_function_keeps_its_name_and_typed_definition(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text(
        """<PROGRAM>
          <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
          <DATATYPES>
            <FUNCTION_DEF NAME="AppVprintf">
              <RETURN_TYPE DATATYPE="void" />
            </FUNCTION_DEF>
            <FUNCTION_DEF NAME="main_app::AppVprintf">
              <RETURN_TYPE DATATYPE="int" />
              <PARAMETER DATATYPE="char *" />
            </FUNCTION_DEF>
          </DATATYPES>
          <FUNCTIONS>
            <FUNCTION NAME="main_app::AppVprintf" ENTRY_POINT="1000">
              <ADDRESS_RANGE START="1000" END="100f" />
            </FUNCTION>
          </FUNCTIONS>
        </PROGRAM>""",
        encoding="utf-8",
    )
    functions = ghidra_xml.parse(str(xml)).functions
    function, = functions
    exports = read_ghidra_exports(xml, functions, [], X86_64)

    assert function.name == "main_app::AppVprintf"
    assert exports.functions == {"AppVprintf": [function]}
    assert exports.address("AppVprintf") == 0x1000
    assert exports.declarations == {"AppVprintf": "extern int AppVprintf(char *);"}


def test_ghidra_string_data_import_is_a_character_array(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text(
        """<PROGRAM>
          <DATA>
            <DEFINED_DATA ADDRESS="ram:1008" DATATYPE="string" DATATYPE_NAMESPACE="/" SIZE="0x4" />
          </DATA>
          <SYMBOL_TABLE>
            <SYMBOL NAME="notify_format" ADDRESS="ram:1008" />
          </SYMBOL_TABLE>
        </PROGRAM>""",
        encoding="utf-8",
    )

    exports = read_ghidra_exports(xml, [], [Segment(0x1000, 16, 16, 4)], X86_64)

    assert exports.address("notify_format") == 0x1008
    assert exports.declarations["notify_format"] == "extern char notify_format[];"


def test_ghidra_type_namespaces_disambiguate_formal_types(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <DATATYPES>
        <TYPE_DEF NAME="Number" NAMESPACE="/s" DATATYPE="sdword" />
        <TYPE_DEF NAME="Number" NAMESPACE="/u" DATATYPE="dword" />
        <STRUCTURE NAME="Record" NAMESPACE="/s" SIZE="0x8" />
        <FUNCTION_DEF NAME="selected" NAMESPACE="/DWARF/test.c">
          <RETURN_TYPE DATATYPE="int" />
          <PARAMETER DATATYPE="Number" DATATYPE_NAMESPACE="/s" />
        </FUNCTION_DEF>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="selected" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f" />
          <TYPEINFO_CMT>int selected(Number value)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="ambiguous" ENTRY_POINT="1010">
          <ADDRESS_RANGE START="1010" END="101f" />
          <TYPEINFO_CMT>int ambiguous(Number value)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="by_value" ENTRY_POINT="1020">
          <ADDRESS_RANGE START="1020" END="102f" />
          <TYPEINFO_CMT>int by_value(Record item)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    exports = read_ghidra_exports(xml, ghidra_xml.parse(str(xml)).functions, [], X86_64)
    assert exports.function_declarations == {("selected", 0x1000): "extern int selected(int32_t);"}
    assert set(exports.unsupported_hook_prototypes) == {("ambiguous", 0x1010), ("by_value", 0x1020)}


def test_ghidra_undefined_types_preserve_exact_widths_and_assumptions(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <DATATYPES><TYPE_DEF NAME="Box" DATATYPE="undefined2" DATATYPE_NAMESPACE="/" /></DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="target" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f" />
          <TYPEINFO_CMT>undefined8 target(undefined a, undefined1 b, Box c, undefined4 d, undefined *ptr)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="odd_width" ENTRY_POINT="1010">
          <ADDRESS_RANGE START="1010" END="101f" />
          <TYPEINFO_CMT>undefined3 odd_width(void)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
      <DATA><DEFINED_DATA ADDRESS="1020" DATATYPE="undefined4[2]" SIZE="0x8" /></DATA>
      <SYMBOL_TABLE><SYMBOL NAME="storage" ADDRESS="1020" /></SYMBOL_TABLE>
    </PROGRAM>""")
    exports = read_ghidra_exports(xml, ghidra_xml.parse(str(xml)).functions, [Segment(0x1000, 0x30, 0x30, 7)], X86_64)
    key = ("target", 0x1000)
    assert exports.function_declarations[key] == "extern uint64_t target(uint8_t, uint8_t, uint16_t, uint32_t, void *);"
    assert exports.hook_type_assumptions[key] == {
        ("undefined", "uint8_t"), ("undefined1", "uint8_t"), ("undefined2", "uint16_t"),
        ("undefined4", "uint32_t"), ("undefined8", "uint64_t"),
    }
    assert exports.declarations["storage"] == "extern uint32_t storage[2];"
    assert exports.import_type_assumptions["storage"] == {("undefined4", "uint32_t")}
    assert set(exports.unsupported_hook_prototypes) == {("odd_width", 0x1010)}
