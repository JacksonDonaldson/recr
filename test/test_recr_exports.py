"""Check the metadata passed from Ghidra exports to recr."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from ir import Function
from parsers import ghidra_xml
from parsers.base import SplitFunction
from recr import main
from recompiler.exports import Exports, Segment, read_ghidra_exports
from recompiler.ghidra_types import GhidraTypes
from recompiler.target import AARCH64, X86_32, X86_64, Target
from recompiler.x86 import PltHook


def test_reference_description_preserves_owners() -> None:
    bodies = [
        Function("inner", -1, 20, 5), Function("outer", -1, 10, 30),
        Function("inner", -1, 20, 2), Function("empty", -1, 20, 0),
    ]
    splits = [
        SplitFunction(Function("split", -1, 40, 8), ((18, 22), (40, 44))),
        SplitFunction(Function("overlap", -1, 19, 6), ((19, 22), (20, 23))),
    ]
    exports = Exports({}, {}, {}, [], set(), bodies=bodies, split_functions=splits)
    assert exports.source_owner(9) == ""
    assert exports.source_owner(10) == " in 'outer'"
    assert exports.source_owner(20) == " in 'inner', 'outer', 'inner', 'split', 'overlap'"
    assert exports.source_owner(22) == " in 'inner', 'outer', 'overlap'"
    assert exports.source_owner(25) == " in 'outer'"
    assert exports.source_owner(40) == " in 'split'"
    assert exports.source_owner(44) == ""
    exports.reference_details[40] = [(25, "read"), (None, "unknown"), (25, "read"), (44, "write")]
    assert exports.reference_description(40, loader=True) == (
        "read from 0x19 in 'outer', unknown, write from 0x2c, loader reference, split function entry"
    )
    assert exports.reference_description(18) == ""


def test_reference_description_avoids_quadratic_scan() -> None:
    comparisons = 0

    class Source(int):
        def __ge__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__ge__(other)

        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    count = 512
    bodies = [Function(f"f{i}", -1, 8 * i, 4) for i in range(count)]
    exports = Exports({}, {}, {}, [], set(), bodies=bodies)
    exports.reference_details[0] = [(Source(8 * i), "read") for i in range(count)]
    assert exports.reference_description(0) == ", ".join(
        f"read from {8 * i:#x} in 'f{i}'" for i in range(count)
    )
    assert 0 < comparisons < 4 * count * count.bit_length()


def test_reference_description_reuses_indexes() -> None:
    class Splits(list[SplitFunction]):
        scans = 0

        def __iter__(self) -> Iterator[SplitFunction]:
            self.scans += 1
            return super().__iter__()

    splits = Splits([SplitFunction(Function("split", -1, 4, 4), ((0, 2), (4, 6)))])
    exports = Exports({}, {}, {}, [], set(), split_functions=splits)
    assert splits.scans == 0
    assert exports.reference_description(0) == ""
    assert exports.reference_description(4) == "split function entry"
    assert splits.scans == 1
    assert exports.source_owner(1) == " in 'split'"
    assert exports.source_owner(2) == ""
    assert exports.source_owner(5) == " in 'split'"
    assert splits.scans == 2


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


def test_namespaced_zig_pointer_keeps_qualifiers_and_alignment_checks() -> None:
    types = GhidraTypes(ET.fromstring("""<PROGRAM><DATATYPES>
      <TYPE_DEF NAME="u8" NAMESPACE="/DWARF" DATATYPE="uchar" DATATYPE_NAMESPACE="/" />
      <TYPE_DEF NAME="?*const_u8" NAMESPACE="/DWARF" DATATYPE="u8 *" DATATYPE_NAMESPACE="/DWARF" />
      <TYPE_DEF NAME="?*align(3)_u8" NAMESPACE="/DWARF" DATATYPE="u8 *" DATATYPE_NAMESPACE="/DWARF" />
    </DATATYPES></PROGRAM>"""), X86_64)
    assert types.resolve("?*const_u8", "/DWARF").render() == "const unsigned char *"
    assert types.resolve("?*align(3)_u8", "/DWARF") is None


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


@pytest.mark.parametrize("record", ["compute", "app::compute"])
def test_entry_signature_overrides_function_definition(tmp_path: Path, record: str) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <DATATYPES>
        <FUNCTION_DEF NAME="{record}">
          <RETURN_TYPE DATATYPE="void" />
        </FUNCTION_DEF>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="app::compute" ENTRY_POINT="1010">
          <ADDRESS_RANGE START="1010" END="101f" />
          <RETURN_TYPE DATATYPE="int" />
          <TYPEINFO_CMT>int app::compute(int x)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    functions = ghidra_xml.parse(str(xml)).functions
    exports = read_ghidra_exports(xml, functions, [], X86_64)
    assert exports.address("compute") == 0x1010
    assert exports.function_declarations == {("compute", 0x1010): "extern int compute(int);"}
    assert exports.declarations == {"compute": "extern int compute(int);"}

    program = ET.parse(xml).getroot()
    signature = program.find("FUNCTIONS/FUNCTION/TYPEINFO_CMT")
    for text in (
        "Unknown app::compute(int x)", "int app::compute()", "int app::compute(int x",
        "int app::compute(void, int x)",
    ):
        signature.text = text
        exports = read_ghidra_exports(xml, functions, [], X86_64, program=program)
        assert ("compute", 0x1010) in exports.unsupported_hook_prototypes
        assert "compute" not in exports.declarations

    program.find("FUNCTIONS/FUNCTION").remove(signature)
    exports = read_ghidra_exports(xml, functions, [], X86_64, program=program)
    assert exports.declarations == {"compute": "extern void compute(void);"}
    assert ("compute", 0x1010) in exports.missing_hook_prototypes


def test_entry_type_namespaces_take_priority(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <DATATYPES>
        <TYPE_DEF NAME="uint16" NAMESPACE="/app" DATATYPE="ushort" DATATYPE_NAMESPACE="/" />
        <FUNCTION_DEF NAME="app::read_value">
          <RETURN_TYPE DATATYPE="uint16" DATATYPE_NAMESPACE="/" />
        </FUNCTION_DEF>
        <FUNCTION_DEF NAME="consume">
          <RETURN_TYPE DATATYPE="void" />
          <PARAMETER DATATYPE="uint16" DATATYPE_NAMESPACE="/app" />
        </FUNCTION_DEF>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="app::read_value" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f" />
          <RETURN_TYPE DATATYPE="uint16" DATATYPE_NAMESPACE="/app" />
          <TYPEINFO_CMT>uint16 app::read_value(void)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="other::consume" ENTRY_POINT="1010">
          <ADDRESS_RANGE START="1010" END="101f" />
          <TYPEINFO_CMT>void other::consume(uint16 x)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    exports = read_ghidra_exports(xml, ghidra_xml.parse(str(xml)).functions, [], X86_64)
    assert exports.declarations == {
        "read_value": "extern unsigned short read_value(void);",
        "consume": "extern void consume(unsigned __int128);",
    }
    for name, declaration in exports.declarations.items():
        assert exports.function_declarations[name, exports.address(name)] == declaration


def test_entry_parameter_namespaces_disambiguate_conflicting_records(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <DATATYPES>
        <TYPE_DEF NAME="uint16" NAMESPACE="/app" DATATYPE="ushort" DATATYPE_NAMESPACE="/" />
        <FUNCTION_DEF NAME="consume" NAMESPACE="/a">
          <RETURN_TYPE DATATYPE="void" />
          <PARAMETER DATATYPE="uint16" DATATYPE_NAMESPACE="/" />
          <PARAMETER DATATYPE="uint16" DATATYPE_NAMESPACE="/" />
        </FUNCTION_DEF>
        <FUNCTION_DEF NAME="consume" NAMESPACE="/b">
          <RETURN_TYPE DATATYPE="void" />
          <PARAMETER DATATYPE="uint16" DATATYPE_NAMESPACE="/app" />
          <PARAMETER DATATYPE="uint16" DATATYPE_NAMESPACE="/app" />
        </FUNCTION_DEF>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="consume" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f" />
          <TYPEINFO_CMT>void consume(uint16 x, uint16 y)</TYPEINFO_CMT>
          <STACK_FRAME>
            <STACK_VAR NAME="y" STACK_PTR_OFFSET="0x8" DATATYPE="uint16" DATATYPE_NAMESPACE="/app" />
          </STACK_FRAME>
          <REGISTER_VAR NAME="x" REGISTER="DI" DATATYPE="uint16" DATATYPE_NAMESPACE="/" />
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    functions = ghidra_xml.parse(str(xml)).functions
    program = ET.parse(xml).getroot()
    for _ in range(2):
        exports = read_ghidra_exports(xml, functions, [], X86_64, program=program)
        declaration = "extern void consume(unsigned __int128, unsigned short);"
        assert exports.declarations == {"consume": declaration}
        assert exports.function_declarations == {("consume", 0x1000): declaration}

        register = program.find("FUNCTIONS/FUNCTION/REGISTER_VAR")
        register.set("NAME", "unrelated")
        exports = read_ghidra_exports(xml, functions, [], X86_64, program=program)
        assert "consume" not in exports.declarations
        assert ("consume", 0x1000) in exports.unsupported_hook_prototypes
        register.set("NAME", "x")
        datatypes = program.find("DATATYPES")
        datatypes[:] = reversed(datatypes)

    program.find("FUNCTIONS/FUNCTION/STACK_FRAME/STACK_VAR").set("NAME", "x")
    program.find("FUNCTIONS/FUNCTION/TYPEINFO_CMT").text = "void consume(uint16 x)"
    exports = read_ghidra_exports(xml, functions, [], X86_64, program=program)
    assert "consume" not in exports.declarations
    assert ("consume", 0x1000) in exports.unsupported_hook_prototypes


@pytest.mark.parametrize("convention", ["__cdecl", "__stdcall"])
def test_i386_external_import_convention(tmp_path: Path, convention: str) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text(f"""<PROGRAM>
      <FUNCTIONS>
        <FUNCTION NAME="&lt;EXTERNAL&gt;::compute" ENTRY_POINT="EXTERNAL:1">
          <TYPEINFO_CMT>int {convention} compute(int x)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    exports = read_ghidra_exports(xml, [], [], X86_32, imports={"compute": {0x1000}})
    assert exports.declarations == ({"compute": "extern int compute(int);"} if convention == "__cdecl" else {})


def test_skipped_record_leaves_valid_namesake_at_same_address(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      <FUNCTIONS>
        <FUNCTION NAME="compute" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="1005"/>
          <TYPEINFO_CMT>int compute(void)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="compute" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1001" END="1005"/>
          <TYPEINFO_CMT>void compute(void)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    parsed = ghidra_xml.parse(str(xml))
    exports = read_ghidra_exports(xml, parsed.functions, [], X86_64, rejected_entries=parsed.rejected_ghidra_entries)
    assert exports.address("compute") == 0x1000
    assert exports.declarations == {"compute": "extern int compute(void);"}


@pytest.mark.parametrize("external", [False, True])
def test_rejected_stub_is_not_recreated(tmp_path: Path, external: bool) -> None:
    xml = tmp_path / "program.xml"
    extra = """
        <FUNCTION NAME="&lt;EXTERNAL&gt;::compute" ENTRY_POINT="7000">
          <ADDRESS_RANGE START="7000" END="7000"/>
          <TYPEINFO_CMT>int compute(void)</TYPEINFO_CMT>
        </FUNCTION>""" if external else ""
    xml.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      <MEMORY_MAP><MEMORY_SECTION ARTIFICIAL="y" START_ADDR="7000" LENGTH="10"/></MEMORY_MAP>
      <FUNCTIONS>
        <FUNCTION NAME="&lt;EXTERNAL&gt;::compute" ENTRY_POINT="2000">
          <ADDRESS_RANGE START="2001" END="2005"/>
          <TYPEINFO_CMT>int compute(void)</TYPEINFO_CMT>
        </FUNCTION>{extra}
      </FUNCTIONS>
    </PROGRAM>""")
    parsed = ghidra_xml.parse(str(xml))
    exports = read_ghidra_exports(
        xml, parsed.functions, [], X86_64, bias=0x1000, rejected_entries=parsed.rejected_ghidra_entries,
        imports={"compute": {0x1000}}, plt_hooks={("compute", 0x1000): PltHook(0x1000, 0x3000)},
    )
    assert not exports.functions.get("compute")
    assert not exports.function_declarations and not exports.declarations
    with pytest.raises(ValueError, match="start of a body range"):
        exports.address("compute")
    if not external:
        pe = read_ghidra_exports(
            xml, parsed.functions, [], replace(X86_64, pe_image_base=0x140000000),
            dll_imports={"compute": {0x140001000}}, rejected_entries=parsed.rejected_ghidra_entries,
        )
        assert not pe.declarations


def test_external_imports_use_qualified_type_information(tmp_path: Path) -> None:
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM>
      <DATATYPES>
        <TYPE_DEF NAME="word" NAMESPACE="/app" DATATYPE="uint" DATATYPE_NAMESPACE="/" />
        <FUNCTION_DEF NAME="consume">
          <RETURN_TYPE DATATYPE="void" />
          <PARAMETER DATATYPE="word" DATATYPE_NAMESPACE="/" />
        </FUNCTION_DEF>
        <FUNCTION_DEF NAME="&lt;EXTERNAL&gt;::consume">
          <RETURN_TYPE DATATYPE="void" />
          <PARAMETER DATATYPE="word" DATATYPE_NAMESPACE="/app" />
        </FUNCTION_DEF>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="&lt;EXTERNAL&gt;::consume" ENTRY_POINT="EXTERNAL:1">
          <TYPEINFO_CMT>void consume(word x)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    elf = read_ghidra_exports(xml, [], [], X86_64, imports={"consume": {0x1000}},
                              plt_hooks={("consume", 0x1000): PltHook(0x1000, 0x2000)})
    declaration = "extern void consume(unsigned int);"
    assert elf.declarations == {"consume": declaration}
    assert elf.function_declarations == {("consume", 0x1000): declaration}
    pe = read_ghidra_exports(xml, [], [], replace(X86_64, pe_image_base=0x140000000),
                             dll_imports={"consume": {0x140001000}})
    assert pe.declarations == {"consume": "extern __attribute__((dllimport)) void consume(unsigned int);"}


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


def test_nested_array_declarators() -> None:
    types = GhidraTypes(ET.fromstring("""<PROGRAM><DATATYPES>
      <TYPE_DEF NAME="P" DATATYPE="int[3] *" />
    </DATATYPES></PROGRAM>"""), X86_64)
    assert types.resolve("P[4] *").render("foo") == "int (* (* foo)[4])[3]"
    assert types.resolve("const P[2][4] *").render("foo") == "int (* const (* foo)[2][4])[3]"
    assert types.resolve("P[0] *") is None


def test_nested_array_import_and_hook(tmp_path: Path, capsys) -> None:
    xml, manifest, source = (tmp_path / name for name in ("program.xml", "image.yaml", "hook.re.c"))
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <DATATYPES><TYPE_DEF NAME="P" DATATYPE="int[3] *" /></DATATYPES>
      <FUNCTIONS><FUNCTION NAME="consume" ENTRY_POINT="1000">
        <ADDRESS_RANGE START="1000" END="100f" />
        <TYPEINFO_CMT>int consume(P[4] *rows)</TYPEINFO_CMT>
      </FUNCTION></FUNCTIONS>
      <DATA><DEFINED_DATA ADDRESS="1010" DATATYPE="P[4] *" SIZE="0x8" /></DATA>
      <SYMBOL_TABLE><SYMBOL NAME="foo" ADDRESS="1010" /></SYMBOL_TABLE>
    </PROGRAM>""")
    (tmp_path / "image.bin").write_bytes(b"\x90" * 13 + b"\x31\xc0\xc3" + bytes(8 + 128))
    manifest.write_text("""binary: image.bin
regions: [{start_address: 0x1000, file_offset: 0, length: 152}]
freed: [{address: 0x1018, length: 128, permissions: rx}]
""")
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    source.write_text("""
        typedef int (*P)[3];
        _Static_assert(sizeof(*foo) == 32, "expected four pointers");
        int @consume(P (*rows)[4]) { return rows == foo; }
    """)
    assert main(args) == 0
    before = out.read_bytes(), receipt.read_bytes()
    source.write_text("int @consume(int (**rows)[3][4]) { return 0; }")
    assert main(args) == 1
    assert "conflicting types" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before


def test_namespaced_uint16_import_and_hook(tmp_path: Path, capsys) -> None:
    xml, manifest, source = (tmp_path / name for name in ("program.xml", "image.yaml", "hook.re.c"))
    xml.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <DATATYPES>
        <TYPE_DEF NAME="uint16" NAMESPACE="/types" DATATYPE="ushort" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="uint16" NAMESPACE="/other" DATATYPE="uint" DATATYPE_NAMESPACE="/" />
        <FUNCTION_DEF NAME="read_value">
          <RETURN_TYPE DATATYPE="uint16" DATATYPE_NAMESPACE="/types" />
          <PARAMETER DATATYPE="uint16" DATATYPE_NAMESPACE="/types" />
        </FUNCTION_DEF>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="read_value" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f" />
          <TYPEINFO_CMT>uint16 read_value(uint16 value)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    exports = read_ghidra_exports(xml, ghidra_xml.parse(str(xml)).functions, [], X86_64)
    declaration = "extern unsigned short read_value(unsigned short);"
    assert exports.declarations == {"read_value": declaration}
    assert exports.function_declarations == {("read_value", 0x1000): declaration}

    (tmp_path / "image.bin").write_bytes(b"\x90" * 13 + b"\x89\xf8\xc3" + bytes(128))
    manifest.write_text("""binary: image.bin
regions: [{start_address: 0x1000, file_offset: 0, length: 144}]
freed: [{address: 0x1010, length: 128, permissions: rx}]
""")
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    source.write_text("unsigned short @read_value(unsigned short x) { return read_value(x) + 1; }")
    assert main(args) == 0
    before = out.read_bytes(), receipt.read_bytes()
    source.write_text("unsigned __int128 @read_value(unsigned __int128 x) { return x; }")
    assert main(args) == 1
    assert "conflicting types" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before


def test_namespaced_typedef_precedence() -> None:
    types = GhidraTypes(ET.fromstring("""<PROGRAM><DATATYPES>
      <TYPE_DEF NAME="int16" NAMESPACE="/types" DATATYPE="short" DATATYPE_NAMESPACE="/" />
      <TYPE_DEF NAME="int16" NAMESPACE="/broken" DATATYPE="int16" DATATYPE_NAMESPACE="/broken" />
      <TYPE_DEF NAME="int16" NAMESPACE="/conflict" DATATYPE="short" />
      <TYPE_DEF NAME="int16" NAMESPACE="/conflict" DATATYPE="int" />
      <TYPE_DEF NAME="word" NAMESPACE="/types" DATATYPE="int16" DATATYPE_NAMESPACE="/types" />
    </DATATYPES></PROGRAM>"""), X86_64)
    assert types.resolve("const int16 *", "/types").render() == "const short *"
    assert types.resolve("word", "/types").render() == "short"
    assert types.resolve("int16", "/broken") is None
    assert types.resolve("int16", "/conflict") is None
    for namespace in (None, "/", "/missing"):
        assert types.resolve("int16", namespace).render() == "__int128"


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


@pytest.mark.parametrize(("parameter", "expected"), [
    ("long unsigned", "unsigned long"), ("long long unsigned", "unsigned long long"),
    ("int unsigned", "unsigned int"), ("long long unsigned int x", "unsigned long long"),
    ("unsigned float", None), ("unsigned signed", None), ("long long long", None),
    ("long restrict", None), ("double _Complex", None), ("unsigned __int128", None),
    ("signed __int128", None), ("long _Float16", None), ("unsigned __float128", None),
    ("void x", None), ("void x, long", None), ("const void", None),
    ("void", "void"), ("const void *x", "const void *"),
])
def test_scalar_parameter_spelling(tmp_path: Path, parameter: str, expected: str | None) -> None:
    xml = tmp_path / "scalar.xml"
    xml.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <FUNCTIONS><FUNCTION NAME="f" ENTRY_POINT="1000">
        <ADDRESS_RANGE START="1000" END="100f" />
        <TYPEINFO_CMT>int f({parameter})</TYPEINFO_CMT>
      </FUNCTION></FUNCTIONS>
    </PROGRAM>""")
    exports = read_ghidra_exports(xml, ghidra_xml.parse(str(xml)).functions, [], X86_64)
    if expected is None:
        assert exports.unsupported_hook_prototypes == {("f", 0x1000): f"int f({parameter})"}
        assert not exports.declarations and not exports.function_declarations
    else:
        declaration = f"extern int f({expected});"
        assert exports.declarations == {"f": declaration}
        assert exports.function_declarations == {("f", 0x1000): declaration}


def test_scalar_hook_cli(tmp_path: Path, capsys) -> None:
    xml, manifest, source = (tmp_path / name for name in ("program.xml", "image.yaml", "hook.re.c"))
    program = """<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <FUNCTIONS><FUNCTION NAME="identity" ENTRY_POINT="1000">
        <ADDRESS_RANGE START="1000" END="100f" />
        <TYPEINFO_CMT>long unsigned identity(long unsigned)</TYPEINFO_CMT>
      </FUNCTION></FUNCTIONS>
    </PROGRAM>"""
    xml.write_text(program)
    (tmp_path / "image.bin").write_bytes(b"\x90" * 12 + b"\x48\x89\xf8\xc3" + bytes(128))
    manifest.write_text("""binary: image.bin
regions: [{start_address: 0x1000, file_offset: 0, length: 144}]
freed: [{address: 0x1010, length: 128, permissions: rx}]
""")
    source.write_text("unsigned long @identity(unsigned long x) { return identity(x); }")
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    assert main(args) == 0
    before = out.read_bytes(), receipt.read_bytes()
    xml.write_text(program.replace("(long unsigned)", "(long unsigned signed)"))
    assert main(args) == 1
    assert "cannot translate the exported signature" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before


def test_scalar_qualifiers_merge_across_typedefs() -> None:
    types = GhidraTypes(ET.fromstring("""<PROGRAM><DATATYPES>
      <TYPE_DEF NAME="Q" DATATYPE="const int"/>
      <TYPE_DEF NAME="A" NAMESPACE="/a" DATATYPE="volatile Q"/>
      <TYPE_DEF NAME="A" NAMESPACE="/b" DATATYPE="volatile const int"/>
      <TYPE_DEF NAME="P" DATATYPE="long unsigned * volatile"/>
      <TYPE_DEF NAME="B" NAMESPACE="/a" DATATYPE="const P"/>
      <TYPE_DEF NAME="B" NAMESPACE="/b" DATATYPE="unsigned long * volatile const"/>
    </DATATYPES></PROGRAM>"""), X86_64)
    assert types.resolve("A").render() == "const volatile int"
    assert types.resolve("B").render() == "unsigned long * const volatile"
    assert types.resolve("const B *").render() == "unsigned long * const volatile *"


def test_restrict_requires_object_pointer() -> None:
    types = GhidraTypes(None, replace(X86_64, pe_image_base=0x140000000))
    assert types.resolve("restrict _onexit_t") is None
    assert types.resolve("_onexit_t * restrict").render("p") == "int (* * restrict p)(void)"
