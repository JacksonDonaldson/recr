"""Exercise struct declarations in Ghidra templates and compiled hooks."""

from __future__ import annotations

from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest

import recr
from parsers import ghidra_xml
from parsers.ghidra_project import locate_database
from recompiler.compiler import CompilerError, compile_rec, import_header
from recompiler.exports import _declare, read_ghidra_exports
from recompiler.ghidra_types import GhidraTypes
from recompiler.target import X86_32, X86_64
from test.test_recr_project import project


def _types(records: str, target=X86_64) -> GhidraTypes:
    return GhidraTypes(ET.fromstring(f"<PROGRAM><DATATYPES>{records}</DATATYPES></PROGRAM>"), target)


def test_struct_dependencies_and_arrays(tmp_path: Path) -> None:
    types = _types("""
      <STRUCTURE NAME="Atlas" SIZE="0x20">
        <MEMBER NAME="points" DATATYPE="Point[2]" OFFSET="0x0" SIZE="0x10"/>
        <MEMBER NAME="more" DATATYPE="Atlas *[2]" OFFSET="0x10" SIZE="0x10"/>
      </STRUCTURE>
      <TYPE_DEF NAME="Point" DATATYPE="Vector" DATATYPE_NAMESPACE="/geometry"/>
      <STRUCTURE NAME="Vector" NAMESPACE="/geometry" SIZE="0x8">
        <MEMBER NAME="x" DATATYPE="short" OFFSET="0x0" SIZE="0x2"/>
        <MEMBER NAME="y" DATATYPE="short[3]" OFFSET="0x2" SIZE="0x6"/>
      </STRUCTURE>
      <STRUCTURE NAME="Ref" SIZE="0x10">
        <MEMBER NAME="map" DATATYPE="const Atlas *" OFFSET="0x0" SIZE="0x8"/>
        <MEMBER NAME="link" DATATYPE="Link *" OFFSET="0x8" SIZE="0x8"/>
      </STRUCTURE>
      <STRUCTURE NAME="Link" SIZE="0x8">
        <MEMBER NAME="ref" DATATYPE="Ref *" OFFSET="0x0" SIZE="0x8"/>
      </STRUCTURE>
    """)
    ref = types.resolve("struct Ref *")
    header = import_header({"ref": _declare("ref", ref), "other": _declare("other", types.resolve("Atlas *"))})
    assert header.index("struct Vector {") < header.index("struct Atlas {")
    assert "struct Vector points[2];" in header and "struct Atlas * more[2];" in header
    assert "offsetof(struct Atlas, more) == 16" in header
    assert "sizeof(struct Vector) == 8" in header
    assert "_Alignof(struct Vector) == 2" in header
    source = tmp_path / "check.c"
    source.write_text(header + """
        int check(void) {
            return ref->link->ref->map->more[0]->points[1].y[2] + other->points[0].x;
        }
    """)
    subprocess.run(["gcc", "-std=gnu17", "-Werror", "-fsyntax-only", source], check=True)


def test_struct_target_layout_and_padding() -> None:
    records = """
      <STRUCTURE NAME="Item" SIZE="0x8">
        <MEMBER NAME="code" DATATYPE="char" SIZE="0x1" OFFSET="0x0"/>
        <MEMBER DATATYPE="undefined" SIZE="0x1" OFFSET="0x1"/>
        <MEMBER NAME="next" DATATYPE="Item *" SIZE="0x4" OFFSET="0x4"/>
      </STRUCTURE>
    """
    item = _types(records, X86_32).resolve("Item")
    assert item is not None
    assert "_Alignof(struct Item) == 4" in _declare("item", item)
    assert _types(records).resolve("Item") is None
    assert _declare("item", _types(records).resolve("Item *")) == "struct Item;\nextern struct Item * item;"


@pytest.mark.parametrize("change", [
    'NAME="x"', 'NAME="return"', 'NAME="bad-name"', 'NAME="SIZE_MAX"', 'NAME=""',
    'DATATYPE="Unknown"', 'DATATYPE="int:3"', 'DATATYPE="Sample"', 'DATATYPE="void"',
    'SIZE="0x2"', 'OFFSET="0x3"', 'OFFSET="0x5"', 'OFFSET="-1"', 'OFFSET="bad!"',
])
def test_bad_struct_stays_opaque(change: str) -> None:
    field = ET.fromstring('<MEMBER NAME="y" DATATYPE="int" SIZE="0x4" OFFSET="0x4"/>')
    key, value = change.split("=")
    field.set(key, value.strip('"'))
    types = _types(f"""
      <STRUCTURE NAME="Sample" SIZE="0x8">
        <MEMBER NAME="x" DATATYPE="int" SIZE="0x4" OFFSET="0x0"/>
        {ET.tostring(field, encoding="unicode")}
      </STRUCTURE>
    """)
    assert types.resolve("Sample") is None
    assert _declare("s", types.resolve("Sample *")) == "struct Sample;\nextern struct Sample * s;"


def test_conflicting_struct_tags_are_opaque() -> None:
    types = _types("""
      <STRUCTURE NAME="Point" NAMESPACE="/one" SIZE="0x4">
        <MEMBER NAME="x" DATATYPE="int" SIZE="0x4" OFFSET="0x0"/>
      </STRUCTURE>
      <STRUCTURE NAME="Point" NAMESPACE="/two" SIZE="0x4">
        <MEMBER NAME="x" DATATYPE="float" SIZE="0x4" OFFSET="0x0"/>
      </STRUCTURE>
    """)
    assert types.resolve("Point", "/one") is None
    assert not types.resolve("Point *", "/two").definitions


def test_struct_hook_boundary(tmp_path: Path, capsys) -> None:
    manifest, xml, source, binary, receipt = (
        tmp_path / s for s in ("image.yaml", "image.xml", "hook.re.c", "out", "receipt")
    )
    (tmp_path / "image.bin").write_bytes(b"\x90" * 13 + b"\x89\xf8\xc3" + bytes(128))
    manifest.write_text("""binary: image.bin
regions: [{start_address: 0x1000, file_offset: 0, length: 144}]
freed: [{address: 0x1010, length: 128, permissions: rx}]
""")
    valid = """<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      <DATATYPES>
        <STRUCTURE NAME="Score" SIZE="0x4">
          <MEMBER NAME="points" DATATYPE="int" SIZE="0x4" OFFSET="0x0"/>
        </STRUCTURE>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="score" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f"/>
          <TYPEINFO_CMT>Score score(Score value)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>"""
    xml.write_text(valid)
    source.write_text("struct Score @score(struct Score value) { ++value.points; return value; }")
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(binary), "-r", str(receipt)]
    assert recr.main(args) == 0
    before = binary.read_bytes(), receipt.read_bytes()
    assert recr.main([*args, "--", "-fpack-struct=1"]) == 1
    assert "ABI layout of struct Score" in capsys.readouterr().err
    assert (binary.read_bytes(), receipt.read_bytes()) == before
    xml.write_text(valid.replace('OFFSET="0x0"', 'OFFSET="0x1"'))
    assert recr.main(args) == 1
    assert "cannot translate the exported signature" in capsys.readouterr().err
    assert (binary.read_bytes(), receipt.read_bytes()) == before


@pytest.fixture(scope="module")
def sample_elf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("struct-program")
    source, binary = root / "program.c", root / "sample"
    source.write_text("""
        struct Node { char code; int score; struct Node *next; };
        typedef struct Pair { short x, y; } Pair;
        struct Wrapper { struct Node node; Pair values[2]; };
        struct Wrapper context = { { 3, 7, 0 }, { { 2, 9 }, { 4, 1 } } };
        Pair transform(struct Wrapper *state, Pair p) {
            p.x += state->node.score;
            return p;
        }
        static void __attribute__((used)) spare(void) {
            __asm__ volatile(".rept 512; nop; .endr");
        }
        int main(void) {
            Pair p = transform(&context, context.values[0]);
            return p.x + p.y;
        }
    """)
    subprocess.run(["gcc", "-gdwarf-4", "-O0", "-fno-pie", "-no-pie", source, "-o", binary], check=True)
    return binary


def test_struct_hook_from_ghidra(project, sample_elf: Path, tmp_path: Path) -> None:
    selector, xml = project
    header, hook, output = (tmp_path / name for name in ("api.h", "hook.re.c", "out"))
    hook.write_text("""
        #include "api.h"
        struct Pair @transform(struct Wrapper *state, struct Pair p) {
            p = transform(state, p);
            p.y += state->node.code + context.values[1].x;
            return p;
        }
    """)
    assert subprocess.run([sample_elf], timeout=5).returncode == 18
    for metadata in (xml, locate_database(selector)):
        args = [str(sample_elf), str(metadata)]
        assert recr.main(["--template", *args, "transform", "context", "-o", str(header)]) == 0
        text = header.read_text()
        assert text.count("struct Pair {") == text.count("struct Wrapper {") == 1
        assert "struct Node * next;" in text
        assert "offsetof(struct Node, score) == 4" in text
        assert "struct Pair values[2];" in text
        assert "extern struct Wrapper context;" in text
        assert "extern struct Pair transform(struct Wrapper *, struct Pair);" in text
        assert recr.main([*args, str(hook), "-o", str(output)]) == 0
        assert subprocess.run([output], timeout=5).returncode == 25


@pytest.mark.parametrize("compiler", ["gcc", "clang"])
def test_manual_pointer_definition(tmp_path: Path, compiler: str) -> None:
    types = _types("""
      <STRUCTURE NAME="Box" SIZE="0x4">
        <MEMBER NAME="points" DATATYPE="int" SIZE="0x4" OFFSET="0x0"/>
      </STRUCTURE>
    """)
    hook = tmp_path / "box.re.c"
    (tmp_path / "custom.h").write_text("struct Box { int custom; };")
    hook.write_text('#include "custom.h"\nint @get(struct Box *b) { return b->custom; }')
    signature = types.resolve("int").function([types.resolve("Box *")])
    declarations = {"get": _declare("get", signature), "context": _declare("context", types.resolve("Box"))}
    compile_rec(hook, hook.read_text(), ("get",), declarations, [], compiler, tmp_path, X86_64)
    hook.write_text('#include "custom.h"\nint @get(struct Box b) { return b.custom; }')
    signature = types.resolve("int").function([types.resolve("Box")])
    with pytest.raises(CompilerError, match="redefinition of"):
        declarations["get"] = _declare("get", signature)
        compile_rec(hook, hook.read_text(), ("get",), declarations, [], compiler, tmp_path, X86_64)


def test_struct_gaps_and_packed_access(tmp_path: Path) -> None:
    types = _types("""
      <STRUCTURE NAME="Packet" SIZE="0xc">
        <MEMBER NAME="type" DATATYPE="char" OFFSET="0x0" SIZE="0x1"/>
        <MEMBER NAME="code" DATATYPE="int" OFFSET="0x1" SIZE="0x4"/>
        <MEMBER NAME="payload" DATATYPE="short" OFFSET="0x8" SIZE="0x2"/>
      </STRUCTURE>
      <STRUCTURE NAME="Message" SIZE="0xc">
        <MEMBER NAME="packet" DATATYPE="Packet" OFFSET="0x0" SIZE="0xc"/>
      </STRUCTURE>
    """)
    assert not types.resolve("Packet").supported_value
    assert not types.resolve("Message").supported_value
    pointer = types.resolve("Message *")
    assert pointer.supported_value
    header = import_header({"msg": _declare("msg", pointer)})
    assert "__recr_pad_5[3]" in header and "__recr_pad_10[2]" in header
    source = tmp_path / "check.c"
    source.write_text(header + "int get(void) { return msg->packet.code + msg->packet.payload; }")
    subprocess.run(["gcc", "-std=gnu17", "-Werror", "-fsyntax-only", source], check=True)


def test_pinned_xml_structs() -> None:
    root = ET.parse(Path(__file__).parent / "fixtures" / "sample_ghidra.xml").getroot()
    types = GhidraTypes(root, X86_64)
    symbols = types.resolve("Elf64_Sym", "/ELF")
    assert symbols.record.size == 24
    assert "offsetof(struct Elf64_Sym, st_value) == 8" in _declare("sym", symbols)
    assert types.resolve("evp_pkey_ctx_st") is None
    assert not types.resolve("evp_pkey_ctx_st *").definitions


@pytest.mark.parametrize("signature", ["Packet score(int x)", "int score(Packet x)"])
def test_packed_signature_is_unsupported(tmp_path: Path, signature: str) -> None:
    xml = tmp_path / "export.xml"
    xml.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      <DATATYPES>
        <STRUCTURE NAME="Packet" SIZE="0x5">
          <MEMBER NAME="code" DATATYPE="int" OFFSET="0x1" SIZE="0x4"/>
        </STRUCTURE>
      </DATATYPES>
      <FUNCTIONS>
        <FUNCTION NAME="score" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f"/>
          <TYPEINFO_CMT>{signature}</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    exports = read_ghidra_exports(xml, ghidra_xml.parse(str(xml)).functions, [], X86_64)
    assert exports.unsupported_hook_prototypes == {("score", 0x1000): signature}
    assert "score" not in exports.declarations


@pytest.mark.parametrize("size, offset", [("0x5", "0x0"), ("0x8", "0x4")])
def test_explicit_padding_excludes_by_value(size: str, offset: str) -> None:
    types = _types(f"""
      <STRUCTURE NAME="Box" SIZE="{size}">
        <MEMBER NAME="x" DATATYPE="int" OFFSET="{offset}" SIZE="0x4"/>
      </STRUCTURE>
    """)
    assert not types.resolve("Box").supported_value
    assert types.resolve("Box *").definitions


def test_variable_struct_and_incomplete_metadata() -> None:
    for attr in ('SIZE="0x4" VARIABLE_LENGTH="y"', 'SIZE="0x0"', ''):
        types = _types(f"""
          <STRUCTURE NAME="Var" {attr}>
            <MEMBER NAME="x" DATATYPE="int" OFFSET="0x0" SIZE="0x4"/>
          </STRUCTURE>
        """)
        assert types.resolve("Var") is None
        assert not types.resolve("Var *").definitions


@pytest.mark.parametrize("name", ["dword", "uint32_t"])
def test_struct_member_namespace_over_scalar(name: str) -> None:
    types = _types(f"""
      <STRUCTURE NAME="{name}" NAMESPACE="/types" SIZE="0x4">
        <MEMBER NAME="x" DATATYPE="float" DATATYPE_NAMESPACE="/" SIZE="0x4" OFFSET="0x0"/>
      </STRUCTURE>
      <STRUCTURE NAME="Wrapper" SIZE="0x4">
        <MEMBER NAME="nested" DATATYPE="{name}" DATATYPE_NAMESPACE="/types" SIZE="0x4" OFFSET="0x0"/>
      </STRUCTURE>
    """)
    # Identical size and offsets cannot distinguish SSE from integer arguments.
    wrapper = _declare("wrap", types.resolve("Wrapper"))
    assert f"struct {name} nested;" in wrapper and "float x;" in wrapper
    assert types.resolve(name + " *", "/types").render() == f"struct {name} *"
    assert types.resolve(name, "/").render() == "uint32_t"


def test_conflicting_member_tag_kinds_stay_opaque() -> None:
    types = _types("""
      <STRUCTURE NAME="Token" NAMESPACE="/one" SIZE="0x4">
        <MEMBER NAME="x" DATATYPE="int" OFFSET="0x0" SIZE="0x4"/>
      </STRUCTURE>
      <UNION NAME="Token" NAMESPACE="/two" SIZE="0x4"/>
      <STRUCTURE NAME="Holder" SIZE="0x10">
        <MEMBER NAME="a" DATATYPE="Token *" DATATYPE_NAMESPACE="/one" OFFSET="0x0" SIZE="0x8"/>
        <MEMBER NAME="b" DATATYPE="Token *" DATATYPE_NAMESPACE="/two" OFFSET="0x8" SIZE="0x8"/>
      </STRUCTURE>
    """)
    assert _declare("h", types.resolve("Holder *")) == "struct Holder;\nextern struct Holder * h;"
    assert types.resolve("Holder") is None


def test_nested_type_depth_limit() -> None:
    records = []
    inner = "int"
    for i in range(32):
        for j in range(10):
            records.append(f'<TYPE_DEF NAME="T{i}_{j}" DATATYPE="{inner}"/>')
            inner = f"T{i}_{j}"
        records.append(f"""<STRUCTURE NAME="S{i}" SIZE="0x4">
            <MEMBER NAME="v" DATATYPE="{inner}" OFFSET="0x0" SIZE="0x4"/>
        </STRUCTURE>""")
        inner = f"S{i}"
    types = _types("".join(records))
    assert _declare("s", types.resolve("S31 *")) == "struct S31;\nextern struct S31 * s;"
    assert types.resolve("S31") is None
    assert types.resolve("S6") is None
    assert types.resolve("S5").supported_value
