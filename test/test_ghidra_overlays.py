"""Check that Ghidra overlays cannot select bytes from the base image."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest
import yaml

import codezip
import recr
from binary.binary import Binary
from parsers import ghidra_xml
from parsers.base import ParseError
from test.test_recr_split_imports import _raw


@pytest.fixture
def image(tmp_path: Path) -> tuple[Path, Path, int]:
    asm, binary, xml = (tmp_path / name for name in ("program.s", "program", "program.xml"))
    asm.write_text("""
        .text
        .global _start
    _start:
        mov $7, %eax
        ret
    spare:
        .fill 192, 1, 0x90
        ret
    """)
    subprocess.run(["gcc", "-nostdlib", "-pie", asm, "-o", binary], check=True)
    base = 0x100000
    entry = Binary(binary).symbol_address("_start") + base
    xml.write_text(f"""<PROGRAM IMAGE_BASE="{base:x}">
        <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc"/>
        <MEMORY_MAP>
          <MEMORY_SECTION NAME=".text" START_ADDR="ram:{entry:x}" LENGTH="0xc7" PERMISSIONS="rx"/>
          <MEMORY_SECTION NAME="debug" START_ADDR=".debug_info::OTHER:{entry:x}" LENGTH="0xc7"/>
        </MEMORY_MAP>
        <FUNCTIONS>
          <FUNCTION NAME="primary" ENTRY_POINT="{entry:x}">
            <ADDRESS_RANGE START="{entry:x}" END="{entry+5:x}"/>
            <TYPEINFO_CMT>int primary(void)</TYPEINFO_CMT>
          </FUNCTION>
          <FUNCTION NAME="spare" ENTRY_POINT="{entry+6:x}">
            <ADDRESS_RANGE START="{entry+6:x}" END="{entry+198:x}"/>
          </FUNCTION>
        </FUNCTIONS>
    </PROGRAM>""")
    return binary, xml, entry


@pytest.mark.parametrize("marker", ["@", "@@"])
def test_overlay_hook_boundary(image, tmp_path: Path, capsys, marker: str) -> None:
    binary, xml, entry = image
    tree = ET.parse(xml)
    bank = ET.SubElement(tree.find("MEMORY_MAP"), "MEMORY_SECTION", NAME="code",
                         START_ADDR=f"bank1::ram:{entry-1:x}", LENGTH="1")
    tree.write(xml)
    hook, out, receipt = (tmp_path / name for name in ("a.re.c", "out", "receipt"))
    hook.write_text(f"int {marker}primary(void) {{ return 31; }}")
    args = [str(binary), str(xml), str(hook), "-o", str(out), "-r", str(receipt)]
    if marker == "@@":
        args.extend(("--hook-entry", f"primary={entry-0x100000:#x}"))
    assert recr.main(args) == 0, capsys.readouterr().err
    before = out.read_bytes(), receipt.read_bytes()
    # Cover just the last byte, outside the five-byte entry jump.
    bank.set("START_ADDR", f"bank1::ram:{entry+5:x}")
    tree.write(xml)
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "Ghidra overlay" in error and "primary" in error and "bank1" in error
    assert before == (out.read_bytes(), receipt.read_bytes())


def test_overlay_and_ram_at_same_address(image, tmp_path: Path, capsys) -> None:
    binary, xml, entry = image
    tree = ET.parse(xml)
    start = f"bank1::ram:{entry:x}"
    ET.SubElement(tree.find("MEMORY_MAP"), "MEMORY_SECTION", NAME="code", START_ADDR=start, LENGTH="6")
    node = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="bank_handler", ENTRY_POINT=start)
    ET.SubElement(node, "ADDRESS_RANGE", START=start, END=f"bank1::ram:{entry+5:x}")
    ET.SubElement(node, "TYPEINFO_CMT").text = "int bank_handler(void)"
    ET.SubElement(ET.SubElement(tree.getroot(), "SYMBOL_TABLE"), "SYMBOL", NAME="bank_handler", ADDRESS=start)
    tree.write(xml)
    args = [str(binary), str(xml)]
    assert recr.main(["--inspect", "--json", *args, "bank_handler", "primary"]) == 0
    rows = json.loads(capsys.readouterr().out)["entries"]
    assert [row["name"] for row in rows] == ["bank_handler", "primary"]
    for row in rows:
        assert row["hook"] is None and row["declaration"] is None
        assert row["normal_error"]["reason"] == row["forced_error"]["reason"] == "ghidra-overlay"
        assert "bank1" in row["normal_error"]["diagnostic"]
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @bank_handler(void) { return 31; }")
    for mode in ("--plan", "--requirements", "--template"):
        assert recr.main([mode, *args, str(hook)]) == 1
        captured = capsys.readouterr()
        assert "Ghidra overlay" in captured.err + captured.out
    assert recr.main(["--template", *args, "bank_handler"]) == 1
    assert "Ghidra overlay" in capsys.readouterr().err


@pytest.mark.parametrize("field", ["ENTRY_POINT", "START", "END"])
def test_qualified_without_memory_map(tmp_path: Path, capsys, field: str) -> None:
    manifest, xml, source = _raw(tmp_path)
    tree = ET.parse(xml)
    node = tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']")
    owner = node if field == "ENTRY_POINT" else node.find("ADDRESS_RANGE")
    owner.set(field, "bank2::ram:" + owner.get(field))
    tree.write(xml)
    parsed = ghidra_xml.parse(str(xml))
    assert not parsed.split_functions and [f.name for f in parsed.functions] == ["caller"]
    assert (0x1010, 0x1016, "app::helper") in parsed.skipped_ranges
    assert (0x1040, 0x1046, "app::helper") in parsed.skipped_ranges
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(tmp_path / "out")]
    # The default source imports helper from an unrelated hook.
    assert recr.main(args) == 1
    assert "Ghidra overlay" in capsys.readouterr().err
    source.write_text("int @@helper(void) { return 1; }")
    assert recr.main(args) == 1
    assert "Ghidra overlay" in capsys.readouterr().err
    source.write_text("int @caller(void) { return 1; }")
    assert recr.main(args) == 0, capsys.readouterr().err


def test_overlay_blocks_compaction(image, tmp_path: Path) -> None:
    binary, xml, entry = image
    tree = ET.parse(xml)
    bank = ET.SubElement(tree.find("MEMORY_MAP"), "MEMORY_SECTION", NAME="bank",
                         START_ADDR=f"bank::ram:{entry+199:x}", LENGTH="1")
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(binary), str(xml), "-o", str(out), "-r", str(receipt)]
    for offset in (199, 198):
        bank.set("START_ADDR", f"bank::ram:{entry+offset:x}")
        tree.write(xml)
        assert codezip.main(args) == 0
        spare = entry + 6 - 0x100000
        data = Binary(out).read(spare, 193)
        assert data == (b"\xff" * 193 if offset == 199 else Binary(binary).read(spare, 193))
        assert any(r["address"] == spare for r in yaml.safe_load(receipt.read_text())["freed"]) == (offset == 199)


@pytest.mark.parametrize("length", [None, "0", "bad!"])
def test_incomplete_overlay_map(image, length: str | None) -> None:
    _, xml, entry = image
    tree = ET.parse(xml)
    bank = ET.SubElement(tree.find("MEMORY_MAP"), "MEMORY_SECTION", NAME="code", START_ADDR=f"bank::ram:{entry:x}")
    if length is not None:
        bank.set("LENGTH", length)
    tree.write(xml)
    with pytest.raises(ParseError, match="overlay"):
        ghidra_xml.parse(str(xml))


def test_overlay_inferred_after_base_function(image, tmp_path: Path, capsys) -> None:
    binary, xml, entry = image
    tree = ET.parse(xml)
    node = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="other::primary",
                         ENTRY_POINT=f"bank1::ram:{entry-1:x}")
    ET.SubElement(node, "ADDRESS_RANGE", START=f"bank1::ram:{entry-1:x}", END=f"bank1::ram:{entry:x}")
    tree.write(xml)
    parsed = ghidra_xml.parse(str(xml))
    assert ("primary", entry) in parsed.overlay_functions
    assert ("other::primary", entry - 1) in parsed.overlay_functions
    normalized = Binary(binary).normalize_export(parsed)
    assert normalized.overlay_at(entry - 0x100000, entry - 0x100000 + 1) == "bank1"
    assert normalized.overlay_at(entry, entry + 1) is None
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @primary(void) { return 1; }")
    assert recr.main(["--plan", str(binary), str(xml), str(hook)]) == 1
    assert "Ghidra overlay" in capsys.readouterr().err


def test_raw_overlay_free_boundary(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path)
    source.write_text("int @caller(void) { return 1; }")
    tree = ET.parse(xml)
    bank = ET.SubElement(ET.SubElement(tree.getroot(), "MEMORY_MAP"), "MEMORY_SECTION",
                         START_ADDR="bank::ram:107f", LENGTH="1")
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    tree.write(xml)
    assert recr.main(args) == 0, capsys.readouterr().err
    before = out.read_bytes(), receipt.read_bytes()
    bank.set("LENGTH", "2")
    tree.write(xml)
    assert recr.main(args) == 1
    assert "overlaps Ghidra overlay" in capsys.readouterr().err
    assert before == (out.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("case", ["plain", "artificial", "external"])
def test_overlay_does_not_select_same_named_function(tmp_path: Path, capsys, case: str) -> None:
    manifest, xml, source = _raw(tmp_path)
    tree = ET.parse(xml)
    fn = tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']")
    fn.set("NAME", "<EXTERNAL>::caller" if case == "external" else "banked::caller")
    fn.set("ENTRY_POINT", "bank2::ram:1040")
    if case == "artificial":
        ET.SubElement(ET.SubElement(tree.getroot(), "MEMORY_MAP"), "MEMORY_SECTION",
                      START_ADDR="ram:1040", LENGTH="8", ARTIFICIAL="y")
    tree.write(xml)
    args = [str(manifest), str(xml), str(source), "--codezipless", "--plan"]
    source.write_text("int @@caller(void) { return 1; }")
    assert recr.main(args) == 1
    assert "Ghidra overlay" in capsys.readouterr().err
    assert recr.main([*args, "--hook-entry", "caller=0x1040"]) == 1
    assert "Ghidra overlay" in capsys.readouterr().err
    assert recr.main([*args, "--hook-entry", "caller=0x1000"]) == 0


def test_raw_overlay_protects_other_fragment(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path)
    tree = ET.parse(xml)
    ET.SubElement(ET.SubElement(tree.getroot(), "MEMORY_MAP"), "MEMORY_SECTION",
                  START_ADDR="bank::ram:1015", LENGTH="1")
    tree.write(xml)
    source.write_text("int @caller(void) { return 1; }")
    args = [str(manifest), str(xml), str(source), "--codezipless", "--plan"]
    assert recr.main(args) == 0
    document = yaml.safe_load(manifest.read_text())
    document["freed"].append(dict(address=0x1045, length=1, permissions="rx"))
    manifest.write_text(yaml.safe_dump(document))
    assert recr.main(args) == 1
    assert "overlaps skipped function 'app::helper'" in capsys.readouterr().err


def test_xml_overlay_address_errors(tmp_path: Path) -> None:
    _, xml, _ = _raw(tmp_path)
    tree = ET.parse(xml)
    span = tree.find("FUNCTIONS/FUNCTION/ADDRESS_RANGE")
    span.set("START", "bank::ram:1001")
    span.set("END", "bank::ram:1000")
    tree.write(xml)
    with pytest.raises(ParseError, match="overlay function range"):
        ghidra_xml.parse(str(xml))


def test_other_overlay(image, tmp_path: Path, capsys) -> None:
    binary, xml, entry = image
    tree = ET.parse(xml)
    address = f"bank::OTHER:{entry:x}"
    fn = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="other", ENTRY_POINT=address)
    ET.SubElement(fn, "ADDRESS_RANGE", START=address, END=f"bank::OTHER:{entry+5:x}")
    ET.SubElement(ET.SubElement(tree.getroot(), "MARKUP"), "MEMORY_REFERENCE",
                  ADDRESS=f"{entry+10:x}", TO_ADDRESS=f"bank::OTHER:{entry+1:x}")
    tree.write(xml)
    parsed = ghidra_xml.parse(str(xml))
    assert not parsed.rejected_ghidra_entries and not parsed.skipped_ranges
    args = [str(binary), str(xml)]
    assert recr.main(["--inspect", "--json", *args, "primary", "other"]) == 0
    primary, other = json.loads(capsys.readouterr().out)["entries"]
    assert primary["hook"] == "@" and primary["declaration"]
    assert other["normal_error"]["reason"] == "ghidra-overlay"
    assert "Ghidra overlay" in other["import_error"]
    source = tmp_path / "hook.re.c"
    source.write_text("extern int other(void); int @primary(void) { return other(); }")
    assert recr.main(["--plan", *args, str(source)]) == 1
    assert "Ghidra overlay" in capsys.readouterr().err


def test_overlay_arm_context(tmp_path: Path) -> None:
    xml = tmp_path / "arm.xml"
    xml.write_text("""<PROGRAM>
        <PROCESSOR LANGUAGE_PROVIDER="ARM:LE:32:v7"/>
        <REGISTER_VALUES>
          <REGISTER_VALUE_RANGE REGISTER="TMode" START_ADDRESS="1000" LENGTH="30" VALUE="0"/>
          <REGISTER_VALUE_RANGE REGISTER="TMode" START_ADDRESS="bank::ram:1010" LENGTH="10" VALUE="1"/>
        </REGISTER_VALUES>
        <SYMBOL_TABLE><SYMBOL NAME="other" ADDRESS="bank::OTHER:1001"/></SYMBOL_TABLE>
    </PROGRAM>""")
    parsed = ghidra_xml.parse(str(xml))
    assert parsed.arm_ranges == ((0x1000, 0x1030, "$a"),)
    assert not parsed.thumb_entry_points


def test_overlay_references(image, capsys) -> None:
    binary, xml, entry = image
    tree = ET.parse(xml)
    start = f"bank::OTHER:{entry+1:x}"
    ET.SubElement(ET.SubElement(tree.getroot(), "SYMBOL_TABLE"), "SYMBOL", NAME="other", ADDRESS=start)
    tree.write(xml)
    args = ["--inspect", "--json", str(binary), str(xml), "primary"]
    assert recr.main(args) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] == "@"
    ET.SubElement(ET.SubElement(tree.getroot(), "MARKUP"), "MEMORY_REFERENCE",
                  ADDRESS=start, TO_ADDRESS=f"{entry+1:x}")
    tree.write(xml)
    assert recr.main(args) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["normal_error"]["reason"] == "entry-reference"
    assert "XML memory reference" in row["normal_error"]["diagnostic"]
    assert "from 0x" not in row["normal_error"]["diagnostic"]


def test_nested_overlay_entry(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path)
    tree = ET.parse(xml)
    sections = ET.SubElement(tree.getroot(), "MEMORY_MAP")
    ET.SubElement(sections, "MEMORY_SECTION", START_ADDR="outer::ram:1030", LENGTH="11")
    ET.SubElement(sections, "MEMORY_SECTION", START_ADDR="inner::ram:1031", LENGTH="1")
    # Only the entry is banked. A separate bad body record cannot hide it.
    node = tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']")
    node.remove(node.findall("ADDRESS_RANGE")[1])
    tree.write(xml)
    parsed = ghidra_xml.parse(str(xml))
    assert "outer" in parsed.overlay_functions["app::helper", 0x1040]
    doc = yaml.safe_load(manifest.read_text())
    doc["symbols"] = {"alias": dict(address=0x1040, declaration="extern int alias(void);")}
    manifest.write_text(yaml.safe_dump(doc))
    source.write_text("extern int alias(void); int @caller(void) { return alias(); }")
    args = [str(manifest), str(xml), str(source), "--codezipless", "--plan", "-Wghidra-overlay"]
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "[-Wghidra-overlay]" in error
    assert "cannot resolve" in error and "Ghidra overlay 'outer'" in error
