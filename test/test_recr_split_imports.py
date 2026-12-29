"""Exercise calls to Ghidra functions with discontiguous machine code."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shlex
import subprocess
import xml.etree.ElementTree as ET

import pytest
import yaml

from binary.binary import Binary
from ir import Address
from recr import main
from recompiler import compaction_cache
from recompiler.exports import read_ghidra_exports
from recompiler.raw import read_raw_input
from test.aarch64_toolchain import compiler as aarch64_compiler
from uplifter import FunctionExtentError, Uplifter


@pytest.mark.parametrize("cold_first", [True, False])
@pytest.mark.parametrize("mode", ["direct", "indirect", "original", "replacement"])
def test_call_split_pie(tmp_path: Path, capsys, cold_first: bool, mode: str) -> None:
    asm, binary, xml, hook, out = (tmp_path / n for n in ("a.s", "a", "a.xml", "a.re.c", "patched"))
    cold = "cold: mov $21, %eax; pop %rbx; ret; cold_end:"
    force = mode in ("original", "replacement")
    asm.write_text(f"""
        .text
        .global _start
    _start:
        {"xor %edi, %edi; call helper; mov %eax, %ebx; mov $1, %edi; call helper; add %ebx, %eax" if force else "call caller"}
        mov %eax, %edi
        mov $60, %eax
        syscall
    caller:
        mov $1, %eax
        ret
    caller_end:
        {cold if cold_first else ""}
        int3
    spare:
        .fill 256, 1, 0x90
        ret
    helper:
        endbr64
        push %rbx
        mov %edi, %eax
        test %edi, %edi
        je cold
        mov $9, %eax
        pop %rbx
        ret
    helper_end:
        int3
        {"" if cold_first else cold}
    """)
    subprocess.run(["gcc", "-nostdlib", "-pie", asm, "-o", binary], check=True)
    image = Binary(binary)
    bias = 0x100000
    root = ET.Element("PROGRAM", IMAGE_BASE=f"{bias:x}")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:64:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")
    for name, ranges in (
        ("caller", [("caller", "caller_end")]), ("spare", [("spare", "helper")]),
        ("helper", [("cold", "cold_end"), ("helper", "helper_end")]),
    ):
        if force and name == "caller":
            continue
        entry = image.symbol_address(name)
        fn = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{entry + bias:x}")
        for first, last in ranges:
            lo, hi = image.symbol_address(first), image.symbol_address(last)
            ET.SubElement(fn, "ADDRESS_RANGE", START=f"{lo + bias:x}", END=f"{hi + bias - 1:x}")
        if name != "spare":
            params = "int value" if name == "helper" else "void"
            ET.SubElement(fn, "TYPEINFO_CMT").text = f"int {name}({params})"
    ET.ElementTree(root).write(xml)
    if mode == "original":
        assert main(["--inspect", "--json", str(binary), str(xml), hex(entry)]) == 0
        row, = json.loads(capsys.readouterr().out)["entries"]
        assert row["name"] == "helper" and row["ghidra_address"] == entry + bias
        assert row["hook"] == "@@" and row["window"][0] == entry + 4
        assert row["normal_error"]["reason"] == "ghidra-noncontiguous-function"
        assert len(row["ranges"]) == 2 and row["ranges"][int(cold_first)][0] == entry
    hook.write_text({
        "direct": "int @caller(void) { return helper(0) + helper(1); }",
        "indirect": "int @caller(void) { int (*volatile f)(int) = helper; return f(0) + f(1); }",
        "original": "int @@helper(int x) { return helper(x) + 3; }",
        "replacement": "int @@helper(int x) { return x + 4; }",
    }[mode])
    args = [str(binary), str(xml), str(hook), "-o", str(out), "-Werror=ghidra-noncontiguous-function"]
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["success"] and set(plan["trampolines"]) == ({"helper"} if mode == "original" else set())
    assert main(args) == 0
    patched = Binary(out)
    for first, last in (("cold", "cold_end"), ("helper", "helper_end")):
        start = image.symbol_address(first)
        if force and first == "helper":
            assert patched.read(start, 5) == bytes.fromhex("f30f1efae9")
            start += 9
        size = image.symbol_address(last) - start
        assert patched.read(start, size) == image.read(start, size)
    # With an earlier cold block the only spare function is in the gap.
    assert out.stat().st_size == binary.stat().st_size
    assert subprocess.run([out], timeout=5).returncode == {"original": 36, "replacement": 9}.get(mode, 30)


def _raw(tmp_path: Path, *, entry: int = 0x1040, end: int = 0x1045, permissions: str = "rx",
         first: int = 0x1010, first_end: int = 0x1015, label: int | None = None) -> tuple[Path, Path, Path]:
    manifest, xml, source = (tmp_path / name for name in ("a.yaml", "a.xml", "a.re.c"))
    data = bytearray(b"\x90" * 256)
    data[0xf] = data[0x15] = 0xc3
    data[0x40:0x46] = bytes.fromhex("b809000000c3")
    (tmp_path / "a.bin").write_bytes(data)
    manifest.write_text(yaml.safe_dump(dict(binary="a.bin", regions=[
        dict(start_address=0x1000, file_offset=0, length=64),
        dict(start_address=0x1040, file_offset=64, length=64, permissions=permissions),
        dict(start_address=0x1080, file_offset=128, length=128),
    ], freed=[dict(address=0x1080, length=128, permissions="rx")])))
    symbols = f'<SYMBOL_TABLE><SYMBOL NAME="helper" ADDRESS="{label:x}" /></SYMBOL_TABLE>' if label else ""
    xml.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:gcc" />
      <FUNCTIONS>
        <FUNCTION NAME="caller" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="100f" />
          <TYPEINFO_CMT>int caller(void)</TYPEINFO_CMT>
        </FUNCTION>
        <FUNCTION NAME="app::helper" ENTRY_POINT="{entry:x}">
          <ADDRESS_RANGE START="{first:x}" END="{first_end:x}" />
          <ADDRESS_RANGE START="1040" END="{end:x}" />
          <TYPEINFO_CMT>int helper(void)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
      {symbols}
    </PROGRAM>""")
    source.write_text("extern int helper(void); int @caller(void) { return helper(); }")
    return manifest, xml, source


def test_inspect_split_interiors(tmp_path: Path, capsys) -> None:
    manifest, xml, _ = _raw(tmp_path)
    queries = ["0x1011", "0x1016", "0x103f", "0x1041", "0x1045", "0x1046"]
    assert main(["--inspect", str(manifest), str(xml), *queries, "--json"]) == 0
    early, gap, before, middle, last, after = json.loads(capsys.readouterr().out)["entries"]
    assert early["owner"] == "app::helper" and early["offset"] == -0x2f
    assert early["instruction_boundary"] is True and early["hook"] is None
    assert gap["kind"] == before["kind"] == after["kind"] == "absent"
    assert middle["instruction_boundary"] is False and last["instruction_boundary"] is True


def test_inspect_ambiguous_interiors(tmp_path: Path, capsys) -> None:
    manifest, xml, _ = _raw(tmp_path, permissions="r")
    tree = ET.parse(xml)
    other = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="inner", ENTRY_POINT="1011")
    ET.SubElement(other, "ADDRESS_RANGE", START="1011", END="1014")
    tree.write(xml)
    assert main(["--inspect", str(manifest), str(xml), "0x1012", "0x1041", "--json"]) == 0
    inner, split, unmapped = json.loads(capsys.readouterr().out)["entries"]
    assert [inner["owner"], split["owner"]] == ["inner", "app::helper"]
    assert all(row["instruction_boundary"] is None for row in (inner, split, unmapped))
    assert inner["boundary_error"] == split["boundary_error"] == "overlapping function bodies"
    assert "executable memory" in unmapped["boundary_error"]


def test_split_size_in_hook_selection(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path)
    tree = ET.parse(xml)
    other = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="other::helper", ENTRY_POINT="1020")
    ET.SubElement(other, "ADDRESS_RANGE", START="1020", END="1027")
    tree.write(xml)
    source.write_text("int @@helper(void) { return 7; }")
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    out.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "'app::helper' at 0x1040 (12 bytes)" in error
    assert "'other::helper' at 0x1020 (8 bytes)" in error
    assert (out.read_bytes(), receipt.read_bytes()) == (b"old image", b"old receipt")
    assert main([*args, "--hook-entry", "helper=0x1040"]) == 0
    assert out.read_bytes()[0x40] == 0xe9


@pytest.mark.parametrize(("prototype", "definition"), [("@", "@@"), ("@@", "@")])
def test_mixed_hook_markers(tmp_path: Path, capsys, prototype: str, definition: str) -> None:
    manifest, xml, source = _raw(tmp_path)
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    (tmp_path / "config.h").write_text("#define DECLARE (ENABLED && UINTPTR_MAX == UINT64_MAX)\n")
    source.write_text(
        '#include "config.h"\n#if DECLARE\n'
        f"int {prototype}caller(void);\n#endif\n"
        f"int {definition}caller(void);\nint {definition}caller(void) {{ return 1; }}\n"
    )
    assert main([*args, "--", "-DENABLED=0"]) == 0
    assert out.read_bytes()[0] == 0xe9
    previous = out.read_bytes(), receipt.read_bytes()
    capsys.readouterr()
    for options in ([], ["--plan"], ["--requirements"]):
        assert main([*options, *args, "--", "-DENABLED=1"]) == 1
        assert "cannot mix @caller and @@caller" in capsys.readouterr().err
        assert (out.read_bytes(), receipt.read_bytes()) == previous


def test_continued_comment_hides_hook(tmp_path: Path) -> None:
    manifest, xml, source = _raw(tmp_path)
    source.write_text("// continued \\\nint @gone(void);\nint @caller(void) { return 1; }\n")
    assert main(["--plan", str(manifest), str(xml), str(source), "--codezipless"]) == 0


@pytest.mark.parametrize("prefix", [
    "#if 0\nint @@helper(void);\n#endif\n",
    "// continued \\\nint @@helper(void);\n",
    "#define UNUSED int @@helper(void);\n",
    "int @helper(void); int (*p)(void) = &@@helper;\n",
    "int @helper(void); int caller(void) { return @@helper(); }\n",
    "int @@helper;\n",
])
def test_only_hook_declarations_can_force_split_hook(tmp_path: Path, capsys, prefix: str) -> None:
    manifest, xml, source = _raw(tmp_path)
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    source.write_text("int @@helper(void) { return 1; }\n")
    assert main(args) == 0
    assert out.read_bytes()[0x40] == 0xe9
    previous = out.read_bytes(), receipt.read_bytes()
    source.write_text(prefix + "int @helper(void) { return 1; }\n")
    assert main(args) == 1
    assert "Use @@helper" in capsys.readouterr().err
    assert main([*args, "--hook-entry", "helper=0x1040"]) == 1
    assert "--hook-entry requires @@" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize(("options", "detail"), [
    (dict(entry=0x1041, label=0x1041), "start of a body range"),
    (dict(entry=0x103f), "start of a body range"),
    (dict(end=0x1043), "first instruction"),
    (dict(permissions="r"), "file-backed executable"),
    (dict(first_end=0x1040), "overlap"),
    (dict(label=0x1010), "ambiguous exported symbol"),
])
def test_invalid_split_import(tmp_path: Path, capsys, options: dict, detail: str) -> None:
    output, receipt, header = (tmp_path / n for n in ("out", "receipt", "api.h"))
    for path in (output, receipt, header):
        path.write_bytes(b"previous")
    manifest, xml, source = _raw(tmp_path, **options)
    inputs = [str(manifest), str(xml)]
    args = [*inputs, str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    for command in (["--template", *inputs, "helper", "-o", str(header)], ["--plan", *args], args):
        assert main(command) == 1
        result = capsys.readouterr()
        assert detail in result.err and "helper" in result.err
        if command[0] == "--plan":
            assert not json.loads(result.out)["success"]
        assert all(p.read_bytes() == b"previous" for p in (output, receipt, header))


@pytest.mark.parametrize("marker", ["@", "@@"])
@pytest.mark.parametrize("committed", [True, False])
def test_template_split_hook_entry(tmp_path: Path, capsys, marker: str, committed: bool) -> None:
    manifest, xml, source = _raw(tmp_path, end=0x1044)
    tree = ET.parse(xml)
    helper = tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']")
    if not committed:
        helper.remove(helper.find("TYPEINFO_CMT"))
        tree.write(xml)
    source.write_text(f"int {marker}helper(void) {{ return 2; }}")
    header = tmp_path / "api.h"
    args = ["--template", str(manifest), str(xml), str(source), "-o", str(header)]
    # The five-byte MOV fits exactly, even though the return is outside this range.
    assert main([*args, "helper"]) == 0
    assert "extern int helper(void);" in header.read_text()
    assert ("-Wmissing-prototype" in capsys.readouterr().err) == (not committed)

    helper.findall("ADDRESS_RANGE")[1].set("END", "1043")
    tree.write(xml)
    assert main([*args, "caller"]) == 0
    previous = header.read_bytes()
    assert b"helper" not in previous
    for filters in (["helper"], []):
        assert main([*args, *filters]) == 1
        message = capsys.readouterr().err
        assert "cannot import split function 'app::helper' at 0x1040" in message
        assert "first instruction extends past" in message and "0x1043" in message
        assert "5 bytes" in message and "only 4" in message
        assert "Ghidra" in message and "-Wmissing-prototype" not in message
        assert header.read_bytes() == previous


def test_template_ignores_rejected_shorter_duplicate(tmp_path: Path) -> None:
    manifest, xml, source = _raw(tmp_path, first_end=0x1010, end=0x1043)
    tree = ET.parse(xml)
    longer = tree.find("FUNCTIONS/FUNCTION[@NAME='caller']")
    longer.set("NAME", "lib::helper")
    longer.find("TYPEINFO_CMT").text = "void helper(void)"
    tree.write(xml)
    source.write_text("void @helper(void) {}")
    header = tmp_path / "api.h"
    assert main(["--template", str(manifest), str(xml), str(source), "helper", "-o", str(header)]) == 0
    assert "extern void helper(void);" in header.read_text()


def test_inspect_invalid_split_without_prototype(tmp_path: Path, capsys) -> None:
    manifest, xml, _ = _raw(tmp_path, entry=0x1041)
    xml.write_text(xml.read_text().replace("<TYPEINFO_CMT>int helper(void)</TYPEINFO_CMT>", ""))
    assert main(["--inspect", str(manifest), str(xml), "helper", "--json"]) == 0
    result = capsys.readouterr()
    row, = json.loads(result.out)["entries"]
    assert row["kind"] == "absent" and row["hook"] is None
    assert "start of a body range" in result.err and "0x1041" in result.err


@pytest.mark.parametrize("codezipless", [False, True])
@pytest.mark.parametrize("address", [0x1015, 0x1045, 0x1016, 0x103f, 0x1046])
def test_raw_split_free_ranges(tmp_path: Path, capsys, address: int, codezipless: bool) -> None:
    manifest, xml, source = _raw(tmp_path)
    doc = yaml.safe_load(manifest.read_text())
    doc["freed"].append(dict(address=address, length=1, permissions="rx"))
    manifest.write_text(yaml.safe_dump(doc))
    assert read_raw_input(manifest, xml).exports.address("helper") == 0x1040
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(manifest), str(xml), str(source), "-o", str(out), "-r", str(receipt)]
    if codezipless:
        args.append("--codezipless")
    out.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    if address in (0x1015, 0x1045):
        assert main(args) == 1
        assert "overlaps imported split function 'app::helper'" in capsys.readouterr().err
        assert (out.read_bytes(), receipt.read_bytes()) == (b"old image", b"old receipt")
    else:
        assert main(args) == 0
        before = (tmp_path / "a.bin").read_bytes()
        assert out.read_bytes()[0x10:0x16] == before[0x10:0x16]
        assert out.read_bytes()[0x40:0x46] == before[0x40:0x46]


def _check_without_decoder(manifest: Path, xml: Path, reason: str) -> None:
    # The decoder can independently reject unmapped and misaligned reads.
    raw = read_raw_input(manifest, xml)
    exports = read_ghidra_exports(
        xml, raw.parsed.functions, raw.exports.segments, raw.exports.target, split_functions=raw.parsed.split_functions,
    )
    with pytest.raises(ValueError, match=reason):
        exports.address("helper")


def test_split_entry_alignment(tmp_path: Path, capsys) -> None:
    manifest, xml, _ = _raw(tmp_path)
    root = ET.parse(xml)
    root.find("PROCESSOR").set("LANGUAGE_PROVIDER", "AARCH64:LE:64:v8A")
    fn = root.find("FUNCTIONS/FUNCTION[@NAME='app::helper']")
    for entry in (0x1040, 0x1041):
        data = bytearray((tmp_path / "a.bin").read_bytes())
        offset = entry - 0x1000
        data[offset:offset + 4] = bytes.fromhex("c0035fd6")
        (tmp_path / "a.bin").write_bytes(data)
        fn.set("ENTRY_POINT", f"{entry:x}")
        fn.findall("ADDRESS_RANGE")[1].set("START", f"{entry:x}")
        root.write(xml)
        result = main(["--template", str(manifest), str(xml), "helper"])
        if entry == 0x1040:
            assert result == 0
        else:
            _check_without_decoder(manifest, xml, "4-byte alignment")
            assert result == 1
            assert "4-byte alignment" in capsys.readouterr().err


def test_split_entry_decode(tmp_path: Path, capsys) -> None:
    manifest, xml, _ = _raw(tmp_path)
    data = bytearray((tmp_path / "a.bin").read_bytes())
    data[0x40:0x50] = bytes([0x66]) * 16
    (tmp_path / "a.bin").write_bytes(data)
    assert main(["--template", str(manifest), str(xml), "helper"]) == 1
    assert "cannot decode the first instruction" in capsys.readouterr().err


def test_rejected_entry_cannot_be_imported_by_alias(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path, entry=0x1041)
    doc = yaml.safe_load(manifest.read_text())
    doc["symbols"] = {"alias": {"address": 0x1041, "declaration": "extern int alias(void);"}}
    manifest.write_text(yaml.safe_dump(doc))
    raw = read_raw_input(manifest, xml)
    assert "alias" not in raw.exports.declarations
    with pytest.raises(ValueError, match="start of a body range"):
        raw.exports.address("alias")
    source.write_text("int @caller(void) { return 3; }")
    args = [str(manifest), str(xml), str(source), "-o", str(tmp_path / "out")]
    assert main(args) == 0
    assert capsys.readouterr().err.count("[-Wghidra-entry-point-mismatch]") == 1
    assert main([*args, "-Wno-ghidra-entry-point-mismatch"]) == 0
    assert "ghidra-entry-point-mismatch" not in capsys.readouterr().err


def test_split_manifest_entry(tmp_path: Path, capsys) -> None:
    manifest, xml, _ = _raw(tmp_path)
    doc = yaml.safe_load(manifest.read_text())
    for entry in (0x1040, 0x1010):
        doc["symbols"] = {"helper": {"address": entry, "declaration": "extern int helper(void);"}}
        manifest.write_text(yaml.safe_dump(doc))
        result = main(["--template", str(manifest), str(xml), "helper"])
        if entry == 0x1040:
            assert result == 0
        else:
            assert result == 1
            assert "disagrees with the split function entry" in capsys.readouterr().err


def test_split_fragment_overlapping_hook(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path, first=0x1004)
    assert main(["--plan", str(manifest), str(xml), str(source), "--codezipless"]) == 1
    assert "hook 'caller' at 0x1000 overlaps imported split function" in capsys.readouterr().err


def test_split_fragment_overlapping_compaction(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: tmp_path / "cache")
    manifest, xml, source = _raw(tmp_path)
    # A separate export covering the cold code looks removable on its own.
    tree = ET.parse(xml)
    fn = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="unused", ENTRY_POINT="1010")
    ET.SubElement(fn, "ADDRESS_RANGE", START="1010", END="1015")
    tree.write(xml)
    output = tmp_path / "out"
    args = [str(manifest), str(xml), str(source), "-o", str(output)]
    assert main(args) == 0
    message = capsys.readouterr().err
    assert "[-Woverlapping-functions]" in message and "'unused'" in message and "'app::helper'" in message
    assert output.read_bytes()[0x10:0x16] == (tmp_path / "a.bin").read_bytes()[0x10:0x16]
    assert main([*args, "-Wno-overlapping-functions"]) == 0
    assert "overlapping-functions" not in capsys.readouterr().err
    tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']").set("NAME", "lib::helper")
    tree.write(xml)
    assert main(args) == 0
    message = capsys.readouterr().err
    assert "'lib::helper'" in message and "'app::helper'" not in message


@pytest.mark.parametrize("entry", [0x1040, 0x1041])
def test_cached_compaction_respects_changed_split_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: int) -> None:
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: tmp_path / "cache")
    # Leave a one-byte gap after an invalid fragment to rule out direct fallthrough.
    first = 0x100f if entry == 0x1040 else 0x100e
    manifest, xml, source = _raw(tmp_path, entry=entry, first=first, first_end=first)
    source.write_text("int @caller(void) { return 1; }")
    tree = ET.parse(xml)
    fn = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="unused", ENTRY_POINT="1010")
    ET.SubElement(fn, "ADDRESS_RANGE", START="1010", END="1015")
    tree.write(xml)
    output = tmp_path / "out"
    args = [str(manifest), str(xml), str(source), "-o", str(output)]
    original = (tmp_path / "a.bin").read_bytes()[0x10:0x16]
    assert main(args) == 0
    assert output.read_bytes()[0x10:0x16] != original
    assert list((tmp_path / "cache").glob("*.json"))

    # Only the unimported fragment changes, now overlapping by one byte.
    tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']/ADDRESS_RANGE").set("END", "1010")
    tree.write(xml)
    assert main(args) == 0
    assert output.read_bytes()[0x10:0x16] == original


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("entry", [0x1040, 0x1041])
def test_split_fragment_at_replacement_entry(tmp_path: Path, capsys, overlap: bool, entry: int) -> None:
    # Only the entry jump overlaps. The rest of the replacement is disjoint.
    first, last = (0x1000, 0x1004) if overlap else (0x1010, 0x1015)
    manifest, xml, source = _raw(tmp_path, entry=entry, first=first, first_end=last)
    source.write_text("int @caller(void) { return 1; }")
    assert main(["--plan", str(manifest), str(xml), str(source)]) == 0
    replacements = json.loads(capsys.readouterr().out)["replacements"]
    assert replacements == ({} if overlap else {"caller": {"address": 0x1005, "size": 11}})


def test_split_entry_unbacked(tmp_path: Path, capsys) -> None:
    manifest, xml, _ = _raw(tmp_path)
    doc = yaml.safe_load(manifest.read_text())
    del doc["regions"][1]["file_offset"]
    manifest.write_text(yaml.safe_dump(doc))
    _check_without_decoder(manifest, xml, "file-backed executable")
    assert main(["--template", str(manifest), str(xml), "helper"]) == 1
    assert "file-backed executable" in capsys.readouterr().err


def test_split_manifest_alias(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path, end=0x1043)
    doc = yaml.safe_load(manifest.read_text())
    doc["symbols"] = {"alternate": {"address": 0x1040, "declaration": "extern int alternate(void);"}}
    manifest.write_text(yaml.safe_dump(doc))
    source.write_text(source.read_text().replace("helper", "alternate"))
    for mode, argument in (("--template", "alternate"), ("--plan", str(source))):
        assert main([mode, str(manifest), str(xml), argument]) == 1
        assert "first instruction extends past" in capsys.readouterr().err


def test_split_fragment_fallthrough(tmp_path: Path) -> None:
    manifest, xml, source = _raw(tmp_path, end=0x1044)
    tree = ET.parse(xml)
    fn = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="continuation", ENTRY_POINT="1045")
    ET.SubElement(fn, "ADDRESS_RANGE", START="1045", END="1045")
    tree.write(xml)
    output = tmp_path / "out"
    assert main([str(manifest), str(xml), str(source), "-o", str(output)]) == 0
    assert output.read_bytes()[0x45] == 0xc3


def test_split_fallthrough_end(tmp_path: Path) -> None:
    manifest, xml, _ = _raw(tmp_path, end=0x1044)
    raw = read_raw_input(manifest, xml)
    split, = raw.parsed.split_functions
    with pytest.raises(FunctionExtentError, match="falls through") as exc:
        Uplifter(raw.parsed.isa, raw.binary).uplift_function(
            split.function, require_terminator=True, body_ranges=split.ranges,
        )
    assert exc.value.covered_end == 0x1045


def test_earlier_fragment_flow(tmp_path: Path) -> None:
    manifest, xml, _ = _raw(tmp_path)
    path = tmp_path / "a.bin"
    data = bytearray(path.read_bytes())
    data[0x40:0x46] = bytes.fromhex("eb ce 90 90 90 c3")  # jmp 0x1010
    path.write_bytes(data)
    raw = read_raw_input(manifest, xml)
    split, = raw.parsed.split_functions
    uplifter = Uplifter(raw.parsed.isa, raw.binary)
    uplifter.uplift_function(split.function, body_ranges=split.ranges)
    first = split.function.basic_blocks[0].instructions[0]
    assert first.address == 0x1010 and first.flows_from == [Address.absolute(0x1040)]
    assert not any(ref.to == Address.absolute(0x1010) for ref in split.function.outgoing_references)
    with pytest.raises(FunctionExtentError, match="missing entry") as exc:
        uplifter.uplift_function(replace(split.function, start_address=0x103f), body_ranges=split.ranges)
    assert exc.value.covered_end == 0x1046


@pytest.mark.parametrize(("case", "error"), [
    ("middle", None),
    ("normal", "Use @@helper"),
    ("inside", "start of a body range"),
    ("missing", "start of a body range"),
    ("overlap", "ranges overlap"),
    ("short", "entry range"),
    ("reference", "Only 2 usable bytes"),
    ("label", "symbol inside its entry window"),
    ("gap-reference", "into its entry window"),
    ("hidden-reference", "into its entry window"),
    ("gap-fallthrough", "falls through to the entry"),
    ("gap-cross", "overlaps an instruction"),
    ("gap-interior", "non-instruction boundary"),
    ("gap-decode", "cannot verify gap"),
    ("forward-gap", "falls through to the entry"),
    ("gap-caller", None),
    ("unknown-caller", "into its entry window"),
    ("interior-call", "into its entry window"),
    ("gap-jump", "into its entry window"),
    ("pad", "within its entry range"),
    ("back-edge", "control flow into its entry window"),
    ("adjacent", "falls through to the entry"),
    ("bad-target", "not an instruction boundary"),
    ("nonexec", "outside file-backed executable"),
    ("other-hook", "overlaps split hook"),
])
def test_later_entry_window(tmp_path: Path, capsys, case: str, error: str | None) -> None:
    entry = {"inside": 0x1041, "missing": 0x103f}.get(case, 0x1040)
    manifest, xml, source = _raw(
        tmp_path, entry=entry, first_end=0x1040 if case == "overlap" else 0x1015,
        end=0x1043 if case == "short" else 0x1045, first=0x1004 if case == "other-hook" else 0x1010,
    )
    tree = ET.parse(xml)
    helper = tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']")
    ET.SubElement(helper, "ADDRESS_RANGE", START="1060", END="1065")
    if case == "adjacent":
        ET.SubElement(helper, "ADDRESS_RANGE", START="103c", END="103f")
    if case in ("gap-caller", "gap-jump", "interior-call"):
        caller = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="between", ENTRY_POINT="1020")
        ET.SubElement(caller, "ADDRESS_RANGE", START="1020", END="1025")
    if case == "hidden-reference":
        other = ET.SubElement(tree.find("FUNCTIONS"), "FUNCTION", NAME="between", ENTRY_POINT="1016")
        ET.SubElement(other, "ADDRESS_RANGE", START="1016", END="101b")
    if case == "label":
        ET.SubElement(ET.SubElement(tree.getroot(), "SYMBOL_TABLE"), "SYMBOL", NAME="inner", ADDRESS="1042")
    tree.write(xml)
    data = bytearray((tmp_path / "a.bin").read_bytes())
    if case in ("back-edge", "reference"):
        data[0x10:0x12] = bytes([0xeb, 0x2e if case == "back-edge" else 0x30])
        data[0x40:0x45] = b"\x90" * 5
    if case == "bad-target":
        data[0x10:0x15] = bytes.fromhex("b8 09 00 00 00")
        data[0x40:0x46] = bytes.fromhex("90 90 90 90 eb cb")  # jmp 0x1011
    if case == "gap-reference":
        data[0x15:0x18] = bytes.fromhex("90 eb 28")  # live fallthrough into a jump to the entry
    if case == "hidden-reference":
        # The gap path executes a jump inside a different export's MOV immediate.
        data[0x14:0x1c] = bytes.fromhex("eb 01 b8 90 eb 26 90 c3")
    if case == "gap-fallthrough":
        data[0x14:0x16] = bytes.fromhex("eb 29")  # jmp 0x103f, then NOP into entry
    if case == "gap-cross":
        data[0x14:0x16] = bytes.fromhex("eb 29")
        data[0x3f] = 0xb8
    if case == "gap-interior":
        data[0x10:0x18] = bytes.fromhex("b8 09 00 00 00 90 eb f9")  # gap jumps into MOV
    if case == "gap-decode":
        data[0x15] = 0x90
        data[0x16:0x26] = bytes([0x66]) * 16
    if case == "forward-gap":
        data[0x45:0x48] = bytes.fromhex("90 eb f7")  # forward fallthrough, jmp back to 0x103f
    if case in ("gap-caller", "gap-jump", "interior-call", "unknown-caller"):
        # An unannotated cold call may return into a gap containing another function.
        data[0x10:0x16] = bytes.fromhex("90 e8 ea ff ff ff")
        data[0x16] = 0xc3
        data[0x20:0x26] = bytes.fromhex("e8 1b 00 00 00 c3")
        if case == "gap-jump":
            data[0x20] = 0xe9
        if case == "interior-call":
            data[0x21] += 1
    if case == "pad":
        data[0x40:0x46] = bytes.fromhex("f3 0f 1e fa 90 c3")
    if case == "nonexec":
        doc = yaml.safe_load(manifest.read_text())
        doc["regions"][0]["permissions"] = "r"
        manifest.write_text(yaml.safe_dump(doc))
    data[0x65] = 0xc3
    (tmp_path / "a.bin").write_bytes(data)
    marker = "@" if case == "normal" else "@@"
    other = "int @caller(void) { return 2; }" if case == "other-hook" else ""
    source.write_text(f"int {marker}helper(void) {{ return helper() + 1; }}" + other)
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    out.write_bytes(b"old")
    receipt.write_bytes(b"old")
    args = [str(manifest), str(xml), str(source), "--codezipless", "-o", str(out), "-r", str(receipt)]
    for options in (["--plan"], []):
        assert main(options + args) == int(error is not None)
        result = capsys.readouterr()
        if error:
            assert error in result.err
        if options or error:
            assert out.read_bytes() == receipt.read_bytes() == b"old"
    if not error:
        assert out.read_bytes()[0x40] == 0xe9
        assert out.read_bytes()[0x10:0x40] == data[0x10:0x40]
        assert out.read_bytes()[0x45:0x66] == data[0x45:0x66]


@pytest.mark.parametrize("codezipless", [True, False])
@pytest.mark.parametrize(("address", "ending", "accept"), [
    (0x1015, "ret", False), (0x1016, "ret", True), (0x1045, "ret", False),
    (0x1016, "fallthrough", False), (0x1016, "jump", False), (0x1016, "indirect", False),
    (0x1016, "call-next", False),
])
def test_later_entry_free_space(tmp_path: Path, capsys, codezipless: bool, address: int, ending: str, accept: bool) -> None:
    manifest, xml, source = _raw(tmp_path)
    source.write_text("int @@helper(void) { return helper() + 1; }")
    data = bytearray((tmp_path / "a.bin").read_bytes())
    if ending == "call-next":
        data[0x11:0x16] = bytes.fromhex("e8 00 00 00 00")
    else:
        data[0x14:0x16] = bytes.fromhex({
            "ret": "90 c3", "fallthrough": "90 90", "jump": "eb 00", "indirect": "ff e0",
        }[ending])
    data[0x16] = 0xc3
    (tmp_path / "a.bin").write_bytes(data)
    doc = yaml.safe_load(manifest.read_text())
    doc["freed"].append(dict(address=address, length=1, permissions="rx"))
    manifest.write_text(yaml.safe_dump(doc))
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    out.write_bytes(b"old")
    receipt.write_bytes(b"old")
    args = [str(manifest), str(xml), str(source), "-o", str(out), "-r", str(receipt)]
    if codezipless:
        args.append("--codezipless")
    assert main(args) == (0 if accept else 1)
    if accept:
        assert out.read_bytes()[0x10:0x16] == data[0x10:0x16]
    else:
        assert "overlaps protected function 'app::helper'" in capsys.readouterr().err
        assert out.read_bytes() == receipt.read_bytes() == b"old"


def test_later_entry_alignment(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path, entry=0x1041)
    tree = ET.parse(xml)
    tree.find("PROCESSOR").set("LANGUAGE_PROVIDER", "AARCH64:LE:64:v8A")
    helper = tree.find("FUNCTIONS/FUNCTION[@NAME='app::helper']")
    helper.findall("ADDRESS_RANGE")[1].set("START", "1041")
    tree.write(xml)
    source.write_text("int @@helper(void) { return 1; }")
    assert main(["--plan", str(manifest), str(xml), str(source), "--codezipless", "--cc", shlex.join(aarch64_compiler())]) == 1
    assert "requires 4-byte alignment" in capsys.readouterr().err


def test_later_entry_thumb_gap(tmp_path: Path, capsys) -> None:
    manifest, xml, source = _raw(tmp_path, first=0x103a, first_end=0x103b, end=0x1047)
    tree = ET.parse(xml)
    tree.find("PROCESSOR").set("LANGUAGE_PROVIDER", "ARM:LE:32:Cortex:default")
    tree.write(xml)
    source.write_text("int @@helper(void) { return 1; }")
    data = bytearray((tmp_path / "a.bin").read_bytes())
    # BNE reaches the earlier fragment. IT EQ can skip the return in the gap.
    data[0x3a:0x48] = bytes.fromhex("00 bf 08 bf 70 47 00 bf 00 bf f9 d1 70 47")
    (tmp_path / "a.bin").write_bytes(data)
    assert main(["--plan", str(manifest), str(xml), str(source), "--codezipless"]) == 1
    assert "Thumb IT block in a gap" in capsys.readouterr().err
