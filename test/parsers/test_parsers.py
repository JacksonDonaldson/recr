"""Parser tests for the supported reverse-engineering exports."""

from __future__ import annotations

from pathlib import Path

import pytest

from input_parser import ParseError, parse_re_file
from parsers import ghidra_xml, yaml

FIXTURES = Path(__file__).parents[1] / "fixtures"

EXPECTED_USER_FUNCTIONS = {
    "add",
    "subtract",
    "multiply",
    "divide_safe",
    "modulo_safe",
    "min_int",
    "max_int",
    "clamp",
    "abs_int",
    "sign",
    "square",
    "cube",
    "sum_to",
    "factorial",
    "gcd",
    "lcm",
    "is_even",
    "is_odd",
    "popcount",
    "reverse_bits",
    "rotate_left",
    "rotate_right",
    "checksum",
    "count_bytes",
    "find_byte",
    "reverse_array",
    "sum_array",
    "max_array",
    "bubble_sort",
    "binary_search",
    "main",
    "switch_dispatch",
    "unreferenced_function",
    "mix_a",
    "mix_b",
    "mix_c",
    "mix_total",
}


def test_sample_yaml_parses() -> None:
    path = str(FIXTURES / "sample.yaml")
    assert yaml.is_supported(path)
    result = parse_re_file(path)
    assert result.isa == "x86_64"
    assert [(f.name, f.start_address, f.file_offset, f.length) for f in result.functions] == [
        ("_start", 0x401000, 0x1000, 0x20),
        ("main", 0x401020, 0x1020, 0x40),
        ("helper", 0x401060, 0x1060, 0x10),
    ]
    assert result.warnings == []


def test_equivalent_yaml_and_ghidra_exports_parse_identically() -> None:
    yaml_export = parse_re_file(str(FIXTURES / "sample_ghidra.yaml"))
    xml_export = parse_re_file(str(FIXTURES / "sample_ghidra.xml"))
    assert yaml_export.isa == xml_export.isa
    assert yaml_export.functions == xml_export.functions


def test_yaml_accepts_yml_extension_and_empty_function_mapping(tmp_path: Path) -> None:
    path = tmp_path / "empty.YML"
    path.write_text("isa: riscv64\nfunctions: {}\n", encoding="utf-8")
    assert yaml.is_supported(str(path))
    assert parse_re_file(str(path)).functions == []


@pytest.mark.parametrize(
    "text,reason",
    [
        ("functions: [", "invalid YAML export"),
        ("!!map []", "expected a mapping node"),
        ("!!python/object/apply:builtins.str [hello]", "could not determine a constructor"),
        ("[]", "document must be a mapping"),
        ("isa: true\nfunctions: {}", "'isa' must be a nonempty string"),
        ("functions: {}", "'isa' must be a nonempty string"),
        ("isa: x86_64\nfunctions: []", "'functions' must be a mapping"),
        ("isa: x86_64\nfunctions: {42: {}}", "function names must be nonempty strings"),
        ("isa: x86_64\nfunctions: {main: []}", "function 'main' must be a mapping"),
        ("isa: x86_64\nfunctions: {main: {}, main: {}}", "duplicate mapping key 'main'"),
    ],
)
def test_invalid_yaml_exports_are_rejected(tmp_path: Path, text: str, reason: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")
    assert not yaml.is_supported(str(path))
    with pytest.raises(ParseError, match=reason):
        parse_re_file(str(path))


@pytest.mark.parametrize(
    "record,field",
    [
        ("start_address: -1, file_offset: 0, length: 1", "start_address"),
        ("start_address: 0x10000000000000000, file_offset: 0, length: 1", "start_address"),
        ("start_address: 1, file_offset: 0, length: 0", "length"),
        ("start_address: 1, file_offset: 0, length: true", "length"),
        ("start_address: 1, file_offset: 0, length: '0x1'", "length"),
        ("start_address: 1, file_offset: -2, length: 1", "file_offset"),
        ("start_address: 1, length: 1", "file_offset"),
    ],
)
def test_invalid_yaml_function_numbers_are_rejected(tmp_path: Path, record: str, field: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(f"isa: x86_64\nfunctions:\n  main: {{{record}}}\n", encoding="utf-8")
    with pytest.raises(ParseError, match=f"function 'main' field '{field}'"):
        parse_re_file(str(path))


def test_yaml_rejects_a_function_extending_past_address_space(tmp_path: Path) -> None:
    path = tmp_path / "overflow.yaml"
    path.write_text(
        "isa: riscv64\nfunctions:\n"
        "  example: {start_address: 0xffffffffffffffff, file_offset: -1, length: 2}\n",
        encoding="utf-8",
    )
    with pytest.raises(ParseError, match="extends past the 64-bit address space"):
        parse_re_file(str(path))


def test_sample_ghidra_xml_parses() -> None:
    result = parse_re_file(str(FIXTURES / "sample_ghidra.xml"))

    assert result.isa == "x86_64"
    names = {function.name for function in result.functions}
    assert EXPECTED_USER_FUNCTIONS <= names

    # Ghidra's artificial EXTERNAL block is not part of the binary image.
    assert not any(
        0x405000 <= function.start_address < 0x405020
        for function in result.functions
    )
    assert len(result.functions) == 45


def test_ghidra_function_metadata() -> None:
    result = parse_re_file(str(FIXTURES / "sample_ghidra.xml"))
    functions = {function.name: function for function in result.functions}

    add = functions["add"]
    assert add.start_address == 0x401156
    assert add.length == 0x18
    assert add.file_offset == ghidra_xml.UNKNOWN_FILE_OFFSET

    main = functions["main"]
    assert main.start_address == 0x40182B
    assert main.length == 0x30C

    binary_search = functions["binary_search"]
    assert binary_search.start_address == 0x401790
    assert binary_search.length == 0x9B

    switch_dispatch = functions["switch_dispatch"]
    assert switch_dispatch.start_address == 0x401B37
    assert switch_dispatch.length == 0x57

    unreferenced = functions["unreferenced_function"]
    assert unreferenced.start_address == 0x401B8E
    assert unreferenced.length == 0x34

    mix_a = functions["mix_a"]
    assert mix_a.start_address == 0x401BC2
    assert mix_a.length == 0x25

    mix_b = functions["mix_b"]
    assert mix_b.start_address == 0x401BE7
    assert mix_b.length == 0x25

    mix_c = functions["mix_c"]
    assert mix_c.start_address == 0x401C0C
    assert mix_c.length == 0x25

    mix_total = functions["mix_total"]
    assert mix_total.start_address == 0x401C31
    assert mix_total.length == 0x3A

    # This is a real PLT stub in .plt.sec, not part of the artificial external
    # block, so it must be retained despite its Ghidra-assigned name.
    printf_thunk = functions["<EXTERNAL>::printf"]
    assert printf_thunk.start_address == 0x401060
    assert printf_thunk.length == 0xA

    # The Ghidra XML export has no original file offsets; every function uses
    # the documented sentinel instead.
    assert all(
        function.file_offset == ghidra_xml.UNKNOWN_FILE_OFFSET
        for function in result.functions
    )


def test_ghidra_parser_reports_skipped_entries() -> None:
    result = parse_re_file(str(FIXTURES / "sample_ghidra.xml"))
    warnings = "\n".join(warning.message for warning in result.warnings)

    assert [(s.function.name, s.function.length, s.ranges) for s in result.split_functions] == [
        ("deregister_tm_clones", 31, ((0x4010B0, 0x4010CE), (0x4010D0, 0x4010D1))),
        ("__do_global_dtors_aux", 32, ((0x401120, 0x40113F), (0x401140, 0x401141))),
    ]
    assert "skipping function" in warnings
    assert "artificial memory block" in warnings
    assert "deregister_tm_clones" in warnings
    assert "non-contiguous address ranges are not supported" in warnings


@pytest.mark.parametrize("entry", [0xfff, 0x1001, 0x1006, 0x1011, 0x1020])
@pytest.mark.parametrize("split", [False, True])
def test_skip_mismatched_ghidra_entry(tmp_path: Path, entry: int, split: bool) -> None:
    path = tmp_path / "entry.xml"
    extra = '<ADDRESS_RANGE START="1010" END="1015"/>' if split else ""
    path.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      <FUNCTIONS>
        <FUNCTION NAME="bad" ENTRY_POINT="{entry:x}">
          <ADDRESS_RANGE START="1000" END="1005"/>{extra}
        </FUNCTION>
        <FUNCTION NAME="good" ENTRY_POINT="1010">
          <ADDRESS_RANGE START="1010" END="1015"/>
          <ADDRESS_RANGE START="1000" END="1005"/>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    skipped = {}
    result, root = ghidra_xml.parse_with_program(str(path), skipped_functions=skipped)
    assert not result.functions
    good, = result.split_functions
    assert (good.function.name, good.function.start_address, good.function.length) == ("good", 0x1010, 12)
    assert good.ranges == ((0x1000, 0x1006), (0x1010, 0x1016))
    bad = skipped[root.find("FUNCTIONS/FUNCTION")]
    assert bad in result.warnings and bad.option == "ghidra-entry-point-mismatch"
    assert "bad" in bad.message and f"{entry:#x}" in bad.message


@pytest.mark.parametrize("name", [
    "main_app::switchD_ram:b01b81e0::caseD_0",
    "main_app::caseD_0",
    "caseD_0",
    "switchD_unk_type_65::c00101c4a::default",
])
def test_ghidra_preserves_all_ranges_of_a_switch_case(tmp_path: Path, name: str) -> None:
    path = tmp_path / "switch.xml"
    path.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="RISCV:LE:64:default:gcc" />
      <FUNCTIONS>
        <FUNCTION NAME="{name}" ENTRY_POINT="ram:b01b7fd2">
          <ADDRESS_RANGE START="ram:b01b7fd0" END="ram:b01b7fdd" />
          <ADDRESS_RANGE START="ram:b01b8072" END="ram:b01b8083" />
        </FUNCTION>
        <FUNCTION NAME="main_app::default" ENTRY_POINT="ram:b01b90f0">
          <ADDRESS_RANGE START="ram:b01b90f0" END="ram:b01b90f1" />
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")

    result = parse_re_file(str(path))

    assert [(f.name, f.start_address, f.length) for f in result.functions] == [("main_app::default", 0xB01B90F0, 2)]
    assert result.warnings == []
    assert result.switch_case_ranges == [(0xB01B7FD0, 0xB01B7FDE), (0xB01B8072, 0xB01B8084)]


@pytest.mark.parametrize("body", ['<ADDRESS_RANGE START="1000" END="100f"/>', ""])
def test_ghidra_skips_artificial_switch_cases(tmp_path: Path, body: str) -> None:
    path = tmp_path / "switch.xml"
    path.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      <MEMORY_MAP>
        <MEMORY_SECTION NAME="EXTERNAL" START_ADDR="ram:1000" LENGTH="0x100" ARTIFICIAL="y"/>
      </MEMORY_MAP>
      <FUNCTIONS>
        <FUNCTION NAME="caseD_0" ENTRY_POINT="ram:1000">{body}</FUNCTION>
        <FUNCTION NAME="&lt;EXTERNAL&gt;::switchD_1100::default" ENTRY_POINT="1100">
          <ADDRESS_RANGE START="1100" END="1103"/>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    skipped = {}
    result, root = ghidra_xml.parse_with_program(str(path), skipped_functions=skipped)
    artificial, real = root.findall("FUNCTIONS/FUNCTION")
    assert not result.functions and not result.split_functions
    assert result.switch_case_ranges == [(0x1100, 0x1104)]
    assert result.warnings == [skipped[artificial]]
    assert skipped[artificial].option == "ghidra-external-function"
    assert skipped[real].option == "ghidra-switch-label"


@pytest.mark.parametrize("memory_map", [
    "",
    '<MEMORY_MAP><MEMORY_SECTION NAME="EXTERNAL" START_ADDR="2000" ARTIFICIAL="y"/></MEMORY_MAP>',
])
def test_ghidra_skips_external_switch_label_without_artificial_ranges(tmp_path: Path, memory_map: str) -> None:
    path = tmp_path / "switch.xml"
    path.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      {memory_map}
      <FUNCTIONS>
        <FUNCTION NAME="&lt;EXTERNAL&gt;::caseD_0" ENTRY_POINT="1000"/>
      </FUNCTIONS>
    </PROGRAM>""")
    result = parse_re_file(str(path))
    assert not result.switch_case_ranges
    assert [w.option for w in result.warnings] == ["ghidra-external-function"]


@pytest.mark.parametrize("entry", ["", 'ENTRY_POINT="invalid"', 'ENTRY_POINT="1010"'])
def test_ghidra_rejects_unverified_switch_entry(tmp_path: Path, entry: str) -> None:
    path = tmp_path / "switch.xml"
    path.write_text(f"""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>
      <FUNCTIONS>
        <FUNCTION NAME="caseD_0" {entry}><ADDRESS_RANGE START="1000" END="100f"/></FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    with pytest.raises(ParseError, match="cannot preserve Ghidra switch case 'caseD_0'"):
        parse_re_file(str(path))


def test_ghidra_rejects_a_switch_case_without_extent_metadata(tmp_path: Path) -> None:
    path = tmp_path / "switch.xml"
    path.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="RISCV:LE:64:default:gcc" />
      <FUNCTIONS>
        <FUNCTION NAME="switchD_ram:b01b81e0::caseD_0" ENTRY_POINT="ram:b01b7fd2" />
      </FUNCTIONS>
    </PROGRAM>""")

    with pytest.raises(ParseError, match=r"cannot preserve Ghidra switch case .*no ADDRESS_RANGE"):
        parse_re_file(str(path))


def test_ghidra_is_supported() -> None:
    assert ghidra_xml.is_supported(str(FIXTURES / "sample_ghidra.xml"))
    assert not ghidra_xml.is_supported(str(FIXTURES / "sample.yaml"))


@pytest.mark.parametrize("encoding", ["nonesuch", "shift_jis"])
def test_unsupported_xml_encoding(tmp_path: Path, encoding: str) -> None:
    path = tmp_path / "encoding.xml"
    path.write_bytes((
        f'<?xml version="1.0" encoding="{encoding}"?>'
        '<PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/></PROGRAM>'
    ).encode("ascii"))
    assert not ghidra_xml.is_supported(str(path))
    with pytest.raises(ParseError, match="failed to parse Ghidra XML") as exc:
        parse_re_file(str(path))
    assert str(path) in str(exc.value)


def test_parse_re_file_rejects_non_ghidra_xml(tmp_path: Path) -> None:
    path = tmp_path / "not_ghidra.xml"
    path.write_text("<root />", encoding="utf-8")

    with pytest.raises(ParseError, match="not a Ghidra XML export"):
        parse_re_file(str(path))


def test_parse_re_file_reports_the_location_of_malformed_ghidra_xml(tmp_path: Path) -> None:
    path = tmp_path / "malformed.xml"
    path.write_text("<PROGRAM>\n  <FUNCTIONS>\n</PROGRAM>\n", encoding="utf-8")

    with pytest.raises(ParseError, match="mismatched tag.*line 3, column") as exc:
        parse_re_file(str(path))
    assert str(path) in str(exc.value)


def test_parse_re_file_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="does not exist"):
        parse_re_file(str(tmp_path / "missing.xml"))


def _processor_export(tmp_path: Path, provider: str, name: str) -> Path:
    path = tmp_path / "processor.xml"
    path.write_text(
        "<?xml version=\"1.0\"?>\n"
        "<PROGRAM NAME=\"processor\">\n"
        f"  <PROCESSOR NAME=\"{name}\" LANGUAGE_PROVIDER=\"{provider}\" "
        "ENDIAN=\"little\" />\n"
        "  <FUNCTIONS />\n"
        "</PROGRAM>\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(("language", "isa"), [
    ("x86:LE:32:default:gcc", "x86"),
    ("x86:LE:64:default:gcc", "x86_64"),
])
def test_ghidra_detects_x86_mode(tmp_path: Path, language: str, isa: str) -> None:
    path = _processor_export(tmp_path, language, "x86")
    assert ghidra_xml.is_supported(str(path))
    assert parse_re_file(str(path)).isa == isa


@pytest.mark.parametrize("language", [
    "x86:LE:16:Real Mode", "x86:LE:16:Protected Mode",
    "x86:LE:32:System Management Mode", "x86:LE:64:compat32", "x86:BE:32:default",
])
def test_ghidra_rejects_unsupported_x86_mode(tmp_path: Path, language: str) -> None:
    path = _processor_export(tmp_path, language, "x86")
    with pytest.raises(ParseError, match="unsupported Ghidra processor"):
        parse_re_file(str(path))
    assert not ghidra_xml.is_supported(str(path))


def test_ghidra_checks_legacy_x86_address_model(tmp_path: Path) -> None:
    path = tmp_path / "processor.xml"
    template = '<PROGRAM><PROCESSOR NAME="x86" ADDRESS_MODEL="{}" ENDIAN="little"/></PROGRAM>'
    path.write_text(template.format("32-bit"))
    assert parse_re_file(str(path)).isa == "x86"

    path.write_text(template.format("16-bit"))
    with pytest.raises(ParseError, match="unsupported Ghidra x86 address model: '16-bit'"):
        parse_re_file(str(path))
    assert not ghidra_xml.is_supported(str(path))


def test_ghidra_detects_riscv64(tmp_path: Path) -> None:
    path = _processor_export(
        tmp_path, "RISCV:LE:64:default:gcc", "RISCV"
    )

    result = parse_re_file(str(path))

    assert result.isa == "riscv64"
    assert result.functions == []


def test_ghidra_detects_riscv32(tmp_path: Path) -> None:
    path = _processor_export(
        tmp_path, "RISCV:LE:32:default:gcc", "RISCV"
    )

    assert parse_re_file(str(path)).isa == "riscv32"


@pytest.mark.parametrize("language", ["RISCV:BE:64:default:gcc", "RISCV:LE:32:AndeStar_v5:gcc"])
def test_ghidra_rejects_unsupported_riscv_language(tmp_path: Path, language: str) -> None:
    path = _processor_export(tmp_path, language, "RISCV")
    with pytest.raises(ParseError, match="unsupported Ghidra processor"):
        parse_re_file(str(path))


def test_ghidra_accepts_address_space_qualified_addresses(
    tmp_path: Path,
) -> None:
    # Ghidra 12.2 exports RISC-V addresses as ``ram:offset``.
    path = tmp_path / "riscv.xml"
    path.write_text(
        "<?xml version=\"1.0\"?>\n"
        "<PROGRAM NAME=\"riscv\">\n"
        "  <PROCESSOR NAME=\"RISCV\" "
        "LANGUAGE_PROVIDER=\"RISCV:LE:64:default:gcc\" ENDIAN=\"little\" />\n"
        "  <MEMORY_MAP>\n"
        "    <MEMORY_SECTION NAME=\".text\" START_ADDR=\"ram:00001000\" "
        "LENGTH=\"0x20\" PERMISSIONS=\"rx\" />\n"
        "  </MEMORY_MAP>\n"
        "  <FUNCTIONS>\n"
        "    <FUNCTION ENTRY_POINT=\"ram:00001000\" NAME=\"main\">\n"
        "      <ADDRESS_RANGE START=\"ram:00001000\" "
        "END=\"ram:0000100b\" />\n"
        "    </FUNCTION>\n"
        "  </FUNCTIONS>\n"
        "</PROGRAM>\n",
        encoding="utf-8",
    )

    result = parse_re_file(str(path))

    assert result.isa == "riscv64"
    assert result.warnings == []
    assert len(result.functions) == 1
    assert result.functions[0].name == "main"
    assert result.functions[0].start_address == 0x1000
    assert result.functions[0].length == 0xC


def test_artificial_switch_label_cannot_supply_thumb_entry_marker(tmp_path: Path) -> None:
    path = tmp_path / "thumb.xml"
    path.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="ARM:LE:32:Cortex:default"/>
      <MEMORY_MAP>
        <MEMORY_SECTION NAME="EXTERNAL" START_ADDR="1001" LENGTH="1" ARTIFICIAL="y"/>
      </MEMORY_MAP>
      <FUNCTIONS>
        <FUNCTION NAME="f" ENTRY_POINT="1000">
          <ADDRESS_RANGE START="1000" END="1000"/>
          <ADDRESS_RANGE START="1002" END="1003"/>
        </FUNCTION>
        <FUNCTION NAME="caseD_0" ENTRY_POINT="1001"><ADDRESS_RANGE START="1001" END="1001"/></FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    result = parse_re_file(str(path))
    split, = result.split_functions
    assert not split.thumb_entry_marker
    assert split.hook_ranges == ((0x1000, 0x1001), (0x1002, 0x1004))
    assert result.warnings[-1].option == "ghidra-external-function"


def test_skipped_even_entry_does_not_hide_thumb_record(tmp_path: Path) -> None:
    path = tmp_path / "thumb.xml"
    path.write_text("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="ARM:LE:32:Cortex:default"/>
      <FUNCTIONS>
        <FUNCTION NAME="f" ENTRY_POINT="1000"><ADDRESS_RANGE START="1002" END="1005"/></FUNCTION>
        <FUNCTION NAME="f" ENTRY_POINT="1001"><ADDRESS_RANGE START="1001" END="1001"/></FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    result = parse_re_file(str(path))
    valid, = result.functions
    assert valid.start_address == 0x1001


def test_cortex_export_skips_only_single_byte_duplicates_of_even_thumb_entries(tmp_path: Path) -> None:
    path = tmp_path / "thumb.xml"
    path.write_text("""
<PROGRAM>
    <PROCESSOR LANGUAGE_PROVIDER="ARM:LE:32:Cortex:default"/>
    <FUNCTIONS>
        <FUNCTION NAME="memcpy" ENTRY_POINT="ram:08045f64">
            <ADDRESS_RANGE START="08045f64" END="08045f67"/>
            <ADDRESS_RANGE START="08045f70" END="08045f75"/>
        </FUNCTION>
        <FUNCTION NAME="memcpy" ENTRY_POINT="08045f65">
            <ADDRESS_RANGE START="08045f65" END="08045f65"/>
        </FUNCTION>
        <FUNCTION NAME="unrelated" ENTRY_POINT="08045f69">
            <ADDRESS_RANGE START="08045f69" END="08045f69"/>
        </FUNCTION>
        <FUNCTION NAME="other_alias" ENTRY_POINT="08046001">
            <ADDRESS_RANGE START="08046001" END="08046004"/>
        </FUNCTION>
        <FUNCTION NAME="other_alias" ENTRY_POINT="08046000">
            <ADDRESS_RANGE START="08046000" END="08046007"/>
        </FUNCTION>
    </FUNCTIONS>
</PROGRAM>
""")
    result = ghidra_xml.parse(str(path))
    assert result.isa == "cortex_m3"
    assert [f.start_address for f in result.functions] == [0x08045F69, 0x08046001, 0x08046000]
    assert result.warnings == [
        ("skipping function memcpy: 2 non-contiguous address ranges are not supported", "ghidra-noncontiguous-function"),
        ("skipping Thumb-tagged duplicate 'memcpy' at 08045f65", "ghidra-thumb-duplicate"),
    ]
