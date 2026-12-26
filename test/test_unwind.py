"""ELF unwind metadata, reference recovery and hook safety."""

from __future__ import annotations

import shlex

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.elf import reference_ranges
from binary.unwind import UnwindInfo, read_unwind_info
import codezip
from isa import create_isa
from recr import main
from test.mips_toolchain import TARGETS, compiler, run
from test.test_recr_mips import _firmware


def _unwind_firmware(tmp_path, name):
    # Link as ordinary data so the linker cannot rewrite the absolute
    # DW_EH_PE_sdata4/sdata8 fields or coalesce the records under test.
    wide = "64" in name
    ptr = ".8byte" if wide else ".4byte"
    data = f"""
.section .test_cfi,"a",@progbits
.p2align 3
    .4byte 16, 0
    .byte 1, 'z', 'R', 0, 1, 0x7c, 31, 1, {12 if wide else 11}, 0, 0, 0
    .4byte {24 if wide else 16}, 24
    {ptr} spare, 520
    .4byte 0, 0, 0
.section .rodata,"a",@progbits
.p2align 3
.global cell
cell:
    .8byte 0
"""
    fixture = _firmware(tmp_path, name, data)
    _, elf, _, _, _, _ = fixture
    contents = elf.read_bytes()
    assert contents.count(b".test_cfi") == 1
    elf.write_bytes(contents.replace(b".test_cfi", b".eh_frame"))
    return fixture


@pytest.mark.parametrize("name", TARGETS)
def test_unwind_pc_is_not_a_call_target(name, tmp_path):
    _, elf, xml, _, records, _ = _unwind_firmware(tmp_path, name)
    image = Binary(elf)
    spare = records["spare"]["start_address"]
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(elf), str(xml), "-o", str(output), "-r", str(receipt)]
    assert codezip.main(args) == 0
    assert [r["address"] for r in yaml.safe_load(receipt.read_text())["freed"]] == [spare]
    assert run(name, output) == 19
    assert image.unwind_info.coverage == ((spare, spare + 520),)
    assert Binary(output).unwind_info == image.unwind_info

    isa = create_isa(name)
    image.write(image.symbol_address("cell"), spare.to_bytes(isa.pointer_size, isa.byteorder))
    elf.write_bytes(image.image_bytes())
    assert codezip.main(args) == 0
    assert not yaml.safe_load(receipt.read_text())["freed"]
    assert output.read_bytes() == elf.read_bytes()


def test_unwind_hook_preserves_real_entry_pointer(tmp_path, capsys):
    name, elf, xml, _, records, _ = _unwind_firmware(tmp_path, "mips32")
    source, output, receipt = (tmp_path / part for part in ("hook.re.c", "out", "receipt"))
    source.write_text("int @transform(int value) { return transform(value) + 7; }")
    args = [str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output), "-r", str(receipt)]
    image = Binary(elf)
    with elf.open("rb") as stream:
        frame = ELFFile(stream).get_section_by_name(".eh_frame")["sh_addr"]
    slot = records["transform"]["start_address"] + 4
    image.write(frame + 28, slot.to_bytes(4, "big") + (12).to_bytes(4, "big"))
    elf.write_bytes(image.image_bytes())
    assert main(args) == 0
    assert run(name, output) == 26
    saved = output.read_bytes(), receipt.read_bytes()
    image.write(image.symbol_address("cell"), slot.to_bytes(4, "big"))
    elf.write_bytes(image.image_bytes())
    assert main(args) == 1
    assert "possible pointer" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("fault", [
    "exec", "unallocated", "type", "mapping", "alias", "duplicate", "truncated", "terminator",
    "loads", "file-size", "bad-next", "bad-end", "oversized", "short", "unknown", "overflow",
    "cie-data", "fde-data", "personality",
])
def test_unwind_scan_falls_back(tmp_path, fault, capsys):
    _, elf, xml, _, records, _ = _unwind_firmware(tmp_path, "mips32")
    with elf.open("rb") as stream:
        obj = ELFFile(stream)
        section = obj.get_section_by_name(".eh_frame")
        frame = section["sh_offset"]
        header = obj["e_shoff"] + obj.get_section_index(".eh_frame") * obj["e_shentsize"]
        load = next(i for i, segment in enumerate(obj.iter_segments())
                    if segment["p_type"] == "PT_LOAD" and segment.section_in_segment(section))
        base = obj["e_phoff"] + load * obj["e_phentsize"]
        rodata = obj["e_shoff"] + obj.get_section_index(".rodata") * obj["e_shentsize"]
    data = bytearray(elf.read_bytes())
    spare = records["spare"]["start_address"]

    def put(offset, value):
        data[offset:offset + 4] = value.to_bytes(4, "big")

    if fault == "exec":
        put(header + 8, 6)  # SHF_ALLOC | SHF_EXECINSTR
    elif fault == "unallocated":
        put(header + 8, 0)
    elif fault == "type":
        put(header + 4, 7)  # SHT_NOTE
    elif fault == "mapping":
        put(header + 12, section["sh_addr"] - frame + 0x40)
    elif fault == "alias":
        put(rodata + 12, section["sh_addr"] + 28)
    elif fault == "duplicate":
        put(header - obj["e_shentsize"], section["sh_name"])
    elif fault == "loads":
        phdr = obj["e_phoff"]
        assert base != phdr
        data[phdr:phdr + 32] = data[base:base + 32]
    elif fault == "file-size":
        put(base + 16, frame + 47 - int.from_bytes(data[base + 4:base + 8], "big"))
    elif fault in ("bad-next", "bad-end"):
        # The augmentation extends beyond the FDE's declared length.
        put(frame + 20, 13)
        data[frame + 36] = 3 if fault == "bad-next" else 11
    elif fault == "truncated":
        put(header + 20, 39)
    elif fault == "terminator":
        # An otherwise valid FDE after the first terminator.
        data[frame + 24:frame + 44] = data[frame + 20:frame + 40]
        put(frame + 28, 28)
        put(frame + 20, 0)
    elif fault == "oversized":
        put(frame + 32, 521)  # One byte beyond file-backed executable memory.
    elif fault == "short":
        put(frame + 20, 13)
    elif fault == "unknown":
        data[frame + 16] = 0xff
    elif fault == "overflow":
        data[frame + 15:frame + 26] = bytes([0xff]) * 11
    elif fault == "cie-data":
        data[frame + 15] = 2
    elif fault == "fde-data":
        data[frame + 36] = 1
    else:
        # A zPR CIE with an absolute personality routine and no FDE.
        put(frame, 44)
        data[frame + 8:frame + 18] = b"\x01zPR\0\x01\x7c\x1f\x06\x03"
        put(frame + 18, spare)
        data[frame + 22:frame + 40] = b"\x0b" + bytes(17)
    elf.write_bytes(data)
    if fault == "loads":
        # The unwind reader must still fail closed when used on its own.
        # The CLI rejects overlapping segments before reaching that reader.
        with elf.open("rb") as stream:
            assert read_unwind_info(ELFFile(stream)) == UnwindInfo()
        output, receipt = tmp_path / "out", tmp_path / "receipt"
        output.write_bytes(b"prior output")
        receipt.write_bytes(b"prior receipt")
        assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 1
        assert "overlapping PT_LOAD virtual ranges" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == (b"prior output", b"prior receipt")
        return
    image = Binary(elf)
    if fault in ("personality", "unallocated"):
        assert image.unwind_info.coverage == ()
    elif fault not in ("cie-data", "fde-data"):
        assert image.unwind_info.coverage is None
    if fault in ("cie-data", "fde-data"):
        assert image.unwind_info.coverage == ((spare, spare + 520),)
    assert all(not lo <= section["sh_addr"] + 28 < hi for lo, hi in image.unwind_info.plain_records)
    if fault != "fde-data":
        assert not image.unwind_info.plain_records
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert not yaml.safe_load(receipt.read_text())["freed"]
    assert output.read_bytes() == elf.read_bytes()


@pytest.mark.parametrize("opcode", [0x0f, 0x10, 0x16])
@pytest.mark.parametrize("record", ["cie", "fde"])
def test_unwind_expression_references(tmp_path, record, opcode):
    _, elf, xml, _, records, _ = _unwind_firmware(tmp_path, "mips32")
    image = Binary(elf)
    with elf.open("rb") as stream:
        section = ELFFile(stream).get_section_by_name(".eh_frame")
        frame = section["sh_addr"]
    spare = records["spare"]["start_address"]
    assert image.unwind_info.plain_records == ((frame, frame + 48),)
    # DW_CFA_def_cfa_expression, DW_CFA_expression and DW_CFA_val_expression
    # all permit DW_OP_addr, including for the return-address register.
    expression = bytes([opcode] + ([] if opcode == 0x0f else [31]) + [5, 3]) + spare.to_bytes(4, "big")
    if record == "cie":
        image.write(frame, (44).to_bytes(4, "big"))
        image.write(frame + 17, expression.ljust(31, bytes(1)))
        expected = ()
    else:
        image.write(frame + 20, (24).to_bytes(4, "big"))
        image.write(frame + 28, records["transform"]["start_address"].to_bytes(4, "big"))
        image.write(frame + 32, (16).to_bytes(4, "big"))
        image.write(frame + 37, expression)
        expected = ((frame, frame + 20),)
    assert image.unwind_info.plain_records == expected
    elf.write_bytes(image.image_bytes())
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert not yaml.safe_load(receipt.read_text())["freed"]


def test_unwind_scan_boundaries(tmp_path):
    _, elf, _, _, _, _ = _unwind_firmware(tmp_path, "mips32")
    image = Binary(elf)
    (lo, hi), = image.unwind_info.plain_records
    assert list(reference_ranges(image, [(lo - 4, hi + 4)])) == [(lo - 4, lo), (hi, hi + 4)]
    assert list(reference_ranges(image, [(lo, hi), (lo + 4, hi - 4)])) == []
    assert list(reference_ranges(image, [(lo - 1, lo), (hi, hi + 1)])) == [(lo - 1, lo), (hi, hi + 1)]
