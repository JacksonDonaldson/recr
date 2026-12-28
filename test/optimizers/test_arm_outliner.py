"""Verify Thumb and A64 outline calls before fixed instructions."""

from __future__ import annotations

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.raw import RawBinary, Region
import codezip
from ir import Address, BasicBlock, FreeSpace, Function, InstructionType
from isa import create_isa
from optimizers import outliner
from test.aarch64_toolchain import build, run, section
from test.isa.test_cortex_m3 import Image, assemble
from test.optimizers.test_aarch64_outliner import BODY as A64_BODY
from test.optimizers.test_cortex_m3_outliner import BODY as THUMB_BODY
from test.test_recr_cortex_m3 import _run as run_thumb, build as build_thumb
from uplifter import Uplifter


@pytest.mark.parametrize("name", ["cortex_m3", "aarch64"])
def test_arm_skip_limits_match_assembler(tmp_path, name):
    isa = create_isa(name)
    source = 0x10000000
    if name == "cortex_m3":
        maximum, alignment = (1 << 24) + 2, 2
        cases = ((4, "b.n"), (2050, "b.n"), (2052, "b.w"), (maximum, "b.w"))
        adr = assemble(tmp_path, "adr.w r2,.+128")
    else:
        maximum, alignment = (1 << 27) - 4, 4
        cases = ((8, "b"), (maximum, "b"))
        adr = section(build(tmp_path, "adr x2,.+128", "adr"))
    # A fixed ADR beyond the maximum branch distance requires a jump at
    # every tested site. Only the last instruction is needed for planning.
    end = source + maximum + alignment
    function = Function("site", -1, source - 4, end + len(adr) - (source - 4))
    fixed = isa.disassemble(Image(adr, end), end)
    function.basic_blocks = [BasicBlock(Address.absolute(end), function, [fixed])]
    for distance, opcode in cases:
        skip = isa.make_outline_skip(function, source, source + distance)
        assert skip is not None and isa.can_encode(skip, source)
        assert skip.flows_to == [Address.absolute(source + distance)]
        asm = f"{opcode} .+{distance}"
        expected = assemble(tmp_path, asm) if name == "cortex_m3" else section(build(tmp_path, asm, "skip"))
        assert skip.original_data == expected
    for distance in (alignment, maximum + alignment, maximum - 1):
        with pytest.raises(ValueError, match="no room|displacement|aligned"):
            isa.make_outline_skip(function, source, source + distance)


@pytest.mark.parametrize("name,following", [
    ("cortex_m3", "adr.n r2,.+128"),
    ("cortex_m3", "adr.w r2,.-128"),
    ("cortex_m3", "cbz r2,1f\nmovs r2,#0\nbl 0b\n1:"),
    ("aarch64", "adr x2,.-128"),
    ("aarch64", "cbz w2,1f\nmov w2,#0\nbl 0b\n1:"),
])
@pytest.mark.usefixtures("call_outlining")
def test_outline_before_fixed_instruction(tmp_path, name, following):
    if name == "cortex_m3":
        site = assemble(tmp_path, f"0: push.w {{r4,lr}}\n{THUMB_BODY}\n{following}\npop {{r4,pc}}")
        body_size, jump_size, ret_size = 16, 2, 2
    else:
        source = f"0: stp x29,x30,[sp,#-16]!\n{A64_BODY}\n{following}\nldp x29,x30,[sp],#16\nret"
        site = section(build(tmp_path, source, "site"))
        body_size, jump_size, ret_size = 32, 4, 4

    base = 0x400000
    path = tmp_path / "image"
    path.write_bytes(bytes(256) + site * 3)
    image = RawBinary(path, [Region(base, 0, path.stat().st_size, 5)])
    up = Uplifter(name, image)
    starts = [base + 256 + index * len(site) for index in range(3)]
    for index, start in enumerate(starts):
        up.uplift_function(Function(f"site_{index}", start - base, start, len(site)))
    space = [FreeSpace(Address.absolute(base), 256)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    match, = result.selected_matches
    shared, = result.extracted_instructions
    gap_size = body_size - 4 - jump_size
    assert match.estimated_savings == sum(s.size for s in space) - 256 == 3 * gap_size - body_size - ret_size
    assert image.read(shared.start_location.value, body_size) == site[4:4 + body_size]
    for start in starts:
        resume = start + 4 + body_size
        call = up.isa.decode_flows(image, start + 4)
        assert call.type is InstructionType.CALL
        assert call.flows_to == (shared.start_location, Address.absolute(start + 8))
        skip = up.isa.decode_flows(image, start + 8)
        assert skip.type is InstructionType.BRANCH and skip.length == jump_size
        assert skip.flows_to == (Address.absolute(resume),)
        assert (resume - gap_size, gap_size) in {(s.start.value, s.size) for s in space}
        assert image.read(resume, len(site) - 4 - body_size) == site[4 + body_size:]
        if "bl 0b" in following:
            fn = up.function_map[Address.absolute(start)]
            recursive, = [i for b in fn.basic_blocks for i in b.instructions if i.type is InstructionType.CALL]
            assert recursive.flows_to == [Address.absolute(start), Address.absolute(recursive.address + 4)]


@pytest.mark.parametrize("name", ["cortex_m3", "aarch64"])
@pytest.mark.parametrize("case", ["recursive", "local-link", "interior-adr"])
def test_cli_preserves_link_and_adr_values(tmp_path, name, case):
    # Each invocation adds its incoming link minus the address of _start.
    # The nested invocation observes the exact PC of the recursive BL.
    thumb = name == "cortex_m3"
    sites = ("first", "second", "third")

    def function(label, body):
        directive = ".thumb_func" if thumb else ""
        return f".type {label},%function\n{directive}\n{label}:\n{body}\n.size {label},.-{label}\n"

    if thumb:
        header = ".syntax unified\n.thumb\n"
        initial, setup, exit_code = "movs r0,#5", "movs r2,#1", "movs r7,#1\nsvc #0\nbx lr"
        before = "push {r4,lr}\nmov r4,lr\n" + THUMB_BODY + "cbz r2,1f\nmovs r2,#0"
        after = "1: adr.w r3,_start\nsubs r4,r4,r3\nadds r0,r0,r4\npop {r4,pc}"
        call_offset, gap_size, execute = 4, 10, run_thumb
    else:
        header = ""
        initial, setup, exit_code = "mov w0,#5", "mov w2,#1", "mov w8,#93\nsvc #0\nret"
        before = "stp x29,x30,[sp,#-16]!\nmov x29,x30\n" + A64_BODY + "cbz w2,1f\nmov w2,#0"
        after = "1: adr x3,_start\nsub x29,x29,x3\nadd x0,x0,x29\nldp x29,x30,[sp],#16\nret"
        call_offset, gap_size, execute = 8, 24, run
    calls = "".join(f"{setup}\nbl {site}\n" for site in sites)
    source = header + ".text\n.global _start\n" + function("_start", initial + "\n" + calls + exit_code)
    if case == "interior-adr":
        after = after.replace("_start", "1b")
    for site in sites:
        call = f"bl {site}"
        if case == "local-link":
            call = "bl 2f\n2: " + ("mov r4,lr" if thumb else "mov x29,x30")
        source += function(site, f"{before}\n{call}\n{after}")
    source += function("spare", "nop\n" * 32 + ("bx lr" if thumb else "ret"))
    original = build_thumb(tmp_path, source) if thumb else build(tmp_path, source, "recursive")
    with original.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        functions = {}
        for label in ("_start", *sites, "spare"):
            symbol, = symbols.get_symbol_by_name(label)
            functions[label] = dict(start_address=symbol["st_value"] & ~1, length=symbol["st_size"], file_offset=-1)
    export, output, receipt = (tmp_path / file for file in ("functions.yaml", "optimized", "receipt.yaml"))
    export.write_text(yaml.safe_dump(dict(isa=name, functions=functions)))
    assert codezip.main([str(original), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    expected = execute(original)
    assert 0 <= expected <= 255 and execute(output) == expected
    assert output.stat().st_size == original.stat().st_size
    isa, image, baseline = create_isa(name), Binary(output), Binary(original)
    freed = {(r["address"], r["length"]) for r in yaml.safe_load(receipt.read_text())["freed"]}
    if case != "recursive":
        for site in sites:
            start, length = functions[site]["start_address"], functions[site]["length"]
            assert image.read(start, length) == baseline.read(start, length)
            assert all(lo + size <= start or lo >= start + length for lo, size in freed)
        return
    targets = set()
    for site in sites:
        address = functions[site]["start_address"] + call_offset
        call = isa.decode_flows(image, address)
        assert call.type is InstructionType.CALL
        targets.add(call.flows_to[0])
        skip = isa.decode_flows(image, address + 4)
        gap = address + 4 + skip.length
        assert skip.type is InstructionType.BRANCH and skip.flows_to == (Address.absolute(gap + gap_size),)
        assert (gap, gap_size) in freed and image.read(gap, gap_size) == b"\xff" * gap_size
    assert len(targets) == 1
