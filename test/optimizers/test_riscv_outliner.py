"""Assembler-backed tests for alternate-link outlining on RV32 and RV64."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from unittest.mock import patch

import pytest
import yaml

from binary.binary import Binary
from binary.raw import RawBinary, Region
import codezip
from ir import Address, FreeSpace, Function, InstructionType, Reference
from isa import create_isa
from isa.riscv import call_targets
from isa.riscv import isa as riscv
from isa.riscv.liveness import live_block_exits, solve_link_graph, summarize_link_graph
from optimizers import outliner
from parsers.base import ParseResult
from test.e2e.audit_outlining import _compiler_opportunities
from test.isa.riscv_assembly import assemble, binutils
from test.test_recr_riscv import _qemu_command
from uplifter import Uplifter


@pytest.fixture(params=(32, 64))
def fixture_builder(tmp_path: Path, request):
    def build(source: str, names: tuple[str, ...]) -> tuple[Binary, Uplifter, dict[str, Function]]:
        xlen = request.param
        obj = assemble(tmp_path, xlen, ".option norvc\n" + source)
        path = tmp_path / "outline.elf"
        binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", "-e", "0", "-o", str(path), str(obj))
        image = Binary(path)
        uplifter = Uplifter(f"riscv{xlen}", image)
        functions = {}
        for name in names:
            start, end = image.symbol_address(name), image.symbol_address(f"{name}_end")
            assert start is not None and end is not None
            function = Function(name, image.virtual_to_file(start), start, end - start)
            uplifter.uplift_function(function)
            functions[name] = function
        return image, uplifter, functions
    return build


@pytest.mark.parametrize(
    "suffix,expected",
    [
        ("jalr zero,ra,0", False),
        (".option rvc\nc.jr ra", False),
        ("addi a0,t0,1\njalr zero,ra,0", False),
        ("addi t0,zero,7\naddi a0,t0,1\njalr zero,ra,0", True),
        ("addi t0,t0,1\njalr zero,ra,0", False),
        ("jalr zero,t0,0", False),
        ("jalr ra,t0,0\njalr zero,ra,0", False),
        ("jalr ra,t1,0\njalr zero,ra,0", False),
        ("jalr t0,t1,0\njalr zero,ra,0", True),
        ("jalr t0,t0,0\njalr zero,ra,0", False),
        ("ecall\njalr zero,ra,0", False),
        ("lr.w a0,(a1)\nsc.w a0,a2,(a1)\njalr zero,ra,0", False),
        ("1: beq a1,zero,1b\njalr zero,ra,0", False),
        ("1: beq a1,zero,1b\nli t0,1\nret", True),
        ("beqz a1,1f\nli t0,0\nret\n1: ret", False),
        ("beqz a1,1f\nli t0,0\nret\n1: li t0,1\nret", True),
        ("1: beq a1,zero,1b\njalr zero,t0,0", False),
        ("beq a1,zero,1f\naddi t0,zero,0\n1: add a0,a0,t0\njalr zero,ra,0", False),
        ("beq a1,zero,1f\naddi t0,zero,0\n1: addi t0,zero,1\nadd a0,a0,t0\njalr zero,ra,0", True),
        ("jal zero,outside", False),
    ],
)
def test_link_live_at_outline_site(fixture_builder, suffix: str, expected: bool):
    _, uplifter, functions = fixture_builder(
        f"subject:\nadd a0,a0,a1\n{suffix}\nsubject_end:\noutside:\njalr zero,ra,0",
        ("subject",),
    )
    function = functions["subject"]
    block = function.basic_blocks[0]
    mask = uplifter.isa.outline_link_mask(function, block, block.instructions, 0, 1)
    assert bool(mask & (1 << 5)) is expected
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 0, 1) is bool(mask)
    exits = live_block_exits(function, uplifter.isa._definitely_writes_link)
    graph = summarize_link_graph(function, uplifter.isa._definitely_writes_link)
    assert graph is not None
    assert solve_link_graph(graph) == [exits[b.start_location.value] for b in function.basic_blocks]
    for b in function.basic_blocks:
        if b.instructions[-1].type is InstructionType.RET:
            assert exits[b.start_location.value] == 0xffffffe2


def test_liveness_checks_reordered_suffix(fixture_builder):
    _, uplifter, functions = fixture_builder(
        """
        subject:
            add a0,a0,a1
            addi t0,zero,7
            add a2,a2,t0
            jalr zero,ra,0
        subject_end:
        """,
        ("subject",),
    )
    function = functions["subject"]
    block = function.basic_blocks[0]
    candidate, defines_link, reads_link, ret = block.instructions
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 0, 1)
    reordered = [defines_link, candidate, reads_link, ret]
    assert not uplifter.isa.outline_link_mask(function, block, reordered, 1, 1) & (1 << 5)
    assert uplifter.isa.is_outlinable(defines_link)
    assert uplifter.isa.is_outlinable(reads_link)


_BODY = """
    addi a0,a0,5
    xori a0,a0,1
    addi a0,a0,17
    xori a0,a0,3
    addi a0,a0,19
    xori a0,a0,7
"""


@pytest.mark.parametrize("callee,after,safe", [
    ("ret", "", False),
    ("ret", "li t0,7", True),
    ("ret", "add a0,a0,t0", False),
    ("ret", "li t0,7\nadd a0,a0,t0", True),
    ("add a0,a0,t0\nret", "", False),
    ("addi t0,t0,1\nret", "", False),
    ("li t0,7\nadd a0,a0,t0\nret", "add a0,a0,t0", True),
    ("beqz a0,1f\nli t0,7\n1: ret", "add a0,a0,t0", False),
    ("beqz a0,1f\nli t0,7\nret\n1: li t0,9\nret", "add a0,a0,t0", True),
    ("beqz a0,1f\nret\n1: sw t0,0(sp)\nret", "", False),
    ("1: bnez a0,1b\nret", "", False),
    ("1: bnez a0,1b\nret", "li t0,7", True),
    ("bnez t0,1f\n1: ret", "", False),
    ("jalr zero,t0,0", "", False),
    ("jalr ra,t1,0\nret", "", False),
    ("j outside", "", False),
    ("ecall\nret", "", False),
    ("mv t1,ra\njal ra,leaf\nmv ra,t1\nret", "", False),
    ("mv t1,ra\njal ra,leaf\nmv ra,t1\nret", "li t0,7", True),
    ("mv t1,ra\njal ra,leaf\nmv ra,t1\nret", "add a0,a0,t0", False),
    ("jal ra,callee\nret", "", False),
])
@pytest.mark.usefixtures("call_outlining")
def test_precall_requires_dead_incoming_t0(fixture_builder, callee, after, safe):
    names = ("first", "second", "third")
    source = "".join(
        f"{name}:\nmv t2,ra\n{_BODY}\nadd a0,a0,ra\nadd a0,a0,t1\njal ra,callee\n{after}\nmv ra,t2\nret\n{name}_end:\n"
        for name in names
    )
    source += f"callee:\n{callee}\ncallee_end:\nleaf:\nret\nleaf_end:\noutside:\nret\nspare:\n.zero 128"
    image, up, functions = fixture_builder(source, (*names, "callee", "leaf"))
    starts = [functions[name].start_address for name in names]
    data = [image.read(start, functions["first"].length) for start in starts]
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    if not safe:
        assert not result.selected_matches
        assert [image.read(start, len(data[0])) for start in starts] == data
        return
    match, = result.selected_matches
    shared, = result.extracted_instructions
    # The initial save can be shared, too. Every site pays for a JAL
    # to the shared body and a JAL zero back to the original call.
    assert match.estimated_savings == sum(s.size for s in space) - 128 == 44
    for start, original in zip(starts, data, strict=True):
        assert up.isa.decode_flows(image, start).flows_to == (shared.start_location, Address.absolute(start + 4))
        jump = up.isa.decode_flows(image, start + 4)
        assert jump.type is InstructionType.BRANCH and jump.flows_to == (Address.absolute(start + 36),)
        assert image.read(start + 36, len(original) - 36) == original[36:]


@pytest.mark.parametrize("after,safe", [("", False), ("li t0,7", True), ("add a0,a0,t0", False)])
def test_precall_successor_and_compressed_return(fixture_builder, after, safe):
    _, up, functions = fixture_builder(f"""
        subject:
            addi a0,a0,5
            beqz a0,1f
            .option rvc
            jal ra,helper
        1:  {after}
            ret
        subject_end:
        helper:
            ret
        helper_end:
    """, ("subject", "helper"))
    isa = up.isa
    fn = functions["subject"]
    first, call, _ = fn.basic_blocks
    assert call.instructions[0].type is InstructionType.CALL
    assert functions["helper"].length == 2
    with isa.outline_context(list(functions.values())):
        assert bool(isa.outline_link_mask(fn, first, first.instructions, 0, 1) & (1 << 5)) is safe
        graph = summarize_link_graph(fn, isa._definitely_writes_link, isa._call_links)
        assert graph is not None
        exits = live_block_exits(fn, isa._definitely_writes_link, isa._call_links)
        assert solve_link_graph(graph) == [exits[b.start_location.value] for b in fn.basic_blocks]
    assert not isa.outline_link_mask(fn, first, first.instructions, 0, 1) & (1 << 5)


@pytest.mark.parametrize("middle", ["mv t2,ra\njal ra,inner\nmv ra,t2\nret", "j inner"])
@pytest.mark.parametrize("after", ["li t0,0", "add a0,a0,t0"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_precall_result_forwarded_through_returns(fixture_builder, middle, after, overwrite):
    _, up, functions = fixture_builder(f"""
        outer:  mv t1,ra
                jal ra,middle
                {after}
                mv ra,t1
                ret
        outer_end:
        middle: {middle}
        middle_end:
        inner:  mv t3,ra
                addi a0,a0,1
                jal ra,helper
                {"li t0,7" if overwrite else ""}
                mv ra,t3
                ret
        inner_end:
        helper: ret
        helper_end:
    """, ("outer", "middle", "inner", "helper"))
    inner = functions["inner"]
    block, = inner.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        assert bool(up.isa.outline_link_mask(inner, block, block.instructions, 1, 1) & (1 << 5)) is overwrite


@pytest.mark.parametrize("count,protected,offset,savings", [
    (3, False, 0, 0), (4, False, 0, 4), (4, True, 0, 0), (4, False, 4, 0),
])
def test_precall_full_match_charges_skips_and_requires_known_entry(fixture_builder, count, protected, offset, savings):
    names = ("first", "second", "third")
    body = "\n".join(f"addi a0,a0,{i + 1}" for i in range(count))
    source = "".join(
        f"{name}:\nmv t{index},ra\n{body}\nadd a0,ra,t{index}\njal ra,callee+{offset}\nmv ra,t{index}\nret\n{name}_end:\n"
        for index, name in enumerate(names, 1)
    )
    source += "callee:\nnop\nli t0,7\nret\ncallee_end:\nspare:\n.zero 128"
    image, up, functions = fixture_builder(source, (*names, "callee"))
    entries = frozenset({functions["callee"].start_address}) if protected else frozenset()
    eligible = [fn for fn in functions.values() if fn.start_address not in entries]
    with up.isa.outline_context(eligible):
        assert _compiler_opportunities(eligible, up.isa) == (3 if savings else 0)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    original = image.image_bytes()
    result = outliner.run_optimizer(image, up, up.isa, space, protected_entries=entries)
    assert result.matches
    assert sum(s.size for s in space) - 128 == savings
    if savings:
        match, = result.selected_matches
        assert not match.is_subset and match.estimated_savings == savings
    else:
        assert not result.selected_matches and image.image_bytes() == original


@pytest.mark.parametrize("setup,expected", [
    pytest.param("lla t3,helper\naddi a1,a1,1", "helper", id="unrelated-write"),
    pytest.param("lla t3,helper\nli t3,0", "zero", id="overwrite"),
    pytest.param("lla t3,helper\nmv t3,a0", None, id="runtime-input"),
    pytest.param("lla t3,helper\nlw t3,0(sp)", None, id="load"),
    pytest.param("lla t3,helper\njal ra,other", None, id="intervening-call"),
    pytest.param("lla t3,helper\nlla t3,other", "other", id="new-target"),
    pytest.param("lla t3,helper\naddi t3,t3,1", "helper", id="clear-low-bit"),
    pytest.param("lla t3,helper\naddi t3,t3,2", None, id="interior-target"),
    pytest.param("lla t1,helper\n.option rvc\nc.mv t3,t1\n.option norvc", "helper", id="compressed-copy"),
    pytest.param("lla t3,helper\nslli t3,t3,4\nbeqz a0,site\nsrli t3,t3,4", None, id="bypass-shift"),
    pytest.param("beqz a0,site\nlla t3,helper", None, id="bypass"),
    pytest.param("beqz a0,1f\nlla t3,helper\nj site\n1: lla t3,helper", "helper", id="agree"),
    pytest.param("beqz a0,1f\nlla t3,other\nj site\n1: lla t3,helper", None, id="disagree"),
    pytest.param("lla t3,helper\n1: bnez a0,1b", "helper", id="loop"),
    pytest.param("lla t3,helper\n1: beqz a0,site\naddi t3,t3,4\nj 1b", None, id="loop-write"),
    pytest.param("beqz a0,1f\njr a1\n1: lla t3,helper", None, id="unknown-local"),
])
def test_indirect_call_paths(fixture_builder, setup: str, expected: str | None):
    image, up, functions = fixture_builder(f"""
        subject:
            addi a0,a0,1
            {setup}
        site:
            jalr ra,0(t3)
            li t0,7
            ret
        subject_end:
        helper: nop
            ret
        helper_end:
        other: add a0,a0,t0
            ret
        other_end:
    """, ("subject", "helper", "other"))
    subject = functions["subject"]
    first = subject.basic_blocks[0]
    pc = image.symbol_address("site")
    site = next(i for b in subject.basic_blocks for i in b.instructions if i.address == pc)
    original = list(site.flows_to)
    # Address zero can be a real entry. A missing base must stay unknown.
    callers = {**functions, "zero": Function("zero", -1, 0, 4)}
    with up.isa.outline_context(list(functions.values()), callers=callers.values()):
        links = up.isa._call_links
        assert links.targets.get(id(site)) == (callers[expected].start_address if expected else None)
        assert bool(up.isa.outline_link_mask(subject, first, first.instructions, 0, 1) & (1 << 5)) is (expected == "helper")
    assert site.type is InstructionType.CALL_INDIRECT and site.flows_to == original


@pytest.mark.parametrize("for_liveness", [False, True])
def test_indirect_targets_at_function_ends_avoid_quadratic_scan(fixture_builder, for_liveness: bool) -> None:
    comparisons = 0

    class Start(int):
        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    count = 64
    names = tuple(f"fn{i}" for i in range(count))
    # Leave each destination outside the function and distinct from the next entry.
    source = "".join(f"{name}: call {name}_end\nret\n{name}_end: ret\n" for name in names)
    _, up, functions = fixture_builder(source, names)
    for fn in functions.values():
        fn.start_address = Start(fn.start_address)

    with patch.object(call_targets, "_function_targets", wraps=call_targets._function_targets) as analyze:
        targets = [target for _, target in call_targets.indirect_targets(
            functions.values(), up.isa.xlen, for_liveness=for_liveness,
        )]
    assert targets == [fn.start_address + fn.length for fn in functions.values()]
    assert analyze.call_count == count * (2 if for_liveness else 1)
    assert comparisons < 4 * count * count.bit_length()


def test_shifted_alternate_entry_keeps_possible_callee(fixture_builder):
    image, up, functions = fixture_builder("""
        subject: j hi
        site: jalr ra,%pcrel_lo(hi)(t3)
            ret
        hi: auipc t3,%pcrel_hi(helper)
            j site
        subject_end:
        helper: ret
        helper_end:
        other: lla t1,site
            slli t1,t1,4
            srli t1,t1,4
            jalr ra,0(t1)
            ret
        other_end:
    """, ("subject", "helper", "other"))
    up.build_xrefs()
    site = image.symbol_address("site")
    helper = functions["helper"]
    assert any(ref.from_ == Address.absolute(site) for ref in helper.incoming_references)
    # The other entry bypasses AUIPC. The outliner cannot assume that the
    # call always reaches helper, even though the normal path reaches it.
    with up.isa.outline_context(list(functions.values())):
        call = next(i for b in functions["subject"].basic_blocks for i in b.instructions if i.address == site)
        assert id(call) not in up.isa._call_links.targets


@pytest.mark.parametrize("bypass", ["none", "branch", "pair", "pointer", "opaque-setup", "opaque-call"])
def test_alternate_entry_to_indirect_call(fixture_builder, bypass: str):
    jump = {"branch": "j site", "pair": "call site\nret"}.get(bypass, "ret")
    pointer = ".word site" if bypass == "pointer" else ""
    _, up, functions = fixture_builder(f"""
        subject:
            addi a0,a0,1
        hi: auipc t3,%pcrel_hi(helper)
        site: jalr ra,%pcrel_lo(hi)(t3)
            li t0,7
            ret
        subject_end:
        helper: ret
        helper_end:
        other: {jump}
        other_end:
        {pointer}
    """, ("subject", "helper", "other"))
    if bypass == "pointer":
        up.build_xrefs(include_interior_pointers=True)
    subject = functions["subject"]
    block, = subject.basic_blocks
    if bypass.startswith("opaque"):
        block.instructions[1 if bypass == "opaque-setup" else 2].context_dependent = True
    with up.isa.outline_context(list(functions.values())):
        assert bool(up.isa.outline_link_mask(subject, block, block.instructions, 0, 1) & (1 << 5)) is (bypass == "none")


@pytest.mark.parametrize("observe", [False, True])
def test_protected_caller_cannot_prove_return_dead(fixture_builder, observe: bool):
    after = "add a0,a0,t0" if observe else "li t0,0"
    _, up, functions = fixture_builder(f"""
        protected: call subject
            {after}
            ret
        protected_end:
        second: jal ra,subject
            li t0,0
            ret
        second_end:
        subject: addi a0,a0,1
            call helper
            ret
        subject_end:
        helper: ret
        helper_end:
    """, ("protected", "second", "subject", "helper"))
    subject = functions["subject"]
    block, = subject.basic_blocks
    eligible = [fn for name, fn in functions.items() if name != "protected"]
    with up.isa.outline_context(eligible, callers=functions.values()):
        assert not up.isa.outline_link_mask(subject, block, block.instructions, 0, 1) & (1 << 5)


@pytest.mark.parametrize("register", ["t0", "t3"])
def test_resolved_jalr_still_reads_base(fixture_builder, register: str):
    _, up, functions = fixture_builder(f"""
        subject: lla {register},helper
            addi a0,a0,1
            jalr ra,0({register})
            li t0,7
            ret
        subject_end:
        helper: ret
        helper_end:
    """, ("subject", "helper"))
    subject = functions["subject"]
    block, = subject.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        assert up.isa._call_links.targets[id(block.instructions[3])] == functions["helper"].start_address
        assert bool(up.isa.outline_link_mask(subject, block, block.instructions, 2, 1) & (1 << 5)) is (register == "t3")


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("setup,low,target", [
    ("auipc t3,0xfffff", -3, 0xffc),
    ("auipc t3,0xffffe", 1, 0),
    ("lui t3,0xfffff", -1, -4098),
    ("li t3,31", -1, 30),
    ("li t3,0", -2, -2),
])
def test_indirect_address_width(tmp_path: Path, xlen: int, setup: str, low: int, target: int):
    obj = assemble(tmp_path, xlen, f".option norvc\n{setup}\njalr ra,{low}(t3)\nret")
    path = tmp_path / "calls.bin"
    binutils("objcopy", "-O", "binary", "-j", ".text", str(obj), str(path))
    destination = target % (1 << xlen)
    image = RawBinary(path, [Region(0x2000, 0, 12, 5)])
    up = Uplifter(f"riscv{xlen}", image)
    subject = Function("subject", 0, 0x2000, 12)
    up.uplift_function(subject)
    with up.isa.outline_context([subject], callers=[Function("target", -1, destination, 4)]):
        site = subject.basic_blocks[0].instructions[1]
        assert up.isa._call_links.targets[id(site)] == destination


@pytest.mark.parametrize("xlen,shift", [
    (32, ""), (64, ""), (32, "srli s0,s0,4"), (64, "srli s0,s0,4"),
    (32, ".option rvc; c.srli s0,4; .option norvc"),
    (64, ".option rvc; c.srli s0,4; .option norvc"),
    (64, "srliw s0,s0,4"),
])
def test_cli_keeps_indirect_callee_across_backward_branch(tmp_path: Path, xlen: int, shift: str):
    # The linked PC fits in 28 bits, so the two shifts preserve the base.
    adjust = f"slli s0,s0,4; {shift}" if shift else ""
    obj = assemble(tmp_path, xlen, f"""
        .option norvc
        .global _start
    _start:
        j hi
    lo: jalr ra,%pcrel_lo(hi)(s0)
        li a7,93
        ecall
        j .
    hi: auipc s0,%pcrel_hi(helper)
        {adjust}
        j lo
    _start_end:
    helper:
        li a0,37
        ret
    helper_end:
    spare:
        nop
        ret
    spare_end:
    """)
    original, output, manifest = (tmp_path / name for name in ("original", "rewritten", "input.yaml"))
    binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", "-o", str(original), str(obj))
    before = Binary(original)
    records = {}
    for name in ("_start", "helper", "spare"):
        start = before.symbol_address(name)
        records[name] = dict(start_address=start, length=before.symbol_address(name + "_end") - start, file_offset=-1)
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{xlen}", functions=records)))
    assert codezip.main([str(original), str(manifest), "-o", str(output)]) == 0
    rewritten = Binary(output)
    helper = records["helper"]["start_address"]
    assert rewritten.read(helper, 8) == before.read(helper, 8)
    assert rewritten.read(records["spare"]["start_address"], 8) == b"\xff" * 8
    for path in (original, output):
        assert subprocess.run(_qemu_command(path, xlen), timeout=10).returncode == 37


_CALLS = {
    "direct": ("jal ra,{target}", ("jal",)),
    "relaxed": (".option push\n.option rvc\n.option relax\ncall {target}\n.option pop", ("jal",)),
    "pair": ("call {target}", ("auipc", "jalr")),
    "register": ("lla t3,{target}\njalr ra,0(t3)", ("auipc", "addi", "jalr")),
    "shifted": (
        "lla t3,{target}\nslli t3,t3,4\nsrli t3,t3,4\njalr ra,0(t3)",
        ("auipc", "addi", "slli", "srli", "jalr"),
    ),
    "compressed": (
        "lui t3,%hi({target})\naddi t3,t3,%lo({target})\n.option rvc\nc.jalr t3\n.option norvc",
        ("lui", "addi", "c.jalr"),
    ),
    "loaded": (
        "lla t4,ptr_{target}\n{load} t3,0(t4)\njalr ra,0(t3)",
        ("auipc", "addi", "{load}", "jalr"),
    ),
}


def _linked_call(disassembly: dict[int, str], pc: int, form: str, xlen: int) -> int:
    """Verify the linked sequence and return the address of the actual call."""
    expected = ("c.jal",) if form == "relaxed" and xlen == 32 else _CALLS[form][1]
    for offset, mnemonic in enumerate(expected):
        assert disassembly[pc + 4 * offset] == mnemonic.format(load="lw" if xlen == 32 else "ld")
    return pc + 4 * (len(expected) - 1)


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("incoming", _CALLS)
@pytest.mark.parametrize("form", ["direct", "shifted", "redirected"])
@pytest.mark.parametrize("read_link", [False, True])
def test_cli_alternate_link_bypasses_overwrite(
    tmp_path: Path, xlen: int, incoming: str, form: str, read_link: bool,
):
    # helper returns through ra straight to _start. It either receives the
    # original ra directly or restores it from t1 before returning.
    names = ("first", "second", "third")
    load = "lw" if xlen == 32 else "ld"
    source = ".option norvc\n.global _start\n_start:\nli s0,37\n"
    for name in names:
        source += _CALLS[incoming][0].format(target=name, load=load) + "\n"
    source += "mv a0,s0\nli a7,93\necall\nj .\n_start_end:\n"
    link = "ra" if form == "redirected" else "t0"
    call = "jal t0,helper" if form == "direct" else f"jalr {link},0(t3)"
    for i, name in enumerate(names):
        setup = "" if form == "direct" else f"lla t3,helper\nslli t3,t3,{i+1}\nsrli t3,t3,{i+1}"
        if form == "redirected":
            setup += "\nmv t1,ra"
        source += f"{name}:\n{setup}\nbody_{name}:\n{_BODY}\n"
        if read_link:
            source += f"add a0,a0,{link}\n"
        source += f"site_{name}: {call}\nli s0,{i}\nret\n{name}_end:\n"
    source += "helper:\n" + ("mv ra,t1\n" if form == "redirected" else "")
    source += "ret\nhelper_end:\nspare: .rept 32\nnop\n.endr\nret\nspare_end:\n"
    if incoming == "loaded":
        width = ".word" if xlen == 32 else ".dword"
        source += ".data\n" + "".join(f"ptr_{name}: {width} {name}\n" for name in names)
    obj = assemble(tmp_path, xlen, source)
    original, output, manifest = (tmp_path / name for name in ("original", "rewritten", "input.yaml"))
    binutils("ld", "-m", f"elf{xlen}lriscv", "--relax", "-o", str(original), str(obj))
    before = Binary(original)
    records = {}
    for name in ("_start", *names, "helper", "spare"):
        start = before.symbol_address(name)
        records[name] = dict(start_address=start, length=before.symbol_address(name + "_end") - start, file_offset=-1)
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{xlen}", functions=records)))
    assert codezip.main([str(original), str(manifest), "-o", str(output)]) == 0
    for path in (original, output):
        assert subprocess.run(_qemu_command(path, xlen), timeout=10).returncode == 37
    rewritten = Binary(output)
    for name in names:
        site = before.symbol_address(f"site_{name}")
        body = before.symbol_address(f"body_{name}")
        assert rewritten.read(site, 4) == before.read(site, 4)
        if read_link:
            assert rewritten.read(body, site - body) == before.read(body, site - body)
        else:
            rd = 1 if link == "ra" else 5
            assert int.from_bytes(rewritten.read(body, 4), "little") & 0xfff == (rd << 7 | 0x6f)


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("link,rd", [("t0", 5), ("t6", 31)])
@pytest.mark.parametrize("incoming", _CALLS)
@pytest.mark.parametrize("outgoing", _CALLS)
@pytest.mark.parametrize("mode", [
    "ignored", "reads", "preserves", "unknown", "outer", "forwarded", "overwrite", "conditional",
    "before_call", "after_call", "caller_overwrite",
])
def test_cli_precall_keeps_observable_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xlen: int, incoming: str, outgoing: str, mode: str,
    link: str, rd: int,
):
    names = ("first", "second", "third")
    load = "lw" if xlen == 32 else "ld"
    incoming_call = _CALLS[incoming][0]
    source = ".option norvc\n.global _start\n_start:\naddi sp,sp,-48\nli a0,0\n"
    outer = "" if mode in ("ignored", "reads", "preserves") else "add a0,a0,t0"
    if mode == "caller_overwrite":
        outer = "li t0,19\n" + outer
    for name in names:
        if mode == "forwarded":
            source += f"jal ra,bridge_{name}\n{outer}\n"
        else:
            source += f"call_{name}:\n{incoming_call.format(target=name, load=load)}\n{outer}\n"
    source += "li t0,0\nli a7,93\necall\nj .\n_start_end:\n"
    functions = ["_start", *names, "helper", "spare"]
    if mode == "forwarded":
        for name in names:
            functions.append(f"bridge_{name}")
            source += f"bridge_{name}:\nmv t1,ra\ncall_{name}:\n{incoming_call.format(target=name, load=load)}\n"
            source += f"mv ra,t1\nret\nbridge_{name}_end:\n"
    before_call = "li t0,11" if mode == "before_call" else ""
    after = {
        "preserves": "add a0,a0,t0\nli t0,13",
        "after_call": "li t0,13",
        "unknown": "li t0,13",
    }.get(mode, "")
    call = _CALLS[outgoing][0].format(target="helper", load=load)
    for i, name in enumerate(names):
        # Keep the call setup registers live across the candidate. Different
        # offsets keep the stores out of the repeated sequence.
        source += f"{name}:\nmv t2,ra\nli t0,37\n{_BODY}\n"
        source += f"sw ra,{12*i}(sp)\nsw t3,{12*i+4}(sp)\nsw t4,{12*i+8}(sp)\n{before_call}\n"
        source += f"inner_{name}:\n{call}\n{after}\nmv ra,t2\nret\n{name}_end:\n"
    # The callee consumes the numeric return address on every invocation.
    effect = {
        "reads": "add a0,a0,t0\nli t0,9",
        "overwrite": "li t0,9",
        "conditional": "bnez t2,1f\nli t0,9\n1:",
    }.get(mode, "")
    source += f"helper:\nadd a0,a0,ra\n{effect}\nret\nhelper_end:\nspare:\n.rept 32\nnop\n.endr\nret\nspare_end:\n"
    pointers = list(names) if incoming == "loaded" else []
    if outgoing == "loaded":
        pointers.append("helper")
    if pointers:
        width = ".word" if xlen == 32 else ".dword"
        source += ".data\n.p2align 3\n" + "".join(f"ptr_{name}: {width} {name}\n" for name in pointers)
    obj = assemble(tmp_path, xlen, source.replace("t0", link))
    original, output, manifest = (tmp_path / name for name in ("original", "rewritten", "input.yaml"))
    # Only the "relaxed" sequence enables relaxation in the assembler.
    binutils("ld", "-m", f"elf{xlen}lriscv", "--relax", "-o", str(original), str(obj))
    before = Binary(original)
    records = {}
    for name in functions:
        if name == "helper" and mode == "unknown":
            continue
        start = before.symbol_address(name)
        length = before.symbol_address(name + "_end") - start
        records[name] = dict(start_address=start, length=length, file_offset=-1)
    manifest.write_text(yaml.safe_dump(dict(isa=f"riscv{xlen}", functions=records)))

    observed = {}
    analyze = riscv.analyze_calls

    def record_calls(eligible, definite_write, callers, bits):
        lifted = list(callers)
        links = analyze(eligible, definite_write, lifted, bits)
        for fn in lifted:
            for block in fn.basic_blocks:
                for item in block.instructions:
                    if item.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
                        observed[item.address] = item.type, links.targets.get(id(item))
        return links

    monkeypatch.setattr(riscv, "analyze_calls", record_calls)
    assert codezip.main([str(original), str(manifest), "-o", str(output)]) == 0
    rewritten = Binary(output)
    assert original.stat().st_size == output.stat().st_size
    expected = subprocess.run(_qemu_command(original, xlen), timeout=10).returncode
    assert 0 <= expected <= 255
    assert subprocess.run(_qemu_command(output, xlen), timeout=10).returncode == expected

    listing = binutils("objdump", "-d", "-M", "no-aliases", str(original))
    disassembly = {int(pc, 16): op for pc, op in re.findall(r"^\s*([\da-f]+):\s+[\da-f]+\s+(\S+)", listing, re.M)}
    shared = set()
    isa = Uplifter(f"riscv{xlen}", rewritten).isa
    # A local overwrite before the call works even with an unknown callee.
    # A later overwrite also needs proof that the callee cannot read the link.
    unresolved = {"loaded", "shifted"}
    safe = mode == "before_call" or (mode in ("overwrite", "after_call") and outgoing not in unresolved)
    for name in names:
        start, size = records[name]["start_address"], records[name]["length"]
        for pc, form, target in (
            (before.symbol_address("call_" + name), incoming, start),
            (before.symbol_address("inner_" + name), outgoing, None if mode == "unknown" else before.symbol_address("helper")),
        ):
            site = _linked_call(disassembly, pc, form, xlen)
            kind = InstructionType.CALL if form in ("direct", "relaxed") else InstructionType.CALL_INDIRECT
            assert observed[site] == (kind, None if form in unresolved else target)
            length = 2 if disassembly[site].startswith("c.") else 4
            assert rewritten.read(site, length) == before.read(site, length)
        if safe:
            assert int.from_bytes(rewritten.read(start + 8, 4), "little") & 0xfff == (rd << 7 | 0x6f)
            destination = isa.decode_flows(rewritten, start + 8).flows_to[0]
            shared.add(destination)
            assert int.from_bytes(rewritten.read(destination.value + 24, 4), "little") == (rd << 15 | 0x67)
            assert rewritten.read(destination.value, 24) == before.read(start + 8, 24)
        else:
            assert rewritten.read(start, site + length - start) == before.read(start, site + length - start)
        resume = site + length
        end = start + size
        # A non-linking JAL may redirect an exact post-call suffix.
        while resume < end:
            instruction = isa.disassemble(before, resume)
            if rewritten.read(resume, instruction.length) != instruction.original_data:
                word = int.from_bytes(rewritten.read(resume, 4), "little")
                assert word & 0xfff == 0x6f or word & 0xe003 == 0xa001
                target, = isa.decode_flows(rewritten, resume).flows_to
                assert rewritten.read(target.value, end - resume) == before.read(resume, end - resume)
                break
            resume += instruction.length
    assert len(shared) == int(safe)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("offset", [0, 4])
@pytest.mark.parametrize("high", ["1310", "3310"])
def test_removal_preserves_split_marker(tmp_path: Path, bits: int, listed: bool, offset: int, high: str) -> None:
    """Semihosting 1.0 §1.1. The preceding jump contributes bytes to EBREAK - 4."""
    base = 0x400000
    path = tmp_path / "code"
    args = codezip.build_arg_parser().parse_args([str(path), str(tmp_path / "functions.yaml")])
    for shift in (6, 7):
        # JAL x0,+0x30900 supplies the entry marker. JAL x0,+0x30902 lacks it.
        raw = bytes.fromhex("13051500")[:offset]
        raw += bytes.fromhex(f"6f00{high} f001 73001000 1350{shift << 4:02x}40 67800000")
        cut = offset + 4
        path.write_bytes(raw)
        image = RawBinary(path, [Region(base, 0, cut, 5), Region(base + cut, cut, 14, 5)])
        image.riscv_march = f"rv{bits}ic"
        up = Uplifter(f"riscv{bits}", image)
        jump = Function("jump", 0, base, cut)
        up.uplift_function(jump, require_terminator=True)
        up.build_xrefs()
        up.build_xrefs()  # A second scan must not duplicate the implicit read.
        observed = base + cut - 2
        reference = Reference(Address.absolute(base + cut + 2), Address.absolute(observed))
        assert jump.incoming_references == ([reference] if shift == 7 else [])
        assert up.accessed_code == ({observed} if shift == 7 else set())
        assert codezip._protected_interiors(up, {}) == ({base} if shift == 7 else set())
        assert up.isa.tail_context(jump) == (shift != 7)
        functions = [Function("jump", 0, base, cut)]
        if listed:
            functions.append(Function("worker", cut, base + cut, 14))
        parsed = ParseResult(f"riscv{bits}", functions)
        receipt = {}
        assert codezip.run_pipeline(args, binary=image, parsed=parsed, protected_entries=frozenset({base + cut}),
                                    in_memory_receipt=receipt) == 0
        if shift == 7:
            assert not receipt["freed"]
            assert image.image_bytes() == raw
        else:
            assert receipt["freed"] == [dict(address=base, length=cut, permissions="rx")]
            assert image.image_bytes() == b"\xff" * cut + raw[cut:]


@pytest.mark.parametrize("marker", ["shift", "split", "existing"])
@pytest.mark.parametrize("exit_shift", [6, 7])
def test_outlining_preserves_breakpoint(fixture_builder, marker: str, exit_shift: int) -> None:
    """Semihosting 1.0 §1.1. A debugger reads both words adjacent to EBREAK."""
    names = ("first", "second", "third")
    source = ".balign 16\nspare: .zero 256\n"
    for i, name in enumerate(names):
        # Reordering the ADDIs can leave an entry marker next to EBREAK.
        # The same four bytes can straddle a regular and a compressed
        # instruction. Also check the reverse, hiding an existing marker.
        body = [f"addi a0,a0,{n}" for n in range(1, 9)]
        if marker == "shift":
            body[3:3] = [f"li t0,{5 + i}", "slli zero,zero,31" if not i else f"li a2,{90 + i}"]
        else:
            body[3:3] = [".option rvc", f"c.li t0,{5 + i}", ".option norvc"]
            parts = [
                "addi a6,t1,257" if not i or marker == "existing" else f"li a2,{90 + i}",
                ".option rvc", "c.addi4spn a2,sp,204" if not i else "c.addi a1,-1", ".option norvc",
            ]
            offset = len(body) if marker == "existing" else 6
            body[offset:offset] = parts
        body += ["ebreak", f"srai zero,zero,{exit_shift}" if not i else f"addi a3,a3,{80 + i}",
                 f"addi a4,a4,{50 + i}", "ret"]
        source += f"{name}:\n" + "\n".join(body) + f"\n{name}_end:\n"
    image, up, functions = fixture_builder(source, names)
    pc = functions["first"].start_address + 40
    before = image.read(pc - 4, 12)
    entry = "1310f001" if marker == "existing" else "13058500"
    exit_word = "13507040" if exit_shift == 7 else "13506040"
    assert before == bytes.fromhex(f"{entry} 73001000 {exit_word}")
    assert up.isa.tail_context(functions["first"]) == (exit_shift != 7)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 256)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    assert image.read(pc, 8) == before[4:]
    if exit_shift == 7:
        assert image.read(pc - 4, 4) == before[:4]
    assert result.selected_matches
    for name in names:
        first = functions[name].basic_blocks[0].instructions[0]
        assert (first.type is InstructionType.OUTLINE_RESULT_CALL) == (name != "first" or exit_shift == 6)


@pytest.mark.usefixtures("call_outlining")
def test_outline_drops_live_link_site_and_leaves_stack_operands_alone(fixture_builder):
    body = """
        addi sp,sp,-16
        sw a0,4(sp)
        lw a0,4(sp)
        addi a0,a0,3
        addi sp,sp,16
    """
    source = "\n".join(
        f"{name}:\n{body}\n"
        f"{'add a0,a0,t0' if name == 'live' else 'li t0,7'}\n"
        f"jalr zero,ra,0\n{name}_end:\n"
        for name in ("safe_a", "safe_b", "live")
    )
    source += "\nspare:\n.zero 128\n"
    image, uplifter, functions = fixture_builder(source, ("safe_a", "safe_b", "live"))
    live = functions["live"]
    original_live = image.read(live.start_address, live.length)
    safe = functions["safe_a"]
    expected_body = image.read(safe.start_address, safe.length - 8)
    start = image.symbol_address("spare")
    assert start is not None
    free_space = [FreeSpace(Address.absolute(start), 128, "test")]
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, free_space)

    assert result is not None
    assert len(result.selected_matches) == len(result.extracted_instructions) == 1
    shared = result.extracted_instructions[0]
    shared_address = shared.start_location.value
    assert image.read(shared_address, len(expected_body)) == expected_body
    ret = image.read(shared_address + len(expected_body), 4)
    assert ret == bytes.fromhex("67800200")  # jalr zero,0(t0)
    assert [state.name for state in shared.instructions[-1].depends_on] == ["t0"]
    assert image.read(live.start_address, live.length) == original_live
    for name in ("safe_a", "safe_b"):
        call = functions[name].basic_blocks[0].instructions[0]
        assert call.type is InstructionType.OUTLINE_RESULT_CALL
        assert [state.name for state in call.modifies] == ["t0"]
        decoded = uplifter.isa.decode_flows(image, call.address)
        assert decoded.flows_to == (Address.absolute(shared_address), Address.absolute(call.address + 4))
        assert ((int.from_bytes(call.original_data, "little") >> 7) & 31) == 5
    assert sum(space.size for space in free_space) == 128 + 2 * (20 - 4) - (20 + 4)


_REGISTERS = (
    "zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 "
    "s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6"
).split()


@pytest.mark.parametrize("xlen", [32, 64])
def test_link_encodings_against_binutils(tmp_path, xlen):
    isa = create_isa(f"riscv{xlen}")
    registers = [1, *range(5, 32)]
    assert set(isa.outline_registers) == set(registers)
    for rd in (-1, 0, 2, 3, 4, 32):
        with pytest.raises(ValueError):
            isa.make_call_instruction(rd)
        with pytest.raises(ValueError):
            isa.make_return_instruction(rd)

    for data in (b"\x6f\x00\x00\x00", b"\xef\x01\x00\x00", b"\x93\x02\x00\x00", b"\xef\x02"):
        call = isa.make_call_instruction()
        call.original_data = data
        assert not isa.can_encode(call, 0)
        with pytest.raises(ValueError):
            isa.set_instruction_target(call, Address.absolute(0x1000))

    base = 0x400000
    for distance in (-1048576, 1048574):
        source = "\n".join(f"jal x{rd},.{distance:+d}\njalr zero,0(x{rd})" for rd in registers)
        obj = assemble(tmp_path, xlen, ".option norvc\n" + source)
        linked = tmp_path / "links.elf"
        binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", f"-Ttext={base:#x}", "-e", "0",
                 "-o", str(linked), str(obj))
        image = Binary(linked)
        for index, rd in enumerate(registers):
            pc = base + 8 * index
            call = isa.make_call_instruction(rd)
            call.address = pc
            ret = isa.make_return_instruction(rd)
            assert [s.name for s in call.modifies] == [_REGISTERS[rd]]
            assert ret.depends_on == call.modifies
            dest = Address.absolute(pc + distance)
            patched = isa.set_instruction_target(call, dest)
            assert patched.original_data == image.read(pc, 4)
            assert ret.original_data == image.read(pc + 4, 4)
            assert patched.flows_to == [dest, Address.absolute(pc + 4)]
            assert isa.can_encode(patched, pc) and isa.can_encode(ret, pc + 4)
            assert not isa.can_encode(patched, pc + (2 if distance < 0 else -2))
            for bad in (-1048578, 1048576, 1):
                with pytest.raises(ValueError):
                    isa.set_instruction_target(call, Address.absolute(pc + bad))
            # A raw JAL outside the conventional pair has no proven continuation.
            flow = isa.decode_flows(image, pc)
            assert flow.type is (InstructionType.CALL if rd in (1, 5) else InstructionType.BRANCH)
            assert flow.flows_to[0] == dest


def test_link_requires_untouched_register_and_definite_write(fixture_builder):
    names = tuple(f"site{i}" for i in range(32))
    # The candidate must leave even the excluded registers untouched.
    source = "".join(f"{name}: lui zero,1\nli x{i},1\nret\n{name}_end:\n" for i, name in enumerate(names))
    _, up, functions = fixture_builder(source, names)
    for rd, fn in enumerate(functions.values()):
        block, = fn.basic_blocks
        assert up.isa.outline_link_mask(fn, block, block.instructions, 0, 1) == (
            0 if rd in (0, 2, 3, 4) else 1 << rd
        )


@pytest.mark.parametrize("body,after,expected", [
    ("add a0,a0,a5", "li a5,1", 0),
    ("mv a5,a0", "li a5,1", 0),
    ("sw a0,0(sp)", "lw a5,0(a5)", 0),
    ("sw t0,0(sp)", "li a5,1", 1 << 15),
    ("mv t0,a0", "li t0,1\n.option rvc\nc.li a5,1", 1 << 15),
    ("mv t0,a0", "beqz a1,1f\nli a5,1\nret\n1: li a5,2", 1 << 15),
    ("mv t0,a0", "beqz a1,1f\nli a5,1\nret\n1: li t6,1", 0),
    ("mv t0,a0", "1: bnez a1,1b\nli t6,1", 1 << 31),
    ("mv t0,a0", "ecall\nli t6,1", 0),
    ("mv t0,a0", "jalr ra,0(ra)", 0),
    ("mv t0,a0", "jalr ra,0(t1)", 1 << 1),
    ("mv t0,a0", ".option rvc\nc.jalr ra", 0),
    ("mv t0,a0", ".option rvc\nc.jalr t1", 1 << 1),
    ("mv t0,a0", "jalr ra,0(t1)\nli t6,1", 1 << 1),
    ("mv t0,a0", "lr.w a0,(a1)\nsc.w a0,a2,(a1)\nli t6,1", 0),
])
def test_link_choices_on_every_path(fixture_builder, body, after, expected):
    _, up, functions = fixture_builder(f"site: {body}\n{after}\nret\nsite_end:", ("site",))
    fn = functions["site"]
    block = fn.basic_blocks[0]
    assert up.isa.outline_link_mask(fn, block, block.instructions, 0, 1) == expected
    assert up.isa.contiguous_outline_links(fn, block)(0, 1) == [expected]
    assert up.isa.can_outline_region(fn, block, block.instructions, 0, 1) is bool(expected)
    rows = summarize_link_graph(fn, up.isa._definitely_writes_link)
    assert rows is not None
    assert solve_link_graph(rows) == list(live_block_exits(fn, up.isa._definitely_writes_link).values())


@pytest.mark.parametrize("kills,chosen,participants", [
    (("a5", "a5", "a5"), 15, (0, 1, 2)),
    (("t0 a5", "t0 a5", "a5"), 15, (0, 1, 2)),
    (("t0 a5", "t0 a5", "t0 a5"), 5, (0, 1, 2)),
    (("t0 a5", "t0", "a5", "a5"), 15, (0, 2, 3)),
    (("t0", "a5", "t6"), None, ()),
])
def test_common_link_at_profitable_sites(fixture_builder, kills, chosen, participants):
    names = tuple(f"site{i}" for i in range(len(kills)))
    source = ""
    for i, name in enumerate(names):
        writes = "\n".join(f"li {reg},{i + 1}" for reg in kills[i].split())
        source += f"{name}:\n{_BODY}\n{writes}\nret\n{name}_end:\n"
    image, up, functions = fixture_builder(source + "spare: .zero 128", names)
    original = {name: image.read(fn.start_address, fn.length) for name, fn in functions.items()}
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    assert len(result.plans) == int(chosen is not None)
    selected = []
    for i, fn in enumerate(functions.values()):
        pc = fn.start_address
        if i not in participants:
            assert image.read(pc, fn.length) == original[fn.name]
            continue
        call = fn.basic_blocks[0].instructions[0]
        assert call.type is InstructionType.OUTLINE_RESULT_CALL
        assert [s.name for s in call.modifies] == [_REGISTERS[chosen]]
        assert call.flows_to[0] == result.extracted_instructions[0].start_location
        selected.append(call)
        assert (int.from_bytes(image.read(pc, 4), "little") >> 7) & 31 == chosen
    if participants:
        shared, = result.extracted_instructions
        assert all(shared.instructions[-1].depends_on == call.modifies for call in selected)
        assert int.from_bytes(image.read(shared.start_location.value + 24, 4), "little") == (chosen << 15 | 0x67)
        assert sum(s.size for s in space) - 128 == len(participants) * 20 - 28


@pytest.mark.usefixtures("call_outlining")
def test_links_survive_subset_selection_and_placement(fixture_builder):
    # Including the last write in a full match leaves no register available.
    # The two profitable prefixes require different links in the same pass.
    names = ("left", "right", "third", "fourth")
    bodies = (_BODY, _BODY.replace("a0", "t0"))
    source = "".join(f"{name}:\n{bodies[i // 2]}\nli {('a5', 't6')[i // 2]},7\nret\n{name}_end:\n"
                     for i, name in enumerate(names))
    image, up, functions = fixture_builder(source + "spare: .zero 128", names)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.extract_instruction_regions(image, up, up.isa)
    assert len(result.plans) == 2 and all(p.match.is_subset for p in result.plans)
    for match in result.matches:
        plan = outliner.try_generate_replacement_bytes(match, up.isa)
        assert plan is not None and plan.match.is_subset
        expected = "a5" if plan.match.blocks[0].containing_function.name in names[:2] else "t6"
        assert all(r.call.modifies[0].name == expected for r in plan.replacements)
    result = outliner.relink_in_instructions(image, up, up.isa, result, space)
    assert len(result.extracted_instructions) == 2
    for i, fn in enumerate(functions.values()):
        link = (15, 31)[i // 2]
        pc = fn.start_address
        assert int.from_bytes(image.read(pc, 4), "little") & 0xfff == (link << 7 | 0x6f)
        target = up.isa.decode_flows(image, pc).flows_to[0].value
        assert int.from_bytes(image.read(target + 24, 4), "little") == (link << 15 | 0x67)


def test_opaque_instructions_cannot_supply_link_proofs(fixture_builder):
    _, up, functions = fixture_builder("site: add a0,a0,a1\nli a5,7\nret\nsite_end:", ("site",))
    fn = functions["site"]
    block, = fn.basic_blocks
    candidate, write, _ = block.instructions
    candidate.context_dependent = True
    assert not up.isa.is_outlinable(candidate)
    assert not up.isa.can_reorder_across(candidate)
    candidate.context_dependent = False
    write.context_dependent = True
    assert not up.isa.can_outline_region(fn, block, block.instructions, 0, 1)


@pytest.mark.parametrize("fallback", [False, True])
def test_batch_merges_link_masks(fixture_builder, monkeypatch, fallback):
    import gpu

    _, up, functions = fixture_builder("""
        site: add a0,a0,a1
            beqz a0,1f
            li t0,1
            li a5,1
            ret
        1:  li t0,2
            li a5,2
            ret
        site_end:
    """, ("site",))
    fn = functions["site"]
    block = fn.basic_blocks[0]
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(riscv, "_GPU_MIN_BLOCKS_PER_FUNCTION", 1)
    monkeypatch.setattr(riscv, "_GPU_MIN_LINK_BATCH_BLOCKS", 1)

    def solve(rows, offsets):
        assert list(offsets) == [0, 3]
        assert list(rows) == [0, 0, 2, 1, 2, 1, -1, -1, 2, 1, -1, -1]
        return bytes([2, 2, 2]) if fallback else bytes([0, 1, 1])

    monkeypatch.setattr(gpu, "riscv_link_liveness", solve)
    up.isa.prepare_outline_liveness([fn])
    assert up.isa._outline_liveness[id(fn)][1] == live_block_exits(fn, up.isa._definitely_writes_link)
    assert up.isa.outline_link_mask(fn, block, block.instructions, 0, 1) == (1 << 5 | 1 << 15)


def test_nested_callee_proves_different_links_per_path(fixture_builder):
    _, up, functions = fixture_builder("""
        site: add a0,a0,a1
            mv t2,ra
            jal ra,middle
            li t6,1
            mv ra,t2
            ret
        site_end:
        middle: mv t3,ra
            jal ra,leaf
            mv ra,t3
            ret
        middle_end:
        leaf: beqz a0,1f
            li t0,1
            ret
        1:  li t0,2
            add a0,a0,t5
            ret
        leaf_end:
    """, ("site", "middle", "leaf"))
    fn = functions["site"]
    block, = fn.basic_blocks
    with up.isa.outline_context(list(functions.values())):
        mask = up.isa.outline_link_mask(fn, block, block.instructions, 0, 1)
        # t2 and t3 are overwritten by the link saves. t6 passes unchanged
        # through both callees before the continuation overwrites it.
        assert mask == sum(1 << i for i in (5, 7, 28, 31))


def test_link_after_reordering(fixture_builder):
    _, up, functions = fixture_builder("""
        site: addi a0,a0,1
            li a5,7
            addi t0,t0,3
            ret
        site_end:
    """, ("site",))
    fn = functions["site"]
    block, = fn.basic_blocks
    first, write, last, ret = block.instructions
    assert up.isa.outline_link_mask(fn, block, [first, last, write, ret], 0, 2) == 1 << 15
    assert not up.isa.outline_link_mask(fn, block, [write, first, last, ret], 1, 2)


def test_alternate_call_rejects_unencodable_placement(fixture_builder):
    _, uplifter, _ = fixture_builder("nop", ())
    isa = uplifter.isa
    call = isa.make_call_instruction()
    assert isa.can_encode(call, 0x1000)
    with pytest.raises(ValueError):
        isa.set_instruction_target(call, Address.absolute(0x100000))
    with pytest.raises(ValueError):
        isa.set_instruction_target(call, Address.absolute(3))


@pytest.mark.parametrize("start,gap", [(0, 0x310000), (0x100000, 0x310000), (0x100000, 0x1f0000)])
def test_relink_skips_impossible_placements(fixture_builder, monkeypatch, start, gap):
    body = """
        addi a0,a0,1
        addi a1,a1,2
        addi a2,a2,3
        addi a3,a3,4
        li t0,7
        jalr zero,ra,0
    """
    image, uplifter, _ = fixture_builder(
        f".org {start:#x}\nleft:\n{body}\nleft_end:\n"
        f".org {start + gap:#x}\nright:\n{body}\nright_end:\n",
        ("left", "right"),
    )
    result = outliner.extract_instruction_regions(image, uplifter, uplifter.isa)
    assert result is not None and result.plans

    def unexpected_placement(*args):
        pytest.fail("the source extents cannot share any call target")

    monkeypatch.setattr(outliner, "_place_targets", unexpected_placement)
    before = image.image_bytes()
    result = outliner.relink_in_instructions(image, uplifter, uplifter.isa, result, [])
    assert not result.selected_matches
    assert not result.free_space
    assert image.image_bytes() == before


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.usefixtures("call_outlining")
def test_relink_can_place_a_shared_target_across_address_wrap(tmp_path, xlen):
    body = bytes.fromhex("13051500 93852500 13063600 93864600 93020000 67800000")
    path = tmp_path / "wrap.bin"
    path.write_bytes(body * 2 + bytes(128))
    low, high, spare = 0x2000, (1 << xlen) - 0x2000, 0x1000
    image = RawBinary(path, [
        Region(low, 0, len(body), 5), Region(high, len(body), len(body), 5),
        Region(spare, 2 * len(body), 128, 5),
    ])
    uplifter = Uplifter(f"riscv{xlen}", image)
    for name, address in (("low", low), ("high", high)):
        uplifter.uplift_function(Function(name, image.virtual_to_file(address), address, len(body)))

    free = [FreeSpace(Address.absolute(spare), 128, "test")]
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, free)
    assert result is not None and len(result.selected_matches) == 1
    for address in (low, high):
        assert uplifter.isa.decode_flows(image, address).flows_to[0] == Address.absolute(spare)


@pytest.mark.parametrize("xlen,op", [(32, "sh1add"), (64, "sh1add"), (64, "sh1add.uw")])
def test_zba_indirect_call_retains_callee_without_liveness_assumptions(tmp_path, xlen, op):
    obj = assemble(tmp_path, xlen, f"""
        .option norvc
        lui t0,0x30
        li t1,128
        {op} t0,t1,t0
        jalr ra,32(t0)
        ret
    """, "_zba")
    path = tmp_path / "call.bin"
    binutils("objcopy", "-O", "binary", "-j", ".text", str(obj), str(path))
    image = RawBinary(path, [Region(0x2000, 0, 20, 5)])
    image.riscv_march = f"rv{xlen}i_zba"
    up = Uplifter(f"riscv{xlen}", image)
    fn = Function("subject", 0, 0x2000, 20)
    up.uplift_function(fn)
    call = fn.basic_blocks[0].instructions[3]
    assert list(call_targets.indirect_targets([fn], xlen)) == [(call, 0x30120)]
    assert not list(call_targets.indirect_targets([fn], xlen, for_liveness=True))


@pytest.mark.usefixtures("call_outlining")
@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("hint", ["", ".4byte 0x00200033", ".2byte 0x900a"], ids=["none", "ntl.p1", "c.ntl.p1"])
def test_zihintntl_outline_context(tmp_path: Path, bits: int, hint: str) -> None:
    """An actual hint protects its consumer. An unrelated vector instruction stays in place."""
    names = ("first", "second", "third")
    source = """
        .option norvc
        .global _start
    _start:
        addi sp,sp,-16
        sw zero,0(sp)
        vsetivli zero,1,e8,m1,ta,ma
        vmv.v.i v8,0
        vmv.v.i v24,2
        li a0,0
        jal ra,first
        jal ra,second
        jal ra,third
        li a7,93
        ecall
    spare:
        .zero 128
    """
    for i, name in enumerate(names):
        source += f"""
        {name}:
            vadd.vv v8,v8,v24
            {hint}
            lw a1,0(sp)
            add a0,a0,a1
            {_BODY}
            li t0,{i}
            vmv.x.s t1,v8
            add a0,a0,t1
            ret
        {name}_end:
        """
    original, output = tmp_path / "original", tmp_path / "rewritten"
    obj = assemble(tmp_path, bits, source, "v")
    binutils("ld", "-m", f"elf{bits}lriscv", "--no-relax", "-o", str(original), str(obj))
    image = Binary(original)
    # Older assemblers can emit the HINT words without naming the extension.
    image.riscv_march = f"rv{bits}gcv_zihintntl"
    up = Uplifter(f"riscv{bits}", image)
    functions = []
    for name in names:
        start = image.symbol_address(name)
        end = image.symbol_address(name + "_end")
        assert start is not None and end is not None
        fn = Function(name, image.virtual_to_file(start), start, end - start)
        up.uplift_function(fn)
        assert up.isa.tail_context(fn) is (not hint)
        assert (up.isa._outline_exits(fn) is not None) is (not hint)
        functions.append(fn)
    space = [FreeSpace(Address.absolute(image.symbol_address("spare")), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    if hint:
        assert not result.selected_matches
        assert image.image_bytes() == original.read_bytes()
    else:
        shared, = result.extracted_instructions
        before = Binary(original)
        for fn in functions:
            assert image.read(fn.start_address, 4) == before.read(fn.start_address, 4)
            call = fn.basic_blocks[0].instructions[1]
            assert call.type is InstructionType.OUTLINE_RESULT_CALL
            assert call.flows_to[0] == shared.start_location
    image.write_to_disk(output)
    for path in (original, output):
        command = _qemu_command(path, bits)
        command[-1:-1] = ["-cpu", f"rv{bits},v=true"]
        # The three vector results 2, 4 and 6 feed the scalar accumulations.
        assert subprocess.run(command, timeout=10).returncode == 134


def test_zicfilp_outline_link_selection(fixture_builder):
    image, up, functions = fixture_builder("""
        subject: add a0,a0,a1
        li t1,2
        li t2,3
        ret
        subject_end:
    """, ("subject",))
    fn = functions["subject"]
    block = fn.basic_blocks[0]
    image.riscv_march = f"rv{up.isa.xlen}ic_zicfilp"
    protected = Uplifter(up.isa.name, image).isa
    for isa, mask in [(up.isa, (1 << 6) | (1 << 7)), (protected, 1 << 7)]:
        assert isa.outline_link_mask(fn, block, block.instructions, 0, 1) == mask
        assert isa.contiguous_outline_links(fn, block)(0, 1) == [mask]
        assert isa.make_return_instruction(7)
    with pytest.raises(ValueError):
        protected.make_return_instruction(6)
    with pytest.raises(ValueError):
        protected.make_call_instruction(6)
