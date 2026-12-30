"""Check direct patch discovery, site safety, link diagnostics and placement through recr."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from binary.elf import ELF
from binary.raw import RawBinary, Region
from binary.unwind import UnwindInfo
from ir import Address, BasicBlock, Function, Instruction, InstructionType
from isa import DecodedFlow, create_isa
from parsers.base import ParseResult
import recr
from recompiler import patch_sites
from recompiler.assembly_patches import Binding, read_bindings
from recompiler.exports import Exports, Segment
from recompiler.patch_x86 import check_reads, validate_handler
from recompiler.placement import Relocation, Symbol
from recompiler.raw import read_raw_input
from recompiler.target import X86_64
from test.test_patch_x86 import _handler
from test.test_recr_modes import firmware


def test_binding_syntax(tmp_path: Path) -> None:
    path = tmp_path / "a.re.s"
    body = b'.type test, @function\n.ascii "@{name}"\n# @{comment}\n'
    path.write_bytes(body)
    assert read_bindings(path) == ((), None)
    path.write_bytes(b'/* comment\n@{ignored}\n*/  @{func} -> first expect "89 f8" /* inline */\n'
                     b'@{0xABC} -> second\n' + body)
    bindings, assembly = read_bindings(path)
    assert [(b.line, b.selector, b.handler, b.expect) for b in bindings] == [
        (3, "func", "first", b"\x89\xf8"), (4, "0xABC", "second", None),
    ]
    assert assembly.count(b"\n") == path.read_bytes().count(b"\n")
    assert assembly.endswith(body) and b"/* inline */" in assembly and b"@{func}" not in assembly


def _reject(firmware: Path, capsys: pytest.CaptureFixture[str], code: str, diagnostic: str, c: str = "") -> None:
    root = firmware.parent
    source = root / "test.re.s"
    source.write_text(code)
    args = [str(firmware), str(source), "--codezipless"]
    if c:
        hook = root / "test.re.c"
        hook.write_text(c)
        args.insert(1, str(hook))
    outputs = []
    for option in ("-o", "-r", "-p", "--yolopatchstream"):
        output = root / f"previous{option}"
        output.write_text(option)
        args.extend([option, str(output)])
        outputs.append((output, option))
    assert recr.main(args) == 1
    assert diagnostic in capsys.readouterr().err
    assert all(path.read_text() == before for path, before in outputs)


_BINDING = "@{original} -> adjust\n"
_PATCH = _BINDING + _handler()


@pytest.mark.parametrize(("code", "diagnostic"), [
    ('@{original} -> adjust expect "xx"', "test.re.s:1: expected"),
    ('.text\n' + _PATCH, "test.re.s:2: assembly patch bindings must precede"),
    ('@{unknown} -> adjust\n', "undefined exported symbol"),
    ('@{counter} -> adjust\n', "data symbol"),
    ('@{0x400100} -> adjust\n', "one contiguous function"),
    ('@{0x40003c} -> adjust\n', "control flow"),
    ('@{original} -> adjust expect "90"\n' + _handler(), "expected 90 at 0x400000, found 90 90 90 90 90"),
    (_BINDING + _PATCH, "duplicate handler"),
    ('@{original} -> __recr_resume_adjust\n', "reserved or conflicting"),
    ('@{0x400004} -> another\n' + _PATCH + _handler("another"), "overlaps"),
    (_PATCH.replace(".globl", ".weak"), "global function"),
    (_PATCH.replace(".type adjust, @function", ""), "global function"),
    (_PATCH.replace(".size adjust, .-adjust", ".size adjust, 0"), "global function"),
    (_PATCH.replace(".size adjust, .-adjust", ".size adjust, 9000"), "fit inside executable"),
    (_BINDING + _handler("other"), "definition in its own"),
    (_PATCH + "\n__recr_resume_adjust: ret", "cannot define reserved"),
    (_PATCH.replace("resume_adjust", "resume_wrong"), "unknown or redefined"),
    (_PATCH.replace("jmp __recr_resume_adjust", "ret"), "must jump once"),
    (_PATCH.replace("jmp ", "call "), "final direct rel32"),
    (_PATCH.replace("jmp ", "jmp __recr_resume_adjust\n    jmp "), "must jump once"),
    (_PATCH.replace("resume_adjust", "resume_adjust+1"), "final direct rel32"),
    (_PATCH.replace("jmp ", "ret\n    jmp "), "straight-line"),
    (_PATCH.replace("jmp ", ".byte 0x0f\n    jmp "), "invalid instruction before"),
    (_PATCH.replace("jmp ", "jmp *%rax\n    jmp "), "straight-line"),
    (_PATCH.replace("jmp ", "lea adjust(%rip), %rax\n    jmp "), "cannot be called or referenced"),
    (_PATCH.replace("jmp ", "lea __recr_resume_adjust(%rip), %rax\n    jmp "), "must jump once"),
    (_PATCH.replace("jmp ", ".reloc .+1, R_X86_64_PC32, original\n    jmp "), "conflicting continuation"),
    (_PATCH.replace(".size adjust", "nop\n    .size adjust"), "final direct rel32"),
])
def test_rejected_binding(firmware: Path, capsys: pytest.CaptureFixture[str], code: str, diagnostic: str) -> None:
    _reject(firmware, capsys, code, diagnostic)


def test_c_hook_conflict(firmware: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _reject(firmware, capsys, _PATCH, "conflicts with a C hook", "int @original(int x) { return x; }")


def test_owner_cannot_be_freed(firmware: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = yaml.safe_load(firmware.read_text())
    doc["freed"].append(dict(address=0x400030, length=8, permissions="rx"))
    firmware.write_text(yaml.safe_dump(doc))
    _reject(firmware, capsys, _PATCH, "overlaps protected function")


@pytest.mark.parametrize(("offset", "data", "error"), [
    (0, "e8 3b 00 00 00", "control flow"),
    (0, "0f 31", "unsupported x86 instruction"),
    (0, "fb", "interrupt shadow"),
    (0, "8b 05 fa ff ff ff", "RIP-relative reference"),
    (64, "8b 05 b8 ff ff ff", "RIP-relative reference"),
    (64, "8b 04 25 ff ff 3f 00", "absolute read"),
    (64, "0f 18 04 25 00 00 40 00", "absolute read"),  # PREFETCHNTA uses the address.
    (64, "0f 1f 04 25 01 00 40 00", "pointer at"),  # Independent pointer into the window.
    (64, "01 00 40 00", "pointer at"),
    (64, "e9 bc ff ff ff", "enters displaced bytes"),
])
def test_unsafe_window(firmware: Path, capsys: pytest.CaptureFixture[str], offset: int, data: str, error: str) -> None:
    path = firmware.with_name("image.bin")
    image = bytearray(path.read_bytes())
    code = bytes.fromhex(data)
    image[offset:offset + len(code)] = code
    path.write_bytes(image)
    _reject(firmware, capsys, _PATCH, error)


@pytest.mark.parametrize("isa,raw", [
    ("x86_64", "0f1f05 00000080"),      # An actual RIP operand could not move forward.
    ("x86_64", "660f1f05 80000000"),    # The apparent RIP target is inside the only free range.
    ("x86_64", "670f1f05 80000000"),    # Same apparent address via EIP.
    ("x86_64", "0f1f0425 00004000"),    # No-base SIB at the first overwritten byte.
    ("x86", "0f1f05 00004000"),         # IA-32 disp32 is absolute.
    ("x86", "660f1f0425 80004000"),     # Absolute SIB at the free range.
])
def test_modrm_nop_replay(
    firmware: Path, capsys: pytest.CaptureFixture[str], isa: str, raw: str,
) -> None:
    """Intel SDM vol. 2B NOP. No reference, read or displacement fixup is needed."""
    image, source, output = (firmware.with_name(f) for f in ("image.bin", "a.re.s", "patched"))
    doc = yaml.safe_load(firmware.read_text())
    doc["isa"] = isa
    firmware.write_text(yaml.safe_dump(doc))
    nop = bytes.fromhex(raw)
    image.write_bytes(nop + image.read_bytes()[len(nop):])
    source.write_text(_BINDING + _handler(body=""))
    args = [str(firmware), str(source), "--codezipless", "-o", str(output)]
    assert recr.main(["--plan", *args]) == 0
    patch, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert patch["resume_address"] == 0x400000 + len(nop)
    # Only the five-byte return jump and the image address width limit placement.
    last = 2**32 - len(nop) - 5 if isa == "x86" else 0x400000 + 2**31 - 5
    assert patch["trampoline_bounds"] == [0, last]
    assert recr.main(args) == 0
    offset = patch["trampoline_address"] - 0x400000
    assert offset >= 128
    assert output.read_bytes()[offset:offset + len(nop)] == nop


@pytest.mark.parametrize("opcode", ["0f1805", "0f1835", "0f183d", "0f0d0d", "0f1c05", "8d05", "8b05"])
def test_patch_owner_address_consumers(
    firmware: Path, capsys: pytest.CaptureFixture[str], opcode: str,
) -> None:
    """PREFETCH, PREFETCHIT, PREFETCHW, CLDEMOTE, LEA and MOV address the start of the free range."""
    image = firmware.with_name("image.bin")
    head = bytes.fromhex(opcode)
    # Outside the displaced window so only the owner scan sees the operand.
    code = head + (128 - 8 - len(head) - 4).to_bytes(4, "little")
    image.write_bytes(b"\x90" * 8 + code + image.read_bytes()[8 + len(code):])
    _reject(firmware, capsys, _PATCH, "overlaps data referenced by an assembly patch owner at 0x400080")


@pytest.mark.parametrize("opcode,kind,size", [
    ("0f1f0425", None, 0), ("0f1f0425", InstructionType.NOP, 1),
    ("0f1f0425", InstructionType.ARITHMETIC, 8), ("8b0425", InstructionType.NOP, 7),
], ids=["undecodable", "shorter", "isa-not-nop", "capstone-not-nop"])
def test_speculative_nop_requires_agreement(
    firmware: Path, monkeypatch: pytest.MonkeyPatch, opcode: str, kind: InstructionType | None, size: int,
) -> None:
    """Keep the conservative read unless the ISA and Capstone agree on the exact NOP."""
    base = 0x400000
    raw = bytes.fromhex(opcode + "00004000")
    image = read_raw_input(firmware).binary
    image.write(base, raw)
    isa = create_isa("x86_64")
    site = SimpleNamespace(start=base, target=X86_64, binding=SimpleNamespace(label="test"))

    def disagreement(data: bytes, address: int) -> DecodedFlow | None:
        assert data == raw and address == base
        return None if kind is None else DecodedFlow(base, size, kind, (Address.absolute(base + size),))

    monkeypatch.setattr(isa._sleigher, "parse_flow", disagreement)
    with pytest.raises(ValueError, match="absolute read from 0x400000 overlaps 0x400000"):
        check_reads(image, isa, base, base + len(raw), {base: site})


def test_adjacent_sites_and_boundaries(firmware: Path, capsys: pytest.CaptureFixture[str]) -> None:
    image, source, output = (firmware.with_name(f) for f in ("image.bin", "a.re.s", "patched"))
    prefix = bytes.fromhex("f3 0f 1e fa b8 04 00 00 00")
    image.write_bytes(prefix + image.read_bytes()[len(prefix):])
    source.write_text("@{0x400009} -> second\n" + _PATCH + _handler("second"))
    args = [str(firmware), str(source), "--codezipless", "-o", str(output)]
    assert recr.main(["--plan", *args]) == 0
    second, first = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert first["requested_address"] == 0x400000 and first["patch_address"] == 0x400004
    assert first["resume_address"] == second["patch_address"] == 0x400009
    assert recr.main(args) == 0
    assert output.read_bytes()[:4] == prefix[:4]
    assert output.read_bytes()[4:10:5] == b"\xe9\xe9"
    _reject(firmware, capsys, _PATCH.replace("original", "0x400005"), "not an instruction boundary")
    _reject(firmware, capsys, _PATCH.replace("original", "0x400003"), "protected prefix")


def test_jump_destination() -> None:
    relocation = Relocation(1, 4, Symbol("__recr_resume_adjust", "SHN_UNDEF", 0), -4)
    code = X86_64.jump(0x100, 0x200)
    validate_handler(code, 0x100, relocation, X86_64, 0x200)
    with pytest.raises(ValueError, match="incorrect continuation"):
        validate_handler(code, 0x100, relocation, X86_64, 0x201)
    with pytest.raises(ValueError, match="final direct"):
        validate_handler(code, 0x100, replace(relocation, kind=10), X86_64, None)
    with pytest.raises(ValueError, match="final direct"):
        validate_handler(code, 0x100, replace(relocation, offset=0), X86_64, None)


def test_retry_placement(firmware: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The first slot fits the trampoline but lies out of reach of the only
    # possible handler. The second slot reaches both the handler and the site.
    base = 0x90000000
    doc = yaml.safe_load(firmware.read_text())
    doc["functions"] = {"original": dict(start_address=base, length=64)}
    doc.pop("symbols")
    doc["regions"] = [dict(start_address=base, file_offset=0, length=64)]
    doc["freed"] = []
    for address, offset, length in [(0x20000000, 64, 10), (0xE0000000, 80, 11), (0xF0000000, 96, 16)]:
        doc["regions"].append(dict(start_address=address, file_offset=offset, length=length))
        doc["freed"].append(dict(address=address, length=length, permissions="rx"))
    firmware.write_text(yaml.safe_dump(doc))
    source = firmware.with_name("a.re.s")
    source.write_text(_BINDING + _handler(body=".fill 11, 1, 0x90"))
    assert recr.main(["--plan", str(firmware), str(source), "--codezipless"]) == 0
    item, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert item["handler_address"] == 0xF0000000
    assert item["trampoline_address"] == 0xE0000000
    del doc["freed"][1]
    firmware.write_text(yaml.safe_dump(doc))
    _reject(firmware, capsys, source.read_text(), "no contiguous placement")


def test_site_metadata(firmware: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = yaml.safe_load(firmware.read_text())
    doc["symbols"]["label"] = dict(address=0x400001, declaration="extern int label;")
    firmware.write_text(yaml.safe_dump(doc))
    _reject(firmware, capsys, _PATCH, "symbol or reference")
    doc["symbols"]["label"]["address"] = 0x400005
    firmware.write_text(yaml.safe_dump(doc))
    source = firmware.with_name("good.re.s")
    source.write_text(_PATCH)
    assert recr.main(["--plan", str(firmware), str(source), "--codezipless"]) == 0


def test_compaction_guard(firmware: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    def changed(*args, **kwargs):
        assert (0x400040, 0x400080) in kwargs["preserved_ranges"]
        assert 0x400040 in args[3]
        args[2].binary.write(0x400040, b"\xcc")
        return {"freed": []}, []

    monkeypatch.setattr(recr, "_compact", changed)
    source = firmware.with_name("a.re.s")
    source.write_text(_PATCH.replace("original", "spare"))
    assert recr.main(["--plan", str(firmware), str(source)]) == 1
    assert "original bytes changed" in capsys.readouterr().err


@pytest.mark.parametrize("code, diagnostic", [
    (_PATCH.replace(".size adjust", ".globl alias\n.set alias, adjust\n.size adjust"), "alias"),
    (_PATCH.replace("adjust:", "call .Lhandler\nret\n.Lhandler:\nadjust:"), "handler-only"),
    (_PATCH.replace(".text.adjust", ".eh_frame"), "retained executable"),
])
def test_handler_section(firmware: Path, capsys: pytest.CaptureFixture[str], code: str, diagnostic: str) -> None:
    _reject(firmware, capsys, code, diagnostic)


@pytest.mark.parametrize("pad", [b"", bytes.fromhex("f3660f1efa")], ids=["plain", "endbr"])
def test_owner_read_preserved(firmware: Path, capsys: pytest.CaptureFixture[str], pad: bytes) -> None:
    image, source, output = (firmware.with_name(f) for f in ("image.bin", "a.re.s", "patched"))
    doc = yaml.safe_load(firmware.read_text())
    doc["functions"]["original"]["length"] = 32
    firmware.write_text(yaml.safe_dump(doc))
    data = bytearray(image.read_bytes())
    # MOVZX reads spare using the RIP following the seven-byte load.
    # A prefixed landing pad never masks this read in the owner scan.
    data[:len(pad) + 7] = pad + bytes.fromhex("0f b6 05") + (64 - len(pad) - 7).to_bytes(4, "little")
    data[31] = 0xc3
    image.write_bytes(data)
    source.write_text(_BINDING + _handler(body=""))
    for _ in range(2):
        assert recr.main([str(firmware), str(source), "-o", str(output)]) == 0
        assert output.read_bytes().startswith(pad + b"\xe9")
        assert output.read_bytes()[64:128] == data[64:128]
    doc["freed"].append(dict(address=0x400040, length=16, permissions="rx"))
    firmware.write_text(yaml.safe_dump(doc))
    _reject(firmware, capsys, source.read_text(), "overlaps data referenced")


def test_owner_and_metadata(tmp_path: Path) -> None:
    owner = Function("function", 0, 0x1000, 20)
    parsed = ParseResult("x86_64", functions=[owner])
    exports = Exports({}, {}, {}, [Segment(0x1000, 20, 20, 5)], set())
    assert patch_sites._owner(0x1000, parsed, exports) is owner
    with pytest.raises(ValueError, match="executable memory"):
        patch_sites._owner(0x1000, parsed, replace(exports, segments=[]))
    with pytest.raises(ValueError, match="overlaps"):
        patch_sites._owner(0x1000, replace(parsed, skipped_ranges=[(0x1010, 0x1014, "other")]), exports)
    with pytest.raises(ValueError, match="import stub"):
        patch_sites._owner(0x1000, parsed, replace(exports, plt_hooks={("function", 0x1000): Mock()}))

    image = Mock(spec=ELF, overlapping_loads=[], unwind_info=UnwindInfo(()))
    image.loader_metadata = SimpleNamespace(ranges=(), targets=())
    site = patch_sites.Site(Binding(tmp_path / "x.re.s", 1, "function", "adjust", None), owner, 0x1000, X86_64,
                            (Instruction(bytes.fromhex("b801000000"), InstructionType.ARITHMETIC, 5, 0x1000),))
    isa = create_isa("x86_64")

    def check() -> None:
        patch_sites._check_site(image, parsed, exports, site, isa, set())

    for kind in ("read", "write", "incomplete Ghidra reference", "XML memory reference"):
        exports.reference_details[site.start] = [(None, kind)]
        with pytest.raises(ValueError, match="first overwritten byte"):
            check()
    exports.reference_details[site.start] = [(0x1100, "unconditional call"), (None, "manifest entry")]
    check()
    parsed.switch_case_ranges = [(0x1004, 0x1005)]
    with pytest.raises(ValueError, match="switch case"):
        check()
    parsed.switch_case_ranges = [(0x1005, 0x1006)]
    image.overlapping_loads = [SimpleNamespace(virtual_address=0x1004, memory_size=32)]
    with pytest.raises(ValueError, match="shared ELF"):
        check()
    image.overlapping_loads = []
    image.unwind_info = UnwindInfo(None)
    with pytest.raises(ValueError, match="unwind coverage"):
        check()
    image.unwind_info = UnwindInfo(((0x0f00, 0x1000),))
    image.loader_metadata.ranges = [(0x1004, 0x1005)]
    with pytest.raises(ValueError, match="loader bytes"):
        check()
    image.loader_metadata.ranges = [(0x1005, 0x1010)]
    image.loader_metadata.targets = [0x1001]
    with pytest.raises(ValueError, match="symbol or reference"):
        check()
    image.loader_metadata.targets = [0x1005]
    check()


def test_replay_window(firmware: Path) -> None:
    image = read_raw_input(firmware).binary
    base = 0x400000
    item = Instruction(bytes.fromhex("b801000000"), InstructionType.ARITHMETIC, 5, base,
                       flows_to=[Address.absolute(base + 5)])
    block = BasicBlock(Address.absolute(base), instructions=[item])
    function = Function("original", 0, base, 6, [block])
    lifter = SimpleNamespace(isa=create_isa("x86_64"))

    def window() -> tuple[Instruction, ...]:
        return patch_sites._window(image, function, base, X86_64, lifter)

    with pytest.raises(ValueError, match="verified successor"):
        window()
    block.instructions.append(Instruction(b"\xc3", InstructionType.RET, 1, base + 5))
    function.alignment_gaps = ((base + 4, base + 5),)
    with pytest.raises(ValueError, match="alignment gap"):
        window()
    function.alignment_gaps = ()
    assert window() == (item,)
    item.context_dependent = True
    with pytest.raises(ValueError, match="context-dependent"):
        window()
    item.context_dependent = False
    item.flows_to = [Address.absolute(base + 6)]
    with pytest.raises(ValueError, match="control flow"):
        window()


def test_riscv_partial_read(tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    # AUIPC t0, 0 followed by a load at t0 + 12. Only LD reaches byte 16.
    base = 0x400000
    site = SimpleNamespace(start=base + 16, end=base + 20, binding=SimpleNamespace(label="test"))
    for load in (0x00c2a303, 0x00c2b303):
        path.write_bytes(bytes.fromhex("97 02 00 00") + load.to_bytes(4, "little") + bytes(24))
        image = RawBinary(path, [Region(base, 0, 32, 5)])
        lifters = {"riscv64": SimpleNamespace(isa=create_isa("riscv64"))}
        if load == 0x00c2a303:
            patch_sites._scan(image, [site], lifters)
        else:
            with pytest.raises(ValueError, match="address reference"):
                patch_sites._scan(image, [site], lifters)


def test_pe_rejected(firmware: Path) -> None:
    raw = read_raw_input(firmware)
    target = replace(X86_64, pe_image_base=0x400000)
    exports = Exports({}, {}, {}, [], set(), target)
    binding = Binding(firmware, 1, "original", "adjust", None)
    with pytest.raises(ValueError, match="require ELF or raw"):
        patch_sites.resolve((binding,), raw.binary, raw.parsed, exports, {}, set())


def test_overlapping_handlers(firmware: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = _PATCH.replace("adjust:", ".global alias\n.type alias, @function\nalias:\nadjust:")
    code = code.replace(".size adjust", ".size alias, .-alias\n.size adjust")
    _reject(firmware, capsys, "@{spare} -> alias\n" + code, "overlaps another handler")


@pytest.mark.parametrize("transfer", ["entry", "continuation", "return", "rip"])
def test_x86_placement_limits(firmware: Path, capsys: pytest.CaptureFixture[str], transfer: str) -> None:
    site, span = 0x90000000, 1 << 31
    source = firmware.with_name("patch.re.s")
    source.write_text(_PATCH)
    doc = yaml.safe_load(firmware.read_text())
    doc["functions"] = {"original": dict(start_address=site, length=64)}
    doc.pop("symbols")
    if transfer == "rip":
        path = firmware.with_name("image.bin")
        path.write_bytes(bytes.fromhex("8b 05 00 00 00 40") + path.read_bytes()[6:])
    for beyond in (0, 1):
        handler, replay = site + span // 2, site + span // 2 + 64
        if transfer == "entry":
            handler = site + 5 + span - 1 + beyond
        elif transfer == "continuation":
            handler = site - span // 2
            replay = handler + 8 + span - 1 + beyond
        elif transfer == "return":
            replay = site - 5 + span + beyond
        else:
            handler = site - span // 4
            replay = site - span // 2 + 1 - beyond
        doc["regions"] = [dict(start_address=site, file_offset=0, length=64)]
        doc["freed"] = []
        for address, offset, size in ((handler, 64, 8), (replay, 80, 11 if transfer == "rip" else 10)):
            doc["regions"].append(dict(start_address=address, file_offset=offset, length=size))
            doc["freed"].append(dict(address=address, length=size, permissions="rx"))
        firmware.write_text(yaml.safe_dump(doc))
        if beyond:
            _reject(firmware, capsys, _PATCH, "cannot place assembly patches")
        else:
            assert recr.main(["--plan", str(firmware), str(source), "--codezipless"]) == 0
            item, = json.loads(capsys.readouterr().out)["assembly_patches"]
            assert item["handler_address"] == handler and item["trampoline_address"] == replay
