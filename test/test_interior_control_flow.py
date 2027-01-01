"""External control transfers must keep their destination functions intact."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest
import yaml

import recr
from binary.binary import Binary
from binary.raw import RawBinary, Region
from codezip import _protected_interiors, main
from ir import Address, Function, Reference
from isa import create_isa
from recompiler import compaction_cache
from recompiler.raw import read_raw_input
from test.test_recr_riscv import _qemu_command
from uplifter import Uplifter


@pytest.mark.parametrize("name", ["aarch64", "ppc64", "ppc64le"])
def test_local_code_read_and_address(tmp_path: Path, name: str) -> None:
    """Only the load observes a word of its function. Both instructions name it."""
    if name == "aarch64":
        # LDR W1,.+16; ADR X1,.+12; NOP; NOP; RET (DDI 0602).
        words = (0x18000081, 0x10000061, 0xd503201f, 0xd503201f, 0xd65f03c0)
    else:
        # PLBZ r3,16(0),1; PADDI r3,0,8,1; BLR (Power ISA v3.1C).
        words = (0x06100000, 0x88600010, 0x06100000, 0x38600008, 0x4e800020)
    order = "big" if name == "ppc64" else "little"
    path = tmp_path / "code"
    path.write_bytes(b"".join(word.to_bytes(4, order) for word in words))
    image = RawBinary(path, [Region(0x1000, 0, 20, 5)])
    up = Uplifter(name, image)
    fn = Function("reader", 0, 0x1000, 20)
    up.uplift_function(fn, require_terminator=True)
    up.build_xrefs()
    assert up.accessed_code == {0x1010}
    assert fn.incoming_references == [Reference(Address.absolute(0x1000), Address.absolute(0x1010))]
    assert _protected_interiors(up, {}) == {0x1000}


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("opcode", ["6640e9", "66400f80", "66400f8f", "664867e9", "6648e9"])
def test_long_mode_66h_caller(tmp_path: Path, capsys, listed: bool, opcode: str) -> None:
    """A caller at the ELF entry must have an unambiguous instruction boundary."""
    binary, export, output, receipt = (tmp_path / p for p in ("in", "in.yaml", "out", "receipt"))
    # Intel's rel32 reaches live+1. Without an effective REX.W the AMD
    # rel16 would reach 0x11f. Even when the decoder already rejects
    # the bytes, treating that as a generic miss can free live code.
    op = bytes.fromhex(opcode)
    length = len(op) + 4
    source = f"""
        .global _start
        _start: .byte {",".join(map(str, op))}
                .long live+1-.-4
        .org 0x120
        live:   nop
                mov $42,%edi
                mov $60,%eax
                syscall
                ret
        .org 0x150
        spare: ret
        .byte 0x66,0xe9,0x01,0,0,0
    """
    subprocess.run(["gcc", "-nostdlib", "-static", "-no-pie", "-Wl,-Ttext=0x410000,--build-id=none,-s",
                    "-x", "assembler", "-", "-o", binary], input=source, text=True, check=True)
    functions = dict(live=dict(start_address=0x410120, length=14, file_offset=-1),
                     spare=dict(start_address=0x410150, length=1, file_offset=-1))
    if listed:
        functions["caller"] = dict(start_address=0x410000, length=length, file_offset=-1)
    export.write_text(yaml.safe_dump(dict(isa="x86_64", functions=functions)))
    output.write_bytes(b"previous")
    receipt.write_bytes(b"previous receipt")
    assert Binary(binary).read(0x410000, length) == op + (0x121 - length).to_bytes(4, "little")
    result = main([str(binary), str(export), "-o", str(output), "-r", str(receipt)])
    message = capsys.readouterr().err
    if opcode != "6648e9":
        assert result == 1
        assert all(word in message for word in ("0x410000", "66H", "Intel", "AMD")), message
        assert (output.read_bytes(), receipt.read_bytes()) == (b"previous", b"previous receipt")
    else:
        assert result == 0, message
        assert "from 0x410000 to 0x410121" in message
        assert yaml.safe_load(receipt.read_text())["freed"] == [dict(address=0x410150, length=1, permissions="rx")]
        for path in (binary, output):
            assert subprocess.run([path], timeout=5).returncode == 42


@pytest.mark.parametrize("isa,transfer", [
    (isa, transfer) for isa in ("x86_64", "riscv32", "riscv64")
    for transfer in ("entry", "call", "jump", "non-tail", "lifted")
] + [(isa, kind) for isa in ("riscv32", "riscv64") for kind in ("jalr", "lui", "auipc", "tail")])
def test_external_control_flow(tmp_path: Path, capsys, isa: str, transfer: str) -> None:
    binary, export, output, receipt = (tmp_path / p for p in ("input", "in.yaml", "out", "receipt"))
    # Omit _start from the export for direct calls. The non-tail target precedes a
    # branch and cannot be discovered by scanning shared endings.
    target = "live" if transfer == "entry" else "live+4"
    jump = transfer in ("jump", "lifted", "tail")
    branch = transfer in ("non-tail", "jalr", "lui", "auipc")
    if isa == "x86_64":
        cc = ["gcc"]
        start = f"call {'bridge' if jump else target}\nmov %eax,%edi\nmov $60,%eax\nsyscall"
        bridge = f"jmp {target}" if jump else ""
        body = ".fill 4,1,0x90\nmov $42,%eax\n" + ("jmp done\n" if branch else "")
        length, spare = 10 + 2 * branch, 1
    else:
        bits = int(isa[-2:])
        cc = ["riscv64-linux-gnu-gcc", f"-march=rv{bits}i", "-mabi=ilp32" if bits == 32 else "-mabi=lp64",
              "-mno-relax"]
        start = f"jal ra,{'bridge' if jump else target}\nli a7,93\necall"
        if transfer == "jalr":
            start = "lui t0,0x410\nnop\njalr ra,0x124(t0)\nli a7,93\necall\nj ."
        if transfer == "lui":
            start = "lui t0,0x410\njalr ra,0x124(t0)\nli a7,93\necall\nj ."
        if transfer == "auipc":
            start = "call live+4\nli a7,93\necall"
        bridge = f"j {target}" if jump else ""
        if transfer == "tail":
            bridge = f"tail {target}"
        body = "nop\nli a0,42\n" + ("j done\n" if branch else "")
        length, spare = 12 + 4 * branch, 4
    source = f"""
        .global _start
        _start: {start}
        .org 0x40
        bridge: {bridge}
        .org 0x120
        live: {body}
        done: ret
        .org 0x150
        spare: ret
    """
    subprocess.run([*cc, "-nostdlib", "-static", "-no-pie", "-Wl,-Ttext=0x410000,--build-id=none,-s",
                    "-x", "assembler", "-", "-o", binary], input=source, text=True, check=True)
    functions = dict(live=dict(start_address=0x410120, length=length, file_offset=-1),
                     spare=dict(start_address=0x410150, length=spare, file_offset=-1))
    if transfer == "jalr":
        functions["caller"] = dict(start_address=0x410000, length=24, file_offset=-1)
    if transfer == "lifted":
        functions["bridge"] = dict(start_address=0x410040, length=5 if isa == "x86_64" else 4, file_offset=-1)
    if transfer == "tail":
        functions["bridge"] = dict(start_address=0x410040, length=8, file_offset=-1)
    export.write_text(yaml.safe_dump(dict(isa=isa, functions=functions)))
    args = [str(binary), str(export), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    message = capsys.readouterr().err
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [dict(address=0x410150, length=spare, permissions="rx")],
    }
    assert Binary(output).read(0x410120, length) == Binary(binary).read(0x410120, length)
    for path in (binary, output):
        command = [path] if isa == "x86_64" else _qemu_command(path, bits)
        assert subprocess.run(command, timeout=5).returncode == 42
    if transfer == "entry":
        assert "interior-control-flow" not in message
    else:
        assert message.count("[-Winterior-control-flow]") == 1
        assert "'live'" in message and "0x410120" in message and "0x410124" in message
        source_address = {
            "jump": 0x410040, "lifted": 0x410040, "tail": 0x410044,
            "jalr": 0x410008, "lui": 0x410004, "auipc": 0x410004,
        }.get(transfer, 0x410000)
        assert f"from {source_address:#x}" in message


def test_omitted_elf_constructor_calls_interior(tmp_path: Path, capsys) -> None:
    binary, export, output = (tmp_path / p for p in ("input", "in.yaml", "out"))
    source = """
        .section .init_array,"aw"
        .quad boot
        .data
        result: .long 0
        .text
        .global main
        main: mov result(%rip),%eax
              ret
        .section .example,"ax"
        boot: call live+1
              mov %eax,result(%rip)
              ret
        .org 0x20
        live: nop
              mov $42,%eax
              ret
        .section .note.GNU-stack,"",@progbits
    """
    subprocess.run(["gcc", "-no-pie", "-Wl,--section-start=.example=0x410000,-s", "-x", "assembler", "-", "-o", binary],
                   input=source, text=True, check=True)
    export.write_text(yaml.safe_dump(dict(isa="x86_64", functions={
        "live": dict(start_address=0x410020, length=7, file_offset=-1),
    })))
    assert 0x410000 in Binary(binary).loader_metadata.entry_points
    assert main([str(binary), str(export), "-o", str(output)]) == 0
    message = capsys.readouterr().err
    assert "from 0x410000 to 0x410021" in message and "[-Winterior-control-flow]" in message
    assert binary.read_bytes() == output.read_bytes()
    for path in (binary, output):
        assert subprocess.run([path], timeout=5).returncode == 42


@pytest.mark.parametrize("interior", [True, False])
def test_call_excludes_whole_function_from_outlining(tmp_path: Path, capsys, interior: bool) -> None:
    binary, export, output, receipt = (tmp_path / p for p in ("input", "in.yaml", "out", "receipt"))
    # The entry is independently live. A jump separates the target from the
    # repeated arithmetic so a tail-only veto would still allow extraction.
    source = f"""
        .global _start
        _start:
            call f0
            call f1
            call f2
            call {'inside' if interior else 'f0'}
            call {'inside' if interior else 'f0'}
            mov %eax,%edi
            mov $60,%eax
            syscall
    """
    for i in range(3):
        source += f"""
        f{i}:
            mov ${i},%eax
            .irp n,1,2,3,4,5,6,7,8,9,10
            add $\\n,%eax
            .endr
            jmp done{i}
        {'inside:' if i == 0 else ''}
        done{i}:
            mov ${42+i},%eax
            ret
        end{i}:
        """
    source += "spare: .fill 127,1,0x90\nret\n"
    subprocess.run(["gcc", "-nostdlib", "-static", "-no-pie", "-x", "assembler", "-", "-o", binary],
                   input=source, text=True, check=True)
    image = Binary(binary)
    sites = [image.symbol_address(f"f{i}") for i in range(3)]
    functions = {f"f{i}": dict(start_address=start, file_offset=-1, length=image.symbol_address(f"end{i}") - start)
                 for i, start in enumerate(sites)}
    functions["spare"] = dict(start_address=image.symbol_address("spare"), length=128, file_offset=-1)
    export.write_text(yaml.safe_dump(dict(isa="x86_64", functions=functions)))
    args = [str(binary), str(export), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    message = capsys.readouterr().err
    modified = {r["address"] for r in yaml.safe_load(receipt.read_text())["modified"]}
    assert modified == {*sites[int(interior):], image.symbol_address("spare")}
    assert message.count("[-Winterior-control-flow]") == int(interior)
    for path in (binary, output):
        assert subprocess.run([path], timeout=5).returncode == 42
    if interior:
        size = functions["f0"]["length"]
        assert Binary(output).read(sites[0], size) == image.read(sites[0], size)
        expected = output.read_bytes(), receipt.read_bytes()
        assert main([*args, "-Werror", "-Wno-interior-control-flow"]) == 0
        assert "interior-control-flow" not in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == expected
        output.write_bytes(b"previous")
        receipt.write_bytes(b"previous receipt")
        assert main([*args, "-Werror=interior-control-flow"]) == 1
        assert "[-Werror=interior-control-flow]" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == (b"previous", b"previous receipt")


@pytest.mark.parametrize("kind", [
    "call", "entry", "local", "pointer", "lea", "immediate", "unlisted-immediate", "data", "lifted-data", "split", "split-rx",
])
def test_only_external_transfers_add_interior_edges(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "raw"
    # The short jump inside live reaches its own RET.
    body = bytes.fromhex("90 eb00 c3")
    target = 0x1003
    call = bytes.fromhex("e8 faffffff")
    source = {
        "call": call + b"\xc3",
        "entry": bytes.fromhex("e8 f7ffffff c3"),
        "local": b"\xc3",
        "pointer": target.to_bytes(8, "little"),
        "lea": bytes.fromhex("488d05 f8ffffff c3"),
        "immediate": bytes.fromhex("48b8 e8 f8ffffff 000000 c3"),
        "unlisted-immediate": bytes.fromhex("48b8 e8 f8ffffff 000000 c3"),
        "data": call,
        "lifted-data": call + b"\xc3",
        "split": call,
        "split-rx": call,
    }[kind]
    path.write_bytes(body + source)
    regions = [Region(0x1000, 0, 4, 5)]
    if kind.startswith("split"):
        regions.extend([Region(0x1004, 4, 1, 5), Region(0x1005, 5, 4, 5 if kind == "split-rx" else 4)])
    else:
        regions.append(Region(0x1004, 4, len(source), 4 if kind.endswith("data") else 5))
    image = RawBinary(path, regions)
    image.entry_points = frozenset({0x1004})
    up = Uplifter("x86_64", image)
    live = Function("live", -1, 0x1000, len(body))
    up.uplift_function(live)
    if kind in ("call", "immediate", "lea", "lifted-data"):
        up.uplift_function(Function("caller", -1, 0x1004, len(source)))
    for _ in range(2):
        up.build_xrefs()
        destination = 0x1000 if kind == "entry" else target
        edge = Reference(Address.absolute(0x1004), Address.absolute(destination))
        expected = [edge] if kind in ("call", "entry", "split-rx") else []
        assert live.incoming_references == expected
        assert up.interior_control_flow == (set() if kind == "entry" else set(expected))


@pytest.mark.parametrize("isa", ["riscv32", "riscv64"])
@pytest.mark.parametrize("ending", [False, True])
def test_local_jalr_is_not_an_external_entry(tmp_path: Path, isa: str, ending: bool) -> None:
    # LUI t0,1 / JALR ra,offset(t0) / J +4 / ADDI / RET.
    jump = "e780c200" if ending else "e7808200"
    data = bytes.fromhex("b7120000" + jump + "6f004000 13051500 67800000")
    path = tmp_path / "raw"
    path.write_bytes(data)
    up = Uplifter(isa, RawBinary(path, [Region(0x1000, 0, len(data), 5)]))
    function = Function("caller", -1, 0x1000, len(data))
    up.uplift_function(function)
    up.build_xrefs()
    assert not up.interior_control_flow
    assert not _protected_interiors(up, {})
    assert [r.to.value for r in function.incoming_references if r.from_.value == 0x1004] == ([0x100c] if ending else [])


@pytest.mark.parametrize("isa", ["riscv32", "riscv64"])
@pytest.mark.parametrize("compressed", [False, True])
def test_unlisted_riscv_branch_boundary(tmp_path: Path, isa: str, compressed: bool) -> None:
    # The high half of a BNE in the RV32 outlining audit also decodes as
    # C.BEQZ with an unrelated target. With a 16-bit NOP it is a real branch.
    prefix = bytes.fromhex("0100" if compressed else "6390")
    caller = prefix + bytes.fromhex("49c7")
    body = bytes.fromhex("13000000 13051500 67800000")
    path = tmp_path / "raw"
    path.write_bytes(caller + body)
    image = RawBinary(path, [Region(0x11f98, 0, 4, 5), Region(0x12020, 4, len(body), 5)])
    image.entry_points = frozenset({0x11f98})
    up = Uplifter(isa, image)
    live = Function("live", -1, 0x12020, len(body))
    up.uplift_function(live)
    up.build_xrefs()
    edge = Reference(Address.absolute(0x11f9a), Address.absolute(0x12024))
    assert live.incoming_references == ([edge] if compressed else [])


@pytest.mark.parametrize("isa", ["riscv32", "riscv64"])
@pytest.mark.parametrize("kind", ["pair", "wrong-register", "zero", "shift", "unknown-base"])
def test_unlisted_jalr_needs_matching_base(tmp_path: Path, isa: str, kind: str) -> None:
    # Both paths can reach JALR. Only a path through LUI t0,1 followed by
    # JALR ra,0x25(t0) proves the masked destination 0x1024.
    upper = {"zero": "37100000", "shift": "93120000"}.get(kind, "b7120000")
    jump = {"zero": "e7005002", "wrong-register": "e7005302"}.get(kind, "e7805202")
    data = bytes.fromhex(upper + jump + "13000000 67800000")
    path = tmp_path / "raw"
    path.write_bytes(data)
    binary = RawBinary(path, [Region(0x1000, 0, 8, 5), Region(0x1020, 8, 8, 5)])
    binary.entry_points = frozenset({0x1004} if kind == "unknown-base" else {0x1000, 0x1004})
    up = Uplifter(isa, binary)
    live = Function("live", -1, 0x1020, 8)
    up.uplift_function(live)
    up.build_xrefs()
    edge = Reference(Address.absolute(0x1004), Address.absolute(0x1024))
    assert up.interior_control_flow == ({edge} if kind == "pair" else set())


@pytest.mark.parametrize("lifted", [False, True])
def test_mixed_arm_requires_known_caller_state(tmp_path: Path, lifted: bool) -> None:
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("00e0 00bf 7047"))  # B live+2 / NOP / BX LR
    binary = RawBinary(path, [Region(0x1000, 0, 6, 5)])
    binary.entry_points = frozenset({0x1000})
    up = Uplifter("armv7a_thumb", binary)
    if lifted:
        up.uplift_function(Function("caller", -1, 0x1000, 2, arm_state="armv7a_thumb"))
    up.uplift_function(Function("live", -1, 0x1002, 4, arm_state="armv7a_thumb"))
    up.build_xrefs(arm_decoder=create_isa("armv7a"))
    edge = Reference(Address.absolute(0x1000), Address.absolute(0x1004))
    assert up.interior_control_flow == ({edge} if lifted else set())


@pytest.mark.parametrize("root,noreturn", [(False, False), (True, True), (True, False)])
@pytest.mark.parametrize("isa,call,ret", [
    ("mips32", "0c000410 00000000", "03e00008 00000000"),  # JAL, NOP
    ("mips64le", "1004000c 00000000", "0800e003 00000000"),
    ("armv7a", "0e0000eb", "1eff2fe1"),
    ("armv7a_thumb", "00f01ef8", "7047"),
    ("riscv32", "ef000004", "67800000"),
    ("riscv64", "ef000004", "67800000"),
    ("x86", "e83b000000", "c3"),
    ("x86_64", "e83b000000", "c3"),
])
def test_unlisted_call_ends_at_entry(
    tmp_path: Path, isa: str, call: str, ret: str, root: bool, noreturn: bool,
) -> None:
    # Each call at 0x1000 targets 0x1040. An execution root distinguishes
    # its continuation from unrelated bytes before live.
    prefix, body = bytes.fromhex(call), bytes.fromhex(ret)
    path = tmp_path / "raw"
    path.write_bytes(prefix + body)
    binary = RawBinary(path, [Region(0x1000, 0, len(prefix) + len(body), 5)])
    if root:
        binary.entry_points = frozenset({0x1000})
    up = Uplifter(isa, binary, noreturn_entries=frozenset({0x1040}) if noreturn else frozenset())
    entry = 0x1000 + len(prefix)
    live = Function("live", -1, entry, len(body))
    up.uplift_function(live)
    ref = Reference(Address.absolute(0x1000), Address.absolute(entry))
    expected = [ref] if root and not noreturn else []
    if isa.startswith("riscv"):
        # The independent address scan also finds the link value from
        # JAL and its use by RET, even in bytes with no execution root.
        expected = [ref, Reference(ref.to, ref.to)]
    for _ in range(2):
        up.build_xrefs()
        assert live.incoming_references == expected
        assert not up.interior_control_flow


@pytest.mark.parametrize("call,slot,reachable", [
    (0x0c000410, 0x0000000c, True),  # A SYSCALL handler can bypass JAL.
    (0x0411000f, 0x0000000d, True),  # BAL, BREAK
    (0x0413000f, 0x7000003f, True),  # BGEZALL zero, SDBBP
    (0x0412000f, 0x0000000d, True),  # BLTZALL zero annuls BREAK and skips the callee.
    (0x0320f809, 0x00000000, True),  # JALR t9 has an unknown callee.
    (0x0411000f, 0x00000000, False),
    (0x0413000f, 0x00000000, False),
])
def test_unlisted_mips_noreturn_entry(tmp_path: Path, call: int, slot: int, reachable: bool) -> None:
    path = tmp_path / "raw"
    path.write_bytes(b"".join(w.to_bytes(4, "big") for w in (call, slot, 0x03e00008, 0)))
    image = RawBinary(path, [Region(0x1000, 0, 16, 5)])
    image.entry_points = frozenset({0x1000})
    up = Uplifter("mips32", image, noreturn_entries=frozenset({0x1040}))
    live = Function("live", -1, 0x1008, 8)
    up.uplift_function(live)
    up.build_xrefs()
    edge = Reference(Address.absolute(0x1000), Address.absolute(0x1008))
    assert live.incoming_references == ([edge] if reachable else [])
    assert not up.interior_control_flow


@pytest.mark.parametrize("at_end", [False, True])
@pytest.mark.parametrize("wide", [False, True])
def test_unlisted_mips_continuation_wrap(tmp_path: Path, wide: bool, at_end: bool) -> None:
    # BAL .-8 followed by BREAK. The PC + 8 continuation can be address zero.
    pc = (1 << (64 if wide else 32)) - 8 if at_end else 0x1000
    entry = 0 if at_end else pc + 8
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("0411fffd 0000000d 03e00008 00000000"))
    image = RawBinary(path, [Region(pc, 0, 8, 5), Region(entry, 8, 8, 5)])
    image.entry_points = frozenset({pc})
    up = Uplifter("mips64" if wide else "mips32", image, noreturn_entries=frozenset({pc - 8}))
    live = Function("live", -1, entry, 8)
    up.uplift_function(live)
    up.build_xrefs()
    assert Reference(Address.absolute(pc), Address.absolute(entry)) in live.incoming_references
    assert not up.interior_control_flow


@pytest.mark.parametrize("root,executable", [(False, True), (True, False), (True, True)])
def test_unlisted_fallthrough_into_entry(tmp_path: Path, root: bool, executable: bool) -> None:
    # The same NOP is alignment padding without a path from a code entry.
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("90 c3"))
    image = RawBinary(path, [Region(0x1000, 0, 1, 5 if executable else 4), Region(0x1001, 1, 1, 5)])
    if root:
        image.entry_points = frozenset({0x1000})
    up = Uplifter("x86_64", image)
    live = Function("live", -1, 0x1001, 1)
    up.uplift_function(live)
    up.build_xrefs()
    edge = Reference(Address.absolute(0x1000), Address.absolute(0x1001))
    assert live.incoming_references == ([edge] if root and executable else [])
    assert not up.interior_control_flow


@pytest.mark.parametrize("root", [False, True])
def test_unlisted_fallthrough_into_interior(tmp_path: Path, root: bool) -> None:
    # Starting at the preceding MOV consumes the NOPs as its immediate
    # and reaches the RET directly. At live's own entry all NOPs execute.
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("b8 90909090 c3"))
    image = RawBinary(path, [Region(0x1000, 0, 6, 5)])
    if root:
        image.entry_points = frozenset({0x1000})
    up = Uplifter("x86_64", image)
    live = Function("live", -1, 0x1001, 5)
    up.uplift_function(live)
    up.build_xrefs()
    edge = Reference(Address.absolute(0x1000), Address.absolute(0x1005))
    fetch = Reference(Address.absolute(0x1000), Address.absolute(0x1001))
    assert live.incoming_references == ([fetch, edge] if root else [])
    assert up.accessed_code == ({0x1001} if root else set())
    assert up.interior_control_flow == ({edge} if root else set())


@pytest.mark.parametrize("lifted", [False, True])
def test_noreturn_call_does_not_seed_inline_data(tmp_path: Path, lifted: bool) -> None:
    path = tmp_path / "raw"
    # The first call goes to a non-returning loop. The bytes immediately
    # after the call would otherwise decode as a call to live+1.
    data = bytes.fromhex("e8 06000000 e8 04000000 c3 ebfe 90c3")
    path.write_bytes(data)
    binary = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    binary.entry_points = frozenset({0x1000})
    up = Uplifter("x86_64", binary, noreturn_entries=frozenset({0x100b}))
    if lifted:
        up.uplift_function(Function("caller", -1, 0x1000, 5), require_terminator=True)
    live = Function("live", -1, 0x100d, 2)
    up.uplift_function(live)
    up.build_xrefs()
    assert not live.incoming_references


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("isa", ["ppc32", "armv7a", "cortex_m3"])
def test_noreturn_conditional_call_can_fall_through(tmp_path: Path, isa: str, conditional: bool) -> None:
    path = tmp_path / "raw"
    # A conditional BL can skip the call to a non-returning loop and
    # branch to the return within live. An unconditional BL cannot.
    if isa == "ppc32":
        call = "41820011" if conditional else "48000011"
        data = bytes.fromhex(call + "48000008 60000000 4e800020 48000000")
    elif isa == "armv7a":
        call = "0200000b" if conditional else "020000eb"
        data = bytes.fromhex(call + "000000ea 00f020e3 1eff2fe1 feffffea")
    else:
        predicate = "08bf" if conditional else "00bf"
        data = bytes.fromhex(predicate + "00f005f8 00e0 00bf7047 00000000 fee7")
    path.write_bytes(data)
    binary = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    binary.entry_points = frozenset({0x1000})
    up = Uplifter(isa, binary, noreturn_entries=frozenset({0x1010}))
    up.uplift_function(Function("live", -1, 0x1008, 4 if isa == "cortex_m3" else 8))
    up.build_xrefs()
    assert bool(up.interior_control_flow) == conditional


@pytest.mark.parametrize("mask", ["04bf", "08bf"])
def test_only_active_thumb_it_can_skip_noreturn_call(tmp_path: Path, mask: str) -> None:
    # ITT EQ covers both the NOP and BL. IT EQ ends before the BL.
    path = tmp_path / "raw"
    data = bytes.fromhex(mask + "00bf 00f004f8 00e0 00bf7047 0000 fee7")
    path.write_bytes(data)
    binary = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    binary.entry_points = frozenset({0x1000})
    up = Uplifter("cortex_m3", binary, noreturn_entries=frozenset({0x1010}))
    up.uplift_function(Function("live", -1, 0x100a, 4))
    up.build_xrefs()
    assert bool(up.interior_control_flow) == (mask == "04bf")


@pytest.mark.parametrize("isa", ["armv7a_thumb", "cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"])
@pytest.mark.parametrize("transfer", ["7047", "00e0", "00f008b8", "00f007f8"])
@pytest.mark.parametrize("prefix,skipped", [
    ("08bf", True),                            # IT EQ
    ("04bf 00bf", True),                       # ITT EQ
    ("06bf aff30080 00bf", True),              # ITTE EQ, NOP.W, NOP
    ("01bf aff30080 aff30080 aff30080", True),  # ITTTT EQ, three wide NOPs
    ("08bf 00bf", False),                      # IT EQ expires before the transfer
    ("e8bf", False),                           # IT AL always executes
    ("00bf", False),
])
def test_unlisted_thumb_it_transfer(
    tmp_path: Path, isa: str, transfer: str, prefix: str, skipped: bool,
) -> None:
    """Reach the transfer outside IT first, then reach it through the IT instruction."""
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex(prefix + transfer + "7047"))
    pc = 0x1000 + len(bytes.fromhex(prefix))
    entry = pc + len(bytes.fromhex(transfer))
    image = RawBinary(path, [Region(0x1000, 0, entry - 0x1000 + 2, 5)])
    image.entry_points = frozenset({0x1000, pc})
    # BL .+18 has a non-returning destination. Only a failed predicate reaches live.
    up = Uplifter(isa, image, noreturn_entries=frozenset({pc + 18}))
    live = Function("live", -1, entry, 2)
    up.uplift_function(live)
    edge = Reference(Address.absolute(pc), Address.absolute(entry))
    for _ in range(2):
        up.build_xrefs()
        assert live.incoming_references == ([edge] if skipped else [])
        assert not up.interior_control_flow


@pytest.mark.parametrize("root", [False, True])
@pytest.mark.parametrize("isa,raw,entries,width", [
    # The listed RETs occupy the immediate of MOV EAX,imm32.
    ("x86_64", "b8 c3c3c3c3 c3 c3", (1, 4, 6), 1),
    ("x86", "b8 c3c3c3c3 c3 c3", (1, 4, 6), 1),
    # The first listed BX LR is also the second half of MOVW.
    ("armv7a_thumb", "40f2 7047 7047 7047", (2, 6), 2),
    ("cortex_m3", "40f2 7047 7047 7047", (2, 6), 2),
])
def test_unlisted_instruction_overlap(
    tmp_path: Path, root: bool, isa: str, raw: str, entries: tuple[int, ...], width: int,
) -> None:
    path, manifest, rec, output = (tmp_path / name for name in ("raw", "raw.yaml", "empty.re.c", "out"))
    rec.write_text("")
    data = bytes.fromhex(raw)
    path.write_bytes(data)
    regions = [dict(start_address=0x1000, length=len(data), file_offset=0, permissions="rx")]
    functions = {f"f{off}": dict(start_address=0x1000 + off, length=width) for off in entries}
    points = [0x1000] if root else []
    manifest.write_text(yaml.safe_dump(dict(binary=path.name, isa=isa, functions=functions,
                                             regions=regions, entry_points=points)))
    expected = bytearray(data)
    for off in entries[-1:] if root else entries:
        expected[off:off + width] = b"\xff" * width
    assert recr.main([str(manifest), str(rec), "--cold-cache", "-o", str(output)]) == 0
    assert output.read_bytes() == expected
    image = read_raw_input(manifest).binary
    up = Uplifter(isa, image)
    for name, f in functions.items():
        up.uplift_function(Function(name, -1, f["start_address"], width))
    up.build_xrefs()
    assert _protected_interiors(up, {}) == ({0x1000 + off for off in entries[:-1]} if root else set())
    for loc, function in up.function_map.items():
        expected_refs = [Reference(Address.absolute(0x1000), loc)] if root and loc.value < 0x1005 else []
        assert function.incoming_references == expected_refs
    assert not up.interior_control_flow


@pytest.mark.parametrize("isa", ["x86_64", "mips32", "mips64le"])
def test_unlisted_instruction_fetch(tmp_path: Path, isa: str) -> None:
    """Protect each entry fetched as an immediate or as part of a branch bundle."""
    if isa == "x86_64":
        raw = bytes.fromhex("b8 c3c3c3c3 c3")
        entries = {1: 1, 2: 1, 4: 1, 5: 1}
        observed = {1, 2, 4}  # The return at +5 is reached normally.
    else:
        order = "little" if isa.endswith("le") else "big"
        raw = b"".join(w.to_bytes(4, order) for w in (0x08000404, 0, 0x03e00008, 0))
        entries = {4: 12}  # NOP at the entry also executes in the J delay slot.
        observed = {4}
    path = tmp_path / "raw"
    path.write_bytes(raw)
    image = RawBinary(path, [Region(0x1000, 0, len(raw), 5)])
    image.entry_points = frozenset({0x1000})
    up = Uplifter(isa, image)
    for off, size in entries.items():
        up.uplift_function(Function(f"f{off}", -1, 0x1000 + off, size))
    for _ in range(2):
        up.build_xrefs()
        assert up.accessed_code == {0x1000 + off for off in observed}
        assert _protected_interiors(up, {}) == up.accessed_code
        for loc, fn in up.function_map.items():
            assert fn.incoming_references == [Reference(Address.absolute(0x1000), loc)]


@pytest.mark.parametrize("prefix", ["e8bf", "e4bf aff30080", "e2bf 00bf 00bf", "e1bf 00bf aff30080 00bf"])
@pytest.mark.parametrize("transfer", ["7047", "00e0", "def3008f", "00f007f8"])
def test_listed_thumb_it_al(tmp_path: Path, prefix: str, transfer: str) -> None:
    """IT AL members stay in their IT block, but cannot skip their transfer."""
    path = tmp_path / "raw"
    raw = bytes.fromhex(prefix + transfer)
    path.write_bytes(raw)
    pc = 0x1000 + len(bytes.fromhex(prefix))
    image = RawBinary(path, [Region(0x1000, 0, len(raw), 5)])
    up = Uplifter("armv7a_thumb", image, noreturn_entries=frozenset({pc + 18}))
    fn = Function("live", -1, 0x1000, len(raw))
    up.uplift_function(fn, require_terminator=True)
    last = fn.basic_blocks[-1].instructions[-1]
    assert last.context_dependent
    assert up.extent_fallthrough(last) is None
    assert not up.isa.can_encode(last, pc + 32)


@pytest.mark.parametrize("base", [0xFFFFFFFA, 0xFFFFFFFC, 0xFFFFFFFE])
def test_unlisted_thumb_it_wrap(tmp_path: Path, base: int) -> None:
    """The IT, BX LR and its continuation may lie on opposite sides of zero."""
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("04bf 00bf 7047 7047"))
    split = (1 << 32) - base
    image = RawBinary(path, [Region(base, 0, split, 5), Region(0, split, 8 - split, 5)])
    image.entry_points = frozenset({base})
    up = Uplifter("armv7a_thumb", image)
    entry = (base + 6) & 0xFFFFFFFF
    live = Function("live", -1, entry, 2)
    up.uplift_function(live)
    up.build_xrefs()
    expected = Reference(Address.absolute((base + 4) & 0xFFFFFFFF), Address.absolute(entry))
    assert live.incoming_references == [expected]


@pytest.mark.parametrize("isa", ["armv7a_thumb", "cortex_m3"])
@pytest.mark.parametrize("transfer", ["7047", "00e0"])
def test_unlisted_thumb_it_cli(tmp_path: Path, isa: str, transfer: str) -> None:
    path, manifest, rec, output = (tmp_path / name for name in ("raw", "raw.yaml", "empty.re.c", "out"))
    rec.write_text("")
    doc = dict(binary=path.name, isa=isa, entry_points=[0x1001],
               functions=dict(live=dict(start_address=0x1004, length=2)),
               regions=[dict(start_address=0x1000, length=8, file_offset=0, permissions="rx")])
    manifest.write_text(yaml.safe_dump(doc))
    for prefix in ("00bf", "08bf"):
        path.write_bytes(bytes.fromhex(prefix + transfer + "7047 7047"))
        assert recr.main([str(manifest), str(rec), "--cold-cache", "-o", str(output)]) == 0
        assert output.read_bytes()[4:6] == (b"\x70\x47" if prefix == "08bf" else b"\xff\xff")


@pytest.mark.parametrize("prefix", ["08bf", "04bf 00bf", "e8bf"])
def test_unlisted_it_split_at_function(tmp_path: Path, capfd: pytest.CaptureFixture[str], prefix: str) -> None:
    path, manifest, rec, output, receipt = (tmp_path / name for name in ("raw", "raw.yaml", "empty.re.c", "out", "receipt"))
    rec.write_text("")
    data = bytes.fromhex(prefix + "7047 7047")
    path.write_bytes(data)
    entry = 0x1000 + len(data) - 4
    doc = dict(binary=path.name, isa="armv7a_thumb", entry_points=[0x1001],
               functions=dict(live=dict(start_address=entry, length=2)),
               regions=[dict(start_address=0x1000, length=len(data), file_offset=0, permissions="rx")])
    manifest.write_text(yaml.safe_dump(doc))
    output.write_bytes(b"previous")
    receipt.write_bytes(b"previous receipt")
    assert recr.main([str(manifest), str(rec), "--cold-cache", "-o", str(output), "-r", str(receipt)]) == 1
    assert f"inside a Thumb IT block at {entry:#x}" in capfd.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == (b"previous", b"previous receipt")


@pytest.mark.parametrize("listed", [False, True])
def test_thumbee_entry(tmp_path: Path, capfd: pytest.CaptureFixture[str], listed: bool) -> None:
    """The same successor bytes can mean something else after ENTERX."""
    path, manifest, rec, output, receipt = (tmp_path / name for name in ("raw", "raw.yaml", "empty.re.c", "out", "receipt"))
    rec.write_text("")
    live = dict(start_address=0x1000, length=6) if listed else dict(start_address=0x1004, length=2)
    doc = dict(binary=path.name, isa="armv7a_thumb", entry_points=[0x1001], functions=dict(live=live),
               regions=[dict(start_address=0x1000, length=6, file_offset=0, permissions="rx")])
    manifest.write_text(yaml.safe_dump(doc))
    args = [str(manifest), str(rec), "--cold-cache", "-o", str(output), "-r", str(receipt)]
    path.write_bytes(bytes.fromhex("bff30f8f 7047"))  # LEAVEX, BX LR
    assert recr.main(args) == 0, capfd.readouterr().err
    saved = output.read_bytes(), receipt.read_bytes()
    assert saved[0] == path.read_bytes()
    path.write_bytes(bytes.fromhex("bff31f8f 7047"))  # ENTERX, ThumbEE stream
    assert recr.main(args) == 1
    assert "ThumbEE" in capfd.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == saved
    if not listed:
        # An instruction-sized bit pattern in padding has no execution state.
        manifest.write_text(yaml.safe_dump(dict(doc, entry_points=[0x1005])))
        assert recr.main(args) == 0, capfd.readouterr().err
        assert output.read_bytes() == path.read_bytes()


def test_raw_execution_roots_and_cached_warning(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: tmp_path / "cache")
    path, manifest, rec, output, receipt = (tmp_path / name for name in ("raw", "raw.yaml", "empty.re.c", "out", "receipt"))
    rec.write_text("")
    # An executable mapping alone doesn't identify where an omitted caller starts.
    data = bytes.fromhex("c3 e8 02000000 c3 90 c3")
    path.write_bytes(data)
    doc = dict(binary=path.name, isa="x86_64",
               regions=[dict(start_address=0x1000, length=len(data), file_offset=0, permissions="rx")],
               functions=dict(live=dict(start_address=0x1007, length=2)))
    args = [str(manifest), str(rec), "-o", str(output), "-r", str(receipt)]
    manifest.write_text(yaml.safe_dump(doc))
    assert recr.main(args) == 0
    assert "interior-control-flow" not in capsys.readouterr().err
    assert output.read_bytes() == data[:-2] + b"\xff\xff"
    manifest.write_text(yaml.safe_dump(dict(doc, entry_points=[0x1001])))
    raw = read_raw_input(manifest)
    assert raw.binary.entry_points == {0x1001}
    assert raw.parsed.isa == "x86_64"
    assert recr.main(args) == 0
    assert "[-Winterior-control-flow]" in capsys.readouterr().err
    assert output.read_bytes() == data
    saved = output.read_bytes(), receipt.read_bytes()
    assert recr.main([*args, "-Werror=interior-control-flow"]) == 1
    assert "[-Werror=interior-control-flow]" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("listed", [False, True])
def test_thumbee_round_trip(tmp_path: Path, capfd: pytest.CaptureFixture[str], listed: bool) -> None:
    path, manifest, rec, output, receipt = (tmp_path / name for name in ("raw", "raw.yaml", "empty.re.c", "out", "receipt"))
    rec.write_text("")
    live = dict(start_address=0x1000, length=12) if listed else dict(start_address=0x100a, length=2)
    doc = dict(binary=path.name, isa="armv7a_thumb", entry_points=[0x1001], functions=dict(live=live),
               regions=[dict(start_address=0x1000, length=12, file_offset=0, permissions="rx")])
    manifest.write_text(yaml.safe_dump(doc))
    args = [str(manifest), str(rec), "--cold-cache", "-o", str(output), "-r", str(receipt)]
    path.write_bytes(bytes.fromhex("bff31f8f d1ca bff30f8f 7047"))
    assert recr.main(args) == 0, capfd.readouterr().err
    saved = output.read_bytes(), receipt.read_bytes()
    assert saved[0] == path.read_bytes()
    path.write_bytes(bytes.fromhex("bff31f8f 01c1 bff30f8f 7047"))
    assert recr.main(args) == 1
    assert "ThumbEE" in capfd.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("body,entry,diagnostic", [
    ("bff31f8f 7047", 6, "unresolved ThumbEE"),
    ("bff31f8f 0121", 6, "leaves unlisted code"),
    ("bff31f8f ffe7", 6, "leaves unlisted code"),
    ("08bf bff31f8f bff30f8f", 10, "inside a Thumb IT block"),
    ("01d0 bff31f8f 0121 bff30f8f", 12, "conflicting Thumb"),
    ("bff31f8f 00c1 bff30f8f", 10, "undefined ThumbEE"),
    ("bff31f8f 00f0", 6, "truncated"),
])
def test_thumbee_unlisted_paths(tmp_path: Path, body: str, entry: int, diagnostic: str) -> None:
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex(body + " 7047"))
    image = RawBinary(path, [Region(0x1000, 0, entry, 5), Region(0x2000, entry, 2, 5)])
    image.entry_points = frozenset({0x1000})
    up = Uplifter("armv7a_thumb", image)
    up.uplift_function(Function("live", -1, 0x2000, 2))
    with pytest.raises(ValueError, match=diagnostic):
        up.build_xrefs()


@pytest.mark.parametrize("root", [True, False])
def test_thumbee_external_entry(tmp_path: Path, root: bool) -> None:
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("01e0 bff31f8f 0121 bff30f8f 7047"))
    image = RawBinary(path, [Region(0x1000, 0, 14, 5)])
    image.entry_points = frozenset({0x1006 if root else 0x1000})
    up = Uplifter("armv7a_thumb", image)
    up.uplift_function(Function("live", -1, 0x1002, 12))
    with pytest.raises(ValueError, match="ThumbEE"):
        up.build_xrefs()


@pytest.mark.parametrize("root", [True, False])
def test_thumbee_mixed_external_entry(tmp_path: Path, root: bool) -> None:
    path = tmp_path / "raw"
    # A32 BLX targets the Thumb entry, or the CHKA after ENTERX.
    call = "000000fa" if root else "010000fa"
    path.write_bytes(bytes.fromhex(call + " 1eff2fe1 bff31f8f d1ca bff30f8f 7047"))
    image = RawBinary(path, [Region(0x1000, 0, 20, 5)])
    image.entry_points = frozenset({0x100c if root else 0x1000})
    a32, thumb = (Uplifter(name, image) for name in ("armv7a", "armv7a_thumb"))
    thumb.function_map = a32.function_map
    a32.uplift_function(Function("caller", -1, 0x1000, 8, arm_state="armv7a"))
    thumb.uplift_function(Function("callee", -1, 0x1008, 12, arm_state="armv7a_thumb"))
    with pytest.raises(ValueError, match="ThumbEE"):
        a32.build_xrefs(arm_decoder=a32.isa)


@pytest.mark.parametrize("transfer", ["ffc0", "ffc2", "ffc3", "ffc7"])
def test_thumbee_unlisted_handler_it(tmp_path: Path, transfer: str) -> None:
    path = tmp_path / "raw"
    data = bytes.fromhex(f"ffe7 bff31f8f 04bf {transfer} 0121 bff30f8f 7047")
    path.write_bytes(data)
    image = RawBinary(path, [Region(0x1000, 0, len(data), 5)])
    up = Uplifter("armv7a_thumb", image)
    up.uplift_function(Function("entry", -1, 0x1000, 2))
    with pytest.raises(ValueError, match="control transfer before"):
        up.build_xrefs()


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("arm", [False, True])
def test_thumb_bx_pc_entry(tmp_path: Path, listed: bool, arm: bool) -> None:
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("7847 00bf " + ("1eff2fe1" if arm else "00bf 7047")))
    binary = RawBinary(path, [Region(0x1000, 0, 8, 5)])
    binary.entry_points = frozenset({0x1000})
    thumb = Uplifter("armv7a_thumb", binary)
    if listed:
        thumb.uplift_function(Function("exchange", -1, 0x1000, 2, arm_state="armv7a_thumb"))
    other = Uplifter("armv7a", binary) if arm else thumb
    other.function_map = thumb.function_map
    other.uplift_function(Function("callee", -1, 0x1004, 4, arm_state=other.isa.name))
    if arm:
        thumb.build_xrefs(arm_decoder=other.isa)
    else:
        with pytest.raises(ValueError, match="BX PC"):
            thumb.build_xrefs()


def test_thumb_bx_pc_inside_function(tmp_path: Path) -> None:
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("00bf 08bf 7847 0121 7047"))
    up = Uplifter("armv7a_thumb", RawBinary(path, [Region(0x1000, 0, 10, 5)]))
    with pytest.raises(ValueError, match="BX PC"):
        up.uplift_function(Function("exchange", -1, 0x1000, 10))


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("call", ["8047", "ffc3", "00df"])
def test_thumbee_indirect_entry(tmp_path: Path, listed: bool, call: str) -> None:
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex(f"bff31f8f 41f21100 {call} bff30f8f 7047 01c2 0121 7047"))
    image = RawBinary(path, [Region(0x1000, 0, 22, 5)])
    image.entry_points = frozenset({0x1000})
    up = Uplifter("armv7a_thumb", image)
    up.uplift_function(Function("callee", -1, 0x1010, 6))

    def lift() -> None:
        if listed:
            up.uplift_function(Function("caller", -1, 0x1000, 16))
        up.build_xrefs()

    if call == "8047":  # BLX r0 must remain in ThumbEE. The target could be a listed Thumb function.
        with pytest.raises(ValueError, match="unresolved ThumbEE"):
            lift()
    else:
        lift()  # HBL and SVC have separate handler semantics.


@pytest.mark.parametrize("name", ["cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"])
def test_thumb_mov_pc_unlisted(tmp_path: Path, name: str) -> None:
    path = tmp_path / "raw"
    path.write_bytes(bytes.fromhex("ff46 00bf 7047"))
    binary = RawBinary(path, [Region(0x1000, 0, 6, 5)])
    binary.entry_points = frozenset({0x1000})
    up = Uplifter(name, binary)
    fn = Function("callee", 4, 0x1004, 2)
    up.uplift_function(fn)
    up.build_xrefs()
    assert fn.incoming_references == [Reference(Address.absolute(0x1000), Address.absolute(0x1004))]
