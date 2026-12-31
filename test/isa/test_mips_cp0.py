"""MIPS32/64 Release 2 CP0 register selectors, delay slots and replay."""

from __future__ import annotations

from pathlib import Path

import pytest
import unicorn
from unicorn import mips_const as mips

from ir import Address, InstructionType as Kind
from isa.isa import DecodedFlow
from isa.mips import MIPS32ISA
from recr import Hook, _trampoline_at
from recompiler.target import MIPS_TARGETS
from test.isa.mips_cases import gprs
from test.isa.test_mips import BASE, Image, _check_encoding, isa
from test.mips_toolchain import assemble


# Vol III rev 3.12 §§9.14, 9.26, 9.31, 9.33 (MIPS32) and §§9.15,
# 9.27, 9.32, 9.34 (MIPS64). Only BadVAddr is a doubleword on N64.
_READS = {
    0x40024000: "mfc0 $2,$8,0",     # BadVAddr
    0x40027800: "mfc0 $2,$15,0",    # PRId
    0x40028001: "mfc0 $2,$16,1",    # Config1
    0x40028003: "mfc0 $2,$16,3",    # Config3
    0x40224000: "dmfc0 $2,$8,0",
}


def test_cp0_selectors(isa: MIPS32ISA) -> None:
    """Vol III Tables 8.1, 8.2 and 9.1. Unknown and mutable selectors stay fixed."""
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    movable = 0
    for opcode, write in ((0x40020000, False), (0x40820000, True), (0x40220000, False), (0x40a20000, True)):
        for rd in range(32):
            for sel in range(8):
                word = opcode | rd << 11 | sel
                image = Image(word.to_bytes(4, isa.byteorder))
                if isa.bits == 32 and opcode in (0x40220000, 0x40a20000):
                    for decode in (isa.disassemble, isa.decode_flows):
                        with pytest.raises(ValueError, match="unsupported MIPS"):
                            decode(image, BASE)
                    continue
                cp0 = {"cp0", "userlocal"} if (rd, sel) == (4, 2) else {"cp0"}
                reads, writes = ({"v0", "cp0"}, cp0) if write else (cp0, {"v0"})
                if word in _READS:
                    reason = ""
                    movable += 1
                elif write:
                    reason = "CP0 writes can introduce execution or fetch hazards, or target an unknown register."
                elif (rd, sel) == (1, 0):
                    reason = "Random changes as instructions execute."
                else:
                    reason = "The selector can observe a pending update or lacks a defined read at this width."
                item = _check_encoding(isa, image, flow, reads, writes, hex(word), reason=reason)
                assert not isa.can_reorder_across(item) and not isa.is_outlinable(item)
    assert movable == (4 if isa.bits == 32 else 5)


def test_cp0_registers_and_slots(isa: MIPS32ISA, tmp_path: Path) -> None:
    """Check every GPR, then move a conditional branch and the read as one bundle."""
    words, lines = [], []
    for base, line in _READS.items():
        if isa.bits == 32 and line.startswith("dmfc0"):
            continue
        for rt, reg in enumerate(gprs(isa.bits == 64)):
            word = (base & ~0x1f0000) | rt << 16
            text = line.replace("$2,", f"${rt},")
            data = word.to_bytes(4, isa.byteorder)
            lines.append(text)
            words.append(data)
            output = {reg} - {"zero"}
            flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
            item = _check_encoding(isa, Image(data), flow, {"cp0"}, output, text, destination=(1 << isa.bits) - 4)
            assert not isa.is_call_outlinable(item) and not isa.can_reorder_across(item)
            branch = Image((0x10850003).to_bytes(4, isa.byteorder) + data)  # BEQ a0,a1,.+16
            targets = Address.absolute(BASE + 16), Address.absolute(BASE + 8)
            moved = (0x10850002).to_bytes(4, isa.byteorder) + data
            _check_encoding(isa, branch, DecodedFlow(BASE, 8, Kind.BRANCH, targets),
                            {"pc", "a0", "a1", "cp0"}, {"pc"} | output, text,
                            destination=BASE + 4, relocated=moved)
    source = "\n".join(lines)
    assert assemble(tmp_path, isa.name, source) == b"".join(words)
    assert assemble(tmp_path, isa.name, ".space 256\n" + source)[256:] == b"".join(words)


def test_cp0_replay(isa: MIPS32ISA) -> None:
    """Execute the original and the trampoline on explicit Release 2 CPUs."""
    wide = isa.bits == 64
    mode = unicorn.UC_MODE_MIPS64 if wide else unicorn.UC_MODE_MIPS32
    if isa.byteorder == "big":
        mode |= unicorn.UC_MODE_BIG_ENDIAN
    model = mips.UC_CPU_MIPS64_MIPS64R2_GENERIC if wide else mips.UC_CPU_MIPS32_24KF
    for word, line in _READS.items():
        if not wide and line.startswith("dmfc0"):
            continue
        # ADDIU v1,v0,1 observes the read on the original path and after replay.
        body = word.to_bytes(4, isa.byteorder) + bytes(4) + (0x24430001).to_bytes(4, isa.byteorder)
        image = Image(body)
        items = tuple(isa.disassemble(image, BASE + i) for i in (0, 4))
        target = MIPS_TARGETS[isa.name]
        hook = Hook("read_cp0", BASE, items, b"", direct=True)
        replay = BASE + 256
        trampoline = _trampoline_at(hook, replay, isa, target)
        assert trampoline.data[:8] == body[:8]
        results = []
        for patched in (False, True):
            cpu = unicorn.Uc(unicorn.UC_ARCH_MIPS, mode)
            cpu.ctl_set_cpu_model(model)
            cpu.mem_map(BASE, 4096)
            cpu.mem_write(BASE, body)
            if patched:
                cpu.mem_write(BASE, target.jump(BASE, replay))
                cpu.mem_write(replay, bytes(trampoline.data))
            cpu.reg_write(mips.UC_MIPS_REG_V0, 0x1234)
            cpu.emu_start(BASE, BASE + len(body), count=16)
            result = cpu.reg_read(mips.UC_MIPS_REG_V0)
            assert result != 0x1234 and cpu.reg_read(mips.UC_MIPS_REG_V1) == result + 1
            results.append(result)
        assert results[0] == results[1], line
