"""Single-step model of the ThumbEE-specific operations in DDI 0406C.c A9.

This models successful little-endian accesses below Hyp mode, and the
IndexCheck and NullCheck paths. The caller supplies the IT predicate.
It uses neither the rewriter nor an external instruction decoder.
"""

from __future__ import annotations

from dataclasses import dataclass, field

_MASK = 0xffffffff
_SCALED = {0x5000: 4, 0x5200: 2, 0x5800: 4, 0x5a00: 2, 0x5e00: 2}


@dataclass
class Machine:
    pc: int
    ee: bool = True
    it: int = 0
    teehbr: int = 0x8000
    regs: list[int] = field(default_factory=lambda: [0] * 15)
    memory: dict[int, int] = field(default_factory=dict)
    reads: set[int] = field(default_factory=set)
    writes: set[int] = field(default_factory=set)
    access: tuple[int, int, str] | None = None

    def _read(self, register: int) -> int:
        self.reads.add(register)
        return self.regs[register]

    def _write(self, register: int, value: int) -> None:
        self.writes.add(register)
        self.regs[register] = value & _MASK

    def _check_failed(self, pc: int, offset: int) -> None:
        self._write(14, (pc + 4) | 1)
        self.it = 0
        self.pc = (self.teehbr - offset) & _MASK

    def step(self, raw: bytes, *, passed: bool = True) -> None:
        self.reads.clear()
        self.writes.clear()
        self.access = None
        pc = self.pc
        self.pc = (pc + len(raw)) & _MASK
        if raw in (b"\xbf\xf3\x1f\x8f", b"\xbf\xf3\x0f\x8f"):
            if self.it:
                raise ValueError("transition inside IT")
            self.ee = bool(raw[2] & 16)
            return
        if not self.ee or len(raw) != 2:
            raise ValueError("expected a narrow ThumbEE operation")
        if self.it:
            self.it = (self.it & 0xe0 | (self.it << 1) & 31) if self.it & 7 else 0
            if not passed:
                return
        op = int.from_bytes(raw, "little")
        if 0xc000 <= op < 0xc800:
            if op >> 8 == 0xc1:
                raise ValueError("unallocated handler instruction")
            if self.it:
                raise ValueError("handler branch before end of IT")
            if op < 0xc100 or op >= 0xc400:
                self._write(8, (op >> 5) & (7 if op < 0xc100 else 31))
                handler = op & 31
            else:
                handler = op & 255
            if op >= 0xc300:
                self._write(14, (pc + 2) | 1)
            self.pc = (self.teehbr + 32 * handler) & _MASK
            return
        if op >> 8 == 0xca:
            n = (op & 7) + (8 if op & 128 else 0)
            m = (op >> 3) & 15
            if n == 15 or m in (13, 15):
                raise ValueError("unpredictable array check")
            if self._read(n) <= self._read(m):
                self._check_failed(pc, 8)
            return

        size = 4
        store = False
        group = op & 0xfe00
        if group in _SCALED:
            size = _SCALED[group]
            base = self._read((op >> 3) & 7)
            offset = self._read((op >> 6) & 7) * size if base else 0
            store = group in (0x5000, 0x5200)
        elif group == 0xc800:
            base = self._read((op >> 3) & 7)
            offset = -4 * ((op >> 6) & 7)
        elif op >> 8 == 0xcb:
            base = self._read(10)
            offset = 4 * ((op >> 3) & 31)
        elif group in (0xcc00, 0xce00):
            base = self._read(9)
            offset = 4 * ((op >> 3) & 63)
            store = group == 0xce00
        else:
            raise ValueError("outside the ThumbEE operation table")
        if not base:
            self._check_failed(pc, 4)
            return
        address = (base + offset) & _MASK
        self.access = address, size, "store" if store else "load"
        if store:
            value = self._read(op & 7)
            for i in range(size):
                self.memory[(address + i) & _MASK] = value >> (8 * i) & 255
        else:
            data = bytes(self.memory.get((address + i) & _MASK, 0) for i in range(size))
            self._write(op & 7, int.from_bytes(data, "little", signed=group == 0x5e00))
