"""Profile-sensitive RISC-V instruction selection and architectural effects."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import re

from ir import Address, Instruction, InstructionType, StateSpace
from isa.isa import DecodedFlow
from isa.riscv.opcodes import OPCODES
from isa.riscv.profile import extensions
from isa.riscv.sleigher import RISCVSlaSpec, _CSR, _GPRS, _RAM


_FPRS = (
    "ft0 ft1 ft2 ft3 ft4 ft5 ft6 ft7 fs0 fs1 fa0 fa1 fa2 fa3 fa4 fa5 fa6 fa7 "
    "fs2 fs3 fs4 fs5 fs6 fs7 fs8 fs9 fs10 fs11 ft8 ft9 ft10 ft11"
).split()
_SAVED = (8, 9, *range(18, 28))
_INX = {"f": "zfinx", "d": "zdinx", "zfh": "zhinx", "zfhmin": "zhinxmin"}
_FLOAT = {0x07, 0x27, 0x43, 0x47, 0x4B, 0x4F, 0x53}
_INTEGER = {"zba", "zbb", "zbc", "zbs", "zicond"}


@dataclass(frozen=True, slots=True)
class Effects:
    name: str
    reads: tuple[StateSpace, ...]
    writes: tuple[StateSpace, ...]
    context_dependent: bool = True
    kind: InstructionType = InstructionType.ARITHMETIC

    @property
    def non_temporal_hint(self) -> bool:
        return self.name.startswith(("ntl.", "c.ntl."))

    @property
    def fixed(self) -> bool:
        # An unchanged vector, memory-ordering or extension context permits
        # a byte-for-byte move. Pin restart PCs, landing pads, exception
        # returns and hints that must remain adjacent to their consumer.
        return self.name in {
            "cm.push", "cm.pop", "cm.popret", "cm.popretz", "cm.jt", "cm.jalt",
            "wrs.nto", "wrs.sto", "lpad", "mnret",
        } or self.non_temporal_hint or self.name.startswith(("sspopchk.", "c.sspopchk."))

    def flow(self, address: int, length: int, mask: int) -> DecodedFlow:
        following = Address.absolute((address + length) & mask)
        targets: tuple[Address, ...] = (following,)
        if self.kind is InstructionType.RET:
            targets = ()
        elif self.kind is InstructionType.BRANCH:
            targets = (Address.unknown_local(),)
        elif self.kind is InstructionType.CALL_INDIRECT:
            targets = (Address.unknown_nonlocal(), following)
        return DecodedFlow(address, length, self.kind, targets)

    def instruction(self, data: bytes, address: int, mask: int) -> Instruction:
        flow = self.flow(address, len(data), mask)
        return Instruction(
            data, self.kind, len(data), address, modifies=list(self.writes),
            depends_on=list(self.reads), flows_to=list(flow.flows_to), context_dependent=self.context_dependent,
        )


@dataclass(frozen=True, slots=True)
class _Rule:
    extension: str
    name: str
    fields: frozenset[str]


def _vector_fp_enabled(name: str, names: frozenset[str]) -> bool:
    """V §§18.2–5. At least one SEW must support every operand width."""
    if "zve32f" not in names:
        return False
    if not name.startswith(("vfw", "vfncvt.")) or names & {"zve64d", "zvfh"}:
        return True  # Single width, or a full FP32/64 or FP16/32 pair.
    if name in ("vfwcvt.f.f.v", "vfncvt.f.f.w"):
        return "zvfhmin" in names  # Excludes round-to-odd narrowing.
    if name.startswith(("vfwcvt.x", "vfwcvt.rtz.x", "vfncvt.f.x")):
        return "zve64x" in names  # FP32 and a wider integer.
    # The reverse width combination only needs int16 and FP32.
    return name.startswith(("vfwcvt.f.x", "vfncvt.x", "vfncvt.rtz.x"))


@lru_cache(maxsize=64)
def _table(xlen: int, names: frozenset[str]) -> dict[int, dict[int, dict[int, _Rule]]]:
    """Index enabled encodings by major opcode and mask, specific aliases first."""
    table: dict[int, dict[int, dict[int, _Rule]]] = {}
    for width, requirements, name, mask, value, operands in sorted(
        OPCODES, key=lambda row: -row[3].bit_count(),
    ):
        if width and width != xlen:
            continue
        required = requirements.split("_")
        if requirements == "v":
            required = ["zve32x"]
            if value & 0x707F in (0x1057, 0x5057) and not _vector_fp_enabled(name, names):
                continue
            if name in ("vzext.vf8", "vsext.vf8"):
                # V §11.3. Even an eight-bit source needs a 64-bit result.
                required.append("zve64x")
            if value & 127 in (7, 39) and value >> 12 & 7 == 7:
                required.append("zve64x")
                if xlen == 32 and "vs2" in operands:
                    continue  # A vector index cannot be wider than XLEN.
        if "zfbfmin" in names and name in ("flh", "fsh", "fmv.x.h", "fmv.h.x"):
            required = ["zfbfmin"]
        if "zfinx" in names:
            if name.startswith("fmv") or (value & 127 in (7, 39) and name.startswith("f")):
                continue
            required = [_INX.get(ext, ext) for ext in required]
        if not names.issuperset(required):
            continue
        opcode = value & 127 if value & 3 == 3 else value & 3
        rule = _Rule(requirements, name, frozenset(operands.split()))
        table.setdefault(opcode, {}).setdefault(mask, {})[value] = rule
    return table


class ExtensionDecoder:
    """Use the selected architecture before consulting shared SLEIGH constructors."""

    def __init__(self, spec: RISCVSlaSpec, march: str | None):
        self.xlen = spec.xlen
        self.names = extensions(self.xlen, march)
        self.table = _table(self.xlen, self.names)
        self.decode = lru_cache(maxsize=32768)(self._decode)
        self.states = {s.name: s for s in spec.all_state_spaces()}
        # SLEIGH supplies D-width state, also used for conservative call
        # effects when the profile does not declare an FP register file.
        self.fp_bytes = 8
        if "q" in self.names:
            self.fp_bytes = 16
        elif "f" in self.names and "d" not in self.names:
            self.fp_bytes = 4
        if self.fp_bytes != 8:
            for name in _FPRS:
                self.states[name] = replace(self.states[name], size=self.fp_bytes)
        self.vectors = tuple(self.states[f"v{i}"] for i in range(32))

    def normalize(self, instruction: Instruction) -> Instruction:
        # Calls, compressed FP memory accesses and opaque constructors must
        # alias the same full register as scalar FP instructions.
        if self.fp_bytes != 8:
            for states in (instruction.depends_on, instruction.modifies):
                states[:] = [self.states[s.name] for s in states]
        return instruction

    def _decode(self, data: bytes) -> Effects | None:
        if not data or len(data) != (4 if data[0] & 3 == 3 else 2):
            raise ValueError(f"invalid RISC-V instruction length for {data.hex()}")
        word = int.from_bytes(data, "little")
        opcode = word & (127 if len(data) == 4 else 3)
        for mask, rules in self.table.get(opcode, {}).items():
            rule = rules.get(word & mask)
            if rule is not None:
                if rule.name == "ssrdp" and not word & 0xf80:
                    continue  # MOP.R.28 with rd=x0
                return self._effects(rule, word)
        self._check_base(word, opcode)
        return None

    def _check_base(self, word: int, opcode: int) -> None:
        """Prevent disabled encodings from falling through to an older interpretation."""
        required = None
        f3 = word >> 12 & 7
        if opcode < 3:
            required = "zca"
            group = word >> 13
            if opcode in (0, 2) and group in (1, 5):
                required = "zcd"
            if opcode in (0, 2) and group in (3, 7) and self.xlen == 32:
                required = "zcf"
            if (opcode == 0 and group == 4) or word & 0xfc43 == 0x9c41:
                raise ValueError("unavailable compressed RISC-V instruction")
            if word & 0xf8ff == 0x6081:
                required = "zcmop"
        elif opcode in _FLOAT or opcode == 0x57:
            raise ValueError("invalid or disabled RISC-V floating-point or vector instruction")
        elif opcode in (0x33, 0x3B):
            if word >> 25 == 1:
                required = "m" if f3 >= 4 else "zmmul"
            elif word >> 25 not in (0, 32) or (word >> 25 == 32 and f3 not in (0, 5)):
                raise ValueError("invalid or disabled RISC-V register operation")
        elif opcode == 0x1B and f3 not in (0, 1, 5):
            # The stock RV64B grammar includes the draft ADDIWU (100).
            # RV64I has only ADDIW and the W shifts here.
            raise ValueError("invalid RISC-V OP-IMM-32 operation")
        elif opcode in (0x13, 0x1B) and f3 in (1, 5):
            top = word >> 26
            if top and (top != 16 or f3 != 5):
                raise ValueError("invalid or disabled RISC-V shift operation")
        elif opcode == 0x2F:
            if f3 not in (2, 3) or word >> 27 not in (0, 1, 2, 3, 4, 8, 12, 16, 20, 24, 28):
                raise ValueError("invalid or disabled RISC-V atomic operation")
            required = "zalrsc" if word >> 27 in (2, 3) else "zaamo"
        elif opcode == 0x0F and f3:
            if f3 != 1:
                raise ValueError("invalid or disabled cache operation")
            required = "zifencei"
        elif opcode == 0x73:
            if f3 == 4 or (not f3 and word >> 25 in (0x11, 0x31)):
                required = "h"
            elif f3:
                required = "zicsr"
        if required and required not in self.names:
            raise ValueError(f"RISC-V instruction {word:#x} requires {required}")

    def _x(self, number: int, pair: bool = False) -> tuple[StateSpace, ...]:
        if not number:
            return ()
        if pair and number % 2:
            raise ValueError("RISC-V register pairs must start at an even register")
        return tuple(self.states[_GPRS[i]] for i in range(number, number + 1 + pair))

    def _fp(self, number: int, precision: str) -> tuple[StateSpace, ...]:
        if "zfinx" in self.names:
            return self._x(number, precision == "d" and self.xlen == 32)
        return (self.states[_FPRS[number]],)

    def _effects(self, rule: _Rule, word: int) -> Effects:
        name, fields, ext = rule.name, rule.fields, rule.extension
        rd, rs1, rs2 = word >> 7 & 31, word >> 15 & 31, word >> 20 & 31
        if word & 3 != 3 and ext in {"zcb", "zcmp", "zcmt", "zclsd"}:
            return self._compressed(name, word)
        reads = self._x(rs1) if "rs1" in fields and not name.startswith("fli.") else ()
        if "rs2" in fields:
            reads += self._x(rs2)
        writes = self._x(rd) if "rd" in fields else ()
        context_dependent = True
        kind = InstructionType.ARITHMETIC
        if ext in _INTEGER:
            context_dependent = False
        elif ext in ("zimop", "zcmop"):
            # Unassigned MOPs write zero (C.MOP does nothing). A more
            # specific shadow-stack encoding takes priority when enabled.
            reads = ()
            context_dependent = False
        elif ext == "v" or ext.startswith("zv"):
            return self._vector(rule, word)
        elif name.startswith("f"):
            if "rm" in fields and word >> 12 & 7 in (5, 6):
                raise ValueError("reserved RISC-V rounding mode")
            parts = name.split(".")
            for field, number in (("fs1", rs1), ("fs2", rs2), ("fs3", word >> 27)):
                if field in fields:
                    reads += self._fp(number, parts[-1])
            if "fd" in fields:
                writes += self._fp(rd, parts[1] if len(parts) > 1 else "")
            if word & 127 == 7:
                reads += (_RAM,)
            elif word & 127 == 39:
                writes += (_RAM,)
            elif not name.startswith(("fsgnj", "fclass", "fmv", "fli.")):
                reads += (_CSR,)
                writes += (_CSR,)
            context_dependent = False
        elif ext == "zilsd":
            return self._load_store_pair(name, rs1, rd if name == "ld" else rs2)
        elif ext == "zalasr":
            if "rd" in fields:
                reads += (_RAM,)
            else:
                writes = (_RAM,)
        elif word & 127 == 0x2F:
            pair = name == "amocas.q" or (name == "amocas.d" and self.xlen == 32)
            reads = self._x(rs1) + self._x(rs2, pair) + (_RAM,)
            writes = self._x(rd, pair) + (_RAM,)
            if name.startswith("amocas."):
                reads += self._x(rd, pair)
        elif ext == "zawrs":
            reads = tuple(self.states[s] for s in ("RESERVE", "RESERVE_ADDRESS", "RESERVE_LENGTH"))
        elif name.startswith("cbo."):
            reads += (_RAM,)
            writes = (_RAM,)
        elif ext.startswith("svinval"):
            reads += (_CSR, _RAM)
            writes = (_CSR, _RAM)
        elif name == "mnret":
            kind = InstructionType.RET
            reads = writes = (_CSR,)
        elif name == "lpad":
            reads = self._x(7) + (_CSR,)
            writes = (_CSR,)
        elif name == "ssrdp":
            reads, writes = (_CSR,), self._x(rd)
        elif "zicfiss" in ext:
            reads = self._x(int(name[-1])) + (_CSR,)
            writes = (_CSR,)
            if "push" in name:
                writes += (_RAM,)
            else:
                reads += (_RAM,)
        return Effects(name, tuple(dict.fromkeys(reads)), tuple(dict.fromkeys(writes)), context_dependent, kind)

    def _load_store_pair(self, name: str, base: int, reg: int) -> Effects:
        if name == "c.ldsp" and not reg:
            raise ValueError("reserved c.ldsp destination x0")
        address, pair = self._x(base), self._x(reg, pair=True)
        if "ld" in name:
            return Effects(name, address + (_RAM,), pair)
        return Effects(name, tuple(dict.fromkeys(address + pair)), (_RAM,))

    def _compressed(self, name: str, word: int) -> Effects:
        left, right = word >> 7 & 7, word >> 2 & 7
        if name in ("c.ld", "c.sd"):
            return self._load_store_pair(name, left + 8, right + 8)
        if name in ("c.ldsp", "c.sdsp"):
            return self._load_store_pair(name, 2, (word >> (7 if name == "c.ldsp" else 2)) & 31)
        if name.startswith("c."):
            base, reg = self._x(left + 8), self._x(right + 8)
            if name in ("c.sb", "c.sh"):
                return Effects(name, tuple(dict.fromkeys(base + reg)), (_RAM,), False)
            if name.startswith("c.l"):
                return Effects(name, base + (_RAM,), reg, False)
            requires = {
                "c.mul": "zmmul", "c.sext.b": "zbb", "c.sext.h": "zbb",
                "c.zext.h": "zbb", "c.zext.w": "zba",
            }.get(name)
            if requires and requires not in self.names:
                raise ValueError(f"{name} requires {requires}")
            return Effects(name, base + reg if name == "c.mul" and left != right else base, base, False)
        if name == "cm.jalt":
            if word >> 2 & 255 < 32:
                return Effects("cm.jt", (_CSR, _RAM), (), kind=InstructionType.BRANCH)
            # The table address and the callee are both dynamic.
            all_states = tuple(self.states.values())
            volatile = tuple(s for s in all_states if s.name not in RISCVSlaSpec._callee_saved_registers)
            return Effects(name, all_states, volatile, kind=InstructionType.CALL_INDIRECT)
        if name.startswith("cm.mv"):
            saved = self._x(_SAVED[left]) + self._x(_SAVED[right])
            args = self._x(10) + self._x(11)
            if name == "cm.mvsa01":
                if left == right:
                    raise ValueError("cm.mvsa01 requires distinct destinations")
                return Effects(name, args, saved)
            return Effects(name, tuple(dict.fromkeys(saved)), args)
        rlist = word >> 4 & 15
        if rlist < 4:
            raise ValueError("reserved Zcmp register list")
        saved = self._x(1) + tuple(self.states[_GPRS[r]] for r in _SAVED[:12 if rlist == 15 else rlist - 4])
        sp = self._x(2)
        if name == "cm.push":
            return Effects(name, sp + saved, sp + (_RAM,))
        if name == "cm.popretz":
            saved += self._x(10)
        kind = InstructionType.RET if name.startswith("cm.popret") else InstructionType.ARITHMETIC
        return Effects(name, sp + (_RAM,), sp + saved, kind=kind)

    def _vector(self, rule: _Rule, word: int) -> Effects:
        name, fields = rule.name, rule.fields
        rd, rs1, rs2 = word >> 7 & 31, word >> 15 & 31, word >> 20 & 31
        masked = not word & (1 << 25)
        if "vd" in fields and rd == 0 and masked:
            # A masked result cannot overwrite its own predicate, except
            # for mask-producing operations and scalar reductions.
            mask_result = name.startswith(("vmseq", "vmsne", "vmslt", "vmsle", "vmsgt", "vmf", "vmadc", "vmsbc"))
            if not mask_result and "red" not in name:
                raise ValueError("masked destination overlaps v0")
        # V §5.2. Two reads of a register must agree on EEW. A mask
        # reads one bit per element, including the predicate in v0.
        if rs1 == rs2 and (name.endswith(".wv") or name.startswith(("vwred", "vfwred", "vcompress."))):
            raise ValueError(f"{name} reads the same source at different widths")
        if masked and not name.endswith(".m"):
            if ("vs1" in fields and rs1 == 0 or "vs2" in fields and rs2 == 0
                    or "vs3" in fields and rd == 0):
                raise ValueError(f"{name} data source overlaps its mask")
        # Vector crypto §31.1.5. Only equal group starts prove overlap
        # without knowing VLEN, SEW and LMUL. VSM3ME may alias vs1.
        if word & 127 == 0x77:
            if name.startswith("vsha2") and rd in (rs1, rs2):
                raise ValueError(f"{name} destination overlaps an input group")
            if (name.endswith(".vs") or name.startswith("vsm3")) and rd == rs2:
                raise ValueError(f"{name} destination overlaps vs2")
        # A narrower source can overlap only the high end of the result
        # and only with EMUL >= 1. Equal starting registers never qualify.
        # The .w forms already read a wide vs2. Reductions write a scalar.
        if name.startswith(("vw", "vfw", "vzext.", "vsext.")) and not name.endswith(".vs"):
            if (rd == rs2 and not name.endswith((".wv", ".wx", ".wf"))
                    or rd == rs1 and "vs1" in fields):
                raise ValueError(f"{name} destination overlaps a narrower source")
        if name.startswith(("vrgather", "vslideup.", "vslide1up.", "vfslide1up.",
                            "vcompress.", "viota.", "vmsbf.", "vmsif.", "vmsof.")):
            if rd == rs2 or ("vs1" in fields and rd == rs1):
                raise ValueError(f"{name} destination overlaps a source")
        if match := re.match(r"v[ls]([1248])r", name):
            if rd % int(match[1]):
                raise ValueError("unaligned whole vector register group")
        if match := re.match(r"vmv([1248])r", name):
            if rd % int(match[1]) or rs2 % int(match[1]):
                raise ValueError("unaligned vector move group")
        if "nf" in fields:
            nf = word >> 29
            if rd + nf >= 32:
                raise ValueError("vector segment exceeds register file")
            # V indexed segment loads must be restartable. Even fractional
            # LMUL puts each field in a distinct architectural register.
            if nf and word & 127 == 7 and "vs2" in fields and rd <= rs2 <= rd + nf:
                raise ValueError("indexed segment load destination overlaps its index")
        reads = writes = (_CSR,)
        # LMUL, masks, partial writes and vstart are dynamic. Keep the
        # entire vector file live without inventing scalar clobbers.
        if not name.startswith("vset"):
            reads += self.vectors
        if "vd" in fields:
            writes += self.vectors
        if "rd" in fields:
            writes += self._fp(rd, "") if name == "vfmv.f.s" else self._x(rd)
        if "fs1" in fields or ("rs1" in fields and word & 0x707F == 0x5057):
            reads += self._fp(rs1, "")
        elif "rs1" in fields:
            reads += self._x(rs1)
        if "rs2" in fields:
            reads += self._x(rs2)
        if word & 127 == 7:
            reads += (_RAM,)
        if word & 127 == 39:
            writes += (_RAM,)
        return Effects(name, tuple(dict.fromkeys(reads)), writes)
