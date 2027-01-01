"""SLEIGH decoders for 32-bit and 64-bit x86."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

from ir import Address, Instruction, InstructionType, StateSpace, StateSpaceKind
from isa.isa import DecodedFlow
from isa.sleigher.sleigher import Sleigher
from isa.sleigher.x86_vsib import decode_vsib
from isa.sleigher.sla import ResolvedConstructor, SlaSpec, _canonical_register_parent

DEFAULT_SPEC_PATH = (
    Path(__file__).resolve().parent.parent / "x86_64" / "ghidra" / "intel64.sla"
)

RIP_MASK = (1 << 64) - 1
_PREFIXES_64 = b"\x26\x2e\x36\x3e\x64\x65\x66\x67\xf0\xf2\xf3" + bytes(range(0x40, 0x50))
_MXCSR = StateSpace(StateSpaceKind.REGISTER, "MXCSR", 4)
_PASID = StateSpace(StateSpaceKind.REGISTER, "IA32_PASID", 8)
_IWKEY = StateSpace(StateSpaceKind.REGISTER, "IWKey", 49)
_FPU_CONTROL = StateSpace(StateSpaceKind.REGISTER, "FPUControlWord", 2)
_FPU_STATUS = StateSpace(StateSpaceKind.REGISTER, "FPUStatusWord", 2)
_FPU_TAG = StateSpace(StateSpaceKind.REGISTER, "FPUTagWord", 2)
_FPU_OPCODE = StateSpace(StateSpaceKind.REGISTER, "FPULastInstructionOpcode", 2)
_FPU_STACK = tuple(StateSpace(StateSpaceKind.REGISTER, f"ST{i}", 10) for i in range(8))
_SIMD_FP = re.compile(
    r"V?(?:ADD|ADDSUB|CMP|U?COMI|DIV|DP|HADD|HSUB|MAX|MIN|MUL|ROUND|SQRT|SUB|"
    r"EXP2|FIXUPIMM|GETEXP|GETMANT|RANGE|RCP28|REDUCE|RNDSCALE|RSQRT28|SCALEF|"
    r"FN?M(?:ADD|SUB|ADDSUB|SUBADD)(?:132|213|231)|FC?M(?:ADD|UL)C|4FN?MADD)[PS][DSH]"
)


def _mxcsr_effects(name: str, data: bytes) -> tuple[bool, bool]:
    """Implicit MXCSR reads and sticky exception flags, Intel SDM vol. 1 §10.2.3."""
    if name.startswith(("VRCP14", "VRSQRT14", "VFPCLASS")):
        return True, False  # DAZ and/or FTZ only.
    convert = name.startswith(("CVT", "VCVT"))
    if not convert and name != "," and not _SIMD_FP.fullmatch(name):
        return False, False
    raw = data.lstrip(_PREFIXES_64)
    if name == "CMPSD" and raw.startswith(b"\xa7"):
        return False, False  # String compare.
    if name == ",":
        # Ghidra builds the VCMP predicate mnemonic from a subtable.
        # C2 is the FP compare opcode. VPCMP uses a different opcode.
        index = {0x62: 4, 0xC4: 3, 0xC5: 2}.get(raw[0])
        if index is None or raw[index] != 0xC2:
            return False, False
    if convert:
        # Dword integers fit exactly in binary64. BF16 conversions
        # use fixed rounding and report no SIMD exceptions.
        if name.endswith(("DQ2PD", "PI2PD", "BF16")):
            return False, False
        if name.endswith("SI2SD"):
            if raw[0] in (0xC4, 0x62):
                wide = bool(raw[2] & 0x80)
            else:
                end = len(data) - len(raw)
                wide = end > 0 and 0x48 <= data[end - 1] <= 0x4F
            if not wide:
                return False, False
    # Vol. 2A §2.6. With a memory source EVEX.b selects broadcasting.
    # With a register it suppresses exceptions, including for embedded
    # rounding. Denormals can still depend on DAZ/FTZ except for the ER
    # approximations, half widening and conversions from integer sources.
    if raw[0] == 0x62 and raw[3] & 0x10 and raw[5] >= 0xC0:
        independent = name.startswith(("VEXP2", "VRCP28", "VRSQRT28", "VCVTPH2PS")) or (
            convert and name.endswith(("DQ2PS", "QQ2PD", "QQ2PS", "SI2SD", "SI2SS"))
        )
        return not independent, False
    return True, True


def conditional_debug_move(data: bytes) -> bool:
    """MOV using DR4/DR5 aliases DR6/DR7 or raises #UD, depending on CR4.DE."""
    raw = data.lstrip(_PREFIXES_64)
    return len(raw) == 3 and raw[:2] in (b"\x0f\x21", b"\x0f\x23") and (raw[2] >> 3) & 7 in (4, 5)


def ambiguous_near_transfer(data: bytes, address: int) -> bool:
    """Whether Intel and AMD specify different long-mode 66H transfers."""
    if 0x66 not in data:
        return False
    op = data.lstrip(_PREFIXES_64)
    prefix = data[:len(data) - len(op)]
    # Intel SDM vol. 2A §2.2.1.2 and AMD APM vol. 3 §1.2.2. Only
    # REX.W immediately before the opcode takes precedence over 66H.
    if not op or 0x66 not in prefix or 0x48 <= prefix[-1] <= 0x4f:
        return False
    # Intel SDM vol. 1 §6.4.7 fixes the near operand size at 64 bits.
    # AMD APM vol. 1 table 3-9 permits a 16-bit override, changing the
    # displacement, indirect operand or stack slot width.
    if op[0] in (0xe8, 0xe9, 0xc2, 0xc3):
        return True
    if len(op) < 2:
        return False
    if op[0] == 0x0f:
        return 0x80 <= op[1] <= 0x8f
    if op[0] == 0xff:
        return (op[1] >> 3) & 7 in (2, 4)
    if 0x70 <= op[0] <= 0x7f or op[0] in (0xeb, 0xe0, 0xe1, 0xe2, 0xe3):
        # Both use rel8. Only the taken destination can differ.
        target = address + len(prefix) + 2 + int.from_bytes(op[1:2], "little", signed=True)
        return (target & RIP_MASK) > 0xffff
    return False


class X86Spec(SlaSpec):
    """SLEIGH adjustments common to both x86 modes."""

    conditional_transfer_mnemonics = frozenset({"XBEGIN", "ENCLU"})
    _incoming_registers_only = True
    _missing_imm8 = frozenset({"VGETMANTSD", "VGETMANTSS", "VREDUCESD", "VREDUCESS", "VRNDSCALESS"})

    def __init__(self, path: str | Path) -> None:
        super().__init__(path)
        self._mask_bits = self.build_context({"evexAAA": 7})
        self._zeroing_bit = self.build_context({"evexZ": 1})
        # Ghidra 12.2 omits imm8 on five scalar EVEX forms. VRNDSCALESD
        # already places it after operand 5, including any SIB and displacement.
        root = self.root_subtable
        constructors = root.constructors.copy()
        affected = [
            c for c in constructors
            if c.printed_mnemonic in self._missing_imm8 and len(c.operands) == 6
            and self.operands[c.operands[-1]].name in ("XmmReg2_m32", "XmmReg2_m64")
        ]
        if not affected:
            return
        reference = next(c for c in constructors if c.printed_mnemonic == "VRNDSCALESD")
        imm8 = reference.operands[-1]
        for c in affected:
            constructors[c.index] = replace(
                c, operands=[*c.operands, imm8],
                print_pieces=[*c.print_pieces, ("text", ","), ("text", " "), ("operand", 6)],
            )
        # Prefixes recurse through subtables. Keep both lookups consistent
        # without changing the shared parse cache or the upstream spec.
        self.root_subtable = replace(root, constructors=constructors)
        self.subtables = {**self.subtables, root.symbol_id: self.root_subtable}

    _ia32 = False
    _vsib_prefixes = ("VGATHER", "VPGATHER", "VSCATTER", "VPSCATTER")
    _waiting_pairs = frozenset({"FCLEX", "FINIT", "FSAVE", "FSTCW", "FSTENV", "FSTSW"})

    def scalar_constructors(self, context: int) -> set[int]:
        """Root constructors with additional checks outside the SLA tables."""
        root = self.root_subtable
        operand_size = None if self._ia32 else root.decision.resolve(b"\x66", context, 0)
        return {
            c.index for c in root.constructors
            if c.index == operand_size or c.printed_mnemonic.upper().startswith(self._vsib_prefixes)
            or c.printed_mnemonic.upper() in self._waiting_pairs or c.printed_mnemonic == "ENCLU"
        }

    def flow_targets(
        self, resolved: ResolvedConstructor, data: bytes, address: int,
        instruction_type: InstructionType | None = None,
    ) -> list[Address]:
        # SGX leaf selection is dynamic. EENTER, ERESUME and EEXIT can
        # branch through enclave state or a register. Other leaves continue.
        if instruction_type in (None, InstructionType.BRANCH) and self.mnemonic(resolved) == "ENCLU":
            return [Address.unknown_local(), Address.absolute(self.next_address(address, resolved.length))]
        return super().flow_targets(resolved, data, address, instruction_type)

    def _uses_temporary_copy(
        self, target: tuple[int, int, int], context: int, source: StateSpace,
    ) -> bool:
        # Ghidra initializes the merge temporary unconditionally, even for
        # disabled masking and zeroing (SDM §2.6). A masked store leaves
        # inactive elements untouched without fetching their old value.
        node = self._varnodes_by_location.get(target)
        if node is None or node.name not in ("XmmMask", "YmmMask", "ZmmMask"):
            return True
        return (source.kind is not StateSpaceKind.MEMORY and bool(context & self._mask_bits)
                and not context & self._zeroing_bit)

    def _resolve_uncached(
        self, data: bytes, context: int, base_offset: int = 0,
    ) -> ResolvedConstructor | None:
        resolved = super()._resolve_uncached(data, context, base_offset)
        if resolved is None:
            return None
        name = self.mnemonic(resolved).upper()
        if name in self._waiting_pairs:
            # SDM vol. 2 WAIT and FSAVE. 9B is a separate instruction.
            # A prefix before it belongs to WAIT alone. A missing SIB
            # or displacement in the second instruction also leaves WAIT.
            wait = data.index(0x9b, base_offset)
            if wait != base_offset or base_offset + resolved.length > len(data):
                return super()._resolve_uncached(data[:wait + 1], context, base_offset)
        if name.startswith(self._vsib_prefixes):
            raw = data[base_offset:base_offset + resolved.length]
            if decode_vsib(raw, self._ia32) is None:
                return None
        return resolved

    def _implicit_state_spaces(self) -> tuple[StateSpace, ...]:
        # These registers lack SLEIGH varnodes but participate in opaque
        # effects and unknown transfer clobbers like other system state.
        return (*super()._implicit_state_spaces(), _PASID, _IWKEY)

    def _with_register_reads(self, reads: tuple[StateSpace, ...], *names: str) -> tuple[StateSpace, ...]:
        for name in names:
            state = self._register_state(self._varnodes_by_name[name])
            assert state is not None
            if state not in reads:
                reads = (*reads, state)
        return reads

    def _compute_state_effects(
        self, data: bytes, flow: DecodedFlow, resolved: ResolvedConstructor, address: int,
    ) -> tuple[tuple[StateSpace, ...], tuple[StateSpace, ...]]:
        name = self.mnemonic(resolved).upper()
        if name == "NOP":
            # SDM NOP. The ModR/M and SIB fields determine the length
            # but do not cause an effective address calculation.
            return (), ()
        if name.startswith(("VGATHER", "VPGATHER")) and "PF" not in name:
            fields = decode_vsib(data[:resolved.length], self._ia32)
            if fields is None:
                raise ValueError("invalid gather operands")
            # The additional IA-32 VEX qword-index constructors explicitly
            # model a faulting gather as opaque. Preserve their stronger barrier.
            if not (self._ia32 and "GATHERQ" in name and not fields.evex):
                states = []
                for register in (fields.destination, fields.mask, *fields.address):
                    state = self._register_state(self._varnodes_by_name[register])
                    assert state is not None
                    states.append(state)
                # Completed elements clear their mask bits. Faults can
                # leave both the destination and mask partially updated.
                return tuple(states[:2]), (*states, StateSpace(StateSpaceKind.MEMORY, self.default_space, 1))
        writes, reads = super()._compute_state_effects(data, flow, resolved, address)
        if name == "BNDMK":
            # Like LEA, BNDMK uses the effective address before segmentation.
            reads = tuple(s for s in reads if s.name not in {
                "ES", "CS", "SS", "DS", "FS", "GS", "FS_OFFSET", "GS_OFFSET",
            })
        elif name in {"BNDLDX", "BNDSTX"}:
            # SDM vol. 2A. Both read a directory word, then transfer three
            # words at a separate table address. Use the widest contiguous
            # access per direction for the shared RAM alias.
            word = 4 if self._ia32 else 8
            load = name == "BNDLDX"
            reads = tuple(s for s in reads if s.kind is not StateSpaceKind.MEMORY)
            writes = tuple(s for s in writes if s.kind is not StateSpaceKind.MEMORY)
            reads = self._with_register_reads(reads, "CS", "BNDCFGU", "BNDCFGS")
            reads = (*reads, StateSpace(StateSpaceKind.MEMORY, self.default_space, 3 * word if load else word))
            status = self._register_state(self._varnodes_by_name["BNDSTATUS"])
            assert status is not None
            writes = (*writes, status)
            if not load:
                writes = (*writes, StateSpace(StateSpaceKind.MEMORY, self.default_space, 3 * word))
        elif name in {"ENQCMD", "ENQCMDS"}:
            # An enqueue can write a 64-byte command to ES:[dest].
            # Alias it with ordinary memory accesses to that address.
            writes = (*writes, StateSpace(StateSpaceKind.MEMORY, self.default_space, 64))
            # ENQCMDS takes the PASID from memory and requires CPL 0.
            if name == "ENQCMD":
                reads = (*reads, _PASID)
            else:
                reads = self._with_register_reads(reads, "CS")
            if self._ia32:
                reads = self._with_register_reads(reads, "ES")
        elif name in {"AESENC128KL", "AESDEC128KL", "AESENC256KL", "AESDEC256KL"}:
            # SDM vol. 2A. CR0 and CR4 gate execution. CS carries the
            # current privilege level used to check a ring-0-only handle.
            reads = (*self._with_register_reads(reads, "CR0", "CR4", "CS"), _IWKEY)
        if name == "VMFUNC":
            # SDM vol. 3C §26.5.6.3. Function 0 reads one eight-byte
            # EPTP-list entry selected by ECX, leaving registers intact.
            reads = (*reads, StateSpace(StateSpaceKind.MEMORY, self.default_space, 8))
        if name.startswith("PREFETCH"):
            # A cache hint consumes the address even in [base] forms whose
            # constructor exports the register directly, with no P-code.
            for operand in resolved.operands:
                for state in self._register_states_for_operand(operand, data, resolved.context):
                    if state not in reads:
                        reads = (*reads, state)
        # SDM vol. 2 DIV, IDIV and MOV to/from control or debug registers
        # leave arithmetic flags undefined. The x87 condition codes also
        # alias the shared flag state, including undefined C bits.
        raw = data[:resolved.length].lstrip(_PREFIXES_64)
        x87 = bool(raw) and (raw[0] == 0x9B or 0xD8 <= raw[0] <= 0xDF)
        system_mov = name == "MOV" and any(
            s.name.startswith(("CR", "DR")) for s in reads + writes
        )
        increment_ssp = name in {"INCSSPD", "INCSSPQ"}
        if increment_ssp or (system_mov and conditional_debug_move(data[:resolved.length])):
            # The table describes successful execution. CR4.CET gates
            # the shadow stack and CR4.DE controls the debug aliases.
            cr4 = self._register_state(self._varnodes_by_name["CR4"])
            assert cr4 is not None
            reads = (*reads, cr4)
        if increment_ssp:
            # SDM vol. 2 INCSSPD/Q. The CPU reads the first and, for a
            # nonzero count, last entries even though it discards them.
            width = 4 if name == "INCSSPD" else 8
            reads = (*reads, StateSpace(StateSpaceKind.MEMORY, self.default_space, width))
        if name in {"SAVEPREVSSP", "SETSSBSY"}:
            # SDM vol. 2B. SETSSBSY exchanges an implicit token at
            # IA32_PL0_SSP. SAVEPREVSSP pops a token, may consume an
            # IA-32 alignment hole and stores a zero dword and a token.
            token = StateSpace(StateSpaceKind.MEMORY, self.default_space, 8)
            reads, writes = (*reads, token), (*writes, token)
            if name == "SAVEPREVSSP":
                hole = replace(token, size=4)
                if self._ia32:
                    reads = (*reads, hole)
                writes = (*writes, hole)
        if system_mov or name in {"DIV", "IDIV", "RSTORSSP", "CLRSSBSY"} or x87:
            flags = StateSpace(StateSpaceKind.FLAG, "flags", 1)
            if flags not in writes:
                writes = (*writes, flags)
        if x87:
            # Vol. 1 §§8.1, 8.6. FNSTSW can observe condition codes, TOP
            # and sticky exceptions. Waiting operations check pending
            # unmasked exceptions. Arithmetic can also use RC and PC.
            if name != "FNINIT" and _FPU_STATUS not in reads:
                reads = (*reads, _FPU_STATUS)
            if name not in {"FNINIT", "FNCLEX", "FNSTSW"} and _FPU_CONTROL not in reads:
                reads = (*reads, _FPU_CONTROL)
            if _FPU_STATUS not in writes:
                writes = (*writes, _FPU_STATUS)
            # Vol. 1 §§8.1.8–10 and 8.3.11. Besides FIP, a non-control
            # operation can record its operand address and opcode. FDP
            # is undefined for register forms. Four controls update FIP
            # alone. Reset and restore already write all three fields.
            fip = next((s for s in writes if s.name == "FPUInstructionPointer"), None)
            if fip is not None and name not in {"FNOP", "FINCSTP", "FDECSTP", "FFREE"}:
                fdp = replace(fip, name="FPUDataPointer")
                writes = tuple(dict.fromkeys((*writes, fdp, _FPU_OPCODE)))
            # Vol. 1 §8.1.7. Loading or saving the environment classifies
            # nonempty slots from their data. FRSTOR supplies fresh data.
            if name in {"FLDENV", "FNSTENV", "FSTENV"}:
                reads = (*reads, *_FPU_STACK)
            elif name == "FFREE":
                # ST(i) selects which tag becomes empty.
                reads = tuple(s for s in reads if s not in _FPU_STACK) + (_FPU_TAG,)
            elif name not in {"FINCSTP", "FDECSTP", "FRSTOR"}:
                # A push or source checks occupancy. Popping or storing
                # a stack result changes tags. Rotating TOP alone does not.
                result = any(s in _FPU_STACK for s in writes)
                if (result or any(s in _FPU_STACK for s in reads)) and _FPU_TAG not in reads:
                    reads = (*reads, _FPU_TAG)
                if result and _FPU_TAG not in writes:
                    writes = (*writes, _FPU_TAG)
        elif raw.startswith(b"\x0f") and (
            name == "EMMS" or any(s.name.startswith("MM") for s in reads + writes)
        ):
            # Vol. 3A Table 14-2 and §14.5.1. Check pending #MF, reset
            # TOP, then empty (EMMS) or validate every tag. MM registers
            # alias physical slots. ST(i) depends on TOP, so the shared
            # status and tag words order both views even for MM reads.
            reads = tuple(dict.fromkeys((*reads, _FPU_STATUS, _FPU_CONTROL)))
            writes = tuple(dict.fromkeys((*writes, _FPU_STATUS, _FPU_TAG)))
        # The flags image assembled for PUSHF is a temporary. POPF only
        # updates bits writable at the current privilege level.
        if name in {"PUSHF", "PUSHFD", "PUSHFQ"}:
            writes = tuple(s for s in writes if s.kind is not StateSpaceKind.FLAG)
        if name in {"POPF", "POPFD", "POPFQ"} and not any(s.kind is StateSpaceKind.FLAG for s in reads):
            reads = (*reads, StateSpace(StateSpaceKind.FLAG, "flags", 1))
        control, status = _mxcsr_effects(name, data[:resolved.length])
        if control and _MXCSR not in reads:
            reads = (*reads, _MXCSR)
        if status and _MXCSR not in writes:
            writes = (*writes, _MXCSR)
        return writes, reads

    def _find_relative_displacement(self, resolved: ResolvedConstructor) -> tuple[int, int] | None:
        # SDM vol. 2B NOP. Stop at the NOP constructor, including under
        # prefix wrappers. Its ModR/M operand encodes length only. Other
        # hints, including PREFETCHh, can consume a PC-relative address.
        if resolved.constructor.printed_mnemonic == "NOP":
            return None
        return super()._find_relative_displacement(resolved)

    @staticmethod
    def next_address(address: int, length: int) -> int:
        return (address + length) & RIP_MASK

    @staticmethod
    def _relative_to_eip(resolved: ResolvedConstructor) -> bool:
        # 67H does not change the PC width of a direct branch. Match the
        # address operand itself, including a displacement before an imm8.
        return any(
            op.operand.name == "pcRelSimm32_32"
            or op.resolved is not None and X86Spec._relative_to_eip(op.resolved)
            for op in resolved.operands
        )

    def normalize_relative_target(
        self, resolved: ResolvedConstructor, data: bytes, target: int, size: int,
    ) -> int:
        # Intel SDM vol. 2A §2.2.1.6. A 32-bit address size truncates
        # the sum, so the zero-extended target may be above or below RIP.
        return target & (0xffffffff if self._relative_to_eip(resolved) else RIP_MASK)

    def relative_displacement(
        self, resolved: ResolvedConstructor, data: bytes, target: int, address: int, size: int,
    ) -> int:
        # Compute a signed difference in the address width first. The
        # encoder still requires that difference to fit the original field.
        sign = 1 << (31 if self._relative_to_eip(resolved) else 63)
        displacement = target - (address + resolved.length)
        return (displacement + sign) % (2 * sign) - sign


class X86Sleigher(Sleigher):
    """Decode x86-64 instructions from the pinned Ghidra SLA specification."""

    spec_type = X86Spec
    context_defaults = {
        "longMode": 1,
        "addrsize": 2,
        "opsize": 1,
        "rexprefix": 0,
    }

    def __init__(self, spec_path: str | Path | None = None) -> None:
        super().__init__(spec_path or DEFAULT_SPEC_PATH)

    def reassemble(self, instruction: Instruction, new_address: int) -> Instruction | None:
        # Targets wrap, but an instruction must occupy a contiguous range.
        if not 0 <= new_address < new_address + instruction.length <= 1 << 64:
            return None
        return super().reassemble(instruction, new_address)

    def _resolve_first(self, data: bytes, address: int) -> tuple[bytes, ResolvedConstructor | None]:
        # A short transfer's validity depends on the PC, which is not
        # part of the cached constructor lookup.
        if ambiguous_near_transfer(data[:15], address):
            return data[:15], None
        return super()._resolve_first(data, address)


class X86_32Spec(X86Spec):
    """IA-32 register aliasing, calling convention, and EIP arithmetic."""

    _ia32 = True
    _callee_saved_registers = frozenset({"EBX", "EBP", "ESI", "EDI"})
    # Stack arguments are covered by memory. Include register arguments used
    # by regparm, fastcall, and scalar/vector extensions to the ABI.
    _call_argument_registers = frozenset({"EAX", "ECX", "EDX", "ESP", *(f"ZMM{i}" for i in range(8))})
    _gpr_parents = dict(zip(
        ("RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RSP", "RBP", "RIP"),
        ("EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "ESP", "EBP", "EIP"),
        strict=True,
    ))

    @staticmethod
    def _register_parent(name: str) -> str | None:
        parent = _canonical_register_parent(name)
        return X86_32Spec._gpr_parents.get(parent, parent)

    @staticmethod
    def next_address(address: int, length: int) -> int:
        return (address + length) & 0xFFFFFFFF

    @staticmethod
    def _relative_mask(data: bytes, size: int) -> int:
        if data[-size - 2:-size] == b"\xc7\xf8":
            # XBEGIN sign-extends rel16 to 32 bits without truncating EIP.
            return 0xFFFFFFFF
        for byte in data:
            if byte == 0x66:
                return 0xFFFF
            if byte not in (0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67, 0xF0, 0xF2, 0xF3):
                break
        return 0xFFFF if size == 2 else 0xFFFFFFFF

    def normalize_relative_target(
        self, resolved: ResolvedConstructor, data: bytes, target: int, size: int,
    ) -> int:
        return target & self._relative_mask(data[:resolved.length], size)

    def relative_displacement(
        self, resolved: ResolvedConstructor, data: bytes, target: int, address: int, size: int,
    ) -> int:
        mask = self._relative_mask(data[:resolved.length], size)
        if not 0 <= target <= mask or not 0 <= address <= 0xFFFFFFFF:
            raise ValueError(f"target {target:#x} or source {address:#x} is outside the x86-32 branch address range")
        displacement = (target - self.next_address(address, resolved.length)) & mask
        sign = (mask + 1) >> 1
        return displacement - (mask + 1) if displacement >= sign else displacement


class X86_32Sleigher(Sleigher):
    """Decode protected-mode instructions from Ghidra's x86 (LE, 32-bit) spec."""

    context_defaults = {"addrsize": 1, "opsize": 1}
    spec_type = X86_32Spec

    def __init__(self) -> None:
        super().__init__(DEFAULT_SPEC_PATH.with_name("ia32.sla"))
