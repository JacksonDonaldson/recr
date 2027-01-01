# IR model and ISA contract

Data model and ISA encoding contract shared by the uplifter, optimizers,
and ISAs. Referenced from plan.txt.

Types:

    class Address:
        enum kind: absolute, UNK_LOCAL, UNK_NONLOCAL
        ulonglong value        # only set when kind == absolute

        UNK_LOCAL: the instruction has targets inside the current function that
            cannot be resolved to a finite set (e.g. an indirect jump through a table).
        UNK_NONLOCAL: the target is outside the function or is not a known function entry.

    class StateSpace:
        enum kind: register, flag, memory
        string name
        uint size

        registers are canonical - sub-registers map to their parent
        flags are one state space
        memory is conservatively aliased until an alias analysis exists
        for memory: base, index, scale, displacement, or an opaque alias set

    class Instruction:
        bytestring original_data
        enum type:
            call
            call_indirect
            branch
            ret
            nop
            arithmetic
            rip_relative
            pc_relative     # forms a PC-relative address without jumping
            outline_result_call

        BasicBlock outline_target  # shared body for an outline_result_call or tail branch
        uint length
        ulonglong address

        list[StateSpace] modifies
        list[StateSpace] depends_on
        list[Address] flows_from
        list[Address] flows_to
        bool context_dependent  # cannot relocate independently of its decode context
        bool thumb_ee  # ThumbEE execution state for ARMv7-A
        bool fixed_load_address  # A64 address materialization may use absolute constants

    class BasicBlock:
        list[Instruction] instructions
        bool used_for_outlining
        bool tail_referenced  # an independent reference prevents sharing the ending
        Address start_location
        Function containing_function

        a basic block is a maximal straight-line sequence ending at a branch or return;
        calls do not end a block.  It owns its instructions.

    class Function:
        name
        file_offset
        start_address
        length              # declared extent; outlining never moves it

        list[BasicBlock] basic_blocks
        list[Reference] incoming_references
        list[Reference] outgoing_references
        alignment_gaps      # half-open absolute ranges of alignment NOPs
        arm_state           # armv7a or armv7a_thumb after verification, otherwise None

        One ARMv7-A function uses one instruction state across its ranges.
        Its entry and flow addresses have bit zero clear. Scans share all
        destinations across states. Outline matches use one state each.

        function has_unk_local_reference:
            return any(ref.to.kind == UNK_LOCAL for ref in outgoing_references)

        a function owns its basic blocks, not its instructions

        Rejoined Ghidra functions include the alignment NOPs in their
        original extent. Only these verified gaps can contain unreachable
        padding. Each begins after a terminator and ends on an instruction
        boundary. The padding does not establish reachability of later code.

        For split Ghidra hooks, start_address is the callable entry
        and must start one of the declared ranges. Length sums the
        sizes of all ranges, including those before the entry. Use
        the ranges for bounds. Only the declared ranges own
        instructions, and edges between them are internal in either
        direction. The blocks remain in address order. The function
        stays out of compaction.

        Outlining can free a tail or a range between blocks inside the
        declared extent. An unconditional branch skips each interior range.
        The optimizer reports the ranges as FreeSpace and preserves length.

    class Reference:
        Address from
        Address to

    class JumpRange:
        int minimum
        int maximum

        Inclusive offsets from the start of a fixed-width direct jump.

    class FreeSpace:
        Address start
        uint size
        string diagnostic

Canonical encoding:

    The call outliner compares position-invariant byte keys. Equal keys
    must imply equal instruction lengths, operands and absolute targets.
    Use Instruction.length to size the code. The key can be longer.

ISA contract:

    class ISA:
        supports_outlining: bool
        track_interior_references: bool
        function disassemble(binary, address) -> Instruction
        function prepare_disassembly(binary, functions)
        function apply_decode_context(instructions)
        function decode_flows(binary, address) -> DecodedFlow
        function decode_range(binary, start, end) -> Iterator[DecodedFlow | None]
        function decode_control_flow_range(binary, start, end)
                -> Iterator[DecodedFlow]
        pointer_size: int
        function is_outlinable(instruction) -> bool
        function is_call_outlinable(instruction) -> bool
        function outline_key(instruction) -> bytes | None
        function tail_context(function) -> bool
        function is_tail_return(instruction) -> bool
        function is_tail_jump(instruction) -> bool
        function short_tail_branch(ending) -> Instruction | None
        function outline_tail(block) -> (first_start, last_start) | None
        function make_tail_branch() -> Instruction
        function can_reorder_across(instruction) -> bool
        function add_extra_stack_space(instruction, pointer_size) -> Instruction
        function make_call_instruction() -> Instruction
        function make_outline_skip(function, address, resume) -> Instruction | None
        function outline_call_target_bounds(first, last) -> (min, max) | None
        function outline_call_target_intervals(first, last) -> tuple[(min, max), ...] | None
        function outline_body_starts(instructions, first, last, bounds) -> Iterator[int]
        function jump_displacement_range() -> JumpRange
        function make_return_instruction() -> Instruction
        function make_return_for_call(call) -> Instruction
        function uses_red_zone(function) -> bool
        function outline_context(functions, *, callers=None) -> context manager
        function can_outline_region(function, block, instructions,
                window_start, window_length) -> bool
        function relocate_instruction(instruction, new_base_address) -> Instruction
        function set_instruction_target(instruction, new_target_address) -> Instruction
        function can_encode(instruction, address) -> bool
        function required_length(instruction, address) -> uint
        function try_interpret_as_pointer(binary, offset) -> set[Address]
        function iter_pointer_references(binary, start, end, targets)
                -> Iterator[(address, target)]
        function iter_control_flow_references(binary, start, end, targets)
                -> Iterator[(address, target)]
        function iter_address_references(binary, start, end, targets)
                -> Iterator[(address, target)]

        pointer_size is the architecture's native pointer width in bytes. On
        x86-64 it is also the size of the implicit stack push at an outline call.
        An ISA opts in to outlining with supports_outlining after implementing
        its call, return, and site-safety rules.

        make_call_instruction returns an untargeted direct call with the
        instruction's final length.  make_return_instruction returns the return
        used to end a shared block.  The outliner patches the call's target with
        set_instruction_target after placing the shared block.

        is_outlinable must hold for every extracted instruction.
        is_call_outlinable restricts the call matcher to the subset safe
        to consider under a new link. It defaults to is_outlinable.
        The call also needs the region proof below.

        outline_key returns the matching key for a call-outlinable instruction
        or None to exclude it. The default uses the bytes after checked
        relocation to address zero. On x86-64 a RIP-relative key records the
        full absolute target and preserves all bytes outside the displacement
        field. Placement still requires can_encode at each actual destination.

        tail_context admits a function for non-linking transfers. It defaults
        to false. For each terminal block, outline_tail returns the inclusive
        interval of allowed suffix starts or None. Each body instruction must
        be outlinable, contiguous and fall through to the next. No interior
        entry or context-dependent instruction may be included. The exit
        must separately pass is_tail_return (by default the ISA's exact
        return) or is_tail_jump (by default false). The latter requires
        an unconditional direct branch with no effect other than changing
        the PC and one absolute destination outside the function.

        Match in order, preserving duplicates. Use the original return
        encoding or an equal-width jump to the same absolute destination.
        Check can_encode and relocation of every source at the shared PC.
        Reject changes to body bytes, return bytes or jump destinations.
        No stack bias applies. A fault sees the original effective address
        and register values at the relocated instruction PC.

        make_tail_branch builds a non-linking BRANCH with the outline
        call's size and reach. short_tail_branch can offer a shorter form
        for a known target. RISC-V permits C.J only if the identical ending
        includes a compressed instruction. Both forms must reach one successor and
        preserve all state except the PC. A retained suffix becomes a
        basic block of its original function. Only a newly allocated
        body counts against free space.

        make_return_for_call builds the shared return from one patched
        call. All sites must agree on the return encoding. The default
        calls make_return_instruction.

        make_outline_skip normally returns None so the remaining code can
        move up. To preserve later instruction addresses, it can emit a
        state-preserving unconditional branch from the outline call's
        return address to resume, the end of the reordered window. The
        branch must encode at that address and leave a positive gap. Raise
        ValueError if a required branch cannot be emitted. The branch ends
        a block and its length counts against the savings at this site.

        outline_call_target_bounds can give inclusive bounds for a destination
        reachable from both source addresses. An empty interval rejects all
        destinations. None leaves the search unrestricted. Every candidate
        still requires the final set_instruction_target check.

        outline_call_target_intervals covers destinations reachable from any
        call site in an inclusive source extent. It can return multiple
        inclusive intervals for wrapped address spaces, or None when the ISA
        has no bound. The intervals may include unencodable addresses. They
        only rule out placements and every chosen encoding is still validated.

        outline_body_starts suggests addresses within one free range and
        the inclusive call bounds. The default uses the endpoints. PowerPC
        tries each four-byte position in a 64-byte block when a shared body
        includes prefixes. The outliner checks every instruction at its
        actual address before accepting a placement.

        jump_displacement_range describes the recompiler's direct entry,
        return, and fragment jumps without address wrapping. Placement uses
        it to constrain source or destination addresses and still validates
        the final encoding, including alignment.

        uses_red_zone tracks the stack depth through the function's control-flow
        graph.  It returns true when a memory access is below the current RSP,
        including RBP-relative locals in a frame-pointer function that never
        subtracts from RSP, and when a stack-pointer update cannot be modeled.

        outline_context scopes ISA analysis to one selection pass over
        unchanged functions. Only eligible functions can supply callee
        proofs. The optional callers collection supplies all lifted functions,
        including protected ones, to check for alternate entries into address
        calculations. It defaults to the eligible functions. It cannot prove
        that all callers are known. The default implementation does nothing.

        can_outline_region decides whether replacing
        instructions[window_start:window_start + window_length] with a call can
        be done without changing behavior.
        instructions is the block's instruction order after the outliner
        reorders it.  The default implementation returns true.  An ISA that
        pushes a return address over the red zone overrides it to prove that
        the slot the call writes is dead on every path: the moved window must
        not touch the slot, and the slot must not be read before a covering
        write, a call at the same stack depth, or a return makes it dead.
        Instructions that copy RSP or RBP into another register, or compute an
        RSP- or RBP-relative address with LEA, reject the site because the
        analysis cannot follow the alias. Vector indices can reach the
        return slot through a stack or frame base. A masked store cannot
        prove that any particular byte was overwritten. On x86-64 an
        FS or GS base and 32-bit address truncation each prevent the
        stack walk from proving a fixed offset from RSP or RBP.
        A downward adjustment of RSP or a restore from a lower RBP
        can expose a previously popped slot. Account for the subsequent
        read even when no memory operand uses a negative displacement.
        LEAVE reads the saved frame pointer after restoring RSP.

        On both x86 targets STI can inhibit interrupts through the next
        instruction when IF starts clear. MOV to SS and, in 32-bit mode,
        POP SS also protect the next instruction. These instructions stay
        fixed and cannot be reordered. Their functions are excluded from
        outlining, since a new call or jump could consume the interrupt
        shadow even across a block boundary.
        ENDBR32 in IA-32 and ENDBR64 in 64-bit mode must remain at the
        original indirect target. No instruction can move across them.

        On both x86 targets MOV to CR0, CR3 or CR4, WRMSR, WRMSRNS and VMFUNC
        can change mappings or permissions for the next fetch. They stay fixed
        and exclude the function from outlining. The same applies to WRMSRLIST
        in long mode. Fences, serializing operations,
        port I/O, locked instructions (including memory XCHG), x87 controls,
        MXCSR transfers and XGETBV cannot enter an outline window or move
        across one. A barrier can still permit relocation in program order.
        WBNOINVD, XSUSLDTRK, XRESLDTRK and long-mode CLUI are such barriers.
        Cache state, transactional load tracking and UIF are implicit.
        VMX operations are ordering barriers. VMREAD and VMWRITE update
        status flags. VMREAD failure can leave its destination intact,
        so a memory destination cannot prove a return slot overwritten.
        MOVDIRI, shadow-stack operations and enclave operations are also
        ordering barriers. RDSSP reads CR4, SSP and its old destination,
        which it preserves when the shadow stack is disabled. INCSSP
        reads CR4, SSP, the count register and shadow-stack memory.
        RSTORSSP, SAVEPREVSSP, SETSSBSY and CLRSSBSY read CR4, access
        eight-byte shadow-stack tokens and write SSP. RSTORSSP reads
        the old SSP. SAVEPREVSSP reads SSP and CF, can read a four-byte
        alignment hole on IA-32 and writes both a zero dword and a token.
        SETSSBSY reads IA32_PL0_SSP. RSTORSSP and CLRSSBSY write flags.
        A shadow-stack write cannot prove an ordinary stack slot dead.
        Functions accessing the shadow stack explicitly cannot use
        call-based outlines. A new shadow return slot could be observed
        after RET or the call could use an invalid SSP. Non-linking tail
        branches do not push a return address.
        On x86-64, AMX palette 1 has eight 1024-byte tile registers
        TMM0 through TMM7 and a 64-byte TILECFG. Tile operations stay
        ordered. The stride and row count of tile transfers can vary,
        so a stack-based transfer cannot prove the return slot is dead.
        SIMD instructions read MXCSR when they depend on its controls or
        preserve its sticky status bits, and write it when they can set them.
        The x87 condition codes alias both flags and FPUStatusWord. Waiting
        forms read the status and control words to check pending exceptions.
        MMX register operations and EMMS check pending exceptions and reset
        TOP in FPUStatusWord. MMX register operations mark all tags valid.
        EMMS marks them empty. Both write the FPUTagWord that x87 stack
        operations use to check and update register occupancy.
        Non-control x87 operations can write FPUInstructionPointer,
        FPUDataPointer and FPULastInstructionOpcode. The latter two
        writes cover differences in processor features, exception state
        and opcode compatibility mode. Without a memory operand the
        data pointer is undefined. Of these fields FNOP, FINCSTP,
        FDECSTP and FFREE write only the instruction pointer.
        In both x86 modes, instructions recording their own x87 PC stay
        fixed when an environment save can expose that address. Otherwise
        they can move subject to the usual encoding and ordering checks.
        MOV with DR4 or DR5 reads CR4 and aliases DR6 or DR7 when CR4.DE
        is clear. It must keep its address because CR4.DE can cause #UD.

        Both x86 modes preserve the address of every original direct and
        indirect call. A callee can read the return address as data. An
        earlier outline uses make_outline_skip to keep later calls in
        place. A synthesized outline call has no original PC to preserve.

        On x86-64 the stack walk counts a zero-displacement CALL rel32
        as an eight-byte push. With CET shadow stacks enabled, only a
        nonzero displacement also pushes a shadow-stack entry.
        Both register encodings of POP RSP replace the stack pointer
        with an unknown value. POP RBP clears the known frame offset.
        POP reads the old stack top before using the incremented stack
        pointer to address a memory destination.

        On x86-32 the same stack-slot proof tracks ESP and EBP. The call
        pushes four bytes. Rewriting rejects indexed or segmented stack
        accesses and 16-bit stack addressing when it cannot prove the slot
        dead. The proof follows later ESP adjustments even when all stack
        accesses are at or above ESP. LSS has no interrupt shadow and can
        relocate. In 32-bit mode it can change both the stack base and the
        choice of ESP or SP for implicit stack accesses. It therefore blocks
        reordering and excludes its function from outlining in that mode.
        The stack walk models an unprefixed
        CALL rel32 with zero displacement followed in the same block by a
        one-byte POP to a register other than ESP as a push and pop.

        On RISC-V, outline_link_mask takes the same arguments as
        can_outline_region and returns bit n for each usable register xn.
        A call can use any integer register except zero, sp, gp and tp.
        It must be dead at the reordered window's exit and the window
        must neither read nor write it. Each shared body uses a single
        register valid at every participating site. Pass its number to
        make_call_instruction and derive the matching return from JAL's rd.
        Only synthesized calls carry the explicit continuation for a JAL
        outside the conventional ra and t0 pair. Raw decoding still reports
        these as branches.

        Every original return makes all candidates live. Track each value
        through eligible direct and statically resolved callees. A read
        before an overwrite blocks borrowing that register. If a path can
        return the value unchanged, continue checking the caller's suffix.
        Unresolved calls keep all candidates live except an explicit link
        destination overwritten without first reading it. A non-linking
        jump preserves each later call's PC and link value. Functions with
        LR/SC instructions are ineligible because a new jump can change the
        reservation sequence's forward-progress guarantees.
        Under Zihintntl, NTL and C.NTL exclude the function from outlining
        to preserve adjacency to the next instruction. Enabling the extension
        alone imposes no such restriction.
        An EBREAK followed by the exact semihosting exit marker excludes
        the function from call and tail outlining. A debugger can test
        the four preceding bytes for the entry marker, even across an
        instruction boundary. Each instruction contributing bytes to an
        existing marker must remain in place. Retargeting a branch must
        preserve whether its upper parcel completes the entry marker.
        Cross-function reads of either marker protect the observed bytes
        from compaction and reuse even if the export omits the breakpoint.

        Cortex-M3 and AArch64 preserve the PCs of recursive BLs to the
        function entry and ADRs targeting addresses outside its extent.
        Neither instruction can enter a window or be reordered across it.
        An earlier window requires make_outline_skip to keep the original
        link or address value. Calls into the function interior and other
        PC-relative data forms exclude the function from outlining.
        A32 and Thumb literal references cover every halfword touched
        by the memory operation. A function entry can be the second word
        of a doubleword access. Both states share these observations.

        On 32-bit ARM, BL writes LR and leaves SP alone. A BL-based window
        must neither read nor write LR. The reordered continuation and all
        successor paths must leave the old LR dead. An unpredicated link
        write or an ABI return through the stack can end the proof.

        On AArch64, BL writes X30 and leaves SP alone. A BL-based window
        must neither read nor write X30. Every continuation must overwrite
        the old value before reading it or return through a different
        register.

        On MIPS, a delayed transfer and its four-byte slot form one
        eight-byte IR instruction. The continuation is PC + 8. Both
        words must be legal. Include slot effects on a likely branch
        unless its predicate is provably false. Keep the encoded target
        for reference scans and relocation even when the slot is annulled.
        A separate scan includes possible external entries at PC + 4.
        A reachable SYSCALL, BREAK or SDBBP in the slot makes the
        bundle fixed and contributes the full exception-handler state.
        Original calls stay fixed. Synthesized JAL, J and JR transfers
        use a NOP slot. JAL can borrow ra only when the old value is
        dead on every path. J and JAL take their high bits from PC + 4,
        so JumpRange.sources and destinations use the corresponding
        256 MiB region. Conditional displacements use signed word offsets
        from PC + 4. GPRs use full-width ABI names and zero has no state.
        Each floating-point register has a canonical 64-bit state. Ordinary
        O32 doubles and high words alias an even/odd pair in FR=0.
        N64 and FR=1 use individual registers. For unspecified O32 FR,
        include both aliases where FR=0 is legal for the whole word.
        An odd double or high-word operand requires FR=1 for all operands.
        Loads and stores use the transfer width in bytes, including the
        aligned unit size for partial left/right transfers. Protect every
        instruction word touched by the actual transfer. Opaque memory
        effects retain width zero. CP0 and CP2 each use one shared state.
        MFC0 can read PRId, Config1, Config3 and BadVAddr at a new PC
        in the same execution context. Native DMFC0 can read BadVAddr.
        These accesses retain their order. Writes and transfers subject
        to CP0 hazards remain fixed. Standard memory and execution
        barriers permit only ordered relocation preserving their sequence.
        CTC1 rechecks the resulting FCSR, including the unimplemented
        operation cause. Only a zero write to FEXR or FCSR can move.
        Other writes fix the instruction or active slot bundle.
        Exception returns ERET and DERET are fixed four-byte RETs without
        a delay slot. ERET also clears the reservation. All floating
        condition codes and exception flags alias FCSR. FIR is a separate
        read-only 32-bit state. Calls include
        hard-float argument and caller-saved register effects.

        On PowerPC, BL writes LR without changing r1. Every continuation
        must overwrite LR before a read. The shared body ends in BLR.
        PPR and PPR32 share one state, including the priority changes
        encoded by specific non-recording OR instructions.
        Existing calls and synchronization barriers stay at their original
        PCs. Earlier windows use make_outline_skip. Direct calls into the
        function interior, traps and reservations exclude the function.
        A BL-based window cannot rely on memory, special state, r1, r2 or r13.

        can_reorder_across allows architectures to mark barriers in addition
        to the outliner's register and memory dependency checks. RISC-V keeps
        calls, atomics, system instructions, and PC-relative instructions in
        place during block reordering.

        try_interpret_as_pointer reads pointer-sized and 32-bit values in the
        target byte order at offset, and returns every Address that could be read.  A
        width whose read would cross unmapped memory is omitted, so an offset
        near the end of a mapped range can still yield a 32-bit address.
        On x86-64 each 32-bit word yields both its zero-extended and its
        sign-extended 64-bit address. Report identical readings only once.
        On AMD64 PE, a nonzero unsigned 32-bit value below SizeOfImage
        also yields the preferred image base plus that RVA. The exclusive
        EndAddress field of a validated RUNTIME_FUNCTION records a bound
        and does not add an RVA reading.

        decode_flows returns the address, length, type, and flows_to of the
        instruction at address without computing modifies or depends_on.  Those
        state effects dominate decode cost, and a whole-image cross-reference
        scan only needs control flow.  The reported fields are identical to
        disassemble's, and the same ValueError is raised when no instruction
        decodes.

        decode_range decodes one instruction at every address in [start, end),
        yielding None where nothing decodes.  It is the whole-image form of
        decode_flows: element i is decode_flows(start + i) or None.  An ISA may
        override it to batch the work, but the results must not differ.

        decode_control_flow_range is decode_range restricted to the flows that
        can produce a cross-reference.  Straight-line instructions are dropped
        because their only flow is the fallthrough, which the sliding scan
        omits.
        It must never drop a flow the default filter would have kept.

        iter_pointer_references yields (address, target) for every address in
        [start, end) whose pointer readings include a value in targets.  It
        matches calling try_interpret_as_pointer at each address.

        iter_control_flow_references yields absolute targets in targets from
        decode_control_flow_range in the same order. It omits fallthrough
        edges unless the decoded instruction is a branch.

        Separately, the uplifter follows executable paths from known roots
        through callers absent from the function list. A reachable fallthrough
        or call continuation into a listed function creates a reference from
        the preceding instruction. Preserve the distinction between entry and
        interior targets. Skip a known non-returning call's continuation only
        if the call must execute and transfer to its callee.
        Through unlisted Thumb code, track ITSTATE per path. A skipped
        branch or return continues at the next instruction. Reject a
        transfer into a listed function with ITSTATE still active.
        If a reachable unlisted instruction spans a listed entry, record
        that entry in accessed_code and add an incoming reference. An
        operand or delay slot can occupy the entire listed function.

        iter_address_references yields (address, target) for target addresses
        formed across instruction sequences in [start, end). The source is
        the instruction that materializes or consumes the address. For example,
        RISC-V uses LUI or AUIPC to form a base and a separate instruction to
        apply the signed low offset. A scanner may overestimate references.

        prepare_disassembly can batch work for upcoming disassemble calls over
        the supplied function extents. Disassembly results and errors match
        decoding without this hint. A cached result applies to one image revision.

        apply_decode_context annotates a decoded linear function before CFG
        recovery. Thumb decoders mark IT members as context_dependent,
        add the xPSR dependency for conditional execution, suppress
        implicit narrow flag updates, and include the skipped path for a
        predicated return or branch. IT AL always executes its members.
        An unconditional BLX cannot skip its callee. Context-dependent
        instructions require their original execution context. Single-address
        flow queries decode without an enclosing IT block. The encoder may
        allow a new PC within the same context. Outlining, reordering and
        trampoline entry require their own checks.

        For AArch64 ADR and ADRP, disassemble records fixed_load_address
        only when the binary guarantees a fixed load address. Relative
        rewrites retain this permission. Without it, relocation must
        preserve the load bias and cannot substitute an absolute constant.

        AArch64 marks landing pads, pointer authentication, and exclusive
        accesses as context-dependent. These instructions cannot move into a
        hook trampoline. Data authentication with PC-independent operands
        and selected system writes can move within the original privilege
        and register context. Reads of TPIDR_EL0, NZCV, FPCR and FPSR
        can move into a trampoline and retain their state dependencies.

        track_interior_references opts in to scanning for references to
        interior instruction addresses as well as entries. An interior
        reference from outside the extent preserves the owning function.

        disassemble fills flows_to:
            straight-line instruction: [address + length]
            direct conditional branch: [target, address + length]
            direct unconditional branch: [target]
            direct call: [target, address + length]
            indirect branch: [UNK_LOCAL]
            indirect call: [UNK_NONLOCAL, address + length]
            return: []
            flows_from is left empty; the code-flow recovery pass fills it.

        On x86 and RISC-V an explicit target equal to the continuation appears once.
        The instruction type still distinguishes a transfer from fallthrough.

        On MIPS, a reachable SYSCALL, BREAK or SDBBP in a delay slot
        adds UNK_NONLOCAL after the normal transfer edges unless already
        present. The transfer keeps its original type. The handler edge
        does not create fallthrough for a jump or return. A handler can
        bypass a no-return call, so retain the call's continuation.

        On ARMv7-A an A32 ALU branch can have more than one explicit
        destination. ALUWritePC uses bit zero to select instruction state.
        List UNK_LOCAL first if an outcome is unresolved or unpredictable,
        then each known address once with bit zero cleared, considering
        carry clear before carry set when both can satisfy the predicate.
        A failed predicate adds the continuation last even when it repeats
        a destination. An unconditional branch never has fallthrough.
        The MOV PC,LR return idiom retains its RET classification.

        An A32 ALU exception return with an immediate or shifted
        register operand lists known targets after restoring the instruction
        state. Ignore bit zero when deciding whether a target is known.
        Consider carry clear before carry set when both satisfy the
        predicate, and word alignment before halfword alignment for each
        result. Keep the first occurrence of each explicit address. Append
        the predicate fallback last even when it repeats an explicit target.
        In ordinary Thumb state, ENTERX is a fixed BRANCH to PC + 4 in
        ThumbEE state, with no Thumb fallthrough. LEAVEX acts as a NOP.
        Neither is legal in an IT block. Instruction.thumb_ee records
        execution in ThumbEE, where LEAVEX switches back to Thumb and
        ENTERX acts as a NOP. Relocate within the original execution state.
        A check branches to UNK_NONLOCAL before its success edges. Its
        handler sees PC + 4 with bit zero set in LR. An unlinked handler
        branch has only UNK_NONLOCAL. A linked one is CALL_INDIRECT.
        A32 BX PC targets PC + 8 and can become B or an immediate ALU
        write to PC with the same predicate and no flag update.
        A word-aligned Thumb BX PC switches to ARM at PC + 4 and stays fixed.
        Thumb MOV PC,PC T1 stays in Thumb state and can become narrow B.
        A wide Thumb ADR may drop its PC dependency by becoming MOVW,
        MOV.W or MVN.W.
        An A64 ADR may use ADRP for a page-aligned result.

        On both x86 targets, ENCLU has a possible UNK_LOCAL branch and
        fallthrough. EENTER can expose the next PC, so ENCLU stays fixed.
        ENCLS and ENCLV fall through and can move. All three conservatively
        read and write the tracked state because EAX selects the operation.
        TDCALL and the long-mode SEAMCALL and SEAMRET transfers stay fixed
        because they can switch VM contexts. SEAMOPS can move in order.

        fallthrough_target returns the implicit next address of a decoded
        instruction, or None when there is no implicit continuation. An
        unconditional jump can target the next address explicitly, so
        flows_to alone can be ambiguous.

        call_may_be_skipped reports whether a CALL can fall through without
        invoking its target in its decoded context. At a function boundary
        the uplifter can accept an unconditional CALL to a known absolute
        no-return entry as a terminator.
        This leaves the decoded continuation in flows_to for conservative
        control-flow analysis.

        disassemble models unknown transfers conservatively using the
        architecture's calling convention. On x86-64:
            calls depend on the System V AMD64 argument state (RDI, RSI, RDX,
            RCX, R8, R9, ZMM0-ZMM7, RAX for varargs, R10 for the static
            chain of nested functions, RSP, and memory)
            calls, returns, and indirect branches clobber every tracked state
            space except callee-saved RBX, RBP, R12-R15

        On x86-32, the full-width integer register is the canonical state
        for each subregister (for example AH aliases EAX). Calls depend on
        stack and memory state, argument registers used by register-passing
        conventions, and SIMD argument registers. EBX, EBP, ESI, and EDI
        are callee-saved. The decoder reports unsigned 32-bit EIP values.
        Relative CALL, JMP, Jcc and LOOP forms with a 16-bit operand size
        use a truncated branch target. XBEGIN sign-extends its displacement
        and keeps the full EIP. The reference scan also recognizes common
        call/pop and PC-thunk ADD and LEA sequences.

        On RISC-V, state uses ABI register names at their full width. The
        immutable zero register contributes no state. CSR accesses share one
        csreg space and alias floating-point status and rounding state. Calls
        conservatively depend on integer and floating-point argument registers,
        SP, GP, TP, and memory. Unknown transfers preserve the integer
        callee-saved registers, SP, GP, and TP. Every FP view aliases the full
        FLEN register, including compressed transfers and scalar operands of
        vector operations. F alone uses 32 bits, D uses 64 and Q uses 128.
        Zfinx-family operands use integer state. RV32
        double-width pairs name both registers, except that a pair beginning
        at zero contributes no state. Vector groups of unknown runtime size
        conservatively alias the vector file. Widening and narrowing
        operations require a supported source and destination width pair.
        Scalar FLEN alone does not establish vector floating-point support.
        CM.JT has an unknown local
        target. CM.JALT has an unknown nonlocal target and a continuation.
        CM.POPRET and CM.POPRETZ are returns.

        On 32-bit ARM, registers use r0-r12, sp, lr, and pc. Flags alias xPSR,
        including GE and Q. Each pair of S registers aliases one D register.
        On ARMv7-A, Qn aliases D(2n) and D(2n+1). A lane write depends
        on the retained bits of the destination register. CP14 and CP15
        transfers share system state. CP14 reads with side effects also
        modify that state. DCC loads and stores access one word. MRC to
        APSR_nzcv preserves the other xPSR bits. MRS CPSR can read both
        flags and system state. Writes that can change instruction translation
        stay fixed. System state access precludes an entry trampoline.
        FP instructions conservatively read and write FPSCR. On FP-capable
        profiles calls include volatile FP registers in the clobbered state.
        Exception and system effects are tracked conservatively. Code addresses
        are even. The reference scan clears the Thumb bit when reading a
        32-bit function pointer. ELF relocation writes the Thumb bit when
        materializing a Thumb function pointer. A32 pointers are word aligned.

        On PowerPC, r0-r31, lr, ctr and xer are 64-bit state spaces in
        both computation modes. PC uses the effective address width.
        SPR transfers use the selector and direction to determine whether
        they can move in order. A read of SRR0 observes a saved address.
        A return through SRR0 or a write changing translation stays fixed.
        A zero RA field in base-or-zero operands omits the base read.
        All condition fields alias cr. Partial updates read the incoming
        cr to preserve the unselected fields. Scalar floating registers alias the
        low 32 VSX registers, named vs0-vs31 on PPC64 and f0-f31 on PPC32.
        Vector registers alias vs32-vs63. Each accumulator aliases four
        consecutive low VSX registers. Reservation, vector status and
        floating-point status are tracked separately. BCTAR uses TAR.
        Prefixed instructions contain two words in target byte order,
        with a single eight-byte extent and fallthrough at PC + 8.
        ADDPCIS and PC-relative prefixed address forms use PC_RELATIVE.

        On AArch64, W registers alias X registers, WSP aliases SP, and
        scalar and lane views of SIMD registers alias the full 128-bit V
        register. XZR and WZR contribute no state. NZCV is one flag state.
        FPCR and FPSR share fpstate. Writing either register reads the
        incoming fpstate to preserve the other. RNDR and RNDRRS write
        NZCV. DCC reads that consume input and ICC_IAR reads that
        acknowledge interrupts modify system state. MSR SPSel can
        change the visible SP. Calls read the AAPCS64 integer
        and SIMD argument registers and conservatively clobber all V
        registers because even the preserved V8–V15 preserve only their
        low 64 bits. The reference scan recognizes direct branches, ADR,
        literal loads, and addresses formed with ADRP or wide immediates.
        A literal load also marks each aligned word it reads as accessed
        code when it overlaps an instruction, including a function entry.

        is_outlinable returns false if:
            flows are present and flows_to is not a single fallthrough edge
            rsp is in modifies (push / pop / call / leave / add rsp)
            rsp is used as a value rather than only as an address base
            type is call, call_indirect, branch, or ret
            the instruction is a trap or control transfer (int, hlt, ud2, ...)
            an rsp-relative memory operand cannot be biased in place

        add_extra_stack_space returns a re-encoded instruction with [pointer size]
        added to every rsp-relative memory operand.  It is used for instructions
        that are being outlined, since the outlining call pushes a return address
        and changes rsp by that amount.  Registers that the call does not change,
        such as rbp, are left alone.  It raises ValueError if the instruction
        cannot be re-encoded without changing length or semantics.

        relocate_instruction preserves the instruction's absolute target(s):
            a moved call still calls the same address, and a moved rip-relative
            load still reads the same location.  It may return a different length.
            Both x86 modes keep original call sites fixed because the
            callee can read the pushed return address. On x86-32 a rel32
            reaches any 32-bit address through wrapping EIP arithmetic.
            On x86-64, RIP-relative operands, direct targets and
            continuations wrap at 64 bits. The signed displacement must
            still fit after wrapping. A 67H relative memory operand uses
            EIP arithmetic and zero-extends the 32-bit result.
            RISC-V re-encodes B, J, CB, and CJ displacements from the current
            PC. For original JAL and JALR calls through x1 or x5 and
            RV32 C.JAL, a known callee must differ from both the original
            and the relocated return address for a move. A call to the
            next instruction can supply the PC as data. Moving a call
            just before its callee makes a return re-enter the callee.
            This includes JALR with base x0 after clearing bit zero of
            the target. AUIPC can move only when its original result
            remains encodable in the existing upper-immediate field,
            without changing a consumer. Writes that can clear misa.C
            keep the original PC modulo four because the alignment of
            the next PC determines whether an IALIGN increase takes
            effect. An effective write can invalidate halfword-aligned
            outline entries, returns and bridge destinations.
            Thumb direct branches use PC + 4. Supported Thumb literal loads
            and ADR forms use word-aligned PC + 4. Both retain their original
            instruction width. A Thumb BL to the next instruction stays
            fixed because LR can supply the original PC. Moving a BL
            must not create this form either. Thumb MOV of PC + 4 to a
            low register can use narrow ADR if the original value is
            word-aligned and in reach.
            A32 direct branches and supported literal loads and stores
            use PC + 8. A store of PC itself must preserve the original
            PC value. The original A32 call PC stays fixed. A32 and Thumb
            VLDR literal offsets, A32 VSTR offsets and CP14 DCC literal
            displacements are scaled by four. An unindexed CP14 transfer
            from PC has an option field and cannot adjust the address.
            A move of an A32 exception return must preserve its result
            for every possible input carry, before target alignment.
            An A32 PC-derived constant can use ADR, MOV, MVN or MOVW
            when the destination, predicate, flags and width agree.
            For an ALU branch, preserve the instruction-state bit too.
            MOVW cannot write PC. Only a known ARM-state destination
            can use an ordinary A32 B with the same condition.
            Interworking BLX stays fixed.
            PowerPC B and BC use the current instruction address or a
            sign-extended absolute target and retain their four-byte width.
            Original link branches stay fixed because LR can supply data.
            ADDPCIS uses PC + 4 and a signed 16-bit immediate shifted left
            by 16. A move must preserve the low 16 bits of the PC. Prefixed
            instructions retain both words at a four-byte-aligned address
            within one 64-byte block. PC-relative PADDI, loads and stores
            use the prefix address and a signed 34-bit byte displacement.
            ADDPCIS and PADDI preserve the full 64-bit register result in either
            computation mode. Prefixed loads and stores preserve the effective
            address at the width of the mode.
            AArch64 branches, ADR, and literal loads use the current
            instruction address. ADRP uses its 4 KiB page address. All
            relocated AArch64 instructions retain their 4-byte width.
            Moving a decoded BL must not create or remove a call to
            PC + 4 modulo 2**64. Such a call can expose the PC in X30.

        set_instruction_target returns the re-encoded instruction and fails if the
            new target does not fit (e.g. jmp rel8 out of range).

        can_encode / required_length let callers reject growth before committing.

        no full assembler is required: relocated instructions are patched in place
        (disp / imm fields), and synthesized instructions are emitted by a small encoder.

Invariants:

    - BasicBlock is the only owner of instructions.
    - Function is the only owner of basic blocks.
    - flows_from / flows_to are absolute addresses, not block-relative.
    - every instruction that can be outlined has is_outlinable == true.
    - no instruction is relocated without an isa.can_encode check.
