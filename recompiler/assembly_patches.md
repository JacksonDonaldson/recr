# Direct assembly patches

Use a .re.s file to redirect execution at a symbol or instruction address.

The handler runs **before** the displaced instructions.
A jump to its private continuation executes those instructions once and
returns to the first untouched instruction. No C wrapper is required.

Direct patches work on all [supported ELF and raw targets](../SUPPORT.md).
PE supports [assembly helpers](faq.md#assembly-helpers) called by C hooks.
PE unwind and CFG metadata for direct sites are unsupported.

## Author workflow

Put the bindings at the top of `patches.re.s`. The right side names a
global assembly function defined in that file. Each binding creates one
symbol, `__recr_resume_<handler>`, that recr resolves during placement.

```asm
@{min_int} -> adjust_min

.section .text.adjust_min,"ax",@progbits
.globl adjust_min
.type adjust_min, @function
adjust_min:
    lea 1(%rdi), %edi
    jmp __recr_resume_adjust_min
.size adjust_min, .-adjust_min
.section .note.GNU-stack,"",@progbits
```

On x86-64 System V this changes the first integer argument before the
original `min_int` runs. The caller's return address stays on the stack.
The handler must jump to the continuation. A `ret` would consume the
caller's return address, and a `call` would push a new one.

```sh
recr --inspect program program.gbf min_int
recr --requirements program program.gbf patches.re.s
recr --plan program program.gbf patches.re.s
recr program program.gbf patches.re.s -o patched
```

A mixed build uses `recr program program.gbf hooks.re.c patches.re.s -o patched`.
The same input list works with both reporting modes.

For a behavior-preserving first test, remove the `lea` and keep the jump.
Compare that build with the original before adding the intended change.

### A patch inside a function

Run `recr --inspect program program.gbf 0x401230` to locate the address
in its function. Use `--plan` with the assembly source to check the
displaced instructions and placement.

Suppose `0x401230` is an instruction boundary where `%rax` holds a value
about to be stored. This patch increments it, leaving flags unchanged
until the original code sets them.

```asm
@{0x401230} -> increment_value expect "48 89 43 08 85 c0"

.section .text.increment_value,"ax",@progbits
.globl increment_value
.type increment_value, @function
increment_value:
    lea 1(%rax), %rax
    jmp __recr_resume_increment_value
.size increment_value, .-increment_value
.section .note.GNU-stack,"",@progbits
```

| Original address | Instruction | After patching |
| --- | --- | --- |
| `0x401230` | `mov %rax, 8(%rbx)`, 4 bytes | Start of a 5-byte jump to `increment_value` |
| `0x401234` | `test %eax, %eax`, 2 bytes | Last jump byte and one byte of padding |
| `0x401236` | Next instruction | Unchanged |

```text
0x401230  ──jmp──▶  increment_value
                        │  lea 1(%rax), %rax
                        │  jmp __recr_resume_increment_value
                        ▼
                    trampoline
                        │  mov %rax, 8(%rbx)
                        │  test %eax, %eax
                        │  jmp 0x401236
                        ▼
0x401236  ◀───────── original code continues
```

The continuation denotes the **start of the trampoline**. Returning to
`0x401235` would land in padding. Jumping straight to `0x401236` would
skip the store and the flag update. Recr exposes only the replay path.

## Writing the handler

Execution enters by direct jump with the machine state at the patch site.
There is no call frame, scratch register or automatic save area. Preserve
everything the original code needs except for your intended changes,
including flags, vector registers, the stack pointer and live red-zone
storage. Even caller-saved registers can be live inside a function.

Use a separate executable section for each handler. Declare the handler
as a strong global function with a nonzero size. Keep helpers and data
in other sections. The assembler can resolve local transfers without
leaving a relocation for recr to check. Recr therefore requires each
handler section to contain only consecutive handlers and any trailing
alignment padding it recognizes.

Write straight-line instructions followed by one direct, non-linking jump
to the private symbol. Recr checks the decoded body and the terminal
relocation in the linked object and checks the final destination after
placement. Calls, earlier branches, returns and indirect exits are
unsupported. The checks cannot infer which state changes you intended.

| Target | Last transfer for a handler named `adjust` | Assembly details |
| --- | --- | --- |
| x86-32 and x86-64 | `jmp __recr_resume_adjust` | Encode a five-byte rel32 jump. Use scalar instructions in the body. |
| RV32 and RV64 | `j __recr_resume_adjust` | Use JAL with rd=x0. A compressed C.J relocation also works on compressed targets if it reaches. |
| Cortex-M3, M4, M7, M33 and ARMv7-A Thumb | `b.w __recr_resume_adjust` | Use `.syntax unified`, `.thumb`, `.thumb_func` and `%function`. |
| ARMv7-A ARM | `b __recr_resume_adjust` | Use `.arm` and `%function`. Match the state at the site. Keep ARM and Thumb in separate sections. |
| AArch64 | `b __recr_resume_adjust` | Use an unconditional B. Keep entry BTI instructions intact. |
| MIPS32 and MIPS64, both byte orders | `j __recr_resume_adjust` then `nop` | Use `.set noreorder` and `.option pic0`. Include the delay slot in `.size`. |
| PPC32, PPC64 and PPC64LE | `b __recr_resume_adjust` | Use a relative B. Set `.abiversion 2` for ELFv2. |

## Source and symbol rules

- Put standalone `@{target} -> handler` lines before assembly statements,
  including macros, includes and conditionals. Blank lines are fine. The
  assembler receives a temporary copy with the bindings blanked, preserving
  line numbers. Unmarked files go to the driver unchanged.
- Select an unambiguous identifier from the export or manifest, or use a
  hexadecimal [link-time address](faq.md#which-address-do-i-use) for ELF
  and a mapped address for raw images. Recr uses the exact location without
  following thunks or requiring a prototype. Use even instruction addresses
  for Thumb. Import stubs and typed data labels are unsuitable.
- When selecting a function entry, recr keeps recognized ENDBR, BTI, LPAD
  and PowerPC64 TOC setup in place. On x86 the retained ENDBR includes
  all its decoded prefixes. The plan reports both the requested
  address and the actual patch address. Interior addresses are never rounded.
- The optional `expect "hh hh ..."` must match every displaced byte after any
  retained prefix. Get the bytes from `--plan` before pinning a patch.
- Define each handler in the file declaring its binding. Keep its name
  unique across all inputs. Avoid aliases and references to handlers.
  The `__recr_resume_` namespace is reserved in direct builds. A continuation
  belongs to exactly one handler and cannot be defined in the extension.
  A plain import of the original function still enters the patched code.
- Multiple assembly sites can share a function if their windows are
  disjoint. At adjacent sites, the first trampoline returns to the next
  installed jump. A C hook and an assembly patch cannot share an owner.

## Site checks and placement

Recr lifts the entire contiguous function and checks the requested address
against its instruction boundaries. It selects the shortest sequence of
whole fallthrough instructions that fits the site jump in one basic block.
There must be a verified successor in that function. Gaps, split bodies,
overlays, unresolved local control flow and context-dependent instructions
can prevent patching. Architecture-specific checks exclude cases such as
Thumb IT blocks, MIPS delay slots, PowerPC instruction suffixes, exclusive
sequences and x86 interrupt shadows.

Transfers to the first byte enter the handler. A reference to a later
byte in the window can bypass the handler or enter a partial instruction.
Recr checks metadata and scans mapped ranges for alternate entries,
pointers, static reads and loader conflicts. These conservative scans can
reject ambiguous hits. They cannot establish the targets of arbitrary
runtime address calculations. There is no forced mode for assembly sites.

Recr rejects unknown ELF unwind coverage, coverage overlapping a window
and ARM ELF images with EHABI unwind recipes. This excludes many functions
built with unwind tables. A raw manifest cannot establish runtime unwind
safety. Verify that requirement before using a raw patch.

Each owner keeps its entry and extent. Recr protects it from compaction,
checks for conflicting declared free space and compares the window again
after compaction. The handler section must fit contiguously. The trampoline
must preserve the instruction widths and the targets of PC-relative
operands. For A32 ADR the planner checks the rotated-byte ADD and SUB
offsets inside the reported bounds, including positions between invalid
endpoints. In 64-bit x86, RIP-relative operands constrain placement to
signed disp32 reach. With 32-bit addressing, the EIP-relative effective
address wraps and every displacement fits a 32-bit field.

Placement checks all three jumps and retries alternate trampoline
addresses when the handler cannot reach. The search is bounded to 128
attempts per phase. It can reject a fragmented layout even when a different
arrangement could work. ELF builds may add sections after trying reclaimed
space. Raw images and patch-stream builds stay fixed-size.

## Reports and tests

`--requirements` reports one `assembly_patches` entry per binding, including
the source line, owner, requested and effective addresses, instruction
lengths, displaced bytes, successor and placement bounds. It counts each
replay trampoline once. `--plan` adds the placed `handler_address` and
`trampoline_address`. Neither mode writes build outputs. For an interior
address, `--inspect` can identify a decoded instruction boundary. Only a
plan or build checks placement for a direct patch.

See the [execution and safety tests](../test/assembly_patches.md) for
runnable examples across all ISAs, including mixed C and assembly with
PCRE2 on x86-64.
