# Direct assembly patch tests

Each execution test builds an original program, checks its exit status,
applies a [direct patch](../recompiler/assembly_patches.md) with the recr
CLI and runs the result. The tests decode jumps from the output bytes
and compare their destinations with the placement plan. A handler that
never runs, skips the displaced instructions or resumes at the wrong
address cannot pass just by producing a successful build.

## Run the tests

Use the [test environment](setup.md) with the native and cross toolchains.

```sh
source .venv/test-env
python -m pytest -q test/test_assembly_patches.py test/test_patch_*.py
make -C test e2e-recr ARCH=x86_64
```

## Observable results

| ISA | Test | Original → patched exit status |
| --- | --- | --- |
| x86-32, x86-64 | [test_direct_x86_patch](test_patch_x86.py) adds five to the input on the stack or in EDI. Both stream formats reconstruct the fixed-size output. | 14 → 19 |
| x86-64 fixed ELF and PIE | [test_interior_x86_patch](test_patch_x86.py) adjusts EAX before a RIP-relative read-modify-write. The next branch consumes flags and the function reads its red zone. | 0 → 18, with a 0 → 0 control |
| RV32, RV64 | [test_direct_riscv_patch](test_patch_riscv.py) doubles A0 at a named ELF entry or an interior raw address. The second window combines 16-bit and 32-bit instructions. | 9 → 11 at entry, 12 → 15 inside |
| Cortex-M3, M4, M7, M33 | [test_direct_patch_arm](test_patch_arm.py) adds seven before a multiply. QEMU runs the wrapped firmware. Unicorn traces each CPU model. | 16 → 30 |
| ARMv7-A ARM and Thumb | [test_direct_patch_arm and test_direct_patch_mixed_arm](test_patch_arm.py) test each state individually and both in one image. | 16 → 30, mixed 20 → 41 |
| AArch64 | [test_direct_patch_arm and test_direct_patch_a64_bti](test_patch_arm.py) check an argument change and preservation of BTI entry pads. | 18 → 32 |
| MIPS32, MIPS32LE, MIPS64, MIPS64LE | [test_mips_direct_patch](test_patch_mips_ppc.py) adds four before a multiply. Checks include the NOP delay slots. | 19 → 27 |
| PPC32, PPC64, PPC64LE | [test_powerpc_direct_patch](test_patch_mips_ppc.py) adds four before a multiply and checks relative branches without link. | 18 → 26 |

### PCRE2

The x86-64 [PCRE2 build](e2e/README.md#recr-hooks-in-upstream-pcre2test)
links [C hooks](e2e/recr_pcre2.re.c) and an [assembly handler](e2e/recr_pcre2.re.s)
together. The handler changes the interval used by the two matchers.
The [runner](e2e/run_recr_pcre2.py) checks the three destinations in the
file, patch-stream replay, tagged matches alternating with misses, and
the upstream test output. The other ISA execution cases above use small
fixtures so the exact instruction windows and expected changes are known.

## Safety checks and mutation tests

For mutation checks, disable one guard in an isolated checkout, run the
listed regression, check the failure reason, restore the guard and rerun.
Most shared checks are in [test_assembly_patches.py](test_assembly_patches.py).

| Mutated check | Detecting tests |
| --- | --- |
| Binding position, syntax, owner count, symbol selection, duplicate or reserved names, byte mismatch and overlapping windows | `test_rejected_binding` |
| Global function binding, type, size, extent, missing definition, continuation use and ownership, competing fixups, and handler references | `test_rejected_binding` |
| Handler alias, section isolation, discarded section and overlapping functions | `test_handler_section`, `test_overlapping_handlers` |
| C hook conflict, PE exclusion and protected entry in declared free space | `test_c_hook_conflict`, `test_pe_rejected`, `test_owner_cannot_be_freed`, `test_compaction_guard` |
| Executable ownership, skipped ranges, import stubs, switch data, first-byte reads, overlapping loads, loader bytes, loader targets and unknown unwind coverage | `test_owner_and_metadata` |
| Interior symbol, static ELF label and overlapping unwind coverage | `test_site_metadata`, [test_elf_window_metadata](test_patch_x86.py) |
| Entry prefix, instruction start, verified successor, control flow, context dependence and alignment gaps | `test_adjacent_sites_and_boundaries`, `test_replay_window` |
| Branch into displaced bytes, pointer, absolute or RIP-relative read, scalar instruction restriction and interrupt shadow | `test_unsafe_window` |
| x86 handler shape, instruction boundaries, relocation offset, opcode, kind, addend and final destination | `test_rejected_binding`, `test_jump_destination` |
| Owner and span protection, changed original bytes, preserved reads, free-space reuse and placement retries | `test_compaction_guard`, `test_owner_read_preserved`, `test_retry_placement` |
| ARM final branch type, opcode, offset, addend and destination, early transfer, split Thumb instruction and IT | [test_arm_terminal_jump, test_arm_handler_prefix and test_a64_context_dependent_handler](test_patch_arm.py) |
| ARM exclusive state, literal widths and partial reads, prefetch, ADRP access, EHABI and BTI recognition | [test_arm_patch_window, test_external_arm_literal, test_a64_instruction_without_literal_read, test_a64_page_access_overlaps_site, test_arm_ehabi_site, test_direct_patch_a64_bti and test_direct_patch_a64_pac_is_not_bti](test_patch_arm.py) |
| RISC-V JAL and C.J format, offset, addend, link register, compressed capability, destination, overlap, earlier transfers and system instructions | [test_invalid_riscv_handler and test_compressed_continuation](test_patch_riscv.py) |
| RISC-V LR/SC, LPAD, NTL, fence and access width | [test_riscv_window_context](test_patch_riscv.py), `test_riscv_partial_read` |
| MIPS and PowerPC relocation shape, non-linking jump, delay slot contents, truncated input, earlier transfer and paired operations | [test_continuation_shape and test_powerpc_direct_patch](test_patch_mips_ppc.py) |
| MIPS delay slot and PowerPC instruction suffix, actual prefix PC, reservations and ELFv2 TOC entry | [test_unsafe_window and test_powerpc_handler_prefix_placement](test_patch_mips_ppc.py) |

Some overlapping defenses still reject malformed inputs when one check is
removed. Tests for those cases detect a changed diagnostic or an unexpected
exception. For example, the MIPS decoder can independently reject a truncated
word. RISC-V C.J is tested with encoded bytes. Execution tests use JAL x0.
Cross-architecture runs exercise emulators and do not measure hardware
timing or prove that arbitrary handlers preserve all live state.
