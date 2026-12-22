# RISC-V outlining fixes

Work through these in order on RV32 and RV64. Keep original call addresses
fixed and verify that rewritten programs produce the same results under QEMU.

1. [x] **Resolve indirect calls with statically known targets.** Track
   `auipc`/`jalr` pairs and other address constructions when every path to
   the call produces the same target. Check for alternate entries and
   intervening register writes. Use resolved calls for reference recovery
   and callee liveness analysis.
2. [x] **Preserve `t0` at every return.** An unknown caller can observe
   `t0` even when every known caller ignores it. Require the original
   code to overwrite the outline link before it reaches a read or return.
   Test calls through memory-loaded pointers as well as direct, paired
   and register-indirect calls.
3. [x] **Generalize link register selection.** Choose a register that the
   shared instructions leave untouched and that is provably dead at every
   participating site. Reject the match if no common register is safe.
   Measure net bytes reclaimed on both PCRE2 binaries.
