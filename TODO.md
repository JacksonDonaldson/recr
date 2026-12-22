# Outlining improvements

Track progress against the [CPU effectiveness audit](test/e2e/outline_audit.md).
Measure net bytes reclaimed and keep the paired unsafe cases intact.

- [x] **Shared matcher** — When a full match cannot be extracted, try
  profitable contiguous subsets without crossing barriers. Cover the
  identical setup and varied setup cases on x86 and RISC-V.
- [ ] **x86-32** — Investigate opportunities before later calls without
  changing the EIP that a call/pop sequence or a PC thunk can observe.
- [ ] **Cortex-M3 and AArch64** — Distinguish recursion to the fixed entry
  from calls that use the link value as data. Investigate safe windows
  around PC-relative instructions that can stay in place.
- [ ] **PowerPC** — Investigate extraction before or between existing calls
  while preserving each call's PC and observable link value. Determine
  when a synchronization barrier outside the window can stay in place.
- [ ] **ARM and PowerPC stack accesses** — Prove when stack-relative
  loads and stores can move without changing effective addresses or
  exposing the temporary link register on faults.
- [ ] **PPC64 ELFv2** — Preserve both global and local entry behavior,
  including TOC setup, when compacting functions with local entries.
- [ ] **RISC-V** — Investigate pre-call windows where the callee can be
  proved independent of the incoming t0 value.
- [ ] **Coverage** — Expand the generated audit to additional ABIs and
  execution environments. Track remaining misses in compiler-generated
  code at multiple optimization levels and with position-independent code.
