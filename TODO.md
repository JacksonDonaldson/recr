# Outlining improvements

Track progress against the [CPU effectiveness audit](test/e2e/outline_audit.md).
Measure net bytes reclaimed and keep the paired unsafe cases intact.

- [x] **Shared matcher** — When a full match cannot be extracted, try
  profitable contiguous subsets without crossing barriers. Cover the
  identical setup and varied setup cases on x86 and RISC-V.
- [x] **x86-32** — Outline before and between calls while keeping each
  pushed EIP fixed, including call/pop and PC thunk sequences.
- [x] **Cortex-M3 and AArch64** — Outline around recursive calls to the
  fixed entry and ADRs targeting addresses outside the function. Preserve
  their PCs and exclude calls into the function interior.
- [x] **PowerPC** — Outline before and between calls. Keep original
  link values and synchronization barriers in place with a skip branch.
- [x] **ARM and PowerPC stack accesses** — Use non-linking branches to
  identical endings in single-block functions. Preserve effective
  addresses and the link register even if a load or store faults.
- [ ] **PPC64 ELFv2** — Preserve both global and local entry behavior,
  including TOC setup, when compacting functions with local entries.
- [ ] **RISC-V** — Investigate pre-call windows where the callee can be
  proved independent of the incoming t0 value.
- [ ] **Coverage** — Expand the generated audit to additional ABIs and
  execution environments. Track remaining misses in compiler-generated
  code at multiple optimization levels and with position-independent code.
