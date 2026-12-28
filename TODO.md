# ISA implementation priorities

## 1. Preserve live x86-64 functions

- [x] Include RIP-relative operands in [address recovery](isa/x86_64/isa.py)
  and [cross-reference collection](uplifter.py) for fixed-address ELF images.
  A RIP-relative `LEA` now keeps the target live during function removal.
- [x] Compare direct calls and calls through `LEA` in fixed-address and PIE
  executables on [CPU](test/test_codezip.py) and [Vulkan](test/gpu/test_gpu_decode.py).
  The tests check the live bytes, the freed ranges and the exit status.

## 2. Correct EVEX instruction lengths on x86-32 and x86-64

- [x] Consume the trailing `imm8` for the
  [five affected forms](other_peoples_bugs.md#ghidra-122-sleigh-missing-evex-immediate)
  of `VGETMANTSD`, `VGETMANTSS`, `VREDUCESD`, `VREDUCESS` and `VRNDSCALESS`.
- [x] [Assemble and test all five forms](test/isa/test_x86_evex.py) in both
  modes. Check full and flow-only decoding, instruction boundaries,
  truncation, state effects and relocation. Only the tests of the original
  Ghidra constructors retain strict expected failures for these forms.

## 3. Complete Vulkan coverage

- [ ] Implement Vulkan A32 range decoding and direct control-flow scans in
  [ARMv7-A ARM state](isa/armv7a.py). The current device path requires CUDA.
  Verify Vulkan dispatch independently of pointer scans.
- [ ] Batch `decode_range` and `decode_control_flow_range` on Vulkan for
  [RV32 and RV64](isa/riscv/isa.py). Both currently use the CPU even though
  the targeted reference scan already uses Vulkan.
- [ ] Extend the [GPU parity tests](test/gpu/test_gpu_decode.py) to assert
  shader execution for each required operation and compare results with the
  scalar implementation. Cover malformed encodings, mapping boundaries and
  CPU fallback. [Rebuild and validate the shaders](gpu/vulkan/README.md#rebuild-and-test)
  and run `python -m pytest -q test/gpu --gpu-backend=vulkan`.

## 4. Complete end-to-end and ABI coverage

- [ ] Add pinned [PCRE2 workloads](test/e2e/README.md) for PPC32, PPC64 BE
  and PPC64 LE. Cover the supported PPC64 ELFv1 and ELFv2 configurations.
  Export `pcre2test` and `pcre2grep` with Ghidra, run the upstream suite and
  grep corpus before and after compaction under QEMU, check the receipts
  and record [compactness minima](test/e2e/README.md#compactness-minima).
  Keep the graph workloads as focused outlining checks.
- [ ] Extend the [ARM firmware matrix](test/e2e/arm_pcre2.py) to cover the
  missing supported soft, softfp and hard-float configurations on M4/M4F,
  M7, M33 and ARMv7-A in ARM, Thumb and mixed states. Verify the linked ABI
  and instruction states for each build.
- [ ] Extend the [CPU outlining audit](test/e2e/outline_audit.md) to cover
  missing ABI variants, including big-endian PPC64 ELFv1. Run
  `make -C test e2e-outline-audit` across the registry.

## 5. Complete manual instruction coverage audits

See the [inventory tables and tests](test/isa/manual/README.md).

Follow the [manual coverage requirements](isa/README.md#manual-coverage-audit)
using the [MIPS inventory](test/isa/mips_manual.txt) and
[inventory tests](test/isa/test_mips_manual.py) as the model. Cite manual
editions, map entries to concrete forms and applicable targets, and check
entry and form totals independently of the decoder. Fail by name on missing
or rejected in-scope forms.

- [x] **x86-32 and x86-64** — Build an IA-32 inventory and reconcile the
  existing Intel 64-bit corpus with the manual totals.
- [x] **RV32 and RV64** — Inventory supported extensions and distinguish
  shared forms from word-size-specific and compressed encodings.
- [x] **Cortex-M3** — Check the existing Thumb corpus against the manual
  entry and form totals.
- [x] **Cortex-M4/M4F, M7 and M33** — Check shared Thumb forms on each
  profile and inventory its DSP, floating-point and system extensions.
- [x] **ARMv7-A** — Audit A32 and Thumb separately, including interworking.
- [x] **AArch64** — Reconcile the assembled A64 families and individual
  cases with the complete in-scope manual index.
- [x] **PowerPC** — Map the assembler corpus to the supported manual entries
  and check each applicable word size and byte order.
