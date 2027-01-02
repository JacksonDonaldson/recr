# End-to-end codezip check

`run_e2e.py` builds a pinned pcre2 release, exports its functions with Ghidra,
runs pcre2's own test suite, rewrites `pcre2test` and `pcre2grep` with codezip,
and requires the same suite to pass again. It is intentionally outside the
default pytest run: it needs network access on the first invocation and takes
about 4 minutes on the development machine. The first run also clones pcre2 and
builds the corpus. `mutation_check.py` then measures whether that suite would
actually notice a corrupted rewrite.

```sh
make -C test e2e
```

The x86-32, RISC-V, MIPS, PowerPC and AArch64 targets cross-compile the same fixture and run the
original and codezipped executables under QEMU. AArch64 uses static musl via
Zig by default and accepts `ZIG`, `AARCH64_CC`, and `AARCH64_QEMU` overrides.
The AArch64 target also builds a small ELF without unwind metadata, verifies
that three call sites share a single outlined body, and runs both images.
The x86-32 target builds static musl with Zig and uses `qemu-i386`. It also
runs the ELF32 outlining test with absolute and call/pop address references.
Set `X86_CC` or `X86_QEMU` to override the compiler or emulator.

```sh
make -C test e2e-x86
make -C test e2e-riscv-pcre2
make -C test e2e-aarch64
```

## Targets by architecture

Run `make -C test <target>` from the repository root. See the
[support matrix](../../SUPPORT.md) for format restrictions and
[test setup](../setup.md#dependencies-by-workload) for toolchains.

| Target | Codezip | recr |
| --- | --- | --- |
| x86-32 | `e2e-x86` | `e2e-recr ARCH=x86` |
| x86-64 ELF | `e2e` | `e2e-recr ARCH=x86_64` |
| [RV32](#risc-v-pcre2) | `e2e-riscv32`, `e2e-riscv32-ilp32`, `e2e-riscv32-ilp32f` | `e2e-recr ARCH=riscv32` |
| [RV64](#risc-v-pcre2) | `e2e-riscv`, `e2e-riscv64-lp64`, `e2e-riscv64-lp64f` | `e2e-recr ARCH=riscv64` |
| Cortex-M3 | `e2e-cortex-m3` | `e2e-recr ARCH=cortex_m3` |
| [Cortex-M and ARMv7-A](#arm-pcre2-firmware) | `e2e-arm-pcre2` runs both workloads | `e2e-recr-arm` also checks hooks and outlining |
| AArch64 | `e2e-aarch64` | `e2e-recr ARCH=aarch64` |
| [MIPS](#mips-pcre2) | `e2e-mips-pcre2`, `e2e-mips` | `e2e-recr-mips-pcre2`, `e2e-recr-mips` |
| [PowerPC](#powerpc-pcre2) | `e2e-powerpc-pcre2`, `e2e-powerpc` | `e2e-recr-powerpc-pcre2`, `e2e-recr-powerpc` |
| [AMD64 PE](#windows-pe-pcre2test) | Compaction runs as part of the hook workloads | `e2e-recr-pe`, `e2e-recr-pe-cfg`, [`e2e-recr-pe-marker`](#windows-pe-marker-hooks) |
| [i386 and AMD64 PE using new sections](#windows-pe-hooks-using-new-sections) | No compaction | `e2e-recr-pe-hooks` |

Use [`e2e-recr`](#recr-hooks-in-upstream-pcre2test) without `ARCH` for
the default ELF set. The [CPU outlining audit](outline_audit.md) measures
function families across ISAs and ABIs. The [hook eligibility audit](#ghidra-hook-eligibility-audit)
reports reasons for accepting or rejecting `@` and `@@` hooks. For raw
firmware and QEMU serial I/O, see the
[Zephyr shell trials](../../usability_testing/README.md#build-the-other-arm-variants).

## Compactness minima

[compactness.json](compactness.json) records the minimum verified savings in
bytes per target, workload and input build. The codezip runners check each
binary's freed ranges independently, including the ARM firmware and
PowerPC graph workloads. The outlining audit checks each ABI build's net savings
after charging for shared bodies. A gain in one binary cannot offset a loss
in another.

After the correctness checks pass, a lower result fails the run. An exact
match passes quietly. A higher result prints a warning with the suggested
minimum. The default run leaves the file unchanged.

To accept an improvement, repeat the target with `RAISE_MINIMA=1` or pass
`--raise-minima` directly to its Python runner. For example, to accept
improvements across all outlining targets or just the RV64 PCRE2 build,
run the corresponding command and review the diff.

```sh
make -C test e2e-outline-audit RAISE_MINIMA=1
make -C test e2e-riscv RAISE_MINIMA=1
git diff -- test/e2e/compactness.json
```

Each runner checks all its results before writing any changes. An update
never lowers an existing minimum. The keys under each workload are SHA-256
digests of the original ELF's allocated sections, including their addresses,
sizes and flags. Debug paths and the GNU build ID are excluded. If the
compiler or fixture produces a different image, the runner warns that it has
no matching minimum. The update option adds a separate entry for that build.
Confirm the input change is intentional before recording it.

## CPU outlining audit

`make -C test e2e-outline-audit` compares generated function families on
every registered ISA. See the [method, results and remaining gaps](outline_audit.md).

## RISC-V PCRE2

`make -C test e2e-riscv-pcre2` runs all six Linux calling conventions.
The existing `e2e-riscv32` and `e2e-riscv` targets use ILP32D and LP64D.
The four additional targets in the table use static Zig musl builds.
Each target checks the ELF class, machine, byte order and ABI flags of
all three linked programs before starting the upstream suite, including
when restoring cached binaries. Each has its own build and minima.

Zig selects its runtime from the CPU features. The integer builds disable
F and D. The single-float builds disable D. Zig 0.17.1's bundled musl
otherwise tries to assemble double-width register saves and restores in
`setjmp.S` and `longjmp.S`. The [build helper](riscv_pcre2.py) uses a
temporary library directory for those two files. It preserves the slot
offsets and uses FSW and FLW for the 32-bit registers required by the
[single-float convention](https://docs.riscv.org/reference/abi/v1.0/riscv-cc-procedure-calling-convention.html).
The installed Zig tree stays unchanged. The [ABI probes](test_riscv_pcre2.py)
exercise a non-local return and a floating-point call across object files
in QEMU.

## MIPS pcre2

Run both checks on MIPS32 O32 and MIPS64 N64 in both byte orders.

```sh
make -C test e2e-mips-pcre2 VULKAN=1
make -C test e2e-recr-mips-pcre2 VULKAN=1
```

Omit `VULKAN=1` for CPU compaction. For one target use, for example,
`make -C test e2e-mips32le` and `make -C test e2e-recr ARCH=mips32le`.
The target names are `mips32`, `mips32le`, `mips64` and `mips64le`.
Use Zig with static musl and QEMU user mode for mips, mipsel, mips64 and
mips64el. Override `ZIG` or supply target-specific commands through
variables such as `MIPS32LE_CC` and `MIPS32LE_QEMU`.

Both ABIs retain compiler-generated unwind records. With Zig the O32
fixtures use the N64 image base of `0x1000000`. Plain `.eh_frame` records
describe function extents without making those functions reachable.
Codezip still excludes unwind-covered code and space from MIPS outlining.

The compaction runner passes both Ghidra exports through the normal
codezip CLI, including functions that use COP1, COP1X and RDHWR.
An unsupported instruction fails the run. Each binary must reclaim
space and meet its recorded compactness minimum. The originals and
rewrites run the upstream suite with the usual musl locale adjustments
and the plain and UTF grep corpus. The summaries are in
`test/build/e2e/<isa>/results/summary.json`. The graph fixture below
checks successful outlining separately.

The recr runner uses ELF symbol extents in typed XML for the matchers,
imports and spares. Its reserved space is excluded from the separate
compaction benchmark. See [the hook checks](#recr-hooks-in-upstream-pcre2test).

## MIPS shortest paths

Run `make -C test e2e-mips` for MIPS32 O32 and MIPS64 N64 in both
byte orders. The runner checks the codezip receipt, three calls to a
shared body, their delay slots and the graph results under QEMU.
`make -C test e2e-recr-mips` also hooks the graph driver from a Ghidra
XML export and verifies two calls to the original. Recr can grow the
ELF when Ghidra omits spare space. Add `VULKAN=1` to require Vulkan.

## PowerPC PCRE2

Run the compaction benchmark and the
[recr hook checks](#recr-hooks-in-upstream-pcre2test) on all five targets.

```sh
make -C test e2e-powerpc-pcre2
make -C test e2e-recr-powerpc-pcre2
```

Add `VULKAN=1` to either command to require Vulkan scans. For one hook
build use `make -C test e2e-recr ARCH=ppc64le_elfv1` or set `ARCH` to
`ppc32`, `ppc64`, `ppc64le` or `ppc64_elfv1`.

| Make target | Linked ABI | Default compiler and libc | QEMU |
| --- | --- | --- | --- |
| `e2e-ppc32` | Big-endian PPC32 System V | Zig, musl | ppc |
| `e2e-ppc64` | Big-endian PPC64 ELFv2 | Zig, musl | ppc64 |
| `e2e-ppc64le` | Little-endian PPC64 ELFv2 | Zig, musl | ppc64le |
| `e2e-ppc64-elfv1` | Big-endian PPC64 ELFv1 | GCC, glibc | ppc64 |
| `e2e-ppc64le-elfv1` | Little-endian PPC64 ELFv1 | GCC, static musl fixture | ppc64le |

Both runners verify the static executable, byte order, ABI flags and
descriptor section before running under QEMU. The compiler and
emulator overrides below also apply here. For ELFv1 set `PPC64_ELFV1_CC`
and optionally `PPC64_ELFV1_QEMU` (defaults to the PPC64 emulator).
The little-endian fixture defaults to the same GCC with `-mlittle-endian`
and the PPC64LE emulator. Override these with `PPC64LE_ELFV1_CC` and
`PPC64LE_ELFV1_QEMU`. See [tool setup](../setup.md).

Both little-endian ELFv1 runners [build a static test runtime](elfv1_musl.py)
from [musl 1.2.5](https://musl.libc.org/releases/musl-1.2.5.tar.gz).
They verify the archive checksum, compile libc with the same byte order
and ABI as PCRE2 and supply a [descriptor-based entry](ppc64le_elfv1/crt_arch.h)
for musl's crt1. The compaction build uses the same headers and runtime
for the configure probes and the final executables. For offline runs, cache
the PCRE2 source and `musl-1.2.5.tar.gz` in each build directory under
`test/build/e2e/`, using `ppc64le_elfv1/` for compaction and
`recr-pcre2/ppc64le_elfv1/` for hooks.

Both ELFv1 compaction builds use libtool's `-all-static`.
They keep unwind records for libc and compile PCRE2 without unwind tables.
With no runtime records GNU ld can leave an empty `.eh_frame` outside
the load segments, preventing codezip from establishing unwind coverage.
The big-endian grep corpus uses the C locale because static glibc cannot
load the host locale archive. The little-endian build uses the same
locale adjustments as the other musl builds.

The codezip runner saves full Ghidra XML for both executables. It decodes all
parsed function ranges, including split functions and the static runtime.
A rejected instruction or a range ending mid-instruction fails the run.
The per-binary `decoded_instructions` count includes each address once.

Ghidra can split functions at interior labels and assign unreachable code
to a function. For compaction, a [second XML file](powerpc_pcre2.py) selects
single ranges from PCRE2 compilation units whose starts and ends agree
with DWARF. It joins an eight-byte ELFv2 global entry to the local body
when the symbol records that offset and accounts for LLVM's trailing
12 zero traceback bytes. Selection must include the complete
`pcre2_match_8` in each binary. Every selected function goes through the
normal codezip CLI. The full images run under QEMU before and after
compaction, including both plain and UTF grep patterns. Each binary must
reclaim space, pass receipt validation and meet its own minimum. On ELFv1,
the entire `.opd` section must also remain byte-for-byte identical.

See `test/build/e2e/<arch>/results/summary.json` for the full export and
compaction function counts. The ELFv1 directories are `ppc64_elfv1`
and `ppc64le_elfv1`.
The graph checks below exercise outlining separately.

The recr runner links its own `pcre2test` with spare functions and builds
typed XML from the ELF symbols. The PPC32 Zig build uses the PPC64 image
base of `0x1000000` to avoid low constants that look like pointers into
the spares. On PPC64, the XML excludes LLVM's 12-byte traceback records.
The runner checks that both matcher hooks use a relative B and that the
ELFv2 global entry instructions remain intact before the hook at +8.
On ELFv2 a [PPC64 assembly helper](recr_pcre2_ppc64.re.s) loads the address of the
shared countdown and import pointers without changing the program's TOC.

On ELFv1 the runner follows the matcher symbols through `.opd` to generate
the code ranges. It checks both branches at the code entries and compares
the entire input descriptor table byte for byte. The normal matcher calls
its original through a function pointer, while the DFA matcher calls its
original directly. Both use the imported ovector count function by pointer
and share TOC-relative countdown state.

## PowerPC shortest paths

`make -C test e2e-powerpc` builds a freestanding graph workload with Zig
for `ppc32`, `ppc64` and `ppc64le`. It exports ELF symbol ranges, runs
each image under QEMU before and after compaction, compares every distance,
checks the receipt against the file changes and verifies that three edge
cost functions call one shared body. Each saves LR on the stack and calls
a helper via BL or BCTRL before the shared arithmetic. The check compares
the frame setup, original calls and restore sequences byte for byte.
Outputs go under `test/build/e2e/<isa>/`.

`make -C test e2e-recr-powerpc` also exports each executable with headless
Ghidra, hooks `routes` and checks that calling the original twice produces
two complete copies of the baseline output. Set `GHIDRA_HOME` to override
the Ghidra location. Add `VULKAN=1` to either target to require Vulkan
compaction, including a fresh scan for the hook build.

Run `python test/e2e/benchmark_powerpc.py` from the project root for CPU
and Vulkan wall times on each graph ELF. The second workload adds 256 KiB
of deterministic random read-only data to exercise larger reference scans
with the same functions. Use `--extra-kib 0 64 1024` to vary the data sizes.
After one warmup per backend, the runner alternates execution order and
reports medians of seven runs. Each compaction includes parsing, image
upload where applicable, cross-reference recovery, optimization and output
writes. The scan time is part of that total. Timings exclude process and
driver startup, compilation, Ghidra and QEMU. The runner compares images
and receipts on every run and checks both warmup outputs under QEMU.
Add `--recr` to measure complete CLI builds with the `routes` hook. This
mode prepares the Ghidra export once per ELF and starts a fresh process
for every timed build, including driver startup and hook compilation.

Install Zig and QEMU user mode for ppc, ppc64 and ppc64le. Override `ZIG`
or set `PPC32_CC`, `PPC64_CC` and `PPC64LE_CC` to compatible compiler
commands. Use `PPC32_QEMU`, `PPC64_QEMU` and `PPC64LE_QEMU` for emulator
paths. The ELFv1 pytest fixtures use GNU PowerPC64 binutils and the configured cross GCC.

## Recr hooks in upstream pcre2test

```sh
make -C test e2e-recr
make -C test e2e-recr ARCH=x86
make -C test e2e-recr ARCH=riscv32
make -C test e2e-recr ARCH=aarch64
make -C test e2e-recr ARCH=armv7a_mixed
```

The target builds the pinned release's upstream `pcre2test` for x86-32, x86-64,
RV32, RV64, AArch64 and the 21 [ARM firmware configurations](#arm-pcre2-firmware).
Select a MIPS target with `ARCH` or run `e2e-recr-mips-pcre2` for all four MIPS variants.
The [PowerPC targets](#powerpc-pcre2) also support individual and group runs.
It runs natively on x86-64, under QEMU user mode on x86-32, RISC-V, MIPS,
PowerPC and AArch64, and under Unicorn with newlib stdin/stdout adapters on 32-bit ARM.
The separate PE target runs three AMD64 Windows variants under Wine.
The runner links `pcre2test` directly and disables CMake's optional Readline
support so a development library in the sysroot cannot change the link.

The extension hooks the normal and DFA matchers and calls both originals
through their trampolines. A countdown in the extension's writable data
turns every second successful match of `recr-tag` into `No match`, even
when consecutive matching subjects use different matchers. The runner checks
the complete original and patched transcripts, including ordinary matches,
captures, and misses. It also compares the full stdout from upstream
`testdata/testinput1` before and after patching.

The x86-64 ELF build also passes [a direct assembly patch](recr_pcre2.re.s)
alongside the [C hooks](recr_pcre2.re.c). Both hooks call an interval function
that subtracts one from the imported period of two. The handler increments
the argument before replay, so every second tagged match fails. Without the
handler every tagged match would fail. The runner follows all three jumps in
the patched image and verifies the handler, replayed instructions and return
to the original `ret`.

The extension imports a function by pointer and an initialized data symbol,
uses a read-only string, and links one standalone object and one static
archive using GCC arguments after `--`. The test compares the receipt with
the patch-stream records and requires replay to reconstruct the patched image
byte for byte. Each 32-bit ARM build also runs the hooks with two raw-image
manifests. Normal compaction must reclaim the spares itself. The
`--codezipless` manifest declares them in `freed` with the permissions
of their ELF segments. Only newly reclaimed space gets filled with `0xff`.
Use `make -C test e2e-recr VULKAN=1` or `make -C test e2e-recr CUDA=1`
to require that backend during compaction. The same options work with
`e2e-recr-pe` and `e2e-recr-pe-cfg`. The runner launches the accelerated build
and CPU reference with `--cold-cache`, each in one fresh Python process
with its own temporary cache directory. It disables CUDA for the CPU
reference and requires identical images, receipts and patch streams. It saves
the reference files under `results/cpu/`. Both builds read the same
linked input so link timestamps cannot affect the comparison.

In addition to Ghidra and the JDK, this target needs CMake, GCC and binutils,
`riscv64-linux-gnu-gcc`, an RV64 Linux sysroot, and both QEMU user-mode
executables. x86-32 builds pcre2 with Zig and compiles the extension with
`gcc -m32`. RV32 uses `zig cc` for its musl sysroot and GCC for the
extension. Its typed XML uses ELF symbol extents for the hooks, imported
function, and spare functions. AArch64, MIPS and PowerPC use ELF symbol
extents in their typed XML. They use Zig for both builds except on PPC64
ELFv1, which uses GCC in both byte orders. The other ELF targets use Ghidra
analysis.
The 32-bit ARM builds need `arm-none-eabi-gcc`, newlib and Unicorn 2.
Set `ZIG`, `RISCV32_CC`, `RISCV32_QEMU`, `RISCV64_CC`, `RISCV64_QEMU`,
`RISCV64_SYSROOT`, or `ARM_CC` to override tool locations.
Artifacts and logs live under `test/build/e2e/recr-pcre2/<arch>/`.

### Ghidra hook eligibility audit

```sh
make -C test e2e-hook-audit
make -C test e2e-hook-audit ARCH=riscv32
make -C test e2e-hook-audit REUSE_BUILDS=1
```

This opt-in target audits the pinned recr `pcre2test` builds for all ten ELF
targets and the four Windows PE variants. After Ghidra auto-analysis,
`ExportGhidraPrototypes.java` commits the decompiler's parameter and return
types before exporting XML. It preserves imported and user-defined signatures
and leaves thunks to inherit the signatures of their destinations. The Ghidra
log lists commit counts and any decompilation or commit failures.
The denominator includes every exported function record, including
artificial externals, switch labels, and records the parser skips. The audit
tests each function independently and counts its first rejection reason for
each of `@` and `@@`. The `@@` count includes functions that also pass with
`@`, and the report lists how many are eligible only with `@@`.
The RV32 import selects Ghidra's standard RISC-V language, as in `e2e-riscv32`.

An eligible entry passes recr's prototype, entry and
reference checks, and has an encodable trampoline in potentially
reclaimable space or a new executable section. Actual placement also depends on
compaction, room for the loader headers and
the compiled extension's requirements. The audit reads the original binary and
uses the recr build prerequisites through Ghidra export. It requires no target
emulator. `REUSE_BUILDS=1` uses existing workload binaries from the pinned source
checkouts. The runner reuses Ghidra exports when the processor setting and
the hashes of the binary, export scripts and cached XML match the manifest.

The audit assumes the hook source supplies any missing prototypes.
Unsupported exported signatures still count as rejections.
Counts and percentages are printed and saved in
`test/build/e2e/recr-pcre2/hook-audit-summary.json`. Each audited architecture
also gets `results/hook-audit.json` with per-function diagnostics and hashes
of the inputs. The prototype-committed XML is cached as
`results/<binary>.prototypes.xml`.

### Windows PE marker hooks

```sh
make -C test e2e-recr-pe-marker
```

This opt-in pytest target builds small AMD64 programs with MinGW-w64 and
exports each fixture with headless Ghidra. It checks the recr plan, installs
a marker hook through the CLI and verifies its receipt. The tests use the
same Wine and compiler overrides as the PCRE2 checks below.

- The EXE calls its own marker and passes the return value to `ExitProcess`.
- The DLL host reserves the preferred base, loads the library and checks a
  relocated function pointer against the exported marker before calling it.
- The classic CFG variant repeats the DLL test and checks that the guard
  table and its existing entry flags survive the rewrite.

Each Wine case requires status 17 from the original and 173 from the hooked
build. Only the disposable host calls `ExitProcess` to signal the result.
A fourth test emulates a device callback in an AMD64 test DLL with Unicorn.
It stops at the return address and checks the original and replacement
messages. The fixture runs entirely in user space. These tests do not load
a driver or establish hook support for PE32, native subsystem or EHCONT images.

### Windows PE hooks using new sections

```sh
make -C test e2e-recr-pe-hooks
```

The target runs the recr plan and build commands on synthetic i386 PE32
and AMD64 native-subsystem images with and without CFG, plus AMD64
console images with EH continuation or retpoline metadata. It checks
each receipt and verifies that the original sections retain their bytes
outside the entry patch. Unicorn runs the original and rewritten callers
with each image mapped at its preferred base. The test covers direct
replacement and a hook that calls through a trampoline. A separate i386
case rebases the image and calls a fixture function through its IAT slot.

### Windows PE function override metadata

The optional [read-only test](pe_dvrt.py) checks three AMD64 Windows
10.0.28000.3779 images. It verifies the file hashes, DVRT extents,
REL32 fields and all candidate addresses in loader metadata. It also
checks that signed images remain ineligible for rewriting.

Place [kernelbase.dll](https://msdl.microsoft.com/download/symbols/kernelbase.dll/F6CEFC5C410000/kernelbase.dll),
[combase.dll](https://msdl.microsoft.com/download/symbols/combase.dll/6C903DA537f000/combase.dll)
and [ntdll.dll](https://msdl.microsoft.com/download/symbols/ntdll.dll/35703DBF25f000/ntdll.dll)
in a local directory, then run from the repository root.

```sh
RECR_DVRT_SAMPLES=/path/to/samples python -m pytest -q test/e2e/pe_dvrt.py
```

This test never loads the DLLs or downloads files. The regular PE tests
use synthetic unsigned inputs for hook builds and rejection checks.

### Windows PE pcre2test

```sh
make -C test e2e-recr-pe
make -C test e2e-recr ARCH=pe-x86_64-dll
```

The Windows checks use MinGW-w64 GCC and Wine. Set `MINGW64_CC` and `WINE64`
to override their commands. The three targets build a fixed-base EXE, an
ASLR-enabled EXE, and a DLL. The DLL launcher reserves the preferred image
base before loading it and checks Windows runtime-function lookup for the
original matcher and the injected hook.

Each target runs the same normal and DFA matcher hooks and upstream control
input used on ELF. The typed export uses COFF symbol and exception extents
and supplies a different analysis base. The hook also calls a Windows API
through the image's import address table. It calls `GetLastError` and discards
the result so the thread's error state cannot affect matching. The runner
checks original, codezipped, and hooked output, verifies the receipts and PE checksums,
and replays the patch stream byte for byte. It requires the relocatable
outputs to preserve their original base fixups and add the extension's fixups.

### Windows PE with Control Flow Guard

```sh
make -C test e2e-recr-pe-cfg
```

The test adds CFG load metadata to the pcre2 DLL fixture and forces it to
rebase under Wine. Codezip must preserve the original guard table and its
suppressed function. Recr compiles instrumented COFF with Windows-targeted
Clang. The hook makes an indirect call through CFG dispatch to its original
trampoline, and the test requires that trampoline's entry to be the only
addition to the function table. It also verifies receipts, patch replay, and
unchanged upstream control output. The fixture's fallback dispatch routine
checks the loaded guard table under Wine. Marking the new trampoline as
suppressed is expected to stop the indirect call. Set `RECR_CFG_CC` to
override the Windows-targeted Clang command.

## Cortex-M4, M7, M33 and ARMv7-A

Run `make -C test e2e-recr-arm` with arm-none-eabi GCC and binutils, Zig,
Unicorn and QEMU user mode. The target checks hooks, calls to originals,
float arguments, simultaneous ARM and Thumb hooks, cross-state references,
state-specific outlining, fixed-size patch replay and
rejected inputs. It runs the [outlining audit](outline_audit.md) on all
five profiles, including ARM and Thumb separately for ARMv7-A. See
[ARM validation](arm_validation.md) for the mutation checks and coverage limits.

## ARM PCRE2 firmware

Run `make -C test e2e-arm-pcre2` for both workloads across the full table.
To select one configuration, use its codezip target or pass its name to
`make -C test e2e-recr ARCH=armv7a_mixed`.

The table gives the `ARCH` names. For a codezip target, prefix the name
with `e2e-` and replace underscores with hyphens. For example, run
`make -C test e2e-cortex-m7-sp-softfp`.

| Processor and instruction state | Soft | Softfp | Hard |
| --- | --- | --- | --- |
| Cortex-M3 Thumb | `cortex_m3` | — | — |
| Cortex-M4/M4F Thumb, FPv4 single | `cortex_m4` | `cortex_m4f_softfp` | `cortex_m4f` |
| Cortex-M7 Thumb, FPv5 double | `cortex_m7_soft` | `cortex_m7_softfp` | `cortex_m7` |
| Cortex-M7 Thumb, FPv5 single | — | `cortex_m7_sp_softfp` | `cortex_m7_sp_hard` |
| Cortex-M33 Thumb, FPv5 single | `cortex_m33_soft` | `cortex_m33_softfp` | `cortex_m33` |
| ARMv7-A ARM | `armv7a` | `armv7a_softfp` | `armv7a_hard` |
| ARMv7-A Thumb | `armv7a_thumb` | `armv7a_thumb_softfp` | `armv7a_thumb_hard` |
| ARMv7-A mixed | `armv7a_mixed` | `armv7a_mixed_softfp` | `armv7a_mixed_hard` |

Both runners check the linked ELF profile, float ABI, FPU, entry and
matcher states. Soft M7 and M4 have the same ARMv7E-M ELF attributes.
The M7 build selects Cortex-M7 in GCC and Unicorn. The ARMv7-A floating
point configurations use VFPv3-D16. ARM-only builds link ARM-state newlib
and libgcc from the ARMv4T (soft) or ARMv5TE+FP (softfp and hard)
multilibs. The mixed build compiles `pcre2_match.c` in ARM
state and the DFA matcher and harness in Thumb. Both matchers run before
and after rewriting. The raw mixed manifest records each function's state.
For ARMv7-A firmware the runner rejoins two one-byte Ghidra aliases only
when both names and addresses match a two-byte Thumb function in the ELF.
It keeps the original XML alongside the adjusted copy.

For both workloads the upstream PCRE2 10.49 library build keeps
the pointer type mismatch in `read_repeat_counts` as a warning on GCC 14+.
ARM GCC defines `int32_t` as a 32-bit `long`, while `read_number` expects an
`int *`. The firmware and extension builds retain their normal diagnostics.

This check needs CMake, a native C compiler, `arm-none-eabi-gcc` with
newlib, and the same Ghidra and JDK setup as the other workload tests.
Install Unicorn with `python -m pip install 'unicorn>=2,<3'`.
Set `ARM_CC` for all profiles or an architecture-specific variable such as
`CORTEX_M4F_CC` or `ARMV7A_MIXED_CC` to override it. The first run can reuse a
pinned x86-64 pcre2 checkout or fetch the pinned release.

The test builds pinned pcre2 into a bare-metal ARM ELF. The harness runs
plain and UTF regex cases drawn from upstream `testdata` through the normal
and DFA matchers. A native build of the same harness supplies the expected
compile results, match results, and capture offsets. The host comparison
permits different resource-limit errors because pcre2's 32-bit and 64-bit
recursion frames use different amounts of memory. Unicorn runs the original
firmware, then the image compacted using a Ghidra export. The two ARM
result streams must match byte for byte. The test also executes three assembly
routines that must call a shared outlined body after compaction. It requires
nonzero freed space and verifies the codezip receipt.
Build logs, the export, the receipt, and the summary are under
`test/build/e2e/<arch>/`.

Run `python -m pytest -q test/e2e/test_loadable_elf.py` for the Linux loader
check. It builds dynamically linked x86-64 executables, including PIE
with RELA and RELR relocations, and a shared object. It checks codezip and recr
receipts and executes the rewritten files with a separate shared dependency.
The fixtures use GCC, GNU ld with `-z pack-relative-relocs`, and a loader that
supports RELR. An RV64 PIE case runs through QEMU with the RV64 prerequisites
below.

## Prerequisites

The [test installer](../setup.md) sets up the tools below on x86-64 Fedora,
Debian and Ubuntu. Source `.venv/test-env` from the repository root before
running the targets.

- Linux x86-64 with a C compiler, `make`, `git`, and autotools
  (`autoconf`, `automake`, `libtoolize`).
- Ghidra 12.2 with JDK 25, at `~/opt/ghidra` by default. Override the location
  with `GHIDRA_HOME`.
- Network access the first time the source checkout is created.
- All RV32 builds and the LP64 and LP64F builds need Zig with
  `riscv32-linux-musl` or `riscv64-linux-musl` support and the corresponding
  QEMU user emulator. Use `ZIG`, `RISCV32_QEMU` and `RISCV64_QEMU`
  to override the tool locations.
- For `--arch riscv64`: `riscv64-linux-gnu-gcc` and either
  `qemu-riscv64-static` or `qemu-riscv64` on `PATH`, plus the matching
  `/usr/riscv64-linux-gnu` sysroot. On Ubuntu:

  ```sh
  sudo apt install gcc-riscv64-linux-gnu libc6-dev-riscv64-cross qemu-user
  ```

  Override the defaults with `RISCV64_CC` (which may include compiler
  arguments such as `--sysroot=...`), `RISCV64_QEMU`, and `RISCV64_SYSROOT`.

## What it does

1. Clones `pcre2` tag `pcre2-10.49` (commit
   `6f9d7c1373262c541324a16a358785b33ef116cf`) into
   `test/build/e2e/<arch>/pcre2`. A cached checkout at the wrong commit is
   replaced.
2. Configures and builds it with

   ```text
   --disable-shared --disable-jit
   CFLAGS=-O0 -g3 -fno-pie -fno-inline -fno-omit-frame-pointer
          -falign-functions=1
   LDFLAGS=-no-pie
   ```

   RV32 adds `-mno-relax -fno-stack-protector -fno-sanitize=all` to `CFLAGS`
   and `-static` to `LDFLAGS`.

   The finished `pcre2test`, `pcre2grep`, and `pcre2posix_test` binaries are
   saved under `test/build/e2e/<arch>/baseline/`, keyed by the pinned commit,
   target, build flags, and binary hashes. Later runs reuse them instead of
   rebuilding. A cross build keeps the real ELF as `<name>.<arch>` and puts a
   small qemu wrapper at `<name>`, so `make check` runs the target binaries
   without binfmt registration.
3. Runs `make check` as a baseline. On musl targets the runner passes `~3`
   to `RunTest` to skip the French locale case, which assumes single-byte
   French character classes. It uses musl's no-match result for the
   unknown-locale case in `RunGrepTest` and restores the upstream expectation
   after each run. The same selection applies after rewriting.
4. Builds the `pcre2grep` library corpus (see below) and captures its output.
   Cross builds include the real target ELF in the corpus cache key.
5. Exports `pcre2test` and `pcre2grep` with the repository's
   `ExportGhidraXml.java`, unless the processor setting and SHA-256 hashes of
   the binary, script and cached XML match
   `test/build/e2e/<arch>/results/ghidra-exports.json`. Entries without an
   XML hash trigger a fresh export. The runner also verifies that
   Ghidra selected a `RISCV` language for RISC-V and parses each export with
   the production parser, recording the function count in the summary.
6. Runs codezip on both binaries with `--receipt`.
7. Checks that the output keeps the file size, fills the receipt's `freed`
   ranges with `0xff`, and only changes other bytes inside its `modified`
   ranges. Both programs must report modified ranges from outlining on
   each RISC-V target.
8. Installs the codezipped binaries, runs `make check` and the library corpus
   again, and restores the originals even if either check fails.
9. Checks the freed byte count for each original build against its
   [compactness minimum](#compactness-minima).

Logs, exports, receipts, and `summary.json` are written under
`test/build/e2e/<arch>/`. Remove that directory to force a fresh checkout,
build, and Ghidra export. `--baseline-only` performs steps 1-3
and 5, then records `codezip: skipped` in the summary.

## pcre2grep library corpus

`RunGrepTest` concentrates on pcre2grep's file and option handling and barely
touches the statically linked pcre2 library. `grep_corpus.py` extracts the
`/pattern/` lines and subject strings from pcre2's own `testdata/testinput*`
files and runs them through the binary in plain and UTF (`-u`) modes. Inline
equivalents of pcre2test's `i`, `m`, `s`, `x`, `ucp`, and related modifiers are
added where pcre2grep has no per-pattern option.

Each candidate pattern is compiled and run against the whole subject corpus
using a reference binary. Patterns that fail, write to stderr, or take longer
than half a second are dropped. `test/e2e/survivor_cases.json` holds verified
single-pattern cases for code that the bulk corpus cannot reach: 158 special
cases (normal `-o` output, sometimes with an extra option such as `-v`,
`-P`, or `-U`), 16 compile-error cases (run separately so one bad pattern does
not abort the corpus), and 4 default-output cases (run without `-o`). Cases
can also supply raw `subjects_hex` bytes. The result is
cached under `test/build/e2e/<arch>/grep-corpus/<digest>/`, keyed by the testdata,
the reference binary, the curated cases, and the filter limits, so the build
happens once per checkout. The bulk corpus has roughly 3,000 plain and 1,800
UTF patterns over about 4,000 subject lines. Running both modes natively takes
roughly 10–15 seconds. Under QEMU, a single mode can take several minutes.
`run_e2e.py` allows 240 seconds per `pcre2grep` invocation when capturing
the baseline and comparing the rewritten binary. A timeout invalidates
the baseline or fails the comparison, including for individual curated cases.

`run_e2e.py` captures the corpus output before codezip and requires the
codezipped `pcre2grep` to produce identical stdout, stderr, and exit status.
`mutation_check.py` uses the same corpus as an additional oracle.

## Mutation sensitivity check

A passing suite is only useful if it would notice a broken rewrite.
`mutation_check.py` operates on the native x86-64 build. It flips random bytes
in the codezipped binaries and runs the matching pcre2 script (`RunTest` for
`pcre2test`; `RunGrepTest` plus the library corpus for `pcre2grep`):

```sh
make -C test e2e-mutation
# or: test/e2e/mutation_check.py --trials 40 --flips 8
```

By default it uses 20 trials per binary, flips one executable byte per trial,
and exits nonzero if a detection rate falls below 40%. `--region mapped` and
`--region file` widen the mutation pool to loadable bytes or the whole file;
debug sections, symbol tables, and read-only data are not executed, so those
regions dilute the measurement.

The sensible expectation is not 100%, and single-byte detection has a hard
ceiling. Even `pcre2test`'s `RunTest`, which executes about 97% of the match
engine, notices only 64% of single-byte flips (22 of 33 flips inside `match`
are semantically inert). The bulk library corpus raises `pcre2grep` from about
22% to 52% in a 100-trial run at one flip. Three survivor samples have since
been triaged one by one. The 57 survivors of the first sample produced 38
witnesses and the 42 survivors of a second 100-trial sample (seed 2) produced
18 more. A third sample, eight 100-trial runs (seeds 3-10), left 346
survivors; triage produced 122 more witnesses, taking that sample from 56.8%
to 72%. The 267 mutations still uncaught across the three samples are
equivalent mutants, unreachable internal-error/UTF paths, or need a library
API that `pcre2grep` does not expose (partial matching, offset limits,
invalid-UTF checking, copied subjects, alternate compile contexts). Increasing
`--flips` makes the corruption large enough to reach observable state. Use
`--region code --flips 1` for the strictest measurement of the bytes the
programs execute, or `--flips 8` for a coarser check.

Because each `pcre2grep` trial also runs the corpus, a 20-trial run takes
several minutes. The first run also pays the one-time corpus build.

The script writes per-trial logs for detected mutations, plus a JSON record of
every mutation and outcome, under `test/build/e2e/x86_64/`. It requires the
`pcre2test.codezip` and `pcre2grep.codezip` artifacts from `make -C test e2e`.

## Build flag notes

GCC emits switch jump tables even at `-O0`. The uplifter cannot resolve the
targets of the resulting indirect jump, so when a reachable instruction has an
unresolved local flow it treats the remaining decoded bytes as additional entry
regions. The function keeps its `UNK_LOCAL` outgoing reference, which lets
passes that need a complete CFG skip it. The fixture therefore does not need
`-fno-jump-tables`.

## Recorded result

On the pinned build used during development, both suites passed before and
after the rewrite:

| Binary | Freed bytes | Freed ranges |
| --- | ---: | ---: |
| `pcre2test` | 515 | 63 |
| `pcre2grep` | 2146 | 48 |
| **Total** | **2661** | **111** |

The exact counts depend on the compiler and glibc. See `summary.json` for
the current run and [compactness.json](compactness.json) for the enforced
minima.
