# Test setup on x86-64 Linux

Run these commands as a regular user from the repository root. The installer uses
`sudo` for distribution packages. Run it from the checkout where you will test.

```sh
./install.sh
source .venv/test-env
python -m pytest -q --ignore=test/gpu
```

The installer targets Fedora with DNF and Debian or Ubuntu with APT. Use current
package repositories with OpenJDK 25, such as Fedora 45, Debian 13, Ubuntu 24.04
or Ubuntu 26.04. Ubuntu needs the Universe repository. Ubuntu 22.04 lacks
`passt` in its standard repositories, so the full installer targets newer
Ubuntu releases. Allow several GiB for
cross-compilers, emulators and test builds. The setup needs network access and
a writable home directory. Review pending offline updates before installing
packages on Fedora. DNF can invalidate a queued update.

In each new Bash session, run `source .venv/test-env`. This activates the
checkout's Python environment and selects the JDK, Ghidra, the RV64 compiler
and sysroot, and the PPC64 ELFv1 compiler. Activating only
`.venv/bin/activate` misses these settings.
The installer leaves shell startup files alone. Rerun it to update the environment
after dependency changes.

Run `./install.sh --check` on the host to repeat the checks without installing
packages or fetching test inputs. It verifies Python dependencies and JDK 25,
links native and cross-target probes, and checks MinGW and Windows Clang with
Control Flow Guard. It builds the original outlining workload with Zig and
checks its output under QEMU for each audited ABI. Separate probes check
the RV64 Linux loader and libc with the configured sysroot and static
glibc for big-endian PPC64 ELFv1. Ghidra must export a native ELF whose
XML the parser can read as x86-64 with a `main` function.

The check runs `wine --version` and `podman unshare true`. Running Windows
executables and starting containers remain part of the end-to-end and smoke
tests, respectively.

## Shell completion

A regular install (`python -m pip install .`) places completion scripts under
the same prefix as the two commands. Try typing `recr --ins` and pressing
Tab. The shell can complete options, ISA names, warning flags, paths and
`recr --docs` selectors without starting Python or opening an analysis database.
For a live Ghidra project, type the program name and `@` before completing
the path to its `.gpr` file.

| Shell | Automatic discovery |
| --- | --- |
| Bash | With [bash-completion](https://github.com/scop/bash-completion#faq) loaded, version 2.12 or newer finds `share/bash-completion/completions` under the command's prefix, including an activated virtual environment. |
| Zsh | [compinit](https://zsh.sourceforge.io/Doc/Release/Completion-System.html#Use-of-compinit) searches `fpath` for `_recr` and `_codezip`. For a virtual environment, put `fpath=("$VIRTUAL_ENV/share/zsh/site-functions" $fpath)` before `compinit`. |
| Fish | [Fish](https://fishshell.com/docs/current/completions.html#where-to-put-completions) searches `fish_complete_path`. For a virtual environment, use `set -p fish_complete_path "$VIRTUAL_ENV/share/fish/vendor_completions.d"`. |

Editable installs (`python -m pip install -e .`) can omit these files.
After `./install.sh`, `source .venv/test-env` registers both commands in
interactive Bash and Zsh sessions. For a standalone editable install, use
the checkout's `completions` directory directly. In Bash, source
`completions/recr.bash` and `completions/codezip.bash`. In Zsh, prepend
`"$PWD/completions"` to `fpath` before `compinit`. In Fish, run
`set -p fish_complete_path "$PWD/completions"` from the checkout.

After changing CLI arguments, warnings, ISA names or guide pages, regenerate
the scripts with the test extra installed and commit the updated files.

```sh
source .venv/test-env
python -m completions.generate
python -m pytest -q test/test_completions.py
```

The tests compare all six scripts with fresh output and exercise completion
in the available shells. The Zsh and Fish checks require those shells on PATH.

## Dependencies by workload

| Workload | Required tools |
| --- | --- |
| Python tests and CLIs | Python 3.10+, venv, pip, setuptools 77+ for the editable build, Capstone 6.0.0a11, pyelftools, PyYAML, tree-sitter, tree-sitter-c and pytest. The test extra also installs shtab, Unicorn 2 and Zig 0.17.1 from the ziglang wheel. See [pyproject.toml](../pyproject.toml) for version constraints. |
| Native ELF and raw tests | GNU Make, GCC, glibc headers, GNU binutils including ELF32 support, and NASM 2.16.02 or newer. The x86-32 fixtures compile with `-m32`. The loader tests need GNU ld and glibc with RELR support. |
| Headless exports | [Ghidra 12.2](https://github.com/NationalSecurityAgency/ghidra/releases/tag/Ghidra_12.2_build) and a full JDK 25, including `javac`. |
| RV32 and RV64 | RISC-V GNU binutils (`binutils-riscv64-linux-gnu`) for both XLENs, cross GCC, an RV64 glibc sysroot with development files and loader, and Zig for the static [RV32, LP64 and LP64F musl workloads](e2e/README.md#risc-v-pcre2). |
| Cortex-M and ARMv7-A | `arm-none-eabi` GCC, assembler, linker, objdump and newlib with `nosys.specs`. The [PCRE2 firmware workloads](e2e/README.md#arm-pcre2-firmware) use Unicorn 2 and require ARM-state and Thumb multilibs. |
| AArch64, MIPS and PowerPC | Zig with cross-target support. Set `MIPS_AS=mips64-linux-gnu-as` for the full MIPS manual assembler cross-check. The Power ISA inventory uses `powerpc64-linux-gnu-as` with Power10 support. The PPC64 dispatch test needs QEMU with `-cpu power10`. ELFv1 also uses `powerpc64-linux-gnu-ld`. The ELFv1 hook tests use cross GCC. Big-endian ELFv1 PCRE2 needs static glibc. The little-endian ELFv1 compaction and hook tests build a static musl runtime. |
| Cross-execution and outlining audit | QEMU user mode for i386, x86_64, arm, aarch64, riscv32, riscv64, mips, mipsel, mips64, mips64el, ppc, ppc64 and ppc64le. The runners accept either `qemu-<cpu>-static` or `qemu-<cpu>`. |
| PCRE2 end-to-end tests and audits | Git, Autoconf, Automake, Libtool, Perl, pkg-config and CMake. The first build fetches the pinned upstream source. |
| Windows PE end-to-end tests | MinGW-w64 GCC and binutils for x86-64, Wine with 64-bit support, and Windows-targeted Clang for Control Flow Guard. The [marker tests](e2e/README.md#windows-pe-marker-hooks) also require headless Ghidra and Unicorn. |
| Windows PE hooks using new sections | Windows-targeted Clang, MinGW-w64 GCC with i386 linker emulation, and Unicorn. See [the hook matrix](e2e/README.md#windows-pe-hooks-using-new-sections). |
| [Usability smoke tests](../usability_testing/README.md) | Rootless Podman, pasta from passt, subordinate UID/GID ranges and cgroup resource limits. Run as a regular user. The runner fetches its pinned OpenCode client and Debian image on first use. The smoke suite uses a simulated model, with one live public web search. |
| Installer | Bash, sudo, CA certificates, curl, sha256sum, tar, xz and unzip. |

## Tool locations

- The installer uses an explicit `GHIDRA_HOME` or reuses Ghidra 12.2 in
  `~/opt/ghidra`. Otherwise it installs the verified release in
  `~/opt/ghidra_12.2_PUBLIC`. The PCRE2 runners create disposable Ghidra
  projects in the system temporary directory. Ghidra rejects project paths
  containing components that begin with a dot. If needed, set `TMPDIR` to a
  directory such as `/tmp`. The checkout can stay in a hidden directory.
- Fedora's distribution cross GCC handles freestanding RISC-V builds. For RV64
  Linux the installer uses the [Bootlin LP64D glibc SDK](https://toolchains.bootlin.com/downloads/releases/toolchains/riscv64-lp64d/tarballs/)
  under `~/opt`. Debian and Ubuntu use the packaged cross GCC and
  `/usr/riscv64-linux-gnu`. Override `RISCV64_CC` and `RISCV64_SYSROOT` together
  after sourcing the environment to use another SDK.
- For [PowerPC PCRE2](e2e/README.md#powerpc-pcre2), the installer uses
  `PPC64_ELFV1_CC` when set. By default it tries a static libc link with
  `powerpc64-linux-gnu-gcc`. If that fails, it installs the pinned Bootlin
  powerpc64-power8 glibc SDK under `~/opt`. The same GCC also builds
  little-endian ELFv1 tests. Set `PPC64LE_ELFV1_CC` to use another GCC
  for that byte order. The freestanding ELFv1 audit
  uses Zig to emit assembly and GNU binutils to assemble and link it.
- The installer puts `zig` in `.venv/bin`. If the distribution NASM is too old,
  it builds NASM 3.02 there. NASM 2.16.01 emits an incorrect PTWRITE encoding.
  The Ghidra, SDK and NASM downloads are checked against pinned SHA-256 hashes.

## Additional checks

```sh
make -C test e2e-outline-audit
make -C test e2e-powerpc-pcre2
make -C test e2e-recr-powerpc-pcre2
make -C test e2e
make -C test e2e-mutation
make -C test e2e-recr
(cd usability_testing && python -m pytest -q smoke.py)
(cd usability_testing && python -m pytest -q test_trail.py)
```

See the [end-to-end guide](e2e/README.md) for the architecture-specific targets,
emulator overrides and prerequisites for each check. Run `e2e` before
`e2e-mutation` to prepare its inputs. Install accelerator drivers separately.
The GPU suite uses CUDA if `nvcc` is on `PATH`, otherwise Vulkan. CUDA
requires `nvcc` and a CUDA device. Vulkan requires a Vulkan 1.1 loader and
compute driver. A software driver such as Mesa Lavapipe also works. See
[the shader guide](../gpu/vulkan/README.md) for the optional build tools.

Select one backend explicitly, or repeat the option to test both.

```sh
python -m pytest -q test/gpu --gpu-backend=vulkan
python -m pytest -q test/gpu --gpu-backend=cuda --gpu-backend=vulkan
```

The [CUDA kernels](../gpu/kernels.cu) build into a shared library loaded
through `ctypes`. The library and parsed SLEIGH tables share the
[`codezip-cuda/` cache](../cache.py) under the system temporary directory.
SLEIGH also reuses parsed tables within a process. Raw compaction tests
isolate their compaction cache and share the parsed tables. Use
`recr --cold-cache` for a fresh process that bypasses saved caches.

## Sample binary and exports

Build and run the sample ELF and regenerate its local Ghidra XML export.

```sh
make -C test
./test/build/sample
make -C test ghidra-xml
```

The last command writes `test/build/sample_ghidra.xml`. In pytest, pair
the session fixtures [`sample_elf` and `sample_xml`](conftest.py) for the
local build. Keep parser tests pinned to the metadata in [fixtures/](fixtures/).

## Host-dependent results

Compiler flags, toolchain versions and startup objects can change function
addresses, instructions and segment boundaries. Pytest runs headless Ghidra
on the local x86-64 sample once per session and separately on the extended
x86-64 and RV64 hook samples. The CLI comparison generates equivalent YAML
from the same export. Only parser tests use the committed sample metadata.
Run `python test/uplift_sample.py --no-pretty` to check the local x86-64
sample in a fresh temporary Ghidra project.

### Saved program compatibility

Run the project tests against a specific Ghidra installation by setting
`GHIDRA_HOME` and `JAVA_HOME` after sourcing `.venv/test-env`.
The release checks used JDK 17 for 11.0 and 11.1, JDK 21 for 11.2 through
12.1, and JDK 25 for 12.2.

```sh
PATH="$JAVA_HOME/bin:$PATH" python -m pytest -q test/test_recr_project.py
```

The fixture builds an x86-64 ELF with DWARF 4 and uses headless Ghidra to
save a project and export reference XML. Reading an existing project with
recr requires neither Ghidra nor Java.

### Locale differences

PCRE2's upstream `RunTest` selects its French locale case using `locale -a`
on the host. The x86-32, RV32, AArch64, MIPS and PowerPC musl builds skip
that case because musl classifies accented bytes differently from the
single-byte French locale the case expects. The glibc builds run it when
the locale is available.
