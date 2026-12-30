# Vulkan compute

Use `recr --vulkan` for a build with this backend. Add `--cold-cache` to
force fresh compaction. The Python package includes the SPIR-V modules. A
little-endian host needs the system Vulkan loader, a Vulkan 1.1 compute
driver and host-visible coherent storage buffers. There are no downloads
or compiler calls for Vulkan at run time.

The loader is opened through `ctypes` only when Vulkan is selected. The
backend prefers a discrete GPU, then an integrated GPU, then a virtual GPU.
A software implementation such as Mesa Lavapipe can execute the same
shaders on the CPU. To see which device recr selects, run this from the
source tree or an installed environment.

```sh
python - <<'PY'
import gpu
with gpu.use_backend("vulkan"):
    print(gpu.device_name() or gpu.build_error())
PY
```

## Layout

The dispatch layer in `gpu/dispatch.py` selects a driver for each build.
Both drivers consume the same image mappings, SLEIGH tables, target
lists and outline batches. Vulkan stages the requested address range
with a validity map and enough lookahead to decode across a batch boundary.
The validity map distinguishes zero-filled storage from unmapped bytes.

| Module | Work |
| --- | --- |
| `scan.slang` | Address windows, pointer scans, and range decoding and flow candidates for RISC-V, Thumb, A32 and AArch64 |
| `mips.slang` | MIPS32 and MIPS64 word classification and branch candidates for both byte orders |
| `powerpc.slang` | Big-endian pointers, PowerPC word classification and flow candidates for both byte orders |
| `decode.slang` | x86 flow decode and RISC-V scalar effects using the SLEIGH interpreter in `sleigh.slang` |
| `outline.slang` | Signature intersections, instruction dependencies, x86 stack slots and RISC-V link liveness |

Each compute entry point ships in its own SPIR-V 1.3 file. Each dispatch
uses up to three input buffers and one output buffer. The
shaders use pairs of 32-bit words for 64-bit addresses and masks so they
do not require `shaderInt64`. The CPU checks flow candidates, resolves
deferred work and retains responsibility for rewriting and placement.

The RISC-V range shader reads each even address independently, including
the second parcel of a possible 32-bit instruction. It resolves direct
branches and jumps, zero-base JALR, AUIPC, LUI, ADDI and NOPs. SLEIGH
checks deferred encodings. The A32 range shader resolves B, BL and immediate
BLX. The separate A32 target scan includes possible fallthroughs from
predicated writes to PC for Capstone to check. It also sends A32 ADR
instructions writing PC and both ALU exception return encodings to the
host. The host resolves the rotated displacement and state bit for ADR.
For exception returns it checks the opcode, immediate or shifted register
and possible carry values, then reports known targets for both restored
ARM and Thumb states.

## Rebuild and test

After changing shader sources, regenerate and commit the affected
`.spv` files. The packaged modules were built with Slang 2026.24.2 and
validated with SPIRV-Tools 2026.4. Put `slangc` and `spirv-val` on
`PATH` and run these commands from the project root.

```sh
python -m gpu.vulkan.build
python -m gpu.vulkan.build --check
python -m pytest -q test/gpu --gpu-backend=vulkan
make -C test e2e-recr VULKAN=1
make -C test e2e-recr-mips VULKAN=1
make -C test e2e-recr-powerpc VULKAN=1
```

The build command accepts individual module names such as `scan`. The
`--check` option recompiles to a temporary directory and compares bytes.
Compiler versions can affect the generated SPIR-V. To check driver API
usage, run the GPU suite with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`
and the Khronos validation layer installed. Use pytest's `-s` to see messages.
