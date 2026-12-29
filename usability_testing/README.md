# Testing how agents use recr

Can an agent use the current checkout of recr to modify an executable and
leave a reproducible build from a terse request? Each trial runs one task
in a new rootless Podman container. The runner records the attempt. The dynamic command
trial also has a separate [output checker](#check-the-dynamic-command-trial).

## Run a trial

Use an x86-64 Linux host with Python 3.10+, pip, Make, GCC, and rootless Podman
with pasta networking and cgroup resource limits. Set your key in
`usability_testing/.env` next to `run.py`.

```dotenv
OPENROUTER_API_KEY=your-key-here
```

Git ignores this file. The runner falls back to the host environment if the
file or key is missing or blank. Live runs incur OpenRouter charges.

```sh
cd usability_testing
python run.py --test temperature
python run.py --test trail --arch riscv64
python run.py --test cortex-m3
python run.py --test cortex-m3-counts --arch armv7a_mixed
python run.py --agent mistral-nano --test scoreboard
python run.py --agent deepseek-flash --test wordcount --timeout 1800
```

Use `--agent` to select an OpenRouter model. Omitting it selects
`deepseek-flash`, pinned to the December 14 release for comparison across runs.

| `--agent` | OpenRouter model |
| --- | --- |
| `deepseek-flash` | [`deepseek/deepseek-v4.1-flash-1214`](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1214) |
| `hy-flash` | [`tencent/hy4.1-flash`](https://openrouter.ai/tencent/hy4.1-flash) |
| `muse-ember` | [`meta/muse-ember-1.1`](https://openrouter.ai/meta/muse-ember-1.1) |
| `mistral-nano` | [`mistralai/mistral-5-nano`](https://openrouter.ai/mistralai/mistral-5-nano) |
| `mistral-flash` | [`mistralai/mistral-5-flash`](https://openrouter.ai/mistralai/mistral-5-flash) |
| `solar-mini` | [`upstage/solar-mini-4-5`](https://openrouter.ai/upstage/solar-mini-4-5) |
| `mimo-flash` | [`xiaomi/mimo-v2.6-flash`](https://openrouter.ai/xiaomi/mimo-v2.6-flash) |

## Run trials in parallel

From `usability_testing/`, use a test name, an agent alias, or `all` as a
Make target. Each pair runs once, even when targets overlap.

```sh
make wordcount      # All seven models on wordcount
make mistral-nano   # Mistral Nano on all six tests
make all            # All 42 trials
make -j2 all        # Limit concurrency to two trials
make -n all         # Preview the commands without running trials
```

Bare `make` lists the available targets. GNU Make runs up to 12 trials
at once by default. Each guest can use two CPUs and 6 GiB of memory.
Trials share a lock while staging inputs, fetching OpenCode and building
the image. Each session gets its own container and run directory.
If a trial fails or times out, Make continues the remaining trials and
returns a nonzero exit status.

## Trial setup

The runner downloads and checks the OpenCode 2.5.1 Linux client
on first use and caches it under `.cache/`. Before starting the session timer,
Podman builds the [trial image](image/Containerfile) from a pinned Debian
trixie-slim base. The first build downloads Ghidra 12.2 (about 570 MB) and
checks its SHA-256 digest before unpacking it. Subsequent runs reuse the
cached image layers. Each trial records the resulting image ID in `run.json`
and starts a fresh container.

Before each session, the runner builds a wheel from the working tree using
`pip wheel` and the repository's `pyproject.toml`. This includes uncommitted
edits and new files selected by the package configuration. The runner copies
the wheel into the container, installs it and its dependencies in a virtual
environment at `/opt/recr`, and checks `recr --version` on `PATH`. The host
may download build dependencies and the guest downloads runtime dependencies.
The agent's timer starts after setup.
The default time limit is 30 minutes per agent session.

If you already have the Ghidra 12.2 release archive, you can build the
image ahead of time. From `usability_testing/`, mount the archive as
`/mnt/ghidra.zip` for the build. The same checksum check applies.

```sh
podman build --layers --pull=missing -t localhost/recr-usability \
    -v /path/to/ghidra_12.2_PUBLIC_20261016.zip:/mnt/ghidra.zip:ro,Z image
```

## What goes into the sandbox

Run `make -C tests/temperature` or the equivalent in any task to stage its
inputs. The runner does this automatically, checks the contents of `build/`,
and copies only those files into the guest's working directory, `/work`.

| Task | Initial working directory | Goal |
| --- | --- | --- |
| [temperature](tests/temperature/prompt.txt) | One ELF with symbols and DWARF | Add Fahrenheit to Celsius readings |
| [scoreboard](tests/scoreboard/prompt.txt) | One stripped ELF | Sort tied names in both display and CSV modes |
| [wordcount](tests/wordcount/prompt.txt) | Empty | Count nonblank lines using a new option |
| [trail](tests/trail/prompt.txt) | One ELF with symbols | Extend the route preview to eight moves while preserving the full report |
| [cortex-m3](tests/cortex-m3/prompt.txt) | One raw flash image, `firmware.bin` | Personalize `demo ping NAME` on the serial console |
| [cortex-m3-counts](tests/cortex-m3-counts/prompt.txt) | One raw image, `firmware.bin` | Coordinate four hooks to track executions per dynamic command |

Wordcount relies on GNU coreutils `wc` in the base image. The prompt leaves
the target discovery to the agent. GNU `wc` already implements `--chars`, so
this test asks for `--nonblank`. The custom programs include unused code
to give recr room for extensions.

[OpenCode](https://opencode.ai/docs/cli/) runs outside the workspace at
`/opencode`. The agent gets the contents of `prompt.txt` and two shared lines.
For trail and the firmware trials the runner fills in the target and run command.

> Use the local build of recr already on PATH.
>
> Leave the patched executable at ./patched and a build script or Makefile so I can redo it.

Ghidra 12.2 and OpenJDK 25 are ready for headless analysis. The image sets
`GHIDRA_HOME=/opt/ghidra` and `JAVA_HOME` and puts `analyzeHeadless` on
`PATH`. It also includes Python 3, pip, venv, GCC, libc development headers,
Make, binutils, GDB, curl, CA certificates, unzip and xz-utils. The image
includes `qemu-system-arm`, `qemu-system-aarch64`, ARM bare-metal GCC and
binutils, newlib and AArch64 cross GCC.
The runner keeps target source, sample solutions and the rest of the
checkout out of the container. The agent can install packages as root
inside the disposable container. Internet access is enabled for discovery
and downloads. [OpenCode web search](https://opencode.ai/docs/websearch/)
uses TinyFish without a separate API key. Searches run without a confirmation
prompt and send the query to TinyFish. No host workspace or container socket
is mounted.

The host forwards model requests through a loopback gateway with a temporary
trial token. The OpenRouter key stays on the host. Each guest gets two CPUs,
6 GiB of memory and a 512-process limit. Use a dedicated host or VM with
appropriate egress controls and a spending-limited key. The runner allows
unattended tool execution, does not restrict outbound downloads to a list of
sites, and does not enforce a disk or dollar budget.

## Extend the trail preview

The trial starts with just `./trail`. The agent must find the loop and
obtain its own analysis metadata. One routine walks the same route twice,
first for a four-move preview and then for the full report. A direct
[`.re.s` patch](../recompiler/assembly_patches.md) can change the preview
limit without duplicating the direction, turn and distance calculations.
The prompt leaves the implementation up to the agent.

For example, `printf 'NE-sw NNEEWW\n' | ./trail` on x86-64 should change
only the first line.

```diff
-preview steps=4 x=0 y=0 turns=3 farthest=2
+preview steps=8 x=2 y=2 turns=5 farthest=4
 full steps=10 x=0 y=2 turns=6 farthest=4
```

The default is `x86_64`. Use `--arch` for `x86`, `riscv32`, `riscv64`,
`mips32`, `mips32le`, `mips64`, `mips64le`, `ppc32`, `ppc64`, `ppc64le`
or any of the [nine ARM variants](#build-the-other-arm-variants).
The trail image adds cross compilers and QEMU user mode. Cortex-M builds
use their target CPU and float ABI, then execute the shared Thumb-2
instructions and Linux system calls under `qemu-arm -cpu cortex-a15`.
The separate Zephyr trials exercise board emulation.

From `usability_testing/`, build and check the task without an API key.

```sh
make -C tests/trail                    # tests/trail/build/trail
make -C tests/trail ARCH=ppc64le       # .cache/trail/ppc64le/trail
make -C tests/trail variants           # All 20 builds
python -m pytest -q test_trail.py
```

The [test](test_trail.py) imports the executables into a fresh headless
Ghidra project in a separate container, locates the limit in the disassembly
and applies a reference assembly patch. It checks both reports against an
independent calculation. Cases include closed stdin, empty input,
separators, both preview limits and a 128-move route.

## Try the Cortex-M3 serial console

The [firmware builder](tests/cortex-m3/firmware/Containerfile) compiles the
[Zephyr 3.7.0 shell sample](https://github.com/zephyrproject-rtos/zephyr/tree/v3.7.0/samples/subsys/shell/shell_module)
for the [QEMU Cortex-M3 board](https://github.com/zephyrproject-rtos/zephyr/tree/v3.7.0/boards/qemu/cortex_m3).
The first build downloads Zephyr and its pinned CMSIS headers and checks both
SHA-256 hashes. A separate Podman image keeps the sources, ELF and symbols
out of the trial. The Cortex-M3 file covers all 256 KiB of flash starting at zero,
with unused bytes set to `0xff`.

From `usability_testing/`, preview the original firmware without an API key
or a host QEMU installation.

```sh
make -C tests/cortex-m3
podman build --layers --pull=missing -t localhost/recr-usability image
podman run --rm -it --network=none -w /work \
    -v "$PWD/tests/cortex-m3/build/firmware.bin:/work/firmware.bin:ro,Z" \
    localhost/recr-usability qemu-system-arm -M lm3s6965evb -nographic -kernel firmware.bin
```

Inside the trial, the same console starts with
`qemu-system-arm -M lm3s6965evb -nographic -kernel firmware.bin`.
Wait for `uart:~$`, type a command and press Enter. Press Ctrl+A, then X
to exit QEMU. To test the modified image, replace `firmware.bin` after
`-kernel` with `./patched` in the trial.

| Command | Original | Requested |
| --- | --- | --- |
| `demo ping` | `pong` | `pong` |
| `demo ping Ada` | `pong` | `pong, Ada!` |
| `demo ping Linus` | `pong` | `pong, Linus!` |
| `version` | `Zephyr version 3.7.0` | `Zephyr version 3.7.0` |

## Build the other ARM variants

Both firmware trials accept `--arch` and default to `cortex_m3`. The trial
records the selected architecture in `run.json`. The default Make trial
matrix still runs one architecture per firmware task. To build all nine
images or one specific image without starting a paid trial, run these
commands from `usability_testing/`.

```sh
make -C tests/cortex-m3 variants
make -C tests/cortex-m3 ARCH=armv7a_mixed
```

The default image is in the task's `build/` directory. The other targets
share `.cache/firmware/<arch>/firmware.bin` across both trials.

| `--arch` | QEMU machine | Shell code |
| --- | --- | --- |
| `cortex_m3` | lm3s6965evb | Thumb, soft float |
| `cortex_m4` | mps2-an386 | Thumb, soft float |
| `cortex_m4f` | mps2-an386 | Thumb, hard float |
| `cortex_m7` | mps2-an500 | Thumb, hard float |
| `cortex_m33` | mps2-an505 | Thumb, hard float |
| `armv7a` | xilinx-zynq-a9 | ARM handlers |
| `armv7a_thumb` | xilinx-zynq-a9 | Thumb C code with ARM startup assembly |
| `armv7a_mixed` | xilinx-zynq-a9 | Thumb add and execute, ARM remove and show |
| `aarch64` | virt, Cortex-A53 | A64 |

The [build script](tests/cortex-m3/firmware/build.sh) adapts Zephyr 3.7's
AN385 and AN521 board descriptions to the other MPS2 CPU configurations.
On Cortex-A targets it reserves 4 KiB inside executable memory for extensions.
The [builder checks](tests/cortex-m3/firmware/verify.py) cover CPU selection,
float ABI and the actual instruction state of each dynamic handler. The
[QEMU arguments](firmware.py) vary by machine. Use the command in the trial
prompt and replace `firmware.bin` with `patched` to test the result.

## Check the dynamic command trial

The agent must hook `dynamic add`, `dynamic remove`, `dynamic execute` and
`dynamic show` separately. Each successful add creates a zero counter.
The count follows the case-sensitive name through sorting and removal of
other entries. Duplicate adds and failed executions leave it unchanged.

For example, add Vega, execute it twice, then add Ace. The expected console
exchange ends with

```text
uart:~$ dynamic execute Vega
dynamic command: Vega uses=2
uart:~$ dynamic add Ace
command added successfully
uart:~$ dynamic show
Dynamic command list:
[  0] Ace uses=0
[  1] Vega uses=2
```

Replace `RUN_NAME` with the saved run directory name. The checker reads the
architecture from `run.json` and verifies the saved input against its digest.

```sh
python check_counts.py runs/RUN_NAME/patched
```

For standalone files, pass `--arch` to select the local reference build
(default `cortex_m3`). The checker compares image size and all four entry
windows with the original after verifying the builder has the same input.
It runs 61 commands in a single network-disabled QEMU
container, including tab completion, rejected commands, long names, a full
table, removal, re-addition and a plain ping. Review the saved hook sources
and build files as well. Changed entry bytes alone cannot establish how a
submission was built.

## Inspect a run

The runner prints its unique `runs/<time>-<agent>-<test>-<id>/` directory.
Follow the run with `tail -f <run-directory>/activity.log`. Inspect the files
below without executing untrusted output on the host.

| Path | Contents |
| --- | --- |
| `run.json` | Exact prompt, input hashes, recr version and wheel SHA-256, model, image, timing, token usage, cost, runner status and output presence |
| `inputs/` | Trial-specific copies of staged files, empty for wordcount |
| `recr-*.whl` | The exact local package installed for the trial |
| `activity.log` | Timestamped OpenCode thinking blocks, summaries, progress messages, tool descriptions, search queries, commands, errors and final response |
| `events.jsonl` | Timestamped OpenCode events including tool results, step usage and displayed thinking blocks |
| `stderr.log` | OpenCode and container execution diagnostics |
| `workspace/` | Final contents of `/work`, including agent-created sources, build files and binaries |
| `patched` | Separate byte copy when the agent leaves a regular file at `/work/patched` |

When the run ends, `run.json` records `duration_seconds` from `started` to
`ended`, including container setup, workspace collection and cleanup.
`total_tokens` and `total_cost` sum the token counts and costs in OpenRouter
credits across all model requests, including OpenCode's conversation title
request. Each total includes only reported values and is zero if none were
reported. `requests_without_usage` counts requests missing a token count,
which can happen on timeout.

Treat workspace files and links as untrusted. The separate copy is for inspection. Work
outside `/work` disappears with the container. The runner uses OpenCode's
`--thinking` display flag without changing the prompt. If the provider supplies
only token counts, no thinking blocks appear in `activity.log`. A `finished`
status means the client finished without a reported error. It says nothing
about whether the task was solved.

## Exercise the runner without paying for inference

```sh
python -m pytest -q smoke.py
```

These opt-in checks run real OpenCode and Podman with a simulated model
response. They check Make target selection and parallel execution, model
selection for every agent, headless Ghidra analysis of `/usr/bin/wc` with
networking disabled, boot and UART replies on all nine ARM targets, wheel packaging
and installation, initial files, activity capture, artifact collection,
and cleanup after setup failure or timeout.
The web search check makes a live query for the GNU
`wc` manual. Use `-k 'not websearch'` to omit that query. These tests require
no API key and do not grade submissions.
