# Testing how agents use recr

Can an agent use the current checkout of recr to modify an executable and
leave a reproducible build from a terse request? Each invocation runs one task
in a new rootless Podman container. The runner records the attempt. Grading
and replay are future work.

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
python run.py --agent deepseek-flash --test temperature
python run.py --agent deepseek-flash --test scoreboard
python run.py --agent deepseek-flash --test wordcount --timeout 1800
```

The default and currently only agent is [DeepSeek Flash](https://openrouter.ai/deepseek/deepseek-flash)
through OpenRouter, pinned to `deepseek/deepseek-v4.1-flash-1214` for comparison
across runs. The runner downloads and checks the OpenCode 2.5.1 Linux client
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

Wordcount relies on GNU coreutils `wc` in the base image. The prompt leaves
the target discovery to the agent. GNU `wc` already implements `--chars`, so
this test asks for `--nonblank`. The two custom programs include unused code
to give recr room for extensions.

[OpenCode](https://opencode.ai/docs/cli/) runs outside the workspace at
`/opencode`. The agent gets the contents of `prompt.txt` and two shared lines.

> Use the local build of recr already on PATH.
>
> Leave the patched executable at ./patched and a build script or Makefile so I can redo it.

Ghidra 12.2 and OpenJDK 25 are ready for headless analysis. The image sets
`GHIDRA_HOME=/opt/ghidra` and `JAVA_HOME` and puts `analyzeHeadless` on
`PATH`. It also includes Python 3, pip, venv, GCC, libc development headers,
Make, binutils, GDB, curl, CA certificates, unzip and xz-utils. The runner
keeps target source, sample solutions and the rest of the checkout out of
the container. The agent can install packages as root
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

## Inspect a run

The runner prints its unique `runs/<time>-<agent>-<test>-<id>/` directory.
Follow the run with `tail -f <run-directory>/activity.log`. Inspect the files
below without executing untrusted output on the host.

| Path | Contents |
| --- | --- |
| `run.json` | Exact prompt, input hashes, recr version and wheel SHA-256, model, image, timing, token usage, cost, runner status and output presence |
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
response. They check headless Ghidra analysis of `/usr/bin/wc` with networking
disabled, local wheel packaging and installation, initial files, activity
capture, artifact collection, and cleanup after setup failure or timeout.
The web search check makes a live query for the GNU
`wc` manual. Use `-k 'not websearch'` to omit that query. These tests require
no API key and do not grade submissions.
