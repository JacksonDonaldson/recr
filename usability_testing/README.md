# Testing how agents use recr

Can an agent find recr, install it, work out how to modify an executable, and
leave a reproducible build from a terse request? Each invocation runs one task
in a new rootless Podman container. The runner records the attempt. Grading
and replay are future work.

## Run a trial

Use an x86-64 Linux host with Python 3.10+, Make, GCC, and rootless Podman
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
on first use and caches it under `.cache/`. Podman pulls the pinned Debian
trixie-slim image. The default time limit is 30 minutes per agent session.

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
`/opencode`. The agent gets the contents of `prompt.txt` and one shared line.

> Leave the patched executable at ./patched and a build script or Makefile so I can redo it.

There is no preinstalled recr, compiler, analysis toolkit, target source,
sample solution, or project checkout. The agent can install packages as root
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
| `run.json` | Exact prompt, input hashes, model, image, timing, runner status and output presence |
| `activity.log` | Timestamped OpenCode thinking blocks, summaries, progress messages, tool descriptions, search queries, commands, errors and final response |
| `events.jsonl` | Timestamped OpenCode events including tool results, step usage and displayed thinking blocks |
| `stderr.log` | OpenCode and container execution diagnostics |
| `workspace/` | Final contents of `/work`, including agent-created sources, build files and binaries |
| `patched` | Separate byte copy when the agent leaves a regular file at `/work/patched` |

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
response. They check initial files, activity capture, artifact collection,
and timeout cleanup. The web search check makes a live query for the GNU
`wc` manual. Use `-k 'not websearch'` to omit that query. These tests require
no API key and do not grade submissions.
