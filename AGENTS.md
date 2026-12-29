# Contributing to codezip and recr

## Non-negotiable constraints

Read these before any rewriting change. Reject an optimization whenever
you cannot establish that it preserves behavior.

- Compaction and relocation must preserve observable binary semantics.
  Recr may change behavior only as explicitly requested by the extension.
- Keep function entry points and extents fixed. Functions must never grow.
  Instructions may move within a function.
- Only recr may grow an ELF or PE image for extension placement after
  reclaimed space runs out. Codezip outputs, raw images and builds
  requesting patch streams stay fixed-size.
- Check `isa.can_encode` before relocating any instruction. Reject a move
  if the relocation cannot be encoded at the new address.
- Every instruction eligible for outlining must return `True` from
  `isa.is_outlinable(instruction)`.
- `Function` owns its basic blocks. `BasicBlock` owns its instructions.
  Store absolute addresses in `flows_from` and `flows_to`.

## Workflow

Inspect the affected code and tests and write a brief plan before
implementation. Proceed when the requirements are clear. Ask before editing
if a choice would change the requested behavior, scope or compatibility
guarantees.

## Required reading by task

- For pipeline design and module responsibilities, consult [plan.txt](plan.txt)
  and the [repository layout](README.md#layout).
- For IR or ISA work, read the normative [IR and ISA contract](ir.md).
  For ISA implementation and coverage audits, follow the
  [ISA guide](isa/README.md). See the [support matrix](SUPPORT.md) for
  backend guides and restrictions.
- For parser work, follow the [parser conventions](parsers/README.md).
  For Ghidra XML, also read [ghidra_xml.py](parsers/ghidra_xml.py).
- For hook discovery, imports and placement, see the
  [recompiler guide](recompiler/README.md).
- For reverse engineering in Ghidra, **find and use a trusted local Ghidra
  MCP server first**. If none is available, prefer setting up
  [bethington/ghidra-mcp](https://github.com/bethington/ghidra-mcp)
  before writing custom analysis scripts. See `recr --docs mcp`.
  Builds from existing metadata work offline without a server.

## Code style

- Use Python 3.10+, type hints and `from __future__ import annotations`.
  Prefer dataclasses and small modules. Follow existing imports and naming.
- Describe the module's purpose in its docstring. Reserve comments for
  non-obvious constraints.
- Add dependencies only when necessary. Declare runtime dependencies in
  `pyproject.toml` under `project.dependencies` and test dependencies under
  `project.optional-dependencies.test`. Mirror additions, removals and
  version changes in `requirements.txt`.
- Catch only expected errors you can report meaningfully. Let exceptional
  I/O and environment failures such as `OSError` propagate.

## Testing

### General requirements

- Request host execution outside the Codex sandbox up front for pytest,
  `./install.sh --check` and end-to-end targets. Source `.venv/test-env`
  in each shell before testing. See [test setup](test/setup.md).
- Use pytest. Add tests for new behavior and failure paths. For bug fixes,
  run the regression tests against the old code to reproduce the failure.
- Run affected tests. Run the full suite with `python -m pytest -q` for
  broad or high-risk changes. See [Before committing](#before-committing)
  for the additional check on multi-file commits.
- Use `tmp_path` for temporary or malformed inputs. Keep them out of the
  repository. Mark individual pending tests instead of skipping modules.
- After editing Slang sources, rebuild the
  [packaged Vulkan shaders](gpu/vulkan/README.md#rebuild-and-test).
- Report **all test failures and setup errors**, including pre-existing
  failures and those that pass on retry. Identify affected tests, known
  causes and rerun outcomes.

### Rewriting safety

- Follow the [ISA coverage requirements](isa/README.md#test-combinations-of-safety-assumptions)
  for every change to rewriting safety.
- Mutation-test each new or changed safety check. Disable one check at a
  time in an isolated copy. Verify that a regression test fails for the
  expected reason, restore the check and verify that the test passes.
  Report which test caught each mutation and any assumptions the tests
  could not verify independently.

### Parser and metadata changes

- Inspect which optional records each consumer receives from pinned exports.
  Supply populated fixtures in the export format for absent or empty
  sections. Cover absent and incomplete records when behavior differs.
- Assert the extracted data and the configuration passed to the next stage,
  including ISA and ABI where applicable. Pin parser tests to exact metadata.
- Exercise metadata that governs safe rewriting through the CLI. Test a
  permitted boundary and a nearby rejected value. On rejection, check the
  diagnostic and verify that any existing binary and receipt are unchanged.
- If `test/sample.c` changes, rebuild it and regenerate the Ghidra and
  equivalent YAML fixtures, including the RV64 Ghidra metadata. See the
  [sample instructions](test/setup.md#sample-binary-and-exports).

### Compactness

For optimization changes, run the applicable
[end-to-end targets](test/e2e/README.md#targets-by-architecture) and
[outlining audit](test/e2e/outline_audit.md). Raise the
[compactness minimum](test/e2e/README.md#compactness-minima) for every
verified increase. Repeat the affected target with `RAISE_MINIMA=1` and
review the changes to `test/e2e/compactness.json`.

## Independent review

At the end of every feature implementation and every change affecting
rewriting correctness or safety, request an independent review from a new
subagent with clean context (`fork_turns="none"`). Give the reviewer the
original requirements and complete change set. Evaluate the findings, fix
confirmed issues and rerun affected tests before reporting completion.

## Documentation

- Update the relevant technical guide or [support matrix](SUPPORT.md) when
  a capability, restriction, test target or stub changes. Keep this file
  focused on contributor instructions.
- Keep the main `README.md` high-level. Put setup notes in `test/setup.md`,
  `test/Makefile` or the relevant module guide. Omit incidental build logs.
- Update `plan.txt` only for intentional design changes. Update `ir.py`
  and `ir.md` together when the IR or ISA contract changes.
- Claim an oracle, cross-check or coverage number only when a test exercises it.

## Before committing

Review the staged diff. Include required fixtures, tests and `conftest.py`
files. Remove machine-specific paths, usernames and timestamps from
generated fixtures. For multi-file commits, run the full pytest suite
against a clean checkout of the index so untracked files and unstaged
edits cannot mask missing changes.

## Definition of done

- [ ] Rewriting semantics, layout and encoding constraints preserved.
- [ ] Relevant success and failure paths tested. Regressions reproduced on old code.
- [ ] Changed safety checks mutation-tested and results reported.
- [ ] Applicable compactness minima updated.
- [ ] Required independent review completed, confirmed issues fixed and affected tests rerun.
- [ ] Relevant technical and contract documentation updated.
- [ ] All failures, setup errors and verification limitations reported.
- [ ] Before committing, staged changes verified and generated fixtures sanitized.
