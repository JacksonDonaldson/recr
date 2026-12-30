# x86-64 test fixtures

- `opcodes.s` — 50+ instruction matrix used by the SLEIGH decoder tests.
- `intel_64bit_forms.txt` — the 3,377 distinct operand labels marked valid in 64-bit mode in
  the Intel instruction tables, as published in
  [x86-csv](https://github.com/GregoryComer/x86-csv), a machine-readable copy
  of the Intel 64 and IA-32 Architectures Software Developer's Manual
  instruction tables.
- `intel_cases.py` — converts the Intel forms to NASM syntax and builds
  `build/intel_cases.json` with bytes assembled at the original and relocated
  origins.
- `stack_cases.py` — builds `build/stack_cases.json` from the 294 original
  examples with an explicit RBX memory base and the two near indirect
  CALL and JMP memory alternatives. NASM assembles ten variants for each
  of 216 ordinary forms and seven for each of 80 VSIB forms, giving
  2,720 cases. An existing vector index leaves no room for an
  additional general-purpose index. Each case has RSP, ESP or RBP as a
  base. NASM also assembles the pointer-size adjustment for RSP and ESP.
  RBP variants are unchanged because the outlining call preserves RBP.
  The stack decisions use the Intel SDM vol. 2A ModR/M and EVEX rules and
  the outlining restrictions in [ir.md](../../../ir.md).
  The Group 5 tests check near and far selector bits and all three
  far-pointer sizes. NASM rejects the 16-bit offset spelling in long
  mode, so the fixture emits the SDM operand-size prefix explicitly.

The [manual tests](../../../test/isa/test_intel_manual.py) derive reads,
writes, control flow and relocation from the Intel SDM vol. 2, the NASM
operands, and the ABI and alias conventions in [ir.md](../../../ir.md).
The [two-mode inventory](../../../test/isa/manual/README.md) also exercises
alternative ModR/M encodings and EVEX decorators.

Build everything with:

```sh
make -C isa/x86_64/test
```
