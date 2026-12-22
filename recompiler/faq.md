# recr FAQ

## How do I add a feature and keep the existing behavior?

Find the smallest function that handles the behavior you want to change.
For a new command-line option, look for the option parser and the function
that computes the result. Keep the existing file handling and formatting
where possible.

In a C source file named hooks.re.c, prefix the function name with @ and
match the exported prototype. Call the ordinary name to run the original
through a trampoline. For example, if the program exports min_int and you
want to change only the result for equal arguments, use this hook.

```c
int @min_int(int a, int b)
{
    if (a == b)
        return 0;
    return min_int(a, b);
}
```

Replacing main makes your extension responsible for every path it handles,
including old options, errors, and exit codes.

## Can my replacement use the original function's space?

Yes. If the compiled extension never references the original, recr skips
its trampoline and automatically checks whether it can reuse the body.
Calling the original or taking its address keeps it available. Calls from
the existing program to the function entry still reach your hook.

Leave compaction enabled and keep the full function extent. Recr keeps any
landing pad and the entry jump. It can place code or data in the remaining
bytes when permissions allow. No manual freed range is needed.

Recr checks the binary for alignment NOPs between Ghidra ranges. When
it can verify every gap and decode the whole function, you can use @
and reclaim the padding along with the body. Recr preserves functions
that remain split, import stubs, and overlapping or loader-protected
ranges. The --codezipless option disables automatic reclamation.

Confirmed references into the reclaimed bytes stop the build, even with
@@. Examples include a branch from a known instruction in another
function, a Ghidra memory reference, and a loader relocation target.

An apparent pointer, an instruction match at an unverified boundary,
or a label alone can be a false positive. Recr warns by default and
reclaims the full space after the jump. Use -v to review every match.
If a real outside reference still needs those bytes, the patched program
can break. Use -Werror=replacement-reference to stop on these warnings
or -Wno-replacement-reference to silence them.

## What inputs do I need?

For an ELF or PE file, analyze that exact build in Ghidra. Check the names
and types of the functions you use, commit their prototypes, and export
Ghidra XML. Use only the actual XML exported by Ghidra. Never write or
modify Ghidra XML by hand or synthesize it with a script. Correct names,
types and function boundaries in Ghidra and export again.
Use a compiler for the target architecture.

```sh
recr ./program functions.xml hooks.re.c -o ./patched -r receipt.yaml
```

Use --cc to choose the compiler. Pass extra compiler flags after --.
Use separate paths for the original, the patched copy, and the receipt.

Pass a PIE or shared object directly as ELF input so recr selects the
target's position-independent code model and checks load-time relocations.
For x86-64 and AArch64 this includes -fPIE. A raw manifest assumes fixed
addresses. If -Wraw-pie reports a fixup, the program may crash when loaded
at another address. Prefer ELF input. Use -Werror=raw-pie to stop the build.

For a raw image, describe the binary, ISA, memory regions, entry points,
and functions in YAML. Supply declarations in the manifest or provide
a matching Ghidra XML export.

```sh
recr firmware.yaml hooks.re.c -o patched.bin
recr firmware.yaml functions.xml hooks.re.c -o patched.bin
```

## Can I skip compaction?

Normal builds look for space automatically. For raw images with known
unused space, --codezipless uses only the manifest's freed ranges.
Each must fit in a file-backed region with compatible permissions.
Only declare space you have verified is unused. A function that seems
unreachable from main may still run during startup or through a callback.

## Why was my hook rejected?

Check the exported name, prototype, and function extent against the input.
A hook needs room for an entry jump. Calling the original also requires
that recr can relocate the displaced instructions. If the entry is too
short, look for another function that handles the same operation.
The @@ syntax overrides specific checks and can change program behavior
if other code depends on the overwritten bytes.

## How do I check the result?

The last line on stderr after a successful build reports available and
used bytes by permission. Inspect the receipt for modified ranges.
Compare stdout, stderr, and exit status between the original and patched
program on existing inputs. Test the new behavior separately, including
empty input and error cases. A successful build does not verify behavior.
