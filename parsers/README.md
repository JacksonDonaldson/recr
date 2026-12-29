# Parser conventions

[Parser selection](../input_parser.py) dispatches to readers for
[YAML](yaml.py) and [Ghidra XML](ghidra_xml.py). Saved programs use the
[project index](ghidra_project.py), [GBF reader](gbf.py) and
[database decoder](ghidra_db.py).

Return a [`ParseResult`](base.py) with the selected ISA, functions,
warnings and any protected ranges. Parsers must never print or modify
the binary. Raise `ParseError` for invalid input. An `is_supported` probe
must return `False` on invalid input.

## Ghidra XML

- Ghidra exports virtual addresses. Set `Function.file_offset` to
  `UNKNOWN_FILE_OFFSET` and let `Binary` resolve it from the image.
- Filter external entries before inspecting switch label bodies or
  identifying Thumb aliases. In the default address space, skip entries
  inside artificial memory ranges. Preserve entries outside those ranges
  even when named `<EXTERNAL>::...`, since real PLT stubs can use that
  prefix. Use the prefix to skip entries only when the export supplies
  no artificial ranges.
- Convert inclusive XML `ADDRESS_RANGE` bounds to half-open byte ranges.
  Preserve the bodies of generated switch labels as protected ranges.

## Function ranges

An entry may start **any** body range. If it starts none, skip the function
and preserve all fragments. Both tools enable `-Wghidra-entry-point-mismatch`
by default. With saved programs, declared raw free space must also avoid
these fragments.

Sum the lengths of the individual ranges for a split function. Once the
image mappings and addresses are available, [rejoin ranges](alignment.py)
separated only by verified alignment NOPs. Keep any remaining split
function out of compaction and retain its original ranges in hook metadata.
Protect its fragments individually so unrelated gaps remain available.
[Forced split hooks](../recompiler/README.md#entry-checks) can require
additional gap protection.

Preserve functions in Ghidra overlays and every function with any fragment
intersecting a RAM overlay. This applies to XML, GBF snapshots and saved
projects. Recr rejects imports and hooks for these functions, including
`@@`. Enable `-Wghidra-overlay` to report skipped functions.

## Fixtures

Pin parser assertions to exact fixture metadata. For optional records, check
both parsing and the configuration that reaches the next stage. Follow the
[metadata test requirements](../AGENTS.md#parser-and-metadata-changes) and
use the [sample fixtures](../test/setup.md#sample-binary-and-exports).
