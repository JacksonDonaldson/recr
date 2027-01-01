"""Measure CPU outline selection and verify the emitted images under QEMU."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile

from binary.binary import Binary
from codezip import _protected_interiors
from ir import Address, FreeSpace, Function, Instruction, InstructionType
from isa import ArmISA, ISA, RISCV32ISA, RISCV64ISA
from optimizers import outliner
from test.e2e.compactness import add_raise_minima, check_compactness
from test.e2e.outline_corpus import LEVELS, SPACE, TARGETS, families, run_original, target_for
from uplifter import Uplifter


BUILD = Path(__file__).resolve().parents[1] / "build" / "outline-audit"


def required_families(name: str) -> set[str]:
    """Minimum successful extractions, independent of the backend's current decisions."""
    if name in ("x86", "x86_64"):
        return {"branch", "loop", "recursive", "bare", "varied", "small", "large",
                "direct", "indirect", "returns", "stack", "before", "between", "context"}
    framed = {"small", "large", "register", "branch", "returns", "loop"}
    if name.startswith("riscv"):
        saved = framed | {"recursive", "stack", "varied", "direct", "indirect", "context", "before", "between"}
        return saved | {"bare"} | {"restore_" + family for family in saved}
    return framed | {"direct", "indirect", "before", "between", "recursive", "context", "stack"}


def _compiler_opportunities(functions: list[Function], isa: ISA) -> int:
    """Count functions with a profitable, identical contiguous run before layout."""
    runs: dict[tuple[bytes, int], dict[int, int]] = defaultdict(dict)
    tails: dict[tuple[bytes, bytes | Address, int], dict[int, tuple[int, Instruction | None]]] = defaultdict(dict)
    call_length = isa.call_instruction_length()
    for fn in functions:
        for block in fn.basic_blocks:
            items = block.instructions
            bounds = isa.outline_tail(block)
            if bounds is not None and not block.tail_referenced and isa.tail_context(fn):
                end = items[-1]
                exit_key = end.flows_to[0] if end.type is InstructionType.BRANCH else end.original_data
                for start in range(bounds[0], bounds[1] + 1):
                    data = b"".join(i.original_data for i in items[start:-1])
                    jump = isa.short_tail_branch(items[start:]) if len(data) + end.length <= call_length else None
                    tails[data, exit_key, end.length][items[start].address] = fn.start_address, jump
            for start in range(len(items)):
                data = b""
                for i in range(start, len(items)):
                    if not isa.is_call_outlinable(items[i]):
                        break
                    data += items[i].original_data
                    if len(data) <= call_length:
                        continue
                    if isinstance(isa, (RISCV32ISA, RISCV64ISA)):
                        mask = isa.outline_link_mask(fn, block, items, start, i - start + 1)
                    else:
                        mask = int(isa.can_outline_region(fn, block, items, start, i - start + 1))
                    if not mask:
                        continue
                    pc = items[start].address
                    try:
                        jump = isa.make_outline_skip(fn, pc + call_length, pc + len(data))
                    except ValueError:
                        continue
                    saved = len(data) - call_length - (jump.length if jump else 0)
                    while mask:
                        bit = mask & -mask
                        sites = runs[data, bit]
                        if saved > sites.get(fn.start_address, 0):
                            sites[fn.start_address] = saved
                        mask ^= bit
    candidates = set()
    for (data, _, width), sites in tails.items():
        size = len(data) + width
        if len(sites) < 2:
            continue
        for pc, (owner, jump) in sites.items():
            if size > call_length:
                candidates.add(owner)
                continue
            if jump is None or jump.length >= size:
                continue
            for target in sites.keys() - {pc}:
                try:
                    isa.set_instruction_target(replace(jump, address=pc), Address.absolute(target))
                except ValueError:
                    continue
                candidates.update((owner, sites[target][0]))
    for (data, _), sites in runs.items():
        if sum(sites.values()) > len(data) + isa.ret_instruction_length():
            candidates.update(sites)
    return len(candidates)


def _windows(isa: ISA, functions: list[Function], symbols: dict[str, int]) -> tuple[dict[int, set[int]], Counter]:
    """Check each marked window independently of match discovery."""
    windows = {}
    results = Counter()
    for fn in functions:
        start = symbols[fn.name + "_begin"]
        end = symbols[fn.name + "_end"]
        block, = [b for b in fn.basic_blocks if any(i.address == start for i in b.instructions)]
        selected = [i for i in block.instructions if start <= i.address < end]
        assert sum(i.length for i in selected) == end - start
        windows[fn.start_address] = {i.address for i in selected}
        offset = block.instructions.index(selected[0])
        bounds = isa.outline_tail(block)
        if fn.name.startswith("live_return_"):
            assert not isa.can_outline_region(fn, block, block.instructions, offset, len(selected))
        if not all(isa.is_outlinable(i) for i in selected):
            results["instruction"] += 1
        elif bounds is not None and bounds[0] <= offset and isa.tail_context(fn):
            results["accepted"] += 1
        elif not isa.can_outline_region(fn, block, block.instructions, offset, len(selected)):
            results["region"] += 1
        else:
            results["accepted"] += 1
    return windows, results


def audit_family(
    uplifter: Uplifter, family: str, symbols: dict[str, int], spare: int, local_entries: dict[int, int],
    helper: Function | None = None,
) -> dict:
    isa, image = uplifter.isa, uplifter.binary
    functions = list(uplifter.function_map.values())
    protected = _protected_interiors(uplifter, local_entries)
    eligible = [fn for fn in outliner._eligible_functions(uplifter, isa) if fn.start_address not in protected]
    if helper is not None:
        # Supply the actual call target without counting it as a marked site.
        uplifter.function_map[Address.absolute(helper.start_address)] = helper
    known = eligible if helper is None else [*eligible, helper]
    with isa.outline_context(known, callers=uplifter.function_map.values()):
        windows, safety = _windows(isa, functions, symbols) if family not in LEVELS else ({}, Counter())
        compiler_candidates = _compiler_opportunities(eligible, isa) if family in LEVELS else None
    fixed = [
        i for fn in functions for b in fn.basic_blocks for i in b.instructions
        if i.context_dependent
        or isa.name in ("armv7a", "x86", "x86_64", "riscv32", "riscv64")
        and i.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT)
        or (isinstance(isa, ArmISA) or isa.name == "aarch64") and (
            i.type is InstructionType.PC_RELATIVE
            or i.type is InstructionType.CALL and i.flows_to[0].value == fn.start_address
        )
    ]
    space = [FreeSpace(Address.absolute(spare), SPACE)]
    baseline = {fn.start_address: image.read(fn.start_address, fn.length) for fn in functions}
    exits = {b.instructions[-1].address: b.instructions[-1] for fn in functions for b in fn.basic_blocks}
    result = outliner.extract_instruction_regions(image, uplifter, isa, protected_entries=frozenset(protected))
    assert result is not None
    planned = len(result.layouts)
    if result.plans:
        result = outliner.relink_in_instructions(image, uplifter, isa, result, space)
        if result.selected_matches:
            space = result.free_space
    matched = {b.containing_function.start_address for m in result.matches for b in m.blocks}
    rewrites = result.function_rewrites()
    live = family.startswith("live_") or (
        family == "bare" and (isinstance(isa, ArmISA) or isa.name.startswith(("aarch64", "ppc", "mips")))
    )
    targets = {}
    for plan in result.plans:
        if plan.retained is None:
            continue
        block = plan.retained
        addr = block.containing_function.start_address
        items = block.instructions
        if addr in windows and windows[addr] <= {i.address for i in items}:
            targets[addr] = Address.absolute(items[0].address)
    for layout in result.layouts.values():
        address = layout.function.start_address
        for replacement in layout.replacements:
            if address in windows and windows[address] <= set(replacement.removed_addresses):
                targets[address] = layout.old_to_new[replacement.replaced_first_address].outline_target.start_location
        if live:
            # A live slot or link forbids a call. A tail jump must instead
            # pass the exact original-byte and destination checks below.
            merged = set()
            for replacement in layout.replacements:
                if replacement.tail:
                    merged.update(replacement.removed_addresses)
                else:
                    assert windows[address].isdisjoint(replacement.removed_addresses), (isa.name, family)
            for old in windows[address] - merged:
                item = layout.old_to_new[old]
                offset = old - address
                assert image.read(item.address, item.length) == baseline[address][offset:offset + item.length]
        for block, index in layout.call_sites:
            call = block.instructions[index]
            flow = isa.decode_flows(image, call.address)
            if call.type is InstructionType.BRANCH:
                assert flow.type is InstructionType.BRANCH and flow.flows_to == (call.outline_target.start_location,)
                replacement, = [r for r in layout.replacements if r.call.outline_target is not None
                                and layout.old_to_new[r.replaced_first_address].address == call.address]
                offset = replacement.replaced_first_address - address
                assert isa.is_tail_jump(isa.disassemble(image, call.address))
                exit_item = exits[replacement.removed_addresses[-1]]
                length = sum(i.length for i in call.outline_target.instructions)
                if exit_item.type is InstructionType.BRANCH:
                    length -= exit_item.length
                    moved = isa.disassemble(image, flow.flows_to[0].value + length)
                    assert isa.is_tail_jump(moved) and moved.flows_to == exit_item.flows_to
                tail = baseline[address][offset:offset + length]
                assert image.read(flow.flows_to[0].value, length) == tail
                assert len(tail) == length
            elif isinstance(isa, (RISCV32ISA, RISCV64ISA)):
                data = int.from_bytes(image.read(call.address, 4), "little")
                rd = (data >> 7) & 31
                assert data & 127 == 0x6F and rd not in (0, 2, 3, 4)
                assert flow.flows_to[0] == call.outline_target.start_location
                assert call.flows_to == [flow.flows_to[0], Address.absolute(call.address + 4)]
                ret = call.outline_target.instructions[-1]
                assert int.from_bytes(image.read(ret.address, 4), "little") == (rd << 15 | 0x67)
                if family.startswith("restore_") and address in targets:
                    assert rd == 1
            else:
                assert flow.type is InstructionType.CALL
                assert flow.flows_to == (call.outline_target.start_location, Address.absolute(call.address + call.length))
    for start, data in baseline.items():
        if start in local_entries:
            assert image.read(start, 8) == data[:8]
        if not any(r.start == start for r in rewrites):
            assert image.read(start, len(data)) == data
    for item in fixed:
        assert image.read(item.address, item.length) == item.original_data
    for shared in result.extracted_instructions:
        end = shared.instructions[-1]
        if end.type is InstructionType.BRANCH:
            assert isa.is_tail_jump(end)
        elif not isinstance(isa, (RISCV32ISA, RISCV64ISA)):
            assert isa.is_tail_return(end)
        assert image.read(end.address, end.length) == end.original_data
    net = sum(slot.size for slot in space) - SPACE
    assert net == sum(end - start for r in rewrites for start, end in r.freed_ranges()) - sum(
        i.length for b in result.extracted_instructions for i in b.instructions
    )
    if family in required_families(isa.name):
        assert len(targets) == len(functions) and len(set(targets.values())) == 1 and net > 0, (isa.name, family)
    return dict(
        family=family, functions=len(functions), unsafe=live, eligible=len(eligible),
        local_entries=len(local_entries.keys() & baseline.keys()),
        protected_local_entries=len(local_entries.keys() & protected),
        interior_references=len(protected - local_entries.keys()),
        matched=len(matched), window_checks=dict(safety), compiler_candidates=compiler_candidates,
        planned=planned, rewritten=len(rewrites), full=len(targets),
        bodies=len(result.plans), retained=sum(plan.retained is not None for plan in result.plans), net_bytes=net,
    )


def audit(name: str) -> list[dict]:
    directory = BUILD / name
    directory.mkdir(parents=True, exist_ok=True)
    target = target_for(name)
    isa = TARGETS[name].isa
    original, runner, expected = run_original(directory, name, target)
    image = Binary(original)
    local_entries = image.ppc64_local_entries if isa.startswith("ppc64") and target.abi != "elfv1" else {}
    groups = [*families(target), *LEVELS]
    with original.open("rb") as stream:
        elf = ELFFile(stream)
        symbols = list(elf.get_section_by_name(".symtab").iter_symbols())
        addresses = {s.name: s["st_value"] & (~1 if target.triple == "thumb" else -1) for s in symbols}
        lengths = {s.name: s["st_size"] for s in symbols}
        if target.abi == "elfv1":
            opd = elf.get_section_by_name(".opd")
            descriptors = opd.data()
            order = "little" if elf.little_endian else "big"
            for family in groups:
                for i in range(3):
                    label = f"{family}_{i}"
                    offset = addresses[label] - opd["sh_addr"]
                    assert 0 <= offset <= len(descriptors) - 24 and offset % 8 == 0
                    start = int.from_bytes(descriptors[offset:offset + 8], order)
                    assert any(lo <= start < start + lengths[label] <= hi for lo, hi in image.executable_file_ranges())
                    addresses[label] = start

    uplifter = Uplifter(isa, image)
    helper = None
    if name.startswith("riscv"):
        helper = Function("noop", -1, addresses["noop"], lengths["noop"])
        uplifter.uplift_function(helper, require_terminator=True)
    functions = {}
    for family in groups:
        for i in range(3):
            label = f"{family}_{i}"
            start, length = addresses[label], lengths[label]
            # PPC64 symbol sizes can include LLVM's minimal traceback table.
            if name.startswith("ppc64") and image.read(start + length - 12, 12) == bytes(12):
                length -= 12
            fn = Function(label, -1, start, length)
            uplifter.uplift_function(fn, require_terminator=True)
            functions[label] = fn
    uplifter.build_xrefs()
    rows = []
    for index, family in enumerate(groups):
        # Isolate families so a match in one cannot suppress another.
        members = [functions[f"{family}_{i}"] for i in range(3)]
        uplifter.function_map = {Address.absolute(f.start_address): f for f in members}
        row = audit_family(uplifter, family, addresses, addresses["spare"] + SPACE * index, local_entries, helper)
        rows.append(row)
    output = directory / "rewritten"
    if target.abi == "elfv1":
        assert image.read(opd["sh_addr"], len(descriptors)) == descriptors
    output.write_bytes(image.image_bytes())
    output.chmod(0o755)
    assert output.stat().st_size == original.stat().st_size
    observed = subprocess.check_output([runner, output], timeout=15)
    assert observed == expected, name
    (directory / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*")
    add_raise_minima(parser)
    args = parser.parse_args(argv)
    targets = args.targets or list(TARGETS)
    for name in targets:
        if name not in TARGETS:
            parser.error(f"unknown target {name}")
    print("Target               Full windows   Live checked    Compiled rewrites   Net bytes")
    results = {}
    for name in targets:
        rows = audit(name)
        good = [r for r in rows if not r["unsafe"] and r["window_checks"]]
        full = sum(r["full"] for r in good)
        total = sum(r["functions"] for r in good)
        unsafe = sum(r["functions"] for r in rows if r["unsafe"])
        compiled = sum(r["rewritten"] for r in rows if r["family"] in LEVELS)
        net = sum(r["net_bytes"] for r in rows)
        print(f"{name:<20} {full:>3}/{total:<3} {unsafe:>13} {compiled:>19} {net:>14}", flush=True)
        results[f"{name}/outline"] = (BUILD / name / "original", net)
    check_compactness(results, raise_minima=args.raise_minima)


if __name__ == "__main__":
    main()
