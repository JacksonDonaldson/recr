# Ghidra function boundaries and references

1. [x] **Reclassify references after joining alignment gaps.** Use the
   final function ranges to identify local jumps before compaction and
   replacement. For whole-body replacement, allow direct and computed
   jumps when every incoming reference to the target is a proven jump
   from the same body. Keep local targets for entry-window checks.
   Cover both the internal switch jumps in `wc` and an outside reference
   to the same target.
2. [ ] **Honor Ghidra's no-return flag at function ends.** Accept a final
   call as a terminator when its target resolves to a function marked
   `noreturn` in Ghidra. Cover `write_counts` ending in a call through
   the `__stack_chk_fail` import stub. Keep the fallthrough check for
   returning or unresolved calls.
3. [ ] **Explain why a join or replacement failed.** For split functions,
   report the first failing gap or final instruction and the reason,
   such as live switch code in a gap in `main`. For a blocking reference,
   report its source, destination, kind and owning functions when known.
