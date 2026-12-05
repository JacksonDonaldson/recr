# CUDA outlining investigation

The strongest measured candidate for additional CUDA work on x86-64 is the red-zone safety check. At each proposed outline site, the inserted call pushes a return address. The outliner follows the reordered instructions and their control-flow successors to determine whether the program could read the overwritten stack slot. Many sites can be checked independently before the CPU selects non-overlapping matches.

## Measurements

Two instrumented runs used the cached x86-64 pcre2 binaries and matching Ghidra XML on an NVIDIA GeForce RTX 3060. The first timed outliner stages with Python wall-clock wrappers. The second timed the stack-analysis methods. Each fixture ran once per instrumentation setup. Times are inclusive and rows from different runs should not be added.

| Stage | pcre2test | pcre2grep |
| --- | ---: | ---: |
| Whole outliner, first run | 4.09 s | 2.40 s |
| Build instruction index | 1.35 s | 0.95 s |
| Select plans | 2.04 s | 1.08 s |
| Check candidate safety in `can_outline_region` | 1.40 s / 3,890 calls | 0.83 s / 1,722 calls |
| Group CUDA intersections in `_cuda_match_groups`, including transfers and Python grouping | 0.16 s | 0.08 s |
| Check individual red-zone sites in `_outline_site_is_safe`, second run | 1.19 s / 995 calls | 0.73 s / 584 calls |
| Walk successors in `_region_stays_clear`, within the preceding row | 1.02 s / 715 calls | 0.63 s / 413 calls |

The current CUDA path compares instruction-encoding sets for dense indexes and computes dependency masks for frequently revisited blocks. See `_find_indexed_matches` and `_prepare_window_conflicts` in `optimizers/outliner.py` and the corresponding kernels in `gpu/kernels.cu`. Each intersection batch uploads the signature table again. Keeping it resident could reduce overhead, but even eliminating the entire measured grouping call would save only about 4% of outlining time on these fixtures.

## Suggested experiment

1. Start at `_region_stays_clear` in `isa/x86_64/isa.py`. Pack the per-instruction stack effects, memory accesses and CFG successors once per function. Time preparation separately and use the same summaries for a CPU baseline. Repeated interpretation of instructions contributes to the current walk time.
2. Batch independent site checks on the GPU. Include the reordered suffix, entry stack state and proposed return-address slot for each site. Preserve the current all-paths rules for reads, covering writes, calls, aliases and loops. Send unsupported states or exhausted traversal capacity to the existing CPU checker. Bound speculative work because greedy selection can discard later matches.
3. Compare site decisions against the existing checker, including the red-zone assembly fixtures. Preserve match order and the ISA relocation checks. Time the complete outlining pass with cache-warm repetitions and verify byte-identical rewritten images and receipts on both pcre2 inputs. Measure RISC-V separately because it uses link-register liveness in place of the x86 stack-slot check.

This investigation profiled the existing code. A CUDA implementation and its actual speedup remain unmeasured.
