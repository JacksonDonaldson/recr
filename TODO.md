# Saved Ghidra programs (GBF only)

1. [ ] **Combine cross-references.** Extract cross-references from the GBF
   and merge them with those recr discovers independently.
2. [ ] **Warn on known parameter storage mismatches.** When hooking a
   function, warn if Ghidra's recorded parameter registers or stack
   locations are known to differ from those the selected compiler uses
   for the target ABI.
3. [ ] **Resolve hooks to the underlying function.** Use Ghidra's explicit
   thunk relationships to disambiguate hook targets. Follow thunk chains
   to the underlying function and hook that function directly.
