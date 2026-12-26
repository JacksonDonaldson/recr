# Build the regular matcher in ARM state and the DFA matcher in Thumb.
set_source_files_properties(src/pcre2_match.c PROPERTIES COMPILE_OPTIONS "-marm")
