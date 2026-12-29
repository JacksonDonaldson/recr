# ARM profile validation

Run `make -C test e2e-recr-arm` for the five profiles. The target runs
[the decoder tests](../isa/test_arm_profiles.py), [the CLI and execution
tests](../test_recr_arm.py) and [the outlining audit](outline_audit.md).
The ELF and raw variants of `test_arm_hook_and_pointers` failed on the
pre-extension code for all five profiles and passed with the new backends.

## Mutation checks

The right column lists changes made **one at a time** in an isolated
copy. Each change made the named test fail. The profile checks preceded
the addition of simultaneous ARM and Thumb hooks.

| Regression test | Individual mutations |
| --- | --- |
| `test_arm_branch_limits` | Ignore branch reach, ignore word alignment, allow moving an original BL |
| `test_a32_rotated_constants_and_conditional_link` | Ignore predication on LR writes, omit rotated MOV/MVN references |
| `test_arm_illegal_or_exception_return` | Accept flag-setting PC writes, accept BLX PC |
| `test_arm_unknown_jump_is_not_return` | Classify all MOVs to PC as returns |
| `test_arm_pc_data` | Skip split-immediate literal references |
| `test_vldr_literal_limits` | Bypass scaled offset validation |
| `test_arm_range_and_mapping_edges` | Drop BLX immediate reference recovery including the H bit |
| `test_fp_register_bank` | Allow D16 on M-profile |
| `test_m7_double_and_m33_stack_limit` | Allow double-precision arithmetic on M4 and M33 |
| `test_m33_security_transitions_excluded` | Remove the v8-M security feature exclusion |
| `test_acquire_release_requires_m33_and_stays_fixed` | Drop acquire/release system effects |
| `test_original_must_not_read_overwritten_entry` | Ignore the subtraction flag, skip the literal overlap check |
| `test_thumb_blx_calls_arm_and_stays_fixed` | Skip Thumb BLX references |
| `test_reject_abi_mismatch_preserves_outputs` | Ignore a soft-float ELF flag with VFP arguments, skip compiled ABI equality |
| `test_disallow_extension_state_upgrade` | Allow NEON, accept a double-precision extension on a single-precision core, skip object instruction-state validation |
| `test_mixed_arm_blx_into_thumb_entry` | Skip A32 references to the inside of a Thumb patch |
| `test_raw_state_must_be_explicit` | Infer raw instruction state from a generic ARM language |
| `test_raw_arm_options_and_alignment` | Accept numeric single_only, accept numeric dsp, skip A32 entry alignment |
| `test_arm_mapping_required` | Accept absent markers, ignore the function state bit, ignore the end of a code span |

For the object state and three mapping mutations, later checks still
rejected these fixtures. The tests detected the change in diagnostic and
rejection stage.

## A32 immediate addresses

The four [execution cases](../test_recr_arm.py) for
[finding 7](../../ISA_AUDIT.md#7-a32-address-construction) returned 27
before compaction and hit SIGILL with the old scanner. QEMU now returns
27 for both BLX and BX into ARM and Thumb code. Each test checks the
whole output and receipt against removal of only the unused neighbor.

The following mutations were applied separately. The
[scanner tests](../isa/test_arm_profiles.py) also exercise paths that
the execution cases do not take.

| Regression test | Individual mutations detected |
| --- | --- |
| `test_codezip_preserves_a32_mov_movt_target` | Omit low halves from immediate MOV and MVN |
| `test_a32_movt_low_half` | Drop complete constants, use all 32 bits for the low lookup, ignore the high half, keep the Thumb bit, or discard candidates on a decode failure, an unsupported operation or exhaustion of the search budget |
| `test_a32_movt_across_mappings` | Search for MOVT only within the queried mapping |
| `test_a32_movt_in_another_mapping_tracks_image_changes` | Ignore the image identity or revision, or drop the top four immediate bits in the MOVT index |
| `test_a32_movt_reused_low_half` | Drop a reached MOVT, ignore its destination, skip either branch path, follow a possible copy as if it could not escape, treat predicated or register operations as definite overwrites, ignore the input or output register, or disable overwrite analysis |

The scanner tests check conservative results for unknown operations and
register shifts. They do not independently verify every decoder register
effect or establish that an unresolved path takes a particular branch.

## Mixed-state checks

All eight `test_both_hook_states` cases and the combined outlining case
failed against the previous single-state implementation. Both hook orders
now run under QEMU for ELF, stripped ELF with XML, raw with YAML, and raw
with XML. The tests also replay the fixed-size patch streams.

The following 27 mutations each failed the named test. The restored
mixed-state test run passed, including the saved program context case in
[test_ghidra_db.py](../test_ghidra_db.py).

| Regression test | Individual mutations |
| --- | --- |
| `test_mixed_metadata_rejection` | Ignore overlapping states, ignore conflicts with ELF, ignore the extent end, default a missing XML length, accept an unknown state, accept a Thumb-tagged ARM entry, ignore a conflicting ISA override |
| `test_saved_arm_tmode` | Ignore the context mask, accept a truncated register value |
| `test_interworking_call_fixup` | Drop the A32 H bit, use the unaligned Thumb PC, retain the Thumb BL opcode |
| `test_mixed_arm_blx_into_thumb_entry` | Omit the other state's scan of the hook window |
| `test_mixed_outline_groups_and_references` | Separate the function maps, remove the state filter before matching, omit the A32 scan, require YAML to match the ELF entry state |
| `test_both_hook_states` | Omit the per-hook compiler attribute |
| `test_interworking_hook_calls_other_state` | Tag every function import using the default state |
| `test_mixed_alternate_halfword` | Drop potential entries at the second halfword of wide instructions |
| `test_mixed_movt_bypass` | Ignore A32 transfers and address constructions when proving a Thumb MOVT input |
| `test_mixed_literal_in_another_hook` | Ignore an original that reads another hook's patched bytes |
| `test_mixed_extension_requires_separate_code_sections` | Allow ARM and Thumb code in one extension section |
| `test_reject_unsafe_exchange` | Ignore ARM alignment, ignore Thumb alignment, convert an ARM jump into a call, convert a Thumb jump into a call |

The unrecognized YAML state and odd Thumb target mutations changed the
diagnostic because a later check still rejected each input. The outlining
test checks candidate states before matching as well as observing output
bytes. In this fixture the encodings alone also separate the groups.
The saved program test supplies register rows in the database format.
It does not use a captured mixed-state project.

## Explicit A32 BLX calls

Five cases reproduced the `R_ARM_CALL` validation failure in
[finding #140](../../BUGS2.md#140--11e8167--an-explicit-arm-blx-to-a-thumb-import-is-rejected).
They cover a raw hook, an ARM target, both Thumb alignments and an odd
Thumb address. The interworking test compares recr with GNU ld for both
values of the input H bit at each Thumb alignment.
The raw hook runs under QEMU. At both limits of BLX reach, the CLI test
compares the call with GNU assembler output and verifies that going one
halfword farther preserves the previous binary and receipt.

| Regression test | Individual mutations detected |
| --- | --- |
| `test_raw_arm_blx_to_thumb_import` | Omit BLX normalization during validation, skip branch range checks |
| `test_arm_fixups_against_gnu_ld` | Omit BLX normalization during placement for an ARM destination |
| `test_interworking_call_fixup` | Omit normalization during placement for Thumb, accept only H=0 or only H=1, include H in the REL addend, omit H in the output |
| `test_invalid_arm_blx_relocation` | Treat every call opcode as BLX, allow BLX under `R_ARM_JUMP24`, skip word alignment |
| `test_reject_unsafe_exchange` | Skip Thumb destination alignment, changing the diagnostic when the ARM encoder rejects the odd address |

Removing only the `R_ARM_CALL` restriction in the normalization helper
had no observable effect. The separate opcode check still rejects the
resulting BL under `R_ARM_JUMP24`.

## Execution and coverage limits

GNU ld supplies the expected bytes for the A32 and BLX relocation comparisons.
QEMU user mode checks hooks, floating-point calls, interworking and
rewritten images. Unicorn runs the DSP hook on M4, M7 and M33 CPU models.
These tests assume the declared raw profile, FPU and calling convention
match the device. They cannot independently determine the hardware
configuration of a raw image. They do not exercise physical boards or
TrustZone transitions. GPU parity depends on the selected test backend.
