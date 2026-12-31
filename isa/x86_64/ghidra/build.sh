#!/usr/bin/env bash
# Rebuild the production x86 tables from Ghidra 12.2. See other_peoples_bugs.md.
set -eu
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
cp "$GHIDRA_HOME"/Ghidra/Processors/x86/data/languages/{*.sinc,x86*.slaspec} "$dir"
cp ia32.slaspec intel64.slaspec hints.sinc sae.sinc amx.sinc enclaves.sinc xeon_phi.sinc "$dir"

# SDM vol. 2D Table A-6. INC only occupies /0 in groups 4 and 5.
sed -i -E '/^:INC\^lockx /s/; (m[0-9]+) \.\.\./; \1 \& reg_opcode=0 .../' "$dir/lockable.sinc"

# The generic 0F 18–1F NOP rule hides MPX and prefetch constructors.
# VERR and VERW must read the selector before updating ZF.
sed -i -e '/^:NOP .*high5=3;/s/high5=3/(byte=0x19 | byte=0x1c | byte=0x1d | byte=0x1e | byte=0x1f)/' \
       -e '/^:VERR /s/verr()/verr(rm16)/' -e '/^:VERW /s/verw()/verw(rm16)/' "$dir/ia.sinc"
# Only BND0 through BND3 exist. In BNDMOV register forms both
# ModRM fields select bounds registers. Other r/m fields may name GPRs.
# Keep memory constructors out of the register NOP decision paths.
# Only the unprefixed opcodes select BNDLDX and BNDSTX.
sed -i -E -e '/^:BND/s/([;(&] *)bnd1 /\1(reg_opcode_hb=0 \& bnd1) /' \
          -e '/^:BND.*Mem/s/reg_opcode_hb=0/mod!=3 \& reg_opcode_hb=0/' \
          -e '/^:BND(LDX|STX)/s/vexMode=0/vexMode=0 \& $(PRE_NO)/' \
          -e '/^:BNDMOV/s/\& bnd2 \{/\& r_m<4 \& bnd2 {/' "$dir/mpx.sinc"
python3 operands.py "$dir"
for spec in ia32 intel64; do
    "$GHIDRA_HOME/support/sleigh" "$dir/$spec.slaspec"
    cp "$dir/$spec.sla" .
done
