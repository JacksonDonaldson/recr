.section .recr_space,"awx",@progbits
.skip 16

.macro spare name
.globl \name
.type \name,@function
\name:
# Ghidra treats long NOP runs as padding and truncates the function.
xor %eax,%eax
.rept 47
add $1,%eax
.endr
ret
.size \name,.-\name
.skip 8
.endm

spare recr_spare_a
spare recr_spare_b
spare recr_spare_c
spare recr_spare_d
spare recr_spare_e
spare recr_spare_f

.section .note.GNU-stack,"",@progbits
