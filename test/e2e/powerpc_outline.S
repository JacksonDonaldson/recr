.global _start
.type _start,@function
_start:
    addi 1,1,-128
    lis 12,routes@ha
    addi 12,12,routes@l
    mtctr 12
    bctrl
    li 0,1
    li 3,0
    sc
    b .
.size _start,.-_start

.global add_bias
.type add_bias,@function
add_bias:
    li 0,0
    add 3,3,4
    blr
.size add_bias,.-add_bias

.macro cost name, bias, indirect=0
.global \name
.type \name,@function
\name:
    mflr 0
#ifdef __powerpc64__
    stdu 1,-32(1)
    std 0,48(1)
#else
    stwu 1,-32(1)
    stw 0,36(1)
#endif
    li 4,\bias
    .if \indirect
    lis 12,add_bias@ha
    addi 12,12,add_bias@l
    mtctr 12
    bctrl
    .else
    bl add_bias
    .endif
    xori 3,3,109
    mulli 3,3,37
    addi 3,3,19
    xori 3,3,227
    mulli 3,3,13
    addi 3,3,89
    xori 3,3,543
#ifdef __powerpc64__
    ld 0,48(1)
#else
    lwz 0,36(1)
#endif
    addi 1,1,32
    mtlr 0
    blr
.size \name,.-\name
.endm
cost cost_a,3
cost cost_b,7
cost cost_c,13,1

.global spare
.type spare,@function
spare:
    .rept 64
    nop
    .endr
    blr
.size spare,.-spare
