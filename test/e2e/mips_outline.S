.set noreorder
.option pic0
.text
.globl __start
.type __start,@function
__start:
#ifdef __mips64
    daddiu $sp,$sp,-32
#else
    addiu $sp,$sp,-32
#endif
    jal routes
    nop
    li $4,0
#ifdef __mips64
    li $2,5058
#else
    li $2,4001
#endif
    syscall
    b .
    nop
.size __start,.-__start

.macro cost name,bias
.globl \name
.type \name,@function
\name:
    move $8,$ra
    addiu $2,$4,\bias
    xori $2,$2,109
    addiu $2,$2,37
    xori $2,$2,19
    addiu $2,$2,227
    xori $2,$2,13
    addiu $2,$2,89
    xori $2,$2,543
    move $ra,$8
    jr $ra
    nop
.size \name,.-\name
.endm
cost cost_a,3
cost cost_b,7
cost cost_c,13

.p2align 12
.globl spare
.type spare,@function
spare:
    .rept 128
    nop
    .endr
    jr $ra
    nop
.size spare,.-spare
