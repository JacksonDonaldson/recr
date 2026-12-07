.text
.global _start
.type _start,%function
_start:
    mov x0,#5
    bl outline_a
    cmp x0,#19
    b.ne 1f
    mov x0,#41
    bl outline_b
    cmp x0,#75
    b.ne 1f
    mov x0,#93
    bl outline_c
    cmp x0,#227
    b.ne 1f
    mov x0,#0
    b 2f
1:  mov x0,#1
2:  mov x8,#93
    svc #0
    ret
.size _start,.-_start

.macro outline_site name, protected=0
    .global \name
    .type \name,%function
\name:
    .if \protected
        .cfi_startproc
    .endif
    stp x29,x30,[sp,#-16]!
    .if \protected
        .cfi_def_cfa_offset 16
        .cfi_offset x30,-8
    .endif
    add x0,x0,#3
    eor x0,x0,#15
    lsl x0,x0,#2
    sub x0,x0,#7
    add x0,x0,#13
    lsr x0,x0,#1
    eor x0,x0,#3
    add x0,x0,#1
    ldp x29,x30,[sp],#16
    ret
    .if \protected
        .cfi_endproc
    .endif
    .size \name,.-\name
.endm

.ifdef OUTLINE_UNWIND
    outline_site outline_a,1
.else
    outline_site outline_a
.endif
outline_site outline_b
outline_site outline_c

.macro spare name, protected=0
    .global \name
    .type \name,%function
\name:
    .if \protected
        .cfi_startproc
    .endif
    .rept 12
        nop
    .endr
    ret
    .if \protected
        .cfi_endproc
    .endif
    .size \name,.-\name
.endm

.ifdef OUTLINE_UNWIND
    spare spare_unwind,1
.endif
spare spare_plain
