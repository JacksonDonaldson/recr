/* A linked PE load configuration with a deterministic dispatch fallback for Wine. */
.section .rdata,"dr"
.balign 8
.global _load_config_used
_load_config_used:
    .long 192
    .space 108, 0
    .quad recr_cfg_check_slot
    .quad recr_cfg_dispatch_slot
    .quad recr_cfg_function_table
    .quad 2
    .long 0x10000500
    .space 44, 0

.balign 8
recr_cfg_check_slot:
    .quad recr_cfg_check
recr_cfg_dispatch_slot:
    .quad recr_cfg_dispatch

.balign 4
recr_cfg_function_table:
    .rva pcre2_get_ovector_count_8
    .byte 0
    .rva recr_cfg_suppressed
    .byte 1

.text
recr_cfg_check:
    ret
/* The Windows loader can replace this slot with its own dispatcher.
   The fallback checks the actual loaded image table before tail dispatching. */
recr_cfg_dispatch:
    leaq __ImageBase(%rip), %r11
    subq %r11, %rax
    movq _load_config_used+128(%rip), %r10
    movq _load_config_used+136(%rip), %r11
1:
    testq %r11, %r11
    jz 3f
    cmpl (%r10), %eax
    je 2f
    addq $5, %r10
    decq %r11
    jmp 1b
2:
    testb $3, 4(%r10)
    jnz 3f
    leaq __ImageBase(%rip), %r11
    addq %r11, %rax
    jmp *%rax
3:
    movl $23, %ecx
    jmp *__imp_ExitProcess(%rip)

.section .recrx,"xr"
.balign 16
.global recr_cfg_suppressed, recr_cfg_suppressed_end
recr_cfg_suppressed:
    nop
    nop
    nop
    nop
    nop
    ret
recr_cfg_suppressed_end:
