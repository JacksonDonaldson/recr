/* Uncalled functions supply reclaimable code and initialized writable space. */
#if defined(__arm__)
.syntax unified
.thumb
#elif defined(__mips__)
.set noreorder
#endif

.macro spare name, section, flags, count
    .section \section,"\flags",%progbits
    .balign 16
    .global \name
    .type \name,%function
#if defined(__arm__)
    .thumb_func
#endif
\name:
    .rept \count
    nop
    .endr
#if defined(__arm__)
    bx lr
#elif defined(__mips__)
    jr $ra
    nop
#else
    ret
#endif
    .size \name, . - \name
.endm

#if defined(__i386__)
/* Separate the spare from short branches decoded in adjacent code. */
.section .recrx,"ax",%progbits
.space 256, 0
spare recr_pcre2_spare_code, .recrx, ax, 768
#else
spare recr_pcre2_spare_code, .text.recr_pcre2_spare, ax, 768
#endif

/* Leave room for placement even when conservative scans retain a spare. */
.section .recr_storage,"awx",%progbits
.space 272, 0
spare recr_pcre2_spare_data_a, .recr_storage, awx, 89
.space 19, 0
spare recr_pcre2_spare_data_b, .recr_storage, awx, 113
.space 23, 0
spare recr_pcre2_spare_data_c, .recr_storage, awx, 137

.section .data,"aw",%progbits
.balign 4
.global recr_pcre2_period
.type recr_pcre2_period,%object
recr_pcre2_period:
    .long 2
.size recr_pcre2_period, . - recr_pcre2_period

.section .note.GNU-stack,"",%progbits
