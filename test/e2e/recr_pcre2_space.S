/* Uncalled functions supply reclaimable code and initialized writable space. */
#if defined(__thumb__)
.syntax unified
.thumb
#elif defined(__mips__)
.set noreorder
#elif defined(__powerpc64__)
.abiversion _CALL_ELF
#endif

.macro spare name, section, flags, count
    .section \section,"\flags",%progbits
    .balign 16
    .global \name
    .type \name,%function
#if defined(__thumb__)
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
#elif defined(__powerpc__)
    blr
#else
    ret
#endif
    .size \name, . - \name
.endm

#if defined(RECR_SEPARATE_SPARES)
/* Keep spares in separate gaps between potential MOVW address references.
   The Thumb and mixed builds assemble these functions in Thumb state. */
#ifdef __thumb__
#define WORDS(n) ((n) / 2 - 1)
#else
#define WORDS(n) ((n) / 4 - 1)
#endif
spare recr_pcre2_spare_code, .recrx, ax, WORDS(640)
.section .recr_storage,"awx",%progbits
.org 0x6a0
spare recr_pcre2_spare_data_a, .recr_storage, awx, WORDS(48)
.org 0x8c0
spare recr_pcre2_spare_data_b, .recr_storage, awx, WORDS(48)
.org 0x940
spare recr_pcre2_spare_data_c, .recr_storage, awx, WORDS(80)
#else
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
#if defined(__ARM_ARCH_PROFILE) && __ARM_ARCH_PROFILE == 'M'
/* Thumb MOVT scans can retain all three spares at the lower offsets. */
.org 0x600
#else
.space 272, 0
#endif
spare recr_pcre2_spare_data_a, .recr_storage, awx, 89
.space 19, 0
spare recr_pcre2_spare_data_b, .recr_storage, awx, 113
.space 23, 0
spare recr_pcre2_spare_data_c, .recr_storage, awx, 137
#endif

.section .data,"aw",%progbits
.balign 4
.global recr_pcre2_period
.type recr_pcre2_period,%object
recr_pcre2_period:
    .long 2
.size recr_pcre2_period, . - recr_pcre2_period

#if defined(__x86_64__)
/* Called by both matchers. With an unpatched interval, every tag misses. */
.text
.balign 16
.global recr_pcre2_interval
.type recr_pcre2_interval, %function
recr_pcre2_interval:
    mov %edi, %eax
    sub $1, %eax
    ret
.size recr_pcre2_interval, . - recr_pcre2_interval
#endif

.section .note.GNU-stack,"",%progbits
