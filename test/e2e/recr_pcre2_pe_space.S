/* These uncalled leaf functions have no .pdata records. */
.macro spare name, count
    .balign 16
    .global \name, \name\()_end
\name:
    .rept \count
    nop
    .endr
    ret
\name\()_end:
.endm

/* The section header itself contains the RVA of the first byte. */
.section .recrx,"xr"
.space 16
spare recr_pcre2_spare_code, 768
/* Use multi-byte NOPs so the decoder sees fewer candidate entry addresses. */
.balign 16
.global recr_pcre2_spare_tables, recr_pcre2_spare_tables_end
recr_pcre2_spare_tables:
    .rept 2048
    .byte 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00
    .endr
    ret
recr_pcre2_spare_tables_end:

.section .recrw,"xw"
.space 16
spare recr_pcre2_spare_data_a, 89
spare recr_pcre2_spare_data_b, 113
spare recr_pcre2_spare_data_c, 137

.data
.balign 4
.global recr_pcre2_period
recr_pcre2_period:
    .long 2
