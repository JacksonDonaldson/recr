# Fetch the state pointer relative to the link address, preserving the image's r2.
.abiversion 2
.section .text.recr_pcre2_get_state,"ax",@progbits
.balign 8
.globl recr_pcre2_get_state
.type recr_pcre2_get_state,@function
recr_pcre2_get_state:
    mflr 0
    bcl 20,31,.Lpc
.Lpc:
    mflr 3
    mtlr 0
    ld 3,.Lstate-.Lpc(3)
    blr
.size recr_pcre2_get_state, .-recr_pcre2_get_state
.Lstate:
    .quad recr_pcre2_state
.section .note.GNU-stack,"",@progbits
