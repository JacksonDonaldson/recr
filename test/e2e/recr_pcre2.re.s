@{recr_pcre2_interval} -> adjust_interval expect "89 f8 83 e8 01"

.section .text.adjust_interval,"ax",@progbits
.globl adjust_interval
.type adjust_interval, @function
adjust_interval:
    lea 1(%rdi), %edi
    jmp __recr_resume_adjust_interval
.size adjust_interval, .-adjust_interval
.section .note.GNU-stack,"",@progbits
