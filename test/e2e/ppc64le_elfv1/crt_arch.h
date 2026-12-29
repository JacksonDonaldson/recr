/* Static musl crt1 for the ELFv1 PCRE2 fixture. The entry descriptor
   supplies r2. Pass the initial stack to _start_c before reserving the
   48-byte linkage area and eight argument slots. */
__asm__(
    ".section .opd,\"aw\"\n"
    ".balign 8\n"
    ".global _start\n"
    "_start: .quad 1f,.TOC.@tocbase,0\n"
    ".text\n"
    "1: mr 3,1\n"
    "li 0,0\n"
    "stdu 0,-112(1)\n"
    "bl _start_c\n"
    "nop\n"
);
