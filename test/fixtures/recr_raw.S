    .text
    .global _start, transform, transform_thunk, dispatched
    .type _start, @function
    .type transform, @function
    .type transform_thunk, @function
    .type dispatched, @function
_start:
#ifdef __riscv
    lla t0, runtime_counter
    li t1, 11
    sw t1, 0(t0)
    li a0, 7
    jal ra, transform_thunk
    lla t0, dispatch
    ld t0, 0(t0)
    jalr ra, 0(t0)
    li a7, 93
    ecall
1:  j 1b
#elif defined(__i386__)
    movl $11, runtime_counter
    push $7
    call transform_thunk
    add $4, %esp
    push %eax
    call *dispatch
    mov %eax, %ebx
    mov $1, %eax
    int $0x80
1:  jmp 1b
#else
    movl $11, runtime_counter(%rip)
    mov $7, %edi
    call transform_thunk
    mov %eax, %edi
    call *dispatch(%rip)
    mov %eax, %edi
    mov $60, %eax
    syscall
1:  jmp 1b
#endif
    .size _start, .-_start
transform:
#ifdef __riscv
    addi a0, a0, 1
    addi a0, a0, 2
    nop
    ret
#elif defined(__i386__)
    mov 4(%esp), %eax
    add $3, %eax
    ret
#else
    mov %edi, %eax
    add $3, %eax
    nop
    nop
    ret
#endif
    .size transform, .-transform
transform_thunk:
#ifdef __riscv
    j transform
#else
    jmp transform
#endif
    .size transform_thunk, .-transform_thunk
dispatched:
#ifdef __riscv
    addi a0, a0, 4
#elif defined(__i386__)
    mov 4(%esp), %eax
    add $4, %eax
#else
    lea 4(%rdi), %eax
#endif
    ret
    .size dispatched, .-dispatched

    .section .spare, "awx", @progbits
    .global spare
    .type spare, @function
spare:
#ifdef __riscv
    .fill 63, 4, 0x00000013
#else
    .fill 255, 1, 0x90
#endif
    ret
    .size spare, .-spare

    .data
    .global counter
    .type counter, @object
counter:
    .long 3
    .size counter, .-counter
dispatch:
#ifdef __i386__
    .long dispatched
#else
    .quad dispatched
#endif
    .global notify_format
    .type notify_format, @object
notify_format:
    .asciz "Zed"
    .size notify_format, .-notify_format

    .bss
    .balign 4
    .global runtime_counter
    .type runtime_counter, @object
runtime_counter:
    .zero 4
    .size runtime_counter, .-runtime_counter

    .section .note.GNU-stack, "", @progbits
