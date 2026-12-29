/* Linux user-mode entry and three-argument syscall adapters. */
extern long request(long fd, char *buffer, unsigned long length, long number);

#if defined(__x86_64__)
#define CAP_REG "eax"
#define WALK_SETUP "movl $4, %%eax\n movl %%eax, %0\n movl $0, %1"
#define ENTER "call run"
#define REQUEST "mov %ecx, %eax\n syscall\n ret"
enum { READ = 0, WRITE = 1, EXIT = 60 };
#elif defined(__i386__)
#define CAP_REG "eax"
#define WALK_SETUP "movl $4, %%eax\n movl %%eax, %0\n movl $0, %1"
#define ENTER "call run"
#define REQUEST "push %ebx\n mov 8(%esp), %ebx\n mov 12(%esp), %ecx\n mov 16(%esp), %edx\n" \
                "mov 20(%esp), %eax\n int $0x80\n pop %ebx\n ret"
#elif defined(__arm__)
#define CAP_REG "r0"
#define WALK_SETUP "mov r0, #4\n mov %0, r0\n mov %1, #0"
#define ENTER "bl run"
#define REQUEST "push {r7, lr}\n mov r7, r3\n svc #0\n pop {r7, pc}"
#elif defined(__aarch64__)
#define CAP_REG "w0"
#define WALK_SETUP "mov w0, #4\n mov %w0, w0\n mov %w1, #0"
#define ENTER "bl run"
#define REQUEST "mov x8, x3\n svc #0\n ret"
#elif defined(__riscv)
#define CAP_REG "a0"
#define WALK_SETUP "li a0, 4\n mv %0, a0\n li %1, 0"
#define ENTER "call run"
#define REQUEST "mv a7, a3\n ecall\n ret"
#elif defined(__mips__)
#define CAP_REG "$8"
#define WALK_SETUP ".set push\n .set noreorder\n li $8, 4\n move %0, $8\n move %1, $zero\n .set pop"
#define ENTER ".set noreorder\n jal run\n nop\n .set reorder"
/* MIPS signals errors in a3 with a positive errno in v0. */
#define REQUEST ".set push\n .set noreorder\n move $2, $7\n syscall\n beqz $7, 1f\n nop\n" \
                "li $2, -1\n 1: jr $31\n nop\n .set pop"
#elif defined(__powerpc__)
#define CAP_REG "r10"
#define WALK_SETUP "li 10, 4\n mr %0, 10\n li %1, 0"
#ifdef __powerpc64__
#define ENTER "lis 2, .TOC.@ha\n addi 2, 2, .TOC.@l\n bl run"
#else
#define ENTER "bl run"
#endif
/* PowerPC signals errors in CR0.SO with a positive errno in r3. */
#define REQUEST ".cfi_startproc\n mr 0, 6\n sc\n bnslr\n li 3, -1\n blr\n .cfi_endproc"
#endif

#if defined(__aarch64__) || defined(__riscv)
enum { READ = 63, WRITE = 64, EXIT = 93 };
#elif defined(__mips__) && __SIZEOF_POINTER__ == 8
enum { READ = 5000, WRITE = 5001, EXIT = 5058 };
#elif defined(__mips__)
enum { READ = 4003, WRITE = 4004, EXIT = 4001 };
#elif !defined(__x86_64__)
enum { READ = 3, WRITE = 4, EXIT = 1 };
#endif

#if defined(MIXED)
#define MODE ".syntax unified\n.arm\n"
#elif defined(__thumb__)
#define MODE ".syntax unified\n.thumb\n.thumb_func\n"
#else
#define MODE ""
#endif

__asm__(".text\n.global _start\n.type _start, %function\n" MODE
        "_start:\n" ENTER "\n.size _start, .-_start\n"
        ".global request\n.type request, %function\n" MODE
        "request:\n" REQUEST "\n.size request, .-request\n");
