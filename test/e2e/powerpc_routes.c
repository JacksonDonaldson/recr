/* Compute shortest routes through a family of dense, directed graphs. */
typedef unsigned int u32;
enum { N = 48 };

extern u32 cost_a(u32), cost_b(u32), cost_c(u32);

static __attribute__((noinline)) void graph(u32 edges[N][N], u32 seed)
{
    for (u32 i = 0; i < N; ++i) {
        for (u32 j = 0; j < N; ++j) {
            u32 x = seed + 53 * i + 233 * j;
            u32 y;
            switch ((i + j) % 3) {
            case 0: y = cost_a(x); break;
            case 1: y = cost_b(x); break;
            default: y = cost_c(x); break;
            }
            edges[i][j] = 1 + (y & 1023);
        }
    }
}

static __attribute__((noinline)) void shortest(u32 edges[N][N], u32 source, u32 *dist)
{
    u32 done[N];
    for (u32 i = 0; i < N; ++i) {
        done[i] = 0;
        dist[i] = 1000000;
    }
    dist[source] = 0;
    for (u32 i = 0; i < N; ++i) {
        u32 best = 1000001, next = 0;
        for (u32 j = 0; j < N; ++j) {
            if (!done[j] && dist[j] < best) {
                next = j;
                best = dist[j];
            }
        }
        done[next] = 1;
        for (u32 j = 0; j < N; ++j) {
            u32 candidate = best + edges[next][j];
            if (candidate < dist[j])
                dist[j] = candidate;
        }
    }
}

void routes(void)
{
    u32 edges[N][N], dist[N];
    for (u32 seed = 1; seed <= 12; ++seed) {
        graph(edges, seed * 147);
        for (u32 i = 0; i < N; ++i) {
            shortest(edges, i, dist);
#ifdef __mips__
            register long nr __asm__("$2") = sizeof(long) == 8 ? 5001 : 4004;
            register long fd __asm__("$4") = 1;
            register u32 *buf __asm__("$5") = dist;
            register long size __asm__("$6") = sizeof(dist);
            __asm__ volatile ("syscall" : "+r"(nr) : "r"(fd), "r"(buf), "r"(size) : "$7", "memory");
#else
            register long nr __asm__("r0") = 4;
            register long fd __asm__("r3") = 1;
            register u32 *buf __asm__("r4") = dist;
            register long size __asm__("r5") = sizeof(dist);
            __asm__ volatile ("sc" : "+r"(fd) : "r"(nr), "r"(buf), "r"(size) : "memory", "cr0");
#endif
        }
    }
}
