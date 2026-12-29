/* One freestanding ELF for each ABI, including targets with no Linux libc. */
#include "machine.h"

static char *text(char *out, const char *s)
{
    while (*s)
        *out++ = *s++;
    return out;
}

/* The input buffer bounds every reported number to [-128, 128]. */
static char *number(char *out, int n)
{
    if (n < 0) {
        *out++ = '-';
        n = -n;
    }
    int hundreds = n >= 100;
    if (hundreds) {
        *out++ = '1';
        n -= 100;
    }
    int tens = 0;
    for (; n >= 10; n -= 10)
        ++tens;
    if (tens || hundreds)
        *out++ = '0' + tens;
    *out++ = '0' + n;
    return out;
}

struct summary {
    int steps, x, y, turns, farthest;
};

__attribute__((noinline))
void summarize(struct summary result[2], const char *route, unsigned length)
{
    for (int pass = 0; pass < 2; ++pass) {
        unsigned limit = length, steps = 0;
        if (pass == 0) {
            /* Keep a real loop setup window stable across compiler versions. */
            __asm__ volatile (WALK_SETUP : "=r"(limit), "=r"(steps) : : CAP_REG, "cc");
        }

        int x = 0, y = 0, farthest = 0, turns = 0;
        char last = 0;
        for (unsigned i = 0; i < length && steps < limit; ++i) {
            char move = route[i] & ~32;
            if (move == 'N')
                ++y;
            else if (move == 'E')
                ++x;
            else if (move == 'S')
                --y;
            else if (move == 'W')
                --x;
            else
                continue;
            if (last && last != move)
                ++turns;
            last = move;
            int distance = (x < 0 ? -x : x) + (y < 0 ? -y : y);
            if (distance > farthest)
                farthest = distance;
            ++steps;
        }
        result[pass] = (struct summary){ steps, x, y, turns, farthest };
    }
}

static char *format(char *out, const struct summary *s)
{
    out = number(text(out, " steps="), s->steps);
    out = number(text(out, " x="), s->x);
    out = number(text(out, " y="), s->y);
    out = number(text(out, " turns="), s->turns);
    out = number(text(out, " farthest="), s->farthest);
    *out++ = '\n';
    return out;
}

void run(void)
{
    char route[128], report[160];
    long length = request(0, route, sizeof(route), READ);
    if (length >= 0 && length <= (long)sizeof(route)) {
        struct summary result[2];
        summarize(result, route, length);
        char *end = format(text(report, "preview"), &result[0]);
        end = format(text(end, "full"), &result[1]);
        request(1, report, end - report, WRITE);
    }
    request(0, 0, 0, EXIT);
    __builtin_unreachable();
}

/* Unused space for the extension, separated from the preceding function. */
__attribute__((used, aligned(256))) void spare(void)
{
    __asm__ volatile (".rept 48\n nop\n .endr");
}
