/* Capture status codes and offsets using the same workload on host and ARM. */
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <stdint.h>
#include <string.h>
#ifndef CORTEX_M3
#include <stdio.h>
#endif

struct case_input {
    const char *pattern;
    const char *subject;
    uint32_t options;
};
static const struct case_input cases[] = {
#include "cortex_m3_corpus.inc"
};

#define CASE_COUNT (sizeof cases / sizeof cases[0])
#define OVECTOR_PAIRS 16
/* Each case has two compile fields and up to two complete match vectors. */
uint32_t cortex_results[CASE_COUNT * (2 + 2 * (1 + 2 * OVECTOR_PAIRS))];
volatile uint32_t cortex_words;

static void record_match(pcre2_match_data *match, int status)
{
    cortex_results[cortex_words++] = (uint32_t)status;
    if (status > 0) {
        const PCRE2_SIZE *offsets = pcre2_get_ovector_pointer(match);
        for (int i = 0; i < status * 2; i++)
            cortex_results[cortex_words++] = (uint32_t)offsets[i];
    }
}

static int run_cases(void)
{
    pcre2_match_context *context = pcre2_match_context_create(NULL);
    pcre2_match_data *match = pcre2_match_data_create(OVECTOR_PAIRS, NULL);
    if (!context || !match)
        return 0;
    pcre2_set_match_limit(context, 20000);
    pcre2_set_depth_limit(context, 1000);
    pcre2_set_heap_limit(context, 1024);

    for (size_t i = 0; i < CASE_COUNT; i++) {
        const struct case_input *input = &cases[i];
        int error;
        PCRE2_SIZE position;
        pcre2_code *code = pcre2_compile((PCRE2_SPTR)input->pattern,
            PCRE2_ZERO_TERMINATED, input->options, &error, &position, NULL);
        cortex_results[cortex_words++] = code ? 0 : (uint32_t)error;
        cortex_results[cortex_words++] = code ? 0 : (uint32_t)position;
        if (!code)
            continue;

        const PCRE2_SPTR subject = (PCRE2_SPTR)input->subject;
        PCRE2_SIZE length = strlen(input->subject);
        record_match(match, pcre2_match(code, subject, length, 0, 0, match, context));

        int workspace[256];
        record_match(match, pcre2_dfa_match(code, subject, length, 0, 0, match,
            context, workspace, sizeof workspace / sizeof workspace[0]));
        pcre2_code_free(code);
    }
    pcre2_match_context_free(context);
    pcre2_match_data_free(match);
    return 1;
}

#ifdef CORTEX_M3
#ifdef MIXED_ARM
#define OUTLINE_SECTION __attribute__((section(".outline")))
#else
#define OUTLINE_SECTION
#endif
#define OUTLINE_SITE(name)                                            \
    OUTLINE_SECTION __attribute__((naked, noinline)) uint32_t name(uint32_t value) \
    {                                                                 \
        __asm__ volatile ("push {r4,lr}\n"                             \
                          "adds r0,#3\n"                              \
                          "lsls r0,r0,#1\n"                           \
                          "subs r0,#7\n"                              \
                          "movs r1,#9\n"                              \
                          "eors r0,r1\n"                             \
                          "adds r0,#13\n"                             \
                          "lsrs r0,r0,#1\n"                           \
                          "adds r0,#1\n"                              \
                          "pop {r4,pc}");                              \
    }

OUTLINE_SITE(cortex_outline_a)
OUTLINE_SITE(cortex_outline_b)
OUTLINE_SITE(cortex_outline_c)

static uint32_t outline_expected(uint32_t value)
{
    return (((((value + 3) * 2 - 7) ^ 9) + 13) >> 1) + 1;
}

__attribute__((noinline)) void cortex_done(void)
{
    __asm__ volatile ("bkpt #0xab");
    for (;;) {}
}

void cortex_entry(void)
{
    if (cortex_outline_a(42) != outline_expected(42)
        || cortex_outline_b(732) != outline_expected(732)
        || cortex_outline_c(931) != outline_expected(931)
        || !run_cases())
        cortex_words = 0;
    cortex_done();
}
#else
int main(void)
{
    if (!run_cases())
        return 1;
    return fwrite(cortex_results, sizeof(uint32_t), cortex_words, stdout) != cortex_words;
}
#endif
