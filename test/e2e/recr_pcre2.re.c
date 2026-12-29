/* The public PCRE2 handles are opaque. The export supplies their ABI types. */
extern int recr_pcre2_subject(const uint8_t *, size_t, const char *);
extern unsigned recr_pcre2_next(unsigned, unsigned);
extern uint32_t pcre2_get_ovector_count_8(void *);
#ifdef RECR_TEST_INTERVAL
extern unsigned recr_pcre2_interval(unsigned);
#endif

static const char trigger[] = "recr-tag";

#if defined(__powerpc64__) && _CALL_ELF == 2
/* Use absolute pointers in data so the extension needs no TOC of its own. */
struct hook_state {
    unsigned countdown;
    const char *tag;
    const unsigned *period;
    uint32_t (*count)(void *);
};
struct hook_state recr_pcre2_state = {
    1, trigger, &recr_pcre2_period, pcre2_get_ovector_count_8
};
extern struct hook_state *recr_pcre2_get_state(void);
#else
static unsigned countdown = 1;
#endif

static int make_miss(const uint8_t *subject, size_t length, void *match_data, int result)
{
#if defined(__powerpc64__) && _CALL_ELF == 2
    struct hook_state *state = recr_pcre2_get_state();
    unsigned *remaining = &state->countdown;
    const char *tag = state->tag;
    const unsigned *period_ptr = state->period;
    uint32_t (*get_count)(void *) = state->count;
#else
    unsigned *remaining = &countdown;
    const char *tag = trigger;
    const unsigned *period_ptr = &recr_pcre2_period;
    uint32_t (*get_count)(void *) = pcre2_get_ovector_count_8;
#endif
    if (result <= 0 || !recr_pcre2_subject(subject, length, tag))
        return 0;
    /* Take the imported function's address as well as calling the original hook. */
    uint32_t (*volatile count)(void *) = get_count;
    if (count(match_data) == 0)
        return 0;
#ifdef RECR_TEST_PE
    /* Exercise the original IAT without depending on the thread's last error. */
    (void)GetLastError();
#endif
    unsigned period = *period_ptr;
#ifdef RECR_TEST_INTERVAL
    period = recr_pcre2_interval(period);
#endif
    *remaining = recr_pcre2_next(*remaining, period);
    return *remaining == 1;
}

int @pcre2_match_8(void *code, const uint8_t *subject, size_t length, size_t offset,
                   uint32_t options, void *match_data, void *context)
{
#if defined(RECR_TEST_CFG) || (defined(__powerpc64__) && _CALL_ELF == 1)
    __typeof__(pcre2_match_8) *volatile original = pcre2_match_8;
    int result = original(code, subject, length, offset, options, match_data, context);
#else
    int result = pcre2_match_8(code, subject, length, offset, options, match_data, context);
#endif
    return make_miss(subject, length, match_data, result) ? PCRE2_ERROR_NOMATCH : result;
}

int @pcre2_dfa_match_8(void *code, const uint8_t *subject, size_t length, size_t offset,
                       uint32_t options, void *match_data, void *context,
                       int *workspace, size_t workspace_size)
{
    int result = pcre2_dfa_match_8(code, subject, length, offset, options, match_data,
                                  context, workspace, workspace_size);
    return make_miss(subject, length, match_data, result) ? PCRE2_ERROR_NOMATCH : result;
}
