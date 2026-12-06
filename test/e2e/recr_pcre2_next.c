unsigned recr_pcre2_next(unsigned countdown, unsigned period)
{
    return countdown == 1 ? period : countdown - 1;
}
