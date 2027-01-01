#ifdef REPORT
char *@demo_report(void)
{
    return "test device stopped by marker hook";
}
#else
unsigned long long @demo_marker(void)
{
    return 173;
}
#endif
