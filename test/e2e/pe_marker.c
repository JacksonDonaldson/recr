/* Test-only exports. Keep the marker callable even in the EXE build. */
#ifdef REPORT
__declspec(dllexport) char *demo_report(void)
{
    return "test device ready";
}
#else
__declspec(dllexport) __attribute__((noinline))
unsigned long long demo_marker(void)
{
    return 17;
}

/* The loader compares this relocated pointer with the exported address. */
__declspec(dllexport) unsigned long long (*marker_address)(void) = demo_marker;
#endif
