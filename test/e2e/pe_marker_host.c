/* Only the test process owns the decision to exit. */
#include <windows.h>

typedef unsigned long long (*marker_fn)(void);
extern unsigned long long demo_marker(void);

void demo_start(void)
{
#ifdef TEST_DLL
    void *preferred = (void *)0x185000000ULL;
    if (VirtualAlloc(preferred, 0x100000, MEM_RESERVE, PAGE_NOACCESS) != preferred)
        ExitProcess(2);
    HMODULE image = LoadLibraryA(".\\marker.dll");
    if (!image || (void *)image == preferred)
        ExitProcess(3);
    marker_fn run = (marker_fn)GetProcAddress(image, "demo_marker");
    marker_fn *saved = (marker_fn *)GetProcAddress(image, "marker_address");
    if (!run || !saved || *saved != run)
        ExitProcess(4);
    unsigned long long marker = run();
#else
    unsigned long long marker = demo_marker();
#endif
    /* Wine reports only the low byte to the Unix parent. */
    if (marker != 17 && marker != 173)
        ExitProcess(5);
    ExitProcess((UINT)marker);
}
