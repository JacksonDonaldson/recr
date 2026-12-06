#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

typedef int (*pcre2_main)(int argc, char **argv);

int main(int argc, char **argv)
{
    if (argc < 2)
        return 2;

    /* Hold the DLL's preferred base so the loader must apply its fixups. */
    void *preferred = (void *)(uintptr_t)0x185000000ULL;
    if (VirtualAlloc(preferred, 0x100000, MEM_RESERVE, PAGE_NOACCESS) != preferred) {
        fprintf(stderr, "could not reserve the DLL's preferred image base\n");
        return 3;
    }

    HMODULE module = LoadLibraryA(argv[1]);
    if (module == NULL || (void *)module == preferred) {
        fprintf(stderr, "DLL did not load at an alternate image base, error %lu\n", GetLastError());
        return 4;
    }

    pcre2_main run = (pcre2_main)GetProcAddress(module, "recr_pcre2_main");
    if (run == NULL)
        return 5;

    /* A rebased runtime-function entry must still describe the matcher. */
    DWORD64 base;
    DWORD64 matcher = (DWORD64)GetProcAddress(module, "pcre2_match_8");
    PRUNTIME_FUNCTION original = RtlLookupFunctionEntry(matcher, &base, NULL);
    if (original == NULL || base != (DWORD64)module)
        return 6;

    /* When the entry is hooked, the loader must also know the new frame. */
    const unsigned char *entry = (const unsigned char *)matcher;
    if (*entry == 0xe9) {
        int32_t displacement;
        memcpy(&displacement, entry + 1, sizeof(displacement));
        DWORD64 hook = matcher + 5 + displacement;
        PRUNTIME_FUNCTION placed = RtlLookupFunctionEntry(hook, &base, NULL);
        if (placed == NULL || base != (DWORD64)module || placed == original)
            return 7;
    }
    return run(argc - 1, argv + 1);
}
