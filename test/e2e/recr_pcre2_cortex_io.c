/* Run upstream pcre2test against newlib with stdin and stdout supplied by Unicorn. */
#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/types.h>

extern int main(int argc, char **argv);
extern char _end[], __heap_end[];

enum { CORTEX_READ, CORTEX_WRITE };

__attribute__((noinline, noipa))
int cortex_io(int operation, int fd, void *buffer, size_t count)
{
    (void)operation;
    (void)fd;
    (void)buffer;
    (void)count;
    return -1;
}

ssize_t _read(int fd, void *buffer, size_t count)
{
    return cortex_io(CORTEX_READ, fd, buffer, count);
}

ssize_t _write(int fd, const void *buffer, size_t count)
{
    return cortex_io(CORTEX_WRITE, fd, (void *)buffer, count);
}

int _isatty(int fd)
{
    (void)fd;
    return 0;
}

int _fstat(int fd, struct stat *info)
{
    (void)fd;
    info->st_mode = S_IFIFO;
    return 0;
}

void *_sbrk(ptrdiff_t increment)
{
    static char *current = _end;
    char *previous = current;
    if (increment < _end - current || increment > __heap_end - current) {
        errno = ENOMEM;
        return (void *)-1;
    }
    current += increment;
    return previous;
}

__attribute__((noinline, noreturn)) void _exit(int status)
{
    (void)status;
    for (;;) {}
}

void cortex_entry(void)
{
    char *argv[] = {"pcre2test", "-q", "-", NULL};
    int status = main(3, argv);
    if (fflush(NULL) == EOF)
        status = 1;
    _exit(status);
}

void _fini(void)
{
}
