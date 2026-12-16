#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void print_reading(double celsius)
{
    printf("%g°C\n", celsius);
}

// An unused reporting routine gives recr room to place the extension.
void print_summary(const double *values, size_t count)
{
    if (!count)
        return;
    double low = values[0], high = values[0], sum = 0;
    for (size_t i = 0; i < count; i++) {
        if (values[i] < low)
            low = values[i];
        if (values[i] > high)
            high = values[i];
        sum += values[i];
    }
    printf("Min %g°C, max %g°C, mean %g°C\n", low, high, sum / count);
}

int main(int argc, char **argv)
{
    if (argc == 1 || !strcmp(argv[1], "--help")) {
        puts("Usage: temperature CELSIUS [CELSIUS ...]");
        return argc == 1 ? 2 : 0;
    }
    for (int i = 1; i < argc; i++) {
        char *end;
        errno = 0;
        double value = strtod(argv[i], &end);
        if (errno || end == argv[i] || *end || !isfinite(value)) {
            fprintf(stderr, "Invalid temperature: %s\n", argv[i]);
            return 2;
        }
        print_reading(value);
    }
    return 0;
}
