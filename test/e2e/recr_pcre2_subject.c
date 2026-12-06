#include <stddef.h>
#include <stdint.h>

int recr_pcre2_subject(const uint8_t *subject, size_t length, const char *trigger)
{
    size_t i = 0;
    while (trigger[i] != '\0' && i < length && subject[i] == (uint8_t)trigger[i])
        i++;
    return i == length && trigger[i] == '\0';
}
