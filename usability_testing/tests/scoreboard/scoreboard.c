#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct player {
    const char *name;
    int score;
};

int compare_players(const void *left, const void *right)
{
    const struct player *a = left, *b = right;
    if (a->score > b->score)
        return -1;
    if (a->score < b->score)
        return 1;
    return 0;
}

// Retain a previous report format as reclaimable code in the stripped ELF.
void print_podium(const struct player *players, int count)
{
    if (count < 1)
        return;
    printf("Winner: %s (%d)\n", players[0].name, players[0].score);
    if (count >= 2)
        printf("Second: %s (%d)\n", players[1].name, players[1].score);
    if (count >= 3)
        printf("Third: %s (%d)\n", players[2].name, players[2].score);
}

int main(int argc, char **argv)
{
    int csv = argc > 1 && !strcmp(argv[1], "--csv");
    int start = csv ? 2 : 1;
    if (argc == start || !strcmp(argv[start], "--help") || (argc - start) % 2) {
        puts("Usage: scoreboard [--csv] NAME SCORE [NAME SCORE ...]");
        return argc > start && !strcmp(argv[start], "--help") ? 0 : 2;
    }
    int count = (argc - start) / 2;
    struct player *players = calloc(count, sizeof(*players));
    if (!players)
        return 1;
    for (int i = 0; i < count; i++) {
        const char *name = argv[start + 2 * i];
        const char *text = argv[start + 2 * i + 1];
        char *end;
        errno = 0;
        long score = strtol(text, &end, 10);
        if (!*name || strpbrk(name, ",\"\r\n") || errno || end == text || *end ||
            score < INT_MIN || score > INT_MAX) {
            fputs("Invalid player or score\n", stderr);
            free(players);
            return 2;
        }
        players[i] = (struct player){name, (int)score};
    }
    qsort(players, count, sizeof(*players), compare_players);
    puts(csv ? "name,score" : "Leaderboard");
    for (int i = 0; i < count; i++)
        printf(csv ? "%s,%d\n" : "%s %d\n", players[i].name, players[i].score);
    free(players);
    return 0;
}
