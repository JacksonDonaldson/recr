all: build/scoreboard

build/scoreboard: scoreboard.c Makefile
	mkdir -p build
	$(CC) -Wall -Wextra -O0 -fno-pie -no-pie -s $< -o $@
