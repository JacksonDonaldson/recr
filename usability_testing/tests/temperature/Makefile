all: build/temperature

build/temperature: temperature.c Makefile
	mkdir -p build
	$(CC) -Wall -Wextra -O0 -g -fdebug-prefix-map=$(CURDIR)=. -fno-pie -no-pie $< -o $@
