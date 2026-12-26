.DELETE_ON_ERROR:

ARCH ?= cortex_m3
ARCHES := $(shell cd ../.. && python3 -c 'from firmware import TARGETS; print(*TARGETS)')
ifeq ($(filter $(ARCH),$(ARCHES)),)
$(error Unknown firmware architecture $(ARCH))
endif

OUT := $(if $(filter cortex_m3,$(ARCH)),build,../../.cache/firmware/$(ARCH))
FIRMWARE := ../cortex-m3/firmware
BUILDER := podman build --quiet --layers --pull=missing --build-arg ARCH=$(ARCH) $(FIRMWARE)

.PHONY: all variants handlers
all: $(OUT)/firmware.bin

variants:
	@set -e; for arch in $(ARCHES); do $(MAKE) ARCH=$$arch all; done

# The trial receives only the binary. The optional checker can query the builder separately.
$(OUT)/firmware.bin: $(wildcard $(FIRMWARE)/*) ../cortex-m3/Makefile
	mkdir -p $(@D)
	image=$$($(BUILDER)) && podman run --rm --network=none "$$image" cat /firmware.bin > $@
	test "$$(wc -c < $@)" -ge 262144

handlers:
	@image=$$($(BUILDER)) && podman run --rm --network=none "$$image" cat /handlers.json
