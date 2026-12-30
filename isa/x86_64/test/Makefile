# Assemble the x86-64 instruction fixtures with NASM.

NASM ?= nasm
NASMFLAGS ?= -f bin
PYTHON ?= python

BUILD_DIR := build
SOURCES := opcodes.s
TARGETS := $(patsubst %.s,$(BUILD_DIR)/%.bin,$(SOURCES))
INTEL_FORMS := intel_64bit_forms.txt
INTEL_CASES := $(BUILD_DIR)/intel_cases.json
STACK_CASES := $(BUILD_DIR)/stack_cases.json

.PHONY: all clean

all: $(TARGETS) $(INTEL_CASES) $(STACK_CASES)

$(BUILD_DIR)/%.bin: %.s | $(BUILD_DIR)
	$(NASM) $(NASMFLAGS) $< -o $@

$(INTEL_CASES): intel_cases.py $(INTEL_FORMS) | $(BUILD_DIR)
	$(PYTHON) intel_cases.py $(INTEL_FORMS) $@

$(STACK_CASES): stack_cases.py intel_cases.py $(INTEL_FORMS) | $(BUILD_DIR)
	$(PYTHON) stack_cases.py $(INTEL_FORMS) $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)
