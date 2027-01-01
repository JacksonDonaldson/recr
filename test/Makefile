# Build the codezip sample input: a 37-function, non-PIE x86-64 ELF with
# full debug information. Request the branch landing pads and switch jump
# table exercised by the tests even when GCC disables them at -O0.

CC ?= cc
CFLAGS ?= -m64 -O0 -g3 -fno-omit-frame-pointer -fno-inline \
          -fno-pie -fcf-protection=branch -fjump-tables -Wall -Wextra -Wpedantic
LDFLAGS ?= -m64 -no-pie -Wl,-z,ibtplt,-z,relro
LDLIBS ?=
NASM ?= nasm
PYTHON ?= python3
GPU_FLAGS := $(if $(filter 1,$(CUDA)),--cuda) $(if $(filter 1,$(VULKAN)),--vulkan)
COMPACTNESS_FLAGS := $(if $(filter 1,$(RAISE_MINIMA)),--raise-minima)

BUILD_DIR := build
TARGET := $(BUILD_DIR)/sample
SOURCE := sample.c
RED_ZONE_SOURCE := optimizers/red_zone_outline.s
RED_ZONE_OBJECT := $(BUILD_DIR)/red_zone_outline.o

# Ghidra headless export.  Override GHIDRA_HOME if Ghidra lives elsewhere.
GHIDRA_HOME ?= $(HOME)/opt/ghidra
GHIDRA_PROJECT_DIR ?= /tmp/opencode/ghidra_projects
GHIDRA_PROJECT ?= codezip_sample
GHIDRA_XML := $(BUILD_DIR)/sample_ghidra.xml

.PHONY: all run ghidra-xml e2e e2e-x86 e2e-riscv e2e-riscv32 e2e-aarch64 e2e-powerpc e2e-recr-powerpc e2e-recr e2e-recr-pe e2e-recr-pe-cfg e2e-hook-audit e2e-mutation clean

all: $(TARGET) $(RED_ZONE_OBJECT)

$(TARGET): $(SOURCE) Makefile | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(SOURCE) $(LDFLAGS) $(LDLIBS) -o $@

# Red-zone outlining fixture; the test reads function bounds from its symbols.
$(RED_ZONE_OBJECT): $(RED_ZONE_SOURCE) | $(BUILD_DIR)
	$(NASM) -f elf64 $< -o $@

$(BUILD_DIR):
	mkdir -p $@

run: $(TARGET)
	./$(TARGET)

ghidra-xml: $(TARGET)
	"$(PYTHON)" export_sample.py "$(GHIDRA_HOME)/support/analyzeHeadless" \
		"$(GHIDRA_PROJECT_DIR)" "$(GHIDRA_PROJECT)" "$<" "$(GHIDRA_XML)"

# Opt-in end-to-end check: builds pinned pcre2, rewrites its test executables
# with codezip, and re-runs pcre2's suite plus the pcre2grep library corpus.
# See test/e2e/README.md.
e2e:
	$(CURDIR)/e2e/run_e2e.py $(COMPACTNESS_FLAGS)

e2e-x86:
	$(CURDIR)/e2e/run_e2e.py --arch x86 $(COMPACTNESS_FLAGS)

e2e-riscv:
	$(CURDIR)/e2e/run_e2e.py --arch riscv64 $(COMPACTNESS_FLAGS)

e2e-riscv32:
	$(CURDIR)/e2e/run_e2e.py --arch riscv32 $(COMPACTNESS_FLAGS)

RISCV_PCRE2 := e2e-riscv32-ilp32 e2e-riscv32-ilp32f e2e-riscv64-lp64 e2e-riscv64-lp64f
.PHONY: e2e-riscv-pcre2 $(RISCV_PCRE2)
e2e-riscv-pcre2: e2e-riscv32 e2e-riscv $(RISCV_PCRE2)
$(RISCV_PCRE2):
	$(PYTHON) $(CURDIR)/e2e/run_e2e.py --arch $(subst -,_,$(@:e2e-%=%)) $(COMPACTNESS_FLAGS)

ARM_PCRE2_ARCHES := cortex_m3 cortex_m4 cortex_m4f_softfp cortex_m4f \
	cortex_m7_soft cortex_m7_softfp cortex_m7 cortex_m7_sp_softfp cortex_m7_sp_hard \
	cortex_m33_soft cortex_m33_softfp cortex_m33 \
	$(foreach state,armv7a armv7a_thumb armv7a_mixed,$(state) $(state)_softfp $(state)_hard)
ARM_PCRE2_TARGETS := $(addprefix e2e-,$(subst _,-,$(ARM_PCRE2_ARCHES)))
.PHONY: $(ARM_PCRE2_TARGETS) e2e-arm-pcre2
$(ARM_PCRE2_TARGETS):
	$(PYTHON) $(CURDIR)/e2e/run_cortex_m3.py --arch $(subst -,_,$(@:e2e-%=%)) $(COMPACTNESS_FLAGS)

e2e-arm-pcre2:
	@set -e; for arch in $(ARM_PCRE2_ARCHES); do \
		$(PYTHON) $(CURDIR)/e2e/run_cortex_m3.py --arch $$arch $(COMPACTNESS_FLAGS); \
		$(PYTHON) $(CURDIR)/e2e/run_recr_pcre2.py --arch $$arch $(GPU_FLAGS); \
	done

e2e-aarch64:
	$(PYTHON) $(CURDIR)/e2e/run_e2e.py --arch aarch64 $(COMPACTNESS_FLAGS)

MIPS_ARCHES := mips32 mips32le mips64 mips64le
MIPS_PCRE2 := $(addprefix e2e-,$(MIPS_ARCHES))
POWERPC_ARCHES := ppc32 ppc64 ppc64le ppc64_elfv1 ppc64le_elfv1
POWERPC_PCRE2 := $(addprefix e2e-,$(subst _,-,$(POWERPC_ARCHES)))
.PHONY: e2e-mips e2e-recr-mips e2e-mips-pcre2 e2e-recr-mips-pcre2 $(MIPS_PCRE2) e2e-powerpc-pcre2 $(POWERPC_PCRE2)
.PHONY: e2e-recr-powerpc-pcre2

e2e-mips-pcre2: $(MIPS_PCRE2)

e2e-powerpc-pcre2: $(POWERPC_PCRE2)

$(MIPS_PCRE2) $(POWERPC_PCRE2):
	$(PYTHON) $(CURDIR)/e2e/run_e2e.py --arch $(subst -,_,$(@:e2e-%=%)) $(GPU_FLAGS) $(COMPACTNESS_FLAGS)

e2e-recr-mips-pcre2:
	$(PYTHON) $(CURDIR)/e2e/run_recr_pcre2.py $(foreach arch,$(MIPS_ARCHES),--arch $(arch)) $(GPU_FLAGS)

e2e-recr-powerpc-pcre2:
	$(PYTHON) $(CURDIR)/e2e/run_recr_pcre2.py $(foreach arch,$(POWERPC_ARCHES),--arch $(arch)) $(GPU_FLAGS)

e2e-mips e2e-recr-mips:
	$(PYTHON) $(CURDIR)/e2e/run_powerpc.py --mips $(if $(filter e2e-recr-mips,$@),--recr) $(GPU_FLAGS) $(COMPACTNESS_FLAGS)

e2e-powerpc:
	$(PYTHON) $(CURDIR)/e2e/run_powerpc.py $(GPU_FLAGS) $(COMPACTNESS_FLAGS)

e2e-recr-powerpc:
	$(PYTHON) $(CURDIR)/e2e/run_powerpc.py --recr $(GPU_FLAGS) $(COMPACTNESS_FLAGS)

.PHONY: e2e-recr-arm
e2e-recr-arm:
	cd .. && $(PYTHON) -m pytest -q test/test_recr_arm.py test/isa/test_arm_profiles.py
	cd .. && $(PYTHON) -m test.e2e.audit_outlining cortex_m4 cortex_m7 cortex_m33 armv7a armv7a_thumb $(COMPACTNESS_FLAGS)

.PHONY: e2e-outline-audit
e2e-outline-audit:
	cd .. && $(PYTHON) -m test.e2e.audit_outlining $(ARCH) $(COMPACTNESS_FLAGS)

e2e-recr:
	$(PYTHON) $(CURDIR)/e2e/run_recr_pcre2.py $(if $(ARCH),--arch $(ARCH)) $(GPU_FLAGS)

.PHONY: e2e-recr-pe-marker
e2e-recr-pe-marker:
	cd .. && $(PYTHON) -m pytest -v test/e2e/pe_marker.py

.PHONY: e2e-recr-pe-hooks
e2e-recr-pe-hooks:
	cd .. && $(PYTHON) -m pytest -v test/binary/test_pe.py -k pe_hook_e2e

e2e-recr-pe:
	$(PYTHON) $(CURDIR)/e2e/run_recr_pcre2.py --arch pe-x86_64 --arch pe-x86_64-aslr --arch pe-x86_64-dll $(GPU_FLAGS)

e2e-recr-pe-cfg:
	$(PYTHON) $(CURDIR)/e2e/run_recr_pcre2.py --arch pe-x86_64-cfg $(GPU_FLAGS)

e2e-hook-audit:
	$(PYTHON) $(CURDIR)/e2e/audit_pcre2_hooks.py $(if $(ARCH),--arch $(ARCH)) $(if $(filter 1,$(REUSE_BUILDS)),--reuse-builds)

# Opt-in mutation check: flip bytes in the codezipped binaries and require the
# pcre2 suite to notice.  Needs the artifacts from `make e2e`.
e2e-mutation:
	$(CURDIR)/e2e/mutation_check.py

clean:
	rm -rf $(BUILD_DIR)
