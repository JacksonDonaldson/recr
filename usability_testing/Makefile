PYTHON ?= python3
AGENTS := $(shell $(PYTHON) -c 'import run; print(*run.AGENTS)')
TESTS := $(notdir $(patsubst %/prompt.txt,%,$(wildcard tests/*/prompt.txt)))
TRIALS := $(foreach agent,$(AGENTS),$(addprefix $(agent)/,$(TESTS)))

ifeq ($(strip $(AGENTS)),)
$(error Could not load agents from run.py)
endif
ifeq ($(strip $(TESTS)),)
$(error No tests found)
endif

# Keep running independent trials after a failure. Each guest can use 6 GiB.
MAKEFLAGS += -k
ifeq ($(filter -j%,$(MAKEFLAGS)),)
MAKEFLAGS += -j12
endif

.PHONY: help all $(TESTS) $(AGENTS) $(TRIALS)
help:
	@echo "Choose a test, an agent, or all. Live trials incur OpenRouter charges."
	@echo "Tests:  $(TESTS)"
	@echo "Agents: $(AGENTS)"

all: $(TESTS)
$(TESTS): %: $(addsuffix /%,$(AGENTS))
$(AGENTS): %: $(addprefix %/,$(TESTS))

$(TRIALS):
	$(PYTHON) run.py --agent $(@D) --test $(@F)
