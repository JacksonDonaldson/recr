ARCH ?= x86_64
PYTHON ?= python3

.PHONY: all variants
all:
	$(PYTHON) ../../trail.py $(ARCH) $(if $(IMAGE),--image $(IMAGE))

variants:
	$(PYTHON) ../../trail.py all $(if $(IMAGE),--image $(IMAGE))
