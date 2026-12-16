# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the standalone gfortran namelist section probe (#562).
# No MESA library is linked: the oracle is libgfortran's list-directed
# namelist reader built with MESA 26.4.1's Fortran flags.

FC = gfortran
ifdef MESASDK_ROOT
FC := $(MESASDK_ROOT)/bin/gfortran
endif
FFLAGS ?= -O2 -ftree-vectorize -fno-range-check -fprotect-parens -fno-sign-zero -finit-real=snan -std=f2008 -ffree-line-length-none

OUT_DIR ?= .
OUT_ABS := $(abspath $(OUT_DIR))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/probe_namelist_sections

.PHONY: all run check clean

all: $(BIN)

$(BIN): probe_namelist_sections.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) -J$(BUILD_DIR) $< -o $@

run: $(BIN)
	@mkdir -p "$(OUT_ABS)"
	$(BIN) > "$(OUT_ABS)/expected_output.txt"

check: $(BIN)
	$(BIN) | cmp - "$(OUT_ABS)/expected_output.txt"

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.mod
	rmdir $(BUILD_DIR) 2>/dev/null || true
