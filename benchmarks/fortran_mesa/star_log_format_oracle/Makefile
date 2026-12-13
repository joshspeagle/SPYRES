# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the gfortran oracle for the default star history and profile
# column formats (star/defaults/controls.defaults, #1024). No MESA library is linked: the
# oracle is the compiler's formatted output, built with the flags MESA 26.4.1
# compiles star with (utils/makefile_header:131-132, 158).

FC = gfortran
ifdef MESASDK_ROOT
FC := $(MESASDK_ROOT)/bin/gfortran
endif
FFLAGS ?= -O2 -ftree-vectorize -fno-range-check -fprotect-parens -fno-sign-zero -finit-real=snan -std=f2008 -ffree-line-length-none

OUT_DIR ?= .
OUT_ABS := $(abspath $(OUT_DIR))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_star_log_format_oracle

.PHONY: all run check clean

all: $(BIN)

$(BIN): gen_star_log_format_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) -J$(BUILD_DIR) $< -o $@

run: $(BIN)
	@mkdir -p "$(OUT_ABS)"
	$(BIN) > "$(OUT_ABS)/expected.txt"

check: $(BIN)
	$(BIN) | cmp - "$(OUT_ABS)/expected.txt"

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.mod
	rmdir $(BUILD_DIR) 2>/dev/null || true
