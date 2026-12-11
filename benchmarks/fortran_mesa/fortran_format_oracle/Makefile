# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the gfortran Fortran edit-descriptor oracle for the history writers
# (binary/private/binary_history.f90:138-140, 430-437). No MESA library is linked: the
# oracle is the compiler's formatted output, built with the flags MESA 26.4.1
# compiles star with (utils/makefile_header:131-132, 158).

FC = gfortran
ifdef MESASDK_ROOT
FC := $(MESASDK_ROOT)/bin/gfortran
endif
FFLAGS ?= -O2 -ftree-vectorize -fno-range-check -fprotect-parens -fno-sign-zero -finit-real=snan -std=f2008 -ffree-line-length-none

BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_fortran_format_oracle
DT_BIN := $(BUILD_DIR)/dt_intrinsic_error

.PHONY: all run check clean

all: $(BIN) $(DT_BIN)

$(BIN): gen_fortran_format_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) -J$(BUILD_DIR) $< -o $@

$(DT_BIN): dt_intrinsic_error.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) -J$(BUILD_DIR) $< -o $@

# Each DT run must stop with a nonzero status; its runtime-error line is kept.
define dt_rows
	for k in r i a; do \
	  if $(DT_BIN) $$k > /dev/null 2> $(BUILD_DIR)/dt_$$k.err; then exit 1; fi; \
	  printf '%s ' $$k; grep '^Fortran runtime error:' $(BUILD_DIR)/dt_$$k.err; \
	done
endef

run: $(BIN) $(DT_BIN)
	$(BIN) > expected.txt
	{ $(dt_rows); } > expected_dt_error.txt

check: $(BIN) $(DT_BIN)
	$(BIN) | cmp - expected.txt
	{ $(dt_rows); } | cmp - expected_dt_error.txt

clean:
	rm -f $(BIN) $(DT_BIN) $(BUILD_DIR)/*.mod $(BUILD_DIR)/*.err
	rmdir $(BUILD_DIR) 2>/dev/null || true
