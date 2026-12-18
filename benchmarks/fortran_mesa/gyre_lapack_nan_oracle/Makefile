# Build and run the GYRE LAPACK/BLAS NaN and special-value oracle (#1455, #1976, #1981).
#
#   make MESA_DIR=<built MESA 26.4.1> OUT_DIR=<scratch> generate
#
# Links the MESA SDK crmath-slot LAPACK and BLAS exactly as
# gyre_lapack_misc_oracles does.

MESA_DIR ?= $(HOME)/mesa-26.04.1
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .
BUILD_DIR ?= $(OUT_DIR)
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
ifeq ($(abspath $(OUT_DIR)),$(abspath .))
VECTORS ?= ../../../crates/spyres-gyre/tests/data/mesa_$(RELEASE_SLUG)_gyre_lapack_nan_rows.tsv
else
VECTORS ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_gyre_lapack_nan_rows.tsv
endif

$(BUILD_DIR)/gen_gyre_lapack_nan_oracle : gen_gyre_lapack_nan_oracle.f90
	mkdir -p "$(BUILD_DIR)"
	gfortran -O2 -J$(BUILD_DIR) -o $@ $< $(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)

generate : $(BUILD_DIR)/gen_gyre_lapack_nan_oracle
	mkdir -p "$(BUILD_DIR)" "$(dir $(abspath $(VECTORS)))"
	$(BUILD_DIR)/gen_gyre_lapack_nan_oracle $(BUILD_DIR)/lapack_nan.tsv
	cp $(BUILD_DIR)/lapack_nan.tsv "$(abspath $(VECTORS))"

.PHONY: generate
