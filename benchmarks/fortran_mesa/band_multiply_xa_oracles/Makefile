# SPDX-License-Identifier: GPL-3.0-or-later
# band_multiply_xa oracle: driver linked against MESA 26.4.1's built libmtx.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> [BUILD=<scratch dir>]
#
# Links pristine $(MESA_DIR)/lib/libmtx.a and writes nothing under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_band_multiply_xa.hex
include $(MESA_DIR)/utils/makefile_header

DRIVER_FLAGS = $(FCbasic) $(FCopt) $(FCfree) -ffp-contract=off -I$(MESA_INCLUDE_DIR)
LIBS = -fopenmp -L$(MESA_LIB_DIR) $(LOAD_MATRIX) $(LD_FLAGS)

.PHONY: all runs clean
all: runs

$(BUILD)/band_multiply_xa_oracle: band_multiply_xa_oracle.f90
	mkdir -p $(BUILD)
	$(FC) $(DRIVER_FLAGS) -J$(BUILD) -o $@ band_multiply_xa_oracle.f90 $(LIBS)

runs: $(BUILD)/band_multiply_xa_oracle
	mkdir -p "$(dir $(abspath $(OUT)))"
	$(BUILD)/band_multiply_xa_oracle "$(abspath $(OUT))" $(MESA_DIR)/data/version_number

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
