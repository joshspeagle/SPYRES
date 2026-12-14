# SPDX-License-Identifier: GPL-3.0-or-later
# NM_simplex and mod_random oracle: driver linked against MESA 26.4.1's built
# libnum.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> [BUILD=<scratch dir>]
#
# Writes nothing under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT_PREFIX ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_simplex
include $(MESA_DIR)/utils/makefile_header

RUNS = rosen2_plain wood_ars er_ars quad_power_half rosen2_retry rosen2_stop \
       quant_shrink_fail quant_shrink quant_ars rosen2_restart rosen2_nan_f rosen2_nan_x random
DRIVER_FLAGS = $(FCbasic) $(FCopt) $(FCfree) -ffp-contract=off -I$(MESA_INCLUDE_DIR)
LIBS = -fopenmp -L$(MESA_LIB_DIR) -lnum $(LOAD_MATRIX) -lauto_diff $(LD_FLAGS)

.PHONY: all runs clean
all: runs

$(BUILD)/simplex_oracle: simplex_oracle.f90
	mkdir -p $(BUILD)
	$(FC) $(DRIVER_FLAGS) -I$(MESA_DIR)/num/make -J$(BUILD) -o $@ simplex_oracle.f90 $(LIBS)

runs: $(BUILD)/simplex_oracle
	mkdir -p "$(dir $(abspath $(OUT_PREFIX)_dummy))"
	for r in $(RUNS); do \
	   $(BUILD)/simplex_oracle $$r "$(abspath $(OUT_PREFIX)_$$r.hex)" $(MESA_DIR)/data/version_number || exit 1; \
	done

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
