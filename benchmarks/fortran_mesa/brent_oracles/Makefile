# SPDX-License-Identifier: GPL-3.0-or-later
# brent_safe_zero oracle: driver linked against MESA 26.4.1's built libnum.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> [BUILD=<scratch dir>]
#
# Links the pristine $(MESA_DIR)/lib/libnum.a and writes nothing under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_brent_safe_zero.hex
include $(MESA_DIR)/utils/makefile_header

DRIVER_FLAGS = $(FCbasic) $(FCopt) $(FCfree) -ffp-contract=off -I$(MESA_INCLUDE_DIR)
LIBS = -fopenmp -L$(MESA_LIB_DIR) -lnum $(LOAD_MATRIX) -lauto_diff $(LD_FLAGS)

.PHONY: all runs clean
all: runs

$(BUILD)/brent_safe_zero_oracle: brent_safe_zero_oracle.f90
	mkdir -p $(BUILD)
	$(FC) $(DRIVER_FLAGS) -J$(BUILD) -o $@ brent_safe_zero_oracle.f90 $(LIBS)

runs: $(BUILD)/brent_safe_zero_oracle
	mkdir -p "$(dir $(abspath $(OUT)))"
	$(BUILD)/brent_safe_zero_oracle "$(abspath $(OUT))" $(MESA_DIR)/data/version_number

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
