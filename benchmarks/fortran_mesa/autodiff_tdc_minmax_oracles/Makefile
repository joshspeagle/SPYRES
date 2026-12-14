# SPDX-License-Identifier: GPL-3.0-or-later
# auto_diff_real_tdc max/min oracle: driver linked against MESA 26.4.1's built libauto_diff.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> [BUILD=<scratch dir>]
#
# Links pristine $(MESA_DIR)/lib/libauto_diff.a and writes nothing under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_autodiff_tdc_minmax.hex
include $(MESA_DIR)/utils/makefile_header

DRIVER_FLAGS = $(FCbasic) $(FCopt) $(FCfree) -ffp-contract=off -I$(MESA_DIR)/auto_diff/make -I$(MESA_INCLUDE_DIR)
LIBS = -fopenmp -L$(MESA_LIB_DIR) -lauto_diff -lcrmath -lmath -lutils -lconst $(LD_FLAGS)

.PHONY: all runs clean
all: runs

$(BUILD)/autodiff_tdc_minmax_oracle: autodiff_tdc_minmax_oracle.f90
	mkdir -p $(BUILD)
	$(FC) $(DRIVER_FLAGS) -J$(BUILD) -o $@ autodiff_tdc_minmax_oracle.f90 $(LIBS)

runs: $(BUILD)/autodiff_tdc_minmax_oracle
	mkdir -p "$(dir $(abspath $(OUT)))"
	$(BUILD)/autodiff_tdc_minmax_oracle "$(abspath $(OUT))" $(MESA_DIR)/data/version_number

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
