# SPDX-License-Identifier: GPL-3.0-or-later
# star #1177 parity oracle: driver linked against MESA 26.4.1's built libstar.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> [BUILD=<scratch dir>]
#
# Links pristine $(MESA_DIR)/lib/libstar.a and writes nothing under MESA_DIR.

MESA_DIR ?= ../../../../mesa
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_star_1177.hex
include $(MESA_DIR)/utils/makefile_header

DRIVER_FLAGS = $(FCbasic) $(FCopt) $(FCfree) -ffp-contract=off -I$(MESA_DIR)/star/make -I$(MESA_INCLUDE_DIR)
LIBS = -fopenmp $(LOAD_MESA_STAR) $(LD_FLAGS)

.PHONY: all runs clean
all: runs

$(BUILD)/star_1177_oracle: star_1177_oracle.f90
	mkdir -p $(BUILD)
	$(FC) $(DRIVER_FLAGS) -J$(BUILD) -o $@ star_1177_oracle.f90 $(LIBS)

runs: $(BUILD)/star_1177_oracle
	mkdir -p "$(dir $(abspath $(OUT)))"
	OMP_NUM_THREADS=1 $(BUILD)/star_1177_oracle "$(abspath $(OUT))" $(MESA_DIR)/data/version_number

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
