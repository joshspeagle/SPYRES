# SPDX-License-Identifier: GPL-3.0-or-later
# adipls gensr oracle: driver linked against MESA 26.4.1's built libadipls.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> [BUILD=<scratch dir>]
#
# Links pristine $(MESA_DIR)/lib/libadipls.a and writes nothing under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_adipls_solver.hex
include $(MESA_DIR)/utils/makefile_header

ADIPLS_FFLAGS = -std=legacy -w
LIBS = $(MESA_LIB_DIR)/libadipls.a $(LD_FLAGS)

.PHONY: all runs clean
all: runs

$(BUILD)/adipls_solver_oracle: adipls_solver_oracle.f
	mkdir -p $(BUILD)
	$(FC) $(ADIPLS_FFLAGS) -o $@ adipls_solver_oracle.f $(LIBS)

runs: $(BUILD)/adipls_solver_oracle
	mkdir -p "$(dir $(abspath $(OUT)))"
	OMP_NUM_THREADS=1 $(BUILD)/adipls_solver_oracle "$(abspath $(OUT))"

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
