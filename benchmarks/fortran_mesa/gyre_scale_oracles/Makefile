# SPDX-License-Identifier: GPL-3.0-or-later
# gyre scale_ oracle: driver linked against MESA 26.4.1's built libgyre.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> [BUILD=<scratch dir>]
#
# Links pristine $(MESA_DIR)/gyre/gyre/build/libgyre.a and writes nothing
# under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
GYRE_BUILD ?= $(MESA_DIR)/gyre/gyre/build
BUILD ?= build
include $(MESA_DIR)/utils/makefile_header

GYRE_FFLAGS = -std=f2018 -finit-real=snan -fmax-errors=25 -fPIC \
   -ffpe-trap=invalid,overflow,zero -O2 -fno-backtrace -fopenmp -ffp-contract=off
INCLUDES = -I$(GYRE_BUILD) -I$(MESA_INCLUDE_DIR)
LIBS = $(GYRE_BUILD)/libgyre.a -L$(MESA_LIB_DIR) $(LOAD_MESA_NUMERICS) $(LD_FLAGS)

.PHONY: all runs clean
all: runs

$(BUILD)/gyre_scale_oracle: gyre_scale_oracle.f90
	mkdir -p $(BUILD)
	$(FC) $(GYRE_FFLAGS) $(INCLUDES) -J$(BUILD) -o $@ gyre_scale_oracle.f90 $(LIBS)

runs: $(BUILD)/gyre_scale_oracle
	OMP_NUM_THREADS=1 $(BUILD)/gyre_scale_oracle mesa_26_4_1_gyre_scale.hex $(MESA_DIR)/data/version_number

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
