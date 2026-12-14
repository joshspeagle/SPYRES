# SPDX-License-Identifier: GPL-3.0-or-later
# GYRE TAR (tar_eigen_m, tar_fit_m, CRMATH atan) oracle: driver linked against MESA 26.4.1's
# built libgyre.a.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<built MESA 26.4.1> BUILD=<scratch dir> generate
#
# Links pristine $(MESA_DIR)/gyre/gyre/build/libgyre.a and writes nothing
# under MESA_DIR. The driver is compiled with GYRE's flags minus
# -ffpe-trap, so rows that overflow or produce NaN run to completion.

MESA_DIR ?= $(HOME)/mesa-26.04.1
GYRE_BUILD ?= $(MESA_DIR)/gyre/gyre/build
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
include $(MESA_DIR)/utils/makefile_header

DRIVER_FFLAGS = -std=f2018 -fmax-errors=25 -O2 -fno-backtrace -fopenmp -ffp-contract=off
INCLUDES = -I$(GYRE_BUILD) -I$(MESA_INCLUDE_DIR)
LIBS = $(GYRE_BUILD)/libgyre.a -L$(MESA_LIB_DIR) $(LOAD_MESA_NUMERICS) $(LD_FLAGS)
ORACLE ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_gyre_tar.hex

.PHONY: generate clean

$(BUILD)/gen_gyre_tar_oracle: gen_gyre_tar_oracle.f90
	python3 -c "import pathlib; pathlib.Path('$(BUILD)').mkdir(parents=True, exist_ok=True)"
	$(FC) $(DRIVER_FFLAGS) $(INCLUDES) -J$(BUILD) -o $@ gen_gyre_tar_oracle.f90 $(LIBS)

generate: $(BUILD)/gen_gyre_tar_oracle
	mkdir -p "$(dir $(abspath $(ORACLE)))"
	OMP_NUM_THREADS=1 $(BUILD)/gen_gyre_tar_oracle "$(abspath $(ORACLE))" $(MESA_DIR)/data/version_number $(GYRE_BUILD)/../data/tar/tar_fit.m+1.k+0.h5

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
