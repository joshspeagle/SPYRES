# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 forum hdf5io_t oracle for spyres-hdf5.
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree (libforum.a)
#
# The fixtures are written by scripts/data/make_hdf5_fixtures.py (h5py).

FC = gfortran
ORACLE_FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-form -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_INCS := -I$(MESA_DIR)/include -I$(MESASDK_ROOT)/include
MESA_LIBS := $(MESA_DIR)/lib/libforum.a $(shell mesasdk_hdf5_link)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_hdf5io_oracles
FIXTURES ?= ../../../crates/spyres-hdf5/tests/data
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_hdf5io_oracles.tsv
.PHONY: all generate clean

all: $(BIN)

$(BIN): gen_hdf5io_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_hdf5io_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@mkdir -p "$(dir $(abspath $(OUT)))"
	$(BIN) "$(FIXTURES)" "$(OUT)"

clean:
	rm -f $(BIN)
