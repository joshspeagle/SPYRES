# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 Mombarg master-grid loader reference (#286).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree
#   - `MASTER_GRID` pointing to OP_mono_master_grid_MESA_emesh.txt

MESA_DIR ?= ../../../../mesa
# Make's built-in default for FC is f77, which `?=` would keep; the recipe
# must use the SDK gfortran that built the MESA 26.4.1 reference.
ifeq ($(origin FC),default)
FC := gfortran
endif
# MESA's compile flags (utils/makefile_header: FCbasic2, FCfree, FCopt).
FFLAGS ?= -fprotect-parens -fno-sign-zero -finit-real=snan -fno-range-check -O2 -ftree-vectorize -ffree-form -ffree-line-length-none

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_master_grid_oracle
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_master_grid_reference.tsv
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)

# op_load_master is private to kap; its .mod is in kap/make of a built tree.
MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/kap/make
MESA_LIBS := $(MESA_DIR)/lib/libkap.a $(MESA_DIR)/lib/libconst.a

.PHONY: all generate clean

all: $(BIN)

$(BIN): gen_master_grid_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) $< $(MESA_LIBS) -o $@

generate: $(BIN)
	@test -n "$(MASTER_GRID)" || (echo "set MASTER_GRID" >&2; exit 1)
	MESASDK_VERSION_STR="$(SDK_VER)" \
	MASTER_GRID_SHA256="$$(sha256sum "$(MASTER_GRID)" | cut -d' ' -f1)" \
	$(BIN) "$(MASTER_GRID)" points.tsv synthetic_fields.txt "$(OUT)"

clean:
	rm -f $(BIN)
