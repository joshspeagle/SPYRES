# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 Mombarg OP mono opacity references (#286, P2).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree
#   - `MASTER_GRID` pointing to OP_mono_master_grid_MESA_emesh.txt
#
# The compile flags and the link lines come from MESA's own
# utils/makefile_header (FCbasic, FCopenmp, FCopt, FCfree; USE_CRMATH = YES
# exports MESASDK_MATH_SLOT = crmath, so the SDK LAPACK and BLAS are the ones
# MESA links libkap and libstar with).

MESA_DIR ?= ../../../../mesa
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_mombarg_kap_oracle
BIN_GET_KAP := $(BUILD_DIR)/gen_get_kap_oracle
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_mombarg_kap_reference.tsv
OUT_GET_KAP ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_get_kap_mombarg_reference.tsv
MODEL ?= $(MESA_DIR)/star/test_suite/1.4M_ms_op_mono/standard_1.4M_XC_0.5.mod
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/kap/make
MESA_LIBS := -L$(MESA_DIR)/lib -lkap -lchem $(LOAD_MESA_NUMERICS_INT) \
	$(LOAD_MESA_NUMERICS_EXT)
# get_kap is in the star module: its private .mod files and the star link line.
STAR_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/star/make
STAR_LIBS := $(LOAD_MESA_STAR)

.PHONY: all calls generate generate-get-kap

all: $(BIN) $(BIN_GET_KAP)

$(BIN): gen_mombarg_kap_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FCbasic) $(FCopenmp) $(FCopt) $(FCfree) $(MESA_INCS) -J$(BUILD_DIR) $< $(MESA_LIBS) -o $@

$(BIN_GET_KAP): gen_get_kap_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FCbasic) $(FCopenmp) $(FCopt) $(FCfree) $(STAR_INCS) -J$(BUILD_DIR) $< $(STAR_LIBS) -o $@

calls:
	python make_calls.py "$(MODEL)" calls.tsv

generate: $(BIN)
	@test -n "$(MASTER_GRID)" || (echo "set MASTER_GRID" >&2; exit 1)
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	MASTER_GRID_SHA256="$$(sha256sum "$(MASTER_GRID)" | cut -d' ' -f1)" \
	OMP_NUM_THREADS=2 $(BIN) "$(MASTER_GRID)" calls.tsv "$(OUT)"

generate-get-kap: $(BIN_GET_KAP)
	@test -n "$(MASTER_GRID)" || (echo "set MASTER_GRID" >&2; exit 1)
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	MASTER_GRID_SHA256="$$(sha256sum "$(MASTER_GRID)" | cut -d' ' -f1)" \
	OMP_NUM_THREADS=2 $(BIN_GET_KAP) "$(MASTER_GRID)" calls.tsv inlist_kap "$(OUT_GET_KAP)"
