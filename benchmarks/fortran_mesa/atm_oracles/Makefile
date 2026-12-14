# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 surface atmosphere (`atm`) oracle generator (#161).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

MESA_DIR ?= ../../../../mesa
FC ?= gfortran
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/atm/make -I$(MESA_DIR)/kap/make -I$(MESA_DIR)/eos/make
ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_LIBS := \
	$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link) \
	$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crlibm_link) \
	$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack95_link) \
	$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack_link) \
	$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_blas_link) \
	$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_hdf5_link)
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
FC := $(MESASDK_ROOT)/bin/gfortran
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(shell mesasdk_hdf5_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

MESA_LIBS := -L$(MESA_DIR)/lib -latm -lkap -leos -lcolors -lionization -linterp_2d -lnum -lmtx -linterp_1d -lauto_diff -lchem -lmath -lutils -lconst -lforum $(SDK_LIBS)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_atm_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_atm_oracles.tsv
.PHONY: all generate run clean

all: $(BIN)

$(BIN): gen_atm_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) gen_atm_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@mkdir -p "$(dir $(abspath $(OUT)))"
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(BIN) "$(OUT)"

run: generate

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod $(BUILD_DIR)/*.smod
	rmdir $(BUILD_DIR) 2>/dev/null || true
