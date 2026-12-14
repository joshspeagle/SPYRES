# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 EOS parity (#1161) hex oracle driver.
#
# Requirements:
#   - MESASDK_ROOT initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - MESA_DIR pointing to a built MESA release 26.4.1 tree

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_eos_parity_1161_oracles
SRC := gen_eos_parity_1161_oracles.f90
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_eos_parity_1161_oracles.tsv
ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif
ifeq ($(strip $(MESASDK_ROOT)),)
$(error MESASDK_ROOT must be set to an initialized MESA SDK installation)
endif

ifeq ($(origin FC),default)
FC := $(MESASDK_ROOT)/bin/gfortran
endif
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -fopenmp

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/eos/make -I$(MESASDK_ROOT)/include
MESA_LIBS := $(MESA_DIR)/lib/libeos.a $(MESA_DIR)/lib/libinterp_2d.a \
	$(MESA_DIR)/lib/libnum.a $(MESA_DIR)/lib/libmtx.a \
	$(MESA_DIR)/lib/libinterp_1d.a $(MESA_DIR)/lib/libauto_diff.a \
	$(MESA_DIR)/lib/libchem.a $(MESA_DIR)/lib/libmath.a \
	$(MESA_DIR)/lib/libutils.a $(MESA_DIR)/lib/libconst.a

SDK_CRMATH := $(shell $(MESASDK_ROOT)/bin/mesasdk_crmath_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrmath -lcrlibm")
SDK_LAPACK := $(shell $(MESASDK_ROOT)/bin/mesasdk_lapack_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/default/lib -llapack -lblas")
SDK_BLAS := $(shell $(MESASDK_ROOT)/bin/mesasdk_blas_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/default/lib -lblas")
SDK_LIBS := $(SDK_CRMATH) $(SDK_LAPACK) $(SDK_BLAS) -lm

SDK_VER := $(shell cat $(MESASDK_ROOT)/etc/mesasdk-version 2>/dev/null || basename $$(readlink -f $(MESASDK_ROOT)) 2>/dev/null || echo unknown)

.PHONY: all compile generate clean

all: compile

compile: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BIN): $(SRC) | $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) $(SRC) $(MESA_LIBS) $(SDK_LIBS) -o $@

generate: $(BIN)
	@mkdir -p "$(dir $(abspath $(OUT)))"
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" $(BIN) "$(OUT)"

clean:
	rm -f $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod $(BUILD_DIR)/*.smod $(BUILD_DIR)/*.data $(BUILD_DIR)/*.bin $(BIN)
	-rmdir $(BUILD_DIR) 2>/dev/null || true
	-rmdir .mesa_temp_cache/eosDT_cache .mesa_temp_cache 2>/dev/null || true
