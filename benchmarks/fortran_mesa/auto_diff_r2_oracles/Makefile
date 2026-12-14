# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run MESA 26.4.1 auto_diff Round-2 IEEE-754 hex oracle generators.
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

FC = gfortran
ORACLE_FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -fopenmp -ffree-form -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/auto_diff/make -I$(MESASDK_ROOT)/include
MESA_LIBS := $(MESA_DIR)/lib/libauto_diff.a $(MESA_DIR)/lib/libmath.a \
	$(MESA_DIR)/lib/libutils.a $(MESA_DIR)/lib/libconst.a \
	$(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
COMMON_SRC := auto_diff_r2_common.f90
COMMON_OBJ := $(BUILD_DIR)/auto_diff_r2_common.o
BIN_AD := $(BUILD_DIR)/gen_auto_diff_r2_oracles
BIN_TDC := $(BUILD_DIR)/gen_auto_diff_tdc_r2_oracles
OUT_AD ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_auto_diff_r2_oracles.tsv
OUT_TDC ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_auto_diff_tdc_r2_oracles.tsv
SCRATCH_CACHES := $(abspath $(BUILD_DIR))/caches

.PHONY: all generate clean

all: $(BIN_AD) $(BIN_TDC)

$(COMMON_OBJ): $(COMMON_SRC)
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) -c $(COMMON_SRC) -o $@

$(BIN_AD): gen_auto_diff_r2_oracles.f90 $(COMMON_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) $(COMMON_OBJ) gen_auto_diff_r2_oracles.f90 $(MESA_LIBS) -o $@

$(BIN_TDC): gen_auto_diff_tdc_r2_oracles.f90 $(COMMON_OBJ)
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) $(COMMON_OBJ) gen_auto_diff_tdc_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN_AD) $(BIN_TDC)
	@python3 -c 'import pathlib; pathlib.Path("$(SCRATCH_CACHES)").mkdir(parents=True, exist_ok=True)'
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_CACHES_DIR="$(SCRATCH_CACHES)" \
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	ORACLE_FFLAGS="$(ORACLE_FFLAGS)" $(BIN_AD) "$(OUT_AD)"
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_CACHES_DIR="$(SCRATCH_CACHES)" \
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	ORACLE_FFLAGS="$(ORACLE_FFLAGS)" $(BIN_TDC) "$(OUT_TDC)"

clean:
	@python3 -c 'import shutil; shutil.rmtree("$(BUILD_DIR)", ignore_errors=True)'
