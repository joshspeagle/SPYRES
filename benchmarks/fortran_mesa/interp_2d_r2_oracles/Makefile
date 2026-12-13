# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 interp_2d Round-2-A IEEE-754 hex oracle generator (#1589).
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

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/interp_2d/make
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
ifeq ($(origin FC),default)
FC := $(MESASDK_ROOT)/bin/gfortran
endif
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(shell mesasdk_hdf5_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

MESA_LIBS := -L$(MESA_DIR)/lib -linterp_2d -lnum -lmtx -linterp_1d -lauto_diff -lmath -lutils -lconst $(SDK_LIBS)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_interp_2d_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_interp_2d_r2_oracles.tsv
.PHONY: all generate run clean

all: $(BIN)

$(BIN): gen_interp_2d_r2_oracles.f90
	@python3 -c 'import pathlib; pathlib.Path("$(BUILD_DIR)").mkdir(parents=True, exist_ok=True)'
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) gen_interp_2d_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@mkdir -p "$(dir $(abspath $(OUT)))"
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(BIN) "$(OUT)"

run: generate

clean:
	@python3 -c 'import shutil; shutil.rmtree("$(BUILD_DIR)", ignore_errors=True)'
