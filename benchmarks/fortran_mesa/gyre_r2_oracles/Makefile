# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 GYRE 8.1 R2 oracle generator (#1572, tracks
# #170 and #1100).
#
# Prerequisites:
#   - `MESASDK_ROOT` set to MESA SDK x86_64-linux-26.6.1 (or `gfortran` and
#     the `mesasdk_*_link` scripts in PATH)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree (USE_GYRE = YES)
#
# The driver reads only committed inputs (`cases.tsv`, `fixtures/`) and the
# MESA libraries and modules; it never writes inside `$(MESA_DIR)`.
#
# Compile flags follow MESA's test programs for GYRE (utils/makefile_header
# FCbasic and FCopenmp, as in ../gyre_oracles/Makefile).

MESA_DIR ?= ../../../../mesa
ifeq ($(origin FC), default)
ifdef MESASDK_ROOT
FC := $(MESASDK_ROOT)/bin/gfortran
else
FC := gfortran
endif
endif

ORACLE_FFLAGS ?= -Wno-uninitialized -fno-range-check -fprotect-parens -fno-sign-zero -finit-real=snan -fopenmp -O2 -ffp-contract=off -ffree-form -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/gyre/gyre/build
ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)" MESASDK_MATH_SLOT=crmath
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_LIBS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack95_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_blas_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_hdf5_link)
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(shell mesasdk_hdf5_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

MESA_LIBS := -L$(MESA_DIR)/lib -lgyre_mesa -lgyre -lforum -lconst -lmath -lutils $(SDK_LIBS)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_gyre_r2_oracles
CASES ?= cases.tsv
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_gyre_r2_oracles.tsv
.PHONY: all generate run clean

all: $(BIN)

$(BIN): gen_gyre_r2_oracles.f90
	@python3 -c "import os; os.makedirs('$(BUILD_DIR)', exist_ok=True)"
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_gyre_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@mkdir -p "$(dir $(abspath $(OUT)))"
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(BIN) "$(CASES)" "$(OUT)" > /dev/null

run: generate

clean:
	@python3 -c "import shutil; shutil.rmtree('$(BUILD_DIR)', ignore_errors=True)"
