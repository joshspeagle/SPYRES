# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 Phase B Round 2-A grid oracle generator for module mtx (#1528).
# Links pristine $(MESA_DIR)/lib/libmtx.a and $(MESA_DIR)/mtx/make modules without writing to MESA_DIR.

MESA_DIR ?= ../../../../mesa
FC ?= gfortran
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -finit-real=snan -ffree-form -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

ifeq ($(wildcard $(MESA_DIR)/build/const/.*),)
MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/mtx/make
MESA_LIBS := $(MESA_DIR)/lib/libmtx.a $(MESA_DIR)/lib/libutils.a $(MESA_DIR)/lib/libconst.a
else
MESA_INCS := -I$(MESA_DIR)/build/mtx/include -I$(MESA_DIR)/build/mtx/modules \
             -I$(MESA_DIR)/build/utils/include -I$(MESA_DIR)/build/utils/modules \
             -I$(MESA_DIR)/build/const/include -I$(MESA_DIR)/build/const/modules
MESA_LIBS := $(MESA_DIR)/build/mtx/lib/libmtx.a $(MESA_DIR)/build/utils/lib/libutils.a $(MESA_DIR)/build/const/lib/libconst.a
endif

ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
SDK_LAPACK := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack_link 2>/dev/null)
SDK_BLAS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_blas_link 2>/dev/null)
SDK_CRMATH := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link 2>/dev/null)
FC := $(MESASDK_ROOT)/bin/gfortran
else
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
SDK_LAPACK := $(shell mesasdk_lapack_link 2>/dev/null)
SDK_BLAS := $(shell mesasdk_blas_link 2>/dev/null)
SDK_CRMATH := $(shell mesasdk_crmath_link 2>/dev/null)
endif

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_mtx_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_mtx_r2_oracles.tsv
OUT_ABS := $(abspath $(OUT))
OBJS := $(BUILD_DIR)/mtx_solve_inc_mod.o $(BUILD_DIR)/mtx_r2_io.o $(BUILD_DIR)/mtx_r2_cases_a.o $(BUILD_DIR)/mtx_r2_cases_b.o $(BUILD_DIR)/mtx_r2_cases_c.o

.PHONY: all generate clean

all: $(BIN)

$(BUILD_DIR)/mtx_solve_inc_mod.o: mtx_solve_inc_mod.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) -c $< -o $@

$(BUILD_DIR)/mtx_r2_io.o: mtx_r2_io.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) -c $< -o $@

$(BUILD_DIR)/mtx_r2_cases_a.o: mtx_r2_cases_a.f90 $(BUILD_DIR)/mtx_r2_io.o
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) -c $< -o $@

$(BUILD_DIR)/mtx_r2_cases_b.o: mtx_r2_cases_b.f90 $(BUILD_DIR)/mtx_r2_io.o $(BUILD_DIR)/mtx_r2_cases_a.o $(BUILD_DIR)/mtx_solve_inc_mod.o
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) -c $< -o $@

$(BUILD_DIR)/mtx_r2_cases_c.o: mtx_r2_cases_c.f90 $(BUILD_DIR)/mtx_r2_io.o $(BUILD_DIR)/mtx_r2_cases_a.o $(BUILD_DIR)/mtx_solve_inc_mod.o
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) -c $< -o $@

$(BIN): $(OBJS) gen_mtx_r2_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) \
		$(OBJS) gen_mtx_r2_oracles.f90 \
		$(MESA_LIBS) $(SDK_CRMATH) $(SDK_LAPACK) $(SDK_BLAS) -o $@

generate: $(BIN)
	@mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
		./gen_mtx_r2_oracles "$(OUT_ABS)"

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod $(BUILD_DIR)/*.data
	rmdir $(BUILD_DIR) 2>/dev/null || true
