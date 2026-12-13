# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 R2 wide-grid/edge ionization oracle generator (#1559, #1100).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

FC ?= gfortran
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-form -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif
ifeq ($(strip $(MESASDK_ROOT)),)
$(error MESASDK_ROOT must be set to an initialized MESA SDK installation)
endif

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/ionization/make -I$(MESASDK_ROOT)/include
ifeq ($(origin FC),default)
FC := $(MESASDK_ROOT)/bin/gfortran
endif
SDK_LIBS := $(shell $(MESASDK_ROOT)/bin/mesasdk_crmath_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrmath -lcrlibm") \
	$(shell $(MESASDK_ROOT)/bin/mesasdk_lapack_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/default/lib -llapack -lblas") \
	$(shell $(MESASDK_ROOT)/bin/mesasdk_blas_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/default/lib -lblas") \
	-lm
SDK_VER := $(shell cat $(MESASDK_ROOT)/etc/mesasdk-version 2>/dev/null || basename $$(readlink -f $(MESASDK_ROOT)) 2>/dev/null || echo unknown)

MESA_LIBS := $(MESA_DIR)/lib/libionization.a $(MESA_DIR)/lib/libinterp_2d.a \
	$(MESA_DIR)/lib/libinterp_1d.a $(MESA_DIR)/lib/libauto_diff.a \
	$(MESA_DIR)/lib/libnum.a $(MESA_DIR)/lib/libmtx.a \
	$(MESA_DIR)/lib/libmath.a $(MESA_DIR)/lib/libutils.a \
	$(MESA_DIR)/lib/libconst.a $(SDK_LIBS)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
SCRATCH_DIR := $(BUILD_DIR)/scratch
EFF_CACHES_DIR := $(if $(strip $(MESA_CACHES_DIR)),$(MESA_CACHES_DIR),$(abspath $(SCRATCH_DIR))/caches)
BIN := $(BUILD_DIR)/gen_ionization_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_ionization_r2_oracles.tsv
.PHONY: all compile generate run clean

all: compile

compile: $(BIN)

$(BIN): gen_ionization_r2_oracles.f90
	@python3 -c "import pathlib; pathlib.Path('$(BUILD_DIR)').mkdir(parents=True, exist_ok=True)"
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_ionization_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@python3 -c "import pathlib; [pathlib.Path('$(SCRATCH_DIR)/' + d).mkdir(parents=True, exist_ok=True) for d in ('caches', 'ion_cache', 'ion_syn/ionization_data', 'ion_syn_cache', 'fe56_syn/ionization_data')]"
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_CACHES_DIR="$(EFF_CACHES_DIR)" \
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" \
	$(BIN) "$(OUT)" "$(SCRATCH_DIR)"

run: generate

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD_DIR)'); shutil.rmtree(p) if p.exists() else None"
	python3 -c "import pathlib, shutil; p = pathlib.Path('.mesa_temp_cache'); shutil.rmtree(p) if p.exists() else None"
