# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the wide MESA 26.4.1 `net` Phase B Round 2-A parity oracle generator
# under isolated scratch data and cache directories (never touching pristine $MESA_DIR/data).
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

MESA_BASE_MODULES := \
	net rates eos kap ionization colors neu \
	interp_2d num mtx interp_1d auto_diff chem math utils const forum

ifeq ($(wildcard $(MESA_DIR)/build/const/.*),)
MESA_PRIVATE_MOD_DIRS := $(wildcard $(addsuffix /make,$(addprefix $(MESA_DIR)/,$(MESA_BASE_MODULES))))
MESA_INCS := -I$(MESA_DIR)/include $(addprefix -I,$(MESA_PRIVATE_MOD_DIRS))
MESA_LIB_PATH = $(MESA_DIR)/lib/lib$(1).a
else
MESA_INCS := $(foreach m,$(MESA_BASE_MODULES),$(if $(wildcard $(MESA_DIR)/build/$(m)),-I$(MESA_DIR)/build/$(m)/include -I$(MESA_DIR)/build/$(m)/modules))
MESA_LIB_PATH = $(MESA_DIR)/build/$(1)/lib/lib$(1).a
endif

MESA_LIBS := $(foreach m,$(MESA_BASE_MODULES),$(call MESA_LIB_PATH,$(m)))

ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)" MESASDK_MATH_SLOT="$${MESASDK_MATH_SLOT:-crmath}"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_CRMATH := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrmath -lcrlibm")
SDK_CRLIBM := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crlibm_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrlibm")
SDK_LAPACK95 := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack95_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/crmath/lib -llapack95 -ltmg -llapack -lblas")
SDK_LAPACK := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/crmath/lib -llapack -lblas")
SDK_BLAS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_blas_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/crmath/lib -lblas")
SDK_HDF5 := $(filter-out -lz,$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_hdf5_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lhdf5_fortran -lhdf5"))
SDK_LIBS := -Wl,-rpath,$(MESA_DIR)/lib -Wl,-rpath,$(MESASDK_ROOT)/lib -Wl,-rpath,$(MESASDK_ROOT)/lib64 $(SDK_CRMATH) $(SDK_CRLIBM) $(SDK_LAPACK95) $(SDK_LAPACK) $(SDK_BLAS) $(SDK_HDF5)
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
FC := $(MESASDK_ROOT)/bin/gfortran
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(filter-out -lz,$(shell mesasdk_hdf5_link))
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
SCRATCH_MESA := $(BUILD_DIR)/mesa_root
SCRATCH_CACHES := $(BUILD_DIR)/caches
BIN := $(BUILD_DIR)/gen_net_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_net_r2_oracles.tsv
DIAG_OUT ?=

.PHONY: all generate run clean

all: $(BIN)

$(BIN): gen_net_r2_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_net_r2_oracles.f90 $(MESA_LIBS) $(SDK_LIBS) -o $@

generate: $(BIN)
	@python3 -c 'import os, pathlib, shutil; \
mdir = pathlib.Path(os.environ["MESA_DIR"]) / "data"; \
wd = pathlib.Path(os.environ["MESA_DIR"]) / "star" / "test_suite" / "wd_aic"; \
root = pathlib.Path("$(SCRATCH_MESA)") / "data"; \
caches = pathlib.Path("$(SCRATCH_CACHES)"); \
shutil.rmtree("$(SCRATCH_MESA)", ignore_errors=True); \
shutil.rmtree("$(SCRATCH_CACHES)", ignore_errors=True); \
root.mkdir(parents=True, exist_ok=True); \
[os.symlink(p, root / p.name) for p in mdir.iterdir() if p.name not in ("eosPC_support_data", "rates_data")]; \
pc = root / "eosPC_support_data"; (pc / "cache").mkdir(parents=True, exist_ok=True); \
excor = mdir / "eosPC_support_data" / "EXCOR7.data"; \
(os.symlink(excor, pc / "EXCOR7.data") if excor.exists() else None); \
exbin = mdir / "eosPC_support_data" / "cache" / "EXCOR7.bin"; \
(os.symlink(exbin, pc / "cache" / "EXCOR7.bin") if exbin.exists() else None); \
rd = root / "rates_data"; (rd / "cache").mkdir(parents=True, exist_ok=True); \
[os.symlink(p, rd / p.name) for p in (mdir / "rates_data").iterdir() if p.name != "cache"]; \
wd_dst = pathlib.Path("$(SCRATCH_MESA)") / "wd_aic"; wd_dst.mkdir(parents=True, exist_ok=True); \
[os.symlink(wd / f, wd_dst / f) for f in ("aic.states", "aic.transitions") if (wd / f).exists()]; \
[caches.joinpath(d).mkdir(parents=True, exist_ok=True) for d in ("eosDT_cache", "kap_cache", "ionization_cache", "rates_cache")]'
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_CACHES_DIR="$(SCRATCH_CACHES)" ORACLE_DATA_DIR="$(SCRATCH_MESA)" \
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	ORACLE_FFLAGS="$(FFLAGS)" $(BIN) "$(OUT)" "$(DIAG_OUT)"

run: generate

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod $(DIAG_OUT)
	@python3 -c 'import pathlib, shutil; \
[shutil.rmtree(p, ignore_errors=True) for p in (pathlib.Path("$(SCRATCH_MESA)"), pathlib.Path("$(SCRATCH_CACHES)"), pathlib.Path("$(BUILD_DIR)"))]'
