# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 RSP split-step and internal-relax oracle
# generator (Refs #1785, Refs #1786).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree
#
# Links the pristine `libstar.a` and its dependencies; writes nothing under
# `MESA_DIR`.

MESA_DIR ?= ../../../../mesa
FC ?= gfortran
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_BASE_MODULES := \
	atm net rates kap eos colors ionization turb neu \
	interp_2d num mtx interp_1d auto_diff chem math utils const forum

MESA_STAR_MODS := star star_data gyre gyre_mesa $(MESA_BASE_MODULES)

ifeq ($(wildcard $(MESA_DIR)/build/const/.*),)
MESA_PRIVATE_MOD_DIRS := $(wildcard $(addsuffix /make,$(addprefix $(MESA_DIR)/,$(MESA_STAR_MODS))))
MESA_INCS := -I$(MESA_DIR)/include $(addprefix -I,$(MESA_PRIVATE_MOD_DIRS)) -I$(MESA_DIR)/star/job
MESA_LIB_PATH = $(MESA_DIR)/lib/lib$(1).a
else
MESA_INCS := $(foreach m,$(MESA_STAR_MODS),$(if $(wildcard $(MESA_DIR)/build/$(m)),-I$(MESA_DIR)/build/$(m)/include -I$(MESA_DIR)/build/$(m)/modules)) -I$(MESA_DIR)/star/job
MESA_LIB_PATH = $(firstword $(wildcard $(MESA_DIR)/build/$(1)/lib/lib$(1).a $(MESA_DIR)/build/gyre/lib/lib$(1).a) $(MESA_DIR)/build/$(1)/lib/lib$(1).a)
endif

MESA_STAR_LIBS := \
	$(call MESA_LIB_PATH,star) \
	$(call MESA_LIB_PATH,star_data) \
	$(call MESA_LIB_PATH,gyre_mesa) \
	$(call MESA_LIB_PATH,gyre) \
	$(foreach m,$(MESA_BASE_MODULES),$(call MESA_LIB_PATH,$(m)))

ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)" MESASDK_MATH_SLOT="$${MESASDK_MATH_SLOT:-crmath}"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_CRMATH := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrmath -lcrlibm")
SDK_CRLIBM := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crlibm_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrlibm")
SDK_LAPACK95 := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack95_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/crmath/lib -llapack95 -ltmg -llapack -lblas")
SDK_LAPACK := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/crmath/lib -llapack -lblas")
SDK_BLAS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_blas_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/crmath/lib -lblas")
SDK_HDF5 := $(filter-out -lz,$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_hdf5_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lhdf5_fortran -lhdf5"))
SDK_PGPLOT := $(filter-out -lz,$(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_pgplot_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lpgplot"))
SDK_LIBS := -Wl,-rpath,$(MESASDK_ROOT)/lib -Wl,-rpath,$(MESASDK_ROOT)/lib64 $(SDK_CRMATH) $(SDK_CRLIBM) $(SDK_LAPACK95) $(SDK_LAPACK) $(SDK_BLAS) $(SDK_HDF5) $(SDK_PGPLOT)
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
FC := $(MESASDK_ROOT)/bin/gfortran
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(filter-out -lz,$(shell mesasdk_hdf5_link)) $(filter-out -lz,$(shell mesasdk_pgplot_link))
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_rsp_step_relax
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_rsp_step_relax.tsv
SRCS := gen_rsp_step_relax.f90
PHOTO_SRC := ../../../crates/spyres-star/tests/data/mesa_26_4_1_photos/rsp_BEP_x255
SCRATCH_MESA := $(abspath $(BUILD_DIR))/mesa_root
SCRATCH_CACHES := $(abspath $(BUILD_DIR))/caches
SCRATCH_WORK := $(abspath $(BUILD_DIR))/work

.PHONY: all generate run clean

all: $(BIN)

$(BIN): $(SRCS)
	@python3 -c "import os; os.makedirs('$(BUILD_DIR)', exist_ok=True)"
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_rsp_step_relax.f90 $(MESA_STAR_LIBS) $(SDK_LIBS) -o $@

generate: $(BIN)
	@python3 -c 'import os, pathlib, shutil; mroot = pathlib.Path(os.environ["MESA_DIR"]); sroot = pathlib.Path("$(SCRATCH_MESA)"); mdir = mroot / "data"; root = sroot / "data"; caches = pathlib.Path("$(SCRATCH_CACHES)"); work = pathlib.Path("$(SCRATCH_WORK)"); shutil.rmtree(sroot, ignore_errors=True); sroot.mkdir(parents=True, exist_ok=True); [os.symlink(p, sroot / p.name) for p in mroot.iterdir() if p.name != "data"]; root.mkdir(parents=True, exist_ok=True); [os.symlink(p, root / p.name) for p in mdir.iterdir() if not p.is_dir() or p.is_symlink()]; [((root / d.name / "cache").mkdir(parents=True, exist_ok=True), [os.symlink(s, root / d.name / s.name) for s in d.iterdir() if s.name != "cache"]) for d in mdir.iterdir() if d.is_dir() and not d.is_symlink()]; shutil.rmtree(caches, ignore_errors=True); [caches.joinpath(d).mkdir(parents=True, exist_ok=True) for d in ("eosDT_cache", "kap_cache", "ionization_cache", "rates_cache")]; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True, exist_ok=True); work.joinpath("LOGS").mkdir(parents=True, exist_ok=True); work.joinpath("photos").mkdir(parents=True, exist_ok=True); shutil.copy2("$(PHOTO_SRC)", work / "saved_photo")'
	cd "$(SCRATCH_WORK)" && ORACLE_CASE=rsp_part1_part2_pick ORACLE_APPEND=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 MESA_CACHES_DIR="$(SCRATCH_CACHES)" MESA_DIR="$(SCRATCH_MESA)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" ORACLE_OUT="$(abspath $(OUT))" "$(abspath $(BIN))"
	cd "$(SCRATCH_WORK)" && ORACLE_CASE=rsp_relax_num_steps ORACLE_APPEND=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 MESA_CACHES_DIR="$(SCRATCH_CACHES)" MESA_DIR="$(SCRATCH_MESA)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" ORACLE_OUT="$(abspath $(OUT))" "$(abspath $(BIN))"
	cd "$(SCRATCH_WORK)" && ORACLE_CASE=rsp_relax_to_limit_no_restore ORACLE_APPEND=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 MESA_CACHES_DIR="$(SCRATCH_CACHES)" MESA_DIR="$(SCRATCH_MESA)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" ORACLE_OUT="$(abspath $(OUT))" "$(abspath $(BIN))"
	cd "$(SCRATCH_WORK)" && ORACLE_CASE=rsp_relax_l_center ORACLE_APPEND=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 MESA_CACHES_DIR="$(SCRATCH_CACHES)" MESA_DIR="$(SCRATCH_MESA)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" ORACLE_OUT="$(abspath $(OUT))" "$(abspath $(BIN))"

run: generate

clean:
	@python3 -c 'import pathlib, shutil; p = pathlib.Path("$(BUILD_DIR)"); shutil.rmtree(p) if p.exists() else None'
