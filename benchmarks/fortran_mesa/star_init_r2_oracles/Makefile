# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 star__init Round-2 oracle driver (#1590).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

MESA_DIR ?= ../../../../mesa
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-line-length-none -finit-real=snan

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

ifeq ($(origin FC),default)
ifdef MESASDK_ROOT
FC := $(MESASDK_ROOT)/bin/gfortran
else
FC := gfortran
endif
endif

MESA_BASE_MODULES := \
	atm net rates kap eos colors ionization turb neu \
	interp_2d num mtx interp_1d auto_diff chem math utils const forum

MESA_STAR_MODS := star star_data gyre gyre_mesa $(MESA_BASE_MODULES)

ifeq ($(wildcard $(MESA_DIR)/build/const/.*),)
MESA_PRIVATE_MOD_DIRS := $(wildcard $(addsuffix /make,$(addprefix $(MESA_DIR)/,$(MESA_STAR_MODS))))
MESA_INCS := -I$(MESA_DIR)/include $(addprefix -I,$(MESA_PRIVATE_MOD_DIRS))
MESA_LIB_PATH = $(MESA_DIR)/lib/lib$(1).a
else
MESA_INCS := $(foreach m,$(MESA_STAR_MODS),$(if $(wildcard $(MESA_DIR)/build/$(m)),-I$(MESA_DIR)/build/$(m)/include -I$(MESA_DIR)/build/$(m)/modules))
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
SDK_LIBS := -Wl,-rpath,$(MESASDK_ROOT)/lib -Wl,-rpath,$(MESASDK_ROOT)/lib64 $(SDK_CRMATH) $(SDK_CRLIBM) $(SDK_LAPACK95) $(SDK_LAPACK) $(SDK_BLAS) $(SDK_HDF5) $(SDK_PGPLOT) -lz
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(filter-out -lz,$(shell mesasdk_hdf5_link)) $(filter-out -lz,$(shell mesasdk_pgplot_link)) -lz
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(abspath $(BUILD_DIR))/gen_star_init_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_star_init_r2_oracles.tsv
SCRATCH_MESA := $(abspath $(BUILD_DIR))/m
SCRATCH_CACHES := $(abspath $(BUILD_DIR))/c
SCRATCH_RUN := $(abspath $(BUILD_DIR))/r
EFFECTIVE_CACHES := $(if $(MESA_CACHES_DIR),$(MESA_CACHES_DIR),$(SCRATCH_CACHES))

.PHONY: all compile generate run clean

all: compile

compile: $(BIN)

$(BIN): gen_star_init_r2_oracles.f90 mass_utils_eps_cases.inc mesh_cases.inc init_models_cases.inc adjust_xyz_net_cases.inc remove_shells_cases.inc set_flags_cases.inc relax_support_cases.inc
	@python3 -c 'import pathlib; pathlib.Path("$(BUILD_DIR)").mkdir(parents=True, exist_ok=True)'
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) gen_star_init_r2_oracles.f90 $(MESA_STAR_LIBS) $(SDK_LIBS) -o $@

generate: $(BIN)
	@MESA_DIR="$(MESA_DIR)" python3 -c 'import os, pathlib, shutil; mdir = pathlib.Path(os.environ["MESA_DIR"]); root = pathlib.Path("$(SCRATCH_MESA)"); caches = pathlib.Path("$(EFFECTIVE_CACHES)"); rdir = pathlib.Path("$(SCRATCH_RUN)"); shutil.rmtree(root, ignore_errors=True); root.mkdir(parents=True, exist_ok=True); [os.symlink(p, root / p.name) for p in mdir.iterdir() if p.name != "data"]; droot = root / "data"; droot.mkdir(parents=True, exist_ok=True); [os.symlink(p, droot / p.name) for p in (mdir / "data").iterdir() if not p.is_dir() or p.is_symlink()]; [((droot / d.name / "cache").mkdir(parents=True, exist_ok=True), [os.symlink(s, droot / d.name / s.name) for s in d.iterdir() if s.name != "cache"]) for d in (mdir / "data").iterdir() if d.is_dir() and not d.is_symlink()]; [caches.joinpath(d).mkdir(parents=True, exist_ok=True) for d in ("eosDT_cache", "kap_cache", "ionization_cache", "rates_cache", "colors_cache")]; shutil.rmtree(rdir, ignore_errors=True); rdir.mkdir(parents=True, exist_ok=True)' && \
	cd "$(SCRATCH_RUN)" && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_CACHES_DIR="$(EFFECTIVE_CACHES)" MESA_DIR="$(SCRATCH_MESA)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" "$(BIN)" "$(abspath $(OUT))" "$(SCRATCH_RUN)"

run: generate

clean:
	@python3 -c 'import pathlib, shutil; p = pathlib.Path("$(BUILD_DIR)"); shutil.rmtree(p) if p.exists() else None'
