# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 surface atmosphere (`atm`) Round-2 oracle driver (#1557).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

MESA_DIR ?= ../../../../mesa
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-form -ffree-line-length-none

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
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(shell mesasdk_hdf5_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

MESA_LIBS := -L$(MESA_DIR)/lib -latm -lkap -leos -lcolors -lionization -linterp_2d -lnum -lmtx -linterp_1d -lauto_diff -lchem -lmath -lutils -lconst -lforum $(SDK_LIBS)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_atm_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_atm_r2_oracles.tsv
SCRATCH_MESA := $(abspath $(BUILD_DIR))/mesa_root
SCRATCH_CACHES := $(abspath $(BUILD_DIR))/caches
SYNTH_DATA := $(abspath $(BUILD_DIR))/synth_data

.PHONY: all compile generate run clean

all: compile

compile: $(BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BIN): gen_atm_r2_oracles.f90 | $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) gen_atm_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@python3 -c 'import os, pathlib, shutil; mdir = pathlib.Path(os.environ["MESA_DIR"]) / "data"; root = pathlib.Path("$(SCRATCH_MESA)") / "data"; caches = pathlib.Path("$(SCRATCH_CACHES)"); shutil.rmtree("$(SCRATCH_MESA)", ignore_errors=True); root.mkdir(parents=True, exist_ok=True); [os.symlink(p, root / p.name) for p in mdir.iterdir() if not p.is_dir() or p.is_symlink()]; [((root / d.name / "cache").mkdir(parents=True, exist_ok=True), [os.symlink(s, root / d.name / s.name) for s in d.iterdir() if s.name != "cache"]) for d in mdir.iterdir() if d.is_dir() and not d.is_symlink()]; shutil.rmtree(caches, ignore_errors=True); [caches.joinpath(d).mkdir(parents=True, exist_ok=True) for d in ("eosDT_cache", "kap_cache", "ionization_cache", "rates_cache")]; shutil.rmtree("$(SYNTH_DATA)", ignore_errors=True); pathlib.Path("$(SYNTH_DATA)/atm_data").mkdir(parents=True, exist_ok=True)' && \
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 MESA_CACHES_DIR="$(SCRATCH_CACHES)" MESA_DIR="$(SCRATCH_MESA)" MESASDK_VERSION_STR="$(SDK_VER)" ORACLE_FFLAGS="$(FFLAGS)" $(BIN) "$(OUT)" "$(SYNTH_DATA)"

run: generate

clean:
	python3 -c 'import pathlib, shutil; p = pathlib.Path("$(BUILD_DIR)"); shutil.rmtree(p) if p.exists() else None'
