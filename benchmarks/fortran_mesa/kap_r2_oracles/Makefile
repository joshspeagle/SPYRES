# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 kap Round 2 wide grid oracle driver in isolation.

MESA_DIR ?=
MESASDK_ROOT ?=
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_kap_r2_oracles.tsv
FC := $(MESASDK_ROOT)/bin/gfortran
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off \
	-fprotect-parens -fno-sign-zero -fno-range-check -fopenmp

INCLUDES := -I$(MESA_DIR)/include -I$(MESA_DIR)/kap/make -I$(MESASDK_ROOT)/include -Ibuild -Jbuild
MESA_LIBS := \
	$(MESA_DIR)/lib/libkap.a \
	$(MESA_DIR)/lib/libeos.a \
	$(MESA_DIR)/lib/libinterp_2d.a \
	$(MESA_DIR)/lib/libnum.a \
	$(MESA_DIR)/lib/libmtx.a \
	$(MESA_DIR)/lib/libinterp_1d.a \
	$(MESA_DIR)/lib/libauto_diff.a \
	$(MESA_DIR)/lib/libchem.a \
	$(MESA_DIR)/lib/libmath.a \
	$(MESA_DIR)/lib/libutils.a \
	$(MESA_DIR)/lib/libconst.a \
	$(MESA_DIR)/lib/libforum.a

SDK_CRMATH := $(shell $(MESASDK_ROOT)/bin/mesasdk_crmath_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lcrmath -lcrlibm")
SDK_HDF5 := $(shell $(MESASDK_ROOT)/bin/mesasdk_hdf5_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/lib -lhdf5_fortran -lhdf5 -lz")
SDK_LAPACK := $(shell $(MESASDK_ROOT)/bin/mesasdk_lapack_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/default/lib -llapack -lblas")
SDK_BLAS := $(shell $(MESASDK_ROOT)/bin/mesasdk_blas_link 2>/dev/null || echo "-L$(MESASDK_ROOT)/math-slots/default/lib -lblas")
SDK_LIBS := $(SDK_CRMATH) $(SDK_HDF5) $(SDK_LAPACK) $(SDK_BLAS) -lm

SRC := gen_kap_r2_oracles.f90
BIN := build/gen_kap_r2_oracles
SCRATCH_MESA := $(abspath build/mesa_root)
SCRATCH_CACHES := $(abspath build/caches)
SCRATCH_CTRL := $(abspath build/ctrl_tmp)

SDK_VER := $(shell cat $(MESASDK_ROOT)/etc/mesasdk-version 2>/dev/null || $(FC) --version 2>/dev/null | head -n 1)
ORACLE_FFLAGS := $(strip $(FFLAGS))

.PHONY: all generate clean

all: $(BIN)

$(BIN): $(SRC)
	@test -n "$(MESA_DIR)" || (echo "Set MESA_DIR to your MESA 26.4.1 root" >&2; exit 1)
	@test -n "$(MESASDK_ROOT)" || (echo "Set MESASDK_ROOT to your MESA SDK root" >&2; exit 1)
	@mkdir -p build
	$(FC) $(FFLAGS) $(INCLUDES) $(SRC) $(MESA_LIBS) $(SDK_LIBS) -o $(BIN)

generate: $(BIN)
	@python3 -c 'import os, pathlib, shutil; mdir = pathlib.Path(os.environ["MESA_DIR"]) / "data"; root = pathlib.Path("$(SCRATCH_MESA)") / "data"; caches = pathlib.Path("$(SCRATCH_CACHES)"); ctrl = pathlib.Path("$(SCRATCH_CTRL)"); shutil.rmtree("$(SCRATCH_MESA)", ignore_errors=True); shutil.rmtree(caches, ignore_errors=True); shutil.rmtree(ctrl, ignore_errors=True); root.mkdir(parents=True, exist_ok=True); [os.symlink(p, root / p.name) for p in mdir.iterdir() if p.name != "kap_data"]; kd = root / "kap_data"; kd.mkdir(parents=True, exist_ok=True); (kd / "cache").mkdir(parents=True, exist_ok=True); [os.symlink(p, kd / p.name) for p in (mdir / "kap_data").iterdir() if p.name != "cache"]; [caches.joinpath(d).mkdir(parents=True, exist_ok=True) for d in ("eosDT_cache", "kap_cache", "ionization_cache", "rates_cache")]; ctrl.mkdir(parents=True, exist_ok=True)'
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_CACHES_DIR="$(SCRATCH_CACHES)" MESA_DATA_DIR="$(SCRATCH_MESA)/data" \
	ORACLE_DATA_DIR="$(SCRATCH_MESA)" ORACLE_CTRL_DIR="$(SCRATCH_CTRL)" \
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	ORACLE_FFLAGS="$(ORACLE_FFLAGS)" $(BIN) "$(OUT)"

clean:
	@python3 -c 'import shutil; shutil.rmtree("build", ignore_errors=True)'
