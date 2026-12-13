# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 EOS Round 2-A wide grid, regime, option-switch,
# table/cache, and edge IEEE-754 hex oracle generator (#1529, tracks #1100).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

FC = gfortran
ORACLE_FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -fopenmp -ffree-form -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/eos/make -I$(MESASDK_ROOT)/include
MESA_LIBS := $(MESA_DIR)/lib/libeos.a $(MESA_DIR)/lib/libinterp_2d.a \
	$(MESA_DIR)/lib/libnum.a $(MESA_DIR)/lib/libmtx.a \
	$(MESA_DIR)/lib/libinterp_1d.a $(MESA_DIR)/lib/libauto_diff.a \
	$(MESA_DIR)/lib/libchem.a $(MESA_DIR)/lib/libmath.a \
	$(MESA_DIR)/lib/libutils.a $(MESA_DIR)/lib/libconst.a \
	$(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) \
	$(shell mesasdk_blas_link) $(shell mesasdk_crmath_link) \
	$(shell mesasdk_crlibm_link) $(shell mesasdk_hdf5_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_eos_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_eos_r2_oracles.tsv
SCRATCH_MESA := $(BUILD_DIR)/mesa_root
SCRATCH_CACHES := $(BUILD_DIR)/caches
SCRATCH_IO := $(BUILD_DIR)/scratch_io
PYTHON ?= python3

.PHONY: all generate clean

all: $(BIN)

$(BIN): gen_eos_r2_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_eos_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@$(PYTHON) -c 'import os, pathlib, shutil; mdir = pathlib.Path("$(MESA_DIR)") / "data"; root = pathlib.Path("$(SCRATCH_MESA)") / "data"; [shutil.rmtree(p, ignore_errors=True) for p in ("$(SCRATCH_MESA)", "$(SCRATCH_CACHES)", "$(SCRATCH_IO)")]; (root / "eosDT_data" / "cache").mkdir(parents=True, exist_ok=True); (root / "eosPC_support_data" / "cache").mkdir(parents=True, exist_ok=True); pathlib.Path("$(SCRATCH_CACHES)").mkdir(parents=True, exist_ok=True); pathlib.Path("$(SCRATCH_IO)").mkdir(parents=True, exist_ok=True); [os.symlink(p, root / p.name) for p in mdir.iterdir() if p.name not in ("eosDT_data", "eosPC_support_data", "data")]; [os.symlink(p, root / "eosDT_data" / p.name) for p in (mdir / "eosDT_data").iterdir() if p.name != "cache"]; [os.symlink(p, root / "eosPC_support_data" / p.name) for p in (mdir / "eosPC_support_data").iterdir() if p.name != "cache"]; ex = mdir / "eosPC_support_data" / "cache" / "EXCOR7.bin"; ex.is_file() and shutil.copy2(ex, root / "eosPC_support_data" / "cache" / "EXCOR7.bin")'
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_DIR="$(abspath $(SCRATCH_MESA))" \
	MESA_CACHES_DIR="$(abspath $(SCRATCH_CACHES))" \
	MESASDK_VERSION_STR="$(SDK_VER)" \
	ORACLE_FFLAGS="$(ORACLE_FFLAGS)" $(BIN) "$(OUT)" "$(abspath $(SCRATCH_IO))"
	@$(PYTHON) -c 'import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ("$(SCRATCH_MESA)", "$(SCRATCH_CACHES)", "$(SCRATCH_IO)")]'

clean:
	@$(PYTHON) -c 'import pathlib, shutil; shutil.rmtree(pathlib.Path("$(BUILD_DIR)"), ignore_errors=True)'
