# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 rates Round-2 grid & edge IEEE-754 hex oracle generator.
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

FC = gfortran
ORACLE_FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -fopenmp -ffree-form -ffree-line-length-none

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/rates/make -I$(MESASDK_ROOT)/include
MESA_LIBS := $(MESA_DIR)/lib/librates.a $(MESA_DIR)/lib/libeos.a \
	$(MESA_DIR)/lib/libinterp_2d.a $(MESA_DIR)/lib/libnum.a \
	$(MESA_DIR)/lib/libmtx.a $(MESA_DIR)/lib/libinterp_1d.a \
	$(MESA_DIR)/lib/libauto_diff.a $(MESA_DIR)/lib/libforum.a \
	$(MESA_DIR)/lib/libchem.a \
	$(MESA_DIR)/lib/libmath.a $(MESA_DIR)/lib/libutils.a \
	$(MESA_DIR)/lib/libconst.a \
	$(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) \
	$(shell mesasdk_blas_link) $(shell mesasdk_crmath_link) \
	$(shell mesasdk_crlibm_link) $(shell mesasdk_hdf5_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_rates_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_rates_r2_oracles.tsv
SCRATCH_MESA := $(abspath $(BUILD_DIR))/mesa_root
SCRATCH_CACHES := $(abspath $(BUILD_DIR))/caches

.PHONY: all generate clean

all: $(BIN)

$(BIN): gen_rates_r2_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_rates_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@python3 -c 'import os, pathlib, shutil; mdir = pathlib.Path(os.environ["MESA_DIR"]); root = pathlib.Path("$(SCRATCH_MESA)"); caches = pathlib.Path("$(SCRATCH_CACHES)"); shutil.rmtree(root, ignore_errors=True); (root / "data").mkdir(parents=True, exist_ok=True); [os.symlink(p, root / "data" / p.name) for p in (mdir / "data").iterdir() if p.name not in ("rates_data", "eosPC_support_data")]; rd = root / "data" / "rates_data"; rd.mkdir(parents=True, exist_ok=True); [os.symlink(p, rd / p.name) for p in (mdir / "data" / "rates_data").iterdir() if p.name != "cache"]; (rd / "cache").mkdir(parents=True, exist_ok=True); pc = root / "data" / "eosPC_support_data"; (pc / "cache").mkdir(parents=True, exist_ok=True); os.symlink(mdir / "data" / "eosPC_support_data" / "EXCOR7.data", pc / "EXCOR7.data"); os.symlink(mdir / "data" / "eosPC_support_data" / "cache" / "EXCOR7.bin", pc / "cache" / "EXCOR7.bin"); os.symlink(mdir / "star", root / "star"); [caches.joinpath(d).mkdir(parents=True, exist_ok=True) for d in ("eosDT_cache", "kap_cache", "ionization_cache", "rates_cache")]'
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_CACHES_DIR="$(SCRATCH_CACHES)" ORACLE_DATA_DIR="$(SCRATCH_MESA)" \
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	ORACLE_FFLAGS="$(ORACLE_FFLAGS)" $(BIN) "$(OUT)"

clean:
	@python3 -c 'import shutil; shutil.rmtree("$(BUILD_DIR)", ignore_errors=True)'
