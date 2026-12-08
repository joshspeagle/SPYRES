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

BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_eos_r2_oracles
OUT ?= mesa_26_4_1_eos_r2_oracles.tsv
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
	@$(PYTHON) -c 'import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ("$(SCRATCH_MESA)", "$(SCRATCH_CACHES)", "$(SCRATCH_IO)")]'
	@mkdir -p $(SCRATCH_MESA)/data/eosDT_data/cache $(SCRATCH_MESA)/data/eosPC_support_data/cache $(SCRATCH_CACHES) $(SCRATCH_IO)
	@for p in "$(MESA_DIR)"/data/*; do \
		base=$$(basename "$$p"); \
		if [ "$$base" != "eosDT_data" ] && [ "$$base" != "eosPC_support_data" ] && [ "$$base" != "data" ]; then \
			ln -s "$$p" "$(SCRATCH_MESA)/data/$$base"; \
		fi; \
	done
	@for p in "$(MESA_DIR)"/data/eosDT_data/*; do \
		base=$$(basename "$$p"); \
		if [ "$$base" != "cache" ]; then \
			ln -s "$$p" "$(SCRATCH_MESA)/data/eosDT_data/$$base"; \
		fi; \
	done
	@for p in "$(MESA_DIR)"/data/eosPC_support_data/*; do \
		base=$$(basename "$$p"); \
		if [ "$$base" != "cache" ]; then \
			ln -s "$$p" "$(SCRATCH_MESA)/data/eosPC_support_data/$$base"; \
		fi; \
	done
	@if [ -f "$(MESA_DIR)/data/eosPC_support_data/cache/EXCOR7.bin" ]; then \
		cp -p "$(MESA_DIR)/data/eosPC_support_data/cache/EXCOR7.bin" "$(SCRATCH_MESA)/data/eosPC_support_data/cache/EXCOR7.bin"; \
	fi
	OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_TEMP_CACHES_DISABLE=1 \
	MESA_DIR="$(abspath $(SCRATCH_MESA))" \
	MESA_CACHES_DIR="$(abspath $(SCRATCH_CACHES))" \
	MESASDK_VERSION_STR="$(SDK_VER)" \
	ORACLE_FFLAGS="$(ORACLE_FFLAGS)" $(BIN) "$(OUT)" "$(abspath $(SCRATCH_IO))"
	@$(PYTHON) -c 'import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ("$(SCRATCH_MESA)", "$(SCRATCH_CACHES)", "$(SCRATCH_IO)")]'

clean:
	@$(PYTHON) -c 'import pathlib, shutil; shutil.rmtree(pathlib.Path("$(BUILD_DIR)"), ignore_errors=True)'
