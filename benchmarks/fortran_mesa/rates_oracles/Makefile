# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 nuclear reaction rates (`rates`) oracle generator (#161).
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

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/rates/make -I$(MESA_DIR)/eos/make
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
FC := $(MESASDK_ROOT)/bin/gfortran
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link) $(shell mesasdk_lapack95_link) $(shell mesasdk_lapack_link) $(shell mesasdk_blas_link) $(shell mesasdk_hdf5_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

MESA_LIBS := -L$(MESA_DIR)/lib -lrates -leos -lchem -linterp_2d -lnum -lmtx -linterp_1d -lauto_diff -lmath -lutils -lconst -lforum $(SDK_LIBS)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_rates_oracles
EXT_BIN := $(BUILD_DIR)/gen_rates_extended_oracles
RP_BIN := $(BUILD_DIR)/gen_reaction_parameters_oracle
WS_BIN := $(BUILD_DIR)/gen_weaklib_setup_oracle
RX_BIN := $(BUILD_DIR)/gen_reaclib_extract_oracle
ST_BIN := $(BUILD_DIR)/gen_rates_state_oracle
SZ_BIN := $(BUILD_DIR)/gen_suzuki_tables_oracle
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_rates_oracles.tsv
EXT_OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_rates_extended_oracles.tsv
RP_OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_reaction_parameters_oracle.tsv
WS_OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_weaklib_setup_oracle.tsv
RX_OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_reaclib_extract_oracle.tsv
ST_OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_rates_state_oracle.tsv
SZ_OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_suzuki_tables_oracle.tsv
# `rates_data` fixture of the rates_state test, run through a MESA tree whose
# data/rates_data is that fixture (and data/chem_data MESA's own).
ST_FIXTURE ?= $(abspath ../../../crates/spyres-rates/tests/data/rates_state/rates_data)
ST_TREE ?= $(BUILD_DIR)/rates_state_tree
ST_CACHE ?= $(BUILD_DIR)/rates_state_cache
ifeq ($(abspath $(OUT_DIR)),$(abspath .))
ST_CACHE_OUT ?= $(ST_FIXTURE)/../mesa_cache
else
ST_CACHE_OUT ?= $(OUT_DIR)/mesa_cache
endif
# REACLIB excerpt, given relative to $(MESA_DIR)/data/rates_data (the file is opened under that directory)
RX_FILE ?= $(shell python3 -c "import os;print(os.path.relpath(os.path.abspath('../../../crates/spyres-rates/tests/data/reaclib_excerpt'), os.path.join('$(MESA_DIR)','data/rates_data')))")
RX_CACHE ?= $(BUILD_DIR)/reaclib_cache

.PHONY: all generate run clean state

all: $(BIN) $(EXT_BIN) $(RP_BIN) $(WS_BIN) $(RX_BIN) $(ST_BIN) $(SZ_BIN)

$(BIN): gen_rates_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_rates_oracles.f90 $(MESA_LIBS) -o $@

$(EXT_BIN): gen_rates_extended_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_rates_extended_oracles.f90 $(MESA_LIBS) -o $@

$(RP_BIN): gen_reaction_parameters_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_reaction_parameters_oracle.f90 $(MESA_LIBS) -o $@

$(WS_BIN): gen_weaklib_setup_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_weaklib_setup_oracle.f90 $(MESA_LIBS) -o $@

$(RX_BIN): gen_reaclib_extract_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_reaclib_extract_oracle.f90 $(MESA_LIBS) -o $@

$(ST_BIN): gen_rates_state_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_rates_state_oracle.f90 $(MESA_LIBS) -o $@

$(SZ_BIN): gen_suzuki_tables_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_suzuki_tables_oracle.f90 $(MESA_LIBS) -o $@

# Writes the oracle and copies MESA's own caches (jina_reaclib.bin,
# weakreactions.bin) next to the fixture as tests/data/rates_state/mesa_cache/.
state: $(ST_BIN)
	@mkdir -p $(ST_TREE)/data $(ST_CACHE)
	ln -sfn $(abspath $(MESA_DIR))/data/chem_data $(ST_TREE)/data/chem_data
	ln -sfn $(abspath $(MESA_DIR))/data/version_number $(ST_TREE)/data/version_number
	ln -sfn $(ST_FIXTURE) $(ST_TREE)/data/rates_data
	@mkdir -p "$(dir $(abspath $(OUT)))" "$(dir $(abspath $(EXT_OUT)))" "$(dir $(abspath $(RP_OUT)))" "$(dir $(abspath $(WS_OUT)))" "$(dir $(abspath $(RX_OUT)))" "$(dir $(abspath $(ST_OUT)))" "$(dir $(abspath $(SZ_OUT)))"
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(abspath $(ST_TREE))" MESASDK_VERSION_STR="$(SDK_VER)" $(ST_BIN) "$(ST_OUT)" "$(abspath $(ST_CACHE))"
	@mkdir -p "$(ST_CACHE_OUT)"
	cp $(ST_CACHE)/jina_reaclib.bin $(ST_CACHE)/weakreactions.bin "$(ST_CACHE_OUT)/"

generate: $(BIN) $(EXT_BIN) $(RP_BIN) $(WS_BIN) $(RX_BIN) $(ST_BIN) $(SZ_BIN) state
	@mkdir -p "$(dir $(abspath $(OUT)))" "$(dir $(abspath $(EXT_OUT)))" "$(dir $(abspath $(RP_OUT)))" "$(dir $(abspath $(WS_OUT)))" "$(dir $(abspath $(RX_OUT)))" "$(dir $(abspath $(ST_OUT)))" "$(dir $(abspath $(SZ_OUT)))"
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(BIN) "$(OUT)"
	@mkdir -p "$(dir $(abspath $(OUT)))" "$(dir $(abspath $(EXT_OUT)))" "$(dir $(abspath $(RP_OUT)))" "$(dir $(abspath $(WS_OUT)))" "$(dir $(abspath $(RX_OUT)))" "$(dir $(abspath $(ST_OUT)))" "$(dir $(abspath $(SZ_OUT)))"
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(EXT_BIN) "$(EXT_OUT)"
	@mkdir -p "$(dir $(abspath $(OUT)))" "$(dir $(abspath $(EXT_OUT)))" "$(dir $(abspath $(RP_OUT)))" "$(dir $(abspath $(WS_OUT)))" "$(dir $(abspath $(RX_OUT)))" "$(dir $(abspath $(ST_OUT)))" "$(dir $(abspath $(SZ_OUT)))"
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(RP_BIN) "$(RP_OUT)"
	@mkdir -p "$(dir $(abspath $(OUT)))" "$(dir $(abspath $(EXT_OUT)))" "$(dir $(abspath $(RP_OUT)))" "$(dir $(abspath $(WS_OUT)))" "$(dir $(abspath $(RX_OUT)))" "$(dir $(abspath $(ST_OUT)))" "$(dir $(abspath $(SZ_OUT)))"
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(WS_BIN) "$(WS_OUT)"
	@mkdir -p $(RX_CACHE)
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(RX_BIN) "$(RX_OUT)" "$(RX_FILE)" "$(abspath $(RX_CACHE))"
	@mkdir -p "$(dir $(abspath $(OUT)))" "$(dir $(abspath $(EXT_OUT)))" "$(dir $(abspath $(RP_OUT)))" "$(dir $(abspath $(WS_OUT)))" "$(dir $(abspath $(RX_OUT)))" "$(dir $(abspath $(ST_OUT)))" "$(dir $(abspath $(SZ_OUT)))"
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(SZ_BIN) "$(SZ_OUT)"

run: generate

clean:
	rm -f $(BIN) $(EXT_BIN) $(RP_BIN) $(WS_BIN) $(RX_BIN) $(ST_BIN) $(SZ_BIN) $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod
	rmdir $(BUILD_DIR) 2>/dev/null || true
