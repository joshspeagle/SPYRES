# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 chem parity oracle generator (#1249).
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

MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/chem/make
ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_LIBS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crlibm_link)
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
FC := $(MESASDK_ROOT)/bin/gfortran
else
SDK_LIBS := $(shell mesasdk_crmath_link) $(shell mesasdk_crlibm_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

MESA_LIBS := -L$(MESA_DIR)/lib -lchem -lmath -lutils -lconst $(SDK_LIBS)

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
SCRATCH_DATA := $(BUILD_DIR)/scratch_mesa
BIN := $(BUILD_DIR)/gen_chem_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_chem_oracles.tsv
.PHONY: all generate run clean

all: $(BIN)

$(BIN): gen_chem_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_chem_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@mkdir -p $(SCRATCH_DATA)/chem_data
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(BIN) "$(OUT)" "$(SCRATCH_DATA)"

run: generate

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD_DIR)'); shutil.rmtree(p) if p.exists() else None"
