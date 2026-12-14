# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 utils_lib formatted file writer byte oracle generator (#1157).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree

MESA_DIR ?= ../../../../mesa
ORACLE_FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-form -ffree-line-length-none -std=f2008

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

ifeq ($(wildcard $(MESA_DIR)/build/const/.*),)
MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/utils/make
MESA_LIBS := $(MESA_DIR)/lib/libutils.a $(MESA_DIR)/lib/libconst.a
else
MESA_INCS := -I$(MESA_DIR)/build/utils/include -I$(MESA_DIR)/build/utils/modules \
             -I$(MESA_DIR)/build/const/include -I$(MESA_DIR)/build/const/modules
MESA_LIBS := $(MESA_DIR)/build/utils/lib/libutils.a $(MESA_DIR)/build/const/lib/libconst.a
endif

ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
ifeq ($(origin FC),default)
FC := $(MESASDK_ROOT)/bin/gfortran
endif
else
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
ifeq ($(origin FC),default)
FC := gfortran
endif
endif

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_utils_append_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_utils_append_oracles.tsv
.PHONY: all generate clean

all: $(BIN)

$(BIN): gen_utils_append_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_utils_append_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@mkdir -p $(BUILD_DIR)
	OMP_NUM_THREADS=1 $(BIN) "$(OUT)"

clean:
	@python3 -c 'import shutil; shutil.rmtree("$(BUILD_DIR)", ignore_errors=True)'
