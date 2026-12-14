# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 utils Round-2 IEEE-754 hex/byte oracle generator (#1530).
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
BIN := $(BUILD_DIR)/gen_utils_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_utils_r2_oracles.tsv
.PHONY: all generate clean

all: $(BIN)

$(BIN): gen_utils_r2_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(ORACLE_FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_utils_r2_oracles.f90 $(MESA_LIBS) -o $@

generate: $(BIN)
	@bash -c 'set -e; \
	  mkdir -p $(BUILD_DIR)/fs_sandbox $(BUILD_DIR)/sdk_fake/bin $(BUILD_DIR)/sdk_quoted/bin; \
	  printf "%s\n" "#!/bin/sh" "# 2" "# 3" "# 4" "echo \"x86_64-linux-26.6.1\"" > $(BUILD_DIR)/sdk_fake/bin/mesasdk_version; \
	  printf "%s\n" "#!/bin/sh" "# 2" "# 3" "# 4" "echo \"  x86-64\"\"linux\"\"-26.6.1  \"" > $(BUILD_DIR)/sdk_quoted/bin/mesasdk_version; \
	  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(BIN) main "$(OUT)"; \
	  env -u MESASDK_VERSION -u MESASDK_ROOT $(BIN) sdk sdk_missing_both "$(OUT)"; \
	  env -u MESASDK_ROOT MESASDK_VERSION="env_fallback_ver" $(BIN) sdk sdk_env_only "$(OUT)"; \
	  env MESASDK_VERSION="ignored" MESASDK_ROOT="   " $(BIN) sdk sdk_empty_root "$(OUT)"; \
	  env MESASDK_VERSION="ignored" MESASDK_ROOT="$(BUILD_DIR)/sdk_fake   " $(BIN) sdk sdk_root_file "$(OUT)"; \
	  env MESASDK_VERSION="ignored" MESASDK_ROOT="$(BUILD_DIR)/sdk_quoted" $(BIN) sdk sdk_root_quotes "$(OUT)"; \
	  for sub in err_mkdir err_mv err_cp_src err_cp_dest; do \
	    rc=0; $(BIN) $$sub > "$(BUILD_DIR)/$$sub.log" 2>&1 || rc=$$?; \
	    $(BIN) record_err $$sub $$rc "$(BUILD_DIR)/$$sub.log" "$(OUT)"; \
	  done'

clean:
	@python3 -c 'import shutil; shutil.rmtree("$(BUILD_DIR)", ignore_errors=True)'
