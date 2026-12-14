# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 wide math R2 oracle generator (#1555).

MESA_DIR ?= ../../../../mesa
FC ?= gfortran
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -std=f2008

ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must be set to a built MESA 26.4.1 checkout)
endif

ifeq ($(wildcard $(MESA_DIR)/build/const/.*),)
MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/math/make -I$(MESA_DIR)/utils/make
MESA_LIBS := $(MESA_DIR)/lib/libmath.a $(MESA_DIR)/lib/libutils.a $(MESA_DIR)/lib/libconst.a
else
MESA_INCS := -I$(MESA_DIR)/build/math/include -I$(MESA_DIR)/build/math/modules \
             -I$(MESA_DIR)/build/utils/include -I$(MESA_DIR)/build/utils/modules \
             -I$(MESA_DIR)/build/const/include -I$(MESA_DIR)/build/const/modules
MESA_LIBS := $(MESA_DIR)/build/math/lib/libmath.a $(MESA_DIR)/build/utils/lib/libutils.a $(MESA_DIR)/build/const/lib/libconst.a
endif

ifdef MESASDK_ROOT
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)"
MESA_INCS += -I$(MESASDK_ROOT)/include
SDK_CRMATH_LIBS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link)
SDK_CRLIBM_LIBS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crlibm_link)
SDK_VER := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_version 2>/dev/null || echo unknown)
ifeq ($(origin FC),default)
FC := $(MESASDK_ROOT)/bin/gfortran
endif
else
SDK_CRMATH_LIBS := $(shell mesasdk_crmath_link)
SDK_CRLIBM_LIBS := $(shell mesasdk_crlibm_link)
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)
endif

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_math_r2_oracles
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_math_r2_oracles.tsv
.PHONY: all generate clean

all: $(BIN)

$(BIN): gen_math_r2_oracles.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) gen_math_r2_oracles.f90 $(MESA_LIBS) $(SDK_CRMATH_LIBS) $(SDK_CRLIBM_LIBS) -o $@

generate: $(BIN)
	@mkdir -p "$(dir $(abspath $(OUT)))"
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" $(BIN) "$(OUT)"

clean:
	rm -f $(BIN) $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod $(BUILD_DIR)/*.gcno $(BUILD_DIR)/*.gcda
	rmdir $(BUILD_DIR) 2>/dev/null || true
