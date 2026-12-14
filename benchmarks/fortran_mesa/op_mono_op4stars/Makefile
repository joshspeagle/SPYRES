# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 OP4STARS loader reference (#286).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree
#   - `MONO_DIR` pointing to the `OP4STARS_1.3/mono` directory
#   - `ARCHIVE` (optional) pointing to OP4STARS_1.3.tar.xz, for its SHA-256
#   - `CACHE` (optional) the op_mono_data_cache_filename handed to op_dload;
#     the default, inside a directory that does not exist, makes op_dload
#     load the text data and neither read nor write a cache

MESA_DIR ?= ../../../../mesa
# Make's built-in default for FC is f77, which `?=` would keep.
ifeq ($(origin FC),default)
FC := gfortran
endif
# MESA's compile flags (utils/makefile_header: FCbasic2, FCfree, FCopt, and
# FCopenmp, which libkap.a needs for op_dload's `!$omp critical`).
FFLAGS ?= -fprotect-parens -fno-sign-zero -finit-real=snan -fno-range-check -O2 -ftree-vectorize -ffree-form -ffree-line-length-none -fopenmp

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_op4stars_oracle
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_op4stars_reference.tsv
CACHE ?= $(BUILD_DIR)/no-such-dir/op_mono_cache.bin
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)

# op_load and op_def are private to kap; their .mod files are in kap/make of a
# built tree. op_load calls math_lib (crmath), which needs utils, const and
# the SDK's crmath/crlibm (`mesasdk_crmath_link`).
MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/kap/make
MESA_LIBS := $(MESA_DIR)/lib/libkap.a $(MESA_DIR)/lib/libmath.a \
             $(MESA_DIR)/lib/libutils.a $(MESA_DIR)/lib/libconst.a \
             $(shell mesasdk_crmath_link)

.PHONY: all generate

all: $(BIN)

$(BIN): gen_op4stars_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -J$(BUILD_DIR) $< $(MESA_LIBS) -o $@

generate: $(BIN)
	@test -n "$(MONO_DIR)" || (echo "set MONO_DIR" >&2; exit 1)
	MESASDK_VERSION_STR="$(SDK_VER)" \
	OP4STARS_ARCHIVE_SHA256="$$(test -n "$(ARCHIVE)" && sha256sum "$(ARCHIVE)" | cut -d' ' -f1)" \
	$(BIN) "$(MONO_DIR)" "$(CACHE)" points.tsv synthetic_list.txt "$(OUT)"
