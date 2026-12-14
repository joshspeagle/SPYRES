# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the MESA 26.4.1 'hu' OP mono radiative-acceleration reference
# (#286, P4).
#
# Prerequisites:
#   - `MESASDK_ROOT` initialized (`source $MESASDK_ROOT/bin/mesasdk_init.sh`)
#   - `MESA_DIR` pointing to a built MESA release 26.4.1 tree
#   - `MONO_DIR` pointing to the `OP4STARS_1.3/mono` directory
#   - `ARCHIVE` (optional) pointing to OP4STARS_1.3.tar.xz, for its SHA-256
#   - `CACHE` (optional) the op_mono_data_cache_filename handed to op_dload;
#     the default, inside a directory that does not exist, makes op_dload
#     load the text data and neither read nor write a cache
#
# The compile flags and the link line come from MESA's own
# utils/makefile_header (FCbasic, FCopenmp, FCopt, FCfree; USE_CRMATH = YES),
# so the driver uses the built tree's libkap.a and libstar.a.

MESA_DIR ?= ../../../../mesa
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD_DIR ?= build
BIN := $(BUILD_DIR)/gen_hu_radacc_oracle
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_hu_radacc_reference.tsv
MODEL ?= $(MESA_DIR)/star/test_suite/radiative_levitation/sdb.mod
CACHE ?= $(BUILD_DIR)/no-such-dir/op_mono_cache.bin
SDK_VER := $(shell mesasdk_version 2>/dev/null || echo unknown)

# diffusion_procs is in the star module: its private .mod files and the star
# link line.
STAR_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/star/make
STAR_LIBS := $(LOAD_MESA_STAR)

.PHONY: all calls generate

all: $(BIN)

$(BIN): gen_hu_radacc_oracle.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FCbasic) $(FCopenmp) $(FCopt) $(FCfree) $(STAR_INCS) -J$(BUILD_DIR) $< $(STAR_LIBS) -o $@

calls:
	python make_calls.py "$(MODEL)" calls.tsv

generate: $(BIN)
	@test -n "$(MONO_DIR)" || (echo "set MONO_DIR" >&2; exit 1)
	MESA_DIR="$(MESA_DIR)" MESASDK_VERSION_STR="$(SDK_VER)" \
	OP4STARS_ARCHIVE_SHA256="$$(test -n "$(ARCHIVE)" && sha256sum "$(ARCHIVE)" | cut -d' ' -f1)" \
	SDB_MOD_SHA256="$$(sha256sum "$(MODEL)" | cut -d' ' -f1)" \
	OMP_NUM_THREADS=2 $(BIN) "$(MONO_DIR)" "$(CACHE)" "$(MODEL)" calls.tsv "$(OUT)" > $(BUILD_DIR)/stdout.txt
