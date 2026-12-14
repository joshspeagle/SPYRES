# Build and run the ZGEHRD / ZHSEQR (ZLAQR0) reference-record generator (#170).
#
#   make MESA_DIR=<built MESA 26.4.1> OUT_DIR=<scratch> generate
#
# Links the MESA SDK crmath-slot LAPACK and BLAS exactly as gyre_g2_vectors does.

MESA_DIR ?= $(HOME)/mesa-26.04.1
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .
BUILD_DIR ?= $(OUT_DIR)
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
ifeq ($(abspath $(OUT_DIR)),$(abspath .))
VECTORS ?= ../../../crates/spyres-gyre/tests/data/mesa_$(RELEASE_SLUG)_gyre_lapack_zeig_oracles.tsv
else
VECTORS ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_gyre_lapack_zeig_oracles.tsv
endif

$(BUILD_DIR)/gen_gyre_lapack_zeig_oracles : gen_gyre_lapack_zeig_oracles.f90
	mkdir -p "$(BUILD_DIR)"
	gfortran -O2 -J$(BUILD_DIR) -o $@ $< $(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)

generate : $(BUILD_DIR)/gen_gyre_lapack_zeig_oracles
	mkdir -p "$(BUILD_DIR)" "$(dir $(abspath $(VECTORS)))"
	$(BUILD_DIR)/gen_gyre_lapack_zeig_oracles $(BUILD_DIR)/zeig.tsv
	cp $(BUILD_DIR)/zeig.tsv "$(abspath $(VECTORS))"

.PHONY: generate
