# Build and run the GYRE G4 complex LAPACK/BLAS vector generator (#170).
#
#   make MESA_DIR=<built MESA 26.4.1> OUT_DIR=<scratch> TAPS_DIR=<G0 oracle data> generate
#
# The generator links the MESA SDK x86_64-linux-26.6.1 LAPACK and BLAS that
# MESA's makefile_header selects (USE_CRMATH = YES exports
# MESASDK_MATH_SLOT = crmath, so mesasdk_lapack_link and mesasdk_blas_link
# resolve to the crmath math slot), exactly as libgyre is linked into MESA.

MESA_DIR ?= $(HOME)/mesa-26.04.1
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .
BUILD_DIR ?= $(OUT_DIR)
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
TAPS_DIR ?= ../gyre_oracles/data
ifeq ($(abspath $(OUT_DIR)),$(abspath .))
VECTORS ?= ../../../crates/spyres-gyre/tests/data/mesa_$(RELEASE_SLUG)_gyre_g4_vectors.tsv
else
VECTORS ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_gyre_g4_vectors.tsv
endif

$(BUILD_DIR)/gen_gyre_g4_vectors : gen_gyre_g4_vectors.f90
	mkdir -p "$(BUILD_DIR)"
	gfortran -O2 -J$(BUILD_DIR) -o $@ $< $(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)

generate : $(BUILD_DIR)/gen_gyre_g4_vectors
	mkdir -p "$(BUILD_DIR)" "$(dir $(abspath $(VECTORS)))"
	python3 extract_tapped_inputs.py $(TAPS_DIR) $(BUILD_DIR)/tapped_inputs.txt $(BUILD_DIR)/tapped_outputs.txt
	python3 stamp_header.py --taps-dir $(TAPS_DIR) --inputs $(BUILD_DIR)/tapped_inputs.txt \
	   --tapped-outputs $(BUILD_DIR)/tapped_outputs.txt \
	   --out "$(abspath $(VECTORS))" -- $(BUILD_DIR)/gen_gyre_g4_vectors

.PHONY: generate
