# Build and run the ZGEMM / ZTRSM / ZGESVX(FACT='F') reference-vector
# generator (#170).
#
#   make MESA_DIR=<built MESA 26.4.1> OUT_DIR=<scratch> generate
#
# Links the MESA SDK crmath-slot LAPACK and BLAS exactly as gyre_zgesvx_vectors
# does.

MESA_DIR ?= $(HOME)/mesa-26.04.1
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .
BUILD_DIR ?= $(OUT_DIR)
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
ifeq ($(abspath $(OUT_DIR)),$(abspath .))
VECTORS ?= mesa_$(RELEASE_SLUG)_gyre_lapack_misc.hex
else
VECTORS ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_gyre_lapack_misc.hex
endif

$(BUILD_DIR)/gen_gyre_lapack_misc_oracles : gen_gyre_lapack_misc_oracles.f90
	mkdir -p "$(BUILD_DIR)"
	gfortran -O2 -J$(BUILD_DIR) -o $@ $< $(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)

generate : $(BUILD_DIR)/gen_gyre_lapack_misc_oracles
	mkdir -p "$(BUILD_DIR)" "$(dir $(abspath $(VECTORS)))"
	$(BUILD_DIR)/gen_gyre_lapack_misc_oracles $(BUILD_DIR)/lapack_misc.hex
	cp $(BUILD_DIR)/lapack_misc.hex "$(abspath $(VECTORS))"

.PHONY: generate
