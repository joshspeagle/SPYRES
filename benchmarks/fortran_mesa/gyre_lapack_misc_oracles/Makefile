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
VECTORS = mesa_26_4_1_gyre_lapack_misc.hex

$(OUT_DIR)/gen_gyre_lapack_misc_oracles : gen_gyre_lapack_misc_oracles.f90
	gfortran -O2 -J$(OUT_DIR) -o $@ $< $(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)

generate : $(OUT_DIR)/gen_gyre_lapack_misc_oracles
	$(OUT_DIR)/gen_gyre_lapack_misc_oracles $(OUT_DIR)/lapack_misc.hex
	cp $(OUT_DIR)/lapack_misc.hex $(VECTORS)

.PHONY: generate
