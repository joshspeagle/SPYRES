# Build and run the ZGEHRD / ZHSEQR (ZLAQR0) reference-record generator (#170).
#
#   make MESA_DIR=<built MESA 26.4.1> OUT_DIR=<scratch> generate
#
# Links the MESA SDK crmath-slot LAPACK and BLAS exactly as gyre_g2_vectors does.

MESA_DIR ?= $(HOME)/mesa-26.04.1
include $(MESA_DIR)/utils/makefile_header

OUT_DIR ?= .
VECTORS = ../../../crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_lapack_zeig_oracles.tsv

$(OUT_DIR)/gen_gyre_lapack_zeig_oracles : gen_gyre_lapack_zeig_oracles.f90
	gfortran -O2 -J$(OUT_DIR) -o $@ $< $(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS)

generate : $(OUT_DIR)/gen_gyre_lapack_zeig_oracles
	$(OUT_DIR)/gen_gyre_lapack_zeig_oracles $(OUT_DIR)/zeig.tsv
	cp $(OUT_DIR)/zeig.tsv $(VECTORS)

.PHONY: generate
