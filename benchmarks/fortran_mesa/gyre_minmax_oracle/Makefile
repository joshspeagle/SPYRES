# Build and run the GYRE MAX/MIN operand-order oracle (#1301).
#
#   make MESA_DIR=<built MESA 26.4.1> OUT_DIR=<scratch> generate
#
# The driver links the pristine MESA GYRE build exactly as the GYRE test
# programs do.

MESA_DIR ?= $(HOME)/mesa-26.04.1
include $(MESA_DIR)/utils/makefile_header

GYRE_BUILD ?= $(MESA_DIR)/gyre/gyre/build
OUT_DIR ?= .
VECTORS = ../../../crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_minmax_rows.tsv

$(OUT_DIR)/gen_gyre_minmax_oracle : gen_gyre_minmax_oracle.f90
	$(FC) $(FCbasic) $(FCopenmp) -O2 -ffp-contract=off \
	   -I$(GYRE_BUILD) -I$(MESA_DIR)/include -I$(MESA_DIR)/forum/forum/build -J$(OUT_DIR) \
	   -o $@ $< \
	   $(GYRE_BUILD)/libgyre_mesa.a $(GYRE_BUILD)/libgyre.a \
	   -L$(MESA_LIB_DIR) $(LOAD_MESA_NUMERICS) $(LD_FLAGS)

generate : $(OUT_DIR)/gen_gyre_minmax_oracle
	$(OUT_DIR)/gen_gyre_minmax_oracle $(OUT_DIR)/rows.tsv $(OUT_DIR)/scratch.h5
	cp $(OUT_DIR)/rows.tsv $(VECTORS)

.PHONY: generate
