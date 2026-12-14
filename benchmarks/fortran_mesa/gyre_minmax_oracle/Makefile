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
BUILD_DIR ?= $(OUT_DIR)
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
ifeq ($(abspath $(OUT_DIR)),$(abspath .))
VECTORS ?= ../../../crates/spyres-gyre/tests/data/mesa_$(RELEASE_SLUG)_gyre_minmax_rows.tsv
else
VECTORS ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_gyre_minmax_rows.tsv
endif

$(BUILD_DIR)/gen_gyre_minmax_oracle : gen_gyre_minmax_oracle.f90
	mkdir -p "$(BUILD_DIR)"
	$(FC) $(FCbasic) $(FCopenmp) -O2 -ffp-contract=off \
	   -I$(GYRE_BUILD) -I$(MESA_DIR)/include -I$(MESA_DIR)/forum/forum/build -J$(BUILD_DIR) \
	   -o $@ $< \
	   $(GYRE_BUILD)/libgyre_mesa.a $(GYRE_BUILD)/libgyre.a \
	   -L$(MESA_LIB_DIR) $(LOAD_MESA_NUMERICS) $(LD_FLAGS)

generate : $(BUILD_DIR)/gen_gyre_minmax_oracle
	mkdir -p "$(BUILD_DIR)" "$(dir $(abspath $(VECTORS)))"
	$(BUILD_DIR)/gen_gyre_minmax_oracle $(BUILD_DIR)/rows.tsv $(BUILD_DIR)/scratch.h5
	cp $(BUILD_DIR)/rows.tsv "$(abspath $(VECTORS))"

.PHONY: generate
