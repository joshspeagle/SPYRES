# SPDX-License-Identifier: GPL-3.0-or-later
# STELLA S1c-1 sparse LU solver and utility reference oracle.
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make -C benchmarks/fortran_mesa/stella_solver_oracles \
#       MESA_DIR=<path to MESA 26.4.1> [BUILD=<scratch dir>]
#
# Compiles the 19 pristine $(MESA_DIR)/stella/{strad,src}/*.f units alongside
# stella_solver_oracle.f and writes nothing under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_stella_solver.hex
ifeq ($(origin FC),default)
FC = gfortran
endif

STELLA_FFLAGS = -O2 -ffixed-line-length-132 -w -fno-automatic

STELLA_SRCS = \
	$(MESA_DIR)/stella/strad/m28y12.f \
	$(MESA_DIR)/stella/strad/m28aux.f \
	$(MESA_DIR)/stella/strad/f01brqt.f \
	$(MESA_DIR)/stella/strad/f01brrt.f \
	$(MESA_DIR)/stella/strad/f01brst.f \
	$(MESA_DIR)/stella/strad/f01brut.f \
	$(MESA_DIR)/stella/strad/f01brvt.f \
	$(MESA_DIR)/stella/strad/f01brwt.f \
	$(MESA_DIR)/stella/strad/f01brxt.f \
	$(MESA_DIR)/stella/strad/f01bryt.f \
	$(MESA_DIR)/stella/strad/f01brzt.f \
	$(MESA_DIR)/stella/strad/p01abf.f \
	$(MESA_DIR)/stella/strad/p01abz.f \
	$(MESA_DIR)/stella/strad/x04aaf.f \
	$(MESA_DIR)/stella/strad/x04abf.f \
	$(MESA_DIR)/stella/strad/x04baf.f \
	$(MESA_DIR)/stella/src/words.f \
	$(MESA_DIR)/stella/src/burnc.f \
	$(MESA_DIR)/stella/src/vtimef90.f

STELLA_OBJS = $(addprefix $(BUILD)/,$(addsuffix .o,$(basename $(notdir $(STELLA_SRCS)))))

.PHONY: all runs clean
all: runs

$(BUILD)/stella_solver_oracle: stella_solver_oracle.f $(STELLA_SRCS)
	mkdir -p "$(BUILD)"
	set -e; \
	for src in $(STELLA_SRCS); do \
		obj="$(BUILD)/$$(basename "$$src" .f).o"; \
		$(FC) -c $(STELLA_FFLAGS) "$$src" -o "$$obj"; \
	done
	$(FC) -c $(STELLA_FFLAGS) stella_solver_oracle.f -o "$(BUILD)/stella_solver_oracle.o"
	$(FC) -O2 -w -o $@ "$(BUILD)/stella_solver_oracle.o" $(STELLA_OBJS)

runs: $(BUILD)/stella_solver_oracle
	mkdir -p "$(dir $(abspath $(OUT)))"
	OMP_NUM_THREADS=1 "$(BUILD)/stella_solver_oracle" "$(abspath $(OUT))"

clean:
	python3 -c "import pathlib, shutil; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
