# SPDX-License-Identifier: GPL-3.0-or-later
# Build and run the unset-hint probe for MESA 26.4.1 interp_2d (#1410).
#
# MESA_DIR must be an OVERLAY copy of the MESA 26.4.1 tree in which
# interp_2d/private/bicub_db.f was patched by bicub_db_hint_probe.patch (patch -p1 in the overlay root) and rebuilt
# (`cd interp_2d && ./mk && ./export`). The pristine tree is never modified.
MESA_DIR ?=
ifeq ($(strip $(MESA_DIR)),)
$(error MESA_DIR must point to the instrumented overlay)
endif
FFLAGS ?= -march=x86-64 -mtune=generic -mfpmath=sse -O2 -fopenmp -ffp-contract=off -fprotect-parens -fno-sign-zero -fno-range-check -ffree-line-length-none
MESA_INCS := -I$(MESA_DIR)/include -I$(MESA_DIR)/interp_2d/make -I$(MESASDK_ROOT)/include
SDK_ENV := PATH="$(MESASDK_ROOT)/bin:$(PATH)" MESASDK_ROOT="$(MESASDK_ROOT)"
SDK_LIBS := $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crmath_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_crlibm_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack95_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_lapack_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_blas_link) $(shell $(SDK_ENV) $(MESASDK_ROOT)/bin/mesasdk_hdf5_link)
FC := $(MESASDK_ROOT)/bin/gfortran
MESA_LIBS := -L$(MESA_DIR)/lib -latm -lkap -leos -lcolors -lionization -linterp_2d -lnum -lmtx -linterp_1d -lauto_diff -lchem -lmath -lutils -lconst -lforum $(SDK_LIBS)
BUILD_DIR ?= build
.PHONY: all run clean
all: $(BUILD_DIR)/PROG
$(BUILD_DIR)/PROG: PROG.f90
	@mkdir -p $(BUILD_DIR)
	$(FC) $(FFLAGS) $(MESA_INCS) -I$(BUILD_DIR) -J$(BUILD_DIR) PROG.f90 $(MESA_LIBS) -o $@
run: all
	MESA_TEMP_CACHES_DISABLE=1 MESA_DIR="$(MESA_DIR)" $(BUILD_DIR)/PROG
clean:
	rm -f $(BUILD_DIR)/*.o $(BUILD_DIR)/*.mod $(BUILD_DIR)/PROG
	rmdir $(BUILD_DIR) 2>/dev/null || true
