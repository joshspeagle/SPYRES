# SPDX-License-Identifier: GPL-3.0-or-later
# Standalone gfortran -fno-automatic oracle for STELLA S1c-2 (#172).
#
#   source $MESASDK_ROOT/bin/mesasdk_init.sh
#   make MESA_DIR=<MESA 26.4.1 tree> [BUILD=<scratch dir>]
#
# Writes nothing under MESA_DIR.

MESA_DIR ?= $(HOME)/mesa-26.04.1
OUT_DIR ?= .
RELEASE_SLUG ?= $(subst .,_,$(or $(MESA_RELEASE),26.4.1))
BUILD ?= build
OUT ?= $(OUT_DIR)/mesa_$(RELEASE_SLUG)_stella_s1c2.hex

STELLA := $(MESA_DIR)/stella
FFLAGS := -c -O2 -ffixed-line-length-132 -w -fno-automatic
DRIVER_FFLAGS := -O2 -ffixed-line-length-132 -ffree-line-length-none -w -fno-automatic -I$(STELLA)/obj

SRCS := \
	$(STELLA)/src/azdat.f \
	$(STELLA)/src/sahaandd.f \
	$(STELLA)/src/hapsepnc.f \
	$(STELLA)/src/oparon.f \
	$(STELLA)/src/volenpumnoint.f \
	$(STELLA)/strad/gdepos6.f \
	$(STELLA)/strad/nthnew.f \
	$(STELLA)/strad/traneq.f \
	$(STELLA)/strad/eddi.f \
	$(STELLA)/strad/hcdhaph.f \
	$(STELLA)/strad/hcdfjrad.f \
	$(STELLA)/strad/hcdfnrad.f \
	$(STELLA)/src/ubv.f \
	$(STELLA)/strad/obsubvri.f \
	$(STELLA)/strad/cosetbgh.f

OBJS := $(patsubst %.f,$(BUILD)/%.o,$(notdir $(SRCS)))

.PHONY: all run clean
all: run

$(BUILD):
	mkdir -p $(BUILD)

define compile_rule
$(BUILD)/$(notdir $(1:.f=.o)): $(1) | $(BUILD)
	gfortran $(FFLAGS) -o $$@ $$<
endef
$(foreach s,$(SRCS),$(eval $(call compile_rule,$(s))))

$(BUILD)/stella_s1c2_oracle: stella_s1c2_oracle.f $(OBJS) | $(BUILD)
	gfortran $(DRIVER_FFLAGS) -o $@ stella_s1c2_oracle.f $(OBJS)

run: $(BUILD)/stella_s1c2_oracle
	cd $(BUILD) && ./stella_s1c2_oracle > $(abspath $(OUT))

clean:
	python3 -c "import shutil, pathlib; p = pathlib.Path('$(BUILD)'); shutil.rmtree(p) if p.exists() else None"
