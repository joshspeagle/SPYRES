# Build the LD_PRELOAD tap of ssm_write_tap.c (#171).
CC ?= gcc
OUT_DIR ?= .
SSM_TAP_SO ?= $(OUT_DIR)/ssm_write_tap.so

$(SSM_TAP_SO): ssm_write_tap.c
	mkdir -p "$(dir $(abspath $(SSM_TAP_SO)))"
	$(CC) -O2 -Wall -shared -fPIC $< -o $@ -ldl

clean:
	rm -f "$(SSM_TAP_SO)"

.PHONY: clean
