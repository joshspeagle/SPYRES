# Build the LD_PRELOAD tap of ssm_write_tap.c (#171).
CC ?= gcc

ssm_write_tap.so: ssm_write_tap.c
	$(CC) -O2 -Wall -shared -fPIC $< -o $@ -ldl

clean:
	rm -f ssm_write_tap.so

.PHONY: clean
