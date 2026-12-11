# MESA 26.4.1 GYRE Special-Function Reference Oracle

Exact reference outputs for GYRE 8.1's `special_m` `factorial`, from a driver linked against MESA `26.4.1`'s `libgyre.a`. `factorial(n)` is `GAMMA(REAL(n+1, RD))`, and gfortran evaluates the `GAMMA` intrinsic with the C library's `tgamma` (glibc 2.39 on the reference host), so the driver also records `GAMMA` itself on arguments computed at run time. The header records the MESA version, compiler and SDK.

| Kind | Content |
| :--- | :--- |
| `F` | `n f`: `special_m::factorial(n)` for `n = -3..200` and `n = 255, 1000, 2147483646, 2147483647` (the last wraps `n + 1`) |
| `G` | `x g`: `GAMMA(x)` on signed zeros, infinities, NaNs, subnormals, the overflow and underflow thresholds, a grid `x = -195 + 0.0937 i` (`i = 0..4200`) and points around `0.5`, `1.5`, `6.5`, `12` and powers of two |

## Recipe

```bash
export MESASDK_ROOT=<MESA SDK 26.6.1>
source $MESASDK_ROOT/bin/mesasdk_init.sh
make -C benchmarks/fortran_mesa/gyre_special_oracles MESA_DIR=<built MESA 26.4.1> BUILD=<scratch dir> generate
```

The replay test is `crates/spyres-gyre/tests/gyre/special_oracle.rs`.
