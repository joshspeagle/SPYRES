# MESA 26.4.1 Extended `pow_i_` Oracles (`#165`, `#1377`)

This directory contains the standalone Fortran driver (`gen_math_powi_oracles.f90`), build recipe (`Makefile`), and committed IEEE-754 hex oracle table (`mesa_26_4_1_powi_oracles.tsv`) calling compiled MESA `26.4.1` (`libmath.a::pow_i_`) across `|iy| > 2200` (`2201`, `2202`, `5000`, `5001`, `10000`, `100000`, and `±2147483647`), including `1 ± epsilon`, underflow/overflow sign-alternation bases, subnormals, `±0.0`, `±Inf`, and `qNaN`.

## Regenerating

```bash
make -C benchmarks/fortran_mesa/math_powi_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk all generate clean
```
