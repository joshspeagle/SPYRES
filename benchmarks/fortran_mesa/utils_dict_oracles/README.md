# MESA 26.4.1 `utils` Dictionary, String, and NaN Oracles (`#1109`, `#1119`, `#1377`)

This directory contains the standalone Fortran driver (`gen_utils_dict_oracles.f90`), build recipe (`Makefile`), and committed reference table (`mesa_26_4_1_utils_dict_oracles.tsv`) generated against compiled MESA `26.4.1` (`libutils.a`). Covers `integer_dict` (`#1109` descending traversal order, 50-byte key truncation, trailing space vs tab, empty-dict `create_hash` error), `integer_idict` (`#1109` descending order and 32-bit `i32` boundary keys/values), `remove_underbars` (`#1119`), and `utils_nan_dp` bit patterns.

## Regenerating

```bash
make -C benchmarks/fortran_mesa/utils_dict_oracles MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk all generate clean
```
