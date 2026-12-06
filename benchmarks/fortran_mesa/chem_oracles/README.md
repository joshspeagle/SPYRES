# MESA 26.4.1 `chem` Oracle Generator (`libchem.a`)

This directory contains the standalone Fortran generator (`gen_chem_oracles.f90`),
build file (`Makefile`), and committed IEEE-754 binary64 hex + status reference
table (`mesa_26_4_1_chem_oracles.tsv`) generated against compiled MESA `26.4.1`
(`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`) with `MESA SDK`
and `CRMATH`.

## Regeneration

From this directory, with `MESASDK_ROOT` and a built `MESA_DIR` set:

```bash
make MESA_DIR=/path/to/mesa MESASDK_ROOT=/path/to/mesasdk all generate clean
```

`$MESA_DIR` is opened read-only; synthetic custom `isotopes.data` test snippets
used to capture `do_read_chem_isos` edge cases are written inside `$(BUILD_DIR)/scratch_mesa/`
and removed by `make clean`.
