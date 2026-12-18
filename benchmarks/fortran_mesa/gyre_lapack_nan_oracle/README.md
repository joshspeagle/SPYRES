# DLAPY3 and ZLARTG Special-Value Rows (`#1455`)

`gen_gyre_lapack_nan_oracle.f90` calls `DLAPY3` on every triple of ten values (quiet NaN of either sign, infinities, signed zeros, `1`, `-2`, `1E-300`, `1E300`) and `ZLARTG` on every pair of complex numbers built from seven of them, using the MESA SDK `x86_64-linux-26.6.1` crmath-slot `liblapack.a` that MESA `26.4.1` links, and writes the exact output bits to `crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv` (1000 `DLAPY3` and 2401 `ZLARTG` rows). `crates/spyres-gyre/tests/gyre/lapack_nan_oracle.rs` compares every output by its bits; the `ZLARTG` rows whose reference holds a NaN run in an ignored test until the NaN sign bits follow the object (`#1976`).

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source $MESASDK_ROOT/bin/mesasdk_init.sh
cd benchmarks/fortran_mesa/gyre_lapack_nan_oracle
make MESA_DIR=/path/to/mesa-26.04.1 generate
```
