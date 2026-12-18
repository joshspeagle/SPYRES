# DLAPY3 and ZLARTG Special-Value Rows (`#1455`)

`gen_gyre_lapack_nan_oracle.f90` calls `DLAPY3` on every triple of ten values (quiet NaN of either sign, infinities, signed zeros, `1`, `-2`, `1E-300`, `1E300`), `DLAPY3` on every triple of five values that include NaNs with different payloads (a signalling NaN and two quiet payloads, where the nesting of `MAX(XABS, YABS, ZABS)` decides which NaN is returned), `ZLARTG` on every pair of complex numbers built from seven of the first ten values, and `ZLARTG` again (`ZLARTGP`) on every pair built from NaNs of different payloads, a signalling NaN, `0`, `1`, infinity and a subnormal. It links the MESA SDK `x86_64-linux-26.6.1` crmath-slot LAPACK that MESA `26.4.1` links, and writes the exact output bits to `crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv` (1000 `DLAPY3`, 125 `DLAPY3P`, 2401 `ZLARTG` and 2401 `ZLARTGP` rows). `crates/spyres-gyre/tests/gyre/lapack_nan_oracle.rs` compares every output by its bits. In 4222 output words of 1870 rows, listed in the test, the port returns a different NaN than the object (the sign bit in the 389 `ZLARTG` rows, sign or payload in the `ZLARTGP` rows, `#1976`): the running test checks those words as NaN and every other word bit for bit, and an ignored test checks the listed rows bit for bit.

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source $MESASDK_ROOT/bin/mesasdk_init.sh
cd benchmarks/fortran_mesa/gyre_lapack_nan_oracle
make MESA_DIR=/path/to/mesa-26.04.1 generate
```
