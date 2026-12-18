# GYRE LAPACK NaN and Special-Value Oracle Rows (`#1455`, `#1976`, `#1981`)

`gen_gyre_lapack_nan_oracle.f90` exercises GYRE's LAPACK/BLAS routines on NaN-payload, infinite, signed-zero, tiny, and huge inputs against the MESA SDK `x86_64-linux-26.6.1` crmath-slot `liblapack` and `libblas` libraries that MESA `26.4.1` links, writing exact IEEE-754 hex output words to `crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv`:

- `DLAPY3` (1,000 rows) and `DLAPY3P` (125 rows): nesting of `MAX(XABS, YABS, ZABS)` and sum operand order (`dlapy3.o`).
- `ZLARTG` (2,401 rows) and `ZLARTGP` (2,401 rows): all branches on special values, sNaN, distinct quiet payloads, and signed zeros (`zlartg.o`).
- `DZNRM2` (72 rows): `amed + raw*raw` signed accumulator order, scaling branches, and NaN payloads (`dznrm2.o`).
- `ZLASSQ` (150 rows): accumulator operand order, incoming `scale`/`sumsq` checks, and NaN payloads (`zlassq.o`).
- `ZLARFG` (290 rows, `incx = 1` and `incx = 2`): norm, `(1 - tau)`, `alpha - beta`, and complex `zscal` vector scaling (`zlarfg.o`, `zscal.o`).
- `ZROT` (133 rows, unit and general stride): `mulpd`/`addpd`/`subpd` order and `(c, 0)` widened signed-zero products (`zrot.o`).
- `ZLAQR1` (76 rows, `n = 2` and `n = 3`): scale accumulation, Smith division, and shift trace/product operand order (`zlaqr1.o`).
- `ZLAQR0` (16 rows): exceptional `WILK1` shifts (`H(15:16,15:16)`) and 2x2 fallback (`H(14:15,14:15)`) returning `(info, w)` (`zlaqr0.o`).
- `ZBDSQR` (30 rows, `U` and `L`): lower-to-upper reduction, zero-shift QR, and shifted QR returning `(info, d, e)` (`zbdsqr.o`).

`crates/spyres-gyre/tests/gyre/lapack_nan_oracle.rs` replays all 11 sections (`6,694` rows total) bit for bit with zero skips (`#1976`, `#1981`).

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source $MESASDK_ROOT/bin/mesasdk_init.sh
cd benchmarks/fortran_mesa/gyre_lapack_nan_oracle
make MESA_DIR=/path/to/mesa-26.04.1 generate
```
