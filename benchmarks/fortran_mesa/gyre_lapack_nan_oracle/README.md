# GYRE LAPACK/BLAS NaN and Special-Value Oracle Rows (`#1455`, `#1976`, `#1981`, `#1984`)

`gen_gyre_lapack_nan_oracle.f90` exercises GYRE's LAPACK/BLAS routines on NaN-payload, infinite, signed-zero, tiny, huge, and mixed finite/special-value inputs against the MESA SDK `x86_64-linux-26.6.1` crmath-slot `liblapack` and `libblas` libraries that MESA `26.4.1` links, writing exact IEEE-754 hex output words to `crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv`:

- `DLAPY3` (1,000 rows) and `DLAPY3P` (125 rows): nesting of `MAX(XABS, YABS, ZABS)` and sum operand order (`dlapy3.o`).
- `ZLARTG` (2,401 rows) and `ZLARTGP` (2,401 rows): all branches on special values, sNaN, distinct quiet payloads, and signed zeros (`zlartg.o`).
- `DZNRM2` (72 rows): `amed + raw*raw` signed accumulator order, scaling branches, and NaN payloads (`dznrm2.o`).
- `ZLASSQ` (150 rows): accumulator operand order, incoming `scale`/`sumsq` checks, and NaN payloads (`zlassq.o`).
- `ZLARFG` (290 rows, `incx = 1` and `incx = 2`): norm, `(1 - tau)`, `alpha - beta`, and complex scaling (`zlarfg.o`).
- `ZSCAL` (285 rows, `incx = 1` and `incx = 2`): unit-stride and general-stride complex scaling on mixed finite, NaN (both signs), and `±0` operands (`zscal.o`).
- `ZROT` (389 rows, unit and general stride): `mulpd`/`addpd`/`subpd` order, mixed finite/NaN terms, and `(c, 0)` widened signed-zero products (`zrot.o`).
- `ZLAQR1` (541 rows, `n = 2` and `n = 3`): scale accumulation, Smith division, and shift trace/product operand order (`zlaqr1.o`).
- `ZLAQR0` (16 rows): exceptional `WILK1` shifts (`H(15:16,15:16)`) and 2x2 fallback (`H(14:15,14:15)`) returning `(info, w)` on all-NaN trailing blocks; non-constant unpinned `zlaqr0` sites are unverifiable until callees `zlahqr`, `zlaqr3`, and `zlaqr5` are routed (`#1983`).
- `ZBDSQR` (216 rows, `U` and `L`): lower-to-upper reduction, convergence thresholds, zero-shift QR, and shifted QR returning `(info, d, e, vt, u)` (`zbdsqr.o`), pinning `43/94` `zbdsqr_tol` sites including `zsvd.rs:1750` and `1751` (`ZBDSQR:37`); `zsvd.rs:1771, 1784, 1834` are mathematically unobservable in single sweeps under the routed `LVF`/`RVF`/`LVB`/`RVB` loops of `zlasr.o`, and `zsvd.rs:1847` is `no_witness_found` (`0` `unverifiable_until_1984`).
- `ZDROT` (140 rows, unit and general stride): `zdrot.o` SSE2 widened-real (`c -> (c, 0.0)`, `s -> (s, 0.0)`) operand order across single-term, widened-zero, signed-zero, and mixed NaN/Inf/finite cases.
- `ZLASR` (216 rows, 12 `(side, pivot, direct)` loops): `zlasr.o` SSE2 widened-real operand order, widened-zero products, early `(c = 1, s = 0)` skip, and two-rotation sequences (18 rows per combo).

`crates/spyres-gyre/tests/gyre/lapack_nan_oracle.rs` replays all 14 sections (`8,242` rows total) bit for bit with zero skips (`#1976`, `#1981`, `#1984`).

Note that MESA's `utils/makefile_header` exports `MESASDK_MATH_SLOT=crmath`, which differs from the SDK's default math slot for `zlarfg.o`, `zbdsqr.o`, and `zlaqr0.o`; build only through `Makefile` so the `crmath` objects are linked:

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source $MESASDK_ROOT/bin/mesasdk_init.sh
cd benchmarks/fortran_mesa/gyre_lapack_nan_oracle
make MESA_DIR=/path/to/mesa-26.04.1 generate
```

`check_revert_sites.py` and `revert_sites.tsv` record all `633` single-site revert checks across the 12 routed targets (`395` pinned by explicit `SECTION:id` witness rows, `197` mathematically unobservable with per-site invariants including the `19` `0.0`-literal `mulsd` swaps in `zdrot_in`/`sdk_mul_real_widened` and `zsvd.rs:1771, 1784, 1834`, `1` `no_witness_found` at `zsvd.rs:1847`, `40` `zlaqr0` sites unverifiable until `#1983`, and `0` `unverifiable_until_1984`):

```bash
python3 benchmarks/fortran_mesa/gyre_lapack_nan_oracle/check_revert_sites.py --check
```
