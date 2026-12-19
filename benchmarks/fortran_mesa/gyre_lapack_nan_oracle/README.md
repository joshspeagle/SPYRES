# GYRE LAPACK/BLAS NaN and Special-Value Oracle Rows (`#1455`, `#1976`, `#1981`, `#1983`, `#1984`, `#1988`)

`gen_gyre_lapack_nan_oracle.f90` exercises GYRE's LAPACK/BLAS routines on NaN-payload, infinite, signed-zero, tiny, huge, and mixed finite/special-value inputs against the MESA SDK `x86_64-linux-26.6.1` crmath-slot `liblapack` and `libblas` libraries that MESA `26.4.1` links, writing exact IEEE-754 hex output words to `crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_lapack_nan_rows.tsv`:

- `DLAPY3` (1,000 rows) and `DLAPY3P` (125 rows): nesting of `MAX(XABS, YABS, ZABS)` and sum operand order (`dlapy3.o`).
- `ZLARTG` (2,401 rows) and `ZLARTGP` (2,401 rows): all branches on special values, sNaN, distinct quiet payloads, and signed zeros (`zlartg.o`).
- `DZNRM2` (72 rows): `amed + raw*raw` signed accumulator order, scaling branches, and NaN payloads (`dznrm2.o`).
- `ZLASSQ` (150 rows): accumulator operand order, incoming `scale`/`sumsq` checks, and NaN payloads (`zlassq.o`).
- `ZLARFG` (290 rows, `incx = 1` and `incx = 2`): norm, `(1 - tau)`, `alpha - beta`, and complex scaling (`zlarfg.o`).
- `ZSCAL` (285 rows, `incx = 1` and `incx = 2`): unit-stride and general-stride complex scaling on mixed finite, NaN (both signs), and `+-0` operands (`zscal.o`).
- `ZROT` (389 rows, unit and general stride): `mulpd`/`addpd`/`subpd` order, mixed finite/NaN terms, and `(c, 0)` widened signed-zero products (`zrot.o`).
- `ZLAQR1` (541 rows, `n = 2` and `n = 3`): scale accumulation, Smith division, and shift trace/product operand order (`zlaqr1.o`).
- `ZLAQR0` (32 rows): exceptional `WILK1` shifts (`H(15:16,15:16)`), 2x2 fallback (`H(14:15,14:15)`), the converged row-17 mixed NaN/finite/signed-zero case, and mixed fallback inputs through routed `zlahqr`, `zlaqr3`, and `zlaqr5` (`zlaqr0.o`, `#1983`).
- `ZBDSQR` (216 rows, `U` and `L`): lower-to-upper reduction, convergence thresholds, zero-shift QR, and shifted QR returning `(info, d, e, vt, u)` (`zbdsqr.o`, `#1984`), pinning `43/94` `zbdsqr_tol` sites including `zsvd.rs:1750` and `1751` (`ZBDSQR:37`); `zsvd.rs:1771, 1784, 1834` are unobservable under the single-sweep shadowing proof on the routed `LVF`/`RVF`/`LVB`/`RVB` loops of `zlasr.o` (with empirical multi-sweep coverage), and `zsvd.rs:1847` is `no_witness_found`.
- `DLADIV` (36 rows): Smith complex division, scaling branches, signed zeros, and NaN payloads (`dladiv.o`, `#1983`).
- `ZGEMM` (75 rows, `4x4` `A`/`B`, `3x2` `C`), `ZGEMV` (31 rows), and `ZGERC` (16 rows): all transpose modes, unit/general strides, `alpha`/`beta` fast paths, half-NaN pairs, `Inf*0` default-NaN decoupling, and complex multiply-accumulate operand order (`zgemm.o`, `zgemv.o`, `zgerc.o`, `#1983`).
- `ZLAHQR` (35 rows, variable `n = 1..6`), `ZLAQR3` (18 rows), `ZLAQR5` (26 rows), and `ZLAQR0G` (4 converged `info = 0`, `wantt = true` dense `16x16` rows returning `(info, w, H)`): `wantt`/`wantz`, cyclic exceptional shifts, zero-diagonal/collapsed-bulge branches, sparse mixed-value finite/NaN cases, 1x1 and multi-shift AED windows, and `kacc22 = 0/1/2` vigilant sweeps (`zlahqr.o`, `zlaqr3.o`, `zlaqr5.o`, `zlaqr0.o`, `#1983`).
- `ZDROT` (140 rows, unit and general stride): `zdrot.o` SSE2 widened-real (`c -> (c, 0.0)`, `s -> (s, 0.0)`) operand order across single-term, widened-zero, signed-zero, and mixed NaN/Inf/finite cases (`#1984`).
- `ZLASR` (216 rows, 12 `(side, pivot, direct)` loops): `zlasr.o` SSE2 widened-real operand order, widened-zero products, early `(c = 1, s = 0)` skip, and two-rotation sequences (18 rows per combo, `#1984`).
- `ZDSCAL` (90 rows), `ZDOTC` (154 rows), `ZDOTU` (154 rows), and `ZAXPY` (180 rows), each unit and general stride: NaN payloads at every operand pair, Inf, and sparse mixed values (`zdscal.o`, `zdotc.o`, `zdotu.o`, `zaxpy.o`, `#1988`).
- `ZTRSV` (384 rows) and `ZLATRS` (288 rows), all 12 `(uplo, trans, diag)` paths: Smith division on both branches, the conjugated forms, and (for `ZLATRS`, `NORMIN = 'N'`) huge entries that force `TSCAL < 1` and the scaled `CSUMJ` sums (`ztrsv.o`, `zlatrs.o`, `#1988`).
- `ZGEBAK` (120 rows, `JOB = 'B'`, left and right) and `ZTREVC3` (132 rows, sides `L`/`R`/`B`, `HOWMNY = 'A'`/`'B'`, `LWORK = 6`/`51`): back-transformation scaling, `REMAX = 1/CABS1`, and 12 rows with a NaN `T(KI,KI)` beside a zero diagonal for the `SMIN` fix-up (`zgebak.o`, `ztrevc3.o`, `#1988`).
- `ZGEEV` (161 rows, `n = 2..5`, `JOBVL = JOBVR = 'V'`, `LWORK = 2n` as GYRE calls it): finite matrices with one to three infinite entries, returning `(info, w, VL, VR)`; row 1 is the `#1987` review reproducer (its row 7001). For the 28 rows whose `ZGEBAL` argument check fails (a NaN after scaling an infinite norm) the row records only the argument number: the SDK `XERBLA` returns and SDK `ZGEEV` then continues with `ILO`/`IHI` undefined, so the generator replays the `ZGEEV` prefix (`ZLANGE`, `ZLASCL`, `ZGEBAL`) with the same SDK routines and calls `ZGEEV` only when it raises no argument error (`zgeev.o`, `#1988`).

`crates/spyres-gyre/tests/gyre/lapack_nan_oracle.rs` replays all 31 sections (`10,162` rows total, SHA-256 `9ef03f5b5650ce7e8ff480f482c5b74186910f3574c86b1756f8a96531987acf`) bit for bit with zero skips (`#1976`, `#1981`, `#1983`, `#1984`, `#1988`).

Note that MESA's `utils/makefile_header` exports `MESASDK_MATH_SLOT=crmath`, which differs from the SDK's default math slot for `zlarfg.o`, `zbdsqr.o`, and `zlaqr0.o`; build only through `Makefile` so the `crmath` objects are linked:

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source $MESASDK_ROOT/bin/mesasdk_init.sh
cd benchmarks/fortran_mesa/gyre_lapack_nan_oracle
make MESA_DIR=/path/to/mesa-26.04.1 generate
```

`check_revert_sites.py` and `revert_sites.tsv` record all `1,375` single-site revert and operand-order flip checks across all 41 routed functions (`zlassq` 2/35, `zlarfg` 3/10, `dznrm2` 2/15, `zscal` 12/12, `zrot_in` 56/64, `zlaqr1` 84/137, `zlaqr0` 13/67, `zbdsqr_tol` 43/94, `dladiv2` 2/11, `dladiv1` 1/4, `dladiv` 1/18, `zgemv` 6/6, `zgemm_add` 2/2, `zgemm_scalar_mul` 6/6, `zgemm_scalar_mul_ydst` 6/6, `zgemm_axpy_prod` 6/6, `zgemm_beta_scale_alpha0` 6/6, `zgemm_beta_scale_axpy` 6/6, `zgemm_dot_an_or_tn` 6/6, `zgemm` 39/42, `cabs1_im_re` 0/1, `zlahqr` 33/145, `ztrexc` 0/2, `laqr5_vigilant` 0/22, `zlaqr5` 52/211, `zlaqr3` 3/12, `zdrot_in` 56/72, `zlasr` 108/108, `zlasr_rot_pair` 6/6, `sdk_mul_real_widened` 10/13, `zdscal` 2/2, `zaxpy` 8/8, `zdotc` 10/10, `zdotu` 8/8, `ztrsv_div` 12/26, `ztrsv` 52/78, `zlatrs_csumj_term` 8/17, `zlatrs` 6/57, `zgebak` 0/1, `ztrevc3` 0/10, `normalize_c_eigenvectors` 0/13), including `f_*_mesa`/`fmax` operand swaps and `CplxMulOrder`/`DivRealOrder`/`sdk_vec_rt`/`ZlasrOrder`/`ZtrsvDivOrder` order-literal flips (`dladiv`/`dladiv1`/`dladiv2` live in `crates/spyres-mtx/src/lapack/aux.rs`; `zgerc` has no direct `f_*_mesa` sites and shares the `zgemm_*` helpers). Across all `1,375` sites: `676` are pinned by explicit `SECTION:id` witness rows, `411` are `unobservable` with per-site invariants in `revert_sites.tsv` (including all 40 non-constant `zlaqr0` sites resolved by `#1983`, the `19` `0.0`-literal `mulsd` swaps in `zdrot_in`/`sdk_mul_real_widened`, `zsvd.rs:1771, 1784, 1834` with single-sweep shadowing proofs and empirical multi-sweep coverage, and the `#1988` literal-operand, `ztrsv` Smith-branch and `ZGEEV` normalisation invariants), and `288` are `no_witness_found` (`zsvd.rs:1847`, `zlahqr` 73, `ztrexc` 2, `laqr5_vigilant` 6, `zlaqr5` 153, `zlaqr3` 4, `ztrsv` 2, `zlatrs_csumj_term` 9, `zlatrs` 32, `normalize_c_eigenvectors` 6):

```bash
python3 benchmarks/fortran_mesa/gyre_lapack_nan_oracle/check_revert_sites.py --check
```
