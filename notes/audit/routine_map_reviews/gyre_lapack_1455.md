# Review of the GYRE LAPACK Transcriptions (`#1455`)

- **Scope:** `crates/spyres-gyre/src/lapack/zeig.rs` (34 routines, including `zlatrs`), `zaux.rs` (12), `zlu.rs` (3), `zsvd.rs` (21) and `zblas.rs` (21), at `main` commit `bc5941688`.
- **Reference:** Reference LAPACK 3.12.0 sources (the release the MESA SDK `x86_64-linux-26.6.1` builds; the source files are listed with their SHA-256 in `benchmarks/fortran_mesa/gyre_g2_vectors/lapack_3_12_0_sources.tsv`) and the SDK crmath-slot objects in `liblapack.a` and `libblas.a`, disassembled where the order of a `MAX`, `MIN` or arithmetic operation matters.
- **Method:** every routine was read line by line against its LAPACK source, in three parts (`zeig.rs` routines up to `zlatrs`; `zeig.rs` from `ztrevc3` on; `zaux.rs`, `zlu.rs`, `zblas.rs`, `zsvd.rs`). Each `MAX`/`MIN` whose operand order could matter was then read from the SDK object. This is an exhaustive review, not a sample; `seed` in the record is unused.

## Findings

No finding changes a finite result. Every departure found affects only which NaN is returned or its sign.

| # | File and routine | Finding | Status |
| :-- | :-- | :-- | :-- |
| 1 | `zeig.rs` `zlartg` | `MIN(safmax, MAX(safmin, f1, g1))` (`zlartg.f90:232`) is `maxsd safmin,f1`, then `maxsd` into `g1`, then `minsd safmax` in `zlartg.o` (`+0x15b`, `+0x160`, `+0x165`); `MIN(safmax, MAX(safmin, f1))` (`:240`) reuses that `MAX` (`+0x1cd`); in the `f = 0` branch, `g1 = max(abs(real(g)), abs(aimag(g)))` (`:160`) has the imaginary part as destination (`+0x67c`) and `MIN(safmax, MAX(safmin, g1))` (`:176`) is `+0x740`, `+0x74c`. The port had the source order. | Fixed in this pull request. |
| 2 | `zaux.rs` `dlapy3` | `MAX(XABS, YABS, ZABS)` (`dlapy3.f:98`) is `MAX(MAX(YABS, ZABS), XABS)` in `dlapy3.o` (`+0x51`, `+0x55`). The other nesting returns a different NaN when the arguments hold NaNs with different payloads (`DLAPY3P` rows). | Fixed in this pull request. |
| 3 | `zeig.rs` `zlatrs` | The column-norm maximum `TMAX = MAX(TMAX, MAX(ABS(DBLE(A)), ABS(DIMAG(A))))` was suspected to nest differently; `zlatrs.o` (`+0x61d`, `+0x621`, `+0x125e`, `+0x1262`) has the port's order. | No change. |
| 4 | `zeig.rs` `zlartg`, `zlaqr1`, the 2x2 fallback of `zlaqr0`; `zaux.rs` `dlapy3`, `zlassq`, `zlarfg`; `zblas.rs` `dznrm2`; `zsvd.rs` `zbdsqr` recurrences | Plain `f64` arithmetic leaves the operand order to LLVM, so the NaN returned by an operation with two NaN operands, and the sign of the default NaN, may differ from the object. The special-value oracle measures this for `zlartg`: 389 of the 2401 rows differ in a NaN sign bit only, and 1481 of the 2401 rows with NaNs of different payloads return a different NaN. | `#1976`. |
| 5 | `zeig.rs` `zrot_in` | The real-times-complex product goes through `Cplx::real_mul`; whether the object forms the same partial products was not read. NaN bits only. | `#1976`. |
| 6 | `zeig.rs` `zunghr` | `nh = ihi - ilo` underflows `usize` for `n = 0`; `zgeev` never calls it with `n = 0`. | Not reachable; noted. |
| 7 | `zeig.rs` `ztrevc3` | The argument checks report `-14` before `-11` (upstream `ztrevc3.f:340-343` checks `-11` first). Only reached with invalid arguments, which GYRE never passes. | Noted. |
| 8 | `zaux.rs` `zlaswp` | Ignores the stride for `ABS(INCX) > 1`; every caller passes `INCX = 1` or `-1`. | Noted. |
| 9 | `zsvd.rs` `zbdsqr` | The `LDU`/`LDVT` argument checks (`zbdsqr.f:304-308`) are not ported; the dimensions hold by construction. | Noted. |
| 10 | `zeig.rs` | Cosmetic: `bad("ZGEMM", 3)` names the wrong routine in one message; `nwr.max(0)` and `kbot.max(0)` on unsigned values; `?` on `ztrexc`/`zunmhr` where upstream ignores `INFO`. | Noted. |

## Oracle coverage

- Existing exact oracles: `g4_zlapack_vectors.rs` and `g5_eig_vectors.rs` (the `zaux.rs` leaves, `zlu.rs`, `dlapy3`, `dzasum`), `lapack_zeig_records.rs` (`zlaqr0`-`zlaqr5`, `ztrexc`, `zlartg` through `ztrexc`, `zunmhr`, `zlahr2`), `lapack_zsvd_oracles.rs` (the SVD chain), `lapack_misc_oracle.rs` (`zgemm`, `ztrsm`, `zgetrf`, `ZGESVX` with `FACT = 'F'`) and `zgesvx_vectors.rs` (`ZGESVX` with `FACT = 'E'`, exact bits including NaN). Their inputs are finite.
- Added here: `benchmarks/fortran_mesa/gyre_lapack_nan_oracle/` writes `DLAPY3` (1000 rows, plus 125 `DLAPY3P` rows with NaNs of different payloads) and `ZLARTG` (2401 rows, plus 2401 `ZLARTGP` rows with NaNs of different payloads) on NaN, infinite, signed-zero, tiny and huge arguments from the SDK LAPACK; `tests/gyre/lapack_nan_oracle.rs` compares every row. All `DLAPY3` rows match bit for bit. In `ZLARTG`, 4222 output words of 1870 rows hold a different NaN than the object (the sign bit only in the 389 `ZLARTG` rows); the running test checks every other word bit for bit and those words as NaN, and an ignored test checks them exactly (`#1976`). The pull request text lists which of the `MAX`/`MIN` sites of findings 1 and 2 a running test pins.
- Reached only through their callers (no direct oracle): `ztrsv`, `ztrmv`, `ztrmm_right`, `zdotc`, `zdotu`, `zaxpy`, `zcopy`; the `zlatrs` careful-solve and scaling paths and the blocked left-eigenvector path of `ztrevc3` are not reached by any oracle input; nor is the `SCALEA` branch of `zgeev`.

## Not verified

- NaN bits of the routines in finding 4 other than `zlartg` and `dlapy3`; no special-value oracle exists for them.
- The `zbdsqr` `TOLMUL` constant against the SDK object.
- The paths listed above as not reached by any oracle input.
