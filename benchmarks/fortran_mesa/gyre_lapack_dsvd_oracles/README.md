# GYRE Real SVD Reference Values (`#170`)

`gen_gyre_lapack_dsvd_oracles.f90` calls `DGESVD('A', 'A', ...)` and `DBDSQR` from the MESA SDK `x86_64-linux-26.6.1` crmath-slot `liblapack.a` and `libblas.a` (Reference LAPACK 3.12.0, the libraries MESA `26.4.1` links) and writes the exact output bits to `crates/spyres-gyre/tests/data/mesa_26_4_1_gyre_lapack_dsvd_oracles.tsv`. `crates/spyres-gyre/tests/gyre/lapack_dsvd_oracles.rs` replays every record against the Rust port in `crates/spyres-gyre/src/lapack/svd.rs` and compares on all 64 bits.

| Section | Shapes and `LWORK` | Upstream paths reached |
| :-- | :-- | :-- |
| `DGESVD` small | `m x n` up to `10 x 4` and `4 x 10`, `1 x 1`, `5 x 1`, `1 x 5`; `LWORK` at `MINWRK`, one below and at the fast-path threshold, and large | paths 9 (both workspace branches, `LDWRKU = N` and `LDA`), 10, 9t, 10t; unblocked `DGEQRF`, `DGELQF`, `DGEBRD` (upper and lower `DGEBD2`), `DORGBR` (all four branches), `DORMBR`, `DBDSQR` with `UPLO = 'U'` and `'L'` |
| `DGESVD` special | `A` scaled by `2**-600` and `2**600`, a `NaN` entry, two equal columns, all zero | `DLASCL` scaling and unscaling (`dgesvd.f:660-666`, `3478-3491`), the `INFO > 0` workspace shuffle (`3463-3474`) |
| `DGESVD` blocked | `min(m, n) = 130 > NX = 128`: `130 x 130`, `200 x 130`, `130 x 200`, `210 x 130`, `130 x 210` | blocked `DGEQRF`, `DGELQF`, `DGEBRD`/`DLABRD` (both forms), `DORGQR`, `DORGLQ`, `DORMQR`, `DORMLQ`, with full (`NB = 32`) and `LWORK`-reduced block sizes |
| `DBDSQR` | `n` from 1 to 12, `UPLO = 'L'` and `'U'`, `U` only, `VT` only, both | `dbdsqr.f:358-376` (lower to upper) and the QR iteration |

Small records hold every element of `A` (input and overwritten), `S`, `U` and `VT`. Records with `m*m + n*n + m*n > 400` hold `S` in full and, for `A`, `U` and `VT`, one word per column: the sum modulo `2**62` of the low 62 bits of the element bit patterns. The input matrix comes from a Park-Miller sequence seeded per record, which the replay regenerates and checks against the record before calling the port.

The `DBDSQR` records with no singular vectors (`NCVT = NRU = 0`, `n > 1`) take the `DLASQ1` path (`dbdsqr.f:336-343`), which is not ported in this module yet; the replay reads them and requires `UnportedPath` until `DLASQ1_PORTED` is set.

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source $MESASDK_ROOT/bin/mesasdk_init.sh
cd benchmarks/fortran_mesa/gyre_lapack_dsvd_oracles
make MESA_DIR=/path/to/mesa-26.04.1 OUT_DIR=/path/to/scratch generate
```
