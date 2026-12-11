# ICAP/ICAT Read Tap for `RELAX_ENV`

MESA `26.4.1` sets the local integers `ICAP` and `ICAT` of `RELAX_ENV` only
when `AALFAP` or `AALFAT` is nonzero (`star/private/rsp_relax_env.f90:292-306`),
yet compares them with `NDIVAP+1` and `NDIVAT+1` on every outer iteration
(`:369,384,401,416`). With the default `RSP_alfap = 0` the comparison reads an
uninitialised integer (`-finit-integer` is not set, `utils/makefile_header:132`).
A value of 21 would reset `dmN_cnt` there.

This directory measures what the reference build reads:

- `apply_tap.py` checks the file's SHA-256 against MESA `26.4.1` and inserts
  `write(*,...) 'P1C_ICAPICAT', <line>, ICAP, ICAT, NDIVAP, NDIVAT,
  abs(DDT/dmN)<PREC1` before each of the four tests.
- `build_overlay.sh` builds an overlay of the pristine tree with real copies
  of `star/`, `lib/` and `include/`, applies the tap, rebuilds `libstar.a`,
  and checks that the pristine library has no tap.
- `run_cases.sh` runs the RSP test cases against the overlay and stops each
  once its initial model is built, because `RELAX_ENV` runs only during the
  build. `rsp_check_2nd_crossing` runs to its own end, because its
  `run_star_extras` calls `star_do1_rsp_build` repeatedly.

```bash
RSP_ICAP_WORK=<scratch> MESASDK_ROOT=<sdk> ./build_overlay.sh
RSP_ICAP_WORK=<scratch> MESASDK_ROOT=<sdk> ./run_cases.sh
```

## Result (MESA SDK `x86_64-linux-26.6.1`, 2026-12-09)

| case | tap lines | `ICAP` read | `ICAT` read |
| :--- | ---: | :--- | :--- |
| `rsp_BEP` | 16 | 32767 | 1 |
| `rsp_BLAP` | 116 | 32764 | 1 ... 21 (set, `RSP_alfat /= 0`) |
| `rsp_Cepheid` | 14 | 32766 | 1 |
| `rsp_Delta_Scuti` | 20 | 32766 | 1 |
| `rsp_RR_Lyrae` | 16 | 32766 | 1 |
| `rsp_Type_II_Cepheid` | 16 | 32765 | 1 |
| `rsp_gyre` | 14 | 32767 | 1 |
| `rsp_save_and_load_file` | 14 | 32766 | 1 |
| `rsp_check_2nd_crossing` | 256 | 32766 | 1 |

The uninitialised `ICAP` never reads 21, so the reset at `:369`/`:416` never
fires in these cases. `ICAT` reaches 21 only in `rsp_BLAP`, where `AALFAT` is
nonzero and `ICAT` is set. The SPYRES port starts both counters at 1
(`crates/spyres-star/src/rsp/relax_env.rs`), which gives the same branch
outcomes for every case measured.

The tap itself can change register allocation in `RELAX_ENV`, so the
uninitialised value under the tap need not equal the value in the pristine
object. The measurement shows only that the tapped build never reads 21.
