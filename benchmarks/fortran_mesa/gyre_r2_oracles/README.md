# GYRE 8.1 R2 Bit-Exact Oracle Driver (`#1572`)

This companion Fortran driver generates IEEE-754 binary64 (`Z16.16`) reference vectors from MESA `26.4.1`'s bundled GYRE `8.1` (`libgyre_mesa.a` and `libgyre.a`) without altering the existing `gyre_oracles/` harness.

## Contents

- `Makefile`: Links `gen_gyre_r2_oracles` against `libgyre_mesa`, `libgyre`, `libforum`, `libconst`, `libmath`, `libutils`, and MESA SDK CRMATH/LAPACK/BLAS/HDF5 libraries. Uses single-line `@python3 -c "..."` rules for build-directory management so `oracle_reach.py` dry-runs cleanly.
- `gen_gyre_r2_oracles.f90`: Runs the 26 model/mode configurations listed in `cases.tsv` plus standalone kernel vectors (`K_*` records).
- `cases.tsv` & `fixtures/`: Compact `pulse_tap` subsets for the 9 MESA GYRE test cases (`bcep`, `envelope`, `ms`, `rsg`, `spb`, `wd`, `rsp`, `astero`, `fff`), 10 solver/boundary/rotation/variables-set sweeps (including 2-segment models, schema `120`, and a WOLF `deps_file`), schema `19`/`1` evolutionary model fixtures (`ms_v019`, `ms_v001`), the nonadiabatic `MINMOD` and `CONTOUR` searches (`nad_minmod`, `nad_contour`), and the banded system matrix (`matrix_type = 'BAND'`) for the adiabatic, nonadiabatic and radial problems, the adiabatic and radial ones with `quasiad_eigfuncs` (`ad_band_qad`, `nad_band`, `rad_band_qad`).
- `make_fixtures.py`: Extracts decimated subsets and derived schema variants from the `mesa_histories` capture bundle.
- `mesa_26_4_1_gyre_r2_oracles.tsv`: Committed IEEE-754 hex oracle dataset consumed end-to-end by `crates/spyres-gyre/tests/r2_gyre.rs`.

## Regenerating

```bash
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
make MESA_DIR="$MESA_DIR" MESASDK_ROOT="$MESASDK_ROOT" all generate clean
```

Re-run `make_fixtures.py --histories <mesa_histories_root>` only when refreshing `fixtures/` from MESA captures.
