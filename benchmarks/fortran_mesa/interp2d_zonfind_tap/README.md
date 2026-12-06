# `interp_evbicub_db` Entry `(i, j)` Stack-Reuse Measurement (`#1255` / `#1270`)

In MESA `26.4.1`, `interp_evbicub_db` (`interp_2d/public/interp_2d_lib_db.f90:165`) declares `integer :: i, j` without initializing them and passes them directly into `herm2xy_db`, which tests `(1 <= i) .and. (i < nxm)` and `(1 <= j) .and. (j < nym)` at `interp_2d/private/bicub_db.f:2140, 2160`.

- When the incoming stack slot lies in `[1, nm)` and `[x(i), x(i+1)]` already contains `zxget`, `herm2xy_db` keeps the stale zone (`already_zone`).
- When it lies in `[1, nm)` outside that cell, `zonfind_db` (`bicub_db.f:3419-3454`) executes a linear scan (`scan_up` picks the **LEFT** cell on an exact knot; `scan_down` picks the **RIGHT** cell) or binary search fallback.
- When it lies outside `[1, nm)`, `zonfind_db` (`:3462-3484`) runs uncached binary search (which picks the **RIGHT** cell on an exact knot).

This directory records the overlay tap recipe and the measured MESA `26.4.1` runtime behavior across module tests and `star/test_suite` evolution runs (deferred upstream bug `#1270`, `DECISIONS #111`).

## Results

| Run | Grid(s) (`nxm x nym`, `ilx`/`ily`) | Calls (`interp_evbicub_db`) | `i in [1, nxm)` | `j in [1, nym)` | Non-uniform `y`/`x` mode breakdown | Non-uniform knots | History compare (`0` diffs) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| `star/starspots` (`photosphere`) | `12x81` (`1`/`2`) | 52,632 | 39,475 (75.0%) | 39,471 (75.0%) | `already_zone=39,471`, `binsearch=13,161` | 0 | 1,496 rows x 136 cols (203,456 cells), 0 diffs |
| `star/R_CrB_star` (`AESOPUS`) | `18x66` (`1`/`2`) | 4,215,080 | 4,004,060 (95.0%, `i=nxm`: 266) | 4,004,326 (95.0%) | `already_zone=4,004,326`, `binsearch=210,754` | 0 | 35 rows x 60 cols (2,100 cells), 0 diffs |
| `star/wd_cool_0.6M` (`wd_tau_25`) | `40x380` (`1`/`1`) | 3,210 | 1,606 (50.0%) | 1,595 (49.7%, `j=nym`: 10) | both axes `uniform` (`3,210`) | 0 | 23 rows x 65 cols (1,495 cells), 0 diffs |
| `star/1.3M_ms_high_Z` (`T_tau`) | n/a | 0 | 0 | 0 | none | 0 | 219 rows x 60 cols (13,140 cells), 0 diffs |
| `atm/test` | 4 grids (`12x109`, `40x380`, `17x175`, `12x81`) | 16 | 16 | 6 | `y`: `already_zone=4`, `binsearch=8`, `uniform=4` | 0 (`4` uniform `y`, `2` uniform `x`) | n/a |
| `kap/test` (`AESOPUS`) | `18x41` (`1`/`2`) | 48 | 47 | 47 | `already_zone=47`, `binsearch=1` | 0 | n/a |
| `ionization/test` (`fe56_in_he4`) | `104x29` (`2`/`1`) | 3 | 1 (`i_in=30`) | 0 | `x`: `scan_up=1` (`30->97`), `binsearch=2` | 0 | n/a |
| `eos/test` | n/a | 0 | 0 | 0 | none | 0 | n/a |

Key findings:

1. **Same-frame table loops drive `already_zone` (`75%`/`95%`)**:
   - In `star/starspots`, `table_atm.f90:405` (`do_interp`) loops `do i = Zlo, Zhi` (`4` metallicities) at fixed `(logg, Teff)`: iteration `1` enters with `(0, 0)` or `(1, 0)` (`binsearch`), and iterations `2..4` (`39,471` calls) reuse `(i_out, j_out)` in the same stack frame (`already_zone`).
   - In `star/R_CrB_star`, `kap_aesopus.f90:497, 571` (`aesopus_interp_fixedzref` -> `AESOPUS_interp_RT`) loops `20` fixed-Z tables (`210,754 x 20`): iteration `1` enters with uninitialised stack values (`1677663085`, `-751273507`, `-1373269163`, `2146697216`, `-1`, `0`) and runs `binsearch`, while iterations `2..20` (`4,004,326` calls) reuse `(i_out, j_out)` (`already_zone`).
   - In `star/wd_cool_0.6M`, `table_atm.f90:334` (`Pgas`) leaves `(i_out, j_out)` on the stack frame read by `table_atm.f90:354` (`T`); both axes are uniform (`ilinx = 1, iliny = 1`).
2. **Stack-dependent linear scan is reachable outside loops**: `ionization/test` entered call `3` with stale stack `i_in = 30` in `[1, 104)` and ran `zonfind_db` linear scan `scan_up` from `30` to `97` (calls `1` and `2` entered with `(538976288, 858665248)` and `(0, 0)` -> `binsearch`).
3. **Zero non-uniform knots hit**: across all `4,270,989` non-uniform calls (`starspots`, `R_CrB_star`, `atm/test`, `kap/test`, `ionization/test`), `0` non-uniform exact-knot hits occurred. Every real-case `already_zone` hit kept the zone already selected by iteration `1`'s `binsearch` at identical `(x, y)`.

## Files

| File | Role |
| :--- | :--- |
| `mesa_interp2d_tap.patch` | Unified diff against MESA `26.4.1` `interp_2d/private/bicub_db.f`, `interp_2d/make/makefile_base`, and new C logger `interp_2d/make/herm2xy_tap.c`. |

## The tap

The tap instruments `herm2xy_db` in `bicub_db.f` (keeping `interp_2d/public/interp_2d_lib_db.f90` completely untouched so `interp_evbicub_db`'s caller stack frame layout and `i, j` uninitialised locals stay bit-identical to pristine MESA `26.4.1`). Thread-local caller tagging around `evbicub_db` and `herm2ev_db` isolates `interp_evbicub_db` calls, and a C mutex-protected destructor logs per-caller `(i_in, j_in)` histograms, mode counts (`uniform`, `binsearch`, `already_zone`, `scan_down`, `scan_up`), exact-knot flags, and `backtrace()` addresses (`HERM2XY_TAP_OUT`, `HERM2XY_TAP_LABEL`) without altering any floating-point value, branch, or evaluation order.

## Recipe

1. Build a private overlay directory `<OVERLAY>` from a pristine compiled MESA `26.4.1` checkout `<MESA_SRC>`: real copies of `lib/`, `include/`, and `interp_2d/`, and symlinks for all other top-level entries. Verify baseline SHA-256 hashes on `<MESA_SRC>` (`lib/libinterp_2d.a`, `interp_2d/private/bicub_db.f`, `interp_2d/public/interp_2d_lib_db.f90`, `interp_2d/make/interp_2d_lib_db.o`) and never write to `<MESA_SRC>`.
2. Apply `mesa_interp2d_tap.patch` inside `<OVERLAY>`: `patch -p1 < mesa_interp2d_tap.patch`.
3. With MESA SDK initialized (`MESASDK_ROOT`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`) and `MESA_DIR=<OVERLAY>`, rebuild `libinterp_2d.a` inside `<OVERLAY>/interp_2d/make` and install to `<OVERLAY>/lib/libinterp_2d.a` and `<OVERLAY>/include/`. Re-verify `objdump -d` disassembly of `__interp_2d_lib_db_MOD_interp_evbicub_db` matches `<MESA_SRC>/interp_2d/make/interp_2d_lib_db.o`.
4. Copy each driver into a scratch run directory, compile linking `<OVERLAY>/lib`, verify `herm2xy_tap_log_` is linked (`nm`), and run with `HERM2XY_TAP_OUT` and `HERM2XY_TAP_LABEL` set:
   - Module tests: `atm/test`, `kap/test`, `ionization/test`, `eos/test` (`MESA_TEMP_CACHES_DISABLE=1`).
   - `star/test_suite` cases: `wd_cool_0.6M`, `R_CrB_star`, `1.3M_ms_high_Z`, and `starspots` (`MESA_SKIP_OPTIONAL=t`; for `starspots`, whose upstream `makefile`/`rn`/`inlist` hardcode `../../..`, expose `<OVERLAY>` via parent symlinks).
5. Resolve `bt=` addresses via `addr2line -e <exe> -f -p`, compare each `star` run's `history.data` against the cached MESA `26.4.1` reference using `../eos_ierr_tap/compare_history.py`, and re-verify `<MESA_SRC>` SHA-256 hashes are unchanged.

## Provenance

- MESA `r26.4.1` (`data/version_number`), pristine tree unmodified (`lib/libinterp_2d.a` SHA-256 `c454987105c50fe5a2fb749c015a9351f05271531abd61c1fdf288afd5cc19d0`, `interp_2d/private/bicub_db.f` `a0bf0b9e66ad9bad79a143861ae736b15e26805810d884247e6fb7455e1b1f73`, `interp_2d/public/interp_2d_lib_db.f90` `86a7c0a2a979ebf89ea556be8142928aeb7c5f15731b7ec805e0a26acfd822e8`, `interp_2d/make/interp_2d_lib_db.o` `dc599bbcf5f1f9254fbf06649417de18d270e3ccf9fcd2d68c7f4a5e2796646e`).
- MESA SDK `x86_64-linux-26.6.1`, `gfortran 15.2.0`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, run `2026-12-06`.
