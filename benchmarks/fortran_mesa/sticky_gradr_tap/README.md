# Sticky-gradr flag on early-return faces (`set_mlt_vars`)

`set_mlt_vars` reads the OpenMP-private `make_gradr_sticky_in_solver_iters`
after every `do1_mlt_2` call (`star/private/turb_info.f90:54-62`), but
`do1_mlt_2` assigns that argument only at `turb_info.f90:213`. Faces that
leave earlier through `set_no_mixing` (surface face, crystallized or
phase-separated cells, `max_logT_for_mlt`, below a shock, hydro `no_mix`)
never assign it, so upstream reads whatever the thread's private copy last
held. This directory measures that value in MESA `26.4.1` for the test-suite
cases that set `make_gradr_sticky_in_solver_iters = .true.`; SPYRES uses
`.false.` on those faces (`crates/spyres-star/src/hydro/vars.rs`,
`set_mlt_vars_range`).

## Files

| File | Role |
| :--- | :--- |
| `mesa_sticky_tap.patch` | Patch against MESA `26.4.1` `star/private/turb_info.f90`: a thread-private flag set at the assignment in `do1_mlt_2`, and, after each call in `set_mlt_vars`, a count of the reads of an unassigned flag and a `TRUE` record for each one that reads `.true.`. Records are written inside an `!$omp critical` section to `sticky_tap.txt` in the run directory. No expression, branch or order of arithmetic of MESA changes. |
| `build_overlay.sh` | Builds an overlay `MESA_DIR` (real copies of `star/`, `lib/`, `include/`, symlinks for the rest), applies the patch, rebuilds and exports `libstar`, and checks that the pristine `libstar.a` has no tap marker. |
| `run_cases.sh` | Runs star test-suite cases with the overlay through `scripts/mesa_reference/run_mesa_case_26_4_1.sh` (upstream inlists unmodified, `MESA_SKIP_OPTIONAL=t`, `OMP_NUM_THREADS=4` as the reference runs) and writes one summary line per case. |
| `pisn_sticky_tap_mesa_26_4_1.txt`, `ccsn_IIp_sticky_tap_mesa_26_4_1.txt` | The tap records of the measurement below; the `#` header records the MESA version, compiler, SDK and thread count. Both runs were stopped early (see Results). |

## Recipe

```bash
export MESASDK_ROOT=<MESA SDK x86_64-linux-26.6.1>
export STICKY_TAP_WORK=<scratch dir>
export MESA_CACHES_DIR=<scratch dir with eosDT_cache, ionization_cache, kap_cache, rates_cache>
bash benchmarks/fortran_mesa/sticky_gradr_tap/build_overlay.sh
bash benchmarks/fortran_mesa/sticky_gradr_tap/run_cases.sh <case>...
```

`CALL` records: `model solver_iter nzlo nzhi n_unset n_true n_true_iter_gt3`,
one per `set_mlt_vars` call with at least one unassigned read. `TRUE` records:
`model solver_iter k nzlo nzhi mlt_mixing_type fixed_gradr(k)`.

The tap reads the same private variable that `set_mlt_vars` reads, so it
records the value the tapped `set_mlt_vars` acts on. The value is whatever
the private copy's stack slot or register holds, so the added code, another
compiler, flag set or thread count could in principle change it; the
measurement is for the tapped build of MESA `26.4.1` (gfortran 15.2.0,
SDK 26.6.1, 4 threads).

## Results

Both runs were stopped once `.true.` reads had been recorded; they cover
the first stages of each case up to the model listed.

| Case | Last model | `set_mlt_vars` calls with unset faces | Unset reads | Reads of `.true.` | `.true.` with `solver_iter > 3` | ... and `fixed_gradr(k) = .false.` | Faces |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `pisn` | 126 | 217 | 217 | 17 | 5 | 3 | 1 (surface) |
| `ccsn_IIp` | 224 | 1,700 | 8,500 | 6,837 | 13 | 13 | 1, 811-828, 890-897 (`nz` 850 to 1,375 over the run) |

The unset flag reads `.true.` in both cases: the thread's private copy
still holds the value an earlier face of the same thread assigned. Where
`solver_iter > 3` and `fixed_gradr_for_rest_of_solver_iters(k)` is
`.false.`, upstream then sets it to `(mlt_mixing_type(k) == no_mixing)`
(`turb_info.f90:56-61`). Which faces a thread handled before depends on the
OpenMP `schedule(dynamic,2)` assignment, so the value cannot be reproduced
deterministically. SPYRES uses `.false.` for these faces (project lead's
decision, 2026-12-09); the deferred issue records the departure.
