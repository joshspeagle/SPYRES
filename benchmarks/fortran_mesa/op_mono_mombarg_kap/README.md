# MESA 26.4.1 Mombarg OP Mono Opacity References (`#286`)

`op_mono_method = 'mombarg'` replaces or blends the standard opacity with a Rosseland mean computed from the Mombarg OP monochromatic master grid. This directory records what MESA's own compiled routines return for a call sequence that reaches every branch, so that the SPYRES port can be checked bit for bit:

- the Mombarg opacity in `kap` (`crates/spyres-kap/src/op_mono/mombarg.rs`, `cubic_interpolator.rs`), ported from `kap/private/op_eval_mombarg.f90:35-40, 634-1170`, `kap/private/cubic_interpolator.f90:20-185` and `kap/public/kap_lib.f90:31-41, 768-866`;
- the OP mono part of `get_kap` in `star` (`crates/spyres-star/src/op_mono.rs`), ported from `star/private/kap_support.f90:138-524`.

- **Release:** MESA `26.4.1` (`r26.4.1`, commit `c8c202662922a22b3efefa824473ad615c623afd`, Zenodo record `19722306`).
- **Build:** MESA SDK `x86_64-linux-26.6.1` (`gfortran 15.2.0`). The drivers are compiled and linked with MESA's own flags and link lines from `utils/makefile_header`, so they use the built tree's `libkap.a` (and `libstar.a` for `get_kap`) and the SDK LAPACK of the `crmath` math slot.

## Files

| File | Role |
| :--- | :--- |
| `make_calls.py`, `calls.tsv` | The call sequence: model cells of `star/1.4M_ms_op_mono`'s starting model `standard_1.4M_XC_0.5.mod` at their own state, then moved slightly (interpolation), moved further (recomputation), after a second grid for a burned centre, and 900 points from `np.random.default_rng(286)` over the OP domain, its edges and the ragged edge at `ite` 224-232. |
| `gen_mombarg_kap_oracle.f90` | Runs the sequence through `kap_lib::call_compute_kappa_grid_mombarg` and `kap_lib::call_compute_kappa_mombarg`. |
| `gen_get_kap_oracle.f90`, `inlist_kap` | Runs the sequence through `kap_support::frac_op_mono`, `kap_lib::kap_get` and `kap_support::get_kap` on a bare `star_info` with the case's op_mono and `&kap` controls. |
| `Makefile` | Builds both drivers and writes the references. |
| `mesa_26_4_1_mombarg_kap_reference.tsv` | The `kap` reference: the mixture vectors `fk(1:17)`, all 1648 entries of both opacity grids `lkap_ross_pcg`, and per call the branch taken (`C` compute, `I` interpolate, `F` fast), `ierr`, `kap`, `dlnkap_dlnT`, `dlnkap_dlnRho` and `log_kap_rad_cell`. |
| `mesa_26_4_1_get_kap_mombarg_reference.tsv` | The `get_kap` reference: per call the blend fraction with its partials, the standard opacity, and `get_kap`'s `ierr`, `kap`, `dlnkap_dlnd` and `dlnkap_dlnT`. |

Reals in every file are IEEE-754 bit patterns in hexadecimal. The headers record the MESA version, SDK, compiler and the SHA-256 of the master grid.

## Recipe

```bash
export MESASDK_ROOT=/path/to/mesasdk          # x86_64-linux-26.6.1
source "$MESASDK_ROOT/bin/mesasdk_init.sh"
cd benchmarks/fortran_mesa/op_mono_mombarg_kap
make MESA_DIR=/path/to/mesa-26.04.1 MODEL=/path/to/standard_1.4M_XC_0.5.mod calls
make MESA_DIR=/path/to/mesa-26.04.1 BUILD_DIR=<build> \
     MASTER_GRID=/path/to/OP_mono_master_grid_MESA_emesh.txt generate generate-get-kap
```

Each driver holds the master grid (about 4.5 GB resident) and runs for about two minutes.

The SPYRES checks are `#[ignore]` (declared in `benchmarks/history_harness/known_gaps.toml` under `#286`), hold about 4.5 GB, and fail when the variable is unset:

```bash
export MESA_OP_MONO_MASTER_GRID=/path/to/OP_mono_master_grid_MESA_emesh.txt
cargo test --release -p spyres-kap --test op_mono_mombarg_kap_286_test -- --ignored --nocapture
cargo test --release -p spyres-star --test op_mono_get_kap_286_test -- --ignored --nocapture
```

## Notes on the reference

- The branch letter is worked out by the driver from `kap_lib`'s public state before each call, with the tests of `kap_lib.f90:807-841`; before the first call `kap_lib` has not yet zeroed `fk_old` (`initialize_fk_old`, `:801-804`).
- MESA's `-finit-real=snan` leaves `kap_lib`'s module arrays (`fk_old`, `logT_cntr_old`, ...) at a signalling NaN until they are set, not at zero. No result depends on those initial values: a cell is interpolated only after `compute_kappa` has set every entry of its cache.
- Where `call_compute_kappa_mombarg` returns `ierr = 1` ("Cannot find points for interpolation"), its outputs are unset; the driver writes the zeros it stored before the call. With `ierr = -1`, `combine_rad_with_conduction` returns at the first bad value and leaves the later outputs unset (`kap/private/kap_eval.f90:751-781`); the test does not compare those.
- `get_kap` returns `kap = -1d99` with `ierr = 1` for those calls: under MESA's flags the unset `kap_op` is a NaN, so `is_bad(kap_op)` fails (`star/private/kap_support.f90:458-461`). SPYRES returns an explicit error there instead (`#169`, `#906`); the tests count these as "both fail (SPYRES explicit error, MESA ierr=1)", not as identical. In this sequence there are 77 such calls, all at synthetic points (none at a model cell): 70 where `compute_kappa_fast` finds no stencil and 7 where `compute_kappa` does (the latter also store the cell's cache keys upstream, `kap/public/kap_lib.f90:824-826`).
- The other unset reads SPYRES turns into explicit errors are `#903` (no `ii_min`/`jj_min` branch), `#904` (`kap_op` outside `3.5 < logT < 8`), `#905` (cell `k > 3000`) and `#907` (`kap_fracs` read for output where the OP mono fraction is 1). The sequence does not reach them.
