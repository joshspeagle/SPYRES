# Independent review of the #1101 B0-fast-num routine maps

- **Proposal reviewed**: `#1101` (`B0-fast-num`, branch `b0-fast-num` over base `1129765e`). Updates per-module routine maps under `benchmarks/dashboard/port_manifest/{math,utils,mtx,interp_1d,interp_2d,num}.toml` (`turb` inspected and left unchanged; `const` out-of-scope N/A deferred to `#1105`) and adds `routine_map` / `routine_map_partial` mappings across existing and 5 newly raised files.
- **Purpose**: satisfy `DECISIONS #79` for the 5 files raised from `absent` to `partial` (`math/private/math_io.f90`, `math/public/math_lib_crmath.f90`, `mtx/private/DGBSVX_wrapper.f90`, `mtx/private/pre_conditioners.f90`, `utils/private/utils_dict.f90`) and audit all newly claimed `full` and `partial` mappings across numeric and utility modules against upstream `MESA 26.4.1`.
- **Upstream**: `MESA 26.4.1` (`math/`, `utils/`, `mtx/`, `interp_1d/`, `interp_2d/`, `num/`).
- **Reviewers**: independent review agents, 2026-12-05. Machine record: `b0_fast_num.toml` in this directory.

## Summary

Across 8 independent review rounds (with Round 8 applying the extended 6-item input-contract/substituted-loop checklist exhaustively across all `30` `interp_1d` and `50` `mtx` `full` entries), every discrepancy surfaced in `full` claims was demoted to `routine_map_partial` with its specific upstream departure documented, and each distinct departure was filed as a `[Parity]` issue (or linked to pre-existing OPEN `[Deferred bug]` issues `#218`, `#362`, `#662`, `#668`, `#669`, `#674`, `#696` under `DECISIONS #43`). No `wrong_target` or `not_ported` mapping was found in any round (`0` across all 453 audited mappings).

| Module | Before (`full` / `partial`) | After (`full` / `partial`) | Raised `absent -> partial` files | Independent Confirmation |
| :--- | ---: | ---: | ---: | :--- |
| `math` | `0` / `0` | `18` / `1` | 2 | R1: `18/18` full, `0/18` over-claims (PASS) |
| `utils` | `0` / `0` | `17` / `10` | 1 | R1 `4/22`, R3 `1/18` -> R4: `17/17` full, `0` over-claims (PASS) |
| `mtx` | `0` / `0` | `0` / `100` | 2 | R1: `22/22` sample -> R8 exhaustive `50/50` audited against 6-item checklist; all `50` demoted to `partial` across `#1135..#1141` + `#362`/`#662`/`#674` (PASS) |
| `interp_1d` | `0` / `0` | `0` / `37` | 0 | R1: `22/22` sample -> R8 exhaustive `30/30` audited against 6-item checklist; all `30` demoted to `partial` across `#1131..#1134` + `#218`/`#668` (PASS) |
| `interp_2d` | `2` / `0` | `15` / `18` | 0 | R1 `6/22`, R2 `0/1`, R3 `2/17` -> R4: `15/15` full, `0` over-claims (PASS) |
| `num` | `7` / `0` | `37` / `67` | 0 | R1 `6/22`, R2 `10/35`, R3 `1/22`, R4 `3/22`, R5 `3/25`, R6 `3/22` -> R7 exhaustive `30/30` full, `0` over-claims (PASS) |
| `turb` | `23` / `2` | `23` / `2` | 0 | Unchanged; `tests/physics/test_turb.py` kept `oracle` |
| **Total (7 checked)** | **`32` / `2`** | **`110` / `235`** | **5** | **All 6 audited modules exhaustively cleared (`utils`, `interp_2d`, `num`, `interp_1d`, `mtx`, `math`)** |

## Audit Progression (Rounds 1-8)

| Round | Seed | Scope | Sample / Exhaustive | Result | Action |
| :--- | :--- | :--- | ---: | :--- | :--- |
| Round 1 | `20261205` | All 6 modules (stratified) | `128 full + 26 partial` | `math` `0/18`, `interp_1d` `0/22`, `mtx` `0/22` over-claims; `utils` `4/22`, `interp_2d` `6/22`, `num` `6/22` (`0` partial under-claims, `0` wrong target) | Demoted 16; launched 100% sibling sweeps on `utils`, `interp_2d`, `num` |
| Round 2 | - | `interp_2d` (`SETUP2_db`) & remaining `num` `new_full` | `1 + 35` | `interp_2d` `1/1` exact; `num` `25/35` exact, `10/35` over-claims | Demoted 10 |
| Round 3 | `20261206` | Fresh sample across `utils`, `interp_2d`, `num` | `57` | `utils` `1/18` (`remove_underbars`), `interp_2d` `2/17` (`interp_evbipm_db`, `interp_mkbipm_db` + siblings `do_evbipm_db`, `do_mkbipm_db`), `num` `1/22` (`simplex_op_code`) | Demoted 6 |
| Round 4 | `20261207` | Fresh confirmation across `utils`, `interp_2d`, `num` | `54` | **`utils` `0/17` (PASS)**, **`interp_2d` `0/15` (PASS)**, `num` `3/22` (`solver_option`, `rk2`, `rk4`) | Demoted 3 |
| Round 5 | `20261208` | Fresh sample + targeted checks in `num` | `25` (`22` + `3`) | `2/22` random (`linear_interp`, `simplex_info_str`) + `1/3` (`do_simplex::shrink`) | Demoted 3 |
| Round 6 | `20261209` | Fresh confirmation in `num` | `22` | `3/22` `DECISIONS #43` UB guards (`do_look_for_brackets`, `num_safe_root_x::look_for_brackets` `#669`; `two_piece_linear_coeffs` `#696`) + sibling `num_safe_root::look_for_brackets` | Demoted 4 referencing `#669`/`#696` |
| Round 7 | `20261210` | Exhaustive remaining `num` `new_full` | `30 / 30` | **`30/30` `exact_match`, `0` over-claims (PASS)** | Ready for Round 8 extended checklist |
| Round 8 | - | Exhaustive `interp_1d` (`30`) + `mtx` (`50`) against extended 6-item checklist | `30 + 50` | `interp_1d`: `28` `eval`/`integrate`/`pm`/`mp`/`remesh` over-claims (`#1131..#1134`, `#218`) + `2` `#668` `DECISIONS #43` autodiff eval guards; `mtx`: `50` over-claims across `#1135..#1141` + `#362`/`#662`/`#674` | Demoted all `30` `interp_1d` and `50` `mtx` entries to `partial`; filed `#1131..#1141` |

## Newly Filed `[Parity]` Issues & Existing `[Deferred bug]` Links

| Issue | Summary | 106-Case Strict Harness Reach |
| :--- | :--- | :--- |
| `#1106` | `[Parity] interp_2d cshep2 uses DTOL = 0.01 instead of upstream 1.0e-5 and merges ier = 2/3 errors` | `0/106` cases (no engine crate calls `Cshep2Interpolant::fit` or `interp_cshep2_db`). |
| `#1107` | `[Parity] interp_2d cs2grd/cs2hes omit Result / ier = 2 error signal when sw <= 0` | `0/106` cases. |
| `#1108` | `[Parity] interp_2d V_SPLINE_db omits n == 2 and n == 3 branches and underflows for n < 4` | `0/106` cases (private helper reached only via `mkspline_db` with `n >= 4`). |
| `#1109` | `[Parity] utils IntegerDict/IntegerIdict entries emit ascending BTreeMap order instead of upstream descending order` | `0/106` cases (no engine crate calls `IntegerDict::entries` or `IntegerIdict::entries`). |
| `#1110` | `[Parity] num brent_global_min & brent_local_min drop machep/ierr=-1 on max_tries exhaustion and override max_tries == 0` | `0/106` cases. |
| `#1111` | `[Parity] num::find0_quadratic enforces extra bracketing/monotonicity and uses shifted formula vs upstream` | `0/106` cases (`spyres-binary` defines a separate faithful local `mesa_find0_quadratic` at `crates/spyres-binary/src/physics/mdot_implicit.rs:43`). |
| `#1112` | `[Parity] num nm_simplex_with_op ARS drops num_accepted_for_ars, num_fcn_calls_for_ars, and seed output` | `0/106` on the ARS branch (`simplex_adaptive_random_search = .false.` in `astero/fast_simplex` and `star/simplex_solar_calibration`, though those `2/106` cases call `nm_simplex_with_op`). |
| `#1113` | `[Parity] num i4_uniform uses f64 floor vs f32 nint and perm_uniform drops base = 0 param` | `0/106` cases. |
| `#1114` | `[Parity] num::brent_safe_zero adds max_iter cap, BracketingFailed, NonFiniteValue, and fa==0/fb==0 early returns vs eval_brent_safe_zero` | Reached by `crates/spyres-star/src/rsp/stah.rs:441` (`star/rsp_*` initialization cases). |
| `#1115` | `[Parity] num::simp38 drops all 4 callback ierr != 0 early-return paths` | `0/106` cases. |
| `#1116` | `[Parity] num::dfridr uses NTAB=10 and CON=1.4 instead of upstream ntab=20, con=sqrt(2), con2=2.0` | `0/106` cases. |
| `#1117` | `[Parity] num::binary_search omits val==vec(1) fast path, drops loc=-1 on NaN/unsorted queries, and alters hint window` | Reached by `star` (`timestep_checks.rs`, `adjust_mass.rs`) and `kap` (`low_t.rs`, `spline.rs`). |
| `#1118` | `[Parity] num::find0 rejects unbracketed y1*y2 > 0 linear extrapolation and y1 == y2 != 0 midpoint fallback` | Reached by `star` (`predictive_mix.rs`, `overshoot.rs`, `mix_info.rs`, `core_boundaries.rs`, `summaries.rs`, `io/history/eval.rs`). |
| `#1119` | `[Parity] utils::remove_underbars strips all Unicode whitespace via trim_end() instead of Fortran trailing ASCII spaces only` | `0/106` cases (`spyres-py` wrapper only). |
| `#1120` | `[Parity] interp_2d bipm_db enforces nx>=4, ny>=4, and ascending grids vs upstream nx>=2 and descending x` | `0/106` cases (`spyres-binary` `roche_deformation.rs` implements its own standalone Steffen `nx >= 2` / `ny >= 2` interpolant). |
| `#1121` | `[Parity] num::simplex_op_code (from_info_str) trims leading/non-space whitespace vs Fortran trailing ASCII spaces only` | Reached by `crates/spyres-astero/src/search/sample_io.rs:601` when restarting simplex searches from file. |
| `#1122` | `[Parity] num::solver_option (IsolveSolver::from_name) uses trim_end() stripping tabs/newlines vs Fortran trailing ASCII spaces only` | Called by diffusion cases with `use_isolve` enabled; `0/106` pass malformed tab/newline solver names. |
| `#1123` | `[Parity] num::rk2 & num::rk4 drop caller dydx argument and rk4 reassociates weighted sum` | `0/106` cases (no engine crate calls `spyres_num::rk2` or `spyres_num::rk4`). |
| `#1125` | `[Parity] num::linear_interp uses f64::midpoint on x2 == x1 avoiding (y1 + y2) / 2 overflow` | `0/106` cases (no engine crate calls `spyres_num::linear_interp`). |
| `#1126` | `[Parity] num::simplex_info_str (SimplexOp::info_str) omits invalid op_code ierr = -1 path` | Called via `Option<SimplexOp>` at `crates/spyres-astero/src/search/sample_io.rs:364` (zero invalid `op_code` integers reach it). |
| `#1127` | `[Parity] num nm_simplex_with_op aborts on do_simplex::shrink callback error instead of continuing like mod_simplex.f90:191` | `nm_simplex_with_op` is reached by `2/106` simplex cases (`astero/fast_simplex`, `star/simplex_solar_calibration`); `0/106` hit a failing shrink callback. |
| `#669` | `[Deferred bug] do_look_for_brackets computes 2**i in default integer, which overflows for i >= 31` (`num/private/mod_root.f90`, `num_safe_root{,_x}.dek`) | Pre-MS cases reach `spyres_num::look_for_brackets` via `crates/spyres-star/src/init/pre_ms.rs:964` (`i < 31` for finite inputs; guard only fires at `i >= 31`). |
| `#696` | `[Deferred bug] two_piece_linear_coeffs: a NaN x falls through every branch and leaves a0, a1, a2 unassigned with ierr = 0` (`num/public/num_lib.f90`) | Overshoot cases reach `spyres_num::two_piece_linear_coeffs` via `crates/spyres-star/src/mix/overshoot.rs:169` (`Err` only when `x` is NaN). |
| `#1131` | `[Parity] interp_1d eval (interp_value*, interp_values*, remesh wrappers): locate_clamped_interval binary search and validate_eval_inputs reject non-monotonic/NaN inputs accepted upstream` | Reached by `star` (`relax_entropy.rs`, `relax_comp.rs`, `mesh/remap.rs`, `rsp2_remesh.rs`, `pulse/`), `net` (`burn.rs`), `atm` (`table.rs`, `utils.rs`), `rates` (`raw_rates.rs`), and `kap` (`low_t.rs`); `0/106` pass `NaN` or non-monotonic `x`. |
| `#1132` | `[Parity] interp_1d integrate_values adds validate_eval_inputs/IntegrationDomainError checks and poly_antideriv reassociates quartic term` (plus `#218`) | `0/106` cases (no engine crate calls `integrate_values` or `accum_segment`). |
| `#1133` | `[Parity] interp_1d Steffen builders (interp_pm*, mk_pm*, interp_4pt_pm) reject nx<2, non-finite values, and sign reversals accepted upstream` | Reached by `star`, `eos` (`cms/mod.rs`), `kap`, `net`, `atm`, `rates`; `0/106` pass `nx<2` or non-finite/reversed grids. |
| `#1134` | `[Parity] interp_1d mp limiters (minmod1, median1, interp_m3*) swallow NaN via f64::min and reject nx<2/non-finite grids` | `interp_m3q` called by `crates/spyres-net/src/rate_cache.rs:196` on finite monotonic rate tables (`0` engine callers for `minmod`, `median`, `interp_m3{,a,b}`). |
| `#1135` | `[Parity] mtx block_tridiag and lu_factored_square_* reject zero dims/oversized slices, drop lda stride, and mutate before 0-based pivot error` (plus `#362`) | `block_multiply_xa` reached by `crates/spyres-star/src/solver/henyey.rs:934` (`min_corr_coeff < 1.0`); `0/106` pass `nvar==0`/`nz==0`. `0` engine callers for other entries. |
| `#1136` | `[Parity] mtx band conversions (dense_to_band, band_to_dense, band_to_col_sparse*) reject n==0/ndim<n/ldab and truncate buffer zeroing` | `0/106` cases. |
| `#1137` | `[Parity] mtx band_to_row_sparse* substitutes serial single-pass loop for 4-chunk OpenMP do_chunk_band_to_row_sparse` | `0/106` cases. |
| `#1138` | `[Parity] mtx band_multiply_xa, multiply_xa*, and clip_block* reject n==0/small-n bands/oversized slices and forbid c/b aliasing` | `multiply_xa*` reached transitively by `henyey.rs:934` via `block_multiply_xa`; `0/106` pass mismatched/aliased buffers. `0` engine callers for `band_multiply_xa`/`clip_block*`. |
| `#1139` | `[Parity] mtx sparse<->dense/band conversions reject n==0/ndim<n/ml+mu+1>n, drop failing ierr=j/i index, and omit invalid-format fallback` (plus `#674`) | `0/106` cases. |
| `#1140` | `[Parity] mtx find_loc_in_* rejects out-of-range inner/ptr bounds instead of ierr=-1 and probes hint=0` (plus `#674`) | `0/106` cases. |
| `#1141` | `[Parity] mtx pre_conditioners reject zero dims, NaN/Inf, zero right preconditioner, and oversized slices vs infallible upstream` (plus `#662`) | `0/106` cases. |
| `#668` | `[Deferred bug] do_interp_values_autodiff reads increasing unset when init_x(1) >= init_x(nx)` (`interp_1d_misc.f90:179-246`) | Reached transitively by `spyres-kap/src/{co.rs,fixed.rs}` via `interpolate_vector_pm_autodiff` on strictly increasing grids. |

## Round 1 Baseline Stratified Sample (`seed = 20261205`, `154` items)

| Module | Upstream File | Routine | Claimed Level | Target | R1 Grade |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `interp_1d` | `interp_1d/private/interp_1d_misc.f90` | `do_integrate_values` | `full` | `crates/spyres-interp1d/src/eval.rs::integrate_values` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_value` | `full` | `crates/spyres-interp1d/src/eval.rs::interp_value` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_3_to_2` | `full` | `crates/spyres-interp1d/src/remesh.rs::interp_3_to_2` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_m3q` | `full` | `crates/spyres-interp1d/src/mp.rs::interp_m3q` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interpolate_vector_pm` | `full` | `crates/spyres-interp1d/src/remesh.rs::interpolate_vector_pm` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_values` | `full` | `crates/spyres-interp1d/src/eval.rs::interp_values` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_pm` | `full` | `crates/spyres-interp1d/src/pm.rs::interp_pm` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_3_to_1` | `full` | `crates/spyres-interp1d/src/remesh.rs::interp_3_to_1` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_4_to_1` | `full` | `crates/spyres-interp1d/src/remesh.rs::interp_4_to_1` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_m3b` | `full` | `crates/spyres-interp1d/src/mp.rs::interp_m3b` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_misc.f90` | `median1` | `full` | `crates/spyres-interp1d/src/mp.rs::median` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_misc.f90` | `do_interp_values_and_slopes` | `full` | `crates/spyres-interp1d/src/eval.rs::interp_values_and_slopes` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_m3` | `full` | `crates/spyres-interp1d/src/mp.rs::interp_m3` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_misc.f90` | `do_interp_values` | `full` | `crates/spyres-interp1d/src/eval.rs::interp_values` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_pm.f90` | `mk_pmcub4` | `full` | `crates/spyres-interp1d/src/pm.rs::mk_pmcub` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_m3a` | `full` | `crates/spyres-interp1d/src/mp.rs::interp_m3a` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_4pt_pm` | `full` | `crates/spyres-interp1d/src/pm.rs::interp_4pt_pm` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interp_value_and_slope` | `full` | `crates/spyres-interp1d/src/eval.rs::interp_value_and_slope` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_misc.f90` | `minmod1` | `full` | `crates/spyres-interp1d/src/mp.rs::minmod` | `exact_match` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `integrate_values` | `full` | `crates/spyres-interp1d/src/eval.rs::integrate_values` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_pm.f90` | `mk_pmquad` | `full` | `crates/spyres-interp1d/src/pm.rs::mk_pmcub` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_pm.f90` | `mk_pmlinear` | `full` | `crates/spyres-interp1d/src/pm.rs::mk_pmcub` | `exact_match` |
| `interp_2d` | `interp_2d/private/bicub_db.f` | `splinck_db` | `full` | `crates/spyres-interp2d/src/spline1d.rs::splinck_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `GETNP2_db` | `full` | `crates/spyres-interp2d/src/renka790_support.rs::getnp2` | `exact_match` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `ROTATE_db` | `full` | `crates/spyres-interp2d/src/renka790_support.rs::rotate` | `exact_match` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_cs2grd_db` | `full` | `crates/spyres-interp2d/src/renka790.rs::interp_cs2grd_db+Cshep2Interpolant::eval_grad` | `over_claim` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_cshep2_db` | `full` | `crates/spyres-interp2d/src/renka790.rs::interp_cshep2_db+Cshep2Interpolant::fit` | `over_claim` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_mkspline_db` | `full` | `crates/spyres-interp2d/src/spline1d.rs::mkspline_db` | `exact_match` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_evbipm_db` | `full` | `crates/spyres-interp2d/src/bipm.rs::interp_evbipm_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `STORE2_db` | `full` | `crates/spyres-interp2d/src/renka790_support.rs::store2` | `exact_match` |
| `interp_2d` | `interp_2d/private/akima760_db.f` | `RGPLNL_db` | `full` | `crates/spyres-interp2d/src/akima.rs::eval_akima_point` | `exact_match` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `CS2HES_db` | `full` | `crates/spyres-interp2d/src/renka790.rs::Cshep2Interpolant::eval_hess` | `over_claim` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_cs2val_db` | `full` | `crates/spyres-interp2d/src/renka790.rs::interp_cs2val_db+Cshep2Interpolant::eval` | `exact_match` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `do_CS2VAL_db` | `full` | `crates/spyres-interp2d/src/renka790.rs::Cshep2Interpolant::eval+interp_cs2val_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `GIVENS_db` | `full` | `crates/spyres-interp2d/src/renka790_support.rs::givens` | `exact_match` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_mkbicub_db` | `full` | `crates/spyres-interp2d/src/bicub.rs::interp_mkbicub_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/akima760_db.f` | `RGPD3P_db` | `full` | `crates/spyres-interp2d/src/akima_pd.rs::rgpd3p_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/bicub_db.f` | `mkspline_db` | `full` | `crates/spyres-interp2d/src/spline1d.rs::mkspline_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `do_CSHEP2_db` | `full` | `crates/spyres-interp2d/src/renka790.rs::Cshep2Interpolant::fit+interp_cshep2_db` | `over_claim` |
| `interp_2d` | `interp_2d/private/renka790_db.f` | `do_CS2GRD_db` | `full` | `crates/spyres-interp2d/src/renka790.rs::Cshep2Interpolant::eval_grad+interp_cs2grd_db` | `over_claim` |
| `interp_2d` | `interp_2d/private/bicub_db.f` | `herm2xy_db` | `full` | `crates/spyres-interp2d/src/bicub_eval.rs::herm2xy_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/bicub_db.f` | `do_mkbicub_db` | `full` | `crates/spyres-interp2d/src/bicub.rs::interp_mkbicub_db` | `exact_match` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_mkbipm_db` | `full` | `crates/spyres-interp2d/src/bipm.rs::interp_mkbipm_db` | `exact_match` |
| `interp_2d` | `interp_2d/private/bicub_db.f` | `V_SPLINE_db` | `full` | `crates/spyres-interp2d/src/spline1d.rs::v_spline_db` | `over_claim` |
| `math` | `math/private/math_pown.f90` | `pow5_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow5` | `exact_match` |
| `math` | `math/private/math_pown.f90` | `pow3_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow3` | `exact_match` |
| `math` | `math/private/math_pown.f90` | `pow2_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow2` | `exact_match` |
| `math` | `math/private/math_pown.f90` | `pow7_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow7` | `exact_match` |
| `math` | `math/public/math_lib_crmath.f90` | `math_init` | `full` | `crates/spyres-math/src/scalar_ops.rs::math_init` | `exact_match` |
| `math` | `math/public/math_lib_crmath.f90` | `pow_r_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow` | `exact_match` |
| `math` | `math/private/math_io.f90` | `str_to_double` | `full` | `crates/spyres-math/src/io.rs::str_to_double` | `exact_match` |
| `math` | `math/private/math_pown.f90` | `pow8_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow8` | `exact_match` |
| `math` | `math/private/math_pown.f90` | `pow4_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow4` | `exact_match` |
| `math` | `math/public/math_lib_crmath.f90` | `safe_log_` | `full` | `crates/spyres-math/src/scalar_ops.rs::safe_log` | `exact_match` |
| `math` | `math/public/math_lib_crmath.f90` | `safe_log10_` | `full` | `crates/spyres-math/src/scalar_ops.rs::safe_log10` | `exact_match` |
| `math` | `math/private/math_pown.f90` | `pow6_` | `full` | `crates/spyres-math/src/scalar_ops.rs::pow6` | `exact_match` |
| `math` | `math/public/math_lib_crmath.f90` | `safe_sqrt_` | `full` | `crates/spyres-math/src/scalar_ops.rs::safe_sqrt` | `exact_match` |
| `math` | `math/private/math_pown.f90` | `powm1_` | `full` | `crates/spyres-math/src/scalar_ops.rs::powm1` | `exact_match` |
| `math` | `math/private/math_io.f90` | `str_to_vector` | `full` | `crates/spyres-math/src/io.rs::str_to_vector` | `exact_match` |
| `math` | `math/public/math_lib_crmath.f90` | `exp10_` | `full` | `crates/spyres-math/src/scalar_ops.rs::exp10` | `exact_match` |
| `math` | `math/private/math_io.f90` | `double_to_str` | `full` | `crates/spyres-math/src/io.rs::double_to_str` | `exact_match` |
| `math` | `math/public/precompute_zs.inc` | `precompute_some_zs` | `full` | `crates/spyres-math/src/pre_z.rs::build_pre_z_table` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `integer_dict_lookup` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::lookup` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `get_dict_entries` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::entries` | `over_claim` |
| `utils` | `utils/public/utils_lib.f90` | `get_idict_entries` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::entries` | `over_claim` |
| `utils` | `utils/private/utils_dict.f90` | `do_integer_dict_lookup` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::lookup` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `remove_underbars` | `full` | `crates/spyres-utils/src/array_utils.rs::remove_underbars` | `exact_match` |
| `utils` | `utils/private/utils_idict.f90` | `size_integer_idict` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::len` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `token` | `full` | `crates/spyres-utils/src/tokenize.rs::Tokenizer::next_token` | `exact_match` |
| `utils` | `utils/private/utils_idict.f90` | `do_integer_idict_lookup` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::lookup` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `integer_idict_size` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::len` | `exact_match` |
| `utils` | `utils/private/utils_dict.f90` | `do_get_dict_entries` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::entries` | `over_claim` |
| `utils` | `utils/public/utils_lib.f90` | `integer_dict_define_and_report_duplicates` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::define_and_report_duplicates` | `exact_match` |
| `utils` | `utils/private/utils_dict.f90` | `size_integer_dict` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::len` | `exact_match` |
| `utils` | `utils/private/utils_dict.f90` | `do_integer_dict_define` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::define_and_report_duplicates` | `exact_match` |
| `utils` | `utils/private/utils_nan_dp.f90` | `is_bad_dp` | `full` | `crates/spyres-utils/src/array_utils.rs::is_bad` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `integer_idict_lookup` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::lookup` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `is_bad_num` | `full` | `crates/spyres-utils/src/array_utils.rs::is_bad` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `integer_dict_define` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::define` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `integer_dict_size` | `full` | `crates/spyres-utils/src/dict.rs::IntegerDict::len` | `exact_match` |
| `utils` | `utils/private/utils_idict.f90` | `do_get_idict_entries` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::entries` | `over_claim` |
| `utils` | `utils/public/utils_lib.f90` | `integer_idict_define_and_report_duplicates` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::define_and_report_duplicates` | `exact_match` |
| `utils` | `utils/private/utils_idict.f90` | `do_integer_idict_define` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::define_and_report_duplicates` | `exact_match` |
| `utils` | `utils/public/utils_lib.f90` | `integer_idict_define` | `full` | `crates/spyres-utils/src/dict.rs::IntegerIdict::define` | `exact_match` |
| `interp_1d` | `interp_1d/private/interp_1d_pm_autodiff.f90` | `mk_pmcub4` | `partial` | `crates/spyres-interp1d/src/pm.rs::interp_pm_autodiff` | `correct` |
| `interp_1d` | `interp_1d/private/interp_1d_mp.f90` | `m3` | `partial` | `crates/spyres-interp1d/src/mp.rs::interp_m3` | `correct` |
| `interp_1d` | `interp_1d/public/interp_1d_lib.f90` | `interpolate_vector_autodiff` | `partial` | `crates/spyres-interp1d/src/remesh.rs::interpolate_vector_pm_autodiff` | `correct` |
| `interp_1d` | `interp_1d/private/interp_1d_misc.f90` | `minmod4` | `partial` | `crates/spyres-interp1d/src/mp.rs::minmod4` | `correct` |
| `interp_1d` | `interp_1d/private/interp_1d_pm_autodiff.f90` | `mk_pmcub_autodiff` | `partial` | `crates/spyres-interp1d/src/pm.rs::interp_pm_autodiff` | `correct` |
| `interp_2d` | `interp_2d/private/akima760_db.f` | `do_RGBI3P_db` | `partial` | `crates/spyres-interp2d/src/akima.rs::interp_rgbi3p_db` | `correct` |
| `interp_2d` | `interp_2d/private/bicub_db.f` | `evbicub_db` | `partial` | `crates/spyres-interp2d/src/bicub_eval.rs::interp_evbicub_db+interp_evbicub_mask_db` | `correct` |
| `interp_2d` | `interp_2d/private/bicub_db.f` | `fvbicub_db` | `partial` | `crates/spyres-interp2d/src/bicub_eval.rs::eval_fvbicub_strict+interp_evbicub_prevalidated_db` | `correct` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_evbicub_db` | `partial` | `crates/spyres-interp2d/src/bicub_eval.rs::interp_evbicub_db+interp_evbicub_mask_db` | `correct` |
| `interp_2d` | `interp_2d/public/interp_2d_lib_db.f90` | `interp_rgsf3p_db` | `partial` | `crates/spyres-interp2d/src/akima.rs::interp_rgsf3p_db` | `correct` |
| `math` | `math/public/math_lib_crmath.f90` | `pow_i_` | `partial` | `crates/spyres-math/src/scalar_ops.rs::powi` | `correct` |
| `utils` | `utils/public/utils_lib.f90` | `integer_idict_create_hash` | `partial` | `crates/spyres-utils/src/dict.rs::IntegerIdict::create_hash` | `correct` |
| `utils` | `utils/private/utils_dict.f90` | `do_integer_dict_create_hash` | `partial` | `crates/spyres-utils/src/dict.rs::IntegerDict::create_hash` | `correct` |
| `utils` | `utils/private/utils_idict.f90` | `do_integer_idict_create_hash` | `partial` | `crates/spyres-utils/src/dict.rs::IntegerIdict::create_hash` | `correct` |
| `utils` | `utils/public/utils_lib.f90` | `integer_dict_create_hash` | `partial` | `crates/spyres-utils/src/dict.rs::IntegerDict::create_hash` | `correct` |
| `utils` | `utils/public/utils_lib.f90` | `split_line` | `partial` | `crates/spyres-utils/src/array_utils.rs::split_line` | `correct` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_block_multiply_xa` | `full` | `crates/spyres-mtx/src/block_tridiag.rs::block_multiply_xa` | `exact_match` |
| `mtx` | `mtx/public/mtx_formats.dek` | `dense_to_band` | `full` | `crates/spyres-mtx/src/band.rs::dense_to_band` | `exact_match` |
| `mtx` | `mtx/public/mtx_formats.dek` | `band_to_row_sparse_with_diag` | `full` | `crates/spyres-mtx/src/sparse_band.rs::band_to_row_sparse_with_diag` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_column_sparse_to_band` | `full` | `crates/spyres-mtx/src/sparse_band.rs::column_sparse_to_band+compressed_to_band_impl` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_band_to_row_sparse` | `full` | `crates/spyres-mtx/src/sparse_band.rs::band_to_row_sparse+band_to_row_sparse_with_diag+band_to_compressed_impl` | `exact_match` |
| `mtx` | `mtx/public/mtx_formats.dek` | `dense_to_col_sparse_with_diag` | `full` | `crates/spyres-mtx/src/sparse.rs::dense_to_col_sparse_with_diag` | `exact_match` |
| `mtx` | `mtx/public/mtx_formats.dek` | `dense_to_row_sparse_with_diag` | `full` | `crates/spyres-mtx/src/sparse.rs::dense_to_row_sparse_with_diag` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_clip_blocks` | `full` | `crates/spyres-mtx/src/block_tridiag.rs::clip_blocks` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_dense_to_band` | `full` | `crates/spyres-mtx/src/band.rs::dense_to_band` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_row_sparse_to_band` | `full` | `crates/spyres-mtx/src/sparse_band.rs::row_sparse_to_band+compressed_to_band_impl` | `exact_match` |
| `mtx` | `mtx/public/mtx_formats.dek` | `band_to_col_sparse_with_diag` | `full` | `crates/spyres-mtx/src/sparse_band.rs::band_to_col_sparse_with_diag` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_column_sparse_to_dense` | `full` | `crates/spyres-mtx/src/sparse.rs::column_sparse_to_dense+compressed_to_dense_impl` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_LU_factored_block_dble_mv` | `full` | `crates/spyres-mtx/src/block_tridiag.rs::lu_factored_block_dble_mv` | `exact_match` |
| `mtx` | `mtx/public/mtx_formats.dek` | `dense_to_col_with_diag_0_based` | `full` | `crates/spyres-mtx/src/sparse.rs::dense_to_col_with_diag_0_based` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_dense_to_row_sparse` | `full` | `crates/spyres-mtx/src/sparse.rs::dense_to_row_sparse+dense_to_row_sparse_with_diag+dense_to_compressed_impl` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_multiply_xa_plus_c` | `full` | `crates/spyres-mtx/src/dense_ops.rs::multiply_xa_plus_c` | `exact_match` |
| `mtx` | `mtx/public/mtx_lib.f90` | `block_multiply_xa` | `full` | `crates/spyres-mtx/src/block_tridiag.rs::block_multiply_xa` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_dense_to_row_sparse_0_based` | `full` | `crates/spyres-mtx/src/sparse.rs::dense_to_row_0_based+dense_to_row_with_diag_0_based+dense_to_compressed_impl` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_band_to_dense` | `full` | `crates/spyres-mtx/src/band.rs::band_to_dense` | `exact_match` |
| `mtx` | `mtx/private/mtx_support.f90` | `do_LU_factored_square_mm` | `full` | `crates/spyres-mtx/src/dense_ops.rs::lu_factored_square_mm` | `exact_match` |
| `mtx` | `mtx/public/mtx_formats.dek` | `find_loc_in_column_sparse` | `full` | `crates/spyres-mtx/src/sparse_band.rs::find_loc_in_sparse` | `exact_match` |
| `mtx` | `mtx/private/pre_conditioners.f90` | `compute_block_preconditioner` | `full` | `crates/spyres-mtx/src/precond.rs::compute_block_preconditioner` | `exact_match` |
| `num` | `num/public/num_brent.dek` | `brent_global_min` | `full` | `crates/spyres-num/src/brent.rs::brent_global_min` | `over_claim` |
| `num` | `num/public/num_solvers_options.dek` | `solver_option` | `full` | `crates/spyres-star/src/diffusion/diffusion.rs::IsolveSolver::from_name` | `exact_match` |
| `num` | `num/private/mod_simplex.f90` | `do_simplex::ARS` | `full` | `crates/spyres-num/src/simplex.rs::nm_simplex_with_op` | `over_claim` |
| `num` | `num/public/num_rk4.dek` | `rk4` | `full` | `crates/spyres-num/src/rk.rs::rk4` | `exact_match` |
| `num` | `num/public/num_simplex.dek` | `simplex_info_str` | `full` | `crates/spyres-num/src/simplex.rs::SimplexOp::info_str` | `exact_match` |
| `num` | `num/public/accurate_sum.f90` | `neumaier_sum` | `full` | `crates/spyres-num/src/accurate_sum.rs::neumaier_sum_qp` | `exact_match` |
| `num` | `num/public/accurate_sum.f90` | `mult_acc_real` | `full` | `crates/spyres-num/src/accurate_sum.rs::AccurateReal::mul` | `exact_match` |
| `num` | `num/public/accurate_sum.f90` | `add_accurate_real` | `full` | `crates/spyres-num/src/accurate_sum.rs::AccurateReal::add` | `exact_match` |
| `num` | `num/public/num_rk2.dek` | `rk2` | `full` | `crates/spyres-num/src/rk.rs::rk2` | `exact_match` |
| `num` | `num/public/num_safe_root_x.dek` | `safe_root_with_guess` | `full` | `crates/spyres-num/src/root.rs::safe_root_with_guess` | `exact_match` |
| `num` | `num/private/mod_simplex.f90` | `do_simplex::reflect` | `full` | `crates/spyres-num/src/simplex.rs::nm_simplex_with_op` | `exact_match` |
| `num` | `num/public/num_safe_root.dek` | `look_for_brackets` | `full` | `crates/spyres-num/src/root.rs::look_for_brackets` | `exact_match` |
| `num` | `num/public/accurate_sum.f90` | `set_accurate_real_num` | `full` | `crates/spyres-num/src/accurate_sum.rs::AccurateReal::from_quad` | `exact_match` |
| `num` | `num/public/num_simplex.dek` | `simplex_op_code` | `full` | `crates/spyres-num/src/simplex.rs::SimplexOp::from_info_str` | `exact_match` |
| `num` | `num/public/accurate_sum.f90` | `sub_accurate_real_num` | `full` | `crates/spyres-num/src/accurate_sum.rs::AccurateReal::sub` | `exact_match` |
| `num` | `num/private/mod_brent.f90` | `eval_brent_safe_zero` | `full` | `crates/spyres-num/src/brent.rs::eval_brent_safe_zero` | `exact_match` |
| `num` | `num/private/mod_brent.f90` | `eval_local_min` | `full` | `crates/spyres-num/src/brent.rs::brent_local_min` | `over_claim` |
| `num` | `num/public/num_lib.f90` | `find0_quadratic` | `full` | `crates/spyres-num/src/search.rs::find0_quadratic` | `over_claim` |
| `num` | `num/private/mod_random.f90` | `r8_uniform_01` | `full` | `crates/spyres-num/src/simplex.rs::r8_uniform_01` | `exact_match` |
| `num` | `num/public/num_safe_root_x.dek` | `safe_root_with_brackets` | `full` | `crates/spyres-num/src/root.rs::safe_root_with_brackets` | `exact_match` |
| `num` | `num/private/mod_simplex.f90` | `do_simplex::get_point_for_ars` | `full` | `crates/spyres-num/src/simplex.rs::nm_simplex_with_op` | `over_claim` |
| `num` | `num/public/num_lib.f90` | `get_perm_uniform` | `full` | `crates/spyres-num/src/simplex.rs::perm_uniform` | `over_claim` |
| `mtx` | `mtx/public/mtx_lib.f90` | `decsol_option` | `partial` | `crates/spyres-mtx/src/lib.rs::decsol_option` | `correct` |
| `mtx` | `mtx/private/bcyclic.f90` | `cycle_rhs` | `partial` | `crates/spyres-mtx/src/bcyclic.rs::update_even_rhs+BcyclicFactorization::solve` | `correct` |
| `mtx` | `mtx/public/mtx_solve_routines.inc` | `my_getrs1` | `partial` | `crates/spyres-mtx/src/dense.rs::dgetrs` | `correct` |
| `mtx` | `mtx/private/my_lapack95.f90` | `my_gemm_p1` | `partial` | `crates/spyres-mtx/src/block_tridiag.rs::add_block_mm` | `correct` |
| `mtx` | `mtx/public/mtx_solve_routines.inc` | `my_gemm` | `partial` | `crates/spyres-mtx/src/block_tridiag.rs::sub_block_mm` | `correct` |
| `num` | `num/private/mod_rosenbrock.f` | `rodas4_coeffs` | `partial` | `crates/spyres-num/src/rosenbrock_coeffs.rs::coeffs_for` | `correct` |
| `num` | `num/private/mod_rosenbrock.f` | `do_rodas3` | `partial` | `crates/spyres-num/src/rosenbrock.rs::rosenbrock_dense+rosenbrock_dense_autonomous+rosenbrock_banded+rosenbrock_banded_autonomous+rosenbrock_dae_diag` | `correct` |
| `num` | `num/private/mod_rosenbrock.f` | `rodas3_coeffs` | `partial` | `crates/spyres-num/src/rosenbrock_coeffs.rs::coeffs_for` | `correct` |
| `num` | `num/private/mod_rosenbrock.f` | `do_ros3pl` | `partial` | `crates/spyres-num/src/rosenbrock.rs::rosenbrock_dense+rosenbrock_dense_autonomous+rosenbrock_banded+rosenbrock_banded_autonomous+rosenbrock_dae_diag` | `correct` |
| `num` | `num/private/mod_rosenbrock.f` | `rose2_coeffs` | `partial` | `crates/spyres-num/src/rosenbrock_coeffs.rs::coeffs_for` | `correct` |
