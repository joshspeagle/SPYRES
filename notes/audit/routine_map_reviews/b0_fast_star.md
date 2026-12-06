# Independent Review of `B0-fast-star` Routine Maps (`star`)

- **Proposal / Branch:** `b0-fast-star` (base commit `bc6a4442`, audited at `b5ce83a8`, part of `#1100`).
- **Upstream:** `MESA 26.4.1` (`star/`: `2,176` routines across `114` manifest files; `pgstar_*` panels remain tracked in `plotting.toml`).
- **Parity Issue:** `#1177` (`mesh_plan::split1`, `rsp_step::calc_Hp_face`, `rsp_step::calc_Lc`).
- **Sampling & Empirical Method (`seed = 20261206`):**
  - **Probed `full` (`79/79` across Parts 1-3; Part 4 had `0` `full`):** `76` `PASS` at `0`-bit diff (or documented quiet-NaN bit-sign equivalence), **`3` over-claims demoted to `partial`** (`mesh_plan.f90::do_mesh_plan::split1`, `rsp_step.f90::calc_Hp_face`, `rsp_step.f90::calc_Lc` in `#1177`).
  - **Sampled Non-Full (`170` = `82` `partial` + `40` `na` + `48` `unmapped` across Parts 1-4):** `1` under-claim promoted `partial -> full` (`adjust_mesh_support.f90::increasing_outward`), `0` wrong targets, `0` not ported.
  - **File statuses & N/A taxonomy:** Kept the `5` `kernel_reference_vectors` files unchanged in status (`diffusion.f90`, `diffusion_support.f90`, `paquette_coeffs.f90`, `phase_separation.f90`, `solve_omega_mix.f90`), lowered `42` `ported_unchecked` files to `partial` (retaining `status = "stub"` on `init.f90`, `relax.f90`, and `set_flags.f90`), raised `11` files from `absent` to `partial` (listed in `b0_fast_star.toml`), shrank `routine_map_allowlist` from `4` to `1` (`rsp_def.f90` stale entries removed), and tagged `11` omitted terminal-output routines (`do_one_utils.f90`, `star_lib.f90`, `star_utils.f90`) with `category = "terminal_output"`.

| Part | Scope | `full` | `partial` | `na` | `unmapped` | Total | Pass 2 Changes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Combined `star` | `st1`–`st12` (excl `pgstar_*`) | `77` | `1313` | `321` | `465` | `2176` | `3` over-claims (`#1177`), `1` under-claim (`increasing_outward`), `11` `absent->partial` files |

## Sampled `full` Audit (`79/79` Probed vs `libstar.a`)

| Routine | Verdict | Notes |
| :--- | :--- | :--- |
| `star/private/adjust_mesh_split_merge.f90::get1_grad` | `PASS` | Verbatim d_left/d_cntr/d_rght <= 0.0 -> 0.0 guard, slope differences, and minmod3(s_l, s_c, s_r) ordering; 12/12 probes (monotone, peak, 0/-0 distances, NaN, +/-Inf, subnormals) yi |
| `star/private/adjust_mesh_split_merge.f90::get_dV` | `PASS` | Private fn using FOUR_THIRDS_PI == const_def::four_thirds_pi with identical rk*rk*rk - rl*rl*rl order (verified via objdump on adjust_mesh_split_merge.o::get_dv.isra.0); 12/12 get_ |
| `star/private/adjust_mesh_split_merge.f90::get_star_PE` | `PASS` | Private fn computing identical -cgrav*(m - 0.5*dm)*dm / (0.5*(r_l + r)) sum across 0..nz (verified via objdump on adjust_mesh_split_merge.o::get_star_pe.isra.0); 5/5 probes (nz=5,  |
| `star/private/adjust_mesh_split_merge.f90::minmod` | `PASS` | Exact line-by-line port preserving .abs() ties, a*b<0/b*c<0 early returns, signed zeros, 0*Inf->NaN, and +/-qNaN/sNaN; 25/25 probes yield 0 bit diffs. |
| `star/private/adjust_mesh_support.f90::get_gval_info::blend_coef` | `PASS` | Exact beta = 2.0*(alfa - 0.5), beta < 0.0 -> coef_start else coef_start*(1.0 - beta) + beta; 144/144 probes produce 0 real diffs (6 pure IEEE quiet-NaN sign/payload diffs across +/ |
| `star/private/auto_diff_support.f90::wrap_ChiRho_00` | `PASS` | Private parameterized helper invoked at rsp2_ad.rs:206,382 with (model.chi_rho[k], I_CHI_RHO); Rule 6(d) 24-slot StarAdOrder1 (Fortran d1Array(25:33) always 0.0); 5/5 direct libsta |
| `star/private/auto_diff_support.f90::wrap_ChiT_00` | `PASS` | Private parameterized helper invoked at rsp2_ad.rs:205,381 with (model.chi_t[k], I_CHI_T); Rule 6(d) 24-slot layout; 5/5 direct libstar.a probes yield 0 bit diffs and Fortran d1Arr |
| `star/private/auto_diff_support.f90::wrap_Cp_00` | `PASS` | Private parameterized helper invoked at rsp2_ad.rs:201,380 with (model.cp[k], I_CP); Rule 6(d) 24-slot layout; 5/5 direct libstar.a probes yield 0 bit diffs and Fortran d1Array(25: |
| `star/private/auto_diff_support.f90::wrap_Peos_00` | `PASS` | Reads peos[k] and ln_peos_ad[k].d1[I_LND_00/I_LNT_00] (populated identically to s% chiRho_for_partials/chiT_for_partials in store_eos_for_cell micro.rs:1104-1105,1188-1189); Rule 6 |
| `star/private/auto_diff_support.f90::wrap_d_00` | `PASS` | Exact from_dlnd_dlnt_00(rho[k], rho[k], 0.0) matching val/i_lnd_00 = s% rho(k) (Rule 6(d) 24-slot StarAdOrder1; d1Array(25:33) == 0); 5/5 direct libstar.a probes yield 0 bit diffs. |
| `star/private/auto_diff_support.f90::wrap_d_m1` | `PASS` | Preserves k == 0 -> ZERO guard and k > 0 I_LND_M1 bits (Rule 6(d) 24-slot layout); 5/5 direct libstar.a probes yield 0 bit diffs and d1Array(25:33) == 0. |
| `star/private/auto_diff_support.f90::wrap_grad_ad_00` | `PASS` | Private parameterized helper invoked at rsp2_ad.rs:225 with (model.grada[k], I_GRAD_AD); Rule 6(d) 24-slot layout; 5/5 direct libstar.a probes yield 0 bit diffs and Fortran d1Array |
| `star/private/auto_diff_support.f90::wrap_opt_time_center_u_00` | `PASS` | Private fn wrapping u_00 and directly reading model.u_start[k] in 0.5*(v_tc + u_start[k]) when using_velocity_time_centering (plus compute_tdc_eq_div_w_face smoke verification); 10 |
| `star/private/auto_diff_support.f90::wrap_opt_time_center_u_m1` | `PASS` | Private fn preserving k == 0 -> ZERO and directly reading model.u_start[k-1] in 0.5*(v_tc + u_start[k-1]); 10/10 direct libstar.a probes (time_centered false/true) yield 0 bit diff |
| `star/private/auto_diff_support.f90::wrap_r_00` | `PASS` | Sets val = r[k] and d1[I_LNR_00] = r[k] (Rule 6(d) 24-slot layout); 5/5 direct libstar.a probes yield 0 bit diffs and d1Array(25:33) == 0. |
| `star/private/auto_diff_support.f90::wrap_r_m1` | `PASS` | Private fn preserving k == 0 -> ZERO guard and setting r[k-1] / I_LNR_M1 (Rule 6(d) 24-slot layout); 5/5 direct libstar.a probes yield 0 bit diffs. |
| `star/private/auto_diff_support.f90::wrap_r_p1` | `PASS` | Private fn handling k+1 < nz -> (r[k+1], I_LNR_P1) and innermost k+1 == nz -> (r_center, 0.0); 7/7 direct libstar.a probes (incl. nz=1 r_center=-0.0/+qNaN) yield 0 bit diffs. |
| `star/private/auto_diff_support.f90::wrap_u_00` | `PASS` | Private fn constructing variable(u[k], I_V_00) (Rule 6(d) 24-slot layout); 5/5 direct libstar.a probes yield 0 bit diffs and d1Array(25:33) == 0. |
| `star/private/auto_diff_support.f90::wrap_u_m1` | `PASS` | Private fn preserving k == 0 -> ZERO guard and variable(u[k-1], I_V_M1) (Rule 6(d) 24-slot layout); 5/5 direct libstar.a probes yield 0 bit diffs. |
| `star/private/diffusion.f90::positivity` | `PASS` | Identical lambda damping loop, 1e-99/0.0 guards, 0.8*lambda under-correction, and NaN handling; drops unused Fortran num_iters arg, uses 0-based nzlo..=nzhi and contiguous row-majo |
| `star/private/diffusion_support.f90::bitsafe_erf_fit` | `PASS` | Verbatim Abramowitz-Stegun constants and formula using spyres_math::exp (crlibm exp_rd matching diffusion_support.o __crmath_MOD_exp_r_dp_ via star_private_def); 22/22 probes (+/-0 |
| `star/private/diffusion_support.f90::get_Dstar_OCP` | `PASS` | Verbatim Caplan-Bauer-Freeman (2022) Eq. 5 constants and CRMATH pow/exp/log ops under NumericsMode::Strict; 100/100 (Gamma, kappa) probes yield 0 real diffs (4 pure IEEE quiet-NaN  |
| `star/private/element_diffusion.f90::finish_element_diffusion` | `PASS` | Exact (energy_start[k] - energy[k]) / dt loop across 0..nz with resize(nz, 0.0); direct libstar.a probe yields 0 bit diffs across all 25 non-empty evaluations (dt > 0, dt < 0, +/-0 |
| `star/private/hydro_rotation.f90::w_div_w_roche_omega` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 28 f64 probes (normal/rapid/critical/over-critical omega, omega=+/-0.0, negative rpsi/m, c |
| `star/private/hydro_rotation.f90::w_div_w_roche_jrot` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 25 f64 probes (jrot=0..1e24, +/-0.0, negative rpsi/m, max_w bounds, +/-Inf, +/-qNaN, flag= |
| `star/private/hydro_rotation.f90::rpsi_from_re_factor` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 14 f64 probes across +/-0.0, subnormals, w=0.5/0.9/0.99, negatives, +/-Inf, +/-qNaN (field |
| `star/private/hydro_rotation.f90::re_from_rpsi_factor` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 14 f64 probes across +/-0.0, subnormals, w=0.5/0.9/0.99, negatives, +/-Inf, +/-qNaN (field |
| `star/private/hydro_rotation.f90::A` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 14 f64 probes across +/-0.0, subnormals, w=0.5/0.9/0.99, negatives, +/-Inf, +/-qNaN (field |
| `star/private/hydro_rotation.f90::B` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 14 f64 probes across +/-0.0, subnormals, w=0.5/0.9/0.99, negatives, +/-Inf, +/-qNaN (field |
| `star/private/hydro_rotation.f90::C` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 14 f64 probes across +/-0.0, subnormals, w=0.5/0.9/0.99, negatives, +/-Inf, +/-qNaN (field |
| `star/private/hydro_rotation.f90::sigmoid` | `PASS` | Verbatim Fabry et al. (2022) rational sigmoid with exact x<=x1/x>=x2 cutoffs and 1-u^2(3-2u) cubic smoothstep; 12 f64 probes across interior (0.95), boundary (0.90), >xmax2, <0, +/ |
| `star/private/magnetic_diffusion.f90::calc_eta` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 11 f64 probes across physical sigma (1e12..1e20), subnormal, near-overflow (1e305), +/-0.0 |
| `star/private/magnetic_diffusion.f90::sige1` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 19 f64 probes across physical regimes, exact T=4.2e5 threshold & adjacent ULP, +/-0.0, neg |
| `star/private/magnetic_diffusion.f90::sige2` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 10 f64 probes across physical regimes, +/-0.0, zero kap_cond, +/-Inf, qNaN with 10/10 exac |
| `star/private/magnetic_diffusion.f90::sige3` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 16 f64 probes across physical regimes, +/-0.0, negatives, +/-Inf, +/-qNaN with 16/16 exact |
| `star/private/mass_utils.f90::reconstruct_m` | `PASS` | Exact binary128 Quad / AccurateReal port matching upstream mass_utils.f90; 8 binary128 Quad probes (large cancellation 1e20+1-1e20, j=1..nz+1, +/-0.0, +Inf, qNaN). All finite, +/-0 |
| `star/private/mass_utils.f90::reconstruct_xm` | `PASS` | Exact binary128 Quad / AccurateReal port matching upstream mass_utils.f90; 8 binary128 Quad probes (large cancellation, j=0..nz, +/-0.0, +Inf, qNaN). All finite, +/-0.0, 1+2^-112 Q |
| `star/private/mass_utils.f90::accurate_mass_difference` | `PASS` | Exact binary128 Quad / AccurateReal port matching upstream mass_utils.f90; 8 binary128 Quad probes (1+2^-112 Quad tail test, j/k edge & nz+1, +/-0.0 sign cancellation, qNaN). All f |
| `star/private/mass_utils.f90::make_compressed_intersect` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 7 mesh scenarios / 40 binary128+interval outputs (nz=1 mass gain/loss/equal, nz=5/6 mixed  |
| `star/private/mass_utils.f90::find_i_ranges` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 7 mesh scenarios / 27 (i_min, i_max) outputs matching find_i_ranges with 27/27 exact bit m |
| `star/private/mass_utils.f90::prepare_pass_fraction` | `PASS` | Exact binary128 Quad / AccurateReal port matching upstream mass_utils.f90; 7 mesh scenarios / 27 PREPPF_RNG + 40 PREPPF_VAL binary128 outputs (incl. 0/0 qNaN at case 3 j=0 i=1). Al |
| `star/private/mass_utils.f90::compute_pass_fraction` | `PASS` | Exact binary128 Quad / AccurateReal port matching upstream mass_utils.f90; 7 mesh scenarios / 131 binary128 outputs across all (i, j) pairs. All finite, +/-0.0, 1+2^-112 Quad compe |
| `star/private/mass_utils.f90::find_j_ranges` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 7 mesh scenarios / 20 (j_min, j_max) outputs across +/- mass_flux signs with 20/20 exact b |
| `star/private/mass_utils.f90::integrate_conserved` | `PASS` | Exact binary128 Quad / AccurateReal port matching upstream mass_utils.f90; 7 mesh scenarios / 45 f64 outputs (exact Quad compensation, -0.0 preservation, mass loss/gain, Inf/NaN pr |
| `star/private/mesh_plan.f90::do_mesh_plan::split1` | `OVER_CLAIM` | OVER_CLAIM under Refined Rule 6 (demote full -> partial): Fortran star/private/mesh_plan.f90:404-408 increments `nz_new = nz_new + 1` (4 -> 5) BEFORE checking `max_allowed_nz > 0 . |
| `star/private/mesh_plan.f90::do_mesh_plan::is_convective_boundary` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 3 profiles / 11 queries (interior boundaries, surface/center boundaries, nz=1) with 11/11  |
| `star/private/mesh_plan.f90::do_mesh_plan::is_crystal_boundary` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 3 profiles / 13 queries (do_phase_separation=F/T, m==mc equality, k=nz, NaN propagation) w |
| `star/private/mix_info.f90::remove_embedded_semiconvection::clean_region` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 9 CLEAN_REGION profiles (66 zone outputs) + 3 end-to-end REM_EMBEDDED profiles (23 zone ou |
| `star/private/mod_typical_charge.f90::chi_info` | `PASS` | Exact IEEE-754 / logical semantics matching upstream Fortran source (`debug == release`); 18 vectors / 72 f64 outputs across He/H/C/O regimes, T/rho/z1/a1=+/-0.0, negatives, +/-Inf |
| `star/private/overshoot_utils.f90::eval_conv_bdy_k` | `PASS` | Exact 0-based usize zone index port (mixing_state.rs:81: conv_bdy_loc converted from 1-based Fortran); 10 boundary queries (nz=10; top loc=1,5,9,10,11; bottom loc=1,2,10,11,12) yie |
| `star/private/phase_separation.f90::blouin_delta_xo` | `PASS` | Exact Blouin et al. formula and polynomial coefficients preserving IEEE-754 signed zeros, +/-Inf (1/0 at Xin=-3.0), +/-qNaN, sNaN, and subnormals; 22/22 probes match 0-bit in debug |
| `star/private/phase_separation.f90::blouin_delta_xne` | `PASS` | Exact Blouin et al. xne polynomial and inverse mass-fraction transform; 22/22 probes (including Xin=-4.0 -> +Inf, -0.0, +/-Inf, +/-qNaN, sNaN) match 0-bit in debug & release. |
| `star/private/pre_ms_model.f90::build1_pre_ms_model::unpack_eos_results` | `PASS` | Private struct return EosUnpacked::from_eos unpacking the identical 10 fields from EosEvalOutput (chiRho, chiT, Cp, grada, lnfree_e, d_dlnd/d_dlnt, eta, d_dlnd/d_dlnt) under Rule 6 |
| `star/private/relax.f90::setup_before_relax` | `PASS` | Mutates dxdt_nuc_factor=0, max_age=1e50, max_age_in_days=1e50, max_age_in_seconds=Some(1e50), max_timestep_factor=2, invokes turn_off_winds, and sets max_model_number=None (Rule 6( |
| `star/private/relax.f90::turn_off_winds` | `PASS` | Zeroes mass_change, all 8 wind scaling factors (+0.0), and sets use_other_wind=false identically to relax.f90:3890-3902; 10/10 fields match 0-bit. |
| `star/private/rotation_mix_info.f90::zero_if_tiny` | `PASS` | Exact `if dc[k] < clip_d_limit { dc[k] = 0.0 }` loop over 0..nz preserving IEEE NaN/edge comparisons, -0.0 when not < tiny, and nz=0 no-op; 61/61 probes match 0-bit. |
| `star/private/rsp_def.f90::turn_off_time_weighting` | `PASS` | Sets all 9 primary weights to 1.0 and 9 complementary weights to +0.0 on RspDerivedConsts (Rule 6(d) struct method vs Fortran module globals); 18/18 fields match 0-bit. |
| `star/private/rsp_def.f90::turn_on_time_weighting` | `PASS` | Copies 9 config weights and computes 1.0 - w for all 9 complements identically (including -0.0 -> +1.0, +/-Inf, +/-qNaN, sNaN); 108/108 outputs match 0-bit. |
| `star/private/rsp_lina.f90::SORT` | `PASS` | Exact Numerical Recipes heapsort matching ra, rb, and 1-based permutation indices across n=2..7, duplicates, -0.0, +/-Inf, and qNaN (60/60 0-bit). Returns vec![] at n=0 and panics  |
| `star/private/rsp_step.f90::set_f_Edd` | `PASS` | Sets f_edd_rsp[k] = 1/3 (0x3fd5555555555555) for k in 0..nz and g_edd = 1/3; upstream always sets ierr=0 unconditionally with no error branch so dropping unused ierr has zero obser |
| `star/private/rsp_step.f90::save_start_vars` | `PASS` | Copies all 18 dynamic/thermodynamic/flux RSP vectors verbatim including signed zeros, +/-Inf, qNaN, sNaN; 90/90 fields match 0-bit. |
| `star/private/rsp_step.f90::calc_Prad` | `PASS` | Exact evaluation order for Prad and derivatives d_Pr_der, d_Pr_dVol, d_Pr_dr_00, d_Pr_dr_in including -0.0, +Inf, qNaN edge inputs; 34/34 outputs match 0-bit. |
| `star/private/rsp_step.f90::calc_Hp_face` | `OVER_CLAIM` | OVER_CLAIM (demote full -> partial): hyd_vars.rs:143,151-154,175-176 precomputes p_k = model.pgas[k0] + model.prad[k0] and adds v_k*(dpg+dpr) + (pgas+prad), reassociating upstream  |
| `star/private/rsp_step.f90::calc_Y_face` | `PASS` | Exact floating-point formula, boundary k, and 9 partial derivatives across i=1..nz and -0.0/qNaN edge inputs; 53/53 outputs match 0-bit. |
| `star/private/rsp_step.f90::calc_PII_face` | `PASS` | Exact evaluation order for PII and all 9 partials across i=1..nz and -0.0/qNaN edge inputs; 52/52 outputs match 0-bit. |
| `star/private/rsp_step.f90::calc_Pvsc` | `PASS` | Exact artificial-viscosity threshold (dv <= 0, cq=0, -0.0, qNaN) and 5 partials across all 35 probed values; 35/35 match 0-bit. |
| `star/private/rsp_step.f90::calc_Pturb` | `PASS` | Exact ibotom boundary zeroing, Ptrb, and 4 partials across i=1..5 and -0.0/+Inf/qNaN edge inputs; 31/31 outputs match 0-bit. |
| `star/private/rsp_step.f90::zero_boundaries` | `PASS` | Zeroes the exact upstream subset of Eq/Chi/COUPL/Ptrb arrays and 24 partials for i in 1..=ibotom and i=nzn (leaving unzeroed arrays like dPtrb_dVol_00 untouched); 37/37 outputs (ib |
| `star/private/rsp_step.f90::calc_Lc` | `OVER_CLAIM` | OVER_CLAIM (demote full -> partial): RspLcOut / calc_lc (hyd_flux.rs:28-41,129-191) completely omits 2 non-constant, nonzero intent(out) outputs present in upstream public :: calc_ |
| `star/private/rsp_step.f90::turbulent_energy_eqn` | `PASS` | Matches HR and all 21 HD band columns 114/114 (0-bit in debug & release) across ibotom=2 i=1..5, boundary conditionals (i<=ibotom, ibotom+1, nzn-1, nzn), alfa=0, -0.0, and qNaN; pa |
| `star/private/rsp_step.f90::erad_eqn` | `PASS` | Upstream erad_eqn (rsp_step.f90:3569-3577) delegates unconditionally to T_form_of_erad_eqn; 10/10 isolated probes match 0-bit. |
| `star/private/rsp_step.f90::T_form_of_erad_eqn` | `PASS` | Uses spyres_math::powi_f90 matching gfortran T**4 and identical HD/HR order across i=1..5, T=-0.0, ulp4, +Inf, qNaN; 117/117 outputs match 0-bit. |
| `star/private/solve_omega_mix.f90::do_solve_omega_mix::create_matrix_and_rhs` | `PASS` | 128-bit IEEE binary128 Quad arithmetic across nz=1, nz=5 (implicit torque on/off), -0.0, equal omega, and full non-f64 113-bit Quad q113 with -0.0/+Inf/qNaN: 46/50 exact 128-bit ma |
| `star/private/star_solver.f90::do_solver::apply_coeff` | `PASS` | Operates on flattened column-major (i, k) slices (Rule 6(d) layout equivalence) preserving coeff==1.0 and just_use_dx branches and -0.0; 48/48 outputs match 0-bit. |
| `star/private/star_solver.f90::do_solver::eval_slope` | `PASS` | Accumulates by variable index i in 0..nvar over k in 0..nz identically to Fortran dot_product loop; 4/4 outputs (std, nvar=0, nz=0, +Inf*0->qNaN) match 0-bit. |
| `star/private/star_solver.f90::do_solver::eval_f` | `PASS` | Identical 0.5 * sum_{k,i} equ[i,k]^2 loop order; 4/4 outputs (std, nvar=0, nz=0, qNaN) match 0-bit. |
| `star/private/star_utils.f90::total_angular_momentum` | `PASS` | Verbatim rotation_flag guard and dm_bar[k]*j_rot[k] sum across 0..nz; 4/4 probes (rotf, rott, nz=0, qNaN) match 0-bit. |
| `star/private/star_utils.f90::eval_irradiation_heat` | `PASS` | Verbatim column-depth heating formula preserving flux!=0.0 (-0.0 -> +0.0), partial-zone boundary interpolation, +Inf, qNaN, and col=0 (0/0 -> qNaN); 13/13 probes match 0-bit. |
| `star/private/timestep.f90::filter_dt_next::limiter` | `PASS` | Uses spyres_math::atan (CRMATH atan_r_dp_ in NumericsMode::Strict) matching MESA math_lib atan across -1e100..+1e100 and all 13 IEEE edge cases (+/-0.0, +/-Inf, +/-qNaN, sNaN, subn |

## Sampled Non-Full Audit (`170` Routines across Parts 1-4)

| Routine | Class | Verdict |
| :--- | :--- | :--- |
| `star/private/history.f90::history_getval` | `partial` | `CONFIRMED_PARTIAL` |
| `star/job/run_star_support.f90::do_star_job_controls_after::do_relax_initial_angular_momentum` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/auto_diff_support.f90::wrap_v_p1` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/conv_premix.f90::update_model_` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/history.f90::do_history_info` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/diffusion.f90::do_solve_diffusion::solve_with_isolve` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/diffusion_procs.f90::smooth_x` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/auto_diff_support.f90::wrap_w_m1` | `partial` | `CONFIRMED_PARTIAL` |
| `star/job/other_extras.f90::null_data_for_extra_profile_columns` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/element_diffusion.f90::do_element_diffusion::set1_extras` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/conv_premix.f90::update_zone_info_` | `partial` | `CONFIRMED_PARTIAL` |
| `star/job/run_star_support.f90::do_load1_star` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/eos_support.f90::solve_eos_given_PgasT` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/evolve.f90::do_step_part2` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/conv_premix.f90::save_model_` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/adjust_mesh_support.f90::increasing_outward` | `partial` | `UNDER_CLAIM` |
| `star/private/diffusion_procs.f90::set1_g_rad_hu` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/evolve.f90::check_for_extra_heat` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/conv_premix.f90::set_penetration_velocities_` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/diffusion_procs.f90::setup_struct_info` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/alloc.f90::star_info_old_arrays` | `na` | `CONFIRMED_NA` |
| `star/private/adjust_xyz.f90::read_xa::cleanup` | `na` | `CONFIRMED_NA` |
| `star/other/sample_pgstar_plot.f90::set_my_namelist_defaults` | `na` | `CONFIRMED_NA` |
| `star/private/alloc.f90::fill_ad_with_NaNs` | `na` | `CONFIRMED_NA` |
| `star/private/adjust_mesh.f90::remesh::do_alloc3` | `na` | `CONFIRMED_NA` |
| `star/private/alloc.f90::get_integer_work_array::get1` | `na` | `CONFIRMED_NA` |
| `star/private/alloc.f90::non_crit_get_quad_array` | `na` | `CONFIRMED_NA` |
| `star/private/do_one_utils.f90::output_terminal_summary` | `na` | `CONFIRMED_NA` |
| `star/job/gyre_in_mesa_extras_finish_step.inc::gyre_in_mesa_extras_finish_step` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/auto_diff_support.f90::get_w_start` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/job/run_star_support.f90::stop_is_requested` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/diffusion.f90::get_min_number_of_classes` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/auto_diff_support.f90::wrap_u_face_00` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/other/other_kap.f90::null_other_kap_get_op_mono` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/other/other_diffusion.f90::null_other_diffusion` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/auto_diff_support.f90::wrap_latent_ddlnRho_00` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/other/other_net_get.f90::null_other_net_get` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/auto_diff_support.f90::wrap_s_00` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/eos_support.f90::solve_eos_given_DS` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/auto_diff_support.f90::wrap_ChiRho_p1` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/hydro_eqns.f90::PT_eqns_surf::set_Tsurf_BC` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_vars.f90::unpack_xh` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/ionization_potentials.f90::set_ionization_potentials` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/mesh_adjust.f90::do_lnR_and_lnd` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/mesh_functions.f90::get_net_iso` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_rsp2_support.f90::remesh_for_RSP2::rescale_xa` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_chem_eqns.f90::do1_chem_eqns` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/mix_info.f90::close_thermohaline_gaps` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/init.f90::model_builder::done_relax_after_create_pre_ms_model` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_eqns.f90::eval_equ_for_solver::check_dxa` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/mix_info.f90::do_mix_envelope` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/net.f90::get_screening_mode` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/kap_support.f90::setup_for_op_mono` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_rotation.f90::set_rotation_info` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/mesh_plan.f90::do_mesh_plan::smooth_new_points` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/net.f90::default_set_rate_factors` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/init_model.f90::get_zams_model` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/mesh_functions.f90::set_mesh_function_data::do1_xa_function` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_rsp2.f90::compute_Dr` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_rsp2.f90::Hp_face_for_rsp2_eqn` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/hydro_momentum.f90::get1_momentum_eqn::check_dequ` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_dpg_dnu.f90::do_dPg_dnu_Plot` | `na` | `CONFIRMED_NA` |
| `star/private/mesh_adjust.f90::do_mesh_adjust::dealloc` | `na` | `CONFIRMED_NA` |
| `star/private/init.f90::set_colors_handles` | `na` | `CONFIRMED_NA` |
| `star/private/net.f90::show_stuff` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_ctrls_io.f90::set_default_pgstar_controls` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_ctrls_io.f90::read_pgstar` | `na` | `CONFIRMED_NA` |
| `star/private/micro.f90::shutdown_microphys` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_color_magnitude.f90::do_Color_Magnitude4_plot` | `na` | `CONFIRMED_NA` |
| `star/private/history_specs.f90::add_history_columns::count_specs` | `na` | `CONFIRMED_NA` |
| `star/private/mix_info.f90::set_dPdr_dRhodr_info::slope_limit` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/history_specs.f90::add_history_columns::do_rate` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/mesh_plan.f90::do_mesh_plan::check_before_smooth` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/mesh_adjust.f90::do_xh_pt_var` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/hydro_eqns.f90::equ_extra_profile_columns` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/hydro_eqns.f90::do1_dj_rot_dt_eqn` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/init_model.f90::get_revised_mass` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/hydro_eqns.f90::equ_data_for_extra_profile_columns` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/init.f90::doing_restart` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/mesh_plan.f90::do_mesh_plan::test_new` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/pulse_utils.f90::eval_face` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/rsp_step.f90::do1_specific_volume` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/star_bcyclic.f90::bcyclic_factor` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/timestep.f90::filter_dt_next` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/star_utils.f90::get_r_from_xh` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/star_utils.f90::smooth` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/rsp_eval_eos_and_kap.f90::eval1_mesa_eosDE_and_kap` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/profile.f90::do_profile_info::do_integer` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/starspots.f90::starspot_tweak_PT` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/solver_support.f90::sizequ` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/pulse_gyre.f90::get_gyre_data::store_point_data_ctr` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/struct_burn_mix.f90::check_after_converge` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/timestep.f90::check_dlgT_change` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/star_bcyclic.f90::cycle_solve` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/relax.f90::relax_Y_check_model` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/star_utils.f90::cell_specific_total_energy` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/timestep.f90::check_lgL_z_change` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/solver_support.f90::Bdomain` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/star_utils.f90::cell_specific_PE_qp` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/rsp.f90::get_GRPDV` | `partial` | `CONFIRMED_PARTIAL` |
| `star/private/pgstar_mixing_ds.f90::MixDs_plot::mixing_line_legend` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_l_r.f90::do_L_r_Plot` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_hist_track.f90::do_Hist_Track` | `na` | `CONFIRMED_NA` |
| `star/private/star_private_def.f90::free_star` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_profile_panels.f90::Profile_Panels6_plot` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_kipp.f90::do_Kipp_Plot::setup_L_yaxis` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_summary.f90::do_Text_Summary8_plot` | `na` | `CONFIRMED_NA` |
| `star/private/star_bcyclic.f90::bcyclic_factor::dealloc` | `na` | `CONFIRMED_NA` |
| `star/private/solve_omega_mix.f90::do_solve_omega_mix::do_alloc` | `na` | `CONFIRMED_NA` |
| `star/private/pgstar_stub.f90::show_age_pgstar` | `na` | `CONFIRMED_NA` |
| `star/private/star_utils.f90::interp_xa_to_pt` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/profile.f90::do_get_num_standard_profile_columns` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/star_job_ctrls_io.f90::set_star_job` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/profile_getval.f90::getval_for_profile::get_brunt_N_div_r_integral` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/tdc_hydro_support.f90::remesh_for_TDC_pulsations` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/relax.f90::relax_opacity_max_check_model` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/relax.f90::do_relax_dxdt_nuc_factor` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/star_utils.f90::get_log_concentration` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/remove_shells.f90::do_remove_center_by_logRho` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/private/star_utils.f90::foreach_cell` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_evolve_step` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_set_vars` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::get_current_z_in_section` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::check_for_after_He_burn` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_get_atm_PT` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_relax_Z` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::read_star_job` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_relax_composition` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::check_change_integer_timestep_limit` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_set_qs` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_change_to_new_net` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_set_net` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_relax_angular_momentum` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_relax_tau_factor` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::get_current_z_at_point` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_adjust_net` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_remove_center_by_entropy` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::get_current_z` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_mlt_gradT` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_evolve_step_part2` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_get_eos` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::star_set_z` | `partial` | `CONFIRMED_PARTIAL` |
| `star/public/star_lib.f90::pgstar_show_model_number` | `na` | `CONFIRMED_NA (pgstar_plotting)` |
| `star/public/star_lib.f90::update_pgstar_plots` | `na` | `CONFIRMED_NA (pgstar_plotting)` |
| `star/public/star_lib.f90::pgstar_show_box` | `na` | `CONFIRMED_NA (pgstar_plotting)` |
| `star/public/star_lib.f90::star_get_peos` | `na` | `CONFIRMED_NA (stub)` |
| `star/public/star_lib.f90::star_do_garbage_collection` | `na` | `CONFIRMED_NA (fortran_global)` |
| `star/public/star_lib.f90::show_log_description` | `na` | `CONFIRMED_NA (fortran_io)` |
| `star/public/star_lib.f90::star_set_kap_and_eos_handles` | `na` | `CONFIRMED_NA (fortran_global)` |
| `star/public/star_lib.f90::set_pgstar_xaxis_bounds` | `na` | `CONFIRMED_NA (pgstar_plotting)` |
| `star/public/star_lib.f90::star_dealloc_extras` | `na` | `CONFIRMED_NA (fortran_mem)` |
| `star/public/star_lib.f90::pgstar_show_right_axis_label_pgmtxt` | `na` | `CONFIRMED_NA (pgstar_plotting)` |
| `star/public/star_lib.f90::write_terminal_summary` | `na` | `CONFIRMED_NA (fortran_io)` |
| `star/public/star_lib.f90::pgstar_write_plot_to_file` | `na` | `CONFIRMED_NA (pgstar_plotting)` |
| `star/public/star_lib.f90::star_remove_center_by_c12_o16` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::smooth_xa_by_boxcar_mass` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::write_star_job` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_remove_surface_by_radius_cm` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::set_dir_for_logs_and_profiles` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_relax_eps_nuc_factor` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::get_dt_next` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_relax_Tsurf_factor` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_remove_center_by_logRho` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_relax_R_center` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_zones` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/work/src/run.f90::run` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_remove_center_to_reduce_co56_ni56` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::eval_tau_at_r` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_relax_opacity_factor` | `unmapped` | `CONFIRMED_UNMAPPED` |
| `star/public/star_lib.f90::star_remove_center_at_cell_k` | `unmapped` | `CONFIRMED_UNMAPPED` |
