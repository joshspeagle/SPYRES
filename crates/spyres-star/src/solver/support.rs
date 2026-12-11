// SPDX-License-Identifier: GPL-3.0-or-later
//! Henyey solver domain enforcement (`Bdomain`), trial-state variable
//! synchronization (`set_vars_for_solver`, `check1_chem`, `edit_lnR`),
//! minimum-iteration / accretion surface-entropy revision gating
//! (`force_another_iteration`), and post-convergence sanity checks
//! (`check_after_converge`, `RTI_check_after_converge`) corresponding to
//! `star/private/solver_support.f90`, `star/private/star_utils.f90`, and
//! `star/private/struct_burn_mix.f90` at MESA `26.4.1`.

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{FOUR_THIRDS_PI, LN10};

use crate::controls::StarError;
use crate::evolve::timestep::{TLIM_BAD_XSUM, TLIM_NEG_X};
use crate::state::model::StarModel;

/// Non-retriable fatal abort error used when `&controls::stop_for_bad_nums` is
/// `true` and upstream calls `mesa_error` on a `NaN` or `Inf`
/// (`star/private/solver_support.f90`, `star/private/star_solver.f90`).
#[inline]
#[must_use]
pub(crate) fn fatal_bad_num_error(
    site: &str,
    detail: impl std::fmt::Display,
) -> StarError {
    StarError::InvalidInput(format!(
        "mesa_error (stop_for_bad_nums) in {site}: {detail}"
    ))
}

/// Evaluates the active negative mass-fraction hard limit interpolated by
/// central $\log_{10} T_c$ (`current_min_xa_hard_limit` in
/// `star/private/star_utils.f90:3162-3176`).
#[must_use]
pub fn current_min_xa_hard_limit(model: &StarModel) -> f64 {
    let c = &model.controls;
    let log_tc = model.ln_t[model.nz - 1] / LN10;
    if log_tc <= c.logt_max_for_min_xa_hard_limit {
        c.min_xa_hard_limit
    } else if log_tc >= c.logt_min_for_min_xa_hard_limit_for_hight {
        c.min_xa_hard_limit_for_hight
    } else {
        let alfa = (log_tc - c.logt_max_for_min_xa_hard_limit)
            / (c.logt_min_for_min_xa_hard_limit_for_hight
                - c.logt_max_for_min_xa_hard_limit);
        alfa * c.min_xa_hard_limit_for_hight
            + (1.0 - alfa) * c.min_xa_hard_limit
    }
}

/// Evaluates the active mass-fraction sum deviation hard limit interpolated by
/// central $\log_{10} T_c$ (`current_sum_xa_hard_limit` in
/// `star/private/star_utils.f90:3179-3195`).
#[must_use]
pub fn current_sum_xa_hard_limit(model: &StarModel) -> f64 {
    let c = &model.controls;
    let log_tc = model.ln_t[model.nz - 1] / LN10;
    if log_tc <= c.logt_max_for_sum_xa_hard_limit {
        c.sum_xa_hard_limit
    } else if log_tc >= c.logt_min_for_sum_xa_hard_limit_for_hight {
        c.sum_xa_hard_limit_for_hight
    } else {
        let alfa = (log_tc - c.logt_max_for_sum_xa_hard_limit)
            / (c.logt_min_for_sum_xa_hard_limit_for_hight
                - c.logt_max_for_sum_xa_hard_limit);
        alfa * c.sum_xa_hard_limit_for_hight
            + (1.0 - alfa) * c.sum_xa_hard_limit
    }
}

/// Clips a negative-trending variable step to `min_val`
/// (`Bdomain::clip_so_non_negative` in `star/private/solver_support.f90:715-728`).
pub fn clip_so_non_negative(
    nz: usize,
    nvar: usize,
    nvar_hydro: usize,
    ivar: usize,
    min_val: f64,
    xh_start: &[f64],
    solver_dx: &[f64],
    x_scale: &[f64],
    soln: &mut [f64],
    correction_factor: f64,
) {
    for k in 0..nz {
        let s_idx = k * nvar + ivar;
        let h_idx = k * nvar_hydro + ivar;
        let dval = soln[s_idx] * x_scale[s_idx] * correction_factor;
        let old_val = xh_start[h_idx] + solver_dx[s_idx];
        let new_val = old_val + dval;
        if dval >= 0.0 || new_val >= 0.0 {
            continue;
        }
        let dval_clipped = min_val - old_val;
        soln[s_idx] = dval_clipped / (x_scale[s_idx] * correction_factor);
    }
}

/// Enforces physical domain bounds on the scaled Newton step `soln` and global
/// `correction_factor` (`Bdomain` in `star/private/solver_support.f90:623-730`).
pub fn apply_bdomain(
    model: &StarModel,
    nvar: usize,
    xh_start: &[f64],
    solver_dx: &[f64],
    x_scale: &[f64],
    soln: &mut [f64],
    correction_factor: &mut f64,
) {
    let nz = model.nz;
    if nz == 0 || nvar == 0 {
        return;
    }
    let layout = &model.layout;
    let nvar_hydro = layout.nvar_hydro.min(nvar);
    let c = &model.controls;

    if c.rsp2_flag {
        if let Some(iw) = layout.i_w.filter(|&i| i < nvar) {
            clip_so_non_negative(
                nz,
                nvar,
                layout.nvar_hydro,
                iw,
                0.0,
                xh_start,
                solver_dx,
                x_scale,
                soln,
                *correction_factor,
            );
        }
    }

    if c.rti_flag {
        if let Some(ia) = layout.i_alpha_rti.filter(|&i| i < nvar) {
            clip_so_non_negative(
                nz,
                nvar,
                layout.nvar_hydro,
                ia,
                0.0,
                xh_start,
                solver_dx,
                x_scale,
                soln,
                *correction_factor,
            );
        }
    }

    if layout.i_lum < nvar && c.scale_max_correction_for_negative_surf_lum {
        let ilum = layout.i_lum;
        let dlum_surf = soln[ilum] * x_scale[ilum];
        let old_lum_surf = xh_start[ilum] + solver_dx[ilum];
        let new_lum_surf = old_lum_surf + dlum_surf;
        if new_lum_surf < 0.0 && old_lum_surf > 0.0 {
            // `solver_support.o:5274`: `minsd (%r12), %xmm0` (`src = correction_factor`).
            *correction_factor = f_min_mesa(
                -c.max_frac_for_negative_surf_lum * old_lum_surf / dlum_surf,
                *correction_factor,
            );
        }
    }

    let mut min_alpha = 1.0_f64;
    if !c.do_solver_damping_for_neg_xa || !(c.do_mix || c.do_burn) {
        if min_alpha < 1.0 {
            min_alpha = f_max_mesa(min_alpha, c.corr_coeff_limit);
            *correction_factor *= min_alpha;
        }
        return;
    }

    let mut bad_j = 0_usize;
    let mut bad_k = 0_usize;
    if nvar > nvar_hydro && model.species > 0 {
        let n_chem = (nvar - nvar_hydro).min(model.species);
        let min_xa_hard_limit = current_min_xa_hard_limit(model);
        let eps = -0.5 * min_xa_hard_limit;
        for k in 0..nz {
            let c_base = k * model.species;
            let s_base = k * nvar;
            for j in 0..n_chem {
                let ivar = nvar_hydro + j;
                let old_xa = model
                    .xa_start
                    .get(c_base + j)
                    .copied()
                    .unwrap_or_else(|| model.xa[c_base + j])
                    + solver_dx[s_base + ivar];
                if old_xa <= 1.0e-90 {
                    continue;
                }
                let dxa = soln[s_base + ivar]
                    * x_scale[s_base + ivar]
                    * (*correction_factor);
                let new_xa = old_xa + dxa;
                if new_xa >= 0.0 {
                    continue;
                }
                let alpha = -(old_xa + eps) / dxa;
                if alpha < min_alpha {
                    min_alpha = alpha;
                    // 1-based `bad_j`, `bad_k`
                    // (`star/private/solver_support.f90:695-698`).
                    bad_j = j + 1;
                    bad_k = k + 1;
                }
            }
        }
    }

    // `solver_support.o:5303`: `maxsd 0x49388(%rbx), %xmm6` (`dst = min_alpha`).
    min_alpha = f_max_mesa(min_alpha, c.corr_coeff_limit);
    *correction_factor *= min_alpha;
    // `star/private/solver_support.f90:705-709`: `write(*,4)`, format
    // `(a55,3i12,99(1pd26.16))` (`include/formats`).
    if c.trace_solver_damping && min_alpha < 1.0 && bad_j > 0 {
        println!(
            "{}",
            trace_solver_damping_line(model, bad_j, bad_k, min_alpha)
        );
    }
}

/// The `trace_solver_damping` line of `Bdomain`
/// (`star/private/solver_support.f90:705-709`): `'solver damping to avoid
/// negative mass fractions: ' // trim(chem_isos% name(chem_id(bad_j)))`,
/// `bad_k`, `model_number` and `solver_iter` (`i12`), then `min_alpha`
/// (`1pd26.16`). `bad_j` and `bad_k` are 1-based.
#[must_use]
pub fn trace_solver_damping_line(
    model: &StarModel,
    bad_j: usize,
    bad_k: usize,
    min_alpha: f64,
) -> String {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let name = model
        .chem_id
        .get(bad_j - 1)
        .and_then(|&cid| {
            spyres_chem::NuclideCatalog::builtin_ref().get_by_id(cid)
        })
        .map_or("", |e| e.name.trim());
    format!(
        "{}{:>12}{:>12}{:>12}{}",
        a55(&format!(
            "solver damping to avoid negative mass fractions: {name}"
        )),
        bad_k,
        model.model_number,
        model.aux.solver_iter,
        d26_16(min_alpha)
    )
}

/// Checks whether another Newton iteration must be forced after tolerance
/// convergence (`force_another_iteration` in
/// `star/private/solver_support.f90:772-796`).
pub fn force_another_iteration(
    model: &mut StarModel,
    iter: usize,
    itermin: usize,
) -> bool {
    if iter < itermin {
        return true;
    }
    if model.k_below_just_added > 1
        && model.num_surf_revisions < model.controls.max_num_surf_revisions
    {
        let lns_0 = model.ln_s.first().copied().unwrap_or(0.0);
        // `solver_support.o:4da8`: `maxsd %xmm2, %xmm0` (`dst = surf_lnS`, `src = lnS(1)`).
        if (lns_0 - model.surf_lns).abs()
            > model.controls.max_abs_rel_change_surf_lns
                * f_max_mesa(model.surf_lns, lns_0)
        {
            model.surf_lns = lns_0;
            model.num_surf_revisions += 1;
            model.used_extra_iter_in_solver_for_accretion = true;
            return true;
        }
    }
    false
}

/// Increments `num_solver_setvars` and updates solver variables via
/// [`set_vars_for_solver`] (`set_solver_vars` in
/// `star/private/solver_support.f90:799-806`).
///
/// # Errors
/// Propagates any [`StarError`] from [`set_vars_for_solver`].
pub fn set_solver_vars(
    model: &mut StarModel,
    include_chem: bool,
    xh_start: &[f64],
    solver_dx: &mut [f64],
) -> Result<(), StarError> {
    model.aux.num_solver_setvars += 1;
    set_vars_for_solver(model, include_chem, xh_start, solver_dx)
}

/// Synchronizes `model` structure and composition arrays from
/// `xh_start + solver_dx` and `xa_start + solver_dx`, enforces `hydro_mtx_*`
/// and `check1_chem` hard limits, projects outer face radii via `edit_lnR`, and
/// updates `grav` and `rmid` (`set_vars_for_solver`, `check1_chem`, and
/// `edit_lnR` in `star/private/solver_support.f90:809-1534`).
///
/// # Errors
/// Returns [`StarError::ConvergenceFailure`] if any state variable fails
/// `is_bad_num` or violates `hydro_mtx_*`, `min_xa_hard_limit`, or
/// `sum_xa_hard_limit`, or [`StarError::InvalidInput`] if `stop_for_bad_nums`
/// is true on a bad number.
pub fn set_vars_for_solver(
    model: &mut StarModel,
    include_chem: bool,
    xh_start: &[f64],
    solver_dx: &mut [f64],
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    let nvar_hydro = model.layout.nvar_hydro;
    let nvar = model.layout.nvar(include_chem);
    let min_xa_hard_limit = current_min_xa_hard_limit(model);
    let sum_xa_hard_limit = current_sum_xa_hard_limit(model);
    let stop_for_bad_nums = model.controls.stop_for_bad_nums;

    // `report_dx` (`star/private/solver_support.f90:863-885`).
    if let Some(line) =
        crate::solver::test_partials::solver_test_partials_dx_line(
            model,
            include_chem,
            xh_start,
            solver_dx,
        )?
    {
        println!("{line}");
    }

    if include_chem && model.species > 0 {
        let species = model.species;
        model.xa_sub_xa_start.resize(nz * species, 0.0);
        for k in 0..nz {
            let s_base = k * nvar + nvar_hydro;
            let c_base = k * species;
            for j in 0..species {
                let dx_kj = solver_dx[s_base + j];
                model.xa_sub_xa_start[c_base + j] = dx_kj;
                let xs = model
                    .xa_start
                    .get(c_base + j)
                    .copied()
                    .unwrap_or(model.xa[c_base + j]);
                model.xa[c_base + j] = xs + dx_kj;
            }
        }
    }

    model.xh.resize(nz * nvar_hydro, 0.0);
    model.aux.dxh_lnr.resize(nz, 0.0);
    model.aux.dxh_lnd.resize(nz, 0.0);
    model.aux.dxh_lnt.resize(nz, 0.0);
    model.aux.dxh_v.resize(nz, 0.0);
    model.aux.dxh_u.resize(nz, 0.0);
    model.aux.dxh_alpha_rti.resize(nz, 0.0);
    model.aux.alpha_rti_xh.resize(nz, 0.0);
    let i_lnd = model.layout.i_lnd;
    let i_lnt = model.layout.i_lnt;
    let i_lnr = model.layout.i_lnr;
    let i_lum = model.layout.i_lum;
    let i_v = model.layout.i_v;
    let i_u = model.layout.i_u;
    let i_w = model.layout.i_w;
    let i_hp = model.layout.i_hp;
    let i_alpha_rti = model.layout.i_alpha_rti;
    let i_w_div_wc = model.layout.i_w_div_wc;

    // Upstream runs `set1` on every zone (`solver_support.f90:1006-1014`, an
    // OpenMP loop with no early exit) and returns after the loop, so a zone
    // whose checks fail does not stop the others: `check1_chem` still marks
    // `Tlim_neg_X` for any later zone with `xa < min_xa_hard_limit`
    // (`:1374-1376,1402-1415`), which sets the longer retry hold
    // (`evolve.f90:2269-2273`). Within a zone, the `hydro_mtx_*` bounds and
    // `check1_chem`'s failures end the zone (upstream `return`), and the
    // bad-number checks do not (see `zone_err`). The first failure, by zone
    // and then by check, is the one reported; upstream's message depends on
    // thread order (`:1021-1023`, #157).
    let mut first_err: Option<StarError> = None;
    // A bad-number check sets the zone's `ierr` and continues (`zone_err`).
    // `check1_chem` declares `ierr` `intent(out)` and starts with `ierr = 0`
    // (`:1374-1376, 1399`), so when it runs it clears those errors and only its
    // own failures count for the zone (deferred `#900`); a bad `L` is then
    // still caught by the check after the loop (`:1033-1049`).
    let mut zone_err: Option<StarError>;
    macro_rules! fail {
        ($msg:expr) => {{
            zone_err.get_or_insert(StarError::ConvergenceFailure($msg));
        }};
    }
    macro_rules! fail_zone {
        ($zone:lifetime, $msg:expr) => {{
            let err = zone_err
                .take()
                .unwrap_or(StarError::ConvergenceFailure($msg));
            first_err.get_or_insert(err);
            continue $zone;
        }};
    }
    'zones: for k in 0..nz {
        zone_err = None;
        let h_base = k * nvar_hydro;
        let s_base = k * nvar;
        for j in 0..nvar_hydro {
            model.xh[h_base + j] = xh_start[h_base + j] + solver_dx[s_base + j];
        }

        // `lnT` update and `hydro_mtx_*_logT` domain checks (`solver_support.f90:1138-1187`).
        // Upstream stores `lnT`, `T = exp(lnT)`, and `dxh_lnT` before checking
        // `hydro_mtx_*` bounds (`:1140-1142`) and checks `is_bad_num(T)` (`:1177`).
        let lnt_k = model.xh[h_base + i_lnt];
        let t_k = spyres_math::exp(lnt_k);
        model.ln_t[k] = lnt_k;
        model.t[k] = t_k;
        model.aux.dxh_lnt[k] = solver_dx[s_base + i_lnt];
        let lnt_start_k = model.ln_t_start.get(k).copied().unwrap_or(lnt_k);
        // Upstream MESA `26.4.1` `set_vars_for_solver` (`solver_support.f90:1145-1146,
        // 1157-1158, 1339-1340, 1351-1352`, `#252` under `#169`): compares
        // `min_logT_for_hydro_mtx_max_allowed < ln10 * min(lnT(k), lnT_start(k))`
        // (multiplying `lnT` by `ln10` instead of dividing by `ln10`). Reproduced
        // verbatim for `26.4.1` parity (`CLAUDE.md`, `#252`).
        // `solver_support.o:922, f8f`: `minsd lnT_start, lnT` (`dst = lnT`, `src = lnT_start`).
        let high_t_mtx_gate = model.controls.min_logt_for_hydro_mtx_max_allowed
            < LN10 * f_min_mesa(lnt_k, lnt_start_k);
        if (lnt_k - lnt_start_k).abs()
            > LN10 * model.controls.hydro_mtx_max_allowed_abs_dlogt
            && high_t_mtx_gate
        {
            model.retry_message =
                format!("abs(dlogT) > hydro_mtx_max_allowed_abs_dlogT {k}");
            fail_zone!('zones, format!(
                "abs(dlogT) > hydro_mtx_max_allowed_abs_dlogT at zone {k}"
            ));
        }
        if lnt_k > LN10 * model.controls.hydro_mtx_max_allowed_logt
            && high_t_mtx_gate
        {
            model.retry_message =
                format!("logT > hydro_mtx_max_allowed_logT {k}");
            fail_zone!('zones, format!(
                "logT > hydro_mtx_max_allowed_logT at zone {k}"
            ));
        }
        if lnt_k < LN10 * model.controls.hydro_mtx_min_allowed_logt {
            model.retry_message =
                format!("logT < hydro_mtx_min_allowed_logT {k}");
            fail_zone!('zones, format!(
                "logT < hydro_mtx_min_allowed_logT at zone {k}"
            ));
        }
        if !t_k.is_finite() {
            model.retry_message = String::from("bad num for T");
            if stop_for_bad_nums {
                return Err(fatal_bad_num_error(
                    "set_vars_for_solver",
                    format!("bad num for T at zone {k}: {t_k}"),
                ));
            }
            fail!(format!("bad num for T at zone {k}"));
        }

        // `L` check (`solver_support.f90:1189-1200, 1033-1049`).
        let lum_k = model.xh[h_base + i_lum];
        model.lum[k] = lum_k;
        if !lum_k.is_finite() {
            model.retry_message = String::from("bad num for L");
            if stop_for_bad_nums {
                return Err(fatal_bad_num_error(
                    "set_vars_for_solver",
                    format!("bad num for L at zone {k}: {lum_k}"),
                ));
            }
            fail!(format!("bad num for L at zone {k}"));
        }

        // Optional `RSP2` `w` and `Hp_face` (`solver_support.f90:1202-1228`).
        if let Some(iw) = i_w {
            let mut w_k = model.xh[h_base + iw];
            if w_k < 0.0 {
                let w_fix = model.controls.rsp2.w_fix_if_neg;
                w_k = if w_fix < 0.0 { 0.0 } else { w_fix };
                model.xh[h_base + iw] = w_k;
            }
            if !w_k.is_finite() {
                model.retry_message = String::from("bad num for w");
                if stop_for_bad_nums {
                    return Err(fatal_bad_num_error(
                        "set_vars_for_solver",
                        format!("bad num for w at zone {k}: {w_k}"),
                    ));
                }
                fail!(format!("bad num for w at zone {k}"));
            }
            let et = w_k * w_k;
            model.aux.rsp.et_rsp[k] = et;
            model.aux.etrb[k] = et;
        }
        if let Some(ihp) = i_hp {
            let hp_k = model.xh[h_base + ihp];
            model.aux.rsp.hp_face[k] = hp_k;
            if !hp_k.is_finite() {
                model.retry_message = String::from("bad num for Hp_face");
                if stop_for_bad_nums {
                    return Err(fatal_bad_num_error(
                        "set_vars_for_solver",
                        format!("bad num for Hp_face at zone {k}: {hp_k}"),
                    ));
                }
                fail!(format!("bad num for Hp_face at zone {k}"));
            }
        }

        // Optional `v` and `u` (`solver_support.f90:1230-1256`).
        if let Some(iv) = i_v {
            let v_k = model.xh[h_base + iv];
            model.v[k] = v_k;
            model.aux.dxh_v[k] = solver_dx[s_base + iv];
            if !v_k.is_finite() {
                model.retry_message = String::from("bad num for v");
                if stop_for_bad_nums {
                    return Err(fatal_bad_num_error(
                        "set_vars_for_solver",
                        format!("bad num for v at zone {k}: {v_k}"),
                    ));
                }
                fail!(format!("bad num for v at zone {k}"));
            }
        }
        if let Some(iu) = i_u {
            let u_k = model.xh[h_base + iu];
            model.u[k] = u_k;
            model.aux.dxh_u[k] = solver_dx[s_base + iu];
            if !u_k.is_finite() {
                model.retry_message = String::from("bad num for u");
                if stop_for_bad_nums {
                    return Err(fatal_bad_num_error(
                        "set_vars_for_solver",
                        format!("bad num for u at zone {k}: {u_k}"),
                    ));
                }
                fail!(format!("bad num for u at zone {k}"));
            }
        }

        // Optional `alpha_RTI` (`solver_support.f90:1258-1274`).
        // `#1148`: `solver_support.o` compiles `max(0d0, x(i_alpha_RTI))`
        // (`solver_support.f90:1259`) to `pxor xmm0; maxsd mem(x), xmm0`, keeping
        // `NaN` (flagged as bad num below) and `-0.0`.
        if let Some(ia) = i_alpha_rti {
            let raw_a = model.xh[h_base + ia];
            let a_k = f_max_mesa(0.0, raw_a);
            model.aux.alpha_rti_xh[k] = raw_a;
            model.aux.alpha_rti[k] = a_k;
            model.aux.dxh_alpha_rti[k] = solver_dx[s_base + ia];
            if !a_k.is_finite() {
                model.retry_message = String::from("bad num for alpha_RTI");
                if stop_for_bad_nums {
                    return Err(fatal_bad_num_error(
                        "set_vars_for_solver",
                        format!("bad num for alpha_RTI at zone {k}: {a_k}"),
                    ));
                }
                fail!(format!("bad num for alpha_RTI at zone {k}"));
            }
        }

        // Optional `w_div_wc` (`star/private/solver_support.f90:1276-1293`): explicit
        // comparisons clip finite out-of-range values to `[-0.99, 0.99]` while
        // leaving `NaN` untouched so `!w_k.is_finite()` reports a bad number.
        #[allow(clippy::manual_clamp)]
        if let Some(iwc) = i_w_div_wc {
            let mut w_k = model.xh[h_base + iwc];
            if w_k > 0.99 {
                w_k = 0.99;
            }
            if w_k < -0.99 {
                w_k = -0.99;
            }
            model.aux.w_div_wc[k] = w_k;
            if !w_k.is_finite() {
                model.retry_message =
                    String::from("bad num for w_div_w_crit_roche");
                if stop_for_bad_nums {
                    return Err(fatal_bad_num_error(
                        "set_vars_for_solver",
                        format!(
                            "bad num for w_div_w_crit_roche at zone {k}: {w_k}"
                        ),
                    ));
                }
                fail!(format!("bad num for w_div_w_crit_roche at zone {k}"));
            }
        }

        // `lnR` check (`solver_support.f90:1308-1323`).
        let lnr_k = model.xh[h_base + i_lnr];
        // `s% dxh_lnR(k) = s% solver_dx(i_lnR,k)`, before `edit_lnR`
        // replaces `lnR` and `solver_dx(i_lnR,:)` but not `dxh_lnR`
        // (`star/private/solver_support.f90:1311, 1071-1072, 1516-1534`).
        model.aux.dxh_lnr[k] = solver_dx[s_base + i_lnr];
        model.ln_r[k] = lnr_k;
        model.r[k] = spyres_math::exp(lnr_k);
        if !lnr_k.is_finite() {
            model.retry_message = String::from("bad num for lnR");
            if stop_for_bad_nums {
                return Err(fatal_bad_num_error(
                    "set_vars_for_solver",
                    format!("bad num for lnR at zone {k}: {lnr_k}"),
                ));
            }
            fail!(format!("bad num for lnR at zone {k}"));
        }

        // `lnd` update and `hydro_mtx_*_logRho` domain checks (`solver_support.f90:1325-1372`).
        // Upstream stores `lnd`, `rho = exp(lnd)`, and `dxh_lnd` before
        // `hydro_mtx_*` bounds (`:1326-1328`) and checks `is_bad_num(rho)` (`:1363`).
        let lnd_k = model.xh[h_base + i_lnd];
        let rho_k = spyres_math::exp(lnd_k);
        model.lnd[k] = lnd_k;
        model.rho[k] = rho_k;
        model.aux.dxh_lnd[k] = solver_dx[s_base + i_lnd];
        let lnd_start_k = model.lnd_start.get(k).copied().unwrap_or(lnd_k);
        if lnd_k < LN10 * model.controls.hydro_mtx_min_allowed_logrho {
            model.retry_message =
                format!("logRho < hydro_mtx_min_allowed_logRho {k}");
            fail_zone!('zones, format!(
                "logRho < hydro_mtx_min_allowed_logRho at zone {k}"
            ));
        }
        if lnd_k > LN10 * model.controls.hydro_mtx_max_allowed_logrho
            && high_t_mtx_gate
        {
            model.retry_message =
                format!("logRho > hydro_mtx_max_allowed_logRho {k}");
            fail_zone!('zones, format!(
                "logRho > hydro_mtx_max_allowed_logRho at zone {k}"
            ));
        }
        if (lnd_k - lnd_start_k).abs()
            > LN10 * model.controls.hydro_mtx_max_allowed_abs_dlogrho
            && high_t_mtx_gate
        {
            model.retry_message =
                format!("abs(dlogRho) > hydro_mtx_max_allowed_abs_dlogRho {k}");
            fail_zone!('zones, format!(
                "abs(dlogRho) > hydro_mtx_max_allowed_abs_dlogRho at zone {k}"
            ));
        }
        if !rho_k.is_finite() {
            model.retry_message = format!("bad num for rho {k}");
            if stop_for_bad_nums {
                return Err(fatal_bad_num_error(
                    "set_vars_for_solver",
                    format!("bad num for rho at zone {k}: {rho_k}"),
                ));
            }
            fail!(format!("bad num for rho at zone {k}"));
        }

        // `check1_chem` (`solver_support.f90:1374-1477`).
        if include_chem && model.species > 0 {
            zone_err = None;
            let species = model.species;
            let c_base = k * species;
            if min_xa_hard_limit > -1.0e50 {
                for j in 0..species {
                    if model.xa[c_base + j] < min_xa_hard_limit {
                        model.retry_message =
                            String::from("some xa < min_xa_hard_limit");
                        model.why_tlim_neg_x = true;
                        model.why_tlim = TLIM_NEG_X;
                        fail_zone!('zones, format!(
                            "some xa < min_xa_hard_limit at zone {k}"
                        ));
                    }
                }
            }
            // `#1148`: match upstream `s% xa(j,k) = max(0d0, min(1d0, s% xa(j,k)))`
            // (`solver_support.f90:1423`; SSE2 `minsd`/`maxsd` under
            // `gfortran 15.2 -O2` maps `NaN -> 1.0`, recorded for `#728`).
            let mut sum_xa = 0.0_f64;
            for j in 0..species {
                let x_clamped =
                    f_max_mesa(f_min_mesa(model.xa[c_base + j], 1.0), 0.0);
                model.xa[c_base + j] = x_clamped;
                sum_xa += x_clamped;
            }
            if !sum_xa.is_finite() {
                model.retry_message =
                    String::from("bad num for mass fractions");
                if stop_for_bad_nums {
                    return Err(fatal_bad_num_error(
                        "set_vars_for_solver",
                        format!("bad num for sum_xa at zone {k}: {sum_xa}"),
                    ));
                }
                if model.why_tlim != TLIM_NEG_X {
                    model.why_tlim = TLIM_BAD_XSUM;
                }
                fail_zone!('zones, format!(
                    "bad num for mass fractions at zone {k}"
                ));
            }
            if (sum_xa - 1.0).abs() > sum_xa_hard_limit {
                model.retry_message =
                    String::from("mass fractions > sum_xa_hard_limit");
                if model.why_tlim != TLIM_NEG_X {
                    model.why_tlim = TLIM_BAD_XSUM;
                }
                fail_zone!('zones, format!(
                    "mass fractions > sum_xa_hard_limit at zone {k}: sum_xa = {sum_xa}"
                ));
            }
            if (sum_xa - 1.0).abs() > 1.0e-12 {
                for j in 0..species {
                    model.xa[c_base + j] /= sum_xa;
                }
            }
            let clip_limit = model.controls.xa_clip_limit;
            if clip_limit > 0.0 {
                for j in 0..species {
                    if model.xa[c_base + j] < clip_limit {
                        model.xa[c_base + j] = 0.0;
                    }
                }
            }
        }
        if let Some(err) = zone_err.take() {
            first_err.get_or_insert(err);
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    // `do_lum` check after the loop (`solver_support.f90:1033-1049`).
    if let Some(k) = (0..nz).find(|&k| !model.lum[k].is_finite()) {
        model.retry_message = String::from("bad num for some L");
        if stop_for_bad_nums {
            return Err(fatal_bad_num_error(
                "set_vars_for_solver",
                format!("bad num for some L at zone {k}: {}", model.lum[k]),
            ));
        }
        return Err(StarError::ConvergenceFailure(format!(
            "bad num for some L at zone {k}"
        )));
    }

    // `edit_lnR` (`solver_support.f90:1075-1090, 1516-1534`): project `ln_r`
    // from `R_center`, `dm`, and `rho`, holding `m_grav` fixed, allowing IEEE
    // `-Inf`/`NaN` radius propagation to reach upstream's `is_bad`/retry checks.
    // The solver partials self-test turns it off
    // (`do_edit_lnR = do_lnR .and. (.not. s% doing_check_partials)`, `:1075`).
    let do_edit_lnr = !model.aux.doing_check_partials;
    if do_edit_lnr {
        let mut vol00 =
            FOUR_THIRDS_PI * model.r_center * model.r_center * model.r_center;
        for k in (0..nz).rev() {
            let cell_vol = model.dm[k] / model.rho[k];
            vol00 += cell_vol;
            let lnr_k = spyres_math::log(vol00 / FOUR_THIRDS_PI) / 3.0;
            model.ln_r[k] = lnr_k;
            model.xh[k * nvar_hydro + i_lnr] = lnr_k;
            solver_dx[k * nvar + i_lnr] =
                lnr_k - xh_start[k * nvar_hydro + i_lnr];
        }
    }

    for k in 0..nz {
        // `if (do_edit_lnR) s% r(k) = exp(s% lnR(k))` (`:1078`); otherwise
        // `r` keeps `exp(lnR)` from the variable loop (`:1310`).
        if do_edit_lnr {
            model.r[k] = spyres_math::exp(model.ln_r[k]);
        }
        let r_k = model.r[k];
        model.grav[k] = model.cgrav[k] * model.m_grav[k] / (r_k * r_k);
    }

    model.set_rmid()?;

    // `if (s% rotation_flag) call set_omega(s, 'hydro_mtx')`, with `i_rot`
    // held at its start-of-solve value (`star/private/solver_support.f90:1104-1108`).
    if model.controls.rotation_flag {
        crate::hydro::rotation::set_omega(model);
    }

    Ok(())
}

/// Validates converged thermodynamic and geometric bounds (`check_after_converge`
/// in `star/private/struct_burn_mix.f90:679-721`).
///
/// Upstream stops at the first negative cell volume (`:699-703`) but keeps
/// scanning after a temperature or density bound (`:705-716`), writing a line
/// for each failing cell. The lines are gated on `report`, an unset logical
/// of `do_solver_converge` (`star/private/struct_burn_mix.f90:374`) that the
/// stored MESA 26.4.1 terminal logs show reading as true (#1695), so they
/// print here.
///
/// # Errors
/// Returns a diagnostic string when `R_center > r[nz-1]`, `ln_r[k] <= ln_r[k+1]`,
/// $\log_{10} T \notin [1, 12]$, or $\log_{10} \rho \notin [-30, 12]$.
pub fn check_after_converge(model: &StarModel) -> Result<(), String> {
    use crate::solver::progress::list_text_int;
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let nz = model.nz;
    if nz == 0 {
        return Ok(());
    }
    if model.r_center > 0.0 {
        let r_nz = spyres_math::exp(model.ln_r[nz - 1]);
        if model.r_center > r_nz {
            // Format `2` (`:690-692`).
            println!(
                "{}{:>12}{}{}{}{}{}{}",
                a55("volume < 0 in cell nz"),
                nz,
                d26_16(model.r_center - r_nz),
                d26_16(model.r_center),
                d26_16(r_nz),
                d26_16(model.dm[nz - 1]),
                d26_16(model.rho[nz - 1]),
                d26_16(model.dq[nz - 1]),
            );
            return Err(format!("volume < 0 in cell {}", nz - 1));
        }
    }
    let mut first_bad: Option<String> = None;
    for k in 0..nz.saturating_sub(1) {
        let k1 = k + 1;
        if model.ln_r[k] <= model.ln_r[k + 1] {
            // Format `2` (`:699-701`), then `exit`.
            println!(
                "{}{:>12}{}{}{}{}{}{}",
                a55("after hydro, negative cell volume in cell k"),
                k1,
                d26_16(model.ln_r[k] - model.ln_r[k + 1]),
                d26_16(model.ln_r[k]),
                d26_16(model.ln_r[k + 1]),
                d26_16(model.ln_r_start[k] - model.ln_r_start[k + 1]),
                d26_16(model.ln_r_start[k]),
                d26_16(model.ln_r_start[k + 1]),
            );
            return Err(first_bad.unwrap_or_else(|| {
                format!("after hydro, negative cell volume in cell {k}")
            }));
        }
        let bad = if model.ln_t[k] > LN10 * 12.0 {
            println!(
                "{}{:>12}{}",
                a55("after hydro, logT > 12 in cell k"),
                k1,
                d26_16(model.ln_t[k])
            );
            Some(format!("after hydro, logT > 12 in cell {k}"))
        } else if model.ln_t[k] < LN10 {
            println!(
                "{}",
                list_text_int("after hydro, logT < 1 in cell k", k1 as i64)
            );
            Some(format!("after hydro, logT < 1 in cell {k}"))
        } else if model.lnd[k] > LN10 * 12.0 {
            println!(
                "{}",
                list_text_int("after hydro, logRho > 12 in cell k", k1 as i64)
            );
            Some(format!("after hydro, logRho > 12 in cell {k}"))
        } else if model.lnd[k] < -LN10 * 30.0 {
            println!(
                "{}",
                list_text_int("after hydro, logRho < -30 in cell k", k1 as i64)
            );
            Some(format!("after hydro, logRho < -30 in cell {k}"))
        } else {
            None
        };
        if first_bad.is_none() {
            first_bad = bad;
        }
    }
    first_bad.map_or(Ok(()), Err)
}

/// `RTI_check_after_converge` (`star/private/struct_burn_mix.f90:619-676`),
/// run after a converged solve when `RTI_flag` is set (`:594-595`).
///
/// For every cell with `alpha_RTI(k) >= 1d-10`, and always for `k == nz`,
/// it raises `energy` to `RTI_energy_floor` when below it, and then, whether
/// or not the energy moved, sets the velocity from the kinetic energy
/// `KE + IE_old - IE_new`, writing it back into `xh` (`:633-674`). The round
/// trip through `KE` changes `u` in its last bits even when the energy is
/// unchanged, as upstream does.
///
/// # Errors
/// Returns [`StarError`] only if the EOS tables cannot be loaded. A failed
/// temperature inversion ends the routine with the step accepted, as
/// upstream does (`:644-649`).
pub fn rti_check_after_converge(
    model: &mut StarModel,
) -> Result<(), StarError> {
    if !model.controls.rti_flag || model.nz == 0 {
        return Ok(());
    }
    let nz = model.nz;
    let species = model.species;
    let floor = model.controls.rti_energy_floor;
    let nvar_hydro = model.layout.nvar_hydro;
    let i_lnt = model.layout.i_lnt;

    for k in 0..nz {
        // `if (k < nz .and. s% alpha_RTI(k) < 1d-10) cycle` (`:634`).
        if k + 1 < nz && model.aux.alpha_rti[k] < 1.0e-10 {
            continue;
        }
        let old_energy = model.energy[k];
        let old_ie = old_energy * model.dm[k];
        if model.energy[k] < floor {
            // Take the energy to the floor (`:637-651`).
            model.energy[k] = floor;
            model.ln_e[k] = spyres_math::log(model.energy[k]);
            let log_rho = model.lnd[k] / LN10;
            let xa_k = model.xa[k * species..(k + 1) * species].to_vec();
            // `call set_lnT_for_energy(...); if (ierr /= 0) return`
            // (`:644-649`).
            // The return keeps `converged = .true.` (`:633`) and the caller
            // does not read `ierr` (`:594-595`), so MESA accepts the step:
            // cell `k` keeps the floor energy and its new `lnE`, its `lnT`,
            // `xh` and velocity are left as they were, and the cells after
            // it are not visited (deferred #945).
            let Some(new_lnt) = crate::mesh::remap::set_lnt_for_energy(
                model,
                &xa_k,
                log_rho,
                model.energy[k],
                model.ln_t[k],
            )?
            else {
                return Ok(());
            };
            // `store_lnT_in_xh` then `get_T_and_lnT_from_xh`.
            model.xh[k * nvar_hydro + i_lnt] = new_lnt;
            model.ln_t[k] = model.xh[k * nvar_hydro + i_lnt];
            model.t[k] = spyres_math::exp(model.ln_t[k]);
        }
        let new_ie = model.energy[k] * model.dm[k];
        if model.controls.u_flag {
            // `:653-663` (`struct_burn_mix.o:3e1f`: `pxor %xmm1,%xmm1; maxsd %xmm1,%xmm0`).
            let old_ke = 0.5 * model.dm[k] * model.u[k] * model.u[k];
            let new_ke = f_max_mesa(old_ke + old_ie - new_ie, 0.0);
            let new_u = (new_ke / (0.5 * model.dm[k])).sqrt();
            model.u[k] = if model.u[k] > 0.0 { new_u } else { -new_u };
            if let Some(iu) = model.layout.i_u {
                model.xh[k * nvar_hydro + iu] = model.u[k];
            }
        } else if model.controls.v_flag {
            // `:664-672` (`struct_burn_mix.o:3fc8`: `pxor %xmm1,%xmm1; maxsd %xmm1,%xmm0`).
            let old_ke = 0.5 * model.dm_bar[k] * model.v[k] * model.v[k];
            let new_ke = f_max_mesa(old_ke + old_ie - new_ie, 0.0);
            let new_v =
                (f_max_mesa(new_ke, 0.0) / (0.5 * model.dm_bar[k])).sqrt();
            model.v[k] = if model.v[k] > 0.0 { new_v } else { -new_v };
            if let Some(iv) = model.layout.i_v {
                model.xh[k * nvar_hydro + iv] = model.v[k];
            }
        }
    }
    Ok(())
}
