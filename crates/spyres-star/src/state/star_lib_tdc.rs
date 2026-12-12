// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotation `j_rot_flag` toggling and TDC pulsation remeshing helpers from
//! `star/private/set_flags.f90` (`set_j_rot_flag` `:648-715`,
//! `set_TDC_to_RSP2_mesh` `:291-322`) and `star/private/tdc_hydro_support.f90`.

use spyres_autodiff::f_max_mesa;
use spyres_const::{FOUR_THIRDS_PI, LN10, PI4};
use spyres_eos::{eos_dt_get_t, WHICH_OTHER_LOG_PTOT};
use spyres_interp1d::interpolate_vector_pm;
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::evolve::support::set_vars_for_new_step;
use crate::hydro::vars::{set_hydro_vars_with_skips, SetHydroVarsSkips};
use crate::micro::micro::builtin_helm_table;
use crate::rsp::rsp2_eqns::eval_rsp2_hp_face_zone;
use crate::state::model::StarModel;

/// Unwired per-model `j_rot_flag` state corresponding to `s% j_rot_flag` and
/// `s% i_j_rot` until `controls::VarLayout` wires `j_rot_flag` in PR-b.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JRotFlagState {
    /// Whether `j_rot` is a hydro solver variable (`j_rot_flag`).
    pub j_rot_flag: bool,
    /// 0-based `i_j_rot` row index inside `xh` when `j_rot_flag` is true.
    pub i_j_rot: Option<usize>,
}

fn delete_xh_row(buf: &mut Vec<f64>, nz: usize, old_nvar: usize, row: usize) {
    if buf.len() < nz * old_nvar || old_nvar == 0 || row >= old_nvar {
        return;
    }
    let new_nvar = old_nvar - 1;
    let mut next = vec![0.0_f64; nz * new_nvar];
    for k in 0..nz {
        let src = &buf[k * old_nvar..(k + 1) * old_nvar];
        let dst = &mut next[k * new_nvar..(k + 1) * new_nvar];
        dst[..row].copy_from_slice(&src[..row]);
        dst[row..].copy_from_slice(&src[(row + 1)..]);
    }
    *buf = next;
}

fn insert_xh_row(buf: &mut Vec<f64>, nz: usize, old_nvar: usize, row: usize) {
    if buf.len() < nz * old_nvar {
        return;
    }
    let new_nvar = old_nvar + 1;
    let mut next = vec![0.0_f64; nz * new_nvar];
    for k in 0..nz {
        let src = &buf[k * old_nvar..(k + 1) * old_nvar];
        let dst = &mut next[k * new_nvar..(k + 1) * new_nvar];
        dst[..row].copy_from_slice(&src[..row]);
        dst[row] = 0.0;
        dst[(row + 1)..].copy_from_slice(&src[row..]);
    }
    *buf = next;
}

/// Toggles `j_rot` as a hydro variable on `model`, inserting or deleting its
/// slot across `xh` and `xh_start` and refreshing layout counts
/// (`set_j_rot_flag` in `star/private/set_flags.f90:648-715`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `j_rot_flag` is inconsistent with
/// `state.i_j_rot`.
pub fn set_j_rot_flag(
    model: &mut StarModel,
    state: &mut JRotFlagState,
    j_rot_flag: bool,
) -> Result<(), StarError> {
    if state.j_rot_flag == j_rot_flag {
        return Ok(());
    }
    let nz = model.nz;
    let old_nvar = model.layout.nvar_hydro;
    if j_rot_flag {
        let row = old_nvar;
        insert_xh_row(&mut model.xh, nz, old_nvar, row);
        insert_xh_row(&mut model.xh_start, nz, old_nvar, row);
        // NOTE(PR-b): StarModel omits `xh_old`; update it too once wired.
        state.j_rot_flag = true;
        state.i_j_rot = Some(row);
        model.layout.nvar_hydro = old_nvar + 1;
    } else {
        let row = state.i_j_rot.ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "set_j_rot_flag(false): missing i_j_rot slot (#169)",
            ))
        })?;
        delete_xh_row(&mut model.xh, nz, old_nvar, row);
        delete_xh_row(&mut model.xh_start, nz, old_nvar, row);
        // NOTE(PR-b): StarModel omits `xh_old`; update it too once wired.
        state.j_rot_flag = false;
        state.i_j_rot = None;
        model.layout.nvar_hydro = old_nvar - 1;
    }
    model.layout.nvar_total = model.layout.nvar_hydro + model.species;
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Configuration matching `&controls` defaults for
/// [`remesh_for_tdc_pulsations`] (`star/defaults/controls.defaults:6545-6551`).
#[derive(Debug, Clone, Copy)]
pub struct TdcHydroRemeshConfig {
    /// Target zone count (`TDC_hydro_nz = 150`).
    pub tdc_hydro_nz: usize,
    /// Uniform outer envelope zone count (`TDC_hydro_nz_outer = 40`).
    pub tdc_hydro_nz_outer: usize,
    /// Anchor temperature in K (`TDC_hydro_T_anchor = 11d3`).
    pub tdc_hydro_t_anchor: f64,
    /// Surface cell mass factor relative to `dxm_outer` (`TDC_hydro_dq_1_factor = 2d0`).
    pub tdc_hydro_dq_1_factor: f64,
    /// Use log core zoning instead of power-law ramp (`remesh_for_TDC_pulsations_log_core_zoning`).
    pub remesh_for_tdc_pulsations_log_core_zoning: bool,
}

impl Default for TdcHydroRemeshConfig {
    fn default() -> Self {
        Self {
            tdc_hydro_nz: 150,
            tdc_hydro_nz_outer: 40,
            tdc_hydro_t_anchor: 1.1e4,
            tdc_hydro_dq_1_factor: 2.0,
            remesh_for_tdc_pulsations_log_core_zoning: false,
        }
    }
}

/// Remeshes `model` for TDC pulsation modeling using `cfg`
/// (`remesh_for_TDC_pulsations` in `star/private/tdc_hydro_support.f90:37-499`
/// and `set_TDC_to_RSP2_mesh` in `star/private/set_flags.f90:291-322`).
///
/// # Errors
/// Returns [`StarError`] if target zone counts are invalid, `T_anchor` is
/// below the surface temperature, radius monotonicity fails, interpolation or
/// EOS QHSE inversion fails, or post-remesh `set_vars` fails.
pub fn remesh_for_tdc_pulsations(
    model: &mut StarModel,
    cfg: &TdcHydroRemeshConfig,
) -> Result<(), StarError> {
    let nz_old = model.nz;
    let nz = cfg.tdc_hydro_nz;
    if nz == nz_old {
        return Ok(());
    }
    if nz > nz_old
        || nz < 2
        || cfg.tdc_hydro_nz_outer == 0
        || cfg.tdc_hydro_nz_outer >= nz
    {
        return Err(StarError::InvalidInput(format!(
            "remesh_for_TDC_pulsations: invalid nz={nz}, nz_outer={} for \
             nz_old={nz_old} (star/private/tdc_hydro_support.f90:54-57)",
            cfg.tdc_hydro_nz_outer
        )));
    }

    set_hydro_vars_with_skips(
        model,
        true,
        true,
        SetHydroVarsSkips::remesh_for_rsp2(),
    )?;
    crate::hydro::brunt_surf::eval_surf_bc(model)?;
    let p_surf = spyres_math::exp(model.surf_pt.ln_p);

    // 1. Old exterior mass coordinates `xm_old(1..=nz_old+1)` and midpoints.
    let mut xm_old = vec![0.0_f64; nz_old + 1];
    let mut xm_mid_old = vec![0.0_f64; nz_old];
    for k in 1..nz_old {
        xm_old[k] = xm_old[k - 1] + model.dm[k - 1];
    }
    xm_old[nz_old] = model.xmstar;
    for k in 0..nz_old {
        xm_mid_old[k] = xm_old[k] + 0.5 * model.dm[k];
    }

    // 2. Anchor mass `xm_anchor` at `TDC_hydro_T_anchor`.
    let nvar = model.layout.nvar_hydro;
    let i_lnt = model.layout.i_lnt;
    let i_lnr = model.layout.i_lnr;
    let i_lum = model.layout.i_lum;
    let ln_t_anchor = spyres_math::log(cfg.tdc_hydro_t_anchor);
    if ln_t_anchor <= model.xh[i_lnt] {
        return Err(StarError::InvalidInput(format!(
            "remesh_for_TDC_pulsations: T_anchor ({}) <= T_surf ({}) \
             (star/private/tdc_hydro_support.f90:167-170)",
            cfg.tdc_hydro_t_anchor,
            spyres_math::exp(model.xh[i_lnt])
        )));
    }
    let mut xm_anchor = xm_old[nz_old - 1];
    for k in 1..nz_old {
        let lnt_00 = model.xh[k * nvar + i_lnt];
        if lnt_00 >= ln_t_anchor {
            let lnt_m1 = model.xh[(k - 1) * nvar + i_lnt];
            let xmm1 = xm_old[k - 1];
            let xm00 = xm_old[k];
            xm_anchor = xmm1
                + (xm00 - xmm1) * (ln_t_anchor - lnt_m1) / (lnt_00 - lnt_m1);
            if is_bad(xm_anchor) || xm_anchor <= 0.0 {
                return Err(StarError::ConvergenceFailure(format!(
                    "remesh_for_TDC_pulsations: bad xm_anchor={xm_anchor} \
                     (star/private/tdc_hydro_support.f90:181-183)"
                )));
            }
            break;
        }
    }

    // 3. New zone masses `dm_new` and exterior coordinates `xm`.
    let nz_outer = cfg.tdc_hydro_nz_outer;
    let dq1 = cfg.tdc_hydro_dq_1_factor;
    let dxm_outer = xm_anchor / ((nz_outer as f64) - 1.0 + dq1);
    let mut xm = vec![0.0_f64; nz + 1];
    let mut dm_new = vec![0.0_f64; nz];
    xm[1] = dxm_outer * dq1;
    dm_new[0] = xm[1];
    for k in 2..=nz_outer {
        xm[k] = xm[k - 1] + dxm_outer;
        dm_new[k - 1] = dxm_outer;
    }
    if cfg.remesh_for_tdc_pulsations_log_core_zoning {
        let mut lnx = spyres_math::log(xm[nz_outer]);
        if is_bad(lnx) {
            return Err(StarError::ConvergenceFailure(String::from(
                "remesh_for_TDC_pulsations: bad lnx at outer anchor",
            )));
        }
        let dlnx =
            (spyres_math::log(model.xmstar) - lnx) / ((nz - nz_outer) as f64);
        for k in (nz_outer + 1)..nz {
            lnx += dlnx;
            xm[k] = spyres_math::exp(lnx);
            dm_new[k - 1] = xm[k] - xm[k - 1];
        }
        xm[nz] = model.xmstar;
        for k in nz_outer..nz {
            dm_new[k] = xm[k + 1] - xm[k];
        }
    } else {
        let n_inner = nz - nz_outer;
        let rem_mass = model.xmstar - xm[nz_outer];
        let base_dm = dxm_outer;
        let mut h_low = 1.001_f64;
        let mut h_high = 1.40_f64;
        let eval_f = |h: f64| -> f64 {
            let pow_term = spyres_math::pow(h, (n_inner - 1) as f64);
            base_dm * (h * (1.0 - pow_term) / (1.0 - h)) - rem_mass
        };
        let mut f_low = eval_f(h_low);
        let mut h_mid = 0.5 * (h_low + h_high);
        for _iter in 0..1000 {
            h_mid = 0.5 * (h_low + h_high);
            let f_mid = eval_f(h_mid);
            if f_mid.abs() < 1.0e-12 * rem_mass {
                break;
            }
            if f_low * f_mid <= 0.0 {
                h_high = h_mid;
            } else {
                h_low = h_mid;
                f_low = f_mid;
            }
        }
        dm_new[nz_outer] = base_dm;
        xm[nz_outer + 1] = xm[nz_outer] + dm_new[nz_outer];
        for k in (nz_outer + 1)..(nz - 1) {
            dm_new[k] =
                spyres_math::pow(h_mid, (k - nz_outer) as f64) * base_dm;
            xm[k + 1] = xm[k] + dm_new[k];
        }
        dm_new[nz - 1] = model.xmstar - xm[nz - 1];
        xm[nz] = model.xmstar;
    }

    let mut xm_mid = vec![0.0_f64; nz];
    for k in 0..(nz - 1) {
        xm_mid[k] = 0.5 * (xm[k] + xm[k + 1]);
    }
    xm_mid[nz - 1] = 0.5 * (xm[nz - 1] + model.xmstar);

    let pm_err = |e: spyres_interp1d::Interp1dError| {
        StarError::ConvergenceFailure(format!(
            "remesh_for_TDC_pulsations interpolate_vector_pm: {e}"
        ))
    };
    let interp_face =
        |slot: usize, cntr_val: f64| -> Result<Vec<f64>, StarError> {
            let mut v_old = Vec::with_capacity(nz_old + 1);
            for k in 0..nz_old {
                v_old.push(model.xh[k * nvar + slot]);
            }
            v_old.push(cntr_val);
            interpolate_vector_pm(&xm_old, &v_old, &xm).map_err(pm_err)
        };
    let interp_cell = |slot: usize| -> Result<Vec<f64>, StarError> {
        let v_old: Vec<f64> =
            (0..nz_old).map(|k| model.xh[k * nvar + slot]).collect();
        interpolate_vector_pm(&xm_mid_old, &v_old, &xm_mid).map_err(pm_err)
    };

    let lnr_new =
        interp_face(i_lnr, spyres_math::log(f_max_mesa(1.0, model.r_center)))?;
    let lum_new = interp_face(i_lum, model.l_center)?;
    let v_new = if let Some(iv) = model.layout.i_v {
        Some(interp_face(iv, model.v_center)?)
    } else {
        None
    };
    let lnt_new = interp_cell(i_lnt)?;

    let species = model.species;
    let mut xa_new = vec![0.0_f64; nz * species];
    for j in 0..species {
        let col_old: Vec<f64> =
            (0..nz_old).map(|k| model.xa[k * species + j]).collect();
        let col_new = interpolate_vector_pm(&xm_mid_old, &col_old, &xm_mid)
            .map_err(pm_err)?;
        for k in 0..nz {
            xa_new[k * species + j] = col_new[k];
        }
    }
    for k in 0..nz {
        let row = &mut xa_new[k * species..(k + 1) * species];
        let sum_xa: f64 = row.iter().sum();
        for x in row {
            *x /= sum_xa;
        }
    }

    let mut next = model.clone();
    next.resize_zones(nz);
    for k in 0..nz {
        next.dm[k] = dm_new[k];
        next.dq[k] = dm_new[k] / next.xmstar;
        next.ln_r[k] = lnr_new[k];
        next.r[k] = spyres_math::exp(lnr_new[k]);
        next.lum[k] = lum_new[k];
        if let Some(ref vn) = v_new {
            next.v[k] = vn[k];
        }
        next.ln_t[k] = lnt_new[k];
        next.t[k] = spyres_math::exp(lnt_new[k]);
    }
    next.xa = xa_new;
    next.set_qs()?;
    next.set_m_and_dm();
    next.set_dm_bar();
    next.set_m_grav_and_grav()?;

    for k in 0..nz {
        let r3_00 = spyres_math::pow3(next.r[k]);
        let r3_p1 = if k + 1 < nz {
            if next.r[k] <= next.r[k + 1] {
                return Err(StarError::ConvergenceFailure(format!(
                    "remesh_for_TDC_pulsations: non-monotonic r at zone {k}"
                )));
            }
            spyres_math::pow3(next.r[k + 1])
        } else {
            if next.r[k] <= next.r_center {
                return Err(StarError::ConvergenceFailure(format!(
                    "remesh_for_TDC_pulsations: r(nz) <= r_center at zone {k}"
                )));
            }
            spyres_math::pow3(next.r_center)
        };
        let vol = FOUR_THIRDS_PI * (r3_00 - r3_p1);
        next.rho[k] = next.dm[k] / vol;
        next.lnd[k] = spyres_math::log(next.rho[k]);
        if is_bad(next.lnd[k]) {
            return Err(StarError::ConvergenceFailure(format!(
                "remesh_for_TDC_pulsations: bad lnd at zone {k}"
            )));
        }
    }

    crate::micro::micro::set_basic_vars(&mut next)?;
    crate::micro::micro::do_eos(&mut next)?;
    crate::micro::micro::do_kap(&mut next)?;

    // Revise lnT for QHSE (`tdc_hydro_support.f90:384-474`).
    let mut p_m1 = p_surf;
    let helm = builtin_helm_table()?;
    for k in 0..nz {
        let dm_face = if k + 1 < nz {
            next.dm_bar[k]
        } else {
            0.5 * (next.dm[k - 1] + next.dm[k])
        };
        let p_00 = p_m1
            + next.cgrav[k] * next.m[k] * dm_face
                / (PI4 * spyres_math::pow4(next.r[k]));
        next.peos[k] = p_00;
        next.ln_peos[k] = spyres_math::log(p_00);
        let log_rho = next.lnd[k] / LN10;
        let log_p = spyres_math::log10(p_00);
        let log_t_guess = next.ln_t[k] / LN10;
        let inv = eos_dt_get_t(
            helm,
            &next.chem_id,
            next.cell_xa(k),
            log_rho,
            WHICH_OTHER_LOG_PTOT,
            log_p,
            log_t_guess,
            1.0e-11,
            1.0e-11,
            100,
            &next.eos_config,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "remesh_for_TDC_pulsations eos_dt_get_t zone {k}: {e}"
            ))
        })?;
        next.ln_t[k] = inv.log10_result * LN10;
        next.t[k] = spyres_math::exp(next.ln_t[k]);
        p_m1 = p_00;
    }

    next.pack_xh();
    for k in 0..nz {
        let hp = eval_rsp2_hp_face_zone(&next, k);
        next.aux.rsp.hp_face[k] = hp;
    }
    next.set_qs()?;
    next.set_m_and_dm();
    next.set_dm_bar();
    set_vars_for_new_step(&mut next)?;
    *model = next;
    Ok(())
}

/// Remeshes `model` onto the TDC pulsation grid and updates mesh/hydro
/// quantities (`set_TDC_to_RSP2_mesh` in `star/private/set_flags.f90:291-322`).
///
/// # Errors
/// Propagates any error from [`remesh_for_tdc_pulsations`].
pub fn set_tdc_to_rsp2_mesh(
    model: &mut StarModel,
    cfg: &TdcHydroRemeshConfig,
) -> Result<(), StarError> {
    remesh_for_tdc_pulsations(model, cfg)
}
