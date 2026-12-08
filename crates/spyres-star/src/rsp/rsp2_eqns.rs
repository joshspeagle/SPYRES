// SPDX-License-Identifier: GPL-3.0-or-later
//! Full-profile `RSP2` face/cell turbulent variables, Stellingwerf radiative
//! luminosity, pre-solver equilibrium initialization, and coupled Henyey
//! equation residuals (`do1_rsp2_L_eqn`, `do1_rsp2_Hp_eqn`,
//! `do1_turbulent_energy_eqn`, and `RSP2_adjust_vars_before_call_solver` in
//! `star/private/hydro_rsp2.f90:1-1243`).

use spyres_autodiff::f_max_mesa;
use spyres_const::{BOLTZ_SIGMA, PI4};

use crate::rsp::rsp2::{X_CEDE, X_GAMMAR};
use crate::rsp::rsp2_ad::{
    build_rsp2_ad_work, eval_rsp2_hp_face_ad, eval_rsp2_ptrb_cell_ad,
    maxval_mesa_f64,
};
use crate::state::model::StarModel;

/// Residuals of the three `RSP2` equations across all zones `0..nz`:
/// `equ_l` (`do1_rsp2_L_eqn`), `equ_hp` (`do1_rsp2_Hp_eqn`), and `equ_etrb`
/// (`do1_turbulent_energy_eqn`).
#[derive(Debug, Clone)]
pub struct Rsp2ProfileResiduals {
    /// Dimensionless luminosity residuals $(L_{\mathrm{exp},k} - L_k) / \max L_{\mathrm{start}}$.
    pub equ_l: Vec<f64>,
    /// Dimensionless scale-height residuals $(H_{p,\mathrm{exp},k} - H_{p,k}) / \max(H_{p,\mathrm{exp},k}, H_{p,k})$.
    pub equ_hp: Vec<f64>,
    /// Dimensionless turbulent-energy residuals (`do1_turbulent_energy_eqn`).
    pub equ_etrb: Vec<f64>,
}

#[inline]
pub(crate) fn rsp2_face_weights(model: &StarModel, k: usize) -> (f64, f64) {
    if model.controls.rsp2.use_mass_interp_face_values && k > 0 {
        let denom = model.dq[k - 1] + model.dq[k];
        let alfa = model.dq[k - 1] / denom;
        (alfa, 1.0 - alfa)
    } else {
        (0.5, 0.5)
    }
}

#[inline]
pub(crate) fn is_nonturbulent_cell(model: &StarModel, k: usize) -> bool {
    let nz = model.nz;
    let alpha = model.controls.mixing_length_alpha;
    let n_outer = model.controls.rsp2.num_outermost_cells_forced_nonturbulent;
    let ibotom = if model.controls.rsp2.nz_div_ibotom > 0.0 {
        ((nz as f64) / model.controls.rsp2.nz_div_ibotom) as usize
    } else {
        0
    };
    let k_1based = k + 1;
    alpha == 0.0 || k_1based <= n_outer || k_1based > nz.saturating_sub(ibotom)
}

/// Evaluates `get_scale_height_face_val` (`star/private/star_utils.f90:4021-4046`)
/// used by `set_RSP2_vars` (`star/private/hydro_rsp2.f90:64-66`) when `Hp_face(k) <= 0`.
#[must_use]
pub(crate) fn get_scale_height_face_val(model: &StarModel, k: usize) -> f64 {
    let g = model.cgrav[k];
    let r = model.r[k];
    let grav = g * model.m_grav[k] / (r * r);
    let (p, rho) = if k == 0 {
        (model.peos[0], model.rho[0])
    } else {
        let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
        let beta = 1.0 - alfa;
        (
            alfa * model.peos[k] + beta * model.peos[k - 1],
            alfa * model.rho[k] + beta * model.rho[k - 1],
        )
    };
    let mut scale_height = p / (grav * rho);
    if model.controls.mix_wind.alt_scale_height_flag {
        let scale_height2 = (p / g).sqrt() / rho;
        if scale_height2 < scale_height {
            scale_height = scale_height2;
        }
    }
    scale_height
}

/// Evaluates `Hp_face_for_rsp2_eqn` (`star/private/hydro_rsp2.f90:230-285`) at face `k` (`0..nz`).
#[must_use]
pub fn eval_rsp2_hp_face_zone(model: &StarModel, k: usize) -> f64 {
    let r_00 = model.r[k];
    let d_00 = model.rho[k];
    let peos_00 = model.peos[k];
    if k > 0 && !model.controls.rsp2.assume_hse {
        let (alfa, beta) = rsp2_face_weights(model, k);
        let rho_face = alfa * d_00 + beta * model.rho[k - 1];
        let area = PI4 * spyres_math::pow2(r_00);
        let dlnp = model.ln_peos[k - 1] - model.ln_peos[k];
        return -model.dm_bar[k] * (1.0 / (area * rho_face * dlnp));
    }
    let peos_div_rho = if k == 0 {
        peos_00 * (1.0 / d_00)
    } else {
        let (alfa, beta) = rsp2_face_weights(model, k);
        (alfa * peos_00) * (1.0 / d_00)
            + (beta * model.peos[k - 1]) * (1.0 / model.rho[k - 1])
    };
    let gm = model.cgrav[k] * model.m[k];
    (r_00 * r_00) * peos_div_rho * (1.0 / gm)
}

/// Populates all `RSP2` face and cell arrays on `model.aux.rsp` (`set_RSP2_vars`
/// in `star/private/hydro_rsp2.f90:67-111`), preserves 24-slot `Eq_ad` / `Uq_ad` partials,
/// and returns the coupled Henyey equation residuals.
pub fn eval_rsp2_profile_equations(
    model: &mut StarModel,
) -> Rsp2ProfileResiduals {
    let work = build_rsp2_ad_work(model);
    let nz = model.nz;
    let l_start_max = maxval_mesa_f64(&model.lum_start);
    let raw_scale = 1.0 / l_start_max;
    let inv_l_scale = if raw_scale.is_finite() {
        raw_scale
    } else {
        f64::NAN
    };
    let k_l_start = usize::from(!model.controls.rsp2.use_l_eqn_at_surface);
    let dt = model.dt;

    let mut equ_l = vec![0.0; nz];
    let mut equ_hp = vec![0.0; nz];
    let mut equ_etrb = vec![0.0; nz];

    for k in k_l_start..nz {
        let l_exp = work.lr[k].val + work.lc[k].val + work.lt[k].val;
        equ_l[k] = (l_exp - model.lum[k]) * inv_l_scale;
    }
    for (k, slot) in equ_hp.iter_mut().enumerate() {
        let hp_exp = eval_rsp2_hp_face_ad(model, k).val;
        let hp_act = model.aux.rsp.hp_face[k];
        *slot = (hp_exp - hp_act) * (1.0 / f_max_mesa(hp_exp, hp_act));
    }
    for (k, slot) in equ_etrb.iter_mut().enumerate() {
        let w = model.aux.rsp.et_rsp[k].sqrt();
        if !model.controls.rsp2_flag {
            let w_s = model.aux.rsp.w_start.get(k).copied().unwrap_or(0.0);
            *slot = w - w_s;
        } else if is_nonturbulent_cell(model, k) {
            *slot = w / model.csound[k];
        } else {
            let d_et = w * w - spyres_math::pow2(model.aux.rsp.w_start[k]);
            let ptrb = eval_rsp2_ptrb_cell_ad(model, k, false).val;
            let rho_s = model
                .lnd_start
                .get(k)
                .copied()
                .map_or(model.rho[k], spyres_math::exp);
            let ptrb_dv = ptrb * (1.0 / model.rho[k] - 1.0 / rho_s);
            let l_theta = if model.controls.using_velocity_time_centering
                && model.controls.include_l_in_velocity_time_centering
            {
                model.controls.l_theta_for_velocity_time_centering
            } else {
                1.0
            };
            let lt_00 = work.lt[k].val * l_theta
                + (1.0 - l_theta)
                    * model.aux.rsp.lt_start.get(k).copied().unwrap_or(0.0);
            let lt_p1 = if k + 1 < nz {
                work.lt[k + 1].val * l_theta
                    + (1.0 - l_theta)
                        * model
                            .aux
                            .rsp
                            .lt_start
                            .get(k + 1)
                            .copied()
                            .unwrap_or(0.0)
            } else {
                0.0
            };
            let dt_dlt_dm = (lt_00 - lt_p1) * (dt / model.dm[k]);
            let esum = d_et + ptrb_dv + dt_dlt_dm
                - dt * work.coupl[k].val
                - dt * model.aux.eq_ad[k].val;
            let scal_div_dt =
                crate::hydro::energy::set_energy_eqn_scal(model, k)
                    .map_or(f64::NAN, |scal| scal / model.dt);
            *slot = esum * scal_div_dt;
        }
    }

    Rsp2ProfileResiduals {
        equ_l,
        equ_hp,
        equ_etrb,
    }
}

/// Pre-solver turbulent velocity adjustment (`RSP2_adjust_vars_before_call_solver`
/// in `star/private/hydro_rsp2.f90:1183-1243`).
pub fn rsp2_adjust_vars_before_call_solver(model: &mut StarModel) {
    let nz = model.nz;
    let alpha = model.controls.mixing_length_alpha;
    if alpha == 0.0 || nz < 2 {
        return;
    }
    if model.aux.rsp.pii_rsp.len() != nz
        || model.aux.rsp.hp_face.len() != nz
        || model.aux.rsp.hp_face.iter().any(|&h| h <= 0.0)
    {
        let _ = eval_rsp2_profile_equations(model);
    }
    let rsp2 = model.controls.rsp2.clone();
    // Matches upstream `star/private/hydro_rsp2.f90:1197`, which reads `s% RSP_nz_div_IBOTOM`.
    let ibotom = if model.controls.rsp.nz_div_ibotom > 0.0 {
        (((nz as f64) / model.controls.rsp.nz_div_ibotom) as usize).max(1)
    } else {
        1
    };
    let k_lo = rsp2.num_outermost_cells_forced_nonturbulent;
    let k_hi = nz.saturating_sub(ibotom);

    for k in k_lo..k_hi {
        let w_cur = model.aux.rsp.et_rsp[k].sqrt();
        if w_cur > rsp2.w_min_for_damping {
            continue;
        }
        let hp_k = model.aux.rsp.hp_face[k];
        let hp_k1 = model.aux.rsp.hp_face[k + 1];
        let pii_div_hp = 0.5
            * (model.aux.rsp.pii_rsp[k] / hp_k
                + model.aux.rsp.pii_rsp[k + 1] / hp_k1);
        let qq =
            model.chi_t[k] / (model.rho[k] * model.t[k] * model.chi_rho[k]);
        let source = pii_div_hp * model.t[k] * model.peos[k] * qq / model.cp[k];
        let hp_cell = 0.5 * (hp_k + hp_k1);
        let damp = (rsp2.alfad * X_CEDE / alpha) / hp_cell;
        let pom = 4.0
            * BOLTZ_SIGMA
            * spyres_math::pow2(rsp2.alfar * X_GAMMAR / alpha);
        let pom2 = spyres_math::pow3(model.t[k])
            / (spyres_math::pow2(model.rho[k])
                * model.cp[k]
                * model.opacity[k]);
        let dampr = pom * pom2 / (hp_cell * hp_cell);
        let del = dampr * dampr + 4.0 * damp * source;
        if del >= 0.0 {
            let soln = (-dampr + del.sqrt()) / (2.0 * damp);
            if soln > 0.0 {
                model.aux.rsp.et_rsp[k] = soln * soln;
            }
        }
    }
}
