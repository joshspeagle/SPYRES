// SPDX-License-Identifier: GPL-3.0-or-later
//! `RSP2` face weights, scale heights, forced-nonturbulent cell ranges,
//! equation residual values, and the pre-solver turbulent velocity
//! adjustment (`get_RSP2_alfa_beta_face_weights`, `Hp_face_for_rsp2_eqn`,
//! `Hp_face_for_rsp2_val` and `RSP2_adjust_vars_before_call_solver` in
//! `star/private/hydro_rsp2.f90`).

use spyres_const::{BOLTZ_SIGMA, PI4};

use crate::controls::StarError;
use crate::hydro::momentum::{
    wrap_d_00, wrap_d_m1, wrap_peos_00, wrap_peos_m1,
};
use crate::hydro::tdc_hydro::wrap_r_00;
use crate::rsp::rsp2::{X_CEDE, X_GAMMAR};
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1, I_LND_00, I_LNT_00};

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

/// `get_RSP2_alfa_beta_face_weights` (`star/private/hydro_rsp2.f90:412-425`):
/// `face_value = alfa*cell_value(k) + beta*cell_value(k-1)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for the surface face, where upstream
/// stops (`:417`).
pub(crate) fn get_rsp2_alfa_beta_face_weights(
    model: &StarModel,
    k: usize,
) -> Result<(f64, f64), StarError> {
    if k == 0 {
        return Err(StarError::InvalidInput(String::from(
            "bad k==1 for get_RSP2_alfa_beta_face_weights (star/private/hydro_rsp2.f90:417)",
        )));
    }
    if model.controls.rsp2.use_mass_interp_face_values {
        let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
        Ok((alfa, 1.0 - alfa))
    } else {
        Ok((0.5, 0.5))
    }
}

/// `int(s% nz/s% RSP2_nz_div_IBOTOM)` with the integer control
/// `RSP2_nz_div_IBOTOM` (`star_data/private/star_controls_dev.inc:30`), an
/// integer division (`star/private/hydro_rsp2.f90:103, 307, 723`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for a zero divisor (integer division
/// by zero has no defined result) or a non-integer value, which the integer
/// control cannot hold.
pub(crate) fn rsp2_nz_div_ibotom_cells(
    model: &StarModel,
) -> Result<i64, StarError> {
    let div = model.controls.rsp2.nz_div_ibotom;
    if div == 0.0 || div.fract() != 0.0 || !div.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "RSP2_nz_div_IBOTOM = {div}: int(nz/RSP2_nz_div_IBOTOM) needs a nonzero integer (star/private/hydro_rsp2.f90:103)"
        )));
    }
    Ok(model.nz as i64 / div as i64)
}

/// `int(s% nz/s% RSP_nz_div_IBOTOM)` with the real control
/// `RSP_nz_div_IBOTOM` (`star/private/star_utils.f90:3334`,
/// `hydro_rsp2.f90:1197`): real division, then truncation toward zero.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the quotient is not finite or
/// not representable as a default integer, where `int` has no defined
/// result.
pub(crate) fn rsp_nz_div_ibotom_cells(
    model: &StarModel,
) -> Result<i64, StarError> {
    let q = model.nz as f64 / model.controls.rsp.nz_div_ibotom;
    if !(q.is_finite() && q > -2_147_483_649.0 && q < 2_147_483_648.0) {
        return Err(StarError::InvalidInput(format!(
            "RSP_nz_div_IBOTOM = {}: int(nz/RSP_nz_div_IBOTOM) = int({q}) is undefined (star/private/star_utils.f90:3334)",
            model.controls.rsp.nz_div_ibotom
        )));
    }
    Ok(q.trunc() as i64)
}

/// The `non_turbulent_cell` test of `do1_turbulent_energy_eqn`,
/// `compute_Eq_cell`, `compute_Uq_face`, `compute_C` and `compute_Lc_terms`
/// (`star/private/hydro_rsp2.f90:304-307`): `mixing_length_alpha == 0`,
/// `k <= RSP2_num_outermost_cells_forced_nonturbulent`, or
/// `k > nz - int(nz/RSP2_nz_div_IBOTOM)` (1-based `k`), with `ibotom` from
/// [`rsp2_nz_div_ibotom_cells`].
#[inline]
pub(crate) fn rsp2_nonturbulent_cell(
    model: &StarModel,
    k: usize,
    ibotom: i64,
) -> bool {
    model.controls.mixing_length_alpha == 0.0
        || k < model.controls.rsp2.num_outermost_cells_forced_nonturbulent
        || (k + 1) as i64 > model.nz as i64 - ibotom
}

/// `get_Peos_face`/`get_rho_face` (`star/private/star_utils.f90:3785-3857`).
fn face_avg(
    model: &StarModel,
    k: usize,
    w00: fn(&StarModel, usize) -> StarAdOrder1,
    wm1: fn(&StarModel, usize) -> StarAdOrder1,
) -> StarAdOrder1 {
    if k == 0 {
        return w00(model, k);
    }
    let (alfa, beta) = model.interior_face_weights(k);
    alfa * w00(model, k) + beta * wm1(model, k)
}

/// `get_scale_height_face_val` (`star/private/star_utils.f90:4021-4046`),
/// used by `set_RSP2_vars` where `Hp_face(k) <= 0`
/// (`star/private/hydro_rsp2.f90:63-67`). The `use_rsp_form_of_scale_height`
/// branch (`:4028-4030`) is not reachable: that control is not wired to the
/// star controls, so it keeps its default `.false.`.
#[must_use]
pub(crate) fn get_scale_height_face_val(model: &StarModel, k: usize) -> f64 {
    let g = model.cgrav[k];
    let grav = g * model.m_grav[k] / wrap_r_00(model, k).pow2();
    let p = face_avg(model, k, wrap_peos_00, wrap_peos_m1).val;
    let rho = face_avg(model, k, wrap_d_00, wrap_d_m1).val;
    let mut scale_height = p / (grav.val * rho);
    if model.controls.mix_wind.alt_scale_height_flag {
        let scale_height2 = (p / g).sqrt() / rho;
        if scale_height2 < scale_height {
            scale_height = scale_height2;
        }
    }
    scale_height
}

/// `wrap_lnPeos_00 - ...` difference `wrap_lnPeos_m1(s,k) - wrap_lnPeos_00(s,k)`
/// (`star/private/auto_diff_support.f90:584-604`) for face `k >= 1`.
fn dln_peos_face(model: &StarModel, k: usize) -> StarAdOrder1 {
    let lp_m1 = &model.ln_peos_ad[k - 1];
    let lp_00 = &model.ln_peos_ad[k];
    StarAdOrder1::from_dlnd_dlnt_m1(
        model.ln_peos[k - 1],
        lp_m1.d1[I_LND_00],
        lp_m1.d1[I_LNT_00],
    ) - StarAdOrder1::from_dlnd_dlnt_00(
        model.ln_peos[k],
        lp_00.d1[I_LND_00],
        lp_00.d1[I_LNT_00],
    )
}

/// `Hp_face_for_rsp2_eqn` (`star/private/hydro_rsp2.f90:226-281`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for upstream's stop when
/// `alt_scale_height_flag` is set on the `RSP2_assume_HSE` branch at
/// `k > 1` (`:268-269`).
pub(crate) fn hp_face_for_rsp2_eqn(
    model: &StarModel,
    k: usize,
) -> Result<StarAdOrder1, StarError> {
    if k > 0 && !model.controls.rsp2.assume_hse {
        let (alfa, beta) = get_rsp2_alfa_beta_face_weights(model, k)?;
        let rho_face = alfa * wrap_d_00(model, k) + beta * wrap_d_m1(model, k);
        let area = PI4 * wrap_r_00(model, k).pow2();
        let dln_peos = dln_peos_face(model, k);
        return Ok(-(model.dm_bar[k] / (area * rho_face * dln_peos)));
    }
    let r_00 = wrap_r_00(model, k);
    let d_00 = wrap_d_00(model, k);
    let peos_00 = wrap_peos_00(model, k);
    if k == 0 {
        let peos_div_rho = peos_00 / d_00;
        return Ok(r_00.pow2() * peos_div_rho / (model.cgrav[k] * model.m[k]));
    }
    let d_m1 = wrap_d_m1(model, k);
    let peos_m1 = wrap_peos_m1(model, k);
    let (alfa, beta) = get_rsp2_alfa_beta_face_weights(model, k)?;
    let peos_div_rho = alfa * peos_00 / d_00 + beta * peos_m1 / d_m1;
    let hp_face = r_00.pow2() * peos_div_rho / (model.cgrav[k] * model.m[k]);
    if model.controls.mix_wind.alt_scale_height_flag {
        return Err(StarError::InvalidInput(String::from(
            "Hp_face_for_rsp2_eqn: cannot use alt_scale_height_flag (star/private/hydro_rsp2.f90:268-269)",
        )));
    }
    Ok(hp_face)
}

/// `Hp_face_for_rsp2_val` (`star/private/hydro_rsp2.f90:214-223`).
///
/// # Errors
/// As `hp_face_for_rsp2_eqn`.
pub fn hp_face_for_rsp2_val(
    model: &StarModel,
    k: usize,
) -> Result<f64, StarError> {
    Ok(hp_face_for_rsp2_eqn(model, k)?.val)
}

/// Face pressure scale height of the `remesh_for_RSP2` internal `set_Hp_face`
/// (`star/private/hydro_rsp2_support.f90:421-441`), from the real
/// `r`, `rho` and `Peos` arrays, at face `k` (`0..nz`).
#[must_use]
pub fn eval_rsp2_hp_face_zone(model: &StarModel, k: usize) -> f64 {
    let r_00 = model.r[k];
    let d_00 = model.rho[k];
    let peos_00 = model.peos[k];
    let peos_div_rho = if k == 0 {
        peos_00 / d_00
    } else {
        let d_m1 = model.rho[k - 1];
        let peos_m1 = model.peos[k - 1];
        // `get_RSP2_alfa_beta_face_weights` cannot stop for `k >= 2`.
        let (alfa, beta) = if model.controls.rsp2.use_mass_interp_face_values {
            let alfa = model.dq[k - 1] / (model.dq[k - 1] + model.dq[k]);
            (alfa, 1.0 - alfa)
        } else {
            (0.5, 0.5)
        };
        alfa * peos_00 / d_00 + beta * peos_m1 / d_m1
    };
    spyres_math::pow2(r_00) * peos_div_rho / (model.cgrav[k] * model.m[k])
}

/// Runs `set_RSP2_vars` and returns the residual values of the three `RSP2`
/// equations from the same routines as the solver assembly.
///
/// # Errors
/// As [`crate::rsp::rsp2_ad::eval_and_save_rsp2_eqns`].
pub fn eval_rsp2_profile_equations(
    model: &mut StarModel,
) -> Result<Rsp2ProfileResiduals, StarError> {
    let (equ_l, equ_hp, equ_etrb) =
        crate::rsp::rsp2_ad::rsp2_equation_residuals(model)?;
    Ok(Rsp2ProfileResiduals {
        equ_l,
        equ_hp,
        equ_etrb,
    })
}

/// Pre-solver turbulent velocity adjustment (`RSP2_adjust_vars_before_call_solver`
/// in `star/private/hydro_rsp2.f90:1183-1241`), reading the `PII` and
/// `Hp_face` values the last `set_RSP2_vars` stored.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `int(nz/RSP_nz_div_IBOTOM)` is
/// undefined (`:1197`).
pub fn rsp2_adjust_vars_before_call_solver(
    model: &mut StarModel,
) -> Result<(), StarError> {
    let nz = model.nz;
    let alpha = model.controls.mixing_length_alpha;
    if alpha == 0.0 {
        return Ok(());
    }
    // `s% nz - max(1,int(s% nz/s% RSP_nz_div_IBOTOM))` reads the `RSP`
    // control (`:1197`).
    let ibotom = rsp_nz_div_ibotom_cells(model)?.max(1);
    let rsp2 = model.controls.rsp2.clone();
    let k_lo = rsp2.num_outermost_cells_forced_nonturbulent;
    let k_hi = nz as i64 - ibotom;
    let rsp = &mut model.aux.rsp;
    for k in k_lo..usize::try_from(k_hi.max(0)).unwrap_or(0) {
        let w_cur = rsp.w[k];
        if w_cur > rsp2.w_min_for_damping {
            continue;
        }
        let pii_div_hp = 0.5
            * (rsp.pii_rsp[k] / rsp.hp_face[k]
                + rsp.pii_rsp[k + 1] / rsp.hp_face[k + 1]);
        let qq =
            model.chi_t[k] / (model.rho[k] * model.t[k] * model.chi_rho[k]);
        let source = pii_div_hp * model.t[k] * model.peos[k] * qq / model.cp[k];
        let hp_cell = 0.5 * (rsp.hp_face[k] + rsp.hp_face[k + 1]);
        let damp = (rsp2.alfad * X_CEDE / alpha) / hp_cell;
        let pom = 4.0
            * BOLTZ_SIGMA
            * spyres_math::pow2(rsp2.alfar * X_GAMMAR / alpha);
        let pom2 = spyres_math::pow3(model.t[k])
            / (spyres_math::pow2(model.rho[k])
                * model.cp[k]
                * model.opacity[k]);
        let dampr = pom * pom2 / spyres_math::pow2(hp_cell);
        let del = spyres_math::pow2(dampr) + 4.0 * damp * source;
        if del < 0.0 {
            continue;
        }
        let soln = (-dampr + del.sqrt()) / (2.0 * damp);
        if soln > 0.0 {
            rsp.w[k] = soln;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::rsp::rsp2::{flux_limiter_function, X_ALFAP};
    use crate::rsp::rsp2_ad::{
        calc_ptrb_ad_tw, maxval_mesa_f64, set_etrb_start_vars, set_rsp2_vars,
        wrap_hp_cell,
    };
    use crate::state::star_ad::{StarAdOrder1, I_W_00};

    /// Three-cell `RSP2` model with turbulent cells everywhere (`RSP2_nz_div_IBOTOM`
    /// larger than `nz`, no forced outer cells) and `alt_scale_height_flag`
    /// off, as upstream `RSP2` runs require (`hydro_rsp2.f90:268-269`).
    fn model3() -> StarModel {
        let mut ctrl = StarControls {
            v_flag: true,
            rsp2_flag: true,
            mixing_length_alpha: 1.5,
            ..StarControls::default()
        };
        ctrl.mix_wind.alt_scale_height_flag = false;
        ctrl.rsp2.nz_div_ibotom = 30.0;
        ctrl.rsp.nz_div_ibotom = 30.0;
        ctrl.rsp2.num_outermost_cells_forced_nonturbulent = 0;
        let mut m =
            StarModel::new(3, Vec::new(), StarJobControls::default(), ctrl);
        m.dm = vec![1.0e28, 2.0e28, 3.0e28];
        m.dq = vec![0.1, 0.3, 0.6];
        m.dm_bar = vec![0.5e28, 1.5e28, 2.5e28];
        m.m = vec![1.0e33, 9.9e32, 9.7e32];
        m.m_grav = m.m.clone();
        m.r = vec![7.0e10, 6.0e10, 5.0e10];
        m.ln_r = m.r.iter().map(|&r| spyres_math::log(r)).collect();
        m.v = vec![1.0e4, 2.0e4, 3.0e4];
        m.v_start = m.v.clone();
        m.t = vec![1.0e5, 2.0e5, 3.0e5];
        m.ln_t = m.t.iter().map(|&t| spyres_math::log(t)).collect();
        m.rho = vec![1.0e-5, 2.0e-5, 3.0e-5];
        m.lnd = m.rho.iter().map(|&d| spyres_math::log(d)).collect();
        m.peos = vec![1.0e11, 2.0e11, 4.0e11];
        m.ln_peos = m.peos.iter().map(|&p| spyres_math::log(p)).collect();
        m.ln_peos_ad = m
            .ln_peos
            .iter()
            .map(|&v| StarAdOrder1::constant(v))
            .collect();
        m.cp = vec![1.0e8; 3];
        m.chi_t = vec![1.0; 3];
        m.chi_rho = vec![1.0; 3];
        m.grada = vec![0.4; 3];
        m.opacity = vec![1.0; 3];
        m.csound = vec![1.0e6; 3];
        m.energy = vec![1.0e12; 3];
        m.cgrav = vec![6.67430e-8; 3];
        m.lum = vec![1.0e35; 3];
        m.lum_start = vec![1.0e35; 3];
        m.dt = 10.0;
        m.aux.rsp.resize(3);
        m.aux.rsp.w = vec![1.0e5; 3];
        m.aux.rsp.w_start = vec![1.0e5; 3];
        m.aux.rsp.lt_start = vec![0.0; 3];
        m.aux.rsp.hp_face = vec![1.0e9, 2.0e9, 3.0e9];
        m.aux.rho_start = m.rho.clone();
        m
    }

    #[test]
    fn alfa_beta_face_weights_stop_at_surface_and_use_mass_interp() {
        let mut m = model3();
        assert!(get_rsp2_alfa_beta_face_weights(&m, 0).is_err());
        assert_eq!(get_rsp2_alfa_beta_face_weights(&m, 1).unwrap(), (0.5, 0.5));
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.use_mass_interp_face_values = true;
        }).unwrap();
        let alfa = 0.1 / (0.1 + 0.3);
        assert_eq!(
            get_rsp2_alfa_beta_face_weights(&m, 1).unwrap(),
            (alfa, 1.0 - alfa)
        );
    }

    #[test]
    fn ibotom_counts_use_integer_and_real_division_and_reject_undefined() {
        let mut m = model3();
        m.nz = 150;
        assert_eq!(rsp2_nz_div_ibotom_cells(&m).unwrap(), 5);
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.nz_div_ibotom = -40.0;
        }).unwrap();
        assert_eq!(rsp2_nz_div_ibotom_cells(&m).unwrap(), -3);
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.nz_div_ibotom = 0.0;
        }).unwrap();
        assert!(rsp2_nz_div_ibotom_cells(&m).is_err());
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp.nz_div_ibotom = 40.0;
        }).unwrap();
        assert_eq!(rsp_nz_div_ibotom_cells(&m).unwrap(), 3);
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp.nz_div_ibotom = 0.0;
        }).unwrap();
        assert!(rsp_nz_div_ibotom_cells(&m).is_err());
    }

    #[test]
    fn hp_face_for_rsp2_eqn_stops_with_alt_scale_height_below_surface() {
        let mut m = model3();
        // `k == 1`: `pow2(r)*(Peos/rho)/(cgrav*m)` with auto-diff division.
        let expected = spyres_math::pow2(7.0e10) * (1.0e11 / 1.0e-5)
            / (6.67430e-8 * 1.0e33);
        let got = hp_face_for_rsp2_val(&m, 0).unwrap();
        assert!((got - expected).abs() <= 4.0 * f64::EPSILON * expected);
        assert!(hp_face_for_rsp2_val(&m, 1).is_ok());
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.alt_scale_height_flag = true;
        }).unwrap();
        assert!(hp_face_for_rsp2_val(&m, 0).is_ok());
        assert!(hp_face_for_rsp2_val(&m, 1).is_err());
        // The non-HSE branch has no such stop.
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.assume_hse = false;
        }).unwrap();
        assert!(hp_face_for_rsp2_val(&m, 1).is_ok());
    }

    #[test]
    fn hp_cell_is_half_the_face_value_in_the_innermost_cell() {
        let m = model3();
        assert_eq!(wrap_hp_cell(&m, 2).val, 0.5 * 3.0e9);
        assert_eq!(wrap_hp_cell(&m, 1).val, 0.5 * (2.0e9 + 3.0e9));
    }

    #[test]
    fn flux_limiter_regions_follow_upstream_auto_diff() {
        let x = StarAdOrder1::variable(0.5, I_W_00);
        assert_eq!(flux_limiter_function(x), x);
        let one = flux_limiter_function(StarAdOrder1::variable(1.2, I_W_00));
        assert_eq!(one.val, 1.0);
        assert_eq!(one.d1[I_W_00], 0.0);
        let xv = 0.97;
        let fl = flux_limiter_function(StarAdOrder1::variable(xv, I_W_00));
        let s = (xv - 0.95) * (1.0 / (1.0 - 0.95));
        let p = spyres_math::pow3(s) * (10.0 + s * (-15.0 + 6.0 * s));
        assert_eq!(fl.val.to_bits(), (xv + (1.0 - xv) * p).to_bits());
    }

    #[test]
    fn ptrb_uses_upstream_etrb_squared_and_rsp_ibotom() {
        let m = model3();
        let mut m2 = m.clone();
        m2.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.alfap = 1.0;
        }).unwrap();
        let ptrb = calc_ptrb_ad_tw(&m2, 1).unwrap();
        // `(RSP2_alfap*x_ALFAP*etrb*rho)*etrb` (`star_utils.f90:3341-3342`).
        let etrb = 1.0e10;
        let expected = 1.0 * X_ALFAP * etrb * 2.0e-5 * etrb;
        assert_eq!(ptrb.val.to_bits(), expected.to_bits());
        assert_eq!(calc_ptrb_ad_tw(&m, 1).unwrap().val, 0.0);
        m2.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp.nz_div_ibotom = 0.0;
        }).unwrap();
        assert!(calc_ptrb_ad_tw(&m2, 1).is_err());
    }

    #[test]
    fn set_rsp2_vars_rejects_forced_ranges_outside_the_star() {
        let mut m = model3();
        assert!(set_rsp2_vars(&mut m).is_ok());
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.num_outermost_cells_forced_nonturbulent = 4;
        }).unwrap();
        assert!(set_rsp2_vars(&mut m).is_err());
        let mut m = model3();
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.nz_div_ibotom = 0.0;
        }).unwrap();
        assert!(set_rsp2_vars(&mut m).is_err());
    }

    #[test]
    fn set_etrb_start_vars_stops_at_surface_with_turbulent_flux() {
        let mut m = model3();
        assert!(set_etrb_start_vars(&mut m).is_ok());
        assert_eq!(m.aux.rsp.w_start[1], 1.0e5);
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.alfat = 0.1;
        }).unwrap();
        assert!(set_etrb_start_vars(&mut m).is_err());
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp2.num_outermost_cells_forced_nonturbulent = 1;
        }).unwrap();
        assert!(set_etrb_start_vars(&mut m).is_ok());
        assert_eq!(m.aux.rsp.lt_start[0], 0.0);
    }

    #[test]
    fn l_eqn_stops_on_bad_scale() {
        let mut m = model3();
        m.lum_start = vec![0.0; 3];
        assert!(eval_rsp2_profile_equations(&mut m).is_err());
        assert_eq!(
            maxval_mesa_f64(&[
                f64::from_bits(0x7FF8_0000_0000_0000),
                f64::from_bits(0x7FF8_0000_0000_0000),
            ])
            .to_bits(),
            0x7FF8_0000_0000_0000
        );
        assert_eq!(maxval_mesa_f64(&[f64::NAN, -5.0, f64::NAN, -2.0]), -2.0);
    }

    #[test]
    fn remesh_set_hp_face_uses_real_division() {
        let m = model3();
        let p_div_rho = 0.5 * 2.0e11 / 2.0e-5 + 0.5 * 1.0e11 / 1.0e-5;
        let expected =
            spyres_math::pow2(6.0e10) * p_div_rho / (6.67430e-8 * 9.9e32);
        assert_eq!(eval_rsp2_hp_face_zone(&m, 1).to_bits(), expected.to_bits());
    }

    #[test]
    fn adjust_vars_rejects_undefined_rsp_ibotom() {
        let mut m = model3();
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rsp.nz_div_ibotom = 0.0;
        }).unwrap();
        assert!(rsp2_adjust_vars_before_call_solver(&mut m).is_err());
        m.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mixing_length_alpha = 0.0;
        }).unwrap();
        assert!(rsp2_adjust_vars_before_call_solver(&mut m).is_ok());
    }
}
