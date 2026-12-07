// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` `RSP` parity routines ported verbatim:
//! - `null_other_rsp_build_model` (`star/other/other_rsp_build_model.f90:42-48`)
//! - `null_other_rsp_linear_analysis`
//!   (`star/other/other_rsp_linear_analysis.f90:32-41`)
//! - `rsp_phase_time0`, `check_for_T_or_P_inversions`, `check_R`
//!   (`star/private/rsp_def.f90:332-334, 625-646, 649-667`)
//! - `calc_Fr`, `d_Prad_dm_Fr_eqn`
//!   (`star/private/rsp_step.f90:2323-2495, 3604-3650`)

use spyres_const::{CRAD, PI};

use crate::controls::StarError;
use crate::rsp::def::{RspDerivedConsts, RspState};
use crate::rsp::eqns::{RspHydBand, LD_HD};
use crate::rsp::hyd_work::RspHydWork;
use crate::state::model::StarModel;

const I_FR_DR_IN: usize = 7;
const I_FR_DT_00: usize = 8;
const I_FR_DER_00: usize = 10;
const I_FR_DFR_00: usize = 11;
const I_FR_DR_00: usize = 12;
const I_FR_DT_OUT: usize = 13;
const I_FR_DER_OUT: usize = 15;
const I_FR_DR_OUT: usize = 17;

/// Face radiative flux $F_r$ and its analytical partial derivatives
/// returned by [`calc_fr`] (`star/private/rsp_step.f90:2323-2495`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RspFrOut {
    /// Face radiative flux $F_{r,00}$ ($\mathrm{erg\,cm^{-2}\,s^{-1}}$).
    pub fr_00: f64,
    /// Analytical partial $\partial F_r / \partial r_{\mathrm{out}}$.
    pub dfr_dr_out: f64,
    /// Analytical partial $\partial F_r / \partial r_{00}$.
    pub dfr_dr_00: f64,
    /// Analytical partial $\partial F_r / \partial r_{\mathrm{in}}$.
    pub dfr_dr_in: f64,
    /// Analytical partial $\partial F_r / \partial V_{\mathrm{out}}$.
    pub dfr_dvol_out: f64,
    /// Analytical partial $\partial F_r / \partial V_{00}$.
    pub dfr_dvol_00: f64,
    /// Analytical partial $\partial F_r / \partial T_{\mathrm{out}}$.
    pub dfr_dt_out: f64,
    /// Analytical partial $\partial F_r / \partial T_{00}$.
    pub dfr_dt_00: f64,
    /// Analytical partial $\partial F_r / \partial e_{r,\mathrm{out}}$.
    pub dfr_der_out: f64,
    /// Analytical partial $\partial F_r / \partial e_{r,00}$.
    pub dfr_der_00: f64,
}

/// Default unimplemented `other_rsp_build_model` hook
/// (`star/other/other_rsp_build_model.f90:42-48`).
///
/// Upstream writes `'no implementation for other_rsp_build_model'` and sets
/// `ierr = -1`.
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
pub fn null_other_rsp_build_model(_id: i32) -> Result<(), StarError> {
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_rsp_build_model \
         (star/other/other_rsp_build_model.f90:42-48, ierr = -1)",
    )))
}

/// Default unimplemented `other_rsp_linear_analysis` hook
/// (`star/other/other_rsp_linear_analysis.f90:32-41`).
///
/// Upstream writes `'no implementation for other_rsp_linear_analysis'` and
/// sets `ierr = -1`.
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
pub fn null_other_rsp_linear_analysis(
    _id: i32,
    _restart: bool,
) -> Result<(), StarError> {
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_rsp_linear_analysis \
         (star/other/other_rsp_linear_analysis.f90:32-41, ierr = -1)",
    )))
}

/// Zero-phase epoch $t_0$ (`TT1`) recorded at RSP cycle reference time
/// (`rsp_phase_time0` in `star/private/rsp_def.f90:332-334`).
#[must_use]
pub const fn rsp_phase_time0(rsp: &RspState) -> f64 {
    rsp.tt1
}

/// Validates strictly inward-increasing temperature and EOS pressure across
/// all zones (`check_for_T_or_P_inversions` in
/// `star/private/rsp_def.f90:625-646`).
///
/// Upstream scans all zones `k = 2..nz` for $T_k \le T_{k-1}$ and then
/// $P_{\mathrm{eos},k} \le P_{\mathrm{eos},k-1}$, stopping with `mesa_error`
/// if any inversion is found. In upstream `:641`, the `Peos` inversion print
/// reads `s% v(k+1)` when `k == nz`; SPYRES safely inspects
/// `model.v.get(k + 1)` via bounds-checked indexing (`#169`, deferred `#1306`)
/// and still fails loudly on the inversion.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when model arrays are shorter than
/// `model.nz` or when any $T$ or $P_{\mathrm{eos}}$ inversion is present.
pub fn check_for_t_or_p_inversions(
    model: &StarModel,
    label: &str,
) -> Result<(), StarError> {
    let nz = model.nz;
    if model.t.len() < nz
        || model.peos.len() < nz
        || model.aux.rsp.ptrb_rsp.len() < nz
        || model.aux.rsp.pvsc_rsp.len() < nz
        || model.v.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "{label}: check_for_T_or_P_inversions arrays shorter than nz={nz} \
             (star/private/rsp_def.f90:625-646)"
        )));
    }
    let mut diagnostics: Vec<String> = Vec::new();
    for k in 1..nz {
        if model.t[k] <= model.t[k - 1] {
            diagnostics.push(format!(
                "{label} T inversion k={} model_number={} T(k)={:e} T(k-1)={:e}",
                k + 1,
                model.model_number,
                model.t[k],
                model.t[k - 1],
            ));
        }
    }
    for k in 1..nz {
        if model.peos[k] <= model.peos[k - 1] {
            // Upstream `:641` passes `s% v(k+1)` when `k == nz` (#169).
            let v_inner = model.v.get(k + 1).copied();
            diagnostics.push(format!(
                "{label} Peos inversion k={} model_number={} \
                 Peos(k)={:e} Peos(k-1)={:e} Ptrb=({:e}, {:e}) \
                 Pvsc=({:e}, {:e}) v=({v_inner:?}, {:e}, {:e})",
                k + 1,
                model.model_number,
                model.peos[k],
                model.peos[k - 1],
                model.aux.rsp.ptrb_rsp[k],
                model.aux.rsp.ptrb_rsp[k - 1],
                model.aux.rsp.pvsc_rsp[k],
                model.aux.rsp.pvsc_rsp[k - 1],
                model.v[k],
                model.v[k - 1],
            ));
        }
    }
    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(StarError::InvalidInput(format!(
            "rsp_one_step check_for_T_or_P_inversions \
             (star/private/rsp_def.f90:625-646): {}",
            diagnostics.join("; ")
        )))
    }
}

/// Validates strictly inward-decreasing face radii down to `r_center`
/// (`check_R` in `star/private/rsp_def.f90:649-667`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.r.len() < model.nz` or if
/// any face radius violates $r_k > r_{k+1}$ (with $r_{\mathrm{nz}+1} =
/// R_{\mathrm{center}}$).
pub fn check_r(model: &StarModel, label: &str) -> Result<(), StarError> {
    let nz = model.nz;
    if model.r.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "{label}: check_R r array length {} < nz={nz} \
             (star/private/rsp_def.f90:649-667)",
            model.r.len()
        )));
    }
    for k in (0..nz).rev() {
        if k + 1 == nz {
            if model.r[k] <= model.r_center {
                return Err(StarError::InvalidInput(format!(
                    "rsp_one_step check_R: {label} bad r k={} \
                     model_number={} r(k)={:e} r_center={:e} \
                     (star/private/rsp_def.f90:655-659)",
                    k + 1,
                    model.model_number,
                    model.r[k],
                    model.r_center,
                )));
            }
        } else if model.r[k] <= model.r[k + 1] {
            return Err(StarError::InvalidInput(format!(
                "rsp_one_step check_R: {label} bad r k={} \
                 model_number={} r(k)={:e} r(k+1)={:e} \
                 (star/private/rsp_def.f90:661-664)",
                k + 1,
                model.model_number,
                model.r[k],
                model.r[k + 1],
            )));
        }
    }
    Ok(())
}

/// Evaluates diffusion-limit Stellingwerf (1975, Appendix A) radiation-pressure
/// radiative flux $F_r$ and analytical partials at Smolec index `i`
/// (`0..=wk.nzn`) (`calc_Fr` in `star/private/rsp_step.f90:2323-2495`).
#[must_use]
pub fn calc_fr(
    model: &StarModel,
    dc: &RspDerivedConsts,
    wk: &RspHydWork,
    i: usize,
) -> RspFrOut {
    let nzn = wk.nzn;
    if i < 1 {
        let mut fr_00 = if model.controls.rsp.hydro_only {
            0.0
        } else {
            model.l_center
        };
        fr_00 /= 4.0 * PI * spyres_math::pow2(model.r_center);
        return RspFrOut {
            fr_00,
            ..RspFrOut::default()
        };
    }

    let k0 = nzn - i;
    let prad_factor = 3.0 / CRAD;
    let w_00 = prad_factor * model.prad[k0];
    let d_w_00_dvol_00 = prad_factor * wk.d_pr_dvol[i];
    let d_w_00_dr_in = prad_factor * wk.d_pr_dr_in[i];
    let d_w_00_dr_00 = prad_factor * wk.d_pr_dr_00[i];
    let d_w_00_der_00 = prad_factor * wk.d_pr_der[i];

    // Surface cell (`k == 1` upstream, `k0 == 0` 0-based).
    if k0 == 0 {
        let fr1 = model.aux.rsp.g_edd * 4.0 * dc.sig;
        return RspFrOut {
            fr_00: fr1 * w_00,
            dfr_dr_out: 0.0,
            dfr_dr_in: fr1 * d_w_00_dr_in,
            dfr_dr_00: fr1 * d_w_00_dr_00,
            dfr_dvol_out: 0.0,
            dfr_dvol_00: fr1 * d_w_00_dvol_00,
            dfr_dt_out: 0.0,
            dfr_dt_00: 0.0,
            dfr_der_out: 0.0,
            dfr_der_00: fr1 * d_w_00_der_00,
        };
    }

    let ko = k0 - 1;
    let w_out = prad_factor * model.prad[ko];
    let d_w_out_dvol_out = prad_factor * wk.d_pr_dvol[i + 1];
    let d_w_out_dr_00 = prad_factor * wk.d_pr_dr_in[i + 1];
    let d_w_out_dr_out = prad_factor * wk.d_pr_dr_00[i + 1];
    let d_w_out_der_out = prad_factor * wk.d_pr_der[i + 1];

    let bw = spyres_math::log(w_out / w_00);
    if bw.abs() < 1.0e-30 {
        return RspFrOut::default();
    }

    let kap_00 = model.opacity[k0];
    let kap_out = model.opacity[ko];
    let bk = spyres_math::log(kap_out / kap_00);

    let fr1 =
        -dc.cl * spyres_math::pow2(model.r[k0]) / (4.0 * PI * model.dm_bar[k0]);

    let fr2a = w_out / kap_out - w_00 / kap_00;
    let d_fr2a_dw_00 = -1.0 / kap_00;
    let d_fr2a_dw_out = 1.0 / kap_out;

    let fr2b = 1.0 - bk / bw;
    let bw2 = spyres_math::pow2(bw);
    let d_fr2b_dw_00 = -bk / bw2 / w_00;
    let d_fr2b_dw_out = bk / bw2 / w_out;

    let fr2 = fr2a / fr2b;
    let fr_00 = fr1 * fr2;
    let d_fr_dw_00 = fr1 * (d_fr2a_dw_00 - fr2 * d_fr2b_dw_00) / fr2b;
    let d_fr_dw_out = fr1 * (d_fr2a_dw_out - fr2 * d_fr2b_dw_out) / fr2b;

    let fr3 = fr1 / (bw - bk);
    let d_fr_dk_00 = (fr3 / kap_00) * (w_00 * bw / kap_00 - fr2);
    let d_fr_dk_out = -(fr3 / kap_out) * (w_out * bw / kap_out - fr2);

    let dfr_dr_in = d_fr_dk_00 * wk.dk_dr_in[i] + d_fr_dw_00 * d_w_00_dr_in;
    let dfr_dr_00 = 2.0 * fr_00 / model.r[k0]
        + d_fr_dk_00 * wk.dk_dr_00[i]
        + d_fr_dk_out * wk.dk_dr_in[i + 1]
        + d_fr_dw_00 * d_w_00_dr_00
        + d_fr_dw_out * d_w_out_dr_00;
    let dfr_dr_out =
        d_fr_dk_out * wk.dk_dr_00[i + 1] + d_fr_dw_out * d_w_out_dr_out;

    let dfr_dvol_00 = d_fr_dk_00 * wk.dk_dvol[i] + d_fr_dw_00 * d_w_00_dvol_00;
    let dfr_dvol_out =
        d_fr_dk_out * wk.dk_dvol[i + 1] + d_fr_dw_out * d_w_out_dvol_out;

    let dfr_dt_out = d_fr_dk_out * wk.dk_dt[i + 1];
    let dfr_dt_00 = d_fr_dk_00 * wk.dk_dt[i];

    let dfr_der_out = d_fr_dw_out * d_w_out_der_out;
    let dfr_der_00 = d_fr_dw_00 * d_w_00_der_00;

    RspFrOut {
        fr_00,
        dfr_dr_out,
        dfr_dr_00,
        dfr_dr_in,
        dfr_dvol_out,
        dfr_dvol_00,
        dfr_dt_out,
        dfr_dt_00,
        dfr_der_out,
        dfr_der_00,
    }
}

/// Evaluates the $d P_{\mathrm{rad}} / dm$ radiative-flux residual and
/// Jacobian row at Smolec zone `i` (`1..=wk.nzn`) (`d_Prad_dm_Fr_eqn` in
/// `star/private/rsp_step.f90:3604-3650`).
pub fn d_prad_dm_fr_eqn(
    model: &StarModel,
    dc: &RspDerivedConsts,
    wk: &RspHydWork,
    band: &mut RspHydBand,
    i: usize,
) {
    let k0 = wk.nzn - i;
    let (_, _, _, il, _) = RspHydBand::row_indices(i);
    band.hd[il] = [0.0; LD_HD + 1];

    let fr = calc_fr(model, dc, wk, i);
    let residual = fr.fr_00 - model.aux.rsp.fr_rsp[k0];
    band.hr[il] = -residual;

    band.hd[il][I_FR_DER_00] = fr.dfr_der_00;
    band.hd[il][I_FR_DER_OUT] = fr.dfr_der_out;
    band.hd[il][I_FR_DR_IN] = fr.dfr_dr_in;
    band.hd[il][I_FR_DR_00] = fr.dfr_dr_00;
    band.hd[il][I_FR_DR_OUT] = fr.dfr_dr_out;
    band.hd[il][I_FR_DT_00] = fr.dfr_dt_00;
    band.hd[il][I_FR_DT_OUT] = fr.dfr_dt_out;
    band.hd[il][I_FR_DFR_00] = -1.0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    #[test]
    fn smoke_null_other_rsp_hooks_error_with_ierr_minus_1() {
        assert!(null_other_rsp_build_model(1).is_err());
        assert!(null_other_rsp_linear_analysis(1, false).is_err());
    }

    #[test]
    fn smoke_rsp_phase_time0_and_checks() {
        let mut model = StarModel::new(
            3,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.aux.rsp.tt1 = 123.5;
        assert_eq!(rsp_phase_time0(&model.aux.rsp), 123.5);

        model.t = vec![1.0e4, 2.0e4, 3.0e4];
        model.peos = vec![1.0e5, 2.0e5, 3.0e5];
        model.aux.rsp.ptrb_rsp = vec![0.0; 3];
        model.aux.rsp.pvsc_rsp = vec![0.0; 3];
        model.v = vec![0.0; 3];
        model.r_center = 1.0e9;
        model.r = vec![3.0e10, 2.0e10, 1.0e10];

        assert!(check_for_t_or_p_inversions(&model, "ok").is_ok());
        assert!(check_r(&model, "ok").is_ok());

        // Peos inversion at innermost cell triggers #169-safe bounds read.
        model.peos[2] = 1.0e5;
        assert!(check_for_t_or_p_inversions(&model, "inv").is_err());
        model.r[2] = 0.5e9;
        assert!(check_r(&model, "bad_r").is_err());
    }

    #[test]
    fn smoke_calc_fr_and_d_prad_dm_fr_eqn() {
        let nzn = 3_usize;
        let mut model = StarModel::new(
            nzn,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.l_center = 1.0e33;
        model.r_center = 1.0e9;
        model.r = vec![3.0e10, 2.0e10, 1.5e10];
        model.dm_bar = vec![1.0e26, 2.0e26, 3.0e26];
        model.opacity = vec![0.4, 0.5, 0.6];
        model.prad = vec![1.0e6, 2.0e6, 3.0e6];
        model.aux.rsp.g_edd = 0.5;
        model.aux.rsp.fr_rsp = vec![1.0e10; nzn];
        model.aux.rsp.et_rsp = vec![0.0; nzn];

        let dc = RspDerivedConsts::from_config(&model.controls.rsp, nzn);
        let mut wk = RspHydWork::from_model(&model);
        wk.d_pr_der[2] = 1.0e-3;
        wk.dk_dt[2] = 1.0e-4;
        wk.dk_dr_in[2] = 1.0e-12;
        wk.dk_dr_00[2] = -1.0e-12;
        wk.d_pr_dr_00[3] = -1.0e-5;

        let inner = calc_fr(&model, &dc, &wk, 0);
        assert!(inner.fr_00.is_finite() && inner.fr_00 > 0.0);

        let surf = calc_fr(&model, &dc, &wk, nzn);
        assert!(surf.fr_00 > 0.0 && surf.dfr_dt_00 == 0.0);

        let mut band = RspHydBand::new(nzn);
        d_prad_dm_fr_eqn(&model, &dc, &wk, &mut band, 2);
        let (_, _, _, il, _) = RspHydBand::row_indices(2);
        assert_eq!(band.hd[il][I_FR_DFR_00], -1.0);
        assert!(band.hr[il].is_finite());
        assert!(band.hd[il][I_FR_DER_00] != 0.0);
    }
}
