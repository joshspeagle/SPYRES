// SPDX-License-Identifier: GPL-3.0-or-later
//! Face convective/turbulent luminosities (`calc_Lc`, `calc_Lt`),
//! Stellingwerf temperature-form radiative flux (`T_form_of_calc_Fr`), and
//! time-weighted combined pressure (`rsp_calc_XP`).

use spyres_const::PI;

use crate::envelope::DerivedConsts;
use crate::state::{RspState, RspWorkspace};

/// Face turbulent kinetic-energy luminosity `L_t` and analytical partials
/// (1-to-1 field match to frozen `RspLtOut`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct LtOut {
    /// Face turbulent luminosity `L_t` (`erg s^-1`).
    pub lt_00: f64,
    /// Analytical partial $\partial L_t / \partial r_{00}$.
    pub dlt_dr_00: f64,
    /// Analytical partial $\partial L_t / \partial r_{\mathrm{in}}$.
    pub dlt_dr_in: f64,
    /// Analytical partial $\partial L_t / \partial r_{\mathrm{out}}$.
    pub dlt_dr_out: f64,
    /// Analytical partial $\partial L_t / \partial V_{00}$.
    pub dlt_dvol_00: f64,
    /// Analytical partial $\partial L_t / \partial V_{\mathrm{out}}$.
    pub dlt_dvol_out: f64,
    /// Analytical partial $\partial L_t / \partial T_{00}$.
    pub dlt_dt_00: f64,
    /// Analytical partial $\partial L_t / \partial T_{\mathrm{out}}$.
    pub dlt_dt_out: f64,
    /// Analytical partial $\partial L_t / \partial e_{r,00}$.
    pub dlt_der_00: f64,
    /// Analytical partial $\partial L_t / \partial e_{r,\mathrm{out}}$.
    pub dlt_der_out: f64,
    /// Analytical partial $\partial L_t / \partial w_{00}$.
    pub dlt_dw_00: f64,
    /// Analytical partial $\partial L_t / \partial w_{\mathrm{out}}$.
    pub dlt_dw_out: f64,
}

/// Face convective luminosity `L_c` and analytical partials
/// (1-to-1 field match to frozen `RspLcOut`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct LcOut {
    /// Face convective luminosity `L_c` (`erg s^-1`).
    pub lc_00: f64,
    /// Analytical partial $\partial L_c / \partial V_{00}$.
    pub dlc_dvol_00: f64,
    /// Analytical partial $\partial L_c / \partial V_{\mathrm{out}}$.
    pub dlc_dvol_out: f64,
    /// Analytical partial $\partial L_c / \partial r_{\mathrm{in}}$.
    pub dlc_dr_in: f64,
    /// Analytical partial $\partial L_c / \partial r_{00}$.
    pub dlc_dr_00: f64,
    /// Analytical partial $\partial L_c / \partial r_{\mathrm{out}}$.
    pub dlc_dr_out: f64,
    /// Analytical partial $\partial L_c / \partial T_{00}$.
    pub dlc_dt_00: f64,
    /// Analytical partial $\partial L_c / \partial T_{\mathrm{out}}$.
    pub dlc_dt_out: f64,
    /// Analytical partial $\partial L_c / \partial e_{r,00}$.
    pub dlc_der_00: f64,
    /// Analytical partial $\partial L_c / \partial e_{r,\mathrm{out}}$.
    pub dlc_der_out: f64,
    /// Analytical partial $\partial L_c / \partial w_{00}$.
    pub dlc_dw_00: f64,
    /// Analytical partial $\partial L_c / \partial w_{\mathrm{out}}$.
    pub dlc_dw_out: f64,
}

/// Face Stellingwerf radiative flux `F_r` and analytical partials
/// (1-to-1 field match to frozen `RspFrTOut`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct FrOut {
    /// Face radiative flux `F_r` (`erg cm^-2 s^-1`).
    pub fr_00: f64,
    /// Analytical partial $\partial F_r / \partial r_{\mathrm{out}}$.
    pub dfr_dr_out: f64,
    /// Analytical partial $\partial F_r / \partial r_{\mathrm{in}}$.
    pub dfr_dr_in: f64,
    /// Analytical partial $\partial F_r / \partial r_{00}$.
    pub dfr_dr_00: f64,
    /// Analytical partial $\partial F_r / \partial T_{\mathrm{out}}$.
    pub dfr_dt_out: f64,
    /// Analytical partial $\partial F_r / \partial T_{00}$.
    pub dfr_dt_00: f64,
    /// Analytical partial $\partial F_r / \partial V_{00}$.
    pub dfr_dvol_00: f64,
}

/// Time-weighted combined pressure `XP` and analytical partials
/// (1-to-1 field match to frozen `RspXpOut`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct XpOut {
    /// Time-weighted combined pressure (`dyn cm^-2`).
    pub xp: f64,
    /// Analytical partial $\partial \mathrm{XP} / \partial T_{00}$.
    pub d_xp_dt_00: f64,
    /// Analytical partial $\partial \mathrm{XP} / \partial e_{r,00}$.
    pub d_xp_der_00: f64,
    /// Analytical partial $\partial \mathrm{XP} / \partial w_{00}$.
    pub d_xp_dw_00: f64,
    /// Analytical partial $\partial \mathrm{XP} / \partial r_{\mathrm{in}}$.
    pub d_xp_dr_in: f64,
    /// Analytical partial $\partial \mathrm{XP} / \partial r_{00}$.
    pub d_xp_dr_00: f64,
    /// Analytical partial $\partial \mathrm{XP} / \partial V_{00}$.
    pub d_xp_dvol_00: f64,
}

/// Evaluates turbulent luminosity `L_t` at face `i` (`0..=nzn`, `calc_Lt`).
pub fn calc_lt(
    state: &mut RspState,
    dc: &DerivedConsts,
    ws: &RspWorkspace,
    i: usize,
) -> LtOut {
    let wk = &ws.hyd;
    let nzn = wk.nzn;
    let k_f = nzn + 1 - i;
    if i == 0
        || i <= dc.ibotom
        || i == nzn
        || dc.alfa == 0.0
        || dc.alfat == 0.0
        || k_f < state.min_k_for_turbulent_flux
    {
        if i > 0 && i <= nzn {
            state.lt[nzn - i] = 0.0;
        }
        return LtOut::default();
    }
    let k0 = nzn - i;
    let ko = k0 - 1;
    let pom3 = (spyres_math::pow3(wk.w[ko]) - spyres_math::pow3(wk.w[k0]))
        / state.dm_bar[k0];
    let pom = -2.0 / 3.0
        * dc.alfa
        * dc.alfat
        * spyres_math::pow2(dc.p4 * spyres_math::pow2(state.r[k0]));
    let (v0, vo) = (state.vol[k0], state.vol[ko]);
    let rho2_face = f64::midpoint(1.0 / (v0 * v0), 1.0 / (vo * vo));
    let hp = state.hp_face[k0];
    let pom2 = hp * rho2_face;
    let lt_00 = pom * pom2 * pom3;
    state.lt[k0] = lt_00;

    let tem1 = lt_00 / hp;
    let tem2 = lt_00 / pom2 * hp;
    let d_pom2_dvol_00 =
        wk.dhp_dvol_00[i] * rho2_face - hp / spyres_math::pow3(v0);
    let d_pom2_dvol_out =
        wk.dhp_dvol_out[i] * rho2_face - hp / spyres_math::pow3(vo);
    let tem_w = pom * pom2 * 3.0 / state.dm_bar[k0];

    LtOut {
        lt_00,
        dlt_dr_00: 4.0 * lt_00 / state.r[k0]
            - tem2 / spyres_math::pow3(v0) * wk.dvol_dr_00[i]
            - tem2 / spyres_math::pow3(vo) * wk.dvol_dr_in[i + 1]
            + tem1 * wk.dhp_dr_00[i],
        dlt_dr_in: -tem2 / spyres_math::pow3(v0) * wk.dvol_dr_in[i]
            + tem1 * wk.dhp_dr_in[i],
        dlt_dr_out: -tem2 / spyres_math::pow3(vo) * wk.dvol_dr_00[i + 1]
            + tem1 * wk.dhp_dr_out[i],
        dlt_dvol_00: pom * pom3 * d_pom2_dvol_00,
        dlt_dvol_out: pom * pom3 * d_pom2_dvol_out,
        dlt_dt_00: tem1 * wk.dhp_dt_00[i],
        dlt_dt_out: tem1 * wk.dhp_dt_out[i],
        dlt_der_00: tem1 * wk.dhp_der_00[i],
        dlt_der_out: tem1 * wk.dhp_der_out[i],
        dlt_dw_00: -tem_w * spyres_math::pow2(wk.w[k0]),
        dlt_dw_out: tem_w * spyres_math::pow2(wk.w[ko]),
    }
}

/// Evaluates convective luminosity `L_c` at face `i` (`0..=nzn`, `calc_Lc`).
pub fn calc_lc(
    state: &mut RspState,
    dc: &DerivedConsts,
    ws: &RspWorkspace,
    i: usize,
) -> LcOut {
    let wk = &ws.hyd;
    let nzn = wk.nzn;
    if i == 0 || i <= dc.ibotom || i == nzn || dc.alfa == 0.0 {
        if i > 0 && i <= nzn {
            state.lc[nzn - i] = 0.0;
        }
        return LcOut::default();
    }
    let k0 = nzn - i;
    if wk.w[k0] < dc.efl0 * 1.0e-8 {
        state.lc[k0] = 0.0;
        return LcOut::default();
    }
    let ko = k0 - 1;
    let pom3 = f64::midpoint(wk.w[k0], wk.w[ko]);
    let (v0, vo) = (state.vol[k0], state.vol[ko]);
    let (t0, to) = (state.t[k0], state.t[ko]);
    let r_k = state.r[k0];
    let pii = state.pii_face[k0];

    let pom0 = dc.p4
        * spyres_math::pow2(r_k)
        * (dc.alfac / dc.alfas)
        * f64::midpoint(t0 / v0, to / vo);
    let lc_00 = pom0 * pii * pom3;
    state.lc[k0] = lc_00;

    let dlc_dw_00 = pom0 * pii * 0.5;
    let dlc_dw_out = if i >= nzn - 1 { 0.0 } else { pom0 * pii * 0.5 };
    let pom2 = dc.p4
        * spyres_math::pow2(r_k)
        * pii
        * pom3
        * 0.5
        * (dc.alfac / dc.alfas);
    let pom = pom0 * pom3;

    LcOut {
        lc_00,
        dlc_dvol_00: pom * wk.dpii_dvol_00[i] - pom2 * t0 / (v0 * v0),
        dlc_dvol_out: pom * wk.dpii_dvol_out[i] - pom2 * to / (vo * vo),
        dlc_dr_00: pom * wk.dpii_dr_00[i] + 2.0 * lc_00 / r_k
            - pom2
                * (t0 / (v0 * v0) * wk.dvol_dr_00[i]
                    + to / (vo * vo) * wk.dvol_dr_in[i + 1]),
        dlc_dr_in: pom * wk.dpii_dr_in[i]
            - pom2 * t0 / (v0 * v0) * wk.dvol_dr_in[i],
        dlc_dr_out: pom * wk.dpii_dr_out[i]
            - pom2 * to / (vo * vo) * wk.dvol_dr_00[i + 1],
        dlc_dt_00: pom * wk.dpii_dt_00[i] + pom2 / v0,
        dlc_dt_out: pom * wk.dpii_dt_out[i] + pom2 / vo,
        dlc_der_00: pom * wk.dpii_der_00[i],
        dlc_der_out: pom * wk.dpii_der_out[i],
        dlc_dw_00,
        dlc_dw_out,
    }
}

/// Evaluates Stellingwerf (1975) temperature-form radiative flux `F_r`
/// (`T_form_of_calc_Fr` in `star/private/rsp_step.f90:3690-3792`).
#[must_use]
pub fn t_form_of_calc_fr(
    state: &RspState,
    dc: &DerivedConsts,
    ws: &RspWorkspace,
    i: usize,
) -> FrOut {
    let wk = &ws.hyd;
    let nzn = wk.nzn;
    let unset = f64::from_bits(0x7FF4_0000_0000_0000);
    if i < 1 {
        return FrOut {
            fr_00: state.l_center
                / (4.0 * PI * spyres_math::pow2(state.r_center)),
            dfr_dvol_00: unset,
            ..FrOut::default()
        };
    }
    let k0 = nzn - i;
    if i == nzn {
        let fr_00 = 2.0 * dc.sig * spyres_math::powi_f90(state.t[k0], 4);
        return FrOut {
            fr_00,
            dfr_dt_00: 4.0 * fr_00 / state.t[k0],
            dfr_dvol_00: unset,
            ..FrOut::default()
        };
    }
    let ko = k0 - 1;
    let w = spyres_math::powi_f90(state.t[k0], 4);
    let wp = spyres_math::powi_f90(state.t[ko], 4);
    let bw =
        4.0 * (spyres_math::log(state.t[ko]) - spyres_math::log(state.t[k0]));
    if bw.abs() < 1.0e-20 {
        return FrOut {
            dfr_dvol_00: unset,
            ..FrOut::default()
        };
    }
    let (op0, opo) = (state.opacity[k0], state.opacity[ko]);
    let bk = spyres_math::log(opo / op0);
    if (1.0 - bk / bw).abs() < 1.0e-15 || (bw - bk).abs() < 1.0e-15 {
        return FrOut {
            dfr_dvol_00: unset,
            ..FrOut::default()
        };
    }
    let t1 =
        -dc.cl * spyres_math::pow2(state.r[k0]) / (4.0 * PI * state.dm_bar[k0]);
    let t2 = (wp / opo - w / op0) / (1.0 - bk / bw);
    let fr_00 = t1 * t2;
    let t3 = t1 / (bw - bk);
    let dfr_dk_00 = (t3 / op0) * (w * bw / op0 - t2);
    let dfr_dk_out = -(t3 / opo) * (wp * bw / opo - t2);

    FrOut {
        fr_00,
        dfr_dr_out: dfr_dk_out * wk.dk_dr_00[i + 1],
        dfr_dr_in: dfr_dk_00 * wk.dk_dr_in[i],
        dfr_dr_00: 2.0 * fr_00 / state.r[k0]
            + dfr_dk_00 * wk.dk_dr_00[i]
            + dfr_dk_out * wk.dk_dr_in[i + 1],
        dfr_dt_out: 4.0 * (t3 / state.t[ko]) * (wp * bw / opo - t2 * bk / bw)
            + dfr_dk_out * wk.dk_dt[i + 1],
        dfr_dt_00: -4.0 * (t3 / state.t[k0]) * (w * bw / op0 - t2 * bk / bw)
            + dfr_dk_00 * wk.dk_dt[i],
        dfr_dvol_00: dfr_dk_00 * wk.dk_dvol[i],
    }
}

/// Evaluates time-weighted combined pressure `XP` at Smolec index `i`
/// (`1..=nzn + 1`, `rsp_calc_XP` in `star/private/rsp_step.f90:2498-2582`).
#[must_use]
pub fn rsp_calc_xp(
    state: &RspState,
    dc: &DerivedConsts,
    ws: &RspWorkspace,
    i: usize,
) -> XpOut {
    let wk = &ws.hyd;
    if i > wk.nzn {
        let xp = if state.psurf > 0.0 { state.psurf } else { 0.0 };
        return XpOut {
            xp,
            ..XpOut::default()
        };
    }
    let k0 = wk.nzn - i;
    let xp = dc.theta * (state.pgas[k0] + state.prad[k0])
        + dc.theta1 * (state.pgas_start[k0] + state.prad_start[k0])
        + dc.thetaq * state.pvsc[k0]
        + dc.thetaq1 * state.pvsc_start[k0]
        + dc.thetat * state.ptrb[k0]
        + dc.thetat1 * state.ptrb_start[k0];
    XpOut {
        xp,
        d_xp_dt_00: dc.theta * wk.d_pg_dt[i] + dc.thetaq * wk.d_pvsc_dt[i],
        d_xp_der_00: dc.theta * wk.d_pr_der[i],
        d_xp_dw_00: dc.thetat * wk.dptrb_dw_00[i],
        d_xp_dr_in: dc.theta * (wk.d_pg_dr_in[i] + wk.d_pr_dr_in[i])
            + dc.thetaq * wk.d_pvsc_dr_in[i]
            + dc.thetat * wk.dptrb_dr_in[i],
        d_xp_dr_00: dc.theta * (wk.d_pg_dr_00[i] + wk.d_pr_dr_00[i])
            + dc.thetaq * wk.d_pvsc_dr_00[i]
            + dc.thetat * wk.dptrb_dr_00[i],
        d_xp_dvol_00: dc.theta * (wk.d_pg_dvol[i] + wk.d_pr_dvol[i])
            + dc.thetaq * wk.d_pvsc_dvol[i]
            + dc.thetat * wk.dptrb_dvol_00[i],
    }
}
