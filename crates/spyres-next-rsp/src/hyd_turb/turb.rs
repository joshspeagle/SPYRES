// SPDX-License-Identifier: GPL-3.0-or-later
//! Turbulent speed equilibrium (`check_omega`), turbulent pressure
//! (`calc_Pturb`), eddy-viscosity stress (`calc_Chi`), shear dissipation
//! (`calc_Eq`), and source/sink coupling (`calc_source_sink`).

use spyres_const::PI;

use crate::envelope::{DerivedConsts, EnvelopeError};
use crate::state::{RspHydWork, RspState};

pub(super) fn check_omega(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) -> Result<(), EnvelopeError> {
    if i > dc.ibotom && i < wk.nzn && dc.alfa != 0.0 {
        let k0 = wk.nzn - i;
        if wk.w[k0] > dc.efl0 {
            return Ok(());
        }
        if i == 1 {
            return Err(EnvelopeError::InvalidInput(
                "check_omega with IBOTOM == 0 is out of bounds".to_owned(),
            ));
        }
        let pom = f64::midpoint(
            state.pii_face[k0] / state.hp_face[k0],
            state.pii_face[k0 + 1] / state.hp_face[k0 + 1],
        );
        let pom2 =
            state.t[k0] * (state.pgas[k0] + state.prad[k0]) * state.qq[k0]
                / state.cp[k0];
        let sours = pom * pom2;
        let damps = (dc.cede / dc.alfa)
            / f64::midpoint(state.hp_face[k0], state.hp_face[k0 + 1]);
        let pom3 = (dc.gammar * dc.gammar) / (dc.alfa * dc.alfa) * 4.0 * dc.sig;
        let pom4 = spyres_math::pow3(state.t[k0])
            * spyres_math::pow2(state.vol[k0])
            / (state.cp[k0] * state.opacity[k0]);
        let rad_damp = pom3 * pom4
            / f64::midpoint(
                spyres_math::pow2(state.hp_face[k0]),
                spyres_math::pow2(state.hp_face[k0 + 1]),
            );
        let delta = rad_damp * rad_damp + 4.0 * damps * sours;
        let mut sol = if delta >= 0.0 {
            (-rad_damp + delta.sqrt()) / (2.0 * damps)
        } else {
            -99.99
        };
        if sol >= 0.0 {
            sol *= sol;
        }
        if sol > 0.0 {
            wk.w[k0] = sol.sqrt();
            state.et[k0] = wk.w[k0] * wk.w[k0];
        }
    }
    Ok(())
}

pub(super) fn calc_pturb(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) {
    let k0 = wk.nzn - i;
    if dc.alfa == 0.0 || dc.alfap == 0.0 || i <= dc.ibotom || i >= wk.nzn {
        state.ptrb[k0] = 0.0;
        wk.dptrb_dvol_00[i] = 0.0;
        wk.dptrb_dw_00[i] = 0.0;
        wk.dptrb_dr_00[i] = 0.0;
        wk.dptrb_dr_in[i] = 0.0;
    } else {
        let vol = state.vol[k0];
        let w_k = wk.w[k0];
        let ptrb = dc.alfap * spyres_math::pow2(w_k) / vol;
        state.ptrb[k0] = ptrb;
        wk.dptrb_dvol_00[i] = -ptrb / vol;
        wk.dptrb_dw_00[i] = 2.0 * dc.alfap * w_k / vol;
        let tem1 = -dc.alfap * spyres_math::pow2(w_k) / (vol * vol);
        wk.dptrb_dr_00[i] = tem1 * wk.dvol_dr_00[i];
        wk.dptrb_dr_in[i] = tem1 * wk.dvol_dr_in[i];
    }
}

#[allow(clippy::similar_names)]
pub(super) fn calc_chi(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) -> Result<(), EnvelopeError> {
    let k0 = wk.nzn - i;
    if dc.alfa == 0.0 || i <= dc.ibotom || i >= wk.nzn {
        state.chi[k0] = 0.0;
        wk.dchi_dt_out[i] = 0.0;
        wk.dchi_dt_00[i] = 0.0;
        wk.dchi_dt_in[i] = 0.0;
        wk.dchi_der_out[i] = 0.0;
        wk.dchi_der_00[i] = 0.0;
        wk.dchi_der_in[i] = 0.0;
        wk.dchi_dw_00[i] = 0.0;
        wk.dchi_dr_out[i] = 0.0;
        wk.dchi_dr_00[i] = 0.0;
        wk.dchi_dr_in[i] = 0.0;
        wk.dchi_dr_in2[i] = 0.0;
        return Ok(());
    }
    if i == 1 {
        return Err(EnvelopeError::InvalidInput(
            "calc_Chi with IBOTOM == 0 is out of bounds".to_owned(),
        ));
    }
    let ki = k0 + 1;
    let pom = (16.0 / 3.0) * PI * dc.alfa * dc.alfam / state.dm[k0];
    let vol = state.vol[k0];
    let pom1 = wk.w[k0] / (vol * vol);
    let r0_3 = spyres_math::pow3(state.r[k0]);
    let ri_3 = spyres_math::pow3(state.r[ki]);
    let pom2 = f64::midpoint(r0_3 * r0_3, ri_3 * ri_3);
    let pom4 = f64::midpoint(state.hp_face[k0], state.hp_face[ki]);
    let pom3 = state.v[k0] / state.r[k0] - state.v[ki] / state.r[ki];
    let pomt3 = pom * pom1 * pom2 * pom4;
    let pomt1 = pom * pom2 * pom3 * pom4;
    let pomt2 = pom * pom1 * pom3 * pom4;
    let pomt4 = pom * pom1 * pom2 * pom3;

    let chi = pomt1 * pom1;
    state.chi[k0] = chi;

    wk.dchi_dvol_out[i] = pomt4 * 0.5 * wk.dhp_dvol_out[i];
    wk.dchi_dvol_00[i] =
        pomt4 * 0.5 * (wk.dhp_dvol_00[i] + wk.dhp_dvol_out[i - 1])
            - 2.0 * chi / vol;
    wk.dchi_dvol_in[i] = pomt4 * 0.5 * wk.dhp_dvol_00[i - 1];
    wk.dchi_dt_out[i] = pomt4 * 0.5 * wk.dhp_dt_out[i];
    wk.dchi_dt_00[i] = pomt4 * 0.5 * (wk.dhp_dt_00[i] + wk.dhp_dt_out[i - 1]);
    wk.dchi_dt_in[i] = pomt4 * 0.5 * wk.dhp_dt_00[i - 1];
    wk.dchi_der_out[i] = pomt4 * 0.5 * wk.dhp_der_out[i];
    wk.dchi_der_00[i] =
        pomt4 * 0.5 * (wk.dhp_der_00[i] + wk.dhp_der_out[i - 1]);
    wk.dchi_der_in[i] = pomt4 * 0.5 * wk.dhp_der_00[i - 1];
    wk.dchi_dw_00[i] = pomt1 / (vol * vol);
    wk.dchi_dr_out[i] = pomt4 * 0.5 * wk.dhp_dr_out[i];
    let r0_2 = spyres_math::pow2(state.r[k0]);
    let ri_2 = spyres_math::pow2(state.r[ki]);
    wk.dchi_dr_00[i] = -2.0 * chi / vol * wk.dvol_dr_00[i]
        + pomt2 * 3.0 * ((state.r[k0] * r0_2) * r0_2)
        + pomt3
            * (2.0 / state.dt / state.r[k0]
                - state.v[k0] / spyres_math::pow2(state.r[k0]))
        + pomt4 * 0.5 * (wk.dhp_dr_00[i] + wk.dhp_dr_out[i - 1]);
    wk.dchi_dr_in[i] = -2.0 * chi / vol * wk.dvol_dr_in[i]
        + pomt2 * 3.0 * ((state.r[ki] * ri_2) * ri_2)
        - pomt3
            * (2.0 / state.dt / state.r[ki]
                - state.v[ki] / spyres_math::pow2(state.r[ki]))
        + pomt4 * 0.5 * (wk.dhp_dr_in[i] + wk.dhp_dr_00[i - 1]);
    wk.dchi_dr_in2[i] = pomt4 * 0.5 * wk.dhp_dr_in[i - 1];
    Ok(())
}

#[allow(clippy::similar_names)]
pub(super) fn calc_eq(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) -> Result<(), EnvelopeError> {
    let k0 = wk.nzn - i;
    if dc.alfa == 0.0 || i <= dc.ibotom || i >= wk.nzn {
        state.eq[k0] = 0.0;
        wk.deq_dr_out[i] = 0.0;
        wk.deq_dr_00[i] = 0.0;
        wk.deq_dr_in[i] = 0.0;
        wk.deq_dr_in2[i] = 0.0;
        wk.deq_dvol_out[i] = 0.0;
        wk.deq_dvol_00[i] = 0.0;
        wk.deq_dvol_in[i] = 0.0;
        wk.deq_dt_out[i] = 0.0;
        wk.deq_dt_00[i] = 0.0;
        wk.deq_dt_in[i] = 0.0;
        wk.deq_der_out[i] = 0.0;
        wk.deq_der_00[i] = 0.0;
        wk.deq_der_in[i] = 0.0;
        wk.deq_dw_00[i] = 0.0;
        return Ok(());
    }
    if i == 1 {
        return Err(EnvelopeError::InvalidInput(
            "calc_Eq with IBOTOM == 0 is out of bounds".to_owned(),
        ));
    }
    let ki = k0 + 1;
    let rri = f64::midpoint(state.r[k0], state.r_start[k0]);
    let rrm = f64::midpoint(state.r[ki], state.r_start[ki]);
    let uui = f64::midpoint(state.v[k0], state.v_start[k0]);
    let uum = f64::midpoint(state.v[ki], state.v_start[ki]);

    let pom0 = dc.p4 / state.dm[k0] * (uui / rri - uum / rrm);
    let chi_tw = dc.thetau * state.chi[k0] + dc.thetau1 * state.chi_start[k0];
    let pom2 = dc.p4 / state.dm[k0] * chi_tw;
    state.eq[k0] = pom0 * chi_tw;

    let pom = pom0 * dc.thetau;
    wk.deq_dvol_out[i] = pom * dc.thetau * wk.dchi_dvol_out[i];
    wk.deq_dvol_00[i] = pom * dc.thetau * wk.dchi_dvol_00[i];
    wk.deq_dvol_in[i] = pom * dc.thetau * wk.dchi_dvol_in[i];
    wk.deq_dr_out[i] = pom * wk.dchi_dr_out[i];
    wk.deq_dr_00[i] = pom * wk.dchi_dr_00[i]
        + pom2 * (1.0 / (rri * state.dt) - 0.5 * uui / (rri * rri));
    wk.deq_dr_in[i] = pom * wk.dchi_dr_in[i]
        - pom2 * (1.0 / (rrm * state.dt) - 0.5 * uum / (rrm * rrm));
    wk.deq_dr_in2[i] = pom * wk.dchi_dr_in2[i];
    wk.deq_dt_out[i] = pom * wk.dchi_dt_out[i];
    wk.deq_dt_00[i] = pom * wk.dchi_dt_00[i];
    wk.deq_dt_in[i] = pom * wk.dchi_dt_in[i];
    wk.deq_der_out[i] = pom * wk.dchi_der_out[i];
    wk.deq_der_00[i] = pom * wk.dchi_der_00[i];
    wk.deq_der_in[i] = pom * wk.dchi_der_in[i];
    wk.deq_dw_00[i] = pom * wk.dchi_dw_00[i];
    Ok(())
}

#[allow(clippy::similar_names, clippy::too_many_lines)]
pub(super) fn calc_source_sink(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) -> Result<(), EnvelopeError> {
    let k0 = wk.nzn - i;
    if dc.alfa == 0.0 || i <= dc.ibotom || i >= wk.nzn {
        state.coupl[k0] = 0.0;
        return Ok(());
    }
    if i == 1 {
        return Err(EnvelopeError::InvalidInput(
            "calc_source_sink with IBOTOM == 0 is out of bounds".to_owned(),
        ));
    }
    let ki = k0 + 1;
    let (hp0, hpi) = (state.hp_face[k0], state.hp_face[ki]);
    let (pii0, piii) = (state.pii_face[k0], state.pii_face[ki]);
    let (t_k, cp_k, op_k) = (state.t[k0], state.cp[k0], state.opacity[k0]);
    let (qq_k, vol_k) = (state.qq[k0], state.vol[k0]);
    let p_k = state.pgas[k0] + state.prad[k0];
    let w_k = wk.w[k0];

    let pom0 = f64::midpoint(pii0 / hp0, piii / hpi);
    let qq_div_cp = qq_k / cp_k;
    let pom2_s = t_k * p_k * qq_div_cp;
    let source = pom0 * pom2_s * w_k;

    let tem1 = pom2_s * w_k * 0.5;
    let (temi, temm) = (-pii0 / (hp0 * hp0), -piii / (hpi * hpi));
    let d_pom_dvol_00 = 0.5
        * (wk.dpii_dvol_00[i] - pii0 / hp0 * wk.dhp_dvol_00[i])
        / hp0
        + 0.5 * (wk.dpii_dvol_out[i - 1] - piii / hpi * wk.dhp_dvol_out[i - 1])
            / hpi;
    let d_qq_div_cp_dvol =
        (wk.dqq_dvol[i] - wk.dcp_dvol[i] * qq_k / cp_k) / cp_k;
    let d_pom2_dvol_00 = t_k
        * ((wk.d_pg_dvol[i] + wk.d_pr_dvol[i]) * qq_div_cp
            + p_k * d_qq_div_cp_dvol);
    let dsrc_dvol_out =
        tem1 * (wk.dpii_dvol_out[i] / hp0 + temi * wk.dhp_dvol_out[i]);
    let dsrc_dvol_00 = w_k * (d_pom_dvol_00 * pom2_s + pom0 * d_pom2_dvol_00);
    let dsrc_dvol_in =
        tem1 * (wk.dpii_dvol_00[i - 1] / hpi + temm * wk.dhp_dvol_00[i - 1]);

    let dsrc_dr_out =
        tem1 * (wk.dpii_dr_out[i] / hp0 + temi * wk.dhp_dr_out[i]);
    let mut dsrc_dr_00 = tem1
        * (wk.dpii_dr_00[i] / hp0
            + wk.dpii_dr_out[i - 1] / hpi
            + temi * wk.dhp_dr_00[i]
            + temm * wk.dhp_dr_out[i - 1]);
    let mut dsrc_dr_in = tem1
        * (wk.dpii_dr_in[i] / hp0
            + wk.dpii_dr_00[i - 1] / hpi
            + temi * wk.dhp_dr_in[i]
            + temm * wk.dhp_dr_00[i - 1]);
    let dsrc_dr_in2 =
        tem1 * (wk.dpii_dr_in[i - 1] / hpi + temm * wk.dhp_dr_in[i - 1]);

    let dsrc_dt_out =
        tem1 * (wk.dpii_dt_out[i] / hp0 + temi * wk.dhp_dt_out[i]);
    let mut dsrc_dt_00 = tem1
        * (wk.dpii_dt_00[i] / hp0
            + wk.dpii_dt_out[i - 1] / hpi
            + temi * wk.dhp_dt_00[i]
            + temm * wk.dhp_dt_out[i - 1]);
    let dsrc_dt_in =
        tem1 * (wk.dpii_dt_00[i - 1] / hpi + temm * wk.dhp_dt_00[i - 1]);

    let dsrc_der_out =
        tem1 * (wk.dpii_der_out[i] / hp0 + temi * wk.dhp_der_out[i]);
    let mut dsrc_der_00 = tem1
        * (wk.dpii_der_00[i] / hp0
            + wk.dpii_der_out[i - 1] / hpi
            + temi * wk.dhp_der_00[i]
            + temm * wk.dhp_der_out[i - 1]);
    let dsrc_der_in =
        tem1 * (wk.dpii_der_00[i - 1] / hpi + temm * wk.dhp_der_00[i - 1]);

    let dsrc_dw_00 = pom0 * pom2_s;
    let pom_w = pom0 * w_k;
    dsrc_dt_00 += pom_w / cp_k
        * (p_k * qq_k + t_k * qq_k * wk.d_pg_dt[i] + t_k * p_k * wk.dqq_dt[i]
            - t_k * p_k * qq_k / cp_k * wk.dcp_dt[i]);
    dsrc_der_00 += pom_w / cp_k * t_k * qq_k * wk.d_pr_der[i];
    dsrc_dr_00 += pom_w * t_k / cp_k
        * (qq_k * (wk.d_pg_dr_00[i] + wk.d_pr_dr_00[i])
            + p_k * wk.dqq_dr_00[i]
            - p_k * qq_k / cp_k * wk.dcp_dr_00[i]);
    dsrc_dr_in += pom_w * t_k / cp_k
        * (qq_k * (wk.d_pg_dr_in[i] + wk.d_pr_dr_in[i])
            + p_k * wk.dqq_dr_in[i]
            - p_k * qq_k / cp_k * wk.dcp_dr_in[i]);

    let pom_d = (dc.cede / dc.alfa)
        * (spyres_math::pow3(w_k) - spyres_math::pow3(dc.efl0));
    let pom2_d = f64::midpoint(hp0, hpi);
    let damp = pom_d / pom2_d;
    let tem_d = -0.5 * pom_d / (pom2_d * pom2_d);
    let d_damp_dvol_out = tem_d * wk.dhp_dvol_out[i];
    let d_damp_dvol_00 = tem_d * (wk.dhp_dvol_00[i] + wk.dhp_dvol_out[i - 1]);
    let d_damp_dvol_in = tem_d * wk.dhp_dvol_00[i - 1];
    let d_damp_dr_out = tem_d * wk.dhp_dr_out[i];
    let d_damp_dr_00 = tem_d * (wk.dhp_dr_00[i] + wk.dhp_dr_out[i - 1]);
    let d_damp_dr_in = tem_d * (wk.dhp_dr_in[i] + wk.dhp_dr_00[i - 1]);
    let d_damp_dr_in2 = tem_d * wk.dhp_dr_in[i - 1];
    let d_damp_dt_00 = tem_d * (wk.dhp_dt_00[i] + wk.dhp_dt_out[i - 1]);
    let d_damp_dt_out = tem_d * wk.dhp_dt_out[i];
    let d_damp_dt_in = tem_d * wk.dhp_dt_00[i - 1];
    let d_damp_der_00 = tem_d * (wk.dhp_der_00[i] + wk.dhp_der_out[i - 1]);
    let d_damp_der_out = tem_d * wk.dhp_der_out[i];
    let d_damp_der_in = tem_d * wk.dhp_der_00[i - 1];
    let d_damp_dw_00 =
        3.0 * (dc.cede / dc.alfa) / pom2_d * spyres_math::pow2(w_k);

    let mut dampr = 0.0;
    let mut dampr_p = [0.0_f64; 14];
    if dc.gammar != 0.0 {
        let pom_r =
            (dc.gammar * dc.gammar) / (dc.alfa * dc.alfa) * 4.0 * dc.sig;
        let pom2a = spyres_math::pow3(t_k) * spyres_math::pow2(vol_k);
        let pom2b = 1.0 / (cp_k * op_k);
        let pom2_r = pom2a * pom2b;
        let pom3_r = w_k * w_k;
        let pom4_r = f64::midpoint(hp0 * hp0, hpi * hpi);
        dampr = pom_r * pom2_r * pom3_r / pom4_r;
        let tem_r = -dampr / pom4_r;
        let d_pom2a_dvol = 2.0 * spyres_math::pow3(t_k) * vol_k;
        let d_pom2b_dvol =
            -pom2b * (wk.dcp_dvol[i] / cp_k + wk.dk_dvol[i] / op_k);
        let d_pom2_dvol = d_pom2a_dvol * pom2b + pom2a * d_pom2b_dvol;
        let d_pom4_dvol =
            hp0 * wk.dhp_dvol_00[i] + hpi * wk.dhp_dvol_out[i - 1];
        let tem_r2 = pom_r * pom3_r / pom4_r;
        let cpk = cp_k * op_k;
        dampr_p[0] = tem_r * hp0 * wk.dhp_dr_out[i];
        dampr_p[1] = tem_r
            * (hp0 * wk.dhp_dr_00[i] + hpi * wk.dhp_dr_out[i - 1])
            + tem_r2
                * spyres_math::pow3(t_k)
                * (2.0 * vol_k * wk.dvol_dr_00[i]
                    - vol_k
                        * vol_k
                        * (wk.dcp_dr_00[i] / cp_k + wk.dk_dr_00[i] / op_k))
                / cpk;
        dampr_p[2] = tem_r
            * (hp0 * wk.dhp_dr_in[i] + hpi * wk.dhp_dr_00[i - 1])
            + tem_r2
                * spyres_math::pow3(t_k)
                * (2.0 * vol_k * wk.dvol_dr_in[i]
                    - vol_k
                        * vol_k
                        * (wk.dcp_dr_in[i] / cp_k + wk.dk_dr_in[i] / op_k))
                / cpk;
        dampr_p[3] = tem_r * hpi * wk.dhp_dr_in[i - 1];
        dampr_p[4] = tem_r * hp0 * wk.dhp_dvol_out[i];
        dampr_p[5] =
            pom_r * pom3_r * (d_pom2_dvol - pom2_r * d_pom4_dvol / pom4_r)
                / pom4_r;
        dampr_p[6] = tem_r * hpi * wk.dhp_dvol_00[i - 1];
        dampr_p[7] = tem_r * hp0 * wk.dhp_dt_out[i];
        dampr_p[8] = tem_r
            * (hp0 * wk.dhp_dt_00[i] + hpi * wk.dhp_dt_out[i - 1])
            + tem_r2
                * spyres_math::pow2(vol_k)
                * (3.0 * spyres_math::pow2(t_k)
                    - spyres_math::pow3(t_k)
                        * (wk.dcp_dt[i] / cp_k + wk.dk_dt[i] / op_k))
                / cpk;
        dampr_p[9] = tem_r * hpi * wk.dhp_dt_00[i - 1];
        dampr_p[10] = tem_r * hp0 * wk.dhp_der_out[i];
        dampr_p[11] =
            tem_r * (hp0 * wk.dhp_der_00[i] + hpi * wk.dhp_der_out[i - 1]);
        dampr_p[12] = tem_r * hpi * wk.dhp_der_00[i - 1];
        dampr_p[13] = pom_r * pom2_r / pom4_r * 2.0 * w_k;
    }

    state.coupl[k0] = source - damp - dampr;
    wk.dc_dr_out[i] = dsrc_dr_out - d_damp_dr_out - dampr_p[0];
    wk.dc_dr_00[i] = dsrc_dr_00 - d_damp_dr_00 - dampr_p[1];
    wk.dc_dr_in[i] = dsrc_dr_in - d_damp_dr_in - dampr_p[2];
    wk.dc_dr_in2[i] = dsrc_dr_in2 - d_damp_dr_in2 - dampr_p[3];
    wk.dc_dvol_out[i] = dsrc_dvol_out - d_damp_dvol_out - dampr_p[4];
    wk.dc_dvol_00[i] = dsrc_dvol_00 - d_damp_dvol_00 - dampr_p[5];
    wk.dc_dvol_in[i] = dsrc_dvol_in - d_damp_dvol_in - dampr_p[6];
    wk.dc_dt_out[i] = dsrc_dt_out - d_damp_dt_out - dampr_p[7];
    wk.dc_dt_00[i] = dsrc_dt_00 - d_damp_dt_00 - dampr_p[8];
    wk.dc_dt_in[i] = dsrc_dt_in - d_damp_dt_in - dampr_p[9];
    wk.dc_der_out[i] = dsrc_der_out - d_damp_der_out - dampr_p[10];
    wk.dc_der_00[i] = dsrc_der_00 - d_damp_der_00 - dampr_p[11];
    wk.dc_der_in[i] = dsrc_der_in - d_damp_der_in - dampr_p[12];
    wk.dc_dw_00[i] = dsrc_dw_00 - d_damp_dw_00 - dampr_p[13];
    Ok(())
}
