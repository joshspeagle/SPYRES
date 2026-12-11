// SPDX-License-Identifier: GPL-3.0-or-later
//! Kuhfuss (1986) eddy-viscosity stress (`Chi`), shear dissipation (`Eq`), and
//! buoyancy/dissipation turbulent coupling (`SOURCE`, `DAMP`, `DAMPR`, `COUPL`)
//! with analytical partials (`star/private/rsp_step.f90:1613-2060`).

use spyres_const::PI;

use crate::controls::StarError;
use crate::rsp::def::RspDerivedConsts;
use crate::rsp::hyd_work::RspHydWork;
use crate::state::model::StarModel;

/// Explicit error for the `IBOTOM == 0` read past the end of the cell and
/// face arrays at `I = 1` (`k = NZN`), which upstream leaves undefined
/// (`#169`): `routine` reads `(k+1)` and `(i-1)` entries at
/// `star/private/rsp_step.f90:<lines>`.
pub(crate) fn ibotom_zero_oob_error(routine: &str, lines: &str) -> StarError {
    StarError::InvalidInput(format!(
        "{routine} with IBOTOM == 0 reads cell NZN+1 and face 0 past the end \
         of the arrays at I = 1 (star/private/rsp_step.f90:{lines}); upstream \
         behaviour is undefined (#169)"
    ))
}

/// Evaluates Kuhfuss (1986) eddy viscosity `Chi(k)` and partials
/// (`calc_Chi` in `star/private/rsp_step.f90:1613-1737`).
///
/// The `ALFA == 0 .or. I <= IBOTOM .or. I >= NZN` branch leaves the
/// `dChi_dVol_*` partials untouched, as upstream does (`:1622-1638`).
///
/// # Errors
///
/// Returns [`StarError::InvalidInput`] for `IBOTOM == 0` at `I = 1`, where
/// upstream reads past the end of its arrays (`#169`).
pub fn calc_chi(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) -> Result<(), StarError> {
    let k0 = wk.nzn - i;
    if dc.alfa == 0.0 || i <= dc.ibotom || i >= wk.nzn {
        model.aux.rsp.chi_rsp[k0] = 0.0;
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
    } else {
        if i == 1 {
            return Err(ibotom_zero_oob_error("calc_Chi", "1642-1702"));
        }
        let ki = k0 + 1;
        let pom = (16.0 / 3.0) * PI * dc.alfa * dc.alfam / model.dm[k0];
        let vol = model.aux.rsp.vol_rsp[k0];
        let pom1 = wk.w[k0] / (vol * vol);
        let r0_3 = spyres_math::pow3(model.r[k0]);
        let ri_3 = spyres_math::pow3(model.r[ki]);
        let pom2 = 0.5 * (r0_3 * r0_3 + ri_3 * ri_3);
        let pom4 =
            0.5 * (model.aux.rsp.hp_face[k0] + model.aux.rsp.hp_face[ki]);
        let pom3 = model.v[k0] / model.r[k0] - model.v[ki] / model.r[ki];
        let pomt3 = pom * pom1 * pom2 * pom4;
        let pomt1 = pom * pom2 * pom3 * pom4;
        let pomt2 = pom * pom1 * pom3 * pom4;
        let pomt4 = pom * pom1 * pom2 * pom3;

        let chi = pomt1 * pom1;
        model.aux.rsp.chi_rsp[k0] = chi;

        wk.dchi_dvol_out[i] = pomt4 * 0.5 * wk.dhp_dvol_out[i];
        wk.dchi_dvol_00[i] =
            pomt4 * 0.5 * (wk.dhp_dvol_00[i] + wk.dhp_dvol_out[i - 1])
                - 2.0 * chi / vol;
        wk.dchi_dvol_in[i] = pomt4 * 0.5 * wk.dhp_dvol_00[i - 1];
        wk.dchi_dt_out[i] = pomt4 * 0.5 * wk.dhp_dt_out[i];
        wk.dchi_dt_00[i] =
            pomt4 * 0.5 * (wk.dhp_dt_00[i] + wk.dhp_dt_out[i - 1]);
        wk.dchi_dt_in[i] = pomt4 * 0.5 * wk.dhp_dt_00[i - 1];
        wk.dchi_der_out[i] = pomt4 * 0.5 * wk.dhp_der_out[i];
        wk.dchi_der_00[i] =
            pomt4 * 0.5 * (wk.dhp_der_00[i] + wk.dhp_der_out[i - 1]);
        wk.dchi_der_in[i] = pomt4 * 0.5 * wk.dhp_der_00[i - 1];
        wk.dchi_dw_00[i] = pomt1 / (vol * vol);
        wk.dchi_dr_out[i] = pomt4 * 0.5 * wk.dhp_dr_out[i];
        let r0_2 = spyres_math::pow2(model.r[k0]);
        let ri_2 = spyres_math::pow2(model.r[ki]);
        wk.dchi_dr_00[i] = -2.0 * chi / vol * wk.dvol_dr_00[i]
            + pomt2 * 3.0 * ((model.r[k0] * r0_2) * r0_2)
            + pomt3
                * (2.0 / model.dt / model.r[k0]
                    - model.v[k0] / spyres_math::pow2(model.r[k0]))
            + pomt4 * 0.5 * (wk.dhp_dr_00[i] + wk.dhp_dr_out[i - 1]);
        wk.dchi_dr_in[i] = -2.0 * chi / vol * wk.dvol_dr_in[i]
            + pomt2 * 3.0 * ((model.r[ki] * ri_2) * ri_2)
            - pomt3
                * (2.0 / model.dt / model.r[ki]
                    - model.v[ki] / spyres_math::pow2(model.r[ki]))
            + pomt4 * 0.5 * (wk.dhp_dr_in[i] + wk.dhp_dr_00[i - 1]);
        wk.dchi_dr_in2[i] = pomt4 * 0.5 * wk.dhp_dr_in[i - 1];
    }
    Ok(())
}

/// Evaluates eddy-viscosity shear dissipation `Eq(k)` and partials
/// (`calc_Eq` in `star/private/rsp_step.f90:1740-1805`).
///
/// # Errors
///
/// Returns [`StarError::InvalidInput`] for `IBOTOM == 0` at `I = 1`, where
/// upstream reads past the end of its arrays (`#169`).
pub fn calc_eq(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) -> Result<(), StarError> {
    let k0 = wk.nzn - i;
    if dc.alfa == 0.0 || i <= dc.ibotom || i >= wk.nzn {
        model.aux.rsp.eq_rsp[k0] = 0.0;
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
    } else {
        if i == 1 {
            return Err(ibotom_zero_oob_error("calc_Eq", "1767-1797"));
        }
        let ki = k0 + 1;
        let rri = 0.5 * (model.r[k0] + model.aux.rsp.r_start_rsp[k0]);
        let rrm = 0.5 * (model.r[ki] + model.aux.rsp.r_start_rsp[ki]);
        let uui = 0.5 * (model.v[k0] + model.aux.rsp.v_start_rsp[k0]);
        let uum = 0.5 * (model.v[ki] + model.aux.rsp.v_start_rsp[ki]);

        let pom0 = dc.p4 / model.dm[k0] * (uui / rri - uum / rrm);
        let chi_tw = dc.thetau * model.aux.rsp.chi_rsp[k0]
            + dc.thetau1 * model.aux.rsp.chi_start[k0];
        let pom2 = dc.p4 / model.dm[k0] * chi_tw;
        model.aux.rsp.eq_rsp[k0] = pom0 * chi_tw;

        let pom = pom0 * dc.thetau;
        wk.deq_dvol_out[i] = pom * dc.thetau * wk.dchi_dvol_out[i];
        wk.deq_dvol_00[i] = pom * dc.thetau * wk.dchi_dvol_00[i];
        wk.deq_dvol_in[i] = pom * dc.thetau * wk.dchi_dvol_in[i];
        wk.deq_dr_out[i] = pom * wk.dchi_dr_out[i];
        wk.deq_dr_00[i] = pom * wk.dchi_dr_00[i]
            + pom2 * (1.0 / (rri * model.dt) - 0.5 * uui / (rri * rri));
        wk.deq_dr_in[i] = pom * wk.dchi_dr_in[i]
            - pom2 * (1.0 / (rrm * model.dt) - 0.5 * uum / (rrm * rrm));
        wk.deq_dr_in2[i] = pom * wk.dchi_dr_in2[i];
        wk.deq_dt_out[i] = pom * wk.dchi_dt_out[i];
        wk.deq_dt_00[i] = pom * wk.dchi_dt_00[i];
        wk.deq_dt_in[i] = pom * wk.dchi_dt_in[i];
        wk.deq_der_out[i] = pom * wk.dchi_der_out[i];
        wk.deq_der_00[i] = pom * wk.dchi_der_00[i];
        wk.deq_der_in[i] = pom * wk.dchi_der_in[i];
        wk.deq_dw_00[i] = pom * wk.dchi_dw_00[i];
    }
    Ok(())
}

/// Evaluates buoyancy `SOURCE`, Kuhfuss `DAMP`, radiative `DAMPR`, and net
/// `COUPL` plus analytical partials (`calc_source_sink` in `star/private/rsp_step.f90:1808-2060`).
///
/// The `ALFA == 0 .or. I <= IBOTOM .or. I >= NZN` branch sets only `SOURCE`,
/// `DAMP`, `DAMPR`, and `COUPL` and leaves the `dC_*` partials untouched, as
/// upstream does (`:1834-1838`); `zero_boundaries` clears part of them.
///
/// # Errors
///
/// Returns [`StarError::InvalidInput`] for `IBOTOM == 0` at `I = 1`, where
/// upstream reads past the end of its arrays (`#169`).
pub fn calc_source_sink(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) -> Result<(), StarError> {
    let k0 = wk.nzn - i;
    if dc.alfa == 0.0 || i <= dc.ibotom || i >= wk.nzn {
        model.aux.rsp.source_rsp[k0] = 0.0;
        model.aux.rsp.damp_rsp[k0] = 0.0;
        model.aux.rsp.dampr_rsp[k0] = 0.0;
        model.aux.rsp.coupl_rsp[k0] = 0.0;
        return Ok(());
    }
    if i == 1 {
        return Err(ibotom_zero_oob_error("calc_source_sink", "1841-2007"));
    }
    let ki = k0 + 1;
    let (hp0, hpi) = (model.aux.rsp.hp_face[k0], model.aux.rsp.hp_face[ki]);
    let (pii0, piii) = (model.aux.rsp.pii_rsp[k0], model.aux.rsp.pii_rsp[ki]);
    let (t_k, cp_k, op_k) = (model.t[k0], model.cp[k0], model.opacity[k0]);
    let (qq_k, vol_k) = (model.aux.rsp.qq_rsp[k0], model.aux.rsp.vol_rsp[k0]);
    let p_k = model.pgas[k0] + model.prad[k0];
    let w_k = wk.w[k0];

    let pom0 = 0.5 * (pii0 / hp0 + piii / hpi);
    let qq_div_cp = qq_k / cp_k;
    let pom2_s = t_k * p_k * qq_div_cp;
    model.aux.rsp.source_rsp[k0] = pom0 * pom2_s * w_k;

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
    let pom2_d = 0.5 * (hp0 + hpi);
    model.aux.rsp.damp_rsp[k0] = pom_d / pom2_d;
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

    let mut dampr_p = [0.0_f64; 14];
    if dc.gammar == 0.0 {
        model.aux.rsp.dampr_rsp[k0] = 0.0;
    } else {
        let pom_r =
            (dc.gammar * dc.gammar) / (dc.alfa * dc.alfa) * 4.0 * dc.sig;
        let pom2a = spyres_math::pow3(t_k) * spyres_math::pow2(vol_k);
        let pom2b = 1.0 / (cp_k * op_k);
        let pom2_r = pom2a * pom2b;
        let pom3_r = w_k * w_k;
        let pom4_r = 0.5 * (hp0 * hp0 + hpi * hpi);
        let dampr = pom_r * pom2_r * pom3_r / pom4_r;
        model.aux.rsp.dampr_rsp[k0] = dampr;
        let tem_r = -dampr / pom4_r;

        let d_pom2a_dvol = 2.0 * spyres_math::pow3(t_k) * vol_k;
        let d_pom2b_dvol =
            -pom2b * (wk.dcp_dvol[i] / cp_k + wk.dk_dvol[i] / op_k);
        let d_pom2_dvol = d_pom2a_dvol * pom2b + pom2a * d_pom2b_dvol;
        let d_pom4_dvol =
            hp0 * wk.dhp_dvol_00[i] + hpi * wk.dhp_dvol_out[i - 1];
        let tem_r2 = pom_r * pom3_r / pom4_r;

        dampr_p[0] = tem_r * hp0 * wk.dhp_dr_out[i];
        dampr_p[1] = tem_r
            * (hp0 * wk.dhp_dr_00[i] + hpi * wk.dhp_dr_out[i - 1])
            + tem_r2
                * spyres_math::pow3(t_k)
                * (2.0 * vol_k * wk.dvol_dr_00[i]
                    - vol_k
                        * vol_k
                        * ((1.0 / cp_k) * wk.dcp_dr_00[i]
                            + (1.0 / op_k) * wk.dk_dr_00[i]))
                / (cp_k * op_k);
        dampr_p[2] = tem_r
            * (hp0 * wk.dhp_dr_in[i] + hpi * wk.dhp_dr_00[i - 1])
            + tem_r2
                * spyres_math::pow3(t_k)
                * (2.0 * vol_k * wk.dvol_dr_in[i]
                    - vol_k
                        * vol_k
                        * (wk.dcp_dr_in[i] / cp_k + wk.dk_dr_in[i] / op_k))
                / (cp_k * op_k);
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
                        * ((1.0 / cp_k) * wk.dcp_dt[i]
                            + (1.0 / op_k) * wk.dk_dt[i]))
                / (cp_k * op_k);
        dampr_p[9] = tem_r * hpi * wk.dhp_dt_00[i - 1];
        dampr_p[10] = tem_r * hp0 * wk.dhp_der_out[i];
        dampr_p[11] =
            tem_r * (hp0 * wk.dhp_der_00[i] + hpi * wk.dhp_der_out[i - 1]);
        dampr_p[12] = tem_r * hpi * wk.dhp_der_00[i - 1];
        dampr_p[13] = pom_r * pom2_r / pom4_r * 2.0 * w_k;
    }

    model.aux.rsp.coupl_rsp[k0] = model.aux.rsp.source_rsp[k0]
        - model.aux.rsp.damp_rsp[k0]
        - model.aux.rsp.dampr_rsp[k0];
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
