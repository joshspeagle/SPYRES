// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-zone thermodynamic, geometric, superadiabatic, artificial-viscosity,
//! turbulent-pressure, eddy-viscosity, radiative-flux, and convective/turbulent
//! luminosity evaluation with analytical partials for the clean-slate nonlinear
//! `RSP` `HYD` solver (`star/private/rsp_step.f90:698-2582, 3690-3792`,
//! `#2407`).
//!
//! Uses in-place `rayon` shell evaluation via [`RspMicro::eval_shells_t_v_into`]
//! into [`RspWorkspace::micro_out`] (zero heap allocations per iteration).

mod flux;
mod turb;

pub use flux::{
    calc_lc, calc_lt, rsp_calc_xp, t_form_of_calc_fr, FrOut, LcOut, LtOut,
    XpOut,
};

use std::time::Instant;

use spyres_const::PI;

use crate::envelope::{vol_shell_qp, DerivedConsts, EnvelopeError};
use crate::micro::RspMicro;
use crate::params::RspParams;
use crate::state::{RspHydWork, RspState, RspWorkspace};
use turb::{calc_chi, calc_eq, calc_pturb, calc_source_sink, check_omega};

/// Evaluates all zone and face microphysics, pressures, eddy viscosity, and
/// turbulent source/sink partials for Smolec range `i_lo..=i_hi`
/// (`eval_vars` in `star/private/rsp_step.f90:698-741`).
///
/// # Errors
/// Returns [`EnvelopeError`] if `vol <= 0`, `IBOTOM` is out of range, or any
/// shell microphysics evaluation fails.
#[allow(clippy::too_many_arguments)]
pub fn eval_vars(
    state: &mut RspState,
    micro: &RspMicro,
    params: &RspParams,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    iter: usize,
    i_lo: usize,
    i_hi: usize,
) -> Result<(), EnvelopeError> {
    let nzn = ws.hyd.nzn;
    if i_lo == 0 || i_hi > nzn || i_lo > i_hi {
        return Err(EnvelopeError::InvalidInput(format!(
            "eval_vars range {i_lo}..={i_hi} outside 1..={nzn}"
        )));
    }
    // 1. Specific volumes (serial; stops immediately on vol <= 0).
    let t_vol = ws.timings.is_some().then(Instant::now);
    for i in i_lo..=i_hi {
        let k0 = nzn - i;
        let t1 = dc.p43 / state.dm[k0];
        if i == 1 {
            state.vol[k0] = t1
                * (spyres_math::pow3(state.r[k0])
                    - spyres_math::pow3(state.r_center));
            ws.hyd.dvol_dr_in[i] = 0.0;
        } else {
            state.vol[k0] = vol_shell_qp(t1, state.r[k0], state.r[k0 + 1]);
            ws.hyd.dvol_dr_in[i] =
                -3.0 * t1 * spyres_math::pow2(state.r[k0 + 1]);
        }
        let vol = state.vol[k0];
        if vol <= 0.0 || !vol.is_finite() {
            return Err(EnvelopeError::InvalidInput(format!(
                "eval_vars: bad Vol={vol} at k={}",
                k0 + 1
            )));
        }
        ws.hyd.dvol_dr_00[i] = 3.0 * t1 * spyres_math::pow2(state.r[k0]);
        let idx = i - i_lo;
        ws.t_buf[idx] = state.t[k0];
        ws.vol_buf[idx] = vol;
    }
    if let (Some(tm), Some(t0)) = (ws.timings.as_mut(), t_vol) {
        tm.eval_vars_vol_ns = tm.eval_vars_vol_ns.saturating_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
    }

    // 2. Parallel in-place EOS + opacity evaluation (zero allocations).
    let t_micro = ws.timings.is_some().then(Instant::now);
    let count = i_hi - i_lo + 1;
    micro.eval_shells_t_v_into(
        &ws.t_buf[..count],
        &ws.vol_buf[..count],
        &mut ws.micro_out[..count],
    )?;

    // 3. Scatter microphysics outputs + chain partials + radiation pressure.
    scatter_micro_outputs(state, ws, i_lo, i_hi);
    if let (Some(tm), Some(t0)) = (ws.timings.as_mut(), t_micro) {
        tm.eval_vars_micro_ns = tm.eval_vars_micro_ns.saturating_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
    }

    // 4. Face & viscosity passes (strict neighbor ordering).
    let t_turb = ws.timings.is_some().then(Instant::now);
    for i in i_lo..=i_hi {
        calc_hp_face(state, dc, &mut ws.hyd, i);
        calc_y_face(state, dc, &mut ws.hyd, i);
        calc_pii_face(state, dc, &mut ws.hyd, i);
        calc_pvsc(state, dc, &mut ws.hyd, i);
    }
    if iter == 1 && params.do_check_omega {
        for i in i_lo..=i_hi {
            check_omega(state, dc, &mut ws.hyd, i)?;
        }
    }
    for i in i_lo..=i_hi {
        calc_pturb(state, dc, &mut ws.hyd, i);
        calc_chi(state, dc, &mut ws.hyd, i)?;
        calc_eq(state, dc, &mut ws.hyd, i)?;
        calc_source_sink(state, dc, &mut ws.hyd, i)?;
    }
    zero_boundaries(state, dc, ws);
    if let (Some(tm), Some(t0)) = (ws.timings.as_mut(), t_turb) {
        tm.eval_vars_turb_ns = tm.eval_vars_turb_ns.saturating_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
    }
    Ok(())
}

fn scatter_micro_outputs(
    state: &mut RspState,
    ws: &mut RspWorkspace,
    i_lo: usize,
    i_hi: usize,
) {
    let nzn = ws.hyd.nzn;
    for i in i_lo..=i_hi {
        let k0 = nzn - i;
        let out = ws.micro_out[i - i_lo];
        state.rho[k0] = 1.0 / state.vol[k0];
        state.pgas[k0] = out.pgas;
        state.egas[k0] = out.egas;
        state.csound[k0] = out.csnd;
        state.cp[k0] = out.cp;
        state.qq[k0] = out.q;
        state.opacity[k0] = out.op;

        let wk = &mut ws.hyd;
        wk.d_pg_dvol[i] = out.d_pg_dv;
        wk.d_pg_dt[i] = out.d_pg_dt;
        wk.d_egas_dvol[i] = out.d_egas_dv;
        wk.d_egas_dt[i] = out.d_egas_dt;
        wk.dcp_dvol[i] = out.cpv;
        wk.dcp_dt[i] = out.cpt;
        wk.dqq_dvol[i] = out.qv;
        wk.dqq_dt[i] = out.qt;
        wk.dk_dvol[i] = out.opv;
        wk.dk_dt[i] = out.opt;
        let (dr0, dri) = (wk.dvol_dr_00[i], wk.dvol_dr_in[i]);
        wk.d_pg_dr_00[i] = out.d_pg_dv * dr0;
        wk.d_pg_dr_in[i] = out.d_pg_dv * dri;
        wk.d_egas_dr_00[i] = out.d_egas_dv * dr0;
        wk.d_egas_dr_in[i] = out.d_egas_dv * dri;
        wk.dcp_dr_00[i] = out.cpv * dr0;
        wk.dcp_dr_in[i] = out.cpv * dri;
        wk.dqq_dr_00[i] = out.qv * dr0;
        wk.dqq_dr_in[i] = out.qv * dri;
        wk.dk_dr_00[i] = out.opv * dr0;
        wk.dk_dr_in[i] = out.opv * dri;

        let v = state.vol[k0];
        let f_edd = state.f_edd[k0];
        let prad = f_edd * state.erad[k0] / v;
        state.prad[k0] = prad;
        wk.d_pr_der[i] = f_edd / v;
        wk.d_pr_dvol[i] = -prad / v;
        wk.d_pr_dr_00[i] = wk.d_pr_dvol[i] * dr0;
        wk.d_pr_dr_in[i] = wk.d_pr_dvol[i] * dri;
    }
}

#[allow(clippy::similar_names)]
fn calc_hp_face(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) {
    let k0 = wk.nzn - i;
    let r_k = state.r[k0];
    let v_k = state.vol[k0];
    let p_k = state.pgas[k0] + state.prad[k0];
    if i < wk.nzn {
        let ko = k0 - 1;
        let v_o = state.vol[ko];
        let p_o = state.pgas[ko] + state.prad[ko];
        let pom = r_k * r_k / (2.0 * dc.g * state.m[k0]);
        let hp = pom * (p_k * v_k + p_o * v_o);
        state.hp_face[k0] = hp;
        wk.dhp_dvol_00[i] = pom
            * (v_k * (wk.d_pg_dvol[i] + wk.d_pr_dvol[i])
                + state.pgas[k0]
                + state.prad[k0]);
        wk.dhp_dvol_out[i] = pom
            * (v_o * (wk.d_pg_dvol[i + 1] + wk.d_pr_dvol[i + 1])
                + state.pgas[ko]
                + state.prad[ko]);
        wk.dhp_dr_in[i] = pom
            * (p_k * wk.dvol_dr_in[i]
                + (wk.d_pg_dr_in[i] + wk.d_pr_dr_in[i]) * v_k);
        wk.dhp_dr_00[i] = 2.0 * hp / r_k
            + pom
                * (p_k * wk.dvol_dr_00[i]
                    + (wk.d_pg_dr_00[i] + wk.d_pr_dr_00[i]) * v_k
                    + p_o * wk.dvol_dr_in[i + 1]
                    + (wk.d_pg_dr_in[i + 1] + wk.d_pr_dr_in[i + 1]) * v_o);
        wk.dhp_dr_out[i] = pom
            * (p_o * wk.dvol_dr_00[i + 1]
                + (wk.d_pg_dr_00[i + 1] + wk.d_pr_dr_00[i + 1]) * v_o);
        wk.dhp_dt_00[i] = pom * v_k * wk.d_pg_dt[i];
        wk.dhp_dt_out[i] = pom * v_o * wk.d_pg_dt[i + 1];
        wk.dhp_der_00[i] = pom * v_k * wk.d_pr_der[i];
        wk.dhp_der_out[i] = pom * v_o * wk.d_pr_der[i + 1];
    } else {
        let pom = r_k * r_k / (dc.g * state.m[k0]);
        let hp = pom * p_k * v_k;
        state.hp_face[k0] = hp;
        wk.dhp_dvol_00[i] = pom
            * (v_k * (wk.d_pg_dvol[i] + wk.d_pr_dvol[i])
                + state.pgas[k0]
                + state.prad[k0]);
        wk.dhp_dvol_out[i] = 0.0;
        wk.dhp_dr_in[i] = pom
            * (p_k * wk.dvol_dr_in[i]
                + (wk.d_pg_dr_in[i] + wk.d_pr_dr_in[i]) * v_k);
        wk.dhp_dr_00[i] = 2.0 * hp / r_k
            + pom
                * (p_k * wk.dvol_dr_00[i]
                    + (wk.d_pg_dr_00[i] + wk.d_pr_dr_00[i]) * v_k);
        wk.dhp_dr_out[i] = 0.0;
        wk.dhp_dt_00[i] = pom * v_k * wk.d_pg_dt[i];
        wk.dhp_dt_out[i] = 0.0;
        wk.dhp_der_00[i] = pom * v_k * wk.d_pr_der[i];
        wk.dhp_der_out[i] = 0.0;
    }
}

#[allow(clippy::similar_names)]
fn calc_y_face(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) {
    let k0 = wk.nzn - i;
    if i < wk.nzn && dc.alfa != 0.0 {
        let ko = k0 - 1;
        let (qq_k, cp_k) = (state.qq[k0], state.cp[k0]);
        let (qq_o, cp_o) = (state.qq[ko], state.cp[ko]);
        let p_k = state.pgas[k0] + state.prad[k0];
        let p_o = state.pgas[ko] + state.prad[ko];
        let pom = f64::midpoint(qq_k / cp_k, qq_o / cp_o);
        let pom2 = 0.5 * (p_o - p_k);
        let y1 = pom * (p_o - p_k)
            - (spyres_math::log(state.t[ko]) - spyres_math::log(state.t[k0]));

        let d_y1_dvol_00 = -pom * (wk.d_pg_dvol[i] + wk.d_pr_dvol[i])
            + pom2 * (wk.dqq_dvol[i] - qq_k * wk.dcp_dvol[i] / cp_k) / cp_k;
        let d_y1_dvol_out = pom * (wk.d_pg_dvol[i + 1] + wk.d_pr_dvol[i + 1])
            + pom2 * (wk.dqq_dvol[i + 1] - qq_o * wk.dcp_dvol[i + 1] / cp_o)
                / cp_o;
        let d_y1_dr_00 = pom2
            * ((wk.dqq_dr_00[i] - qq_k / cp_k * wk.dcp_dr_00[i]) / cp_k
                + (wk.dqq_dr_in[i + 1] - qq_o / cp_o * wk.dcp_dr_in[i + 1])
                    / cp_o)
            + pom
                * (wk.d_pg_dr_in[i + 1] - wk.d_pg_dr_00[i]
                    + wk.d_pr_dr_in[i + 1]
                    - wk.d_pr_dr_00[i]);
        let d_y1_dr_in =
            pom2 * (wk.dqq_dr_in[i] - qq_k / cp_k * wk.dcp_dr_in[i]) / cp_k
                + pom * (-wk.d_pg_dr_in[i] - wk.d_pr_dr_in[i]);
        let d_y1_dr_out = pom2
            * (wk.dqq_dr_00[i + 1] - qq_o / cp_o * wk.dcp_dr_00[i + 1])
            / cp_o
            + pom * (wk.d_pg_dr_00[i + 1] + wk.d_pr_dr_00[i + 1]);
        let d_y1_dt_00 = pom2 * (wk.dqq_dt[i] - qq_k / cp_k * wk.dcp_dt[i])
            / cp_k
            - pom * wk.d_pg_dt[i]
            + 1.0 / state.t[k0];
        let d_y1_dt_out =
            pom2 * (wk.dqq_dt[i + 1] - qq_o / cp_o * wk.dcp_dt[i + 1]) / cp_o
                + pom * wk.d_pg_dt[i + 1]
                - 1.0 / state.t[ko];
        let d_y1_der_00 = -pom * wk.d_pr_der[i];
        let d_y1_der_out = pom * wk.d_pr_der[i + 1];

        let v_sum = state.vol[k0] + state.vol[ko];
        let hp = state.hp_face[k0];
        let r_k = state.r[k0];
        let pom_v = 2.0 / v_sum;
        let pom2_v = 8.0 * PI * spyres_math::pow2(r_k) / state.dm_bar[k0] * hp;
        let y2 =
            4.0 * PI * spyres_math::pow2(r_k) * hp * pom_v / state.dm_bar[k0];
        let v_sum2 = v_sum * v_sum;

        let d_y2_dvol_00 = y2 / hp * wk.dhp_dvol_00[i] - pom2_v / v_sum2;
        let d_y2_dvol_out = y2 / hp * wk.dhp_dvol_out[i] - pom2_v / v_sum2;
        let d_y2_dr_00 = 2.0 * y2 / r_k + y2 / hp * wk.dhp_dr_00[i]
            - pom2_v / v_sum2 * (wk.dvol_dr_00[i] + wk.dvol_dr_in[i + 1]);
        let d_y2_dr_in =
            -pom2_v / v_sum2 * wk.dvol_dr_in[i] + y2 / hp * wk.dhp_dr_in[i];
        let d_y2_dr_out = -pom2_v / v_sum2 * wk.dvol_dr_00[i + 1]
            + y2 / hp * wk.dhp_dr_out[i];
        let d_y2_dt_00 = y2 / hp * wk.dhp_dt_00[i];
        let d_y2_dt_out = y2 / hp * wk.dhp_dt_out[i];
        let d_y2_der_00 = y2 / hp * wk.dhp_der_00[i];
        let d_y2_der_out = y2 / hp * wk.dhp_der_out[i];

        state.y_face[k0] = y1 * y2;
        wk.dy_dr_00[i] = y1 * d_y2_dr_00 + y2 * d_y1_dr_00;
        wk.dy_dr_in[i] = y1 * d_y2_dr_in + y2 * d_y1_dr_in;
        wk.dy_dr_out[i] = y1 * d_y2_dr_out + y2 * d_y1_dr_out;
        wk.dy_dvol_00[i] = y1 * d_y2_dvol_00 + y2 * d_y1_dvol_00;
        wk.dy_dvol_out[i] = y1 * d_y2_dvol_out + y2 * d_y1_dvol_out;
        wk.dy_dt_00[i] = y1 * d_y2_dt_00 + y2 * d_y1_dt_00;
        wk.dy_dt_out[i] = y1 * d_y2_dt_out + y2 * d_y1_dt_out;
        wk.dy_der_00[i] = y1 * d_y2_der_00 + y2 * d_y1_der_00;
        wk.dy_der_out[i] = y1 * d_y2_der_out + y2 * d_y1_der_out;
    } else {
        state.y_face[k0] = 0.0;
        wk.dy_dr_00[i] = 0.0;
        wk.dy_dr_in[i] = 0.0;
        wk.dy_dr_out[i] = 0.0;
        wk.dy_dvol_00[i] = 0.0;
        wk.dy_dvol_out[i] = 0.0;
        wk.dy_dt_00[i] = 0.0;
        wk.dy_dt_out[i] = 0.0;
        wk.dy_der_00[i] = 0.0;
        wk.dy_der_out[i] = 0.0;
    }
}

fn calc_pii_face(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) {
    let k0 = wk.nzn - i;
    if i == wk.nzn || i == 1 || dc.alfa == 0.0 {
        state.pii_face[k0] = 0.0;
        wk.dpii_dr_00[i] = 0.0;
        wk.dpii_dr_in[i] = 0.0;
        wk.dpii_dr_out[i] = 0.0;
        wk.dpii_dvol_00[i] = 0.0;
        wk.dpii_dvol_out[i] = 0.0;
        wk.dpii_dt_00[i] = 0.0;
        wk.dpii_dt_out[i] = 0.0;
        wk.dpii_der_00[i] = 0.0;
        wk.dpii_der_out[i] = 0.0;
    } else {
        let pom = dc.alfas * dc.alfa;
        let pom2 = f64::midpoint(state.cp[k0], state.cp[k0 - 1]);
        let yf = state.y_face[k0];
        state.pii_face[k0] = pom * pom2 * yf;
        wk.dpii_dvol_00[i] =
            pom * (pom2 * wk.dy_dvol_00[i] + yf * 0.5 * wk.dcp_dvol[i]);
        wk.dpii_dvol_out[i] =
            pom * (pom2 * wk.dy_dvol_out[i] + yf * 0.5 * wk.dcp_dvol[i + 1]);
        wk.dpii_dr_in[i] =
            pom * (pom2 * wk.dy_dr_in[i] + yf * 0.5 * wk.dcp_dr_in[i]);
        wk.dpii_dr_00[i] = pom
            * (pom2 * wk.dy_dr_00[i]
                + yf * 0.5 * (wk.dcp_dr_00[i] + wk.dcp_dr_in[i + 1]));
        wk.dpii_dr_out[i] =
            pom * (pom2 * wk.dy_dr_out[i] + yf * 0.5 * wk.dcp_dr_00[i + 1]);
        wk.dpii_dt_00[i] =
            pom * (pom2 * wk.dy_dt_00[i] + yf * 0.5 * wk.dcp_dt[i]);
        wk.dpii_dt_out[i] =
            pom * (pom2 * wk.dy_dt_out[i] + yf * 0.5 * wk.dcp_dt[i + 1]);
        wk.dpii_der_00[i] = pom * pom2 * wk.dy_der_00[i];
        wk.dpii_der_out[i] = pom * pom2 * wk.dy_der_out[i];
    }
}

fn calc_pvsc(
    state: &mut RspState,
    dc: &DerivedConsts,
    wk: &mut RspHydWork,
    i: usize,
) {
    let k0 = wk.nzn - i;
    if dc.cq == 0.0 {
        state.pvsc[k0] = 0.0;
        wk.d_pvsc_dvol[i] = 0.0;
        wk.d_pvsc_dt[i] = 0.0;
        wk.d_pvsc_der[i] = 0.0;
        wk.d_pvsc_dr_in[i] = 0.0;
        wk.d_pvsc_dr_00[i] = 0.0;
        return;
    }
    let dv0 = if i > 1 {
        state.v[k0 + 1] - state.v[k0]
    } else {
        state.v_center - state.v[wk.nzn - 1]
    };
    let p = state.pgas[k0] + state.prad[k0];
    let v = state.vol[k0];
    let sqrt_pv = (p * v).sqrt();
    if dv0 <= dc.zsh * sqrt_pv {
        state.pvsc[k0] = 0.0;
        wk.d_pvsc_dvol[i] = 0.0;
        wk.d_pvsc_dt[i] = 0.0;
        wk.d_pvsc_der[i] = 0.0;
        wk.d_pvsc_dr_in[i] = 0.0;
        wk.d_pvsc_dr_00[i] = 0.0;
        return;
    }
    let dp_dt = wk.d_pg_dt[i];
    let dp_dvol = wk.d_pg_dvol[i] + wk.d_pr_dvol[i];
    let dp_der = wk.d_pr_der[i];
    let dp_dr_in = wk.d_pg_dr_in[i] + wk.d_pr_dr_in[i];
    let dp_dr_00 = wk.d_pg_dr_00[i] + wk.d_pr_dr_00[i];

    let d_sqrt_pv_dt = 0.5 * (dp_dt * v) / sqrt_pv;
    let d_sqrt_pv_dvol = f64::midpoint(p, dp_dvol * v) / sqrt_pv;
    let d_sqrt_pv_der = 0.5 * (dp_der * v) / sqrt_pv;
    let d_sqrt_pv_dr_in =
        f64::midpoint(dp_dr_in * v, p * wk.dvol_dr_in[i]) / sqrt_pv;
    let d_sqrt_pv_dr_00 =
        f64::midpoint(dp_dr_00 * v, p * wk.dvol_dr_00[i]) / sqrt_pv;

    let dv = dv0 - dc.zsh * sqrt_pv;
    let d_dv_dt = -dc.zsh * d_sqrt_pv_dt;
    let d_dv_dvol = -dc.zsh * d_sqrt_pv_dvol;
    let d_dv_der = -dc.zsh * d_sqrt_pv_der;
    let d_dv_dr_in = 2.0 / state.dt - dc.zsh * d_sqrt_pv_dr_in;
    let d_dv_dr_00 = -2.0 / state.dt - dc.zsh * d_sqrt_pv_dr_00;

    let pvsc = dc.cq / v * spyres_math::pow2(dv);
    state.pvsc[k0] = pvsc;
    wk.d_pvsc_dvol[i] = -pvsc / v + 2.0 * d_dv_dvol * dc.cq / v * dv;
    wk.d_pvsc_dt[i] = dc.cq / v * 2.0 * dv * d_dv_dt;
    wk.d_pvsc_der[i] = dc.cq / v * 2.0 * dv * d_dv_der;
    wk.d_pvsc_dr_in[i] = dc.cq / v * 2.0 * dv * d_dv_dr_in
        - dc.cq * spyres_math::pow2(dv) * wk.dvol_dr_in[i] / (v * v);
    wk.d_pvsc_dr_00[i] = dc.cq / v * 2.0 * dv * d_dv_dr_00
        - dc.cq * spyres_math::pow2(dv) * wk.dvol_dr_00[i] / (v * v);
}

/// Zeros turbulent dissipation and pressure fields on radiative inner
/// (`1..=ibotom`) and outermost (`nzn`) zones (`zero_boundaries` in
/// `star/private/rsp_step.f90:2063-2134`).
pub fn zero_boundaries(
    state: &mut RspState,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
) {
    let nzn = ws.hyd.nzn;
    if nzn == 0 || dc.ibotom > nzn {
        return;
    }
    let clear_i = |s: &mut RspState, wk: &mut RspHydWork, i: usize| {
        let k0 = nzn - i;
        s.eq[k0] = 0.0;
        wk.deq_dr_in2[i] = 0.0;
        wk.deq_dr_in[i] = 0.0;
        wk.deq_dr_00[i] = 0.0;
        wk.deq_dr_out[i] = 0.0;
        wk.deq_dt_in[i] = 0.0;
        wk.deq_dt_00[i] = 0.0;
        wk.deq_dt_out[i] = 0.0;
        wk.deq_dw_00[i] = 0.0;
        s.chi[k0] = 0.0;
        wk.dchi_dr_in2[i] = 0.0;
        wk.dchi_dr_in[i] = 0.0;
        wk.dchi_dr_00[i] = 0.0;
        wk.dchi_dr_out[i] = 0.0;
        wk.dchi_dt_in[i] = 0.0;
        wk.dchi_dt_00[i] = 0.0;
        wk.dchi_dt_out[i] = 0.0;
        wk.dchi_dw_00[i] = 0.0;
        s.coupl[k0] = 0.0;
        wk.dc_dr_00[i] = 0.0;
        wk.dc_dr_out[i] = 0.0;
        wk.dc_dr_in[i] = 0.0;
        wk.dc_dr_in2[i] = 0.0;
        wk.dc_dt_in[i] = 0.0;
        wk.dc_dt_00[i] = 0.0;
        wk.dc_dt_out[i] = 0.0;
        wk.dc_dw_00[i] = 0.0;
        s.ptrb[k0] = 0.0;
        wk.dptrb_dr_00[i] = 0.0;
        wk.dptrb_dr_in[i] = 0.0;
        wk.dptrb_dw_00[i] = 0.0;
    };
    for i in 1..=dc.ibotom {
        clear_i(state, &mut ws.hyd, i);
    }
    clear_i(state, &mut ws.hyd, nzn);
}
