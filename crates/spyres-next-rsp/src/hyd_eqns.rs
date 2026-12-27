// SPDX-License-Identifier: GPL-3.0-or-later
//! Nonlinear `RSP` `HYD` conservation equations, 21-diagonal column-major
//! banded Newton solver (`dgbtf2`/`dgbtrs`), and under-relaxed correction
//! updates (`star/private/rsp_step.f90:744-1083, 2585-3833`, `#2407`).

use std::time::Instant;

use spyres_const::{CRAD, PI};
use spyres_math::f_max_mesa;

use crate::envelope::{
    DerivedConsts, EnvelopeError, MesaRanmar, F_EDD_ISOTROPIC,
};
use crate::hyd_turb::{
    calc_lc, calc_lt, rsp_calc_xp, t_form_of_calc_fr, LtOut,
};
use crate::params::RspParams;
use crate::state::{
    HydBand, HydTimings, RspState, RspWorkspace, HD_DIAG, LD_ABB, LD_HD, NV,
};

const I_R_DR_IN2: usize = 1;
const I_R_DT_IN: usize = 2;
const I_R_DW_IN: usize = 3;
const I_R_DER_IN: usize = 4;
const I_R_DFR_IN: usize = 5;
const I_R_DR_IN: usize = I_R_DR_IN2 + NV;
const I_R_DR_00: usize = I_R_DR_IN + NV;
const I_R_DR_OUT: usize = I_R_DR_00 + NV;
const I_R_DR_OUT2: usize = I_R_DR_OUT + NV;
const I_R_DT_00: usize = I_R_DT_IN + NV;
const I_R_DT_OUT: usize = I_R_DT_00 + NV;
const I_R_DT_OUT2: usize = I_R_DT_OUT + NV;
const I_R_DW_00: usize = I_R_DW_IN + NV;
const I_R_DW_OUT: usize = I_R_DW_00 + NV;
const I_R_DW_OUT2: usize = I_R_DW_OUT + NV;
const I_R_DER_00: usize = I_R_DER_IN + NV;
const I_R_DER_OUT: usize = I_R_DER_00 + NV;
const I_R_DER_OUT2: usize = I_R_DER_OUT + NV;
const I_R_DFR_00: usize = I_R_DFR_IN + NV;

const I_FR_DFR_00: usize = 1 + 2 * NV;
const I_FR_DR_IN: usize = 2 + NV;
const I_FR_DR_00: usize = I_FR_DR_IN + NV;
const I_FR_DR_OUT: usize = I_FR_DR_00 + NV;
const I_FR_DT_00: usize = 3 + NV;
const I_FR_DT_OUT: usize = I_FR_DT_00 + NV;

const I_T_DR_IN2: usize = 5;
const I_T_DT_IN: usize = 1 + NV;
const I_T_DT_00: usize = I_T_DT_IN + NV;
const I_T_DT_OUT: usize = I_T_DT_00 + NV;
const I_T_DW_IN: usize = 2 + NV;
const I_T_DW_00: usize = I_T_DW_IN + NV;
const I_T_DW_OUT: usize = I_T_DW_00 + NV;
const I_T_DER_IN: usize = 3 + NV;
const I_T_DER_00: usize = I_T_DER_IN + NV;
const I_T_DER_OUT: usize = I_T_DER_00 + NV;
const I_T_DFR_IN: usize = 4 + NV;
const I_T_DFR_00: usize = I_T_DFR_IN + NV;
const I_T_DR_IN: usize = I_T_DR_IN2 + NV;
const I_T_DR_00: usize = I_T_DR_IN + NV;
const I_T_DR_OUT: usize = I_T_DR_00 + NV;

const I_W_DW_IN2: usize = 1;
const I_W_DR_IN2: usize = 4;
const I_W_DT_IN: usize = 5;
const I_W_DW_IN: usize = I_W_DW_IN2 + NV;
const I_W_DW_00: usize = I_W_DW_IN + NV;
const I_W_DW_OUT: usize = I_W_DW_00 + NV;
const I_W_DW_OUT2: usize = I_W_DW_OUT + NV;
const I_W_DER_IN: usize = 2 + NV;
const I_W_DER_00: usize = I_W_DER_IN + NV;
const I_W_DER_OUT: usize = I_W_DER_00 + NV;
const I_W_DR_IN: usize = I_W_DR_IN2 + NV;
const I_W_DR_00: usize = I_W_DR_IN + NV;
const I_W_DR_OUT: usize = I_W_DR_00 + NV;
const I_W_DT_00: usize = I_W_DT_IN + NV;
const I_W_DT_OUT: usize = I_W_DT_00 + NV;

const I_ER_DER_00: usize = 1 + 2 * NV;
const I_ER_DR_IN: usize = 3 + NV;
const I_ER_DR_00: usize = I_ER_DR_IN + NV;
const I_ER_DT_00: usize = 4 + NV;

/// Newton correction diagnostics returned by [`apply_corrections`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CorrStats {
    /// Under-relaxation factor `EZH` in `(0, 1]`.
    pub ezh: f64,
    /// Signed relative temperature correction at worst cell.
    pub xxt: f64,
    /// Signed relative turbulent-speed correction at worst cell.
    pub xxc: f64,
    /// Signed relative radiation-energy correction at worst cell.
    pub xxe: f64,
    /// Signed relative radiative-flux correction at worst cell.
    pub xxl: f64,
}

/// Evaluates all `5 * nz + 1` nonlinear `HYD` residuals and banded Jacobian
/// rows (`eval_eqns` in `star/private/rsp_step.f90:744-754, 2585-2697`).
pub fn eval_eqns(
    state: &mut RspState,
    params: &RspParams,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    p_surf: f64,
) {
    state.psurf = p_surf;
    let nzn = state.nz;
    for i in 1..=nzn {
        acceleration_eqn(state, params, dc, ws, i);
        fr_eqn(state, dc, ws, i);
        let lt_in = calc_lt(state, dc, ws, i - 1);
        let lt_00 = calc_lt(state, dc, ws, i);
        let k0 = nzn - i;
        let lt_00_start = if i == nzn { 0.0 } else { state.lt_start[k0] };
        let lt_in_start = if i == 1 { 0.0 } else { state.lt_start[k0 + 1] };
        total_energy_eqn(
            state,
            params,
            dc,
            ws,
            i,
            &lt_00,
            lt_00_start,
            &lt_in,
            lt_in_start,
        );
        turbulent_energy_eqn(
            state,
            params,
            dc,
            ws,
            i,
            &lt_00,
            lt_00_start,
            &lt_in,
            lt_in_start,
        );
        t_form_of_erad_eqn(state, ws, i);
        if i == 1 {
            ws.band.hr[1] = 0.0;
            ws.band.hd[1] = [0.0; LD_HD + 1];
            ws.band.hd[1][I_R_DR_00] = 1.0;
        }
    }
}

/// Packs `band.hd` into column-major LAPACK band layout (`ab[col_0 * LD_ABB +
/// row_0]`, stride 1) and solves `HD * DX = HR` via partial-pivoting
/// `dgbtrf_col_fast`/`dgbtrs_col_fast` (`solve_for_corrections` in
/// `star/private/rsp_step.f90:785-942`).
///
/// # Errors
/// Returns [`EnvelopeError::ConvergenceFailure`] on zero or non-finite pivot.
pub fn solve_for_corrections(band: &mut HydBand) -> Result<(), EnvelopeError> {
    solve_for_corrections_timed(band, None)
}

/// [`solve_for_corrections`] with optional per-phase timing accumulation.
///
/// # Errors
/// Returns [`EnvelopeError::ConvergenceFailure`] on zero or non-finite pivot.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
pub fn solve_for_corrections_timed(
    band: &mut HydBand,
    mut timings: Option<&mut HydTimings>,
) -> Result<(), EnvelopeError> {
    let t_pack = timings.is_some().then(Instant::now);
    let n = band.n;
    band.ab.fill(0.0);
    for (r, hd_row) in band.hd.iter().enumerate().take(n + 1).skip(1) {
        for (j_hd, &val) in hd_row.iter().enumerate().take(LD_HD + 1).skip(1) {
            let col_1 = r as isize + j_hd as isize - HD_DIAG as isize;
            if col_1 >= 1 && col_1 <= n as isize {
                let row_0 = LD_ABB - j_hd;
                let col_0 = (col_1 - 1) as usize;
                band.ab[col_0 * LD_ABB + row_0] = val;
            }
        }
    }
    if let (Some(tm), Some(t0)) = (timings.as_deref_mut(), t_pack) {
        tm.pack_ab_ns = tm.pack_ab_ns.saturating_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
    }
    let t_factor = timings.is_some().then(Instant::now);
    dgbtrf_col_fast(n, &mut band.ab, &mut band.ipiv)?;
    if let (Some(tm), Some(t0)) = (timings.as_deref_mut(), t_factor) {
        tm.dgbtrf_ns = tm.dgbtrf_ns.saturating_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
    }
    let t_solve = timings.is_some().then(Instant::now);
    dgbtrs_col_fast(n, &band.ab, &band.ipiv, &mut band.hr[1..=n]);
    if let (Some(tm), Some(t0)) = (timings, t_solve) {
        tm.dgbtrs_ns = tm.dgbtrs_ns.saturating_add(
            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
        );
    }
    Ok(())
}

/// Column-major partial-pivoting LU factorization (`dgbtf2`) specialized to
/// `KL = KU = 2 * NV` (`LD_ABB = 31`).
fn dgbtrf_col_fast(
    n: usize,
    ab: &mut [f64],
    ipiv: &mut [usize],
) -> Result<(), EnvelopeError> {
    const KL: usize = 2 * NV;
    const KU: usize = 2 * NV;
    const KV: usize = KL + KU;

    let mut ju = 0_usize;
    for (j, piv_slot) in ipiv.iter_mut().enumerate().take(n) {
        let km = KL.min(n - 1 - j);
        let j_base = j * LD_ABB;
        let mut jp_rel = 0_usize;
        let mut max_abs = ab[j_base + KV].abs();
        for k in 1..=km {
            let v = ab[j_base + KV + k].abs();
            if v > max_abs {
                max_abs = v;
                jp_rel = k;
            }
        }
        *piv_slot = j + jp_rel;
        let piv = ab[j_base + KV + jp_rel];
        if piv == 0.0 || !piv.is_finite() {
            return Err(EnvelopeError::ConvergenceFailure(format!(
                "HYD dgbtrf_col_fast zero/non-finite pivot at col {j}"
            )));
        }
        ju = ju.max((j + KU + jp_rel).min(n - 1));
        if jp_rel != 0 {
            for c in j..=ju {
                let c_base = c * LD_ABB;
                let r_top = c_base + KV + j - c;
                ab.swap(r_top, r_top + jp_rel);
            }
        }
        if km > 0 {
            let inv_piv = 1.0 / ab[j_base + KV];
            for k in 1..=km {
                ab[j_base + KV + k] *= inv_piv;
            }
            for c in (j + 1)..=ju {
                let c_base = c * LD_ABB;
                let row_j = KV + j - c;
                let u = ab[c_base + row_j];
                if u != 0.0 {
                    for k in 1..=km {
                        ab[c_base + row_j + k] -= ab[j_base + KV + k] * u;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Column-major forward/back substitution (`dgbtrs`, no transpose) paired with
/// [`dgbtrf_col_fast`].
fn dgbtrs_col_fast(n: usize, ab: &[f64], ipiv: &[usize], b: &mut [f64]) {
    const KL: usize = 2 * NV;
    const KV: usize = 2 * KL;

    for (j, &l) in ipiv.iter().enumerate().take(n) {
        if l != j {
            b.swap(l, j);
        }
        let bj = b[j];
        if bj != 0.0 {
            let km = KL.min(n - 1 - j);
            let j_base = j * LD_ABB;
            for k in 1..=km {
                b[j + k] -= ab[j_base + KV + k] * bj;
            }
        }
    }
    for j in (0..n).rev() {
        let j_base = j * LD_ABB;
        let xj = b[j] / ab[j_base + KV];
        b[j] = xj;
        let k_max = KV.min(j);
        for k in 1..=k_max {
            b[j - k] -= ab[j_base + KV - k] * xj;
        }
    }
}

/// Applies the under-relaxed Newton step `DX` from `ws.band.hr` to `state` and
/// `ws.hyd.w`, returning convergence diagnostics (`apply_corrections` in
/// `star/private/rsp_step.f90:945-1083`).
///
/// # Errors
/// Propagates any RNG index error if a turbulent speed update clamps below 0.
#[allow(clippy::similar_names)]
pub fn apply_corrections(
    state: &mut RspState,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    rng: &mut MesaRanmar,
    dxh: f64,
) -> Result<CorrStats, EnvelopeError> {
    let nzn = state.nz;
    let dx = &ws.band.hr;
    let mut ezh = 1.0_f64;
    for i in 1..=nzn {
        let k0 = nzn - i;
        let (it, iw, ie, _il, ir) = HydBand::row_indices(i);
        let xxc = if ws.hyd.w[k0] > 1.0e2 * dc.efl0 {
            (dx[iw] / ws.hyd.w[k0]).abs() / dxh
        } else {
            0.0
        };
        let xxr = if i == 1 {
            (-dx[ir] / (state.r[k0] - state.r_center)) / dxh
        } else {
            ((dx[ir - NV] - dx[ir]) / (state.r[k0] - state.r[k0 + 1])) / dxh
        };
        let xxe = (dx[ie] / state.erad[k0]).abs() / dxh;
        let xxt = (dx[it] / state.t[k0]).abs() / dxh;
        ezh = 1.0
            / f_max_mesa(
                f_max_mesa(1.0 / ezh, xxe),
                f_max_mesa(f_max_mesa(xxt, xxc), xxr),
            );
    }

    let mut dxxt = 0.0_f64;
    let mut dxxc = 0.0_f64;
    let mut dxxe = 0.0_f64;
    let mut dxxl = 0.0_f64;
    let (mut xxt, mut xxc, mut xxe, mut xxl) = (0.0, 0.0, 0.0, 0.0);
    for i in 1..=nzn {
        let k0 = nzn - i;
        let (it, iw, ie, il, ir) = HydBand::row_indices(i);
        state.t[k0] += ezh * dx[it];
        state.erad[k0] += ezh * dx[ie];
        if i > dc.ibotom && i < nzn {
            if ws.hyd.w[k0] + ezh * dx[iw] <= 0.0 {
                ws.hyd.w[k0] = dc.efl0 * rng.next_f64()? * 1.0e-6;
            } else {
                ws.hyd.w[k0] += ezh * dx[iw];
            }
            state.et[k0] = ws.hyd.w[k0] * ws.hyd.w[k0];
        }
        state.v[k0] = state.v[k0] - (state.v[k0] + state.v_start[k0])
            + 2.0 / state.dt
                * (ezh * dx[ir] + (state.r[k0] - state.r_start[k0]));
        state.r[k0] += ezh * dx[ir];
        state.fr[k0] += ezh * dx[il];

        let dxkt = dxxt;
        let dxkc = dxxc;
        let dxke = dxxe;
        let dxkl = dxxl;
        dxxt = f_max_mesa((dx[it] / state.t[k0]).abs(), dxxt);
        dxxe = f_max_mesa((dx[ie] / state.erad[k0]).abs(), dxxe);
        dxxl = f_max_mesa((dx[il] / state.fr[k0]).abs(), dxxl);
        if ws.hyd.w[k0] > 1.0e-2 * dc.efl0 {
            dxxc = f_max_mesa((dx[iw] / ws.hyd.w[k0]).abs(), dxxc);
        }
        if dxxc > dxkc {
            xxc = dx[iw] / f_max_mesa(ws.hyd.w[k0], 1.0e-99);
        }
        if dxxt > dxkt {
            xxt = dx[it] / state.t[k0];
        }
        if dxxe > dxke {
            xxe = dx[ie] / state.erad[k0];
        }
        if dxxl > dxkl {
            xxl = dx[il] / state.fr[k0];
        }
    }
    Ok(CorrStats {
        ezh,
        xxt,
        xxc,
        xxe,
        xxl,
    })
}

#[allow(clippy::similar_names, clippy::too_many_lines)]
fn acceleration_eqn(
    state: &RspState,
    params: &RspParams,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    i: usize,
) {
    let nzn = state.nz;
    let k0 = nzn - i;
    let (_, _, _, _, ir) = HydBand::row_indices(i);
    let thetau = params.turb.thetau;
    let thetau1 = 1.0 - thetau;

    let dt = state.dt;
    let xp_out = rsp_calc_xp(state, dc, ws, i + 1);
    let xp_00 = rsp_calc_xp(state, dc, ws, i);

    let r_k = state.r[k0];
    let r_st = state.r_start[k0];
    let area = dc.p43 * (r_k * r_k + r_k * r_st + r_st * r_st);
    let d_area_dr_00 = dc.p43 * (2.0 * r_k + r_st);
    let dm_bar = state.dm_bar[k0];
    let a_dm = area / dm_bar;
    let dv_dr = 2.0 / dt;
    let dxp_dm = (xp_out.xp - xp_00.xp) / dm_bar;
    let grav = -dc.g * state.m[k0] / (r_k * r_st);

    let r_00 = f64::midpoint(r_k, r_st);
    let uq1 = dc.p4 / (dm_bar * r_00);
    let d_uq1_dr_00 = -uq1 * 0.5 / r_00;

    let wk = &ws.hyd;
    let chi_00 = thetau * state.chi[k0] + thetau1 * state.chi_start[k0];
    let d_chi_00_dt_in = thetau * wk.dchi_dt_in[i];
    let d_chi_00_dt_00 = thetau * wk.dchi_dt_00[i];
    let d_chi_00_dt_out = thetau * wk.dchi_dt_out[i];
    let d_chi_00_der_in = thetau * wk.dchi_der_in[i];
    let d_chi_00_der_00 = thetau * wk.dchi_der_00[i];
    let d_chi_00_der_out = thetau * wk.dchi_der_out[i];
    let d_chi_00_dw_00 = thetau * wk.dchi_dw_00[i];
    let d_chi_00_dr_in2 = thetau * wk.dchi_dr_in2[i];
    let d_chi_00_dr_in = thetau * wk.dchi_dr_in[i];
    let d_chi_00_dr_00 = thetau * wk.dchi_dr_00[i];
    let d_chi_00_dr_out = thetau * wk.dchi_dr_out[i];

    let (
        chi_out,
        d_chi_out_dt_00,
        d_chi_out_dt_out,
        d_chi_out_dt_out2,
        d_chi_out_der_00,
        d_chi_out_der_out,
        d_chi_out_der_out2,
        d_chi_out_dw_out,
        d_chi_out_dr_in,
        d_chi_out_dr_00,
        d_chi_out_dr_out,
        d_chi_out_dr_out2,
    ) = if i == nzn {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let ko = k0 - 1;
        (
            thetau * state.chi[ko] + thetau1 * state.chi_start[ko],
            thetau * wk.dchi_dt_in[i + 1],
            thetau * wk.dchi_dt_00[i + 1],
            thetau * wk.dchi_dt_out[i + 1],
            thetau * wk.dchi_der_in[i + 1],
            thetau * wk.dchi_der_00[i + 1],
            thetau * wk.dchi_der_out[i + 1],
            thetau * wk.dchi_dw_00[i + 1],
            thetau * wk.dchi_dr_in2[i + 1],
            thetau * wk.dchi_dr_in[i + 1],
            thetau * wk.dchi_dr_00[i + 1],
            thetau * wk.dchi_dr_out[i + 1],
        )
    };

    let uq = uq1 * (chi_out - chi_00);
    let d_uq_dt_in = -uq1 * d_chi_00_dt_in;
    let d_uq_dt_00 = uq1 * (d_chi_out_dt_00 - d_chi_00_dt_00);
    let d_uq_dt_out = uq1 * (d_chi_out_dt_out - d_chi_00_dt_out);
    let d_uq_dt_out2 = uq1 * d_chi_out_dt_out2;
    let d_uq_der_in = -uq1 * d_chi_00_der_in;
    let d_uq_der_00 = uq1 * (d_chi_out_der_00 - d_chi_00_der_00);
    let d_uq_der_out = uq1 * (d_chi_out_der_out - d_chi_00_der_out);
    let d_uq_der_out2 = uq1 * d_chi_out_der_out2;
    let d_uq_dw_00 = -uq1 * d_chi_00_dw_00;
    let d_uq_dw_out = uq1 * d_chi_out_dw_out;
    let d_uq_dr_in2 = -uq1 * d_chi_00_dr_in2;
    let d_uq_dr_in = uq1 * (d_chi_out_dr_in - d_chi_00_dr_in);
    let d_uq_dr_00 = uq1 * (d_chi_out_dr_00 - d_chi_00_dr_00)
        + d_uq1_dr_00 * (chi_out - chi_00);
    let d_uq_dr_out = uq1 * (d_chi_out_dr_out - d_chi_00_dr_out);
    let d_uq_dr_out2 = uq1 * d_chi_out_dr_out2;

    let residual =
        (state.v[k0] - state.v_start[k0]) / dt + area * dxp_dm - grav - uq;
    ws.band.hr[ir] = -residual;

    let h = &mut ws.band.hd[ir];
    *h = [0.0; LD_HD + 1];
    h[I_R_DFR_00] = -0.0;
    h[I_R_DT_IN] = -d_uq_dt_in;
    h[I_R_DT_00] = a_dm * (-xp_00.d_xp_dt_00) - d_uq_dt_00;
    h[I_R_DT_OUT] = a_dm * xp_out.d_xp_dt_00 - d_uq_dt_out;
    h[I_R_DT_OUT2] = -d_uq_dt_out2;
    h[I_R_DR_IN2] = -d_uq_dr_in2;
    h[I_R_DR_IN] = a_dm * (-xp_00.d_xp_dr_in) - d_uq_dr_in;
    h[I_R_DR_00] = dv_dr / dt
        + d_area_dr_00 * dxp_dm
        + a_dm * (xp_out.d_xp_dr_in - xp_00.d_xp_dr_00)
        + grav / r_k
        - d_uq_dr_00
        + 0.5 * uq1 / r_00 * (chi_out - chi_00);
    h[I_R_DR_OUT] = a_dm * xp_out.d_xp_dr_00 - d_uq_dr_out;
    h[I_R_DR_OUT2] = -d_uq_dr_out2;
    h[I_R_DER_IN] = -d_uq_der_in;
    h[I_R_DER_00] = a_dm * (-xp_00.d_xp_der_00) - d_uq_der_00;
    h[I_R_DER_OUT] = a_dm * xp_out.d_xp_der_00 - d_uq_der_out;
    h[I_R_DER_OUT2] = -d_uq_der_out2;
    h[I_R_DW_IN] = 0.0;
    h[I_R_DW_00] = if i <= dc.ibotom || i == nzn {
        0.0
    } else {
        a_dm * (-xp_00.d_xp_dw_00) - d_uq_dw_00
    };
    h[I_R_DW_OUT] = if i < dc.ibotom || i >= nzn - 1 {
        0.0
    } else {
        a_dm * xp_out.d_xp_dw_00 - d_uq_dw_out
    };
    h[I_R_DW_OUT2] = 0.0;
}

fn fr_eqn(
    state: &RspState,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    i: usize,
) {
    let k0 = state.nz - i;
    let (_, _, _, il, _) = HydBand::row_indices(i);
    let fr = t_form_of_calc_fr(state, dc, ws, i);
    let residual = fr.fr_00 - state.fr[k0];
    ws.band.hr[il] = -residual;
    let h = &mut ws.band.hd[il];
    *h = [0.0; LD_HD + 1];
    h[I_FR_DFR_00] = -1.0;
    h[I_FR_DR_IN] = fr.dfr_dr_in;
    h[I_FR_DR_00] = fr.dfr_dr_00;
    h[I_FR_DR_OUT] = fr.dfr_dr_out;
    h[I_FR_DT_00] = fr.dfr_dt_00;
    h[I_FR_DT_OUT] = fr.dfr_dt_out;
}

#[allow(
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn total_energy_eqn(
    state: &mut RspState,
    params: &RspParams,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    i: usize,
    lt_00: &LtOut,
    lt_00_start: f64,
    lt_in: &LtOut,
    lt_in_start: f64,
) {
    let nzn = state.nz;
    let k0 = nzn - i;
    let (it, _, _, _, _) = HydBand::row_indices(i);

    let wtr = params.turb.wtr;
    let wtc = params.turb.wtc;
    let wtt = params.turb.wtt;
    let wtr1 = 1.0 - wtr;
    let wtc1 = 1.0 - wtc;
    let wtt1 = 1.0 - wtt;
    let thetae = params.turb.thetae;
    let thetae1 = 1.0 - thetae;

    let lc_in = calc_lc(state, dc, ws, i - 1);
    let lc_00 = calc_lc(state, dc, ws, i);
    let lc_00_start = if i == nzn { 0.0 } else { state.lc_start[k0] };
    let lc_in_start = if i == 1 { 0.0 } else { state.lc_start[k0 + 1] };

    let area_00 = 4.0 * PI * spyres_math::pow2(state.r[k0]);
    let lr_00 = state.fr[k0] * area_00;
    let d_lr_00_dfr_00 = area_00;
    let d_lr_00_dr_00 = 2.0 * lr_00 / state.r[k0];
    let lr_00_start =
        state.fr_start[k0] * (4.0 * PI * spyres_math::pow2(state.r_start[k0]));

    let (lr_in, lr_in_start, d_lr_in_dfr_in, d_lr_in_dr_in) = if i == 1 {
        (state.l_center, state.l_center, 0.0, 0.0)
    } else {
        let ki = k0 + 1;
        let area_in = 4.0 * PI * spyres_math::pow2(state.r[ki]);
        let lr_i = state.fr[ki] * area_in;
        let lr_i_st = state.fr_start[ki]
            * (4.0 * PI * spyres_math::pow2(state.r_start[ki]));
        (lr_i, lr_i_st, area_in, 2.0 * lr_i / state.r[ki])
    };

    let l_00 = wtr * lr_00
        + wtc * lc_00.lc_00
        + wtt * lt_00.lt_00
        + wtr1 * lr_00_start
        + wtc1 * lc_00_start
        + wtt1 * lt_00_start;
    let l_in = wtr * lr_in
        + wtc * lc_in.lc_00
        + wtt * lt_in.lt_00
        + wtr1 * lr_in_start
        + wtc1 * lc_in_start
        + wtt1 * lt_in_start;

    let dt = state.dt;
    let dt_div_dm = dt / state.dm[k0];
    let dv = state.vol[k0] - state.vol_start[k0];

    let (u_div_r, d_u_dr_00, d_u_dr_in, u_factor) =
        if (state.f_edd[k0] - F_EDD_ISOTROPIC).abs() == 0.0 || k0 + 1 == nzn {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            let ki = k0 + 1;
            (
                f64::midpoint(
                    state.v[k0] / state.r[k0],
                    state.v[ki] / state.r[ki],
                ),
                0.5 * (2.0 / dt - state.v[k0] / state.r[k0]) / state.r[k0],
                0.5 * (2.0 / dt - state.v[ki] / state.r[ki]) / state.r[ki],
                dt * (1.0 - 3.0 * state.f_edd[k0]),
            )
        };

    let erad = state.erad[k0];
    let erad_tw = thetae * erad + thetae1 * state.erad_start[k0];
    let xp_00 = rsp_calc_xp(state, dc, ws, i);
    let wk = &ws.hyd;

    let residual = state.egas[k0] - state.egas_start[k0] + erad
        - state.erad_start[k0]
        + spyres_math::pow2(wk.w[k0])
        - spyres_math::pow2(state.w_start[k0])
        + dt_div_dm * (l_00 - l_in)
        + xp_00.xp * dv
        + erad_tw * u_factor * u_div_r
        - dt * state.eq[k0];
    ws.band.hr[it] = -residual;

    let h = &mut ws.band.hd[it];
    *h = [0.0; LD_HD + 1];
    h[I_T_DFR_IN] = -dt_div_dm * wtr * d_lr_in_dfr_in;
    h[I_T_DFR_00] = dt_div_dm * wtr * d_lr_00_dfr_00;
    h[I_T_DR_IN2] = -dt_div_dm * wtc * lc_in.dlc_dr_in
        - dt_div_dm * wtt * lt_in.dlt_dr_in
        - dt * wk.deq_dr_in2[i];
    h[I_T_DR_IN] = wk.d_egas_dr_in[i] - dt_div_dm * wtr * d_lr_in_dr_in
        + dt_div_dm * wtc * (lc_00.dlc_dr_in - lc_in.dlc_dr_00)
        + dt_div_dm * wtt * (lt_00.dlt_dr_in - lt_in.dlt_dr_00)
        + wk.dvol_dr_in[i] * xp_00.xp
        + dv * xp_00.d_xp_dr_in
        + erad_tw * u_factor * d_u_dr_in
        - dt * wk.deq_dr_in[i];
    h[I_T_DR_00] = wk.d_egas_dr_00[i]
        + dt_div_dm * wtr * d_lr_00_dr_00
        + dt_div_dm * wtc * (lc_00.dlc_dr_00 - lc_in.dlc_dr_out)
        + dt_div_dm * wtt * (lt_00.dlt_dr_00 - lt_in.dlt_dr_out)
        + wk.dvol_dr_00[i] * xp_00.xp
        + dv * xp_00.d_xp_dr_00
        + erad_tw * u_factor * d_u_dr_00
        - dt * wk.deq_dr_00[i];
    h[I_T_DR_OUT] = dt_div_dm * wtc * lc_00.dlc_dr_out
        + dt_div_dm * wtt * lt_00.dlt_dr_out
        - dt * wk.deq_dr_out[i];
    h[I_T_DT_IN] = -dt_div_dm * wtc * lc_in.dlc_dt_00
        - dt_div_dm * wtt * lt_in.dlt_dt_00
        - dt * wk.deq_dt_in[i];
    h[I_T_DT_00] = wk.d_egas_dt[i]
        + dv * xp_00.d_xp_dt_00
        + dt_div_dm * wtc * (lc_00.dlc_dt_00 - lc_in.dlc_dt_out)
        + dt_div_dm * wtt * (lt_00.dlt_dt_00 - lt_in.dlt_dt_out)
        - dt * wk.deq_dt_00[i];
    h[I_T_DT_OUT] = dt_div_dm * wtc * lc_00.dlc_dt_out
        + dt_div_dm * wtt * lt_00.dlt_dt_out
        - dt * wk.deq_dt_out[i];
    h[I_T_DER_IN] = -dt_div_dm * wtc * lc_in.dlc_der_00
        - dt_div_dm * wtt * lt_in.dlt_der_00
        - dt * wk.deq_der_in[i];
    h[I_T_DER_00] = 1.0
        + dv * xp_00.d_xp_der_00
        + dt_div_dm * wtc * (lc_00.dlc_der_00 - lc_in.dlc_der_out)
        + dt_div_dm * wtt * (lt_00.dlt_der_00 - lt_in.dlt_der_out)
        + thetae * u_factor * u_div_r
        - dt * wk.deq_der_00[i];
    h[I_T_DER_OUT] = dt_div_dm * wtc * lc_00.dlc_der_out
        + dt_div_dm * wtt * lt_00.dlt_der_out
        - dt * wk.deq_der_out[i];
    h[I_T_DW_IN] = if i <= dc.ibotom + 1 {
        0.0
    } else {
        -dt_div_dm * wtc * lc_in.dlc_dw_00 - dt_div_dm * wtt * lt_in.dlt_dw_00
    };
    h[I_T_DW_00] = if i <= dc.ibotom || i == nzn {
        0.0
    } else {
        2.0 * wk.w[k0]
            + dt_div_dm * wtc * (lc_00.dlc_dw_00 - lc_in.dlc_dw_out)
            + dt_div_dm * wtt * (lt_00.dlt_dw_00 - lt_in.dlt_dw_out)
            + dv * xp_00.d_xp_dw_00
            - dt * wk.deq_dw_00[i]
    };
    h[I_T_DW_OUT] = if i < dc.ibotom || i >= nzn - 1 {
        0.0
    } else {
        dt_div_dm * wtt * lt_00.dlt_dw_out + dt_div_dm * wtc * lc_00.dlc_dw_out
    };
}

#[allow(clippy::similar_names, clippy::too_many_arguments)]
fn turbulent_energy_eqn(
    state: &RspState,
    params: &RspParams,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    i: usize,
    lt_00: &LtOut,
    lt_00_start: f64,
    lt_in: &LtOut,
    lt_in_start: f64,
) {
    let nzn = state.nz;
    let k0 = nzn - i;
    let (_, iw, _, _, _) = HydBand::row_indices(i);
    let h = &mut ws.band.hd[iw];
    *h = [0.0; LD_HD + 1];

    if dc.alfa == 0.0 || i <= dc.ibotom || i == nzn {
        h[I_W_DW_00] = 1.0;
        ws.band.hr[iw] = 0.0;
        return;
    }

    let wtt = params.turb.wtt;
    let wtt1 = 1.0 - wtt;
    let thetat = params.turb.thetat;
    let thetat1 = 1.0 - thetat;
    let gam = params.turb.gam;
    let gam1 = 1.0 - gam;
    let wk = &ws.hyd;

    let l_00 = wtt * lt_00.lt_00 + wtt1 * lt_00_start;
    let l_in = wtt * lt_in.lt_00 + wtt1 * lt_in_start;
    let dt = state.dt;
    let dt_div_dm = dt / state.dm[k0];
    let dv = state.vol[k0] - state.vol_start[k0];
    let ptrb_tw = thetat * state.ptrb[k0] + thetat1 * state.ptrb_start[k0];

    let residual = (spyres_math::pow2(wk.w[k0])
        - spyres_math::pow2(state.w_start[k0]))
        + dt_div_dm * (l_00 - l_in)
        + dv * ptrb_tw
        - dt * (gam * state.coupl[k0]
            + gam1 * state.coupl_start[k0]
            + state.eq[k0]);
    ws.band.hr[iw] = -residual;

    h[I_W_DW_IN2] = 0.0;
    h[I_W_DW_IN] = -dt_div_dm * wtt * lt_in.dlt_dw_00;
    h[I_W_DW_00] =
        2.0 * wk.w[k0] - dt * gam * wk.dc_dw_00[i] - dt * wk.deq_dw_00[i]
            + dt_div_dm * wtt * (lt_00.dlt_dw_00 - lt_in.dlt_dw_out)
            + dv * thetat * wk.dptrb_dw_00[i];
    h[I_W_DW_OUT] = dt_div_dm * wtt * lt_00.dlt_dw_out;
    h[I_W_DW_OUT2] = 0.0;
    h[I_W_DR_IN2] = -dt * gam * wk.dc_dr_in2[i]
        - dt_div_dm * wtt * lt_in.dlt_dr_in
        - dt * wk.deq_dr_in2[i];
    h[I_W_DR_IN] = -dt * gam * wk.dc_dr_in[i] - dt * wk.deq_dr_in[i]
        + dt_div_dm * wtt * (lt_00.dlt_dr_in - lt_in.dlt_dr_00)
        + dv * thetat * wk.dptrb_dr_in[i]
        + ptrb_tw * wk.dvol_dr_in[i];
    h[I_W_DR_00] = -dt * gam * wk.dc_dr_00[i] - dt * wk.deq_dr_00[i]
        + dt_div_dm * wtt * (lt_00.dlt_dr_00 - lt_in.dlt_dr_out)
        + dv * thetat * wk.dptrb_dr_00[i]
        + ptrb_tw * wk.dvol_dr_00[i];
    h[I_W_DR_OUT] = -dt * gam * wk.dc_dr_out[i]
        + dt_div_dm * wtt * lt_00.dlt_dr_out
        - dt * wk.deq_dr_out[i];
    h[I_W_DT_IN] = if i <= dc.ibotom + 1 {
        0.0
    } else {
        -dt_div_dm * wtt * lt_in.dlt_dt_00
            - dt * wk.deq_dt_in[i]
            - dt * gam * wk.dc_dt_in[i]
    };
    h[I_W_DT_00] = -dt * gam * wk.dc_dt_00[i] - dt * wk.deq_dt_00[i]
        + dt_div_dm * wtt * (lt_00.dlt_dt_00 - lt_in.dlt_dt_out);
    h[I_W_DT_OUT] = if i < dc.ibotom || i >= nzn - 1 {
        0.0
    } else {
        -dt * gam * wk.dc_dt_out[i] + dt_div_dm * wtt * lt_00.dlt_dt_out
            - dt * wk.deq_dt_out[i]
    };
    h[I_W_DER_IN] = if i <= dc.ibotom + 1 {
        0.0
    } else {
        -dt_div_dm * wtt * lt_in.dlt_der_00
            - dt * wk.deq_der_in[i]
            - dt * gam * wk.dc_der_in[i]
    };
    h[I_W_DER_00] = -dt * gam * wk.dc_der_00[i] - dt * wk.deq_der_00[i]
        + dt_div_dm * wtt * (lt_00.dlt_der_00 - lt_in.dlt_der_out);
    h[I_W_DER_OUT] = if i < dc.ibotom || i >= nzn - 1 {
        0.0
    } else {
        -dt * gam * wk.dc_der_out[i] + dt_div_dm * wtt * lt_00.dlt_der_out
            - dt * wk.deq_der_out[i]
    };
}

fn t_form_of_erad_eqn(state: &RspState, ws: &mut RspWorkspace, i: usize) {
    let k0 = state.nz - i;
    let (_, _, ie, _, _) = HydBand::row_indices(i);
    let t = state.t[k0];
    let v = state.vol[k0];
    let erad_expected = CRAD * spyres_math::powi_f90(t, 4) * v;
    let residual = erad_expected - state.erad[k0];
    ws.band.hr[ie] = -residual;
    let h = &mut ws.band.hd[ie];
    *h = [0.0; LD_HD + 1];
    h[I_ER_DER_00] = -1.0;
    h[I_ER_DT_00] = 4.0 * CRAD * spyres_math::pow3(t) * v;
    h[I_ER_DR_00] = CRAD * spyres_math::powi_f90(t, 4) * ws.hyd.dvol_dr_00[i];
    h[I_ER_DR_IN] = CRAD * spyres_math::powi_f90(t, 4) * ws.hyd.dvol_dr_in[i];
}
