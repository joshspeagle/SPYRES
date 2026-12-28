// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate Linear Non-Adiabatic (`LINA`) $4N \times 4N$ radial pulsation
//! stability eigensolver and initial velocity kick (`do_LINA` in
//! `star/private/rsp_lina.f90:33-1167`, `#2407`).
//!
//! Uses [`RspMicro::eval_shells_par`] for parallel shell microphysics and
//! `spyres_mtx::lapack::eig::dgeev` with compact leading dimension
//! `ld = 4 * nzn` (instead of frozen `4 * MAX_RSP_NZN`).

use spyres_const::PI;
use spyres_mtx::lapack::eig::dgeev;

use crate::envelope::{
    DerivedConsts, EnvelopeError, EnvelopeGrid, EnvelopeModel,
};
use crate::micro::RspMicro;
use crate::params::RspParams;
use crate::state::RspState;

mod turb;
use self::turb::{LinaTurbPartials, LinaZoneMicro};

/// Output of [`run_lina`] across the lowest `nmodes` acoustic radial overtones.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct LinaOutput {
    /// Linear radial periods $P_j = 2\pi / \omega_{\mathrm{imag},j}$ (`s`).
    pub periods_sec: Vec<f64>,
    /// Linear fractional amplitude growth rates
    /// $\eta_j = 4\pi \omega_{\mathrm{real},j} / \omega_{\mathrm{imag},j}$.
    pub growth_rates: Vec<f64>,
    /// Pulsation constants $Q_j$ (`days`).
    pub q_days: Vec<f64>,
    /// Mode kinetic energies $E_{K,j}$ (`erg`).
    pub kinetic_energies: Vec<f64>,
    /// Signed surface-normalized radial velocity eigenfunctions
    /// `vel_modes[j][i]` (1-based `1..=nzn`, center-to-surface).
    pub vel_modes: Vec<Vec<f64>>,
}

/// Minimal complex scalar matching GCC `-fcx-fortran-rules` Smith lowering
/// (`star/private/rsp_lina.f90:990, 1010, 1029`).
#[derive(Debug, Clone, Copy, Default)]
struct Cpx {
    re: f64,
    im: f64,
}

impl Cpx {
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn abs(self) -> f64 {
        spyres_math::libm_hypot(self.re, self.im)
    }

    fn arg(self) -> f64 {
        spyres_math::atan2(self.im, self.re)
    }

    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    fn div_real(self, r: f64) -> Self {
        let ratio = 0.0 / r;
        let div = r + ratio * 0.0;
        let tr = self.re + self.im * ratio;
        let ti = self.im - self.re * ratio;
        Self {
            re: tr / div,
            im: ti / div,
        }
    }

    fn real_div(r: f64, rhs: Self) -> Self {
        if rhs.re.abs() < rhs.im.abs() {
            let ratio = rhs.re / rhs.im;
            let div = rhs.im + rhs.re * ratio;
            let tr = r * ratio + 0.0;
            let ti = ratio * 0.0 - r;
            Self {
                re: tr / div,
                im: ti / div,
            }
        } else {
            let ratio = rhs.im / rhs.re;
            let div = rhs.re + rhs.im * ratio;
            let tr = r + ratio * 0.0;
            let ti = 0.0 - r * ratio;
            Self {
                re: tr / div,
                im: ti / div,
            }
        }
    }
}

/// Builds the 1-based center-to-surface [`EnvelopeGrid`] from `env`.
fn env_to_grid(env: &EnvelopeModel) -> EnvelopeGrid {
    let nzn = env.nz;
    let mut grid = EnvelopeGrid::new(nzn);
    grid.m[0] = env.m_center;
    grid.r[0] = env.r_center;
    for i in 1..=nzn {
        let k0 = nzn - i;
        grid.m[i] = env.m[k0];
        grid.dm[i] = env.dm[k0];
        grid.dm_bar[i] = env.dm_bar[k0];
        grid.r[i] = env.r[k0];
        grid.vol[i] = env.vol[k0];
        grid.t[i] = env.t[k0];
        grid.et[i] = env.et[k0];
        grid.lr[i] = env.lr[k0];
        grid.lc[i] = env.lc[k0];
    }
    grid
}

/// Solves the $4N \times 4N$ linearized non-adiabatic radial pulsation
/// eigenvalue problem on `env` using `micro.eval_shells_par` and compact
/// `ld = 4 * nzn` `dgeev`.
///
/// # Errors
/// Returns [`EnvelopeError`] if `ibotom == 0`, `nmodes > 15`, `nzn > 1000`,
/// microphysics fails, or `dgeev` fails to locate `nmodes` acoustic modes.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub fn run_lina(
    env: &EnvelopeModel,
    micro: &RspMicro,
    params: &RspParams,
    dc: &DerivedConsts,
) -> Result<LinaOutput, EnvelopeError> {
    let nzn = env.nz;
    let nmodes = params.nmodes;
    if dc.ibotom == 0 {
        return Err(EnvelopeError::InvalidInput(
            "run_lina: IBOTOM = 0 is invalid".to_owned(),
        ));
    }
    if nmodes > 15 || nzn > 1000 {
        return Err(EnvelopeError::InvalidInput(format!(
            "run_lina: nmodes = {nmodes} (max 15) or nzn = {nzn} (max 1000)"
        )));
    }

    let mut grid = env_to_grid(env);
    let mut efl02 = dc.efl0 * dc.efl0;
    if dc.alfa == 0.0 {
        efl02 = 0.0;
        grid.et.fill(0.0);
    }
    for et_i in grid.et.iter_mut().take(nzn + 1).skip(1) {
        if *et_i <= efl02 {
            *et_i = efl02;
        }
    }

    // Parallel shell microphysics evaluation in exact linear (T, V).
    let micro_outs =
        micro.eval_shells_t_v_par(&grid.t[1..=nzn], &grid.vol[1..=nzn])?;

    let mut mc = LinaZoneMicro::new(nzn);
    for (idx, out) in micro_outs.into_iter().enumerate() {
        let i = idx + 1;
        mc.p[i] = out.pgas + out.prad;
        mc.dpv[i] = out.d_pg_dv;
        mc.dp_dt_00[i] = out.d_pg_dt + out.d_pr_dt;
        mc.dev[i] = out.d_egas_dv + out.d_erad_dv;
        mc.de_dt_00[i] = out.d_egas_dt + out.d_erad_dt;
        mc.cps[i] = out.cp;
        mc.cpv[i] = out.cpv;
        mc.dcp_dt_00[i] = out.cpt;
        mc.qqs[i] = out.q;
        mc.qqv[i] = out.qv;
        mc.dqq_dt_00[i] = out.qt;
        mc.k[i] = out.op;
        mc.dk_dv_00[i] = out.opv;
        mc.dk_dt_00[i] = out.opt;

        let t1 = dc.p43 / grid.dm[i];
        mc.dvr[i] = 3.0 * t1 * spyres_math::pow2(grid.r[i]);
        mc.dvrm[i] = if i == 1 {
            -3.0 * t1 * spyres_math::pow2(env.r_center)
        } else {
            -3.0 * t1 * spyres_math::pow2(grid.r[i - 1])
        };
        mc.update_radial_chain(i);
    }

    let mut tb = LinaTurbPartials::new(nzn);
    tb.evaluate(dc, efl02, &mut grid, &mc)?;

    let l0 = params.lum * dc.sunl;
    let nzn4 = 4 * nzn;
    let mut lll = vec![0.0_f64; nzn4 * nzn4];
    let set_l = |mat: &mut [f64], r1: isize, c1: isize, val: f64| {
        if r1 >= 1 && r1 <= nzn4 as isize && c1 >= 1 && c1 <= nzn4 as isize {
            mat[(r1 as usize - 1) + (c1 as usize - 1) * nzn4] = val;
        }
    };

    let (mut dlr, mut dlrp, mut dlrm, mut dlt, mut dltp) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let (
        mut dfcx0,
        mut dfcxm,
        mut dfcxp,
        mut dfcy0,
        mut dfcyp,
        mut dfcz0,
        mut dfczp,
    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    for i in 1..=nzn {
        let (dlmr, dlmrp, dlmrm, dlmt, dlmtp) = (dlr, dlrp, dlrm, dlt, dltp);
        let (dfcmx0, dfcmxm, dfcmxp, dfcmy0, dfcmyp, dfcmz0, dfcmzp) =
            (dfcx0, dfcxm, dfcxp, dfcy0, dfcyp, dfcz0, dfczp);

        if i < nzn {
            let w_00 = spyres_math::powi_f90(grid.t[i], 4);
            let w_out = spyres_math::powi_f90(grid.t[i + 1], 4);
            let bw = spyres_math::libm_log(w_out / w_00);
            let bk = spyres_math::libm_log(mc.k[i + 1] / mc.k[i]);
            let t1 =
                -dc.cl * spyres_math::powi_f90(grid.r[i], 4) / grid.dm_bar[i];
            let t2 = (w_out / mc.k[i + 1] - w_00 / mc.k[i]) / (1.0 - bk / bw);
            let t3 = t1 / (bw - bk);
            let dlk = (t3 / mc.k[i]) * (w_00 * bw / mc.k[i] - t2);
            let dlkp = -(t3 / mc.k[i + 1]) * (w_out * bw / mc.k[i + 1] - t2);
            dlrp = dlkp * mc.dk_dv_00[i + 1] * mc.dvr[i + 1];
            dlrm = dlk * mc.dk_dv_00[i] * mc.dvrm[i];
            dlr = 4.0 * t1 * t2 / grid.r[i]
                + dlk * mc.dk_dv_00[i] * mc.dvr[i]
                + dlkp * mc.dk_dv_00[i + 1] * mc.dvrm[i + 1];
            dltp = 4.0
                * (t3 / grid.t[i + 1])
                * (w_out * bw / mc.k[i + 1] - t2 * bk / bw)
                + dlkp * mc.dk_dt_00[i + 1];
            dlt =
                -4.0 * (t3 / grid.t[i]) * (w_00 * bw / mc.k[i] - t2 * bk / bw)
                    + dlk * mc.dk_dt_00[i];
            dfcx0 = tb.dlcx0[i];
            dfcxm = tb.dlcxm[i];
            dfcxp = tb.dlcxp[i];
            dfcy0 = tb.dlcy0[i];
            dfcyp = tb.dlcyp[i];
            dfcz0 = tb.dlcz0[i];
            dfczp = tb.dlczp[i];
        } else {
            dlt = 4.0 * l0 / grid.t[i];
            dlr = 2.0 * l0 / grid.r[i];
            (dlrm, dlrp, dltp) = (0.0, 0.0, 0.0);
            (dfcx0, dfcxm, dfcxp, dfcy0, dfcyp, dfcz0, dfczp) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        let t3_e = (dc.p4 / grid.dm[i]) * (mc.p[i] + mc.dev[i]);
        let t4_e = 1.0 / grid.dm[i];
        let ex20 = -t4_e * (-dlmrm) - tb.dc_dr_in2[i] - t4_e * (-dfcmxm);
        let ex10 =
            -t4_e * (dlrm - dlmr) - tb.dc_dr_in[i] - t4_e * (dfcxm - dfcmx0);
        let ex00 =
            -t4_e * (dlr - dlmrp) - tb.dc_dr_00[i] - t4_e * (dfcx0 - dfcmxp);
        let ex01 = -t4_e * dlrp - tb.dc_dr_out[i] - t4_e * dfcxp;
        let ey10 = -t4_e * (-dlmt) - tb.dc_dt_in[i] - t4_e * (-dfcmy0);
        let ey00 =
            -t4_e * (dlt - dlmtp) - tb.dc_dt_00[i] - t4_e * (dfcy0 - dfcmyp);
        let ey01 = -t4_e * dltp - tb.dc_dt_out[i] - t4_e * dfcyp;
        let ez10 = -t4_e * (-dfcmz0);
        let ez00 = -tb.dc_dw_00[i] - t4_e * (dfcz0 - dfcmzp);
        let ez01 = -t4_e * dfczp;
        let r_in2 = if i == 1 {
            spyres_math::pow2(env.r_center)
        } else {
            spyres_math::pow2(grid.r[i - 1])
        };
        let eu10 = t3_e * r_in2;
        let eu00 = -t3_e * spyres_math::pow2(grid.r[i]);

        let t3_c = (dc.p4 / grid.dm[i]) * tb.pturb[i];
        let (cx20, cx10, cx00, cy10, cy00, cz10, cz00) = if i == 1 {
            (
                tb.dc_dr_in2[i],
                tb.dc_dr_in[i] - t4_e * tb.dltxm[i],
                tb.dc_dr_00[i] - t4_e * tb.dltx0[i],
                tb.dc_dt_in[i],
                tb.dc_dt_00[i] - t4_e * tb.dlty0[i],
                0.0,
                tb.dc_dw_00[i] - t4_e * tb.dltz0[i],
            )
        } else {
            (
                tb.dc_dr_in2[i] - t4_e * (-tb.dltxm[i - 1]),
                tb.dc_dr_in[i] - t4_e * (tb.dltxm[i] - tb.dltx0[i - 1]),
                tb.dc_dr_00[i] - t4_e * (tb.dltx0[i] - tb.dltxp[i - 1]),
                tb.dc_dt_in[i] - t4_e * (-tb.dlty0[i - 1]),
                tb.dc_dt_00[i] - t4_e * (tb.dlty0[i] - tb.dltyp[i - 1]),
                -t4_e * (-tb.dltz0[i - 1]),
                tb.dc_dw_00[i] - t4_e * (tb.dltz0[i] - tb.dltzp[i - 1]),
            )
        };
        let cy01 = tb.dc_dt_out[i] - t4_e * tb.dltyp[i];
        let cx01 = tb.dc_dr_out[i] - t4_e * tb.dltxp[i];
        let cz01 = -t4_e * tb.dltzp[i];
        let cu10 = t3_c * r_in2;
        let cu00 = -t3_c * spyres_math::pow2(grid.r[i]);

        let t1_m = dc.p4 * spyres_math::pow2(grid.r[i]) / grid.dm_bar[i];
        let t4_m = if dc.alfam >= 0.0 {
            dc.p4 / (grid.dm_bar[i] * grid.r[i])
        } else {
            -t1_m
        };
        let mu10 = t4_m * (-tb.evuum[i]);
        let mz00 = -t1_m * (-tb.dptrb_dw_00[i]);
        let mx10 = -t1_m * (-mc.dp_dr_in[i] - tb.dptrb_dr_in[i]);
        let my00 = -t1_m * (-mc.dp_dt_00[i]);
        let (mx00, mx01, my01, mu00, mu01, mz01) = if i < nzn {
            (
                4.0 * dc.g * grid.m[i] / spyres_math::pow3(grid.r[i])
                    - t1_m
                        * (mc.dp_dr_in[i + 1] - mc.dp_dr_00[i]
                            + tb.dptrb_dr_in[i + 1]
                            - tb.dptrb_dr_00[i]),
                -t1_m * (mc.dp_dr_00[i + 1] + tb.dptrb_dr_00[i + 1]),
                -t1_m * mc.dp_dt_00[i + 1],
                t4_m * (tb.evuum[i + 1] - tb.evuu0[i]),
                t4_m * tb.evuu0[i + 1],
                -t1_m * tb.dptrb_dw_00[i + 1],
            )
        } else {
            (
                4.0 * dc.g * grid.m[i] / spyres_math::pow3(grid.r[i])
                    - t1_m * (-mc.dp_dr_00[i]),
                0.0,
                0.0,
                t4_m * (-tb.evuu0[i]),
                0.0,
                0.0,
            )
        };

        let ig = (4 * i - 3) as isize;
        let ir = (4 * i - 2) as isize;
        let ie = (4 * i - 1) as isize;
        let ic = (4 * i) as isize;
        let cv = mc.de_dt_00[i];

        set_l(&mut lll, ig, ig + 1, 1.0);
        set_l(&mut lll, ir, ir - 4, mu10);
        set_l(&mut lll, ir, ir, mu00);
        set_l(&mut lll, ir, ir + 4, mu01);
        set_l(&mut lll, ir, ir - 5, mx10);
        set_l(&mut lll, ir, ir - 1, mx00);
        set_l(&mut lll, ir, ir + 3, mx01);
        set_l(&mut lll, ir, ir + 1, my00);
        set_l(&mut lll, ir, ir + 5, my01);
        set_l(&mut lll, ir, ir + 2, mz00);
        set_l(&mut lll, ir, ir + 6, mz01);

        set_l(&mut lll, ie, ie - 5, eu10 / cv);
        set_l(&mut lll, ie, ie - 1, eu00 / cv);
        set_l(&mut lll, ie, ie - 10, ex20 / cv);
        set_l(&mut lll, ie, ie - 6, ex10 / cv);
        set_l(&mut lll, ie, ie - 2, ex00 / cv);
        set_l(&mut lll, ie, ie + 2, ex01 / cv);
        set_l(&mut lll, ie, ie - 4, ey10 / cv);
        set_l(&mut lll, ie, ie, ey00 / cv);
        set_l(&mut lll, ie, ie + 4, ey01 / cv);
        set_l(&mut lll, ie, ie - 3, ez10 / cv);
        set_l(&mut lll, ie, ie + 1, ez00 / cv);
        set_l(&mut lll, ie, ie + 5, ez01 / cv);

        set_l(&mut lll, ic, ic - 11, cx20);
        set_l(&mut lll, ic, ic - 7, cx10);
        set_l(&mut lll, ic, ic - 3, cx00);
        set_l(&mut lll, ic, ic + 1, cx01);
        set_l(&mut lll, ic, ic - 6, cu10);
        set_l(&mut lll, ic, ic - 2, cu00);
        set_l(&mut lll, ic, ic - 5, cy10);
        set_l(&mut lll, ic, ic - 1, cy00);
        set_l(&mut lll, ic, ic + 3, cy01);
        set_l(&mut lll, ic, ic - 4, cz10);
        set_l(&mut lll, ic, ic, cz00);
        set_l(&mut lll, ic, ic + 4, cz01);
    }

    let mut vl = vec![0.0_f64; 1];
    let mut vr = vec![0.0_f64; nzn4 * nzn4];
    let eig = dgeev(
        b'n',
        b'v',
        nzn4,
        &mut lll,
        nzn4,
        &mut vl,
        nzn4,
        &mut vr,
        nzn4,
        4 * nzn4,
    )
    .map_err(|e| {
        EnvelopeError::ConvergenceFailure(format!("LINA dgeev: {e}"))
    })?;
    if eig.info != 0 {
        return Err(EnvelopeError::ConvergenceFailure(format!(
            "LAPACK/dgeev error, info = {}",
            eig.info
        )));
    }
    let mut wrx = eig.wr;
    let mut wix = eig.wi;
    let isortx = sort_lina(&mut wix, &mut wrx);

    let mut mini = 5.0_f64;
    let mut imi_opt = None;
    for idx in 0..nzn4 {
        if wix[idx] < mini
            && wix[idx] > 1.0e-9
            && dc.p4 * wrx[idx] / wix[idx] > -3.0
        {
            mini = wix[idx];
            imi_opt = Some(idx);
        }
    }
    let mut imi = imi_opt.ok_or_else(|| {
        EnvelopeError::ConvergenceFailure(
            "LINA failed to locate positive acoustic eigenmode".to_owned(),
        )
    })?;

    let get_cpx = |row_1b: usize, col_1b: usize| -> Cpx {
        Cpx::new(
            vr[(row_1b - 1) + (col_1b - 1) * nzn4],
            vr[(row_1b - 1) + col_1b * nzn4],
        )
    };

    let mut periods_sec = Vec::with_capacity(nmodes);
    let mut growth_rates = Vec::with_capacity(nmodes);
    let mut q_days = Vec::with_capacity(nmodes);
    let mut kinetic_energies = Vec::with_capacity(nmodes);
    let mut vel_modes = Vec::with_capacity(nmodes);

    for j in 0..nmodes {
        while imi + j < nzn4 {
            if dc.p4 * wrx[imi + j] / wix[imi + j] < -5.0 {
                imi += 1;
            } else {
                break;
            }
        }
        if imi + j >= nzn4 || isortx[imi + j] >= nzn4 {
            return Err(EnvelopeError::ConvergenceFailure(format!(
                "LINA exhausted eigenvalues while selecting mode {j}"
            )));
        }
        let col = isortx[imi + j];
        let omeg = wix[imi + j];
        let pers = 2.0 * PI / omeg;
        let eto = dc.p4 * wrx[imi + j] / omeg;
        let q_val = pers
            * ((grid.m[nzn] / dc.sunm)
                * spyres_math::pow3(dc.sunr / grid.r[nzn]))
            .sqrt()
            / 86_400.0;

        let vtts = get_cpx(4 * nzn - 3, col);
        let vrrs = (vtts.re * vtts.re + vtts.im * vtts.im).sqrt();
        let scale = Cpx::real_div(grid.r[nzn], vtts);

        let mut ek = 0.0_f64;
        let mut vel = vec![0.0_f64; nzn + 2];
        for i in 1..=nzn {
            let vrr_i = get_cpx(4 * i - 3, col);
            let dvrr = vrr_i.div_real(grid.r[i]).mul(scale);
            let phr = dvrr.arg();
            ek += 0.5
                * grid.dm_bar[i]
                * spyres_math::pow2(omeg * vrr_i.mul(scale).abs());

            let mut v_i = vrr_i.abs() / vrrs;
            if phr.abs() > 1.57 {
                v_i = -v_i;
            }
            vel[i] = v_i;
        }
        periods_sec.push(pers);
        growth_rates.push(eto);
        q_days.push(q_val);
        kinetic_energies.push(ek);
        vel_modes.push(vel);
    }

    Ok(LinaOutput {
        periods_sec,
        growth_rates,
        q_days,
        kinetic_energies,
        vel_modes,
    })
}

/// Applies the `LINA` surface-velocity kick to `state` (`get_LINA_info` in
/// `star/private/rsp.f90:380-401`).
///
/// # Errors
/// Returns [`EnvelopeError::InvalidInput`] if fewer than 3 eigenmodes are
/// available.
pub fn apply_velocity_kick(
    state: &mut RspState,
    lina: &LinaOutput,
    params: &RspParams,
) -> Result<(), EnvelopeError> {
    if lina.vel_modes.len() < 3 {
        return Err(EnvelopeError::InvalidInput(format!(
            "apply_velocity_kick requires >= 3 modes (got {})",
            lina.vel_modes.len()
        )));
    }
    let nzn = state.nz;
    let amix1 = params.fraction_1st_overtone;
    let amix2 = params.fraction_2nd_overtone;
    let kick = 1.0e5 * params.kick_vsurf_km_per_sec;
    state.v_center = 0.0;
    for i in 1..=nzn {
        let v0 = lina.vel_modes[0][i];
        let v1 = lina.vel_modes[1][i];
        let v2 = lina.vel_modes[2][i];
        state.v[nzn - i] =
            kick * ((1.0 - amix1 - amix2) * v0 + amix1 * v1 + amix2 * v2);
    }
    state.have_set_velocities = true;
    state.just_set_velocities = true;
    Ok(())
}

/// Heapsort of `ra` into ascending order, carrying `rb` along, returning the
/// 1-based original column index of each sorted entry (`SORT` in
/// `star/private/rsp_lina.f90:1213-1267`).
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn sort_lina(ra: &mut [f64], rb: &mut [f64]) -> Vec<usize> {
    let n = ra.len();
    let mut isort: Vec<usize> = (1..=n).collect();
    if n == 0 {
        return isort;
    }
    let mut l = n / 2 + 1;
    let mut ir = n;
    loop {
        let (rra, rrb, rri);
        if l > 1 {
            l -= 1;
            rra = ra[l - 1];
            rrb = rb[l - 1];
            rri = isort[l - 1];
        } else {
            rra = ra[ir - 1];
            rrb = rb[ir - 1];
            rri = isort[ir - 1];
            ra[ir - 1] = ra[0];
            rb[ir - 1] = rb[0];
            isort[ir - 1] = isort[0];
            ir -= 1;
            if ir == 1 {
                ra[0] = rra;
                rb[0] = rrb;
                isort[0] = rri;
                return isort;
            }
        }
        let mut i = l;
        let mut j = l + l;
        while j <= ir {
            if j < ir && ra[j - 1] < ra[j] {
                j += 1;
            }
            if rra < ra[j - 1] {
                ra[i - 1] = ra[j - 1];
                rb[i - 1] = rb[j - 1];
                isort[i - 1] = isort[j - 1];
                i = j;
                j += j;
            } else {
                j = ir + 1;
            }
        }
        ra[i - 1] = rra;
        rb[i - 1] = rrb;
        isort[i - 1] = rri;
    }
}
