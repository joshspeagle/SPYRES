// SPDX-License-Identifier: GPL-3.0-or-later
//! Damped `3N x 3N` banded Newton envelope relaxation (`RELAX_ENV`;
//! `star/private/rsp_relax_env.f90:127-1333`).

use spyres_const::{CRAD, PI};
use spyres_mtx::{dgbtrf, dgbtrs};

use super::relax_turb::{RelaxTurbPartials, ZoneMicro};
use super::{
    eop, eval_total_eos_kap, BuildScalars, DerivedConsts, EnvelopeError,
    EnvelopeGrid, MesaRanmar,
};
use crate::micro::RspMicro;
use crate::params::RspParams;

fn continuation_step(aalfa_x: f64, ic: usize) -> Result<f64, EnvelopeError> {
    match ic {
        #[allow(clippy::cast_precision_loss)]
        1..=20 => Ok(aalfa_x * (ic as f64) / 20.0),
        21..=100 => Ok(f64::from_bits(0x7FF4_0000_0000_0000)),
        _ => Err(EnvelopeError::ConvergenceFailure(format!(
            "RELAX_ENV: continuation index {ic} is past AAP/AAT(100)"
        ))),
    }
}

/// Relaxes the static `RSP` envelope via damped $3N \times 3N$ banded Newton
/// iteration (`RELAX_ENV` in `star/private/rsp_relax_env.f90:127-1333`).
#[allow(clippy::too_many_lines, clippy::float_cmp, clippy::similar_names)]
pub(super) fn relax_env(
    params: &RspParams,
    micro: &RspMicro,
    dc: &DerivedConsts,
    rng: &mut MesaRanmar,
    grid: &mut EnvelopeGrid,
    scalars: &mut BuildScalars,
) -> Result<(), EnvelopeError> {
    let nzn = grid.nzn;
    let l0 = params.lum * dc.sunl;
    let th0 = params.t_anchor;
    let te = params.teff;
    let nzt = params.nz_outer;
    let efl02 = dc.efl0 * dc.efl0;
    let fsub = params.dq_1_factor;
    let mstar = grid.m[nzn];
    let psurf = if params.use_prad_for_psurf {
        let t_0 = spyres_math::pow(0.5_f64, 0.25) * te;
        CRAD * spyres_math::pow4(t_0) / 3.0
    } else {
        0.0
    };

    let n_anchor = nzn - nzt + 1;
    let summ: f64 = (1..=n_anchor).map(|i| grid.dm[i]).sum();

    let aalfa = dc.alfa;
    let alfa = dc.alfa;
    let aalfap = dc.alfap;
    let aalfat = dc.alfat;
    let mut alfap = 0.0_f64;
    let mut alfat = 0.0_f64;
    let (mut icap, mut icat) = (1_usize, 1_usize);
    let (mut ndivap, mut ndivat) = (20_usize, 20_usize);
    let mut negflu = 0_i32;
    let mut ending = false;

    let precr = 1.0e-10_f64;
    let dxh = 0.01_f64;
    let prec1 = params.relax_dm_tolerance;
    let max_dmn_cnt = params.relax_max_tries;
    let mut dmn_cnt = 0_usize;
    let mut ddt = -grid.dm[nzn] / 1000.0;
    let mut dmnl = 0.0_f64;
    let mut tnl = 0.0_f64;
    let mut iop = 0_usize;

    let mut mc = ZoneMicro::new(nzn);
    let mut tb = RelaxTurbPartials::new(nzn);
    let n_eq = 3 * nzn;
    let ldab = 16_usize;
    let mut hd = vec![[0.0_f64; 12]; n_eq + 2];
    let mut hr = vec![0.0_f64; n_eq + 1];
    let mut ab = vec![0.0_f64; ldab * n_eq];
    let mut ipiv = vec![0_usize; n_eq];

    loop {
        if iop > 0 {
            let mut dmn = grid.dm[nzn - 1];
            let tt = grid.t[n_anchor] - th0;
            if iop > 1 {
                ddt = tt * (dmn - dmnl) / (tt - tnl);
                if (ddt / dmn).abs() > 0.1 {
                    ddt = 0.1 * dmn * (ddt / ddt.abs());
                }

                let mut advanced_stage = false;
                if params.relax_alfap_before_alfat {
                    if (ddt / dmn).abs() < prec1 && alfap != aalfap {
                        alfap = continuation_step(aalfap, icap)?;
                        icap += 1;
                        ddt = -grid.dm[nzn] / 100_000.0;
                        advanced_stage = true;
                    } else {
                        if (ddt / dmn).abs() < prec1
                            && icap == 21
                            && ndivap == 20
                        {
                            dmn_cnt = 0;
                            ndivap = 0;
                        }
                        if (ddt / dmn).abs() < prec1 && alfat != aalfat {
                            alfat = continuation_step(aalfat, icat)?;
                            icat += 1;
                            ddt = -grid.dm[nzn] / 100_000.0;
                            advanced_stage = true;
                        } else if (ddt / dmn).abs() < prec1
                            && icat == 21
                            && ndivat == 20
                        {
                            dmn_cnt = 0;
                            ndivat = 0;
                        }
                    }
                } else if (ddt / dmn).abs() < prec1 && alfat != aalfat {
                    alfat = continuation_step(aalfat, icat)?;
                    icat += 1;
                    ddt = -grid.dm[nzn] / 100_000.0;
                    advanced_stage = true;
                } else {
                    if (ddt / dmn).abs() < prec1 && icat == 21 && ndivat == 20 {
                        dmn_cnt = 0;
                        ndivat = 0;
                    }
                    if (ddt / dmn).abs() < prec1 && alfap != aalfap {
                        alfap = continuation_step(aalfap, icap)?;
                        icap += 1;
                        ddt = -grid.dm[nzn] / 100_000.0;
                        advanced_stage = true;
                    } else if (ddt / dmn).abs() < prec1
                        && icap == 21
                        && ndivap == 20
                    {
                        dmn_cnt = 0;
                        ndivap = 0;
                    }
                }

                if !advanced_stage && (ddt / dmn).abs() < prec1 {
                    if negflu >= 1 {
                        if negflu == 2 {
                            ending = true;
                        } else {
                            ddt = -grid.dm[nzn] / 100_000.0;
                            negflu = 2;
                            advanced_stage = true;
                        }
                    } else {
                        ddt = -grid.dm[nzn] / 100_000.0;
                        negflu = 1;
                        advanced_stage = true;
                    }
                }

                if !ending
                    && !advanced_stage
                    && dmn_cnt >= max_dmn_cnt
                    && aalfa == alfa
                {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "RELAX_ENV exceeded max tries ({max_dmn_cnt}) for \
                         outer dm"
                    )));
                }
            }

            if !ending {
                tnl = tt;
                dmnl = dmn;
                dmn_cnt += 1;
                if params.relax_adjust_inner_mass_distribution {
                    dmn -= ddt;
                    let aone = dmn;
                    let mut haha = 1.01_f64;
                    let mut converged_h = false;
                    for _ in 1..=100 {
                        let arg = 1.0 - (summ / aone) * (1.0 - haha);
                        #[allow(clippy::cast_precision_loss)]
                        let pom = (1.0 / (n_anchor as f64))
                            * spyres_math::libm_log10(arg);
                        let next_h = spyres_math::libm_pow(10.0, pom);
                        if (haha - next_h).abs() < 1.0e-10 {
                            haha = next_h;
                            converged_h = true;
                            break;
                        }
                        haha = next_h;
                    }
                    if !converged_h {
                        return Err(EnvelopeError::ConvergenceFailure(
                            "RELAX_ENV failed to converge HAHA".to_owned(),
                        ));
                    }
                    for i in (1..=nzn).rev() {
                        if i == nzn {
                            grid.m[i] = mstar;
                            grid.dm[i] = dmn * fsub;
                            grid.dm_bar[i] = 0.5 * grid.dm[i];
                        } else {
                            if i >= n_anchor {
                                grid.dm[i] = dmn;
                            } else {
                                #[allow(
                                    clippy::cast_possible_truncation,
                                    clippy::cast_possible_wrap
                                )]
                                let exp = (n_anchor - i) as i32;
                                grid.dm[i] =
                                    aone * spyres_math::powi(haha, exp);
                            }
                            grid.dm_bar[i] =
                                f64::midpoint(grid.dm[i], grid.dm[i + 1]);
                            grid.m[i] = grid.m[i + 1] - grid.dm[i + 1];
                        }
                    }
                }
            }
        }

        let mut inner_converged = false;
        for iter_ii in 1..=8000 {
            for i in 2..=nzn {
                let t1 = dc.p43 / grid.dm[i];
                grid.vol[i] = t1
                    * (spyres_math::pow3(grid.r[i])
                        - spyres_math::pow3(grid.r[i - 1]));
                mc.dvrm[i] = -3.0 * t1 * spyres_math::pow2(grid.r[i - 1]);
                mc.dvr[i] = 3.0 * t1 * spyres_math::pow2(grid.r[i]);
                if i == nzn {
                    grid.t[nzn] = spyres_math::libm_pow(
                        0.5 * l0
                            / (4.0
                                * PI
                                * dc.sig
                                * spyres_math::pow2(grid.r[nzn])),
                        0.25,
                    );
                }
                let out = eval_total_eos_kap(micro, grid.t[i], grid.vol[i])?;
                mc.store(i, &out);
                if !mc.dqq_dt_00[i].is_finite() {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "RELAX_ENV: bad dQQ_dT_00({i}) = {}",
                        mc.dqq_dt_00[i]
                    )));
                }
                mc.update_radial_chain(i);
            }

            mc.p[1] = mc.p[2]
                + dc.g * grid.m[1] * grid.dm_bar[1]
                    / (dc.p4 * spyres_math::powi_f90(grid.r[1], 4));
            let (vol1, _) = eop(micro, grid.t[1], mc.p[1])?;
            grid.vol[1] = vol1;
            scalars.r_center = spyres_math::pow(
                spyres_math::pow3(grid.r[1])
                    - 3.0 * grid.vol[1] * grid.dm[1] / dc.p4,
                1.0 / 3.0,
            );
            let t1_1 = dc.p43 / grid.dm[1];
            mc.dvrm[1] = -3.0 * t1_1 * spyres_math::pow2(scalars.r_center);
            mc.dvr[1] = 3.0 * t1_1 * spyres_math::pow2(grid.r[1]);
            let out1 = eval_total_eos_kap(micro, grid.t[1], grid.vol[1])?;
            mc.store(1, &out1);
            mc.update_radial_chain(1);

            tb.evaluate(
                dc, alfa, alfap, alfat, efl02, grid, &mc, negflu, iter_ii,
            )?;
            if let Some(i) = (1..=nzn).find(|&i| !tb.lt[i].is_finite()) {
                return Err(EnvelopeError::ConvergenceFailure(format!(
                    "RELAX_ENV: bad Lt({i}) = {}",
                    tb.lt[i]
                )));
            }

            for row in hd.iter_mut().take(n_eq + 1) {
                row.fill(0.0);
            }
            hr.fill(0.0);

            for i in 1..=nzn {
                let iw = 1 + 3 * (i - 1);
                let ic = 2 + 3 * (i - 1);
                let ir = 3 + 3 * (i - 1);
                let (lr_i, dlt, dltp, dlrm, dlr, dlrp) = if i < nzn {
                    let w_00 = spyres_math::powi_f90(grid.t[i], 4);
                    let w_out = spyres_math::powi_f90(grid.t[i + 1], 4);
                    let bw = spyres_math::libm_log(w_out / w_00);
                    let bk = spyres_math::libm_log(mc.k[i + 1] / mc.k[i]);
                    let t1 = -dc.cl * spyres_math::powi_f90(grid.r[i], 4)
                        / grid.dm_bar[i];
                    let t2 = (w_out / mc.k[i + 1] - w_00 / mc.k[i])
                        / (1.0 - bk / bw);
                    let lr_val = t1 * t2;
                    let t3 = t1 / (bw - bk);
                    let dlk = (t3 / mc.k[i]) * (w_00 * bw / mc.k[i] - t2);
                    let dlkp =
                        -(t3 / mc.k[i + 1]) * (w_out * bw / mc.k[i + 1] - t2);
                    (
                        lr_val,
                        -4.0 * (t3 / grid.t[i])
                            * (w_00 * bw / mc.k[i] - t2 * bk / bw)
                            + dlk * mc.dk_dt_00[i],
                        4.0 * (t3 / grid.t[i + 1])
                            * (w_out * bw / mc.k[i + 1] - t2 * bk / bw)
                            + dlkp * mc.dk_dt_00[i + 1],
                        dlk * mc.dk_dv_00[i] * mc.dvrm[i],
                        4.0 * t1 * t2 / grid.r[i]
                            + dlk * mc.dk_dv_00[i] * mc.dvr[i]
                            + dlkp * mc.dk_dv_00[i + 1] * mc.dvrm[i + 1],
                        dlkp * mc.dk_dv_00[i + 1] * mc.dvr[i + 1],
                    )
                } else {
                    (
                        l0,
                        4.0 * l0 / grid.t[i],
                        0.0,
                        0.0,
                        2.0 * l0 / grid.r[i],
                        0.0,
                    )
                };
                hr[iw] = -(lr_i / l0 + tb.lc[i] / l0 + tb.lt[i] / l0 - 1.0);
                if !hr[iw].is_finite() {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "RELAX_ENV: bad energy residual HR({iw}) at I={i}"
                    )));
                }
                hd[iw][6] = (dlt + tb.dlcy0[i] + tb.dlty0[i]) / l0;
                hd[iw][9] = (dltp + tb.dlcyp[i] + tb.dltyp[i]) / l0;
                hd[iw][5] = (dlrm + tb.dlcxm[i] + tb.dltxm[i]) / l0;
                hd[iw][8] = (dlr + tb.dlcx0[i] + tb.dltx0[i]) / l0;
                hd[iw][11] = (dlrp + tb.dlcxp[i] + tb.dltxp[i]) / l0;
                hd[iw][7] = (tb.dlcz0[i] + tb.dltz0[i]) / l0;
                hd[iw][10] = (tb.dlczp[i] + tb.dltzp[i]) / l0;

                let t1_m =
                    -dc.p4 * spyres_math::pow2(grid.r[i]) / grid.dm_bar[i];
                hr[ir] = if i == nzn {
                    -t1_m * (psurf - mc.p[i] - tb.pturb[i])
                        + dc.g * grid.m[i] / spyres_math::pow2(grid.r[i])
                } else {
                    -t1_m
                        * (mc.p[i + 1] - mc.p[i] + tb.pturb[i + 1]
                            - tb.pturb[i])
                        + dc.g * grid.m[i] / spyres_math::pow2(grid.r[i])
                };
                hd[ir][3] = t1_m * (-mc.dp_dr_in[i] - tb.dptrb_dr_in[i]);
                hd[ir][4] = t1_m * (-mc.dp_dt_00[i]);
                hd[ir][5] = t1_m * (-tb.dptrb_dw_00[i]);
                hd[ir][8] = t1_m * tb.dptrb_dw_00[i + 1];
                if i < nzn {
                    hd[ir][6] = t1_m
                        * (mc.dp_dr_in[i + 1] - mc.dp_dr_00[i]
                            + tb.dptrb_dr_in[i + 1]
                            - tb.dptrb_dr_00[i])
                        + 4.0 * dc.g * grid.m[i] / spyres_math::pow3(grid.r[i]);
                    hd[ir][7] = t1_m * mc.dp_dt_00[i + 1];
                    hd[ir][9] =
                        t1_m * (mc.dp_dr_00[i + 1] + tb.dptrb_dr_00[i + 1]);
                } else {
                    hd[ir][6] = t1_m * (-mc.dp_dr_00[i])
                        + 4.0 * dc.g * grid.m[i] / spyres_math::pow3(grid.r[i]);
                }

                if i <= dc.ibotom || i == nzn || alfa == 0.0 {
                    hd[ic][6] = 1.0;
                    hr[ic] = 0.0;
                } else {
                    let t1_c = -1.0 / grid.dm[i];
                    hr[ic] = -(t1_c * (tb.lt[i] - tb.lt[i - 1]) + tb.source[i]
                        - tb.damp[i]
                        - tb.dampr[i]);
                    if !hr[ic].is_finite() {
                        return Err(EnvelopeError::ConvergenceFailure(format!(
                            "RELAX_ENV: bad convective residual HR({ic}) at I={i}"
                        )));
                    }
                    hd[ic][3] = t1_c * (-tb.dltz0[i - 1]);
                    hd[ic][6] =
                        tb.dc_dw_00[i] + t1_c * (tb.dltz0[i] - tb.dltzp[i - 1]);
                    hd[ic][9] = t1_c * tb.dltzp[i];
                    hd[ic][1] = tb.dc_dr_in2[i] + t1_c * (-tb.dltxm[i - 1]);
                    hd[ic][4] =
                        tb.dc_dr_in[i] + t1_c * (tb.dltxm[i] - tb.dltx0[i - 1]);
                    hd[ic][7] =
                        tb.dc_dr_00[i] + t1_c * (tb.dltx0[i] - tb.dltxp[i - 1]);
                    hd[ic][10] = tb.dc_dr_out[i] + t1_c * tb.dltxp[i];
                    hd[ic][2] = tb.dc_dt_in[i] + t1_c * (-tb.dlty0[i - 1]);
                    hd[ic][5] =
                        tb.dc_dt_00[i] + t1_c * (tb.dlty0[i] - tb.dltyp[i - 1]);
                    hd[ic][8] = tb.dc_dt_out[i] + t1_c * tb.dltyp[i];
                }

                if i == nzn {
                    hd[iw].fill(0.0);
                    hd[iw][6] = 1.0;
                    hr[iw] = 0.0;
                    hd[ir][4] = 0.0;
                    hd[ic][5] = 0.0;
                }
                if i == nzn - 1 {
                    hd[iw][9] = 0.0;
                    hd[ir][7] = 0.0;
                    hd[ic][8] = 0.0;
                }
            }

            if ending {
                return Ok(());
            }

            ab.fill(0.0);
            for (row, hd_row) in hd.iter().enumerate().take(n_eq + 1).skip(1) {
                let col_lo = row.saturating_sub(5).max(1);
                let col_hi = (row + 5).min(n_eq);
                for col in col_lo..=col_hi {
                    let band_row = (10 + row) - col;
                    let hd_idx = (6 + col) - row;
                    ab[band_row * n_eq + (col - 1)] = hd_row[hd_idx];
                }
            }
            let rhs = &mut hr[1..=n_eq];
            dgbtrf(n_eq, 5, 5, &mut ab, ldab, &mut ipiv).map_err(|e| {
                EnvelopeError::ConvergenceFailure(format!(
                    "RELAX_ENV dgbtrf failed at iter {iter_ii}: {e}"
                ))
            })?;
            dgbtrs(n_eq, 5, 5, &ab, ldab, &ipiv, rhs).map_err(|e| {
                EnvelopeError::ConvergenceFailure(format!(
                    "RELAX_ENV dgbtrs failed at iter {iter_ii}: {e}"
                ))
            })?;

            let mut ezh = 1.0_f64;
            let mut xxc = 0.0_f64;
            for i in 2..=nzn {
                let ir = 3 + 3 * (i - 1) - 1;
                let ic = ir - 1;
                let iw = ir - 2;
                if grid.et[i] > 1.0e-20 * efl02 {
                    xxc = (rhs[ic] / grid.et[i]).abs();
                }
                let xxr = ((rhs[ir - 3] - rhs[ir])
                    / (grid.r[i] - grid.r[i - 1]))
                    / dxh;
                let xxt = (rhs[iw] / grid.t[i]).abs() / dxh;
                ezh = 1.0
                    / spyres_math::f_max_mesa(
                        spyres_math::f_max_mesa(xxr, 1.0 / ezh),
                        spyres_math::f_max_mesa(xxt, xxc),
                    );
            }

            let (mut dxxr, mut dxxt, mut dxxc) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 1..=nzn {
                let iw = 3 * (i - 1);
                let ic = iw + 1;
                let ir = iw + 2;
                grid.t[i] += ezh * rhs[iw] / 2.0;
                grid.r[i] += ezh * rhs[ir] / 2.0;
                grid.et[i] += ezh * rhs[ic] / 2.0;
                if grid.et[i] <= 0.0 {
                    grid.et[i] = efl02 * 1.0e-4 * rng.next_f64()?;
                }
                dxxr =
                    spyres_math::f_max_mesa(dxxr, (rhs[ir] / grid.r[i]).abs());
                dxxt =
                    spyres_math::f_max_mesa(dxxt, (rhs[iw] / grid.t[i]).abs());
                if grid.et[i] > 1.0e-20 * efl02 {
                    dxxc = spyres_math::f_max_mesa(
                        dxxc,
                        (rhs[ic] / grid.et[i]).abs(),
                    );
                }
            }

            if dxxc.abs() < precr && dxxr.abs() < precr && dxxt.abs() < precr {
                iop += 1;
                inner_converged = true;
                break;
            }
        }

        if !inner_converged {
            return Err(EnvelopeError::ConvergenceFailure(
                "RELAX_ENV failed to converge inner Newton loop in 8000 \
                 iterations"
                    .to_owned(),
            ));
        }
    }
}
