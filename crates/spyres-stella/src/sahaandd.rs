// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-stage Saha equation of state from `stella/src/sahaandd.f:1-574`
//! (`#172`).
//!
//! Uses `spyres_math::glibc::{exp, log, pow}` matching MESA 26.4.1 `libm.so.6`
//! linking on `x86_64` Linux.

use spyres_math::glibc::{exp as exp_rn, log as log_rn, pow as pow_rn};
use spyres_math::powi_f90;

use crate::azdat::ZN;
use crate::constants::{NATOM, NSTAGE, RADC};
use crate::error::StellaError;
use crate::saha_tables::{SAHAANDD_GWGL, SAHAANDD_PION, SAHAANDD_PSUM};
use crate::state::EosState;

const TRET: f64 = 1.0 / 3.0;
const TRET2: f64 = 2.0 / 3.0;
const EPSURS: f64 = 1.0e-8;
const XEFLO: f64 = 1.0e-20;
const XIFLO: f64 = 1.0e-7;
const EPSLOW: f64 = 1.0e-10;
const HUGE_VAL: f64 = 1.0e100;

const CPSI: f64 = 3.017_617_602_0e-04;
const CPRESS: f64 = 1.003_595_899_9e-04;
const CRGAS: f64 = 8.314_472_145_1e-01;
const C_AV_D: f64 = 6.022_141_990_0e+17;
const C_SAHA: f64 = 1.527_182_308_3e+23;
const DLOW: f64 = 1.0e+05;
const DUP: f64 = 1.0e+08;
const CWW: f64 = 1.447_648_273_0e-01;
const CLOW: f64 = 1.666_666_666_7e+00;
const ZF: f64 = 12.0;
const TPZB: f64 = 3.887_509_495_4e+00;
const TPZF: f64 = 1.481_876_069_8e+02;

const CHAMES: [&str; NATOM] = [
    "H ", "He", "C ", "N ", "O ", "Ne", "Na", "Mg", "Al", "Si", "S ", "Ar",
    "Ca", "Fe", "Ni",
];

struct DegOut {
    psi: f64,
    ye: f64,
    p: f64,
    egas: f64,
    pt: f64,
    et: f64,
    ppl: f64,
    epl: f64,
}

#[allow(clippy::too_many_arguments)]
fn eval_deg(
    state: &mut EosState,
    pl: f64,
    rpl: f64,
    tp: f64,
    rtp: f64,
    yz: f64,
    xyza: f64,
) -> DegOut {
    let z_mean = ZF;
    let xe_zm = z_mean * yz;
    let yz_mean = yz;
    let ye = state.yat[0] + 2.0 * state.yat[1] + xe_zm;
    let dy = pow_rn(pl * ye, TRET2);
    let psi = CPSI * dy * rtp;
    let p = CPRESS * (pl * ye) * dy
        + CRGAS * (xyza + ye / (1.0 + 0.4 * psi)) * pl * tp;
    let pot_int = (0.5 * ZF) * (TPZF + TPZB);
    let mut egas = 1.5 * p * rpl;
    let (mut pt, mut et, mut ppl, mut epl) = (0.0, 0.0, 0.0, 0.0);
    if state.lst != 0 {
        let denom = 1.0 + 0.4 * psi;
        ppl = (5.0 * TRET) * CPRESS * ye * dy
            + CRGAS * (xyza + ye / denom) * tp
            - CRGAS * ye / (denom * denom) * (0.4 * TRET2) * psi * tp;
        pt = CRGAS * (xyza + ye / denom) * pl
            + CRGAS * ye / (denom * denom) * 0.4 * psi * pl;
        epl = 1.5 * ppl - egas;
        et = 1.5 * pt * rpl;
        state.zmt = 0.0;
        state.zmpl = 0.0;
        state.yzmt = 0.0;
        state.yzmpl = 0.0;
    }
    egas += CRGAS
        * (yz * pot_int
            + SAHAANDD_PSUM[0][0] * state.yat[0]
            + SAHAANDD_PSUM[1][NSTAGE - 1] * state.yat[1]);
    state.xion[0][1] = 1.0;
    for row in &mut state.xion[1..NATOM] {
        row[1] = 0.0;
        row[2] = 1.0;
    }
    state.z_mean = z_mean;
    state.yz_mean = yz_mean;
    state.p = p;
    state.egas = egas;
    if state.lst != 0 {
        state.pt = pt;
        state.et = et;
        state.ppl = ppl;
        state.epl = epl;
    }
    DegOut {
        psi,
        ye,
        p,
        egas,
        pt,
        et,
        ppl,
        epl,
    }
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn eval_saha(
    state: &mut EosState,
    pl: f64,
    tp: f64,
    rtp: f64,
    tp_sqrt: f64,
    rnbar: f64,
    xyza: f64,
) -> Result<(), StellaError> {
    let dsaha = log_rn(C_SAHA * tp_sqrt * rnbar);
    let mut egas = 0.0;
    let (mut pt, mut et, mut ppl, mut epl) = (0.0, 0.0, 0.0, 0.0);

    let mut ad = [[0.0_f64; NSTAGE]; NATOM];
    let mut ar = [[0.0_f64; NSTAGE]; NATOM];
    let mut yal = [0.0_f64; NATOM];
    let mut yalx = [0.0_f64; NATOM];
    let mut xasaha = [0.0_f64; NATOM];
    let mut yasaha = [0.0_f64; NATOM];
    let mut al = [0.0_f64; NATOM];
    let mut ald_t = [0.0_f64; NATOM];
    let mut sig_yal = [0.0_f64; NATOM];
    let mut jmin = [0_usize; NATOM];
    let mut jmax = [0_usize; NATOM];

    let mut asum = 0.0;
    for i in 0..NATOM {
        ad[i][0] =
            exp_rn(dsaha - SAHAANDD_PION[i][0] * rtp + SAHAANDD_GWGL[i][0]);
        asum += ad[i][0] * state.yat[i];
    }

    let low;
    let mut xe;
    let mut rxe;
    if asum < EPSLOW {
        low = true;
        xe = asum.sqrt();
        state.xe_low = xe;
        rxe = 1.0 / xe.max(XEFLO);
    } else {
        low = false;
        jmin[0] = 0;
        jmax[0] = 1;
        let sqrt_epslow = EPSLOW.sqrt();
        let ln_floor = -3.0e2 * log_rn(10.0);
        for i in 1..NATOM {
            let zn_i = usize::try_from(ZN[i]).unwrap_or(1);
            let mut j = 1_usize;
            while ad[i][j - 1] > 1.0 / XIFLO && j < zn_i {
                j += 1;
                ad[i][j - 1] = exp_rn(
                    dsaha - SAHAANDD_PION[i][j - 1] * rtp
                        + SAHAANDD_GWGL[i][j - 1],
                );
            }
            jmin[i] = j - 1;
            if j == zn_i || ad[i][j - 1] < XIFLO * sqrt_epslow {
                jmax[i] = j;
            } else {
                let mut ad_fact = ad[i][j - 1];
                while ad_fact > XIFLO * sqrt_epslow && j < zn_i {
                    j += 1;
                    let ad_ln = dsaha - SAHAANDD_PION[i][j - 1] * rtp
                        + SAHAANDD_GWGL[i][j - 1];
                    ad_fact =
                        if ad_ln > ln_floor { exp_rn(ad_ln) } else { 0.0 };
                    ad[i][j - 1] = ad[i][j - 2] * ad_fact;
                }
                jmax[i] = if ad_fact < XIFLO * sqrt_epslow {
                    j - 1
                } else {
                    zn_i
                };
            }
        }
        xe = state.chem.max(sqrt_epslow);
        rxe = 1.0 / xe;
    }

    let mut nit = 0_i32;
    let mut v = 0.0;
    if !low {
        let mut rxe_old = 0.0;
        while (rxe_old - rxe).abs() > EPSURS * rxe && nit < 64 {
            rxe_old = rxe;
            let mut u = 0.0;
            v = 0.0;
            for i in 0..NATOM {
                let mut alpha = 0.0;
                for j in (jmin[i] + 1)..=jmax[i] {
                    let dj = j - jmin[i];
                    let dj_i32 = i32::try_from(dj).unwrap_or(i32::MAX);
                    let dj_f64 = f64::from(u32::try_from(dj).unwrap_or(0));
                    if powi_f90(rxe, dj_i32) > HUGE_VAL {
                        rxe = pow_rn(HUGE_VAL, 1.0 / dj_f64);
                    }
                    let val = ad[i][j - 1] * powi_f90(rxe, dj_i32);
                    ar[i][j - 1] = val;
                    alpha += val;
                }
                alpha = 1.0 / (1.0 + alpha);
                al[i] = alpha;
                let j0 = f64::from(u32::try_from(jmin[i]).unwrap_or(0));
                let mut xa = j0 * alpha;
                let mut ya = (j0 * j0) * alpha;
                for j in (jmin[i] + 1)..=jmax[i] {
                    let jf = f64::from(u32::try_from(j).unwrap_or(0));
                    let arj = jf * ar[i][j - 1] * alpha;
                    xa += arj;
                    ya += jf * arj;
                }
                yal[i] = state.yat[i] * alpha;
                xasaha[i] = xa;
                yasaha[i] = ya;
                yalx[i] = state.yat[i] * xa;
                u += yalx[i];
                v += state.yat[i] * (ya - xa * xa);
            }
            rxe = ((rxe_old * v + 1.0) / (v + u)).abs();
            nit += 1;
        }
        if nit >= 64 {
            return Err(StellaError::Convergence(format!(
                "Iterations in SAHAandd fail to converge: Tp={tp}, Pl={pl}, Rxeold={rxe_old}, Rxe={rxe}"
            )));
        }
        xe = 1.0 / rxe;
    }
    xe = xe.max(XEFLO);

    let mut z_mean = 0.0;
    if low {
        for i in 0..NATOM {
            let zn_i = usize::try_from(ZN[i]).unwrap_or(1);
            state.xion[i][1] = ad[i][0] * rxe;
            state.xion[i][0] = 1.0 - state.xion[i][1];
            state.xion[i][2..=zn_i].fill(0.0);
            z_mean += state.yat[i] * state.xion[i][1];
        }
    } else {
        for i in 0..NATOM {
            let zn_i = usize::try_from(ZN[i]).unwrap_or(1);
            let mut sumx = 0.0;
            let mut zsum = 0.0;
            state.xion[i][..jmin[i]].fill(0.0);
            state.xion[i][(jmax[i] + 1)..=zn_i].fill(0.0);
            for j in (jmin[i] + 1)..=jmax[i] {
                let x = ar[i][j - 1] * al[i];
                state.xion[i][j] = x;
                sumx += x;
                let jf = f64::from(u32::try_from(j).unwrap_or(0));
                zsum += (jf * jf) * x;
            }
            state.xion[i][jmin[i]] = al[i];
            sumx += al[i];
            let j0 = f64::from(u32::try_from(jmin[i]).unwrap_or(0));
            zsum += (j0 * j0) * al[i];
            if (sumx - 1.0).abs() > EPSURS {
                return Err(StellaError::SumCheck(format!(
                    "sum(xion) in Saha for {} = {sumx}",
                    CHAMES[i]
                )));
            }
            z_mean += state.yat[i] * zsum;
        }
    }
    z_mean *= rxe;

    let p = CRGAS * (xyza + xe) * pl * tp;
    let wegas = if low {
        let mut w = 0.0;
        for i in 0..NATOM {
            w += ad[i][0] * SAHAANDD_PSUM[i][0] * state.yat[i] * rxe;
        }
        w
    } else {
        let mut w_tot = 0.0;
        for i in 0..NATOM {
            let mut w = if jmin[i] == 0 {
                0.0
            } else {
                SAHAANDD_PSUM[i][jmin[i] - 1] * yal[i]
            };
            for j in (jmin[i] + 1)..=jmax[i] {
                w += SAHAANDD_PSUM[i][j - 1] * ar[i][j - 1] * yal[i];
            }
            w_tot += w;
            sig_yal[i] = w;
        }
        w_tot
    };
    egas += CRGAS * (1.5 * (xyza + xe) * tp + wegas);

    if state.lst != 0 {
        let (xet, xepl, mut zmt, mut zmpl);
        if low {
            let mut yadd_t = 0.0;
            for i in 0..NATOM {
                let yad = state.yat[i] * ad[i][0];
                yadd_t += yad * (1.5 + SAHAANDD_PSUM[i][0] * rtp);
            }
            xet = 0.5 * yadd_t * (rxe * rtp);
            xepl = 0.5 * asum * rxe - xe;
            let xetl = xet * rxe;
            zmt = (yadd_t * rtp - asum * xetl) * (rxe * rxe) - z_mean * xetl;
            if zmt < 0.0 {
                zmt = 0.0;
            }
            zmpl =
                -(rxe * rxe) * (1.0 + rxe * xepl) * asum - z_mean * rxe * xepl;
            if zmpl > 0.0 {
                zmpl = 0.0;
            }
            let mut det = 0.0;
            let mut depl = 0.0;
            for i in 0..NATOM {
                let term =
                    state.yat[i] * (ad[i][0] * rxe) * SAHAANDD_PSUM[i][0];
                det += term * ((1.5 + SAHAANDD_PSUM[i][0] * rtp) * rtp - xetl);
                depl += term;
            }
            et += CRGAS * (1.5 * (xyza + xe + tp * xet) + det);
            epl += CRGAS * (1.5 * tp * xepl - depl * (xepl * rxe + 1.0));
        } else {
            let mut dgt = 0.0;
            zmt = 0.0;
            let mut dzm_xe = 0.0;
            for i in 0..NATOM {
                let mut alp_t = 0.0;
                let mut xsaha_t = 0.0;
                let mut ysaha_t = 0.0;
                let mut sarj = 0.0;
                let mut sarjj2 = 0.0;
                let pmin = if jmin[i] == 0 {
                    0.0
                } else {
                    SAHAANDD_PSUM[i][jmin[i] - 1]
                };
                let j0 = f64::from(u32::try_from(jmin[i]).unwrap_or(0));
                for j in (jmin[i] + 1)..=jmax[i] {
                    let jf = f64::from(u32::try_from(j).unwrap_or(0));
                    let arj = (jf - j0) * ar[i][j - 1];
                    sarj += arj;
                    sarjj2 += (jf * jf) * arj;
                    let alt = 1.5 * arj
                        + (SAHAANDD_PSUM[i][j - 1] - pmin) * rtp * ar[i][j - 1];
                    alp_t += alt;
                    xsaha_t += alt * jf;
                    ysaha_t += alt * (jf * jf);
                }
                alp_t *= rtp;
                xsaha_t *= rtp;
                ysaha_t *= rtp;
                dgt = (dgt + yal[i] * xsaha_t) - yalx[i] * (alp_t * al[i]);
                zmt = (zmt + yal[i] * ysaha_t) - yal[i] * yasaha[i] * alp_t;
                dzm_xe = (dzm_xe + (state.yat[i] * yasaha[i]) * (sarj * al[i]))
                    - yal[i] * sarjj2;
                ald_t[i] = alp_t;
            }
            xet = dgt / (v * rxe + 1.0);
            xepl = -v / (v * rxe + 1.0);
            let xetl = xet * rxe;
            zmt = rxe * (zmt + xetl * dzm_xe) - z_mean * xetl;
            if zmt < 0.0 {
                zmt = 0.0;
            }
            zmpl = rxe * (1.0 + rxe * xepl) * dzm_xe - z_mean * rxe * xepl;
            if zmpl > 0.0 {
                zmpl = 0.0;
            }
            let mut det = 0.0;
            let mut depl = 0.0;
            for i in 0..NATOM {
                let mut sigm_t = 0.0;
                let mut signe = 0.0;
                let pmin = if jmin[i] == 0 {
                    0.0
                } else {
                    SAHAANDD_PSUM[i][jmin[i] - 1]
                };
                let j0 = f64::from(u32::try_from(jmin[i]).unwrap_or(0));
                for j in (jmin[i] + 1)..=jmax[i] {
                    let jf = f64::from(u32::try_from(j).unwrap_or(0));
                    let ps = SAHAANDD_PSUM[i][j - 1];
                    sigm_t += ps
                        * ar[i][j - 1]
                        * ((1.5 * (jf - j0) + (ps - pmin) * rtp) * rtp
                            - (jf - j0) * xetl);
                    signe += (jf - j0) * ar[i][j - 1] * ps;
                }
                det = (det + yal[i] * sigm_t)
                    - sig_yal[i] * (ald_t[i] * al[i] - xetl * (xasaha[i] - j0));
                depl = (depl + yal[i] * signe) - sig_yal[i] * (xasaha[i] - j0);
            }
            et += CRGAS * (1.5 * (xyza + xe + tp * xet) + det);
            epl += CRGAS * (1.5 * tp * xepl - depl * (xepl * rxe + 1.0));
        }
        ppl += CRGAS * (xyza + xe + xepl) * tp;
        pt += CRGAS * (xyza + xe + tp * xet) * pl;
        state.xet = xet;
        state.xepl = xepl;
        state.zmt = zmt;
        state.zmpl = zmpl;
        state.pt = pt;
        state.et = et;
        state.ppl = ppl;
        state.epl = epl;
    }

    state.z_mean = z_mean;
    state.xe = xe;
    state.chem = xe;
    state.p = p;
    state.egas = egas;
    state.nit = nit;
    state.low = low;
    Ok(())
}

/// Evaluate the multi-stage Saha + degeneracy equation of state matching
/// `SUBROUTINE URSOS` (`stella/src/sahaandd.f:1-574`).
///
/// # Errors
/// Returns [`StellaError::Convergence`] if Newton iteration fails to converge,
/// or [`StellaError::SumCheck`] if ionization fractions fail normalization.
pub fn ursos(state: &mut EosState) -> Result<(), StellaError> {
    let pl = state.pl;
    let tp = state.tp;
    let rpl = 1.0 / pl;
    let rtp = 1.0 / tp;
    let tp_sqrt = tp * tp.sqrt();
    let rnbar = rpl * (1.0 / C_AV_D);
    let mut yz = 0.0;
    for &y in &state.yat[2..NATOM] {
        yz += y;
    }
    let xyza = yz + state.yat[0] + state.yat[1];

    state.tp_sqrt = tp_sqrt;
    state.xyza = xyza;

    if pl <= DLOW {
        eval_saha(state, pl, tp, rtp, tp_sqrt, rnbar, xyza)?;
        state.psicap = 0.0;
    } else if pl >= DUP {
        let deg = eval_deg(state, pl, rpl, tp, rtp, yz, xyza);
        state.xe = deg.ye;
        state.psicap = deg.psi;
    } else {
        let ww = CWW * log_rn(pl) - CLOW;
        let wd = CWW * rpl;
        let wp = (ww * ww * ww) * (4.0 - 3.0 * ww);
        let deg = eval_deg(state, pl, rpl, tp, rtp, yz, xyza);
        eval_saha(state, pl, tp, rtp, tp_sqrt, rnbar, xyza)?;
        let dw = 12.0 * (ww * ww) * (1.0 - ww) * wd;
        let one_m_wp = 1.0 - wp;
        if state.lst != 0 {
            let d2w = (pl * pl) * 12.0 * ww * (2.0 - 3.0 * ww) * (wd * wd)
                - 12.0 * CWW * (ww * ww) * (1.0 - ww)
                + 24.0 * pl * (ww * ww) * (1.0 - ww) * wd;
            state.pt = deg.pt * wp
                + state.pt * one_m_wp
                + (deg.et - state.et) * (pl * pl) * dw;
            state.et = deg.et * wp + state.et * one_m_wp;
            state.ppl = deg.ppl * wp
                + state.ppl * one_m_wp
                + (deg.p - state.p) * dw
                + (deg.epl - state.epl) * pl * dw
                + (deg.egas - state.egas) * d2w;
            state.epl = deg.epl * wp
                + state.epl * one_m_wp
                + (deg.egas - state.egas) * (pl * dw);
            state.zmpl =
                state.zmpl * one_m_wp + (ZF - state.z_mean) * (pl * dw);
            state.zmt *= one_m_wp;
            state.yzmpl =
                state.yzmpl * one_m_wp + (yz - state.yz_mean) * (pl * dw);
            state.yzmt *= one_m_wp;
        }
        state.p = deg.p * wp
            + state.p * one_m_wp
            + (deg.egas - state.egas) * (pl * pl) * dw;
        state.egas = deg.egas * wp + state.egas * one_m_wp;
        state.z_mean = ZF * wp + state.z_mean * one_m_wp;
        state.yz_mean = yz * wp + state.yz_mean * one_m_wp;
        state.xe = deg.ye * wp + state.xe * one_m_wp;
        state.psicap = deg.psi * wp;
    }

    if state.rad_p {
        let tp2 = tp * tp;
        let tp3 = tp2 * tp;
        let tp4 = tp2 * tp2;
        state.p += (RADC * tp4) * TRET;
        state.egas += (RADC * tp4) * rpl;
        if state.lst != 0 {
            state.pt += 4.0 * (RADC * tp3) * TRET;
            state.et += 4.0 * (RADC * tp3) * rpl;
            state.epl -= (RADC * tp4) * rpl;
        }
    }
    if state.lst != 0 {
        state.dpe = (state.epl + tp * state.pt * rpl) * (pl / state.p) - 1.0;
        let w = (state.pt / state.et) * rpl;
        state.gam = (pl * state.ppl + w * (tp * state.pt)) / state.p;
        state.da = w / state.gam;
    }
    Ok(())
}
