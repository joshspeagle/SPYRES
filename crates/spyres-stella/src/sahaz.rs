// SPDX-License-Identifier: GPL-3.0-or-later
//! Two-stage Saha equation of state from `stella/src/sahaz.f:1-435` (`#172`).
//!
//! Uses `spyres_math::crlibm::{exp_rn, log_rn, pow_rn}` for cross-platform
//! reproducible evaluation.

use spyres_math::crlibm::{exp_rn, log_rn, pow_rn};

use crate::constants::{NATOM, NSTAGEZ, RADC};
use crate::error::StellaError;
use crate::saha_tables::{SAHAZ_GWL, SAHAZ_PION, SAHAZ_PSUM, SAHAZ_RGWR};
use crate::state::EosState;

const TRET: f64 = 1.0 / 3.0;
const TRET2: f64 = 2.0 / 3.0;
const EPSURS: f64 = 1.0e-8;
const XEFLO: f64 = 1.0e-20;
const EPSLOW: f64 = 1.0e-20;

const CPSI: f64 = 3.017_694_549_5e-04;
const CPRESS: f64 = 1.003_584_755_6e-04;
const CRGAS: f64 = 8.314_167_812_0e-01;
const C_AV_D: f64 = 6.022_045_000_0e+17;
const C_SAHA: f64 = 1.527_099_301_6e+23;
const DLOW: f64 = 1.0e+05;
const DUP: f64 = 1.0e+08;
const CWW: f64 = 1.447_648_273_0e-01;
const CLOW: f64 = 1.666_666_666_7e+00;
const PIONUP: f64 = 6.315_119_193_1e+00;
const ZF: f64 = 12.0;
const TPZB: f64 = 3.886_807_437_5e+00;
const TPZF: f64 = 1.482_139_953_3e+02;

struct DegOut {
    psi: f64,
    ye: f64,
    p: f64,
    egas: f64,
    pt: f64,
    et: f64,
    ppl: f64,
    epl: f64,
    scap: f64,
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
    let scap =
        state.yat[0] * SAHAZ_RGWR[0][0] + state.yat[1] * SAHAZ_RGWR[1][1] * 4.0;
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
        state.scap_t = 0.0;
        state.scap_pl = 0.0;
    }
    egas += CRGAS
        * (yz * pot_int
            + SAHAZ_PSUM[0][0] * state.yat[0]
            + SAHAZ_PSUM[1][NSTAGEZ - 1] * state.yat[1]);
    state.xion_z[0][0] = 1.0;
    for row in &mut state.xion_z[1..NATOM] {
        row[0] = 0.0;
        row[1] = 1.0;
    }
    state.z_mean = z_mean;
    state.yz_mean = yz_mean;
    state.scap = scap;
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
        scap,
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
    yz: f64,
    xyza: f64,
) -> Result<(), StellaError> {
    let dsaha = log_rn(C_SAHA * tp_sqrt * rnbar);
    let dlpot = dsaha + 1.0;

    let (z_mean, yz_mean, xe_zm, mut egas, mut pt, mut et, mut ppl, mut epl);
    let (zmt, wzmt, zmpl, wzmpl, xe_zmt, xe_zmpl);
    // Under `-fno-automatic` (`stella/obj/f90StellaGF.mak:176-185`), `PotZM`
    // (`sahaz.f:71,95,97`) starts at `0.0` once at startup and persists across
    // calls when `(Tp*DLPOT)*(1+epsurs) >= Tpzf`.
    if tp * dlpot > TPZB {
        if (tp * dlpot) * (1.0 + EPSURS) < TPZF {
            z_mean = ZF * (tp * dlpot - TPZB) / (TPZF - TPZB);
            state.sahaz_pot_zm = (TPZF - TPZB) * z_mean / ZF + TPZB;
            let pot_int =
                (TPZF - TPZB) * (z_mean * z_mean) / (2.0 * ZF) + TPZB * z_mean;
            if state.lst != 0 {
                zmt = ZF * (dlpot + 1.5) / (TPZF - TPZB);
                zmpl = -ZF * tp / (TPZF - TPZB);
                wzmt = zmt / (ZF - z_mean);
                wzmpl = zmpl / (ZF - z_mean);
                xe_zmt = yz * zmt;
                xe_zmpl = zmpl * yz;
            } else {
                zmt = 0.0;
                wzmt = 0.0;
                zmpl = 0.0;
                wzmpl = 0.0;
                xe_zmt = 0.0;
                xe_zmpl = 0.0;
            }
            xe_zm = z_mean * yz;
            egas = CRGAS * yz * pot_int;
        } else {
            z_mean = ZF;
            let pot_int = (0.5 * ZF) * (TPZF + TPZB);
            zmt = 0.0;
            wzmt = 0.0;
            zmpl = 0.0;
            wzmpl = 0.0;
            xe_zmt = 0.0;
            xe_zmpl = 0.0;
            xe_zm = z_mean * yz;
            egas = CRGAS * yz * pot_int;
        }
        if state.lst != 0 {
            pt = 0.0;
            et = CRGAS * xe_zmt * state.sahaz_pot_zm;
            ppl = 0.0;
            epl = CRGAS * xe_zmpl * state.sahaz_pot_zm;
        } else {
            pt = 0.0;
            et = 0.0;
            ppl = 0.0;
            epl = 0.0;
        }
        yz_mean = xe_zm / ZF;
    } else {
        z_mean = 0.0;
        yz_mean = 0.0;
        xe_zm = 0.0;
        egas = 0.0;
        xe_zmt = 0.0;
        zmt = 0.0;
        wzmt = 0.0;
        xe_zmpl = 0.0;
        zmpl = 0.0;
        wzmpl = 0.0;
        pt = 0.0;
        et = 0.0;
        ppl = 0.0;
        epl = 0.0;
    }

    let mut ad1 = [0.0_f64; NATOM];
    let mut ad2 = [0.0_f64; NATOM];
    let mut ar1 = [0.0_f64; NATOM];
    let mut ar2 = [0.0_f64; NATOM];
    let mut al = [0.0_f64; NATOM];
    let mut yal = [0.0_f64; NATOM];
    let mut yaldz = [0.0_f64; NATOM];
    let mut ald_t = [0.0_f64; NATOM];
    let mut sig_yal = [0.0_f64; NATOM];

    let mut asum = 0.0;
    let mut low = false;
    let mut high = false;
    let mut xe;
    let mut rxe = 0.0;
    let mut u = 0.0;
    let mut v = 0.0;

    if ZF - z_mean > EPSURS * ZF {
        if exp_rn(dsaha - PIONUP * rtp) * EPSURS > 1.0 {
            high = true;
            xe = xe_zm + state.yat[0];
            let nstagez_f64 = f64::from(u32::try_from(NSTAGEZ).unwrap_or(0));
            for &y in &state.yat[1..NATOM] {
                xe += nstagez_f64 * y;
            }
        } else {
            for i in 0..NATOM {
                ad1[i] =
                    exp_rn(dsaha - SAHAZ_PION[i][0] * rtp + SAHAZ_GWL[i][0]);
                asum += ad1[i] * state.yat[i];
            }
            if asum < EPSLOW {
                low = true;
                xe = asum.sqrt();
                state.xe_low = xe;
            } else {
                xe = state.chem;
                for i in 1..NATOM {
                    ad2[i] = ad1[i]
                        * exp_rn(
                            dsaha - SAHAZ_PION[i][1] * rtp + SAHAZ_GWL[i][1],
                        );
                }
            }
            rxe = 1.0 / xe.max(XEFLO);
        }
    } else {
        high = true;
        xe = state.yat[0] + xe_zm;
        for &y in &state.yat[1..NATOM] {
            xe += 2.0 * y;
        }
        state.scap = state.yat[0] * SAHAZ_RGWR[0][0]
            + state.yat[1] * SAHAZ_RGWR[1][1] * 4.0;
        state.scap_t = 0.0;
        state.scap_pl = 0.0;
    }

    let mut nit = 0_i32;
    if !low && !high {
        let mut rxe_old = 0.0;
        while (rxe_old - rxe).abs() > EPSURS * rxe && nit < 64 {
            rxe_old = rxe;
            ar1[0] = ad1[0] * rxe;
            let alpha0 = 1.0 / (1.0 + ar1[0]);
            yal[0] = state.yat[0] * alpha0;
            al[0] = alpha0;
            let eta0 = ar1[0] * alpha0;
            u = state.yat[0] * eta0;
            yaldz[0] = u;
            v = u - u * eta0;
            for i in 1..NATOM {
                ar1[i] = ad1[i] * rxe;
                ar2[i] = (ad2[i] * rxe) * rxe;
                let alpha = 1.0 / (1.0 + ar2[i] + ar1[i]);
                al[i] = alpha;
                yal[i] = state.yat[i] * alpha;
                let dzeta = 2.0 * ar2[i] + ar1[i];
                let eta = 2.0 * ar2[i] + dzeta;
                yaldz[i] = yal[i] * dzeta;
                u += yaldz[i];
                v += yal[i] * (eta - dzeta * (dzeta * alpha));
            }
            rxe = ((rxe_old * v + 1.0) / (v + u + xe_zm)).abs();
            nit += 1;
        }
        if nit >= 64 {
            return Err(StellaError::Convergence(format!(
                "Iterations in SAHAZ fail to converge: Tp={tp}, Pl={pl}, Rxeold={rxe_old}, Rxe={rxe}"
            )));
        }
        xe = 1.0 / rxe;
    }
    xe = xe.max(XEFLO);

    let mut scap_zz = 0.0;
    let scap = if high {
        state.xion_z[0][0] = 1.0;
        state.xion_z[1][0] = 0.0;
        state.xion_z[1][1] = 1.0;
        let mut sc = state.yat[0] * SAHAZ_RGWR[0][0]
            + state.yat[1] * SAHAZ_RGWR[1][1] * 4.0;
        for i in 2..NATOM {
            scap_zz +=
                state.yat[i] * (1.0 - z_mean / ZF) * SAHAZ_RGWR[i][1] * 4.0;
            state.xion_z[i][0] = 0.0;
            state.xion_z[i][1] = 1.0;
        }
        sc += scap_zz;
        sc
    } else if low {
        state.xion_z[0][0] = ad1[0] * rxe;
        let mut sc = 0.0;
        for i in 0..NATOM {
            sc += state.yat[i] * ad1[i] * SAHAZ_RGWR[i][0];
            state.xion_z[i][0] = ad1[i] * rxe;
            state.xion_z[i][1] = 0.0;
        }
        sc * rxe
    } else {
        state.xion_z[0][0] = ar1[0] * al[0];
        state.xion_z[1][0] = ar1[1] * al[1];
        state.xion_z[1][1] = ar2[1] * al[1];
        let mut sc = yal[0] * ar1[0] * SAHAZ_RGWR[0][0]
            + yal[1]
                * (ar1[1] * SAHAZ_RGWR[1][0] + ar2[1] * SAHAZ_RGWR[1][1] * 4.0);
        for i in 2..NATOM {
            scap_zz += yal[i]
                * (1.0 - z_mean / ZF)
                * (ar1[i] * SAHAZ_RGWR[i][0] + ar2[i] * SAHAZ_RGWR[i][1] * 4.0);
            state.xion_z[i][0] = ar1[i] * al[i];
            state.xion_z[i][1] = ar2[i] * al[i];
        }
        sc += scap_zz;
        sc
    };

    let p = CRGAS * (xyza + xe) * pl * tp;
    let wegas = if low {
        let mut w = 0.0;
        for i in 0..NATOM {
            w += ad1[i] * SAHAZ_PSUM[i][0] * state.yat[i] * rxe;
        }
        w
    } else if high {
        let mut w =
            SAHAZ_PSUM[0][0] * state.yat[0] + SAHAZ_PSUM[1][1] * state.yat[1];
        let mut ezz = 0.0;
        for i in 2..NATOM {
            ezz += SAHAZ_PSUM[i][1] * state.yat[i];
        }
        w += ezz;
        w
    } else {
        let mut w_tot = SAHAZ_PSUM[0][0] * ar1[0] * yal[0];
        sig_yal[0] = w_tot;
        for i in 1..NATOM {
            let w = (SAHAZ_PSUM[i][1] * ar2[i] + SAHAZ_PSUM[i][0] * ar1[i])
                * yal[i];
            w_tot += w;
            sig_yal[i] = w;
        }
        w_tot
    };
    egas += CRGAS * (1.5 * (xyza + xe) * tp + wegas);

    if state.lst != 0 {
        let (xet, xepl, scap_t, scap_pl);
        if high {
            xet = xe_zmt;
            xepl = xe_zmpl;
            et += CRGAS * (1.5 * (xyza + xe + tp * xet));
            epl += CRGAS * (1.5 * tp * xepl);
            scap_t = -scap_zz * wzmt;
            scap_pl = -scap_zz * wzmpl;
        } else if low {
            let mut xet_acc = 0.0;
            for i in 0..NATOM {
                xet_acc +=
                    state.yat[i] * (1.5 + SAHAZ_PSUM[i][0] * rtp) * ad1[i];
            }
            xet = 0.5 * xet_acc * (rxe * rtp);
            xepl = 0.5 * asum * rxe - xe;
            let xetl = xet * rxe;
            let mut det = 0.0;
            let mut depl = 0.0;
            let mut sct = 0.0;
            let mut scpl = 0.0;
            for i in 0..NATOM {
                let term = state.yat[i] * (ad1[i] * rxe);
                let dt_term = (1.5 + SAHAZ_PSUM[i][0] * rtp) * rtp - xetl;
                det += term * SAHAZ_PSUM[i][0] * dt_term;
                depl += term * SAHAZ_PSUM[i][0];
                sct += term * SAHAZ_RGWR[i][0] * dt_term;
                scpl -= term * SAHAZ_RGWR[i][0];
            }
            et += CRGAS * (1.5 * (xyza + xe + tp * xet) + det);
            epl += CRGAS * (1.5 * tp * xepl - depl * (xepl * rxe + 1.0));
            scap_t = sct;
            scap_pl = scpl * (xepl * rxe + 1.0);
        } else {
            let alp_t0 = (1.5 + SAHAZ_PSUM[0][0] * rtp) * ar1[0] * rtp;
            let mut dgt = (state.yat[0] - yaldz[0]) * alp_t0 * al[0] + xe_zmt;
            ald_t[0] = alp_t0;
            for i in 1..NATOM {
                let t2 = (3.0 + SAHAZ_PSUM[i][1] * rtp) * ar2[i];
                let t1 = (1.5 + SAHAZ_PSUM[i][0] * rtp) * ar1[i];
                let alp_t = (t2 + t1) * rtp;
                let dz_t = (2.0 * t2 + t1) * rtp;
                dgt += yal[i] * dz_t - yaldz[i] * alp_t * al[i];
                ald_t[i] = alp_t;
            }
            xet = dgt / (v * rxe + 1.0);
            xepl = (u + xe_zm + xe_zmpl) / (v * rxe + 1.0) - xe;
            let xetl = xet * rxe;
            let sigm_t0 = (ald_t[0] - xetl * ar1[0]) * SAHAZ_PSUM[0][0];
            let mut det = yal[0] * sigm_t0
                - sig_yal[0] * (ald_t[0] - xetl * ar1[0]) * al[0];
            let signe0 = ar1[0] * SAHAZ_PSUM[0][0];
            let mut depl = yal[0] * signe0 - sig_yal[0] * ar1[0] * al[0];
            let mut sct = yal[0]
                * SAHAZ_RGWR[0][0]
                * (ald_t[0]
                    - ar1[0] * ((ald_t[0] - xetl * ar1[0]) * al[0] + xetl));
            let mut scpl =
                yal[0] * SAHAZ_RGWR[0][0] * ar1[0] * (ar1[0] * al[0] - 1.0);
            for i in 1..NATOM {
                let t2 = (3.0 + SAHAZ_PSUM[i][1] * rtp) * ar2[i];
                let t1 = (1.5 + SAHAZ_PSUM[i][0] * rtp) * ar1[i];
                let sigm_t = (SAHAZ_PSUM[i][1] * ar2[i])
                    * ((3.0 + SAHAZ_PSUM[i][1] * rtp) * rtp - 2.0 * xetl)
                    + (SAHAZ_PSUM[i][0] * ar1[i])
                        * ((1.5 + SAHAZ_PSUM[i][0] * rtp) * rtp - xetl);
                let g12 =
                    ar1[i] * SAHAZ_RGWR[i][0] + ar2[i] * SAHAZ_RGWR[i][1] * 4.0;
                let g18 =
                    ar1[i] * SAHAZ_RGWR[i][0] + ar2[i] * SAHAZ_RGWR[i][1] * 8.0;
                let d_al = ald_t[i] - xetl * (2.0 * ar2[i] + ar1[i]);
                sct += yal[i]
                    * ((t2 * SAHAZ_RGWR[i][1] * 4.0 + t1 * SAHAZ_RGWR[i][0])
                        * rtp
                        - g12 * d_al * al[i]
                        - xetl * g18);
                det += yal[i] * sigm_t - sig_yal[i] * d_al * al[i];
                let signe =
                    2.0 * ar2[i] * SAHAZ_PSUM[i][1] + ar1[i] * SAHAZ_PSUM[i][0];
                depl += yal[i] * signe
                    - sig_yal[i] * (2.0 * ar2[i] + ar1[i]) * al[i];
                scpl += yal[i] * ((2.0 * ar2[i] + ar1[i]) * al[i] * g12 - g18);
            }
            et += CRGAS * (1.5 * (xyza + xe + tp * xet) + det);
            epl += CRGAS * (1.5 * tp * xepl - depl * (xepl * rxe + 1.0));
            scap_t = sct - scap_zz * wzmt;
            scap_pl = scpl * (xepl * rxe + 1.0) - scap_zz * wzmpl;
        }
        ppl += CRGAS * (xyza + xe + xepl) * tp;
        pt += CRGAS * (xyza + xe + tp * xet) * pl;
        state.xet = xet;
        state.xepl = xepl;
        state.scap_t = scap_t;
        state.scap_pl = scap_pl;
        state.zmt = zmt;
        state.zmpl = zmpl;
        state.yzmt = xe_zmt / ZF;
        state.yzmpl = xe_zmpl / ZF;
        state.pt = pt;
        state.et = et;
        state.ppl = ppl;
        state.epl = epl;
    }

    state.z_mean = z_mean;
    state.yz_mean = yz_mean;
    state.xe = xe;
    state.chem = xe;
    state.scap = scap;
    state.p = p;
    state.egas = egas;
    state.nit = nit;
    state.low = low;
    state.high = high;
    Ok(())
}

/// Evaluate the two-stage Saha + degeneracy equation of state matching
/// `SUBROUTINE URSOSZ` (`stella/src/sahaz.f:1-435`).
///
/// # Errors
/// Returns [`StellaError::Convergence`] if Newton iteration reaches 64 steps.
pub fn ursosz(state: &mut EosState) -> Result<(), StellaError> {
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
        eval_saha(state, pl, tp, rtp, tp_sqrt, rnbar, yz, xyza)?;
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
        eval_saha(state, pl, tp, rtp, tp_sqrt, rnbar, yz, xyza)?;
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
            state.scap_pl =
                state.scap_pl * one_m_wp + (deg.scap - state.scap) * (pl * dw);
            state.scap_t *= one_m_wp;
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
        state.scap = deg.scap * wp + state.scap * one_m_wp;
        state.z_mean = ZF * wp + state.z_mean * one_m_wp;
        state.yz_mean = yz * wp + state.yz_mean * one_m_wp;
        state.xe = deg.ye * wp + state.xe * one_m_wp;
        state.psicap = deg.psi * wp;
    }

    if state.rad_p {
        let tp3 = tp * tp * tp;
        let tp4 = tp3 * tp;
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
