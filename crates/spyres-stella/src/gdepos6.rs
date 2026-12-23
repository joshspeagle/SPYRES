#![allow(
    clippy::cast_possible_truncation,
    clippy::manual_midpoint,
    clippy::missing_panics_doc
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Gamma-ray deposition ray-tracing solver from
//! `stella/strad/gdepos6.f:1-380` (`#172`). Hardcoded `Ngamma = 2` and `tauz`
//! update ordering are tracked in `#2177`.

use spyres_math::glibc::{exp as exp_rn, log as log_rn};

use crate::constants::{MZON, NATOM, URHO};
use crate::error::StellaError;
use crate::strad_state::{StradState, NFRGAM, NP};

const CAPGAM: f64 = 5.0e-02;

/// Port of `SUBROUTINE Gdepos` (`stella/strad/gdepos6.f:1-380`).
///
/// # Errors
/// Returns [`StellaError::UpstreamStop`] if `KNadap == 2 || KNadap == 3`
/// (upstream `stop 52` at `gdepos6.f:249-252`), and
/// [`StellaError::UpstreamOutOfBounds`] if `Nzon` is outside `1..=MZON` or
/// `Kmnick` exceeds `Nzon` (`#1759`).
#[allow(clippy::too_many_lines)]
pub fn gdepos(state: &mut StradState) -> Result<(), StellaError> {
    let nzon_i32 = state.nzon;
    if !(1..=i32::try_from(MZON).expect("MZON fits i32")).contains(&nzon_i32) {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "gdepos",
            index: i64::from(nzon_i32),
            issue: "#1759",
            detail: format!(
                "Nzon ({nzon_i32}) outside 1..={MZON} (gdepos6.f:166)"
            ),
        });
    }
    let nzon = usize::try_from(nzon_i32).expect("checked >= 1");
    let kmnick_idx = usize::try_from(state.kmnick.max(1)).expect("max(1) >= 1");
    if kmnick_idx > nzon {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "gdepos",
            index: i64::from(state.kmnick),
            issue: "#1759",
            detail: format!(
                "max(Kmnick, 1) ({kmnick_idx}) > Nzon ({nzon}) (gdepos6.f:178)"
            ),
        });
    }

    let scat_g = state.gdepos_state.scat_g;
    let ngamma: i32 = if state.toldg > 0.0 && state.t > state.toldg * 1.003 {
        for km in 1..=nzon {
            let v2 = state.fjgam[StradState::fjgam_idx(km, 2)];
            state.fjgam[StradState::fjgam_idx(km, 1)] = v2;
        }
        state.toldg = state.tnewg;
        2
    } else {
        state.toldg = state.t;
        2
    };

    let mut dtau = vec![0.0_f64; nzon * (NP + 1)];
    let mut rm = vec![0.0_f64; nzon + 1];
    let mut amu = vec![0.0_f64; (NP + 2) * (nzon + 1)];
    let mut fsdir = vec![0.0_f64; (NP + 2) * nzon];
    let mut kz = [0_usize; NP + 2];
    let mut nmu = vec![0_usize; nzon];
    let mut ye = vec![0.0_f64; nzon];
    let mut hapw = vec![0.0_f64; nzon * NFRGAM];
    let mut hapabw = vec![0.0_f64; nzon * NFRGAM];
    let mut fspl = [0.0_f32; NP + 1];
    let mut ftst = [0.0_f32; NP + 1];

    let amu_idx = |ip: usize, k: usize| -> usize { ip + (NP + 2) * k };
    let fsdir_idx =
        |ip: usize, k1: usize| -> usize { ip + (NP + 2) * (k1 - 1) };
    let dtau_idx = |k1: usize, ip: usize| -> usize { (k1 - 1) + nzon * ip };

    let mut igamma = 2_i32;
    while igamma >= ngamma {
        let homo = if igamma == 1 {
            let mut h_acc = 0.0_f64;
            for km in 0..nzon {
                h_acc += (state.t - state.toldg) * state.uy[km].abs()
                    / state.ry[km]
                    * state.dm[km]
                    / (state.amout - state.amini);
            }
            1.0 + h_acc
        } else {
            1.0
        };

        for k in 1..=nzon {
            let mut y_acc = 0.0_f64;
            for i in 1..=NATOM {
                y_acc += f64::from(state.azdat.zn[i - 1])
                    * state.yabun[StradState::yabun_idx(i, k)];
            }
            ye[k - 1] = y_acc;
        }

        let mut incnd = 0_usize;
        let ur_urho = state.ur * URHO;
        for k in (2..=nzon).rev() {
            let taugam = CAPGAM
                * ye[k - 1]
                * ur_urho
                * state.rho[k - 1]
                * (state.ry[k - 1] - state.ry[k - 2]);
            if taugam > 30.0 && incnd == 0 {
                incnd = k;
            }
        }

        let rout = homo * state.ry[nzon - 1];
        let rcore = homo * state.ry[kmnick_idx - 1];
        let mut npe = 15 * (((rout - rcore) / rout).round() as i32);
        npe = npe.clamp(2, 15);
        state.pray[0] = 0.0;
        state.pray[NP + 1] = rout;
        let dpe = (rout - rcore) / f64::from(npe + 1);
        let dpc = rcore / 15.0;
        for i in 1..=15 {
            state.pray[i] = state.pray[i - 1] + dpc;
        }
        for i in 16..=NP {
            state.pray[i] = state.pray[i - 1] + dpe;
        }

        for k in (incnd + 1)..=nzon {
            if k > 1 {
                rm[k] = 0.5 * homo * (state.ry[k - 1] + state.ry[k - 2]);
            }
            for lfr in 0..NFRGAM {
                let h = CAPGAM * ye[k - 1] * ur_urho;
                hapw[(k - 1) + nzon * lfr] = h;
                hapabw[(k - 1) + nzon * lfr] = h;
            }
        }
        rm[1] = 0.5 * homo * state.ry[0];
        rm[0] = 0.25 * homo * state.ry[0];
        state.needbr = true;

        for lfr in 1..=NFRGAM {
            let knth = incnd;
            let mut klast_s = nzon;
            for ip in (0..=NP).rev() {
                let mut kzer = nzon;
                while state.pray[ip] < rm[kzer] && kzer > knth {
                    kzer -= 1;
                }
                for k in (kzer + 1)..=nzon {
                    let ratio = state.pray[ip] / rm[k];
                    amu[amu_idx(ip, k)] = (1.0 - ratio * ratio).sqrt();
                }
                amu[amu_idx(ip, kzer)] = 0.0;
                let k = kzer;
                if k < klast_s {
                    for ik in (k + 1)..=klast_s {
                        nmu[ik - 1] = ip;
                    }
                    klast_s = k;
                } else if k > 0 {
                    nmu[k - 1] = 15;
                }
                kz[ip] = kzer;
            }

            if state.knadap == 2 || state.knadap == 3 {
                return Err(StellaError::UpstreamStop {
                    routine: "gdepos",
                    code: 52,
                    message: format!(
                        "freqs not geom. progr.!! (KNadap = {}, gdepos6.f:249-252)",
                        state.knadap
                    ),
                });
            }
            state.zerfr = log_rn(state.freqmn[0]) + 1.0 / state.dlognu[0];

            for kpl in ((incnd + 1)..=nzon).rev() {
                for ip in (0..=nmu[kpl - 1]).rev() {
                    let chiab = hapabw[(kpl - 1) + nzon * (lfr - 1)];
                    let chiex = hapw[(kpl - 1) + nzon * (lfr - 1)];
                    let dt = (amu[amu_idx(ip, kpl)] * rm[kpl]
                        - amu[amu_idx(ip, kpl - 1)] * rm[kpl - 1])
                        * chiex
                        * state.rho[kpl - 1];
                    dtau[dtau_idx(kpl, ip)] = dt;
                    let mut fdirsumm = if scat_g && state.nstep > 1 {
                        chiab
                    } else if state.knadap < 0 {
                        state.xnifor[kpl - 1] * (1.0 - exp_rn(-dt / 2.0))
                    } else {
                        1.0 - exp_rn(-dt / 2.0)
                    };
                    let mut tauz = dt / 2.0;
                    let mut k = kpl - 1;
                    while k > kz[ip] {
                        let chiab_k = hapabw[(k - 1) + nzon * (lfr - 1)];
                        let chiex_k = hapw[(k - 1) + nzon * (lfr - 1)];
                        let dtk = (amu[amu_idx(ip, k)] * rm[k]
                            - amu[amu_idx(ip, k - 1)] * rm[k - 1])
                            * chiex_k
                            * state.rho[k - 1];
                        dtau[dtau_idx(k, ip)] = dtk;
                        if scat_g && state.nstep > 1 {
                            fdirsumm += chiab_k;
                        } else if state.knadap < 0 {
                            fdirsumm += state.xnifor[k - 1]
                                * exp_rn(-tauz)
                                * (1.0 - exp_rn(-dtk));
                        } else {
                            fdirsumm += exp_rn(-tauz) * (1.0 - exp_rn(-dtk));
                        }
                        tauz += dtk;
                        k -= 1;
                    }
                    if k == kz[ip] && tauz < 1.0e2 {
                        while tauz < 1.0e2 && k < nzon {
                            k += 1;
                            let chiab_k = hapabw[(k - 1) + nzon * (lfr - 1)];
                            let chiex_k = hapw[(k - 1) + nzon * (lfr - 1)];
                            let dtk = (amu[amu_idx(ip, k)] * rm[k]
                                - amu[amu_idx(ip, k - 1)] * rm[k - 1])
                                * chiex_k
                                * state.rho[k - 1];
                            dtau[dtau_idx(k, ip)] = dtk;
                            // Upstream updates tauz before exp(-tauz) here (gdepos6.f:291-299).
                            if scat_g && state.nstep > 1 {
                                tauz += dtk;
                                fdirsumm += chiab_k;
                            } else if state.knadap < 0 {
                                tauz += dtk;
                                fdirsumm += state.xnifor[k - 1]
                                    * exp_rn(-tauz)
                                    * (1.0 - exp_rn(-dtk));
                            } else {
                                tauz += dtk;
                                fdirsumm +=
                                    exp_rn(-tauz) * (1.0 - exp_rn(-dtk));
                            }
                        }
                    }
                    if kpl > kz[ip] {
                        fsdir[fsdir_idx(ip, kpl)] = fdirsumm;
                    }
                }
            }

            for kpl in (incnd + 1)..=nzon {
                for ip in (0..=nmu[kpl - 1]).rev() {
                    let ki = kpl.max(kz[ip] + 1);
                    let chiab = hapabw[(ki - 1) + nzon * (lfr - 1)];
                    let chiex = hapw[(ki - 1) + nzon * (lfr - 1)];
                    let dt = (amu[amu_idx(ip, ki)] * rm[ki]
                        - amu[amu_idx(ip, ki - 1)] * rm[ki - 1])
                        * chiex
                        * state.rho[ki - 1];
                    dtau[dtau_idx(ki, ip)] = dt;
                    let mut fdirsumm = if scat_g && state.nstep > 1 {
                        chiab
                    } else if state.knadap < 0 {
                        state.xnifor[ki - 1] * (1.0 - exp_rn(-dt / 2.0))
                    } else {
                        1.0 - exp_rn(-dt / 2.0)
                    };
                    let mut tauz = dt / 2.0;
                    let mut k = ki;
                    while k < nzon {
                        k += 1;
                        let chiab_k = hapabw[(k - 1) + nzon * (lfr - 1)];
                        let chiex_k = hapw[(k - 1) + nzon * (lfr - 1)];
                        let dtk = (amu[amu_idx(ip, k)] * rm[k]
                            - amu[amu_idx(ip, k - 1)] * rm[k - 1])
                            * chiex_k
                            * state.rho[k - 1];
                        dtau[dtau_idx(k, ip)] = dtk;
                        if scat_g && state.nstep > 1 {
                            fdirsumm += chiab_k;
                        } else if state.knadap < 0 {
                            fdirsumm += exp_rn(-tauz)
                                * state.xnifor[k - 1]
                                * (1.0 - exp_rn(-dtk));
                        } else {
                            fdirsumm += exp_rn(-tauz) * (1.0 - exp_rn(-dtk));
                        }
                        tauz += dtk;
                    }
                    if kpl > kz[ip] {
                        let idx = fsdir_idx(ip, kpl);
                        fsdir[idx] = (fsdir[idx] + fdirsumm) / 2.0;
                    }
                }
                for ip in 0..=NP {
                    if kpl <= kz[ip] {
                        let prev = ip.saturating_sub(1);
                        ftst[ip] = ftst[prev];
                        fspl[ip] = fspl[prev];
                    }
                }
            }

            for ip in 0..=NP {
                state.fcom[StradState::ray_freq_idx(ip, lfr)] =
                    2.0 * fsdir[fsdir_idx(ip, nzon)];
            }
            for k in 1..=nzon {
                let idx = StradState::fjgam_idx(k, 2);
                if k <= knth {
                    state.fjgam[idx] = if state.knadap < 0 {
                        state.xnifor[k - 1]
                    } else {
                        1.0
                    };
                } else {
                    let mut sum = 0.0_f64;
                    let nmu_k = nmu[k - 1];
                    for isw in (0..nmu_k).rev() {
                        sum += (fsdir[fsdir_idx(isw, k)]
                            + fsdir[fsdir_idx(isw + 1, k)])
                            * (amu[amu_idx(isw, k)] - amu[amu_idx(isw + 1, k)]);
                    }
                    sum += 2.0
                        * fsdir[fsdir_idx(nmu_k, k)]
                        * amu[amu_idx(nmu_k, k)];
                    state.fjgam[idx] = sum * 0.5;
                }
            }
            if state.capture_diag && state.nstep % 900 == 0 {
                state.log_unit4("  K/   FJgam:".to_string());
                let mut line = String::new();
                let mut col = 0usize;
                for k in (incnd + 1)..=nzon {
                    let val = state.fjgam[StradState::fjgam_idx(k, 2)];
                    line.push(' ');
                    line.push_str(&crate::fortran_fmt::fmt_i(
                        i32::try_from(k).expect("fits i32"),
                        3,
                    ));
                    line.push_str("->");
                    line.push_str(&crate::fortran_fmt::fmt_e(val, 9, 2, 1));
                    col += 1;
                    if col == 8 {
                        state.log_unit4(std::mem::take(&mut line));
                        col = 0;
                    }
                }
                if !line.is_empty() {
                    state.log_unit4(line);
                }
            }
        }
        igamma -= 1;
    }

    state.tnewg = state.t;
    Ok(())
}
