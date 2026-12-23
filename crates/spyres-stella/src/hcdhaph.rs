#![allow(clippy::missing_panics_doc, clippy::too_many_lines)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Radial derivative of the interface harmonic opacity `DHaphR` from
//! `stella/strad/hcdhaph.f:1-204` (`#172`).

use spyres_math::glibc::exp as exp_rn;

use crate::constants::{MZON, NATOM, NFREQ};
use crate::error::StellaError;
use crate::hapsepnc::happa;
use crate::sahaandd::ursos;
use crate::strad_state::{StradState, DELTA};

#[inline]
fn harmonic_opacity(
    tp1up4: f64,
    tp2up4: f64,
    hl1: f64,
    hl2: f64,
    t1: f64,
    t2: f64,
) -> f64 {
    let e1 = exp_rn(-t1);
    let e2 = exp_rn(-t2);
    (tp1up4 + tp2up4)
        / ((tp2up4 / hl2) * (1.0 + 1.5 * (e2 + t2 - 1.0) * e1)
            + (tp1up4 / hl1) * (1.0 + 1.5 * (e1 + t1 - 1.0) * e2))
}

/// Port of `SUBROUTINE DHAPH` (`stella/strad/hcdhaph.f:1-204`).
///
/// # Errors
/// Propagates errors from [`ursos`] and [`happa`], and returns
/// [`StellaError::UpstreamOutOfBounds`] if `Ncnd`, `Nzon`, or `Nfrus` produce
/// out-of-range zone or frequency indices (`#1759`).
pub fn dhaph(state: &mut StradState) -> Result<(), StellaError> {
    let nzon_i32 = state.nzon;
    if !(1..=i32::try_from(MZON).expect("MZON fits i32")).contains(&nzon_i32) {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "dhaph",
            index: i64::from(nzon_i32),
            issue: "#1759",
            detail: format!(
                "Nzon ({nzon_i32}) outside 1..={MZON} (hcdhaph.f:102)"
            ),
        });
    }
    if !(0..=i32::try_from(NFREQ).expect("NFREQ fits i32"))
        .contains(&state.nfrus)
    {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "dhaph",
            index: i64::from(state.nfrus),
            issue: "#1759",
            detail: format!(
                "Nfrus ({}) outside 0..={NFREQ} (hcdhaph.f:118)",
                state.nfrus
            ),
        });
    }
    let nzon = usize::try_from(nzon_i32).expect("checked >= 1");
    let nfrus = usize::try_from(state.nfrus).expect("checked >= 0");
    let mzon_i32 = i32::try_from(MZON).expect("MZON fits i32");

    state.eos.rad_p = false;
    let km0 = (state.ncnd + 1).min(mzon_i32 - 1);
    if km0 < 1 || km0 + 1 > nzon_i32 {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "dhaph",
            index: i64::from(km0),
            issue: "#1759",
            detail: format!(
                "Km ({km0}) or Km+1 outside 1..={nzon} (hcdhaph.f:102-108)"
            ),
        });
    }
    let km = usize::try_from(km0).expect("checked >= 1");
    let mut hapl_p1 = [0.0_f64; NFREQ];
    let mut hapl_p2 = [0.0_f64; NFREQ];
    let mut hap_hp = [0.0_f64; NFREQ];

    let r_k = state.fsave[km - 1];
    let r_kp1 = state.fsave[km];
    let deltr = if km == 1 {
        DELTA * (r_kp1 - r_k).min(r_k - state.rce)
    } else {
        DELTA * (r_kp1 - r_k).min(r_k - state.fsave[km - 2])
    };
    let rp = r_k + deltr;
    let rp2 = rp * rp;
    let rp3 = rp2 * rp;
    let r_km1_3 = if km == 1 {
        state.rce * state.rce * state.rce
    } else {
        let rm1 = state.fsave[km - 2];
        rm1 * rm1 * rm1
    };
    state.eos.pl = 3.0 * state.dm[km - 1] / (rp3 - r_km1_3);
    state.eos.tp = state.fsave[2 * nzon + km - 1];
    let t1_2 = state.eos.tp * state.eos.tp;
    let mut tp1up4 = t1_2 * t1_2;
    for i in 1..=NATOM {
        state.eos.yat[i - 1] = state.yabun[StradState::yabun_idx(i, km)];
    }
    ursos(&mut state.eos)?;
    state.kmhap = km0;
    happa(state)?;
    hapl_p1[..nfrus].copy_from_slice(&state.happal[..nfrus]);

    let rk3 = r_k * r_k * r_k;
    state.eos.pl = 3.0 * state.dm[km - 1] / (rk3 - r_km1_3);
    ursos(&mut state.eos)?;
    happa(state)?;
    state.hapl1[..nfrus].copy_from_slice(&state.happal[..nfrus]);

    let rkp1_3 = r_kp1 * r_kp1 * r_kp1;
    state.eos.pl = 3.0 * state.dm[km] / (rkp1_3 - rp3);
    state.eos.tp = state.fsave[2 * nzon + km];
    let t2_2 = state.eos.tp * state.eos.tp;
    let mut tp2up4 = t2_2 * t2_2;
    for i in 1..=NATOM {
        state.eos.yat[i - 1] = state.yabun[StradState::yabun_idx(i, km + 1)];
    }
    ursos(&mut state.eos)?;
    state.kmhap = km0 + 1;
    happa(state)?;
    let dm_sum = state.dm[km - 1] + state.dm[km];
    for l in 0..nfrus {
        hapl_p2[l] = state.happal[l];
        state.tau1[l] = hapl_p1[l] * dm_sum / rp2;
        state.tau2[l] = hapl_p2[l] * dm_sum / rp2;
        hap_hp[l] = harmonic_opacity(
            tp1up4,
            tp2up4,
            hapl_p1[l],
            hapl_p2[l],
            state.tau1[l],
            state.tau2[l],
        );
    }

    state.eos.pl = 3.0 * state.dm[km] / (rkp1_3 - rk3);
    for i in 1..=NATOM {
        state.eos.yat[i - 1] = state.yabun[StradState::yabun_idx(i, km + 1)];
    }
    ursos(&mut state.eos)?;
    happa(state)?;
    let rk2 = r_k * r_k;
    for l in 0..nfrus {
        state.hapl2[l] = state.happal[l];
        state.tau1[l] = state.hapl1[l] * dm_sum / rk2;
        state.tau2[l] = state.hapl2[l] * dm_sum / rk2;
        let hm = harmonic_opacity(
            tp1up4,
            tp2up4,
            state.hapl1[l],
            state.hapl2[l],
            state.tau1[l],
            state.tau2[l],
        );
        state.dhaphr[StradState::km_freq_idx(km, l + 1)] =
            (hap_hp[l] - hm) / deltr;
    }

    for km_i32 in (state.ncnd + 2)..nzon_i32 {
        let k = usize::try_from(km_i32).map_err(|_| {
            StellaError::UpstreamOutOfBounds {
                routine: "dhaph",
                index: i64::from(km_i32),
                issue: "#1759",
                detail: "Km < 2 in DHAPH loop (hcdhaph.f:161-162)".to_string(),
            }
        })?;
        let r_k = state.fsave[k - 1];
        let r_kp1 = state.fsave[k];
        let r_km1 = state.fsave[k - 2];
        let deltr = DELTA * (r_kp1 - r_k).min(r_k - r_km1);
        let rp = r_k + deltr;
        let rp2 = rp * rp;
        let rp3 = rp2 * rp;
        let rk3 = r_k * r_k * r_k;
        let r_km1_3 = r_km1 * r_km1 * r_km1;
        state.eos.pl = 3.0 * state.dm[k - 1] / (rp3 - r_km1_3);
        state.eos.tp = state.fsave[2 * nzon + k - 1];
        tp1up4 = tp2up4;
        ursos(&mut state.eos)?;
        state.kmhap = km_i32;
        happa(state)?;
        hapl_p1[..nfrus].copy_from_slice(&state.happal[..nfrus]);

        if k < MZON {
            let rkp1_3 = r_kp1 * r_kp1 * r_kp1;
            state.eos.pl = 3.0 * state.dm[k] / (rkp1_3 - rp3);
            state.eos.tp = state.fsave[2 * nzon + k];
            let t2_2 = state.eos.tp * state.eos.tp;
            tp2up4 = t2_2 * t2_2;
            for i in 1..=NATOM {
                state.eos.yat[i - 1] =
                    state.yabun[StradState::yabun_idx(i, k + 1)];
            }
            ursos(&mut state.eos)?;
            state.kmhap = km_i32 + 1;
            happa(state)?;
            let dm_sum = state.dm[k - 1] + state.dm[k];
            for l in 0..nfrus {
                hapl_p2[l] = state.happal[l];
                state.tau1[l] = hapl_p1[l] * dm_sum / rp2;
                state.tau2[l] = hapl_p2[l] * dm_sum / rp2;
                hap_hp[l] = harmonic_opacity(
                    tp1up4,
                    tp2up4,
                    hapl_p1[l],
                    hapl_p2[l],
                    state.tau1[l],
                    state.tau2[l],
                );
            }

            state.eos.pl = 3.0 * state.dm[k] / (rkp1_3 - rk3);
            ursos(&mut state.eos)?;
            happa(state)?;
            let rk2 = r_k * r_k;
            for l in 0..nfrus {
                state.hapl1[l] = state.hapl2[l];
                state.hapl2[l] = state.happal[l];
                state.tau1[l] = state.hapl1[l] * dm_sum / rk2;
                state.tau2[l] = state.hapl2[l] * dm_sum / rk2;
                let hm = harmonic_opacity(
                    tp1up4,
                    tp2up4,
                    state.hapl1[l],
                    state.hapl2[l],
                    state.tau1[l],
                    state.tau2[l],
                );
                state.dhaphr[StradState::km_freq_idx(k, l + 1)] =
                    (hap_hp[l] - hm) / deltr;
            }
        }
    }
    Ok(())
}
