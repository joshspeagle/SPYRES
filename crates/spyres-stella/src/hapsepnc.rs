#![allow(
    clippy::cast_possible_truncation,
    clippy::missing_panics_doc,
    clippy::too_many_lines
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Multigroup opacity table interpolation from `stella/src/hapsepnc.f:1-208`
//! (`#172`). Uses `spyres_math::glibc::{exp, log}` to match the MESA 26.4.1
//! `gfortran` `libm.so.6` reference build at 0 ULP.

use spyres_math::glibc::{exp as exp_rn, log as log_rn};

use crate::constants::{MZON, NFREQ, URHO, UTP};
use crate::error::StellaError;
use crate::strad_state::StradState;

const DUST_K: f64 = 1.0e-03;
const TP_DUST: f64 = 0.012;

#[inline]
fn lin_interp(z: f64, tabz1: f64, tabz2: f64, fun1: f64, fun2: f64) -> f64 {
    fun1 - (fun1 - fun2) * ((z - tabz1) / (tabz2 - tabz1))
}

/// Port of `SUBROUTINE HAPPA` (`stella/src/hapsepnc.f:1-208`).
///
/// # Errors
/// Returns [`StellaError::UpstreamStop`] for `|KNadap|` outside `{4, 5, 6}`
/// (upstream `stop 64` at `hapsepnc.f:190-191`), and
/// [`StellaError::UpstreamOutOfBounds`] if `kmhap < 1` (`#1759`).
pub fn happa(state: &mut StradState) -> Result<(), StellaError> {
    if state.kmhap < 1 {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "happa",
            index: i64::from(state.kmhap),
            issue: "#1759",
            detail: "kmhap < 1 yields im <= 0 in Happa (hapsepnc.f:140)"
                .to_string(),
        });
    }
    let mut xx = log_rn(state.eos.pl * URHO);
    let mut yy = log_rn(state.eos.tp * UTP);
    xx = xx.max(state.rho_tab[0]).min(state.rho_tab[13]);
    yy = yy.max(state.tp_tab[0]).min(state.tp_tab[13]);

    let stride = i32::try_from(MZON / 50).expect("fits i32");
    let im_max = i32::try_from(MZON / (MZON / 50)).expect("fits i32");
    let mut im = (state.kmhap - 1) / stride + 1;
    im = im.min(im_max);
    state.im = im;
    let im_u = usize::try_from(im).expect("checked >= 1");

    let mut i = ((xx - state.rho_tab[0])
        / (state.rho_tab[1] - state.rho_tab[0])) as i32
        + 1;
    i = i.clamp(1, 13);
    let mut j = ((yy - state.tp_tab[0]) / (state.tp_tab[1] - state.tp_tab[0]))
        as i32
        + 1;
    j = j.clamp(1, 13);
    let i_u = usize::try_from(i).expect("clamped 1..=13");
    let j_u = usize::try_from(j).expect("clamped 1..=13");

    let abs_kn = state.knadap.abs();
    let ur_urho = state.ur * URHO;
    let dust_term = if state.eos.tp < TP_DUST {
        let dt = TP_DUST - state.eos.tp;
        DUST_K * (dt * dt) * ur_urho
    } else {
        0.0
    };

    for l in 1..=NFREQ {
        let (hbab, hbal, tab00, tab01, tab10, tab11, iis_last) = if abs_kn == 4
            || abs_kn == 5
        {
            let mut fixtab = [0.0_f64; 2];
            let mut fixtsc = [0.0_f64; 2];
            let mut t00 = 0.0_f64;
            let mut t01 = 0.0_f64;
            let mut t10 = 0.0_f64;
            let mut t11 = 0.0_f64;
            for iis in 1..=2 {
                let a00 = f64::from(
                    state.hptabab[StradState::op_index(l, j_u, i_u, im_u, iis)],
                );
                let a01 = f64::from(
                    state.hptabab
                        [StradState::op_index(l, j_u, i_u + 1, im_u, iis)],
                );
                let a10 = f64::from(
                    state.hptabab
                        [StradState::op_index(l, j_u + 1, i_u, im_u, iis)],
                );
                let a11 = f64::from(
                    state.hptabab
                        [StradState::op_index(l, j_u + 1, i_u + 1, im_u, iis)],
                );
                let fx1 = lin_interp(
                    xx,
                    state.rho_tab[i_u - 1],
                    state.rho_tab[i_u],
                    a00,
                    a01,
                );
                let fx2 = lin_interp(
                    xx,
                    state.rho_tab[i_u - 1],
                    state.rho_tab[i_u],
                    a10,
                    a11,
                );
                fixtab[iis - 1] = lin_interp(
                    yy,
                    state.tp_tab[j_u - 1],
                    state.tp_tab[j_u],
                    fx1,
                    fx2,
                );

                t00 = f64::from(
                    state.hptabsc[StradState::op_index(l, j_u, i_u, im_u, iis)],
                );
                t01 = f64::from(
                    state.hptabsc
                        [StradState::op_index(l, j_u, i_u + 1, im_u, iis)],
                );
                t10 = f64::from(
                    state.hptabsc
                        [StradState::op_index(l, j_u + 1, i_u, im_u, iis)],
                );
                t11 = f64::from(
                    state.hptabsc
                        [StradState::op_index(l, j_u + 1, i_u + 1, im_u, iis)],
                );
                let sx1 = lin_interp(
                    xx,
                    state.rho_tab[i_u - 1],
                    state.rho_tab[i_u],
                    t00,
                    t01,
                );
                let sx2 = lin_interp(
                    xx,
                    state.rho_tab[i_u - 1],
                    state.rho_tab[i_u],
                    t10,
                    t11,
                );
                fixtsc[iis - 1] = lin_interp(
                    yy,
                    state.tp_tab[j_u - 1],
                    state.tp_tab[j_u],
                    sx1,
                    sx2,
                );
            }
            let hb = exp_rn(lin_interp(
                state.tdlog,
                state.thaplog1,
                state.thaplog2,
                fixtab[0],
                fixtab[1],
            ));
            let hl = exp_rn(lin_interp(
                state.tdlog,
                state.thaplog1,
                state.thaplog2,
                fixtsc[0],
                fixtsc[1],
            ));
            (hb, hl, t00, t01, t10, t11, 2)
        } else if abs_kn == 6 {
            let iis = 1;
            let a00 = f64::from(
                state.hptabab[StradState::op_index(l, j_u, i_u, im_u, iis)],
            );
            let a01 = f64::from(
                state.hptabab[StradState::op_index(l, j_u, i_u + 1, im_u, iis)],
            );
            let a10 = f64::from(
                state.hptabab[StradState::op_index(l, j_u + 1, i_u, im_u, iis)],
            );
            let a11 = f64::from(
                state.hptabab
                    [StradState::op_index(l, j_u + 1, i_u + 1, im_u, iis)],
            );
            let fx1 = lin_interp(
                xx,
                state.rho_tab[i_u - 1],
                state.rho_tab[i_u],
                a00,
                a01,
            );
            let fx2 = lin_interp(
                xx,
                state.rho_tab[i_u - 1],
                state.rho_tab[i_u],
                a10,
                a11,
            );
            let fixtab = lin_interp(
                yy,
                state.tp_tab[j_u - 1],
                state.tp_tab[j_u],
                fx1,
                fx2,
            );

            let t00 = f64::from(
                state.hptabsc[StradState::op_index(l, j_u, i_u, im_u, iis)],
            );
            let t01 = f64::from(
                state.hptabsc[StradState::op_index(l, j_u, i_u + 1, im_u, iis)],
            );
            let t10 = f64::from(
                state.hptabsc[StradState::op_index(l, j_u + 1, i_u, im_u, iis)],
            );
            let t11 = f64::from(
                state.hptabsc
                    [StradState::op_index(l, j_u + 1, i_u + 1, im_u, iis)],
            );
            let sx1 = lin_interp(
                xx,
                state.rho_tab[i_u - 1],
                state.rho_tab[i_u],
                t00,
                t01,
            );
            let sx2 = lin_interp(
                xx,
                state.rho_tab[i_u - 1],
                state.rho_tab[i_u],
                t10,
                t11,
            );
            let fixtsc = lin_interp(
                yy,
                state.tp_tab[j_u - 1],
                state.tp_tab[j_u],
                sx1,
                sx2,
            );
            (exp_rn(fixtab), exp_rn(fixtsc), t00, t01, t10, t11, 1)
        } else {
            return Err(StellaError::UpstreamStop {
                routine: "happa",
                code: 64,
                message: format!(
                    "Use another routine for Happa! (KNadap = {}, hapsepnc.f:190-191)",
                    state.knadap
                ),
            });
        };

        if state.capture_diag
            && (!(0.0..=1.0e50).contains(&hbal)
                || !(0.0..=1.0e50).contains(&hbab))
        {
            state.log_unit40(format!(
                " kmhap={} L={}  hbal={hbal:12.4e}  hbab={hbab:12.4e}  Tp={:12.4e} pl={:12.4e}",
                state.kmhap, l, state.eos.tp, state.eos.pl
            ));
            state.log_unit40(format!(
                " l j i im iis {l} {j} {i} {im} {iis_last}"
            ));
            state.log_unit40(format!(" tabs: {tab00} {tab01} {tab10} {tab11}"));
        }

        let mut h = hbal;
        if state.eos.tp < TP_DUST {
            h += dust_term;
        }
        state.happal[l - 1] = h;
        if state.scat {
            let mut ha = hbab;
            if state.eos.tp < TP_DUST {
                ha += dust_term;
            }
            state.hapabs[l - 1] = ha;
        } else {
            state.hapabs[l - 1] = h;
        }
    }
    Ok(())
}
