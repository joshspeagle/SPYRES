#![allow(clippy::excessive_precision, clippy::missing_panics_doc)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Radioactive heating and burst energy deposition from
//! `stella/src/volenpumnoint.f:1-133` (`#172`).

use spyres_math::glibc::exp as exp_rn;

use crate::constants::{CMS, MZON};
use crate::error::StellaError;
use crate::strad_state::StradState;

const EPS_NI: f64 = 3.965_622_488_1e-02;
const EPS_CO: f64 = 7.023_269_419_0e-03;
const EPS_PST: f64 = 2.334_604_793_0e-04;
const T_NI: f64 = 8.800_000_000_0;
const T_CO: f64 = 1.113_000_000_0e+02;

// Upstream `Parameter(C8=0.5133979661305, Alp=2.784750039015)` omits `D0` (`#2170`)
// (`volenpumnoint.f:90`), so Fortran parses both as single-precision REAL*4
// literals before converting to REAL*8.
const C8: f64 = (0.513_397_966_130_5_f32) as f64;
const ALP: f64 = (2.784_750_039_015_f32) as f64;
const ENINT: f64 = C8 * ALP / 9.0;
const AK: f64 = (8.0_f32) as f64;

/// Port of `SUBROUTINE VOLEN(Kmarg)` (`stella/src/volenpumnoint.f:1-133`).
///
/// Preserves the `-fno-automatic` first-call initialization of `Kmcor` and
/// `XNianm` via `state.volen_state` (`volenpumnoint.f:92-102`).
///
/// # Errors
/// Returns [`StellaError::UpstreamOutOfBounds`] if `kmarg` is outside
/// `1..=MZON` or if the first-call `Kmcor` scan walks past `MZON` (`#1759`).
pub fn volen(state: &mut StradState, kmarg: i32) -> Result<(), StellaError> {
    if !(1..=i32::try_from(MZON).expect("MZON fits i32")).contains(&kmarg) {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "volen",
            index: i64::from(kmarg),
            issue: "#1759",
            detail: format!(
                "Kmarg ({kmarg}) outside 1..={MZON} (volenpumnoint.f:103)"
            ),
        });
    }
    if state.volen_state.ivol == 0 {
        let mut kmcor: usize = 1;
        state.volen_state.ivol = 1;
        let threshold = (AK - 3.0) / AK * state.amout;
        while state.am[kmcor - 1] < threshold {
            kmcor += 1;
            if kmcor > MZON {
                state.kmcor = i32::try_from(kmcor).expect("kmcor fits i32");
                return Err(StellaError::UpstreamOutOfBounds {
                    routine: "volen",
                    index: i64::try_from(kmcor).expect("kmcor fits i64"),
                    issue: "#1759",
                    detail:
                        "Am(Kmcor) scan exceeded MZON (volenpumnoint.f:96-99)"
                            .to_string(),
                });
            }
        }
        state.kmcor = i32::try_from(kmcor).expect("kmcor fits i32");
        let xnianm = 8.0 * state.xmni / (15.0 * state.amout * state.um * ENINT);
        state.volen_state.xnianm = xnianm;
        if state.capture_diag {
            state.log_unit4(format!(
                "  XNianm in Volen={}     Kmcor={}",
                crate::fortran_fmt::fmt_list_f64(xnianm),
                crate::fortran_fmt::fmt_list_i32(state.kmcor),
            ));
        }
    }

    let k = usize::try_from(kmarg).expect("checked >= 1");
    if state.nreg[k - 1] == 3 {
        let tday = state.t * state.utime / 8.64e4;
        if state.knadap > 0 {
            let e_ni = exp_rn(-tday / T_NI);
            let e_co = exp_rn(-tday / T_CO);
            let eng_gam = state.xni * (EPS_NI * e_ni + EPS_CO * (e_co - e_ni));
            let fj2 = state.fjgam[StradState::fjgam_idx(k, 2)];
            let mut gamma_j = fj2;
            if state.tnewg > state.toldg {
                let fj1 = state.fjgam[StradState::fjgam_idx(k, 1)];
                gamma_j += (fj2 - fj1) * (state.t - state.tnewg)
                    / (state.tnewg - state.toldg);
            }
            state.eos.eng = eng_gam * gamma_j;
            if kmarg <= state.kmnick {
                let eng_pst = EPS_PST * state.xni * (e_co - e_ni);
                state.eos.eng += eng_pst;
            }
        } else {
            let e_ni = exp_rn(-tday / T_NI);
            let e_co = exp_rn(-tday / T_CO);
            let eng_gam = EPS_NI * e_ni + EPS_CO * (e_co - e_ni);
            let gamma_j = state.fjgam[StradState::fjgam_idx(k, 2)];
            state.eos.eng = eng_gam * gamma_j;
            let eng_pst = EPS_PST * state.xnifor[k - 1] * (e_co - e_ni);
            state.eos.eng += eng_pst;
        }
        state.tday = tday;

        let t_sec = state.t * state.utime;
        let m_env = (state.am[k - 1] - state.amini) * state.um;
        if m_env <= state.amht
            && t_sec > state.tbeght
            && t_sec <= state.tburst + state.tbeght
        {
            state.eos.eng +=
                state.eburst * 1.0e+38 / (state.amht * CMS * state.tburst);
        } else if k > 1 {
            let m_prev = (state.am[k - 2] - state.amini) * state.um;
            if m_env > state.amht
                && m_prev < state.amht
                && t_sec <= state.tburst
            {
                state.eos.eng += state.eburst * 1.0e+38
                    / (state.amht * CMS * state.tburst)
                    * (state.amht - m_prev)
                    / (state.dm[k - 1] * state.um);
            }
        }
    }
    state.eos.engt = 0.0;
    state.eos.engpl = 0.0;
    Ok(())
}
