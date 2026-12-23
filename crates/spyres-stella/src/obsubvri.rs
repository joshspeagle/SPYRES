#![allow(clippy::missing_panics_doc)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Observed UBVRI filter photometry from `stella/strad/obsubvri.f:1-325`
//! (`#172`).
//!
//! All filter wavelength and transmission `DATA` arrays (`WLU..WLI`, `TU..TI`)
//! and zero-points (`UF0..IF0`) omit `D0` in upstream Fortran, so they are
//! parsed as `REAL*4` and widened to `f64` (`#2171`). Line `160` also
//! unconditionally sets `freqfind = .false.` (`#2171`).

use spyres_math::crlibm::{exp_rn, log10_rn, log_rn};

use crate::constants::{NFREQ, UPC};
use crate::error::StellaError;
use crate::strad_state::{
    StradState, LCURDM, NPTSB, NPTSI, NPTSR, NPTSU, NPTSV,
};

// `obsubvri.f:132-153` REAL*4 literals widened to f64.
pub(crate) const WLU: [f64; NPTSU] = [
    3000.0_f32 as f64,
    3050.0_f32 as f64,
    3100.0_f32 as f64,
    3150.0_f32 as f64,
    3200.0_f32 as f64,
    3250.0_f32 as f64,
    3300.0_f32 as f64,
    3350.0_f32 as f64,
    3400.0_f32 as f64,
    3450.0_f32 as f64,
    3500.0_f32 as f64,
    3550.0_f32 as f64,
    3600.0_f32 as f64,
    3650.0_f32 as f64,
    3700.0_f32 as f64,
    3750.0_f32 as f64,
    3800.0_f32 as f64,
    3850.0_f32 as f64,
    3900.0_f32 as f64,
    3950.0_f32 as f64,
    4000.0_f32 as f64,
    4050.0_f32 as f64,
    4100.0_f32 as f64,
    4150.0_f32 as f64,
    4200.0_f32 as f64,
];
pub(crate) const TU: [f64; NPTSU] = [
    0.000_f32 as f64,
    0.016_f32 as f64,
    0.068_f32 as f64,
    0.167_f32 as f64,
    0.287_f32 as f64,
    0.423_f32 as f64,
    0.560_f32 as f64,
    0.673_f32 as f64,
    0.772_f32 as f64,
    0.841_f32 as f64,
    0.905_f32 as f64,
    0.943_f32 as f64,
    0.981_f32 as f64,
    0.993_f32 as f64,
    1.000_f32 as f64,
    0.989_f32 as f64,
    0.916_f32 as f64,
    0.804_f32 as f64,
    0.625_f32 as f64,
    0.423_f32 as f64,
    0.238_f32 as f64,
    0.114_f32 as f64,
    0.051_f32 as f64,
    0.019_f32 as f64,
    0.000_f32 as f64,
];
pub(crate) const WLB: [f64; NPTSB] = [
    3600.0_f32 as f64,
    3700.0_f32 as f64,
    3800.0_f32 as f64,
    3900.0_f32 as f64,
    4000.0_f32 as f64,
    4100.0_f32 as f64,
    4200.0_f32 as f64,
    4300.0_f32 as f64,
    4400.0_f32 as f64,
    4500.0_f32 as f64,
    4600.0_f32 as f64,
    4700.0_f32 as f64,
    4800.0_f32 as f64,
    4900.0_f32 as f64,
    5000.0_f32 as f64,
    5100.0_f32 as f64,
    5200.0_f32 as f64,
    5300.0_f32 as f64,
    5400.0_f32 as f64,
    5500.0_f32 as f64,
    5600.0_f32 as f64,
];
pub(crate) const TB: [f64; NPTSB] = [
    0.000_f32 as f64,
    0.030_f32 as f64,
    0.134_f32 as f64,
    0.567_f32 as f64,
    0.920_f32 as f64,
    0.978_f32 as f64,
    1.000_f32 as f64,
    0.978_f32 as f64,
    0.935_f32 as f64,
    0.853_f32 as f64,
    0.740_f32 as f64,
    0.640_f32 as f64,
    0.536_f32 as f64,
    0.424_f32 as f64,
    0.325_f32 as f64,
    0.235_f32 as f64,
    0.150_f32 as f64,
    0.095_f32 as f64,
    0.043_f32 as f64,
    0.009_f32 as f64,
    0.000_f32 as f64,
];
pub(crate) const WLV: [f64; NPTSV] = [
    4700.0_f32 as f64,
    4800.0_f32 as f64,
    4900.0_f32 as f64,
    5000.0_f32 as f64,
    5100.0_f32 as f64,
    5200.0_f32 as f64,
    5300.0_f32 as f64,
    5400.0_f32 as f64,
    5500.0_f32 as f64,
    5600.0_f32 as f64,
    5700.0_f32 as f64,
    5800.0_f32 as f64,
    5900.0_f32 as f64,
    6000.0_f32 as f64,
    6100.0_f32 as f64,
    6200.0_f32 as f64,
    6300.0_f32 as f64,
    6400.0_f32 as f64,
    6500.0_f32 as f64,
    6600.0_f32 as f64,
    6700.0_f32 as f64,
    6800.0_f32 as f64,
    6900.0_f32 as f64,
    7000.0_f32 as f64,
];
pub(crate) const TV: [f64; NPTSV] = [
    0.000_f32 as f64,
    0.030_f32 as f64,
    0.163_f32 as f64,
    0.458_f32 as f64,
    0.780_f32 as f64,
    0.967_f32 as f64,
    1.000_f32 as f64,
    0.973_f32 as f64,
    0.898_f32 as f64,
    0.792_f32 as f64,
    0.684_f32 as f64,
    0.574_f32 as f64,
    0.461_f32 as f64,
    0.359_f32 as f64,
    0.270_f32 as f64,
    0.197_f32 as f64,
    0.135_f32 as f64,
    0.081_f32 as f64,
    0.045_f32 as f64,
    0.025_f32 as f64,
    0.017_f32 as f64,
    0.013_f32 as f64,
    0.009_f32 as f64,
    0.000_f32 as f64,
];
pub(crate) const WLR: [f64; NPTSR] = [
    5500.0_f32 as f64,
    5600.0_f32 as f64,
    5700.0_f32 as f64,
    5800.0_f32 as f64,
    5900.0_f32 as f64,
    6000.0_f32 as f64,
    6100.0_f32 as f64,
    6200.0_f32 as f64,
    6300.0_f32 as f64,
    6400.0_f32 as f64,
    6500.0_f32 as f64,
    6600.0_f32 as f64,
    6700.0_f32 as f64,
    6800.0_f32 as f64,
    6900.0_f32 as f64,
    7000.0_f32 as f64,
    7100.0_f32 as f64,
    7200.0_f32 as f64,
    7300.0_f32 as f64,
    7400.0_f32 as f64,
    7500.0_f32 as f64,
    8000.0_f32 as f64,
    8500.0_f32 as f64,
    9000.0_f32 as f64,
];
pub(crate) const TR: [f64; NPTSR] = [
    0.00_f32 as f64,
    0.23_f32 as f64,
    0.74_f32 as f64,
    0.91_f32 as f64,
    0.98_f32 as f64,
    1.00_f32 as f64,
    0.98_f32 as f64,
    0.96_f32 as f64,
    0.93_f32 as f64,
    0.90_f32 as f64,
    0.86_f32 as f64,
    0.81_f32 as f64,
    0.78_f32 as f64,
    0.72_f32 as f64,
    0.67_f32 as f64,
    0.61_f32 as f64,
    0.56_f32 as f64,
    0.51_f32 as f64,
    0.46_f32 as f64,
    0.40_f32 as f64,
    0.35_f32 as f64,
    0.14_f32 as f64,
    0.03_f32 as f64,
    0.00_f32 as f64,
];
pub(crate) const WLI: [f64; NPTSI] = [
    7000.0_f32 as f64,
    7100.0_f32 as f64,
    7200.0_f32 as f64,
    7300.0_f32 as f64,
    7400.0_f32 as f64,
    7500.0_f32 as f64,
    7600.0_f32 as f64,
    7700.0_f32 as f64,
    7800.0_f32 as f64,
    7900.0_f32 as f64,
    8000.0_f32 as f64,
    8100.0_f32 as f64,
    8200.0_f32 as f64,
    8300.0_f32 as f64,
    8400.0_f32 as f64,
    8500.0_f32 as f64,
    8600.0_f32 as f64,
    8700.0_f32 as f64,
    8800.0_f32 as f64,
    8900.0_f32 as f64,
    9000.0_f32 as f64,
    9100.0_f32 as f64,
    9200.0_f32 as f64,
];
pub(crate) const TI: [f64; NPTSI] = [
    0.000_f32 as f64,
    0.024_f32 as f64,
    0.232_f32 as f64,
    0.555_f32 as f64,
    0.785_f32 as f64,
    0.910_f32 as f64,
    0.965_f32 as f64,
    0.985_f32 as f64,
    0.990_f32 as f64,
    0.995_f32 as f64,
    1.000_f32 as f64,
    1.000_f32 as f64,
    0.990_f32 as f64,
    0.980_f32 as f64,
    0.950_f32 as f64,
    0.910_f32 as f64,
    0.860_f32 as f64,
    0.750_f32 as f64,
    0.560_f32 as f64,
    0.330_f32 as f64,
    0.150_f32 as f64,
    0.030_f32 as f64,
    0.000_f32 as f64,
];

const UF0: f64 = -13.90_f32 as f64;
const BF0: f64 = -13.00_f32 as f64;
const VF0: f64 = -13.72_f32 as f64;
const RF0: f64 = -13.66_f32 as f64;
const IF0: f64 = -14.42_f32 as f64;

fn find_band_indices(state: &mut StradState, wl: &[f64], band_col: usize) {
    let ccl = state.ccl;
    for (i, &w) in wl.iter().enumerate() {
        let mut lubv = NFREQ;
        let target = ccl / w;
        while lubv > 1 && state.freqmn[lubv - 1] > target {
            lubv -= 1;
        }
        state.indfreq[i][band_col] = i32::try_from(lubv).expect("fits i32");
    }
}

fn integrate_band(
    state: &StradState,
    wl: &[f64],
    trans: &[f64],
    band_col: usize,
    zero_pt: f64,
    scale: f64,
) -> Result<f64, StellaError> {
    let npts = wl.len();
    let lsaved = usize::try_from(state.lsaved).map_err(|_| {
        StellaError::UpstreamOutOfBounds {
            routine: "ubvnew",
            index: i64::from(state.lsaved),
            issue: "#1759",
            detail: "Lsaved < 1 in ubvnew (obsubvri.f:209)".to_string(),
        }
    })?;
    if lsaved == 0 || lsaved > LCURDM {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "ubvnew",
            index: i64::from(state.lsaved),
            issue: "#1759",
            detail: format!(
                "Lsaved ({lsaved}) outside 1..={LCURDM} (obsubvri.f:209)"
            ),
        });
    }
    let ccl = state.ccl;
    let mut flx_avg = 0.0_f64;
    let mut wl_step = (wl[1] - wl[0]) / ccl;
    let mut sum_fhx = 0.0_f64;
    for i in 1..(npts - 1) {
        let lfr_i32 = state.indfreq[i][band_col];
        let lfr =
            usize::try_from(lfr_i32).expect("positive from find_band_indices");
        let fh_obs =
            state.flsave[StradState::flsave_idx(lfr, lsaved)].max(1.0e-100);
        let fh_obs1 =
            state.flsave[StradState::flsave_idx(lfr + 1, lsaved)].max(1.0e-100);
        let nu = ccl / wl[i];
        let mut fhx = if lfr_i32 < state.nfrus {
            exp_rn(
                log_rn(fh_obs1.abs())
                    + log_rn((fh_obs / fh_obs1).abs())
                        * state.dlognu[lfr - 1]
                        * log_rn(nu / state.freqmn[lfr]),
            )
        } else {
            fh_obs.abs()
        };
        let nu2 = nu * nu;
        fhx = fhx * trans[i] * (nu2 * nu2 * nu);
        let stepn = (wl[i + 1] - wl[i]) / ccl;
        if ((wl_step - stepn).abs() / wl_step) < 1.0e-4 && i != npts - 2 {
            sum_fhx += fhx;
        } else {
            flx_avg += sum_fhx * wl_step + fhx * (wl_step + stepn) / 2.0;
            wl_step = stepn;
            sum_fhx = 0.0;
        }
    }
    Ok(-2.5 * log10_rn(flx_avg) + zero_pt + scale)
}

/// Port of `SUBROUTINE ubvnew` (`stella/strad/obsubvri.f:1-325`).
///
/// Upstream resets `freqfind = .false.` unconditionally on every entry
/// (`obsubvri.f:160`), so `indfreq` is recomputed on every call.
///
/// # Errors
/// Returns [`StellaError::UpstreamOutOfBounds`] if `Lsaved` is outside
/// `1..=LCURDM` (`#1759`).
pub fn ubvnew(state: &mut StradState) -> Result<(), StellaError> {
    let ratio = state.ur / (10.0 * UPC);
    let scale = -2.5 * log10_rn(state.cflux * (ratio * ratio));
    state.freqfind = false;
    if !state.freqfind {
        find_band_indices(state, &WLU, 0);
        find_band_indices(state, &WLB, 1);
        find_band_indices(state, &WLV, 2);
        find_band_indices(state, &WLR, 3);
        find_band_indices(state, &WLI, 4);
        state.freqfind = true;
    }
    state.mu = integrate_band(state, &WLU, &TU, 0, UF0, scale)?;
    state.mb = integrate_band(state, &WLB, &TB, 1, BF0, scale)?;
    state.mv = integrate_band(state, &WLV, &TV, 2, VF0, scale)?;
    state.mr = integrate_band(state, &WLR, &TR, 3, RF0, scale)?;
    state.mi = integrate_band(state, &WLI, &TI, 4, IF0, scale)?;
    Ok(())
}
