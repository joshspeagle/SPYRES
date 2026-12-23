// SPDX-License-Identifier: GPL-3.0-or-later
//! Multigroup opacity assembly from `stella/vladsf/opacityt.f` (`#172`).
//!
//! Omits upstream's unused `fourpi` constant (`opacityt.f:49`) and unused
//! `rad_photo_cross_section::photoCross` import (`opacityt.f:4`; `#2153`).
//! Note: physical constants differ across `vladsf` files (`ronfndec.f`,
//! `opacityt.f`, `lineexpab_cor.f`, `sahaeqn.f`, `gffcalc.f`) and are
//! preserved per file (`#2154`).

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::missing_panics_doc,
    clippy::needless_range_loop
)]

use std::path::Path;

use spyres_math::crlibm::{exp_rn, log_rn};
use spyres_math::glibc::atan as glibc_atan;
use spyres_math::powi_f90;

use crate::constants::{AVOGAR, BOLTZK, CS, CTOMP, H_PLANC, PI};
use crate::edensol::EdensolState;
use crate::error::StellaError;
use crate::gshfdxsec::GshfdState;
use crate::lineexpab::LineExpState;
use crate::sahaeqn::sahaeqn;
use crate::xronf_math::{gffcalc, hminus_absorp, valence_nl};

/// Persistent `-fno-automatic` state across `opacity` calls in one
/// `xronfict` execution (`opacityt.f:45-56`).
#[derive(Debug, Clone, Default)]
pub struct OpacityState {
    /// Electron-density solver state (`edensol.f`).
    pub edensol: EdensolState,
    /// Line-expansion opacity state (`lineexpab_cor.f`).
    pub lineexp: LineExpState,
    /// Photoionization fit tables (`gshfdxsec.f`).
    pub gshfd: GshfdState,
}

impl OpacityState {
    /// Compute monochromatic absorption `opac` and scattering `scatop`
    /// opacities (cm^-1) for one `(rho, temp, abund)` point
    /// (`stella/vladsf/opacityt.f:1-169`).
    ///
    /// Returns `(eden, emitted_linedata_dump)` where `emitted_linedata_dump`
    /// is `Some(bytes)` only on the first call when loaded from text
    /// `lineatom.dat`.
    ///
    /// # Errors
    /// Propagates I/O, parse, or convergence errors from line, photoionization,
    /// electron-density, or H- calculations.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn opacity(
        &mut self,
        rho: f64,
        temp: f64,
        abund: &[f64; 99],
        freq: &[f64],
        freqmn: &[f64],
        dvdr: f64,
        lineatom_text: Option<&str>,
        linedata_dump: Option<&[u8]>,
        yakovlev_dir: &Path,
        opac: &mut [f64],
        scatop: &mut [f64],
    ) -> Result<(f64, Option<Vec<u8>>), StellaError> {
        const TWOPI: f64 = 2.0 * PI;
        const H: f64 = TWOPI * H_PLANC;
        const C: f64 = CS;
        const BC: f64 = BOLTZK;
        const ELECXSEC: f64 = CTOMP / AVOGAR;
        const HMASS: f64 = 1.673_52e-24;
        const FFOP0: f64 = 3.691_440_327_831_2e+08;
        const RYDNU: f64 = 3.288_051_3e+15;
        const N_HYD_MAX: i32 = 9;
        const P_JMAX: usize = 6;

        let nfreq = freqmn.len();
        let mut wave = vec![0.0_f64; nfreq + 1];
        let mut freqm3 = vec![0.0_f64; nfreq];
        let mut dlnfreq = vec![0.0_f64; nfreq];
        let mut expnu = vec![0.0_f64; nfreq];

        for nf in 0..nfreq {
            wave[nf] = C * 1.0e+08 / freq[nf];
            freqm3[nf] = powi_f90(freqmn[nf], -3);
        }
        wave[nfreq] = C * 1.0e+08 / freq[nfreq];
        for nf in 0..nfreq {
            dlnfreq[nf] = log_rn(freq[nf + 1] / freq[nf]);
        }

        let bct = BC * temp;
        for nf in 0..nfreq {
            expnu[nf] = exp_rn(-H * freqmn[nf] / bct);
        }

        let mut nucden = abund[0] * rho / HMASS;
        for (iz, &ab) in abund.iter().enumerate().skip(1) {
            nucden += ab * rho
                / (f64::from(i32::try_from(2 * (iz + 1)).expect("fits"))
                    * HMASS);
        }

        let eden = self.edensol.edensol(rho, temp, abund, 30, 1.0e-03, 99)?;
        let press = bct * (eden + nucden);

        let mut iondenz = [[0.0_f64; P_JMAX]; 99];
        let mut iondenz_part = [[0.0_f64; P_JMAX]; 99];
        let mut ionstg1 = [0_i32; 99];
        let mut iondenz_hminus = 0.0_f64;
        let mut frac = [0.0_f64; 32];
        let mut part = [0.0_f64; 32];

        for iz in 0..99 {
            let z_i32 = i32::try_from(iz + 1).expect("z fits");
            let totden = if iz == 0 {
                abund[iz] * rho / HMASS
            } else {
                abund[iz] * rho / (f64::from(2 * z_i32) * HMASS)
            };
            let n_ion = P_JMAX.min(iz + 2);
            if abund[iz] > 0.0 {
                ionstg1[iz] = sahaeqn(
                    1, true, press, temp, eden, z_i32, P_JMAX, &mut frac,
                    &mut part,
                );
                if iz == 0 {
                    iondenz_hminus = totden * frac[0];
                }
                for i in 0..n_ion {
                    iondenz[iz][i] = totden * frac[i + 1];
                    iondenz_part[iz][i] = iondenz[iz][i] / part[i + 1];
                }
            } else {
                for i in 0..n_ion {
                    iondenz[iz][i] = 0.0;
                    iondenz_part[iz][i] = 0.0;
                }
            }
        }

        for nf in 0..nfreq {
            scatop[nf] = eden * ELECXSEC;
            opac[nf] = 0.0;
        }

        let emitted =
            self.lineexp.ensure_loaded(lineatom_text, linedata_dump)?;
        self.lineexp.lineexpop_single(
            nfreq,
            &dlnfreq,
            &wave,
            scatop,
            opac,
            temp,
            dvdr,
            &iondenz_part,
            &ionstg1,
        )?;

        let mut gff = vec![0.0_f64; nfreq * 30];
        gffcalc(&mut gff, temp, freqmn, nfreq, nfreq, 30);
        let ffgcoeff = FFOP0 * eden / temp.sqrt();
        for (iz, &ab) in abund.iter().enumerate() {
            if ab > 0.0 {
                let n_k = P_JMAX.min(iz + 2);
                for k in 0..n_k {
                    let i = (k as i32 + 1) + ionstg1[iz] - 1;
                    let ieff = i - 1;
                    if ieff > 0 {
                        let z2 = powi_f90(f64::from(ieff), 2);
                        let col = (ieff as usize - 1) * nfreq;
                        for nf in 0..nfreq {
                            let opterm = ffgcoeff * freqm3[nf];
                            let ffop =
                                iondenz[iz][k] * opterm * z2 * gff[col + nf];
                            opac[nf] += ffop * (1.0 - expnu[nf]);
                        }
                    }
                }
            }
        }

        let mut sigma = vec![0.0_f64; nfreq];
        for (iz, &ab) in abund.iter().enumerate() {
            if ab > 0.0 {
                let z_i32 = i32::try_from(iz + 1).expect("z fits");
                let n_k = P_JMAX.min(iz + 1);
                for k in 0..n_k {
                    let i = ionstg1[iz] + k as i32;
                    let ne = z_i32 - i + 1;
                    if ne > 1 {
                        let (n_princ, l_ang) = valence_nl(z_i32, i)?;
                        if n_princ < 4 || (n_princ == 4 && l_ang == 0) {
                            let _ = self.gshfd.gshfdxsec(
                                z_i32,
                                ne,
                                n_princ,
                                l_ang,
                                yakovlev_dir,
                                2,
                                freqmn,
                                &mut sigma,
                            )?;
                            let statw = f64::from(2 * l_ang + 1);
                            for nf in 0..nfreq {
                                opac[nf] += iondenz_part[iz][k]
                                    * sigma[nf]
                                    * statw
                                    * (1.0 - expnu[nf]);
                            }
                        }
                    } else if ne == 1 {
                        if z_i32 == 1 {
                            for nf in 0..nfreq {
                                let sig =
                                    hminus_absorp(temp, wave[nf] / 1.0e4, 4)?;
                                opac[nf] +=
                                    iondenz_hminus * sig * (1.0 - expnu[nf]);
                            }
                        }
                        let z2 = f64::from(z_i32 * z_i32);
                        let freq0 = RYDNU * z2;
                        for n_princ in 1..=N_HYD_MAX {
                            let n2 = f64::from(n_princ * n_princ);
                            let freqn =
                                RYDNU * z2 / powi_f90(f64::from(n_princ), 2);
                            if freqn < freq[nfreq - 1] {
                                let expfac = 2.0
                                    * n2
                                    * exp_rn(-H * (freq0 - freqn) / bct);
                                for nf in 0..nfreq {
                                    let phot = freqmn[nf] / freqn;
                                    if phot >= 1.0 {
                                        let eps = (phot - 1.0).sqrt() + 1.0e-06;
                                        let sig = 6.3e-18
                                            * (exp_rn(
                                                4.0 * (1.0
                                                    - glibc_atan(eps) / eps),
                                            ) / (1.0
                                                - exp_rn(-TWOPI / eps)))
                                            / (powi_f90(phot, 4) * z2);
                                        opac[nf] += iondenz_part[iz][k]
                                            * expfac
                                            * sig
                                            * (1.0 - expnu[nf]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok((eden, emitted))
    }
}
