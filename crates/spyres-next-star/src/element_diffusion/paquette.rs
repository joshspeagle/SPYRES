// SPDX-License-Identifier: GPL-3.0-or-later
//! Resistance coefficients of the pairs with the electrons, from the
//! screened-Coulomb collision integrals of Paquette, Pelletier, Fontaine &
//! Michaud (1986, Astrophys. J. Suppl. 61, 177), with MESA's choices
//! (`star/private/paquette_coeffs.f90:58-255`): electron-ion pairs take the
//! attractive potential, electron-electron the repulsive one, and above
//! `psi = 4` both take the repulsive fits.
//!
//! [`PairCoefficients::fill`] fills the pairs with an electron; the ion
//! pairs come from Stanton & Murillo, which MESA writes over Paquette's
//! there. Above plasma coupling 10, where MESA takes Caplan, Bauer &
//! Freeman's `Kdiff` and keeps Paquette's `Zdiff` terms of the ion pairs,
//! [`PairCoefficients::fill_ion_pairs`] fills those (repulsive) pairs.

use core::marker::PhantomData;

use spyres_next_num::MathPolicy;

use super::paquette_tables::{DC, DCAT, DD, DDAT};
use super::PairCoefficients;
use crate::consts::{AMU, BOLTZM, PI, Q_ELECTRON};

/// The pairs with the electrons from Paquette et al. (1986) in arithmetic
/// `M`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Paquette<M>(PhantomData<M>);

impl<M> Paquette<M> {
    /// The coefficients in arithmetic `M`.
    #[must_use]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<M: MathPolicy> PairCoefficients for Paquette<M> {
    fn fill(
        &self,
        _rho: f64,
        t: f64,
        a: &[f64],
        charge: &[f64],
        nd: &[f64],
        kdiff: &mut [f64],
        zdiff: &mut [f64],
        zdiff1: &mut [f64],
        zdiff2: &mut [f64],
    ) {
        let m = a.len();
        let e = m - 1;
        let (mut ni, mut nzz) = (0.0_f64, 0.0_f64);
        for i in 0..e {
            ni += nd[i];
            nzz += charge[i] * charge[i] * nd[i];
        }
        let kt = BOLTZM * t;
        // The screening length: Debye with the ions, or the mean ion
        // spacing where that is longer (squared, cm^2).
        let four_pi = 4.0 * PI;
        let ion2 = M::pow(3.0 / (four_pi * ni), 2.0 / 3.0);
        let debye2 = kt / (four_pi * Q_ELECTRON * Q_ELECTRON * (nd[e] + nzz));
        let lambda2 = debye2.max(ion2);
        let pairs = (0..m).map(|i| (e, i)).chain((0..e).map(|i| (i, e)));
        pairs_into::<M>(
            pairs,
            (t, lambda2, m),
            a,
            charge,
            nd,
            (kdiff, zdiff, zdiff1, zdiff2),
        );
    }

    fn fill_ion_pairs(
        &self,
        _rho: f64,
        t: f64,
        a: &[f64],
        charge: &[f64],
        nd: &[f64],
        kdiff: &mut [f64],
        zdiff: &mut [f64],
        zdiff1: &mut [f64],
        zdiff2: &mut [f64],
    ) {
        let m = a.len();
        let e = m - 1;
        let (mut ni, mut nzz) = (0.0_f64, 0.0_f64);
        for i in 0..e {
            ni += nd[i];
            nzz += charge[i] * charge[i] * nd[i];
        }
        let kt = BOLTZM * t;
        let four_pi = 4.0 * PI;
        let ion2 = M::pow(3.0 / (four_pi * ni), 2.0 / 3.0);
        let debye2 = kt / (four_pi * Q_ELECTRON * Q_ELECTRON * (nd[e] + nzz));
        let lambda2 = debye2.max(ion2);
        // MESA's loop: the reference particle outer, the other inner.
        let pairs = (0..e).flat_map(|s| (0..e).map(move |i| (s, i)));
        pairs_into::<M>(
            pairs,
            (t, lambda2, m),
            a,
            charge,
            nd,
            (kdiff, zdiff, zdiff1, zdiff2),
        );
    }
}

/// The four coefficients of each pair `(s, i)` (row `s`, MESA's reference
/// particle `NREF`) at temperature `t` (K) and squared screening length
/// `lambda2` (cm^2), into row-major `(m, m)` arrays
/// (`paquette_coeffs.f90:153-251`). A pair with exactly one electron takes
/// the attractive potential.
#[allow(clippy::many_single_char_names)]
fn pairs_into<M: MathPolicy>(
    pairs: impl Iterator<Item = (usize, usize)>,
    (t, lambda2, m): (f64, f64, usize),
    a: &[f64],
    charge: &[f64],
    nd: &[f64],
    (kdiff, zdiff, zdiff1, zdiff2): (
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
    ),
) {
    let e = m - 1;
    let kt = BOLTZM * t;
    let four_pi = 4.0 * PI;
    {
        for (s, i) in pairs {
            // MESA's gamma^2 divides by the first particle's charge, then
            // the second's squared, as written.
            let g2 =
                sq(4.0 * kt / (Q_ELECTRON * Q_ELECTRON * charge[s])) * lambda2;
            let gamma2 = g2 / sq(charge[i]);
            let mu = a[i] * a[s] / (a[i] + a[s]);
            let eps = four_pi * lambda2 / gamma2
                * M::sqrt(2.0 * kt / (four_pi * AMU * mu));
            let f = integrals::<M>(gamma2, (s == e) != (i == e));
            let [o11, o12, o13, o22] = f.map(|x| eps * x);
            let idx = s * m + i;
            kdiff[idx] = 16.0 / 3.0 * nd[s] * nd[i] * (mu * AMU) * o11;
            zdiff[idx] = -(2.0 * o12 / (5.0 * o11) - 1.0);
            zdiff1[idx] = -2.0 * ((5.0 * o12 - o13) / (5.0 * o11)) + 2.5;
            zdiff2[idx] = 5.0 * (o22 / (5.0 * o11));
        }
    }
}

fn sq(x: f64) -> f64 {
    x * x
}

/// The dimensionless collision integrals `F^(1,1)`, `F^(1,2)`, `F^(1,3)`
/// and `F^(2,2)` at `gamma^2` (Paquette et al. eq. 65): the splines up to
/// `psi = ln ln(1 + gamma^2) = 3` (held at their value at `psi = -7`
/// below it), then linear fits in `e^psi`.
fn integrals<M: MathPolicy>(gamma2: f64, attractive: bool) -> [f64; 4] {
    let e_psi = M::ln(1.0 + gamma2);
    let psi = M::ln(e_psi);
    if psi <= 3.0 {
        let psi = psi.max(-7.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = 49_usize.min(((psi + 7.0) / 0.2).floor() as usize);
        // MESA's interval ends, as written (1-based `n + 1`).
        #[allow(clippy::cast_precision_loss)]
        let nf = (n + 1) as f64;
        let d1 = (-7.2 + 0.2 * (nf + 1.0)) - psi;
        let d0 = psi - (-7.2 + 0.2 * nf);
        let spline = |c: &[f64; 4]| {
            M::exp(
                c[0] * d1 * d1 * d1
                    + c[1] * d0 * d0 * d0
                    + c[2] * d1
                    + c[3] * d0,
            )
        };
        let (dc, dd) = if attractive {
            (&DCAT, &DDAT)
        } else {
            (&DC, &DD)
        };
        return [
            spline(&dc[0][n]),
            spline(&dc[1][n]),
            spline(&dc[2][n]),
            spline(&dd[n]),
        ];
    }
    if attractive && psi < 4.0 {
        return [
            1.01101 * e_psi - 3.19815,
            1.04230 * e_psi - 1.89637,
            2.15672 * e_psi - 2.81038,
            2.08699 * e_psi - 5.81444,
        ];
    }
    [
        1.00141 * e_psi - 3.18209,
        0.99559 * e_psi - 1.29553,
        1.99814 * e_psi - 0.64413,
        1.99016 * e_psi - 4.56958,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frozen engine's copy of MESA's tables, the source of ours.
    const FROZEN: &str =
        include_str!("../../../spyres-star/src/diffusion/paquette_coeffs.rs");

    fn frozen_table(name: &str, n: usize) -> Vec<f64> {
        let head = format!("const {name}: [f64; {n}] = [");
        let start = FROZEN.find(&head).expect("table") + head.len();
        let end = start + FROZEN[start..].find("];").expect("end");
        FROZEN[start..end]
            .split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(|v| v.parse::<f64>().expect("literal"))
            .collect()
    }

    #[test]
    fn every_table_entry_is_the_frozen_engines_bit_for_bit() {
        let ours: [(&str, Vec<f64>); 4] = [
            ("DC", DC.iter().flatten().flatten().copied().collect()),
            ("DD", DD.iter().flatten().copied().collect()),
            ("DCAT", DCAT.iter().flatten().flatten().copied().collect()),
            ("DDAT", DDAT.iter().flatten().copied().collect()),
        ];
        let mut count = 0;
        for (name, v) in &ours {
            let theirs = frozen_table(name, v.len());
            assert_eq!(theirs.len(), v.len(), "{name}");
            for (k, (p, q)) in v.iter().zip(&theirs).enumerate() {
                assert_eq!(p.to_bits(), q.to_bits(), "{name}[{k}]");
                count += 1;
            }
        }
        assert_eq!(count, 1600);
    }
}
