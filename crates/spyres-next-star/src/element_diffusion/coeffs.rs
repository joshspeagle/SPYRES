// SPDX-License-Identifier: GPL-3.0-or-later
//! Resistance coefficients of the particle pairs at a face.

use spyres_next_num::MathPolicy;

use super::{FaceComposition, FaceState, PairCoefficients};
use crate::consts::{AMU, BOLTZM, HBAR, M_ELECTRON, PI, Q_ELECTRON};

/// Charges, number densities (cm^-3, electrons last) and resistance
/// coefficients at the face.
pub(super) fn resistances<M: MathPolicy>(
    a: &[f64],
    comp: &FaceComposition,
    s: &FaceState,
    pairs: &dyn PairCoefficients,
) -> (Vec<f64>, Vec<f64>, Resist) {
    let m = a.len();
    let nc = m - 1;
    let mut charge: Vec<f64> =
        comp.z[..nc].iter().map(|z| z.max(1.0)).collect();
    charge.push(comp.z[nc]);
    let mut nd: Vec<f64> =
        (0..nc).map(|i| s.rho * comp.x[i] / (a[i] * AMU)).collect();
    let mut ne = 0.0;
    for i in 0..nc {
        ne += charge[i] * nd[i];
    }
    nd.push(ne);
    let mut kd = Resist::zeros(m);
    pairs.fill(
        s.rho, s.t, a, &charge, &nd, &mut kd.k, &mut kd.z0, &mut kd.z1,
        &mut kd.z2,
    );
    stanton_murillo::<M>(nc, s.t, a, &charge, &nd, &mut kd);
    (charge, nd, kd)
}

/// Resistance coefficients of all pairs, row-major `(m, m)`.
pub(super) struct Resist {
    pub(super) k: Vec<f64>,
    pub(super) z0: Vec<f64>,
    pub(super) z1: Vec<f64>,
    pub(super) z2: Vec<f64>,
}

impl Resist {
    fn zeros(m: usize) -> Self {
        Self {
            k: vec![0.0; m * m],
            z0: vec![0.0; m * m],
            z1: vec![0.0; m * m],
            z2: vec![0.0; m * m],
        }
    }
}

/// Stanton & Murillo (2016, Phys. Rev. E 93, 043203, App. C.3) for the
/// ion pairs (`get_SM_coeffs`, `diffusion_support.f90:1457-1618`).
#[allow(clippy::unreadable_literal)]
fn stanton_murillo<M: MathPolicy>(
    nc: usize,
    t: f64,
    a: &[f64],
    z: &[f64],
    nd: &[f64],
    r: &mut Resist,
) {
    // Table IV, indexed [n - 1][m - 1] of Omega^(n,m), digits as printed.
    const A1: [[f64; 3]; 2] = [[1.4660, 0.52094, 0.30346], [0.0, 0.85401, 0.0]];
    const A2: [[f64; 3]; 2] =
        [[-1.7836, 0.25153, 0.23739], [0.0, -0.22898, 0.0]];
    const A3: [[f64; 3]; 2] =
        [[1.4313, -1.1337, -0.62167], [0.0, -0.60059, 0.0]];
    const A4: [[f64; 3]; 2] =
        [[-0.55833, 1.2155, 0.56110], [0.0, 0.80591, 0.0]];
    const A5: [[f64; 3]; 2] =
        [[0.061162, -0.43784, -0.18046], [0.0, -0.30555, 0.0]];
    const B0: [[f64; 3]; 2] =
        [[0.081033, 0.20572, 0.68375], [0.0, 0.43475, 0.0]];
    const B1: [[f64; 3]; 2] =
        [[-0.091336, -0.16536, -0.38459], [0.0, -0.21147, 0.0]];
    const B2: [[f64; 3]; 2] =
        [[0.051760, 0.061572, 0.10711], [0.0, 0.11116, 0.0]];
    const B3: [[f64; 3]; 2] =
        [[-0.50026, -0.12770, 0.10649], [0.0, 0.19665, 0.0]];
    const B4: [[f64; 3]; 2] =
        [[0.17044, 0.066993, 0.028760], [0.0, 0.15195, 0.0]];
    let m = nc + 1;
    let safe_ln = |x: f64| M::ln(x.max(1.0e-99));
    let lambda = screening_length::<M>(nc, t, z, nd);
    let kt = BOLTZM * t;
    let kbt32 = M::pow(kt, 1.5);
    let q2 = Q_ELECTRON * Q_ELECTRON;
    // Every coefficient is symmetric in the pair, so each pair is computed
    // once and mirrored (MESA computes both, which may differ in the last
    // bit by the order of the products).
    for i in 0..nc {
        for j in i..nc {
            let gp = z[i] * z[j] * q2 / (lambda * kt);
            let mut keff = [[0.0_f64; 3]; 2];
            if gp < 0.0 {
                // keff stays 0
            } else if gp < 1.0 {
                let p = [gp, gp * gp, gp * gp * gp, gp * gp * gp * gp];
                let p5 = p[3] * gp;
                for n in 0..2 {
                    #[allow(clippy::cast_precision_loss)]
                    let nf = (n + 1) as f64;
                    for o in 0..3 {
                        if n == 1 && o != 1 {
                            // Omega(2,1) and Omega(2,3) are not used.
                            continue;
                        }
                        let fac = if o == 2 { 2.0 } else { 1.0 };
                        keff[n][o] = (-nf / 4.0)
                            * fac
                            * safe_ln(
                                A1[n][o] * p[0]
                                    + A2[n][o] * p[1]
                                    + A3[n][o] * p[2]
                                    + A4[n][o] * p[3]
                                    + A5[n][o] * p5,
                            );
                    }
                }
            } else {
                let l = safe_ln(gp);
                for n in 0..2 {
                    for o in 0..3 {
                        if n == 1 && o != 1 {
                            continue;
                        }
                        keff[n][o] =
                            (B0[n][o] + B1[n][o] * l + B2[n][o] * l * l)
                                / (1.0 + B3[n][o] * gp + B4[n][o] * gp * gp);
                    }
                }
            }
            let mu = AMU * a[i] * a[j] / (a[i] + a[j]);
            let zz = z[i] * z[j] * q2;
            let w = M::sqrt(2.0 * PI / mu) * (zz * zz / kbt32);
            let om = |n: usize, o: usize| w * keff[n][o];
            let idx = i * m + j;
            r.k[idx] = (16.0 / 3.0) * nd[i] * nd[j] * mu * om(0, 0);
            r.z0[idx] = 1.0 - 2.0 * om(0, 1) / (5.0 * om(0, 0));
            r.z1[idx] =
                2.5 + (2.0 * om(0, 2) - 10.0 * om(0, 1)) / (5.0 * om(0, 0));
            r.z2[idx] = om(1, 1) / om(0, 0);
            let mirror = j * m + i;
            r.k[mirror] = r.k[idx];
            r.z0[mirror] = r.z0[idx];
            r.z1[mirror] = r.z1[idx];
            r.z2[mirror] = r.z2[idx];
        }
    }
}

/// Stanton & Murillo's effective screening length (cm), electrons (with
/// their Fermi energy) and ions (`lam_SM`, `diffusion_support.f90:1621-1671`).
fn screening_length<M: MathPolicy>(
    nc: usize,
    t: f64,
    z: &[f64],
    nd: &[f64],
) -> f64 {
    let ne = nd[nc];
    let kt = BOLTZM * t;
    let q = Q_ELECTRON;
    let ef = HBAR * HBAR * M::pow(3.0 * PI * PI * ne, 2.0 / 3.0)
        / (2.0 * M_ELECTRON);
    let ef23 = (2.0 / 3.0) * ef;
    let lam_e =
        M::pow(4.0 * PI * q * q * ne / M::sqrt(kt * kt + ef23 * ef23), -0.5);
    let mut rhotot = 0.0;
    for i in 0..nc {
        rhotot += z[i] * q * nd[i];
    }
    let mut sum = 1.0 / (lam_e * lam_e);
    for i in 0..nc {
        let ai = M::pow(z[i] * q / ((4.0 / 3.0) * PI * rhotot), 1.0 / 3.0);
        let gam = z[i] * z[i] * q * q / (ai * kt);
        let lam2 = if nd[i] < 1.0e-20 {
            1.0e198
        } else {
            kt / (4.0 * PI * (z[i] * q) * (z[i] * q) * nd[i])
        };
        sum += 1.0 / (lam2 * (1.0 + 3.0 * gam));
    }
    M::pow(sum, -0.5)
}
