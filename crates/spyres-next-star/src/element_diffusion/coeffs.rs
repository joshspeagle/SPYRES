// SPDX-License-Identifier: GPL-3.0-or-later
//! Resistance coefficients of the particle pairs at a face.

use spyres_next_num::MathPolicy;

use super::{FaceComposition, FaceState, PairCoefficients};
use crate::consts::{AMU, BOLTZM, HBAR, M_ELECTRON, PI, Q_ELECTRON};

/// Plasma coupling from which MESA's default (`diffusion_use_caplan`)
/// blends Stanton & Murillo's ion coefficients into Caplan, Bauer &
/// Freeman's (`Gamlo`, `diffusion_support.f90:406`).
const CAPLAN_GAMMA_LO: f64 = 3.0;
/// Plasma coupling above which only Caplan, Bauer & Freeman's apply
/// (`Gamhi`, `diffusion_support.f90:407`).
const CAPLAN_GAMMA_HI: f64 = 10.0;

/// Charges, number densities (cm^-3, electrons last) and resistance
/// coefficients at the face. The ion pairs take Stanton & Murillo's
/// coefficients, or, with `use_caplan` at the face's coupling `s.gam >=
/// 3`, Caplan, Bauer & Freeman's blended in (`diffusion_support.f90:
/// 403-425`); the electron pairs keep Paquette's, and so do the ion
/// pairs' `Zdiff` terms above coupling 10.
pub(super) fn resistances<M: MathPolicy>(
    a: &[f64],
    comp: &FaceComposition,
    s: &FaceState,
    pairs: &dyn PairCoefficients,
    use_caplan: bool,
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
    let gamma = s.gam;
    if gamma < CAPLAN_GAMMA_LO || !use_caplan {
        stanton_murillo::<M>(nc, s.t, a, &charge, &nd, &mut kd);
    } else if gamma <= CAPLAN_GAMMA_HI {
        let alfa =
            (CAPLAN_GAMMA_HI - gamma) / (CAPLAN_GAMMA_HI - CAPLAN_GAMMA_LO);
        let mut k2 = kd.k.clone();
        stanton_murillo::<M>(nc, s.t, a, &charge, &nd, &mut kd);
        caplan_bauer_freeman::<M>(
            nc, s.rho, s.t, a, &charge, &nd, gamma, &mut k2,
        );
        // Every entry, the electron pairs too, as MESA's array statement.
        for (k, k2) in kd.k.iter_mut().zip(&k2) {
            *k = alfa * *k + (1.0 - alfa) * *k2;
        }
    } else {
        // Only `Kdiff`: the `Zdiff` terms stay Paquette's.
        pairs.fill_ion_pairs(
            s.rho, s.t, a, &charge, &nd, &mut kd.k, &mut kd.z0, &mut kd.z1,
            &mut kd.z2,
        );
        caplan_bauer_freeman::<M>(
            nc, s.rho, s.t, a, &charge, &nd, gamma, &mut kd.k,
        );
    }
    (charge, nd, kd)
}

/// Caplan, Bauer & Freeman (2022, MNRAS 513, L52, Section 4) resistance
/// coefficients of the ion pairs, written into the `(nc, nc)` block of the
/// row-major `(m, m)` `k` (`get_CBF_coeffs`, `diffusion_support.f90:
/// 1674-1714`). `z` are the charges, `nd` the number densities (cm^-3,
/// electrons last) and `gamma` the plasma coupling.
#[allow(clippy::too_many_arguments)]
fn caplan_bauer_freeman<M: MathPolicy>(
    nc: usize,
    rho: f64,
    t: f64,
    a: &[f64],
    z: &[f64],
    nd: &[f64],
    gamma: f64,
    k: &mut [f64],
) {
    let m = nc + 1;
    // Fortran `sum` over `1:nc`, in index order.
    let mut ni_sum = 0.0;
    let mut a_num = 0.0;
    let mut z_num = 0.0;
    for i in 0..nc {
        ni_sum += nd[i];
        a_num += a[i] * nd[i];
        z_num += z[i] * nd[i];
    }
    let abar = a_num / ni_sum;
    let zbar = z_num / ni_sum;
    let mut zp6bar = 0.0;
    for j in 0..nc {
        zp6bar += M::pow(z[j], 0.6) * nd[j] / ni_sum;
    }
    let (omegap, ai, kappa) = kappa_cbf::<M>(nc, rho, t, abar, zbar, nd);
    let docp = dstar_ocp::<M>(gamma, kappa) * ai * ai * omegap;
    let kfac = BOLTZM * t / (ni_sum * zp6bar * M::pow(zbar, 0.6) * docp);
    for i in 0..nc {
        for j in 0..nc {
            k[i * m + j] = nd[i] * nd[j] * M::pow(z[i] * z[j], 0.6) * kfac;
        }
    }
}

/// The one-component-plasma diffusion coefficient `D*` of Caplan, Bauer
/// & Freeman (2022, Eq. 5), dimensionless (`get_Dstar_OCP`,
/// `diffusion_support.f90:1716-1743`).
#[allow(clippy::unreadable_literal)]
fn dstar_ocp<M: MathPolicy>(gamma: f64, kappa: f64) -> f64 {
    let (a0, a1, a2) = (1.55973, 1.10941, 1.36909);
    let (b0, b1, b2) = (0.0070782, 0.80499, 4.53523);
    let (c0, c1, c2, c3) = (2.20689, 1.351594, 1.57138, 3.34187);
    let ak = M::sqrt(PI / 3.0) * (a0 + a1 * M::pow(kappa, a2));
    let bk = b0 * M::exp(-b1 * M::pow(kappa, b2));
    let ck = c0 + c1 * erf_fit::<M>(c2 * M::pow(kappa, c3));
    M::sqrt(PI / 3.0) * ak * M::pow(gamma, -2.5) * M::exp(-bk * gamma)
        / M::ln(1.0 + ck * M::pow(gamma, -1.5) / M::sqrt(3.0))
}

/// Plasma frequency `omegap` (s^-1), ion-sphere radius `ai` (cm) and
/// screening parameter `kappa = ai / lam_e` of Caplan, Bauer & Freeman,
/// with electron screening only and the relativistic length above `rho =
/// 1e6` (`kappa_CBF`, `diffusion_support.f90:1747-1781`).
fn kappa_cbf<M: MathPolicy>(
    nc: usize,
    rho: f64,
    t: f64,
    abar: f64,
    zbar: f64,
    nd: &[f64],
) -> (f64, f64, f64) {
    let ne = nd[nc];
    let ef = (HBAR * HBAR * M::pow(3.0 * PI * PI * ne, 2.0 / 3.0))
        / (2.0 * M_ELECTRON);
    let kt = BOLTZM * t;
    let ef23 = (2.0 / 3.0) * ef;
    let lam_e_sm = M::pow(
        4.0 * PI * Q_ELECTRON * Q_ELECTRON * ne
            / M::sqrt(kt * kt + ef23 * ef23),
        -0.5,
    );
    let lam_e = if rho < 1.0e6 {
        lam_e_sm
    } else {
        let kf = M::pow(3.0 * PI * PI * ne, 1.0 / 3.0);
        let lam_e_rel = 1.0 / (2.0 * kf * M::sqrt(spyres_const::FINE / PI));
        // Fortran `min`, the first argument on a tie.
        if lam_e_sm < lam_e_rel {
            lam_e_sm
        } else {
            lam_e_rel
        }
    };
    let mut ni_tot = 0.0;
    for &n in &nd[..nc] {
        ni_tot += n;
    }
    let omegap = M::sqrt(
        4.0 * PI * ni_tot * zbar * zbar * Q_ELECTRON * Q_ELECTRON
            / (abar * AMU),
    );
    let ai = M::pow(3.0 / (4.0 * PI * ni_tot), 1.0 / 3.0);
    (omegap, ai, ai / lam_e)
}

/// Abramowitz & Stegun (1964) fit of the error function, good to 2.5e-5
/// (`bitsafe_erf_fit`, `diffusion_support.f90:1786-1798`).
#[allow(clippy::unreadable_literal)]
fn erf_fit<M: MathPolicy>(x: f64) -> f64 {
    let (p, a1, a2, a3) = (0.47047, 0.3480242, -0.0958798, 0.7478556);
    let t = 1.0 / (1.0 + p * x);
    1.0 - (a1 * t + a2 * t * t + a3 * t * t * t) * M::exp(-x * x)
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

#[cfg(test)]
mod tests {
    use super::caplan_bauer_freeman;
    use crate::consts::{AMU, M_ELECTRON};
    use spyres_next_num::{Arithmetic, MathPolicy};

    /// MESA's math library (`crmath`), as the frozen engine calls it.
    #[derive(Debug, Clone, Copy, Default)]
    struct MesaMath;

    impl MathPolicy for MesaMath {
        const ARITHMETIC: Arithmetic = Arithmetic::Exact;
        fn exp(x: f64) -> f64 {
            spyres_math::exp(x)
        }
        fn ln(x: f64) -> f64 {
            spyres_math::log(x)
        }
        fn log10(x: f64) -> f64 {
            spyres_math::log10(x)
        }
        fn pow(x: f64, y: f64) -> f64 {
            spyres_math::pow(x, y)
        }
        fn mul_add(a: f64, b: f64, c: f64) -> f64 {
            a * b + c
        }
    }

    #[test]
    fn caplan_coefficients_are_the_frozen_routine_bit_for_bit_in_mesas_math() {
        // A cooling white dwarf's carbon, oxygen and neon with traces of
        // hydrogen and helium (charges as `max(1, Z)`), from the envelope
        // to the core, both sides of the relativistic screening switch at
        // rho = 1e6, across the blend and above it.
        let a = [1.0, 4.0, 12.0, 16.0, 22.0, M_ELECTRON / AMU];
        let z = [1.0, 2.0, 6.0, 8.0, 10.0, -1.0];
        let (nc, m) = (5, 6);
        let mut n = 0;
        for x in [
            [1e-10, 1e-4, 0.3, 0.68, 0.0199],
            [0.5, 0.49, 5e-3, 4e-3, 1e-3],
        ] {
            for &rho in &[3e2, 9.99e5, 1e6, 3e7] {
                for &t in &[3e5, 1e7, 1e8] {
                    for &gamma in &[3.0, 7.5, 10.0, 180.0] {
                        let mut nd: Vec<f64> = (0..nc)
                            .map(|i| rho * x[i] / (a[i] * AMU))
                            .collect();
                        let ne = (0..nc).map(|i| z[i] * nd[i]).sum();
                        nd.push(ne);
                        let mut ours = vec![-1.0; m * m];
                        let mut theirs = ours.clone();
                        let mut d = vec![0.0; nc];
                        caplan_bauer_freeman::<MesaMath>(
                            nc, rho, t, &a, &z, &nd, gamma, &mut ours,
                        );
                        spyres_star::diffusion::support::get_cbf_coeffs(
                            nc,
                            m,
                            rho,
                            t,
                            &a,
                            &z,
                            &nd,
                            gamma,
                            &mut d,
                            &mut theirs,
                        );
                        for (k, (p, q)) in ours.iter().zip(&theirs).enumerate()
                        {
                            assert_eq!(
                                p.to_bits(),
                                q.to_bits(),
                                "rho {rho:e} T {t:e} Gamma {gamma} entry {k}"
                            );
                        }
                        // The electron row and column stay as they were.
                        assert!((0..m).all(|j| ours[nc * m + j] == -1.0
                            && ours[j * m + nc] == -1.0));
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 96);
    }
}
