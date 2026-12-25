// SPDX-License-Identifier: GPL-3.0-or-later
//! The CGS Burgers system at a face and its solution.

use super::coeffs::Resist;
use super::FaceError;
use crate::dense::{lu_factor, lu_solve};

/// Power of two nearest below `x > 0` (`2^floor(log2 x)`), exact.
fn pow2_floor(x: f64) -> f64 {
    let e = (x.to_bits() >> 52) & 0x7ff;
    f64::from_bits(e << 52)
}

/// Units of the system, as powers of two so that scaling adds no rounding:
/// each ion's momentum row and each particle's heat-flow row over its
/// number density (every entry of a trace particle's row is proportional
/// to its density, so the row then no longer depends on it), the mass-flux
/// and current rows over their totals, and the electric field in units of
/// the majority ion's friction per particle. Returns the row factors and
/// the field's column factor.
///
/// MESA factors the system as built, and its trace classes' velocities
/// lose accuracy as about `1e-16 / X` against a 50-digit solve of the same
/// matrix; in these units, with one refinement, they agree within 2.3e-15
/// (`#2225`).
fn scaling(
    a: &[f64],
    z: &[f64],
    nd: &[f64],
    k: &[f64],
    thermal: bool,
) -> (Vec<f64>, f64) {
    let m = a.len();
    let n = size(m, thermal);
    let mut rows = vec![1.0_f64; n];
    for i in 0..m - 1 {
        rows[i] = 1.0 / pow2_floor(nd[i]);
    }
    if thermal {
        for i in 0..m {
            rows[i + m - 1] = 1.0 / pow2_floor(nd[i]);
        }
    }
    let (mut mass, mut charge) = (0.0, 0.0);
    for j in 0..m {
        mass += a[j] * nd[j];
        charge += z[j].abs() * nd[j];
    }
    rows[if thermal { n - 2 } else { m - 1 }] = 1.0 / pow2_floor(mass);
    rows[n - 1] = 1.0 / pow2_floor(charge);
    let mut i0 = 0;
    for i in 1..m - 1 {
        if nd[i] > nd[i0] {
            i0 = i;
        }
    }
    let mut friction = 0.0;
    for l in (0..m).filter(|&l| l != i0) {
        friction += k[i0 * m + l];
    }
    (rows, pow2_floor(friction / nd[i0]))
}

/// The row-major `(n, n)` matrix `d` with rows times `rows` and the last
/// column times `col_e`.
fn scaled(d: &[f64], n: usize, rows: &[f64], col_e: f64) -> Vec<f64> {
    let mut out = d.to_vec();
    for r in 0..n {
        for c in 0..n {
            out[r * n + c] *= rows[r];
        }
        out[r * n + n - 1] *= col_e;
    }
    out
}

/// Unknowns of the system for `m` particles.
fn size(m: usize, thermal: bool) -> usize {
    if thermal {
        2 * m + 1
    } else {
        m + 1
    }
}

/// LU factors of a row-major `(n, n)` matrix, in the column-major layout
/// of [`lu_factor`].
fn factor(d: &[f64], n: usize) -> Result<(Vec<f64>, Vec<usize>), FaceError> {
    let mut lu = vec![0.0_f64; n * n];
    for row in 0..n {
        for col in 0..n {
            lu[col * n + row] = d[row * n + col];
        }
    }
    let mut piv = vec![0_usize; n];
    lu_factor(&mut lu, n, &mut piv).map_err(|()| {
        FaceError(format!("singular Burgers system (n = {n})"))
    })?;
    Ok((lu, piv))
}

/// Coefficients of the Burgers solution: velocity per unit of each force.
#[derive(Debug, Clone)]
pub(super) struct Gradients {
    /// Per particle: gravity, temperature gradient, radiative force.
    pub(super) ap: Vec<f64>,
    pub(super) at: Vec<f64>,
    pub(super) ar: Vec<f64>,
    /// Row-major `(m, m)`: `ax[i * m + j]`, response of particle `i` to
    /// the concentration gradient of particle `j`.
    pub(super) ax: Vec<f64>,
    pub(super) e_apr: [f64; 3],
    pub(super) e_ax: Vec<f64>,
}

impl Gradients {
    /// `w * self + (1 - w) * other`.
    pub(super) fn blend(&self, other: &Self, w: f64) -> Self {
        let mix = |p: &[f64], q: &[f64]| -> Vec<f64> {
            p.iter()
                .zip(q)
                .map(|(x, y)| w * x + (1.0 - w) * y)
                .collect()
        };
        Self {
            ap: mix(&self.ap, &other.ap),
            at: mix(&self.at, &other.at),
            ar: mix(&self.ar, &other.ar),
            ax: mix(&self.ax, &other.ax),
            e_apr: [
                w * self.e_apr[0] + (1.0 - w) * other.e_apr[0],
                w * self.e_apr[1] + (1.0 - w) * other.e_apr[1],
                w * self.e_apr[2] + (1.0 - w) * other.e_apr[2],
            ],
            e_ax: mix(&self.e_ax, &other.e_ax),
        }
    }
}

/// The CGS Burgers matrix, row-major `(n, n)`: `n = 2m + 1` with the
/// heat-flow equations (`solve_burgers_cgs_with_thermal`,
/// `diffusion_support.f90:1214-1453`), `n = m + 1` without
/// (`solve_burgers_cgs_no_thermal`, `diffusion_support.f90:1055-1211`).
#[must_use]
fn burgers_matrix(
    a: &[f64],
    z: &[f64],
    nd: &[f64],
    k: &[f64],
    zd: (&[f64], &[f64], &[f64]),
    thermal: bool,
) -> Vec<f64> {
    let m = a.len();
    let n = size(m, thermal);
    let (z0, z1, z2) = zd;
    let mut d = vec![0.0_f64; n * n];
    // Momentum equations of the ions.
    for i in 0..m - 1 {
        for j in 0..m {
            d[i * n + j] = if j == i {
                let mut s = 0.0;
                for l in (0..m).filter(|&l| l != j) {
                    s -= k[i * m + l];
                }
                s
            } else {
                k[i * m + j]
            };
        }
        if thermal {
            for j in 0..m {
                d[i * n + j + m] = if j == i {
                    let mut s = 0.0;
                    for l in (0..m).filter(|&l| l != j) {
                        let x = i * m + l;
                        s += k[x] * z0[x] * a[l] / (a[i] + a[l]);
                    }
                    s
                } else {
                    let x = i * m + j;
                    -k[x] * z0[x] * a[i] / (a[i] + a[j])
                };
            }
        }
        d[i * n + n - 1] = nd[i] * z[i];
    }
    if thermal {
        // Heat-flow equations of every particle.
        for i in 0..m {
            let row = i + m - 1;
            for j in 0..m {
                d[row * n + j] = if j == i {
                    let mut s = 0.0;
                    for l in (0..m).filter(|&l| l != j) {
                        let x = i * m + l;
                        s += 2.5 * k[x] * z0[x] * a[l] / (a[i] + a[l]);
                    }
                    s
                } else {
                    let x = i * m + j;
                    -2.5 * k[x] * z0[x] * a[j] / (a[i] + a[j])
                };
            }
            for j in 0..m {
                d[row * n + j + m] = if j == i {
                    let x = i * m + j;
                    let mut s = -0.4 * k[x] * z2[x];
                    for l in (0..m).filter(|&l| l != j) {
                        let x = i * m + l;
                        let den = (a[i] + a[l]) * (a[i] + a[l]);
                        s -= k[x]
                            * ((3.0 * a[i] * a[i] + a[l] * a[l] * z1[x]) / den
                                + 0.8 * z2[x] * a[i] * a[l] / den);
                    }
                    s
                } else {
                    let x = i * m + j;
                    k[x] * (3.0 + z1[x] - 0.8 * z2[x]) * a[i] * a[j]
                        / ((a[i] + a[j]) * (a[i] + a[j]))
                };
            }
        }
    }
    // Mass flux and current vanish.
    let mass_row = if thermal { n - 2 } else { m - 1 };
    for j in 0..m {
        d[mass_row * n + j] = a[j] * nd[j];
        d[(n - 1) * n + j] = z[j] * nd[j];
    }
    d
}

/// Solves the Burgers system for the response to gravity, the temperature
/// gradient and each concentration gradient.
pub(super) fn solve(
    a: &[f64],
    z: &[f64],
    nd: &[f64],
    r: &Resist,
    thermal: bool,
) -> Result<Gradients, FaceError> {
    let m = a.len();
    let n = size(m, thermal);
    let d = burgers_matrix(a, z, nd, &r.k, (&r.z0, &r.z1, &r.z2), thermal);
    let (rows, col_e) = scaling(a, z, nd, &r.k, thermal);
    let ds = scaled(&d, n, &rows, col_e);
    let (lu, piv) = factor(&ds, n)?;
    let mut alpha = vec![0.0_f64; n];
    let mut nu = vec![0.0_f64; n];
    for i in 0..m - 1 {
        alpha[i] = nd[i] * a[i];
        nu[i] = nd[i];
    }
    if thermal {
        for i in 0..m {
            nu[i + m - 1] = 2.5 * nd[i];
        }
    }
    // Each right-hand side in the scaled system's rows, solved, refined
    // once with the residual in working precision, and the field's
    // component taken back to its unit. Without the refinement a minor
    // class keeps errors of up to 3.5e-10 of its velocity in the core (he3
    // at X 1.5e-6), with it 1e-15, against a 50-digit solve of the same
    // matrix (#2225).
    let solve1 = |v: &mut Vec<f64>| {
        for (x, r) in v.iter_mut().zip(&rows) {
            *x *= r;
        }
        let b = v.clone();
        lu_solve(&lu, n, &piv, v);
        let mut res = vec![0.0_f64; n];
        for r in 0..n {
            let mut acc = b[r];
            for c in 0..n {
                acc -= ds[r * n + c] * v[c];
            }
            res[r] = acc;
        }
        lu_solve(&lu, n, &piv, &mut res);
        for (x, d) in v.iter_mut().zip(&res) {
            *x += d;
        }
        v[n - 1] *= col_e;
    };
    solve1(&mut alpha);
    solve1(&mut nu);
    // Right-hand side `j`: `nd_j` in row `j` (ions only).
    let mut gam = vec![0.0_f64; n * n]; // gam[i * n + j]: row i, column j
    let mut col = vec![0.0_f64; n];
    for j in 0..n {
        col.fill(0.0);
        if j < m - 1 {
            col[j] = nd[j];
            solve1(&mut col);
        }
        for i in 0..n {
            gam[i * n + j] = col[i];
        }
    }
    let mut ax = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            ax[i * m + j] = gam[i * n + j];
        }
    }
    Ok(Gradients {
        ap: alpha[..m].to_vec(),
        at: nu[..m].to_vec(),
        ar: vec![0.0; m],
        ax,
        e_apr: [alpha[n - 1], nu[n - 1], 0.0],
        e_ax: (0..m).map(|i| gam[(n - 1) * n + i]).collect(),
    })
}
