// SPDX-License-Identifier: GPL-3.0-or-later
//! The CGS Burgers system at a face and its solution.

use super::coeffs::Resist;
use super::FaceError;
use crate::dense::{lu_factor, lu_factor_n};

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
/// gradient, each concentration gradient, and optionally the
/// radiative-acceleration column
/// (`beta(i) = -nd(i) * A(i) * amu * rad_accel(i)`,
/// `diffusion_support.f90:1133-1135, 1168-1174`).
pub(super) fn solve_with_rad(
    a: &[f64],
    z: &[f64],
    nd: &[f64],
    r: &Resist,
    thermal: bool,
    rad_accel: Option<&[f64]>,
) -> Result<Gradients, FaceError> {
    let m = a.len();
    let n = size(m, thermal);
    let d = burgers_matrix(a, z, nd, &r.k, (&r.z0, &r.z1, &r.z2), thermal);
    let (rows, col_e) = scaling(a, z, nd, &r.k, thermal);
    let ds = scaled(&d, n, &rows, col_e);
    // Fixed sizes for the case's eight classes without radiative levitation:
    // the same operations in the same order, with loop bounds the compiler
    // knows.
    if rad_accel.is_none() {
        match (m, thermal) {
            (9, true) => {
                return solve_n::<19, 361, 10, 190>(a, nd, &ds, &rows, col_e, m)
            }
            (9, false) => {
                return solve_n::<10, 100, 10, 100>(a, nd, &ds, &rows, col_e, m)
            }
            _ => {}
        }
    }
    solve_general_with_rad(a, nd, &ds, &rows, col_e, m, n, rad_accel)
}

/// The part of [`solve_with_rad`] after scaling for any size `n` (`m` particles).
#[cfg(test)]
fn solve_general(
    a: &[f64],
    nd: &[f64],
    ds: &[f64],
    rows: &[f64],
    col_e: f64,
    m: usize,
    n: usize,
) -> Result<Gradients, FaceError> {
    solve_general_with_rad(a, nd, ds, rows, col_e, m, n, None)
}

#[allow(clippy::too_many_arguments)]
fn solve_general_with_rad(
    a: &[f64],
    nd: &[f64],
    ds: &[f64],
    rows: &[f64],
    col_e: f64,
    m: usize,
    n: usize,
    rad_accel: Option<&[f64]>,
) -> Result<Gradients, FaceError> {
    let (lu, piv) = factor(ds, n)?;
    // The right-hand sides as the columns of `b` (row-major, `n x w`): the
    // pressure term, the thermal term, one per ion class, and optionally the
    // radiative-acceleration term.
    let has_rad = rad_accel.is_some();
    let w = m + 1 + usize::from(has_rad);
    let mut b = vec![0.0_f64; n * w];
    for i in 0..m - 1 {
        b[i * w] = nd[i] * a[i];
        b[i * w + 1] = nd[i];
        b[i * w + 2 + i] = nd[i];
        if let Some(rad) = rad_accel {
            b[i * w + m + 1] = -nd[i] * a[i] * crate::consts::AMU * rad[i];
        }
    }
    if n == 2 * m + 1 {
        for i in 0..m {
            b[(i + m - 1) * w + 1] = 2.5 * nd[i];
        }
    }
    for (i, r) in rows.iter().enumerate() {
        for x in &mut b[i * w..(i + 1) * w] {
            *x *= r;
        }
    }
    // One step of refinement on the residual, column by column the same
    // operations as a single solve.
    let rhs = b.clone();
    lu_solve_columns(&lu, n, &piv, &mut b, w);
    let mut res = rhs;
    for r in 0..n {
        for c in 0..n {
            let f = ds[r * n + c];
            for q in 0..w {
                res[r * w + q] -= f * b[c * w + q];
            }
        }
    }
    lu_solve_columns(&lu, n, &piv, &mut res, w);
    for (x, d) in b.iter_mut().zip(&res) {
        *x += d;
    }
    for x in &mut b[(n - 1) * w..] {
        *x *= col_e;
    }
    let col = |q: usize, i: usize| b[i * w + q];
    let mut ax = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m - 1 {
            ax[i * m + j] = col(2 + j, i);
        }
    }
    let ar = if has_rad {
        (0..m).map(|i| col(m + 1, i)).collect()
    } else {
        vec![0.0; m]
    };
    let e_ar = if has_rad { col(m + 1, n - 1) } else { 0.0 };
    Ok(Gradients {
        ap: (0..m).map(|i| col(0, i)).collect(),
        at: (0..m).map(|i| col(1, i)).collect(),
        ar,
        ax,
        e_apr: [col(0, n - 1), col(1, n - 1), e_ar],
        e_ax: (0..m)
            .map(|j| if j < m - 1 { col(2 + j, n - 1) } else { 0.0 })
            .collect(),
    })
}

/// The part of [`solve_with_rad`] after scaling for a system of fixed size `N`
/// (`NN = N * N`) with `W` right-hand sides (`NW = N * W`).
fn solve_n<const N: usize, const NN: usize, const W: usize, const NW: usize>(
    a: &[f64],
    nd: &[f64],
    ds: &[f64],
    rows: &[f64],
    col_e: f64,
    m: usize,
) -> Result<Gradients, FaceError> {
    debug_assert_eq!(W, m + 1);
    let mut lu = [0.0_f64; NN];
    for row in 0..N {
        for col in 0..N {
            lu[col * N + row] = ds[row * N + col];
        }
    }
    let mut piv = [0_usize; N];
    lu_factor_n::<N, NN>(&mut lu, &mut piv).map_err(|()| {
        FaceError(format!("singular Burgers system (n = {N})"))
    })?;
    let mut b = [0.0_f64; NW];
    for i in 0..m - 1 {
        b[i * W] = nd[i] * a[i];
        b[i * W + 1] = nd[i];
        b[i * W + 2 + i] = nd[i];
    }
    if N == 2 * m + 1 {
        for i in 0..m {
            b[(i + m - 1) * W + 1] = 2.5 * nd[i];
        }
    }
    for i in 0..N {
        for q in 0..W {
            b[i * W + q] *= rows[i];
        }
    }
    let rhs = b;
    solve_columns_n::<N, NN, W, NW>(&lu, &piv, &mut b);
    let mut res = rhs;
    for r in 0..N {
        for c in 0..N {
            let f = ds[r * N + c];
            for q in 0..W {
                res[r * W + q] -= f * b[c * W + q];
            }
        }
    }
    solve_columns_n::<N, NN, W, NW>(&lu, &piv, &mut res);
    for (x, d) in b.iter_mut().zip(&res) {
        *x += d;
    }
    for x in &mut b[(N - 1) * W..] {
        *x *= col_e;
    }
    let col = |q: usize, i: usize| b[i * W + q];
    let mut ax = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m - 1 {
            ax[i * m + j] = col(2 + j, i);
        }
    }
    Ok(Gradients {
        ap: (0..m).map(|i| col(0, i)).collect(),
        at: (0..m).map(|i| col(1, i)).collect(),
        ar: vec![0.0; m],
        ax,
        e_apr: [col(0, N - 1), col(1, N - 1), 0.0],
        e_ax: (0..m)
            .map(|j| if j < m - 1 { col(2 + j, N - 1) } else { 0.0 })
            .collect(),
    })
}

/// [`lu_solve_columns`] for fixed sizes.
fn solve_columns_n<
    const N: usize,
    const NN: usize,
    const W: usize,
    const NW: usize,
>(
    lu: &[f64; NN],
    piv: &[usize; N],
    b: &mut [f64; NW],
) {
    for (j, &p) in piv.iter().enumerate() {
        if p != j {
            for q in 0..W {
                b.swap(j * W + q, p * W + q);
            }
        }
    }
    for j in 0..N {
        for i in j + 1..N {
            let l = lu[j * N + i];
            for q in 0..W {
                b[i * W + q] -= l * b[j * W + q];
            }
        }
    }
    for j in (0..N).rev() {
        let d = lu[j * N + j];
        for q in 0..W {
            b[j * W + q] /= d;
        }
        for i in 0..j {
            let u = lu[j * N + i];
            for q in 0..W {
                b[i * W + q] -= u * b[j * W + q];
            }
        }
    }
}

/// [`crate::dense::lu_solve`] for the `w` columns of `b` (row-major `n x w`) at once,
/// each column with the same operations in the same order.
fn lu_solve_columns(
    lu: &[f64],
    n: usize,
    piv: &[usize],
    b: &mut [f64],
    w: usize,
) {
    for (j, &p) in piv.iter().enumerate().take(n) {
        if p != j {
            for q in 0..w {
                b.swap(j * w + q, p * w + q);
            }
        }
    }
    for j in 0..n {
        for i in j + 1..n {
            let l = lu[j * n + i];
            for q in 0..w {
                b[i * w + q] -= l * b[j * w + q];
            }
        }
    }
    for j in (0..n).rev() {
        let d = lu[j * n + j];
        for q in 0..w {
            b[j * w + q] /= d;
        }
        for i in 0..j {
            let u = lu[j * n + i];
            for q in 0..w {
                b[i * w + q] -= u * b[j * w + q];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        burgers_matrix, factor, scaled, scaling, size, solve_general, solve_n,
        Gradients,
    };
    use crate::consts::{AMU, M_ELECTRON};
    use crate::element_diffusion::coeffs::resistances;
    use crate::element_diffusion::{
        face_composition, CellComposition, FaceState, Paquette,
    };
    use spyres_next_num::Exact;

    const A: [f64; 8] = [1.0, 3.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0];

    /// The scaled Burgers system at a face between two cells of mass
    /// fractions `x_out`, `x_in` and charges `z`, at `t` (K) and `rho`
    /// (g cm^-3): `(a, nd, ds, rows, col_e)`.
    #[allow(clippy::type_complexity)]
    fn system(
        x_out: &[f64; 8],
        x_in: &[f64; 8],
        z: &[f64; 8],
        t: f64,
        rho: f64,
        thermal: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let mut a = A.to_vec();
        a.push(M_ELECTRON / AMU);
        let outer = CellComposition::new(x_out, z, &a);
        let inner = CellComposition::new(x_in, z, &a);
        let comp = face_composition(&outer, &inner, &a, 0.5, 1e-9, -1e-10);
        let s = FaceState {
            t,
            rho,
            eta: -1.0,
            grav: 1e5,
            dln_t_dr: -1e-10,
            limit_coeff: 1.0,
            xm: 1e30,
            dr: 1e8,
            dt: 1e14,
            gam: 0.0,
        };
        let pq = Paquette::<Exact>::new();
        let (charge, nd, r) = resistances::<Exact>(&a, &comp, &s, &pq, true);
        let n = size(a.len(), thermal);
        let d = burgers_matrix(
            &a,
            &charge,
            &nd,
            &r.k,
            (&r.z0, &r.z1, &r.z2),
            thermal,
        );
        let (rows, col_e) = scaling(&a, &charge, &nd, &r.k, thermal);
        let ds = scaled(&d, n, &rows, col_e);
        (a, nd, ds, rows, col_e)
    }

    fn bits(g: &Gradients) -> Vec<u64> {
        g.ap.iter()
            .chain(&g.at)
            .chain(&g.ar)
            .chain(&g.ax)
            .chain(&g.e_apr)
            .chain(&g.e_ax)
            .map(|v| v.to_bits())
            .collect()
    }

    /// Guards the fixed-size solve (`solve_n`): for the case's eight
    /// classes, with and without the heat-flow terms, it gives the general
    /// solve's every coefficient bit for bit, on faces where the
    /// factorisation pivots.
    #[test]
    fn the_fixed_size_burgers_solve_is_the_general_one_bit_for_bit() {
        let solar = [0.70, 3e-5, 0.28, 3e-3, 1e-3, 9e-3, 2e-3, 2e-3];
        let helium = [1e-4, 1e-6, 0.98, 3e-3, 1e-2, 3e-3, 2e-3, 2e-3];
        let trace = [0.999_99, 1e-12, 1e-8, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12];
        let full_z = [1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0];
        let part_z = [1.0, 1.5, 1.8, 4.0, 4.5, 5.0, 6.0, 7.0];
        let faces = [
            (solar, solar, full_z, 1.5e7, 100.0),
            (solar, helium, full_z, 2.0e7, 150.0),
            (solar, solar, part_z, 2.0e5, 1e-3),
            (trace, solar, part_z, 5.0e4, 1e-6),
            (helium, helium, full_z, 1.0e8, 1e4),
        ];
        let mut pivoted = [0_usize; 2];
        for (x_out, x_in, z, t, rho) in faces {
            for (i, thermal) in [true, false].into_iter().enumerate() {
                let (a, nd, ds, rows, col_e) =
                    system(&x_out, &x_in, &z, t, rho, thermal);
                let m = a.len();
                let n = size(m, thermal);
                let (_, piv) = factor(&ds, n).expect("factor");
                if piv.iter().enumerate().any(|(j, &p)| p != j) {
                    pivoted[i] += 1;
                }
                let general = solve_general(&a, &nd, &ds, &rows, col_e, m, n)
                    .expect("general");
                let fixed = if thermal {
                    solve_n::<19, 361, 10, 190>(&a, &nd, &ds, &rows, col_e, m)
                } else {
                    solve_n::<10, 100, 10, 100>(&a, &nd, &ds, &rows, col_e, m)
                }
                .expect("fixed");
                assert_eq!(
                    bits(&general),
                    bits(&fixed),
                    "T {t:e}, rho {rho:e}, thermal {thermal}"
                );
            }
        }
        // The factorisation swaps rows, with and without the heat-flow
        // terms (on these faces it always does).
        assert!(pivoted.iter().all(|&p| p > 0), "{pivoted:?}");
    }

    #[test]
    fn solve_with_rad_produces_nonzero_ar_and_conserves_mass_and_charge() {
        let mut a = A.to_vec();
        a.push(M_ELECTRON / AMU);
        let x = [0.70, 3e-5, 0.28, 3e-3, 1e-3, 9e-3, 2e-3, 2e-3];
        let z = [1.0, 2.0, 2.0, 6.0, 7.0, 8.0, 10.0, 12.0];
        let outer = CellComposition::new(&x, &z, &a);
        let inner = CellComposition::new(&x, &z, &a);
        let comp = face_composition(&outer, &inner, &a, 0.5, 1e-9, -1e-10);
        let s = FaceState {
            t: 2.0e5,
            rho: 1.0e-4,
            eta: -3.0,
            grav: 1.0e5,
            dln_t_dr: -1.0e-10,
            limit_coeff: 1.0,
            xm: 1.0e28,
            dr: 1.0e7,
            dt: 1.0e10,
            gam: 0.0,
        };
        let pq = Paquette::<Exact>::new();
        let (charge, nd, r) = resistances::<Exact>(&a, &comp, &s, &pq, false);
        let mut rad = vec![0.0_f64; a.len() - 1];
        rad[7] = 1.0e6;
        let g = super::solve_with_rad(&a, &charge, &nd, &r, true, Some(&rad))
            .expect("solve_with_rad");
        assert!(
            g.ar[7] > 0.0,
            "expected positive outward v_rad, got {}",
            g.ar[7]
        );
        let mass_flux: f64 = (0..a.len()).map(|j| a[j] * nd[j] * g.ar[j]).sum();
        let charge_flux: f64 =
            (0..a.len()).map(|j| charge[j] * nd[j] * g.ar[j]).sum();
        let scale: f64 =
            (0..a.len()).map(|j| (a[j] * nd[j] * g.ar[j]).abs()).sum();
        assert!(mass_flux.abs() <= 1.0e-12 * scale);
        assert!(charge_flux.abs() <= 1.0e-12 * scale);
    }
}
