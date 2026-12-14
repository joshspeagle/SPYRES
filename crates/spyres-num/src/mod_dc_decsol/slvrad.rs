//! Radau5 linear-system solve (`slvrad`) from `slvrad.dek`.

use super::{
    goto_label, invalid, ix, lo, off, Decsolc, Decsolcs, Decsols, HairerDims,
    SparseArgs,
};
use crate::mod_newton::Decsol;

/// The `z` update shared by every `slvrad` variant that has no mass matrix
/// (`slvrad.dek:46-52`), for the first `cnt` components.
fn slvrad_plain(
    z1: &mut [f64],
    z2: &mut [f64],
    z3: &mut [f64],
    f1: &[f64],
    f2: &[f64],
    f3: &[f64],
    fac1: f64,
    alphn: f64,
    betan: f64,
    cnt: usize,
) {
    for i in 0..cnt {
        let s2 = -f2[i];
        let s3 = -f3[i];
        z1[i] -= f1[i] * fac1;
        z2[i] = z2[i] + s2 * alphn - s3 * betan;
        z3[i] = z3[i] + s3 * alphn + s2 * betan;
    }
}

/// `z` update of one component with mass-matrix sums `s1`, `s2`, `s3`.
#[inline]
fn slvrad_mass_update(
    z1: &mut f64,
    z2: &mut f64,
    z3: &mut f64,
    s: (f64, f64, f64),
    fac1: f64,
    alphn: f64,
    betan: f64,
) {
    let (s1, s2, s3) = s;
    *z1 += s1 * fac1;
    *z2 = *z2 + s2 * alphn - s3 * betan;
    *z3 = *z3 + s3 * alphn + s2 * betan;
}

/// Labels 48 (dense) and 45 (banded) and the back transformation at label
/// 49 of `slvrad.dek` (`:85-120`, `:145-172`). Returns `ier` of `decsolc`.
fn slvrad_second_order<S: Decsol + Decsolc>(
    d: &HairerDims,
    fjac: &[f64],
    fac1: f64,
    alphn: f64,
    betan: f64,
    banded: bool,
    z1: &mut [f64],
    z2: &mut [f64],
    z3: &mut [f64],
    e1: &mut [f64],
    e2r: &mut [f64],
    e2i: &mut [f64],
    ip1: &mut [i32],
    ip2: &mut [i32],
    solver: &mut S,
) -> i32 {
    let (m1, m2, nm1, lde1) = (d.m1, d.m2, d.nm1, d.lde1);
    let (mle, mue) = (d.mle, d.mue);
    let abno = alphn * alphn + betan * betan;
    let mm = m1 / m2;
    for j in 1..=m2 {
        let mut sum1 = 0.0_f64;
        let mut sum2 = 0.0_f64;
        let mut sum3 = 0.0_f64;
        for k in (0..mm).rev() {
            let jkm = j + k * m2;
            sum1 = (z1[jkm - 1] + sum1) / fac1;
            let sumh = (z2[jkm - 1] + sum2) / abno;
            sum3 = (z3[jkm - 1] + sum3) / abno;
            sum2 = sumh * alphn + sum3 * betan;
            sum3 = sum3 * alphn - sumh * betan;
            if banded {
                for i in lo(j, d.mujac)..=nm1.min(j + d.mljac) {
                    let im1 = i + m1;
                    let ffja = fjac[ix(d.ldjac, i + d.mujac + 1 - j, jkm)];
                    z1[im1 - 1] += ffja * sum1;
                    z2[im1 - 1] += ffja * sum2;
                    z3[im1 - 1] += ffja * sum3;
                }
            } else {
                for i in 1..=nm1 {
                    let im1 = i + m1;
                    z1[im1 - 1] += fjac[ix(d.ldjac, i, jkm)] * sum1;
                    z2[im1 - 1] += fjac[ix(d.ldjac, i, jkm)] * sum2;
                    z3[im1 - 1] += fjac[ix(d.ldjac, i, jkm)] * sum3;
                }
            }
        }
    }
    let (ml, mu) = if banded { (mle, mue) } else { (nm1, nm1) };
    let _ = solver.decsol(1, nm1, lde1, e1, ml, mu, &mut z1[m1..], ip1);
    let ier = solver.decsolc(
        1,
        nm1,
        lde1,
        e2r,
        e2i,
        ml,
        mu,
        &mut z2[m1..],
        &mut z3[m1..],
        ip2,
    );
    // Label 49.
    for i in (1..=m1).rev() {
        let mpi = m2 + i;
        z1[i - 1] = (z1[i - 1] + z1[mpi - 1]) / fac1;
        let z2i = z2[i - 1] + z2[mpi - 1];
        let z3i = z3[i - 1] + z3[mpi - 1];
        z3[i - 1] = (z3i * alphn - z2i * betan) / abno;
        z2[i - 1] = (z2i * alphn + z3i * betan) / abno;
    }
    ier
}

/// `slvrad` (`slvrad.dek:1-335`): solves the Radau5 linear systems with the
/// factored real matrix `E1` and complex matrix `E2` for `ijob` 1 to 15
/// (14 shares label 13 and then joins label 45). `e2r`, `e2i` are the
/// factored complex matrix; `z1`, `z2`, `z3` hold the right-hand sides and
/// are overwritten with the solution. Returns `ier` of the last solve.
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`slvrad.dek:332-334`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn slvrad<S: Decsol + Decsols + Decsolc + Decsolcs>(
    d: &HairerDims,
    fjac: &[f64],
    fmas: &[f64],
    fac1: f64,
    alphn: f64,
    betan: f64,
    e1: &mut [f64],
    e2r: &mut [f64],
    e2i: &mut [f64],
    z1: &mut [f64],
    z2: &mut [f64],
    z3: &mut [f64],
    f1: &[f64],
    f2: &[f64],
    f3: &[f64],
    ip1: &mut [i32],
    ip2: &mut [i32],
    ijob: i32,
    sp: &SparseArgs<'_>,
    sa: &mut [f64],
    sar: &mut [f64],
    sai: &mut [f64],
    solver: &mut S,
) -> i32 {
    let (n, m1, nm1, lde1) = (d.n, d.m1, d.nm1, d.lde1);
    let (mle, mue, ldmas) = (d.mle, d.mue, d.ldmas);
    // Mass-matrix sums for component `i` over the columns `jr`, with the
    // `f` offset `joff` (0 for n-sized, `m1` for second-order systems).
    let mass_sums = |i: usize,
                     jr: std::ops::RangeInclusive<usize>,
                     full: bool,
                     joff: usize,
                     f1: &[f64],
                     f2: &[f64],
                     f3: &[f64]|
     -> (f64, f64, f64) {
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        for j in jr {
            let bb = if full {
                fmas[ix(ldmas, i, j)]
            } else {
                fmas[ix(ldmas, off(i, d.mbdiag, j), j)]
            };
            s1 -= bb * f1[j + joff - 1];
            s2 -= bb * f2[j + joff - 1];
            s3 -= bb * f3[j + joff - 1];
        }
        (s1, s2, s3)
    };
    match goto_label(ijob) {
        1 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            let _ = solver.decsol(1, n, lde1, e1, n, n, z1, ip1);
            solver.decsolc(1, n, lde1, e2r, e2i, n, n, z2, z3, ip2)
        }
        8 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            let _ = solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, z1);
            solver.decsolcs(1, n, sp.nzmax, sp.ia, sp.ja, sar, sai, z2, z3)
        }
        11 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            slvrad_second_order(
                d, fjac, fac1, alphn, betan, false, z1, z2, z3, e1, e2r, e2i,
                ip1, ip2, solver,
            )
        }
        2 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            let _ = solver.decsol(1, n, lde1, e1, mle, mue, z1, ip1);
            solver.decsolc(1, n, lde1, e2r, e2i, mle, mue, z2, z3, ip2)
        }
        12 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, n);
            slvrad_second_order(
                d, fjac, fac1, alphn, betan, true, z1, z2, z3, e1, e2r, e2i,
                ip1, ip2, solver,
            )
        }
        3 | 4 | 5 | 9 => {
            for i in 1..=n {
                let s = if ijob == 5 {
                    mass_sums(i, 1..=n, true, 0, f1, f2, f3)
                } else {
                    mass_sums(
                        i,
                        lo(i, d.mlmas)..=n.min(i + d.mumas),
                        false,
                        0,
                        f1,
                        f2,
                        f3,
                    )
                };
                let (a, b, c) =
                    (&mut z1[i - 1], &mut z2[i - 1], &mut z3[i - 1]);
                slvrad_mass_update(a, b, c, s, fac1, alphn, betan);
            }
            match ijob {
                9 => {
                    let _ =
                        solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, z1);
                    solver.decsolcs(
                        1, n, sp.nzmax, sp.ia, sp.ja, sar, sai, z2, z3,
                    )
                }
                4 => {
                    let _ = solver.decsol(1, n, lde1, e1, mle, mue, z1, ip1);
                    solver.decsolc(1, n, lde1, e2r, e2i, mle, mue, z2, z3, ip2)
                }
                _ => {
                    let _ = solver.decsol(1, n, lde1, e1, n, n, z1, ip1);
                    solver.decsolc(1, n, lde1, e2r, e2i, n, n, z2, z3, ip2)
                }
            }
        }
        13..=15 => {
            slvrad_plain(z1, z2, z3, f1, f2, f3, fac1, alphn, betan, m1);
            for i in 1..=nm1 {
                let im1 = i + m1;
                let s = if ijob == 15 {
                    mass_sums(i, 1..=nm1, true, m1, f1, f2, f3)
                } else {
                    mass_sums(
                        i,
                        lo(i, d.mlmas)..=nm1.min(i + d.mumas),
                        false,
                        m1,
                        f1,
                        f2,
                        f3,
                    )
                };
                let (a, b, c) =
                    (&mut z1[im1 - 1], &mut z2[im1 - 1], &mut z3[im1 - 1]);
                slvrad_mass_update(a, b, c, s, fac1, alphn, betan);
            }
            slvrad_second_order(
                d,
                fjac,
                fac1,
                alphn,
                betan,
                ijob == 14,
                z1,
                z2,
                z3,
                e1,
                e2r,
                e2i,
                ip1,
                ip2,
                solver,
            )
        }
        6 => 0,
        _ => invalid("slvrad", ijob),
    }
}
