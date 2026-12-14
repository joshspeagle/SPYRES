//! Radau5 error estimate (`estrad`) from `estrad.dek`.

use super::{
    goto_label, invalid, ix, lo, off, Decsols, HairerDims, SparseArgs,
};
use crate::mod_newton::Decsol;
use spyres_math::f_max_mesa;

/// Right-hand-side callback of `estrad`: `fcn(n, x, h, y, f, lrpar, rpar,
/// lipar, ipar, ier)` of `num_fcn.dek` (the parameter arrays belong to the
/// closure). Returns `ier`.
pub type EstradFcn<'a> =
    dyn FnMut(usize, f64, f64, &[f64], &mut [f64]) -> i32 + 'a;

/// Scalars `estrad` reads.
#[derive(Clone, Copy, Debug)]
pub struct EstradScalars {
    /// Number of components entering the refined error norm (`nerror`).
    pub nerror: usize,
    /// Step size.
    pub h: f64,
    /// Error-estimator weights `dd1`, `dd2`, `dd3`.
    pub dd: [f64; 3],
    /// Current abscissa.
    pub x: f64,
    /// `fac1` of the Radau5 step.
    pub fac1: f64,
    /// First step flag.
    pub first: bool,
    /// Previous step rejected flag.
    pub reject: bool,
}

/// Second-order-structure back substitution shared by labels 48/45 and
/// 41/42 of `estrad.dek` (`:74-90`, `:106-122`, `:278-294`, `:299-315`).
fn estrad_second_order<S: Decsol>(
    d: &HairerDims,
    fjac: &[f64],
    fac1: f64,
    e1: &mut [f64],
    cont: &mut [f64],
    ip1: &mut [i32],
    solver: &mut S,
    banded: bool,
) -> i32 {
    let (m1, m2, nm1, lde1) = (d.m1, d.m2, d.nm1, d.lde1);
    let mm = m1 / m2;
    for j in 1..=m2 {
        let mut sum1 = 0.0_f64;
        for k in (0..mm).rev() {
            sum1 = spyres_math::f_div_mesa(
                spyres_math::f_add_mesa(cont[j + k * m2 - 1], sum1),
                fac1,
            );
            if banded {
                for i in lo(j, d.mujac)..=nm1.min(j + d.mljac) {
                    cont[i + m1 - 1] = spyres_math::f_add_mesa(
                        cont[i + m1 - 1],
                        spyres_math::f_mul_mesa(
                            fjac[ix(d.ldjac, i + d.mujac + 1 - j, j + k * m2)],
                            sum1,
                        ),
                    );
                }
            } else {
                for i in 1..=nm1 {
                    cont[i + m1 - 1] = spyres_math::f_add_mesa(
                        cont[i + m1 - 1],
                        spyres_math::f_mul_mesa(
                            fjac[ix(d.ldjac, i, j + k * m2)],
                            sum1,
                        ),
                    );
                }
            }
        }
    }
    let ier = if banded {
        solver.decsol(1, nm1, lde1, e1, d.mle, d.mue, &mut cont[m1..], ip1)
    } else {
        solver.decsol(1, nm1, lde1, e1, nm1, nm1, &mut cont[m1..], ip1)
    };
    for i in (1..=m1).rev() {
        cont[i - 1] = spyres_math::f_div_mesa(
            spyres_math::f_add_mesa(cont[i - 1], cont[m2 + i - 1]),
            fac1,
        );
    }
    ier
}

/// `estrad` (`estrad.dek:1-332`): the Radau5 error estimate. Forms
/// `cont = (dd1*z1 + dd2*z2 + dd3*z3)/h + y0` (through the mass matrix for
/// `ijob` 3 to 5 and 9 to 15), solves with the factored `E1`, and sets
/// `err` to the scaled rms norm; on the first or a rejected step with
/// `err >= 1` it refines the estimate with one more evaluation of `fcn`.
/// Updates `nfcn` and `err`; returns `ier`.
///
/// Reproduced as upstream: for `ijob = 9` the sparse solve
/// (`estrad.dek:152`) is applied to `z1`, not to `cont`, the vector the
/// other variants solve and `err` is computed from; and the refinement
/// dispatch at `estrad.dek:272` sends `ijob = 8` to the invalid branch
/// although the first dispatch accepts it.
///
/// # Panics
///
/// Panics for `ijob` 7 and 10, where label 55 stops (`estrad.dek:329-331`, `mesa_error`). A value
/// outside `1..=15` continues at label 1 as the computed `GOTO` does.
pub fn estrad<S: Decsol + Decsols>(
    d: &HairerDims,
    sc: &EstradScalars,
    fjac: &[f64],
    fmas: &[f64],
    fcn: &mut EstradFcn<'_>,
    nfcn: &mut i32,
    y0: &[f64],
    y: &[f64],
    ijob: i32,
    e1: &mut [f64],
    z1: &mut [f64],
    z2: &[f64],
    z3: &[f64],
    cont: &mut [f64],
    f1: &mut [f64],
    f2: &mut [f64],
    ip1: &mut [i32],
    scal: &[f64],
    err: &mut f64,
    sp: &SparseArgs<'_>,
    sa: &mut [f64],
    solver: &mut S,
) -> i32 {
    let (n, m1, nm1, lde1) = (d.n, d.m1, d.nm1, d.lde1);
    let ldmas = d.ldmas;
    let (mle, mue) = (d.mle, d.mue);
    let fac1 = sc.fac1;
    let hee1 = sc.dd[0] / sc.h;
    let hee2 = sc.dd[1] / sc.h;
    let hee3 = sc.dd[2] / sc.h;
    let zsum =
        |z1: &[f64], i: usize| hee1 * z1[i] + hee2 * z2[i] + hee3 * z3[i];
    // Prefix shared by labels 1, 8, 11, 2, 12 (`estrad.dek:50-58`).
    let plain = |z1: &[f64], f2: &mut [f64], cont: &mut [f64], cnt: usize| {
        for i in 0..cnt {
            f2[i] = zsum(z1, i);
            cont[i] = f2[i] + y0[i];
        }
    };
    // Prefix of labels 3, 9, 4 (banded mass) and 5 (full mass).
    let massed =
        |z1: &[f64], f1: &mut [f64], f2: &mut [f64], cont: &mut [f64]| {
            for i in 0..n {
                f1[i] = zsum(z1, i);
            }
            for i in 1..=n {
                let mut sum = 0.0_f64;
                if ijob == 5 {
                    for j in 1..=n {
                        sum += fmas[ix(ldmas, i, j)] * f1[j - 1];
                    }
                } else {
                    for j in lo(i, d.mlmas)..=n.min(i + d.mumas) {
                        sum +=
                            fmas[ix(ldmas, off(i, d.mbdiag, j), j)] * f1[j - 1];
                    }
                }
                f2[i - 1] = sum;
                cont[i - 1] = sum + y0[i - 1];
            }
        };
    // Prefix of labels 13, 14, 15 (second order with mass matrix).
    let massed2 =
        |z1: &[f64], f1: &mut [f64], f2: &mut [f64], cont: &mut [f64]| {
            for i in 0..m1 {
                f2[i] = zsum(z1, i);
                cont[i] = f2[i] + y0[i];
            }
            for i in m1..n {
                f1[i] = zsum(z1, i);
            }
            for i in 1..=nm1 {
                let mut sum = 0.0_f64;
                if ijob == 15 {
                    for j in 1..=nm1 {
                        sum += fmas[ix(ldmas, i, j)] * f1[j + m1 - 1];
                    }
                } else {
                    for j in lo(i, d.mlmas)..=nm1.min(i + d.mumas) {
                        sum += fmas[ix(ldmas, off(i, d.mbdiag, j), j)]
                            * f1[j + m1 - 1];
                    }
                }
                let im1 = i + m1;
                f2[im1 - 1] = sum;
                cont[im1 - 1] = sum + y0[im1 - 1];
            }
        };
    let mut ier = match goto_label(ijob) {
        1 => {
            plain(z1, f2, cont, n);
            solver.decsol(1, n, lde1, e1, n, n, cont, ip1)
        }
        8 => {
            plain(z1, f2, cont, n);
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, cont)
        }
        11 => {
            plain(z1, f2, cont, n);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, false)
        }
        2 => {
            plain(z1, f2, cont, n);
            solver.decsol(1, n, lde1, e1, mle, mue, cont, ip1)
        }
        12 => {
            plain(z1, f2, cont, n);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, true)
        }
        3 | 5 => {
            massed(z1, f1, f2, cont);
            solver.decsol(1, n, lde1, e1, n, n, cont, ip1)
        }
        9 => {
            massed(z1, f1, f2, cont);
            // Upstream solves z1 here (estrad.dek:152, #1401), not cont.
            solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, z1)
        }
        4 => {
            massed(z1, f1, f2, cont);
            solver.decsol(1, n, lde1, e1, mle, mue, cont, ip1)
        }
        13 | 15 => {
            massed2(z1, f1, f2, cont);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, false)
        }
        14 => {
            massed2(z1, f1, f2, cont);
            estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, true)
        }
        6 => return 0,
        _ => invalid("estrad", ijob),
    };
    // Label 77 (`estrad.dek:254-271`).
    *err = 0.0;
    for i in 0..n {
        let t = cont[i] / scal[i];
        *err += t * t;
    }
    *err = f_max_mesa((*err / n as f64).sqrt(), 1.0e-10);
    if *err < 1.0 {
        return ier;
    }
    if sc.first || sc.reject {
        for i in 0..n {
            cont[i] += y[i];
        }
        ier = fcn(n, sc.x, sc.h, cont, f1);
        if ier != 0 {
            return ier;
        }
        *nfcn += 1;
        for i in 0..n {
            cont[i] = f1[i] + f2[i];
        }
        // `GOTO (31,32,31,32,31,32,55,55,33,55,41,42,41,42,41)`.
        ier = match goto_label(ijob) {
            1 | 3 | 5 => solver.decsol(1, n, lde1, e1, n, n, cont, ip1),
            2 | 4 | 6 => solver.decsol(1, n, lde1, e1, mle, mue, cont, ip1),
            9 => solver.decsols(1, n, sp.nzmax, sp.ia, sp.ja, sa, cont),
            11 | 13 | 15 => {
                estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, false)
            }
            12 | 14 => {
                estrad_second_order(d, fjac, fac1, e1, cont, ip1, solver, true)
            }
            // ijob 8 is rejected here (estrad.dek:272, #1402).
            _ => invalid("estrad", ijob),
        };
        *err = 0.0;
        for i in 0..sc.nerror {
            let t = cont[i] / scal[i];
            *err += t * t;
        }
        *err = f_max_mesa((*err / sc.nerror as f64).sqrt(), 1.0e-10);
    }
    ier
}
