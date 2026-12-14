// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotational splitting kernels `delta1` and `delta2`.

use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa, libm_pow,
};

use crate::gensr::{derive, vinta};

use super::{oms2_single, pi_atan, sqrtss_x86, SP_1E_6};

/// Second-order distortion term `delta1` (`delta1`,
/// `adipls/adipack.c/adipls/delta1.d.f:1-118`). Returns `(del1, del1as)`.
#[must_use]
pub fn delta1(
    cs: &[f64; 50],
    x: &[f64],
    y: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    iy: usize,
    ia: usize,
    nn: usize,
    el: f64,
) -> (Vec<f64>, Vec<f64>) {
    let pi = pi_atan();
    let ell = el * (el + 1.0_f64);
    let oms2 = oms2_single(cs);
    let sqrt_oms2 = sqrtss_x86(oms2);
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut omega = vec![0.0_f64; nn];
    for n in 1..=nn {
        omega[n - 1] = f_div_mesa(omgrtp[n - 1], f64::from(sqrt_oms2));
    }
    let mut dom = vec![0.0_f64; nn];
    derive(x, &omega, &mut dom, nn, 1, 1, 1, 1);
    let mut rho = vec![0.0_f64; nn];
    let mut xi = vec![0.0_f64; nn];
    for n in 1..=nn {
        // delta1.d.o +0x200..+0x251: `aa(5,n)` is the destination.
        rho[n - 1] = f_div_mesa(f_mul_mesa(av(5, n), av(1, n)), 4.0_f64 * pi);
        xi[n - 1] = y[(n - 1) * iy];
    }
    let mut ci = vec![0.0_f64; nn];
    let mut f1 = vec![0.0_f64; nn];
    let mut f2 = vec![0.0_f64; nn];
    if el > SP_1E_6 {
        for n in 1..=nn {
            let i = n - 1;
            let eta = f_div_mesa(y[i * iy + 1], ell);
            let xn = x[i];
            ci[i] = rho[i]
                * (libm_pow(xi[i], 2.0_f64) + libm_pow(eta, 2.0_f64) * ell)
                * libm_pow(xn, 2.0_f64);
            f1[i] = rho[i]
                * omega[i]
                * dom[i]
                * xn
                * xn
                * (xi[i] * xi[i] * xn * (ell - 1.0_f64)
                    / (4.0_f64 * ell - 1.0_f64)
                    - xi[i] * eta * xn * ell / (4.0_f64 * ell - 3.0_f64));
            f2[i] = 2.0_f64 * rho[i] * xn * xn * omega[i] * omega[i]
                / (2.0_f64 * el + 1.0_f64)
                * ((el + 1.0_f64) * (el + 2.0_f64) / (2.0_f64 * el + 3.0_f64)
                    * libm_pow(xi[i] - el * eta, 2.0_f64)
                    + el * (el - 1.0_f64) / (2.0_f64 * el - 1.0_f64)
                        * libm_pow(xi[i] + (el + 1.0_f64) * eta, 2.0_f64));
            if ci[i].is_nan() || f1[i].is_nan() || f2[i].is_nan() {
                (ci[i], f1[i], f2[i]) = delta1_terms_x86(
                    rho[i], xi[i], eta, xn, omega[i], dom[i], el, ell,
                );
            }
        }
    } else {
        for n in 1..=nn {
            let i = n - 1;
            let xn = x[i];
            ci[i] = rho[i] * libm_pow(xi[i], 2.0_f64) * libm_pow(xn, 2.0_f64);
            f1[i] = 0.0;
            f2[i] = f64::from(4.0_f32 / 3.0_f32)
                * rho[i]
                * libm_pow(xi[i], 2.0_f64)
                * libm_pow(xn, 2.0_f64)
                * omega[i]
                * omega[i];
            if ci[i].is_nan() || f2[i].is_nan() {
                (ci[i], f2[i]) =
                    delta1_terms_l0_x86(rho[i], xi[i], xn, omega[i]);
            }
        }
    }
    let mut cint = vec![0.0_f64; nn];
    let mut f1int = vec![0.0_f64; nn];
    let mut f2int = vec![0.0_f64; nn];
    vinta(x, &ci, &mut cint, nn, 1, 1);
    vinta(x, &f1, &mut f1int, nn, 1, 1);
    vinta(x, &f2, &mut f2int, nn, 1, 1);
    let mut del1 = vec![0.0_f64; nn];
    for n in 0..nn {
        f1int[n] = f_div_mesa(
            f_div_mesa(f_div_mesa(f1int[n], cint[n]), omega[n]),
            omega[n],
        );
        f2int[n] = f_div_mesa(
            f_div_mesa(f_div_mesa(f2int[n], cint[n]), omega[n]),
            omega[n],
        );
        // delta1.d.o +0xbcc..+0xbf0: `f2int(n)` is the destination.
        del1[n] = f_add_mesa(f2int[n], f1int[n]);
    }
    let as_val = 2.0_f64 / (2.0_f64 * el + 1.0_f64)
        * ((el + 1.0_f64) * (el + 2.0_f64) / (2.0_f64 * el + 3.0_f64)
            + el * (el - 1.0_f64) / (2.0_f64 * el - 1.0_f64));
    (del1, vec![as_val; nn])
}

/// Persistent `f3int` of [`delta2`] (`dimension f3int(nnmax)` in
/// `adipls/adipack.c/adipls/delta2.d.f:21`).
///
/// `f3int` is 160000 bytes, so gfortran keeps it in static zeroed `.bss`
/// (`f3int.0` in `delta2.d.o`) and ADIPLS is built without
/// `-finit-real=snan`. The first call therefore reads zeros, and every later
/// call reads what the previous call left in it (`#1320`).
#[derive(Debug, Clone, PartialEq)]
pub struct Delta2State {
    f3int: Vec<f64>,
}

impl Default for Delta2State {
    fn default() -> Self {
        Self {
            f3int: vec![0.0_f64; crate::rhs::ADIPLS_NNMAX],
        }
    }
}

/// Second-order distortion term `delta2` (`delta2`,
/// `adipls/adipack.c/adipls/delta2.d.f:1-180`). `xis` has leading dimension
/// 2, `beta` is `common/crot_split/`. Returns `(del2, del2as)`.
///
/// When `dom(nn) /= 0` upstream reads `f3int(n)` at `delta2.d.f:155` without
/// having set it on that call; `state` carries the static array that
/// upstream reads (`#1320`).
pub fn delta2(
    cs: &[f64; 50],
    beta: f64,
    x: &[f64],
    y: &[f64],
    xis: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    iy: usize,
    ia: usize,
    nn: usize,
    el: f64,
    state: &mut Delta2State,
) -> (Vec<f64>, Vec<f64>) {
    let pi = pi_atan();
    let ell = el * (el + 1.0_f64);
    let freq = f_sqrt_mesa(cs[19]);
    let oms2 = f64::from(oms2_single(cs));
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut dom = vec![0.0_f64; nn];
    derive(x, omgrtp, &mut dom, nn, 1, 1, 1, 1);
    let mut rho = vec![0.0_f64; nn];
    let mut xi = vec![0.0_f64; nn];
    let mut eta = vec![0.0_f64; nn];
    let mut ci = vec![0.0_f64; nn];
    for n in 0..nn {
        // delta2.d.o +0x1ad..+0x1f7: `aa(5,n)` is the destination.
        rho[n] =
            f_div_mesa(f_mul_mesa(av(5, n + 1), av(1, n + 1)), 4.0_f64 * pi);
        xi[n] = y[n * iy];
        eta[n] = f_div_mesa(y[n * iy + 1], ell);
    }
    for n in 0..nn {
        ci[n] = rho[n]
            * (libm_pow(xi[n], 2.0_f64) + libm_pow(eta[n], 2.0_f64) * ell)
            * libm_pow(x[n], 2.0_f64);
        if ci[n].is_nan() {
            ci[n] = ci_x86(rho[n], xi[n], eta[n], x[n], ell);
        }
    }
    let mut f1 = vec![0.0_f64; nn];
    let mut f2 = vec![0.0_f64; nn];
    let mut f3 = vec![0.0_f64; nn];
    let mut f3a = vec![0.0_f64; nn];
    let mut f3b = vec![0.0_f64; nn];
    // `real f4`
    let mut f4 = 0.0_f32;
    let xs1 = |n: usize| xis[2 * n];
    let xs2 = |n: usize| xis[2 * n + 1];
    let dom_nn_zero = dom[nn - 1] == 0.0_f64;
    if dom_nn_zero {
        for n in 0..nn {
            f1[n] = 1.0_f64 / 2.0_f64
                * (-xi[n] * xi[n]
                    + eta[n] * eta[n] * (2.0_f64 - ell)
                    + 4.0_f64 * eta[n] * xi[n])
                * rho[n]
                * x[n]
                * x[n];
            f2[n] = -(xi[n] * xs1(n) + ell * eta[n] * xs2(n))
                * x[n]
                * x[n]
                * rho[n];
            f3a[n] = -4.0_f64
                * rho[n]
                * ((el + 2.0_f64) * libm_pow(xi[n] - el * eta[n], 2.0_f64)
                    / (2.0_f64 * el + 1.0_f64)
                    / (2.0_f64 * el + 3.0_f64)
                    / (el + 1.0_f64)
                    + (el - 1.0_f64)
                        * libm_pow(xi[n] + (el + 1.0_f64) * eta[n], 2.0_f64)
                        / el
                        / (2.0_f64 * el + 1.0_f64)
                        / (2.0_f64 * el - 1.0_f64))
                * x[n]
                * x[n]
                / freq;
            f3b[n] = 2.0_f64
                * rho[n]
                * (xi[n] * xs1(n) + ell * eta[n] * xs2(n)
                    - eta[n] * xs1(n)
                    - xs2(n) * xi[n]
                    - eta[n] * xs2(n))
                * x[n]
                * x[n];
            if f1[n].is_nan()
                || f2[n].is_nan()
                || f3a[n].is_nan()
                || f3b[n].is_nan()
            {
                (f1[n], f2[n], f3a[n], f3b[n]) = delta2_dom0_terms_x86(
                    rho[n],
                    xi[n],
                    eta[n],
                    x[n],
                    xs1(n),
                    xs2(n),
                    el,
                    ell,
                    freq,
                );
            }
            f4 = (beta * beta / 2.0_f64) as f32;
        }
    } else {
        for n in 0..nn {
            let om = omgrtp[n];
            f1[n] = (xi[n]
                * xi[n]
                * (4.0_f64 * om * dom[n] * x[n] / (4.0_f64 * ell - 3.0_f64)
                    - om * om)
                + eta[n] * eta[n] * (2.0_f64 - ell) * om * om
                + eta[n]
                    * xi[n]
                    * (4.0_f64 * om * om
                        + x[n] * om * dom[n] * 6.0_f64
                            / (4.0_f64 * ell - 3.0_f64)))
                * rho[n]
                * x[n]
                * x[n];
            f2[n] =
                (xi[n] * xs1(n) + ell * eta[n] * xs2(n)) * x[n] * x[n] * rho[n];
            f3[n] = (2.0_f64
                * rho[n]
                * om
                * (xi[n] * xs1(n) + ell * eta[n] * xs2(n)
                    - eta[n] * xs1(n)
                    - xs2(n) * xi[n]
                    - eta[n] * xs2(n))
                - 4.0_f64
                    * rho[n]
                    * om
                    * om
                    * ((el + 2.0_f64)
                        / ((2.0_f64 * el + 1.0_f64)
                            * (2.0_f64 * el + 3.0_f64)
                            * (el + 1.0_f64))
                        * (xi[n] - el * eta[n])
                        * (xi[n] - el * eta[n])
                        + (el - 1.0_f64)
                            / (el
                                * (2.0_f64 * el + 1.0_f64)
                                * (2.0_f64 * el - 1.0_f64))
                            * (xi[n] + (el + 1.0_f64) * eta[n])
                            * (xi[n] + (el + 1.0_f64) * eta[n])))
                * x[n]
                * x[n];
            if f1[n].is_nan() || f2[n].is_nan() || f3[n].is_nan() {
                (f1[n], f2[n], f3[n]) = delta2_dom_terms_x86(
                    rho[n],
                    xi[n],
                    eta[n],
                    x[n],
                    xs1(n),
                    xs2(n),
                    om,
                    dom[n],
                    el,
                    ell,
                );
            }
            f4 = (beta * beta / 2.0_f64) as f32;
        }
    }
    let mut cint = vec![0.0_f64; nn];
    let mut f1int = vec![0.0_f64; nn];
    let mut f2int = vec![0.0_f64; nn];
    let mut f3aint = vec![0.0_f64; nn];
    let mut f3bint = vec![0.0_f64; nn];
    vinta(x, &ci, &mut cint, nn, 1, 1);
    vinta(x, &f1, &mut f1int, nn, 1, 1);
    vinta(x, &f2, &mut f2int, nn, 1, 1);
    vinta(x, &f3a, &mut f3aint, nn, 1, 1);
    vinta(x, &f3b, &mut f3bint, nn, 1, 1);
    let mut f4int = 0.0_f32;
    if dom_nn_zero {
        for n in 0..nn {
            f1int[n] = f_div_mesa(f1int[n], cint[n]);
            // delta2.d.o +0x1268..+0x1270: `beta` is the destination.
            f2int[n] = f_mul_mesa(
                f_div_mesa(f_mul_mesa(beta, f2int[n]), cint[n]),
                freq,
            );
            f3aint[n] = f_mul_mesa(
                f_div_mesa(f_div_mesa(f3aint[n], cint[n]), 2.0_f64),
                freq,
            );
            f3bint[n] = f_mul_mesa(
                f_div_mesa(f_div_mesa(f3bint[n], cint[n]), 2.0_f64),
                freq,
            );
            f4int = f4;
            // delta2.d.o +0x134a..+0x136e: `f3bint(n)` is the destination.
            state.f3int[n] = f_add_mesa(f3bint[n], f3aint[n]);
        }
    } else {
        // delta2.d.f:152-157: `f3int(n)` is read from the previous call
        // (or zero on the first one), see `Delta2State`. delta2.d.o
        // +0x13d9..+0x13de: `oms2` is the destination of the product.
        for n in 0..nn {
            let two_c = f_mul_mesa(2.0_f64, cint[n]);
            f1int[n] = f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(oms2, f_div_mesa(f1int[n], two_c)),
                    omgrtp[n],
                ),
                omgrtp[n],
            );
            f2int[n] = f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(
                        oms2,
                        f_div_mesa(f_mul_mesa(f2int[n], beta), two_c),
                    ),
                    omgrtp[n],
                ),
                omgrtp[n],
            );
            state.f3int[n] = f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(oms2, f_div_mesa(state.f3int[n], two_c)),
                    omgrtp[n],
                ),
                omgrtp[n],
            );
            f4int = f4;
        }
    }
    let mut del2 = vec![0.0_f64; nn];
    for n in 0..nn {
        // delta2.d.o +0x155b..+0x15a2: `f4int` is the destination of the
        // last sum.
        del2[n] = f_add_mesa(
            f64::from(f4int),
            f_add_mesa(f_add_mesa(f1int[n], f2int[n]), state.f3int[n]),
        );
    }
    let as_val = 4.0_f64 / (2.0_f64 * el - 1.0_f64) / (2.0_f64 * el + 3.0_f64);
    (del2, vec![as_val; nn])
}

/// `ci(n)` recomputed in the operand order of `delta1.d.o +0x34a..+0x3d8`
/// and `delta2.d.o +0x29f..+0x367`, used only when the native value is NaN
/// so that the x86 SSE NaN that reaches the store is reproduced.
#[cold]
#[inline(never)]
fn ci_x86(rho: f64, xi: f64, eta: f64, x: f64, ell: f64) -> f64 {
    let s = f_add_mesa(
        f_mul_mesa(libm_pow(eta, 2.0_f64), ell),
        libm_pow(xi, 2.0_f64),
    );
    f_mul_mesa(libm_pow(x, 2.0_f64), f_mul_mesa(s, rho))
}

/// `(ci, f1, f2)` of `delta1` for `el > 1e-6` in the operand order of
/// `delta1.d.o +0x34a..+0x77c`; called only when a native value is NaN.
#[cold]
#[inline(never)]
pub(super) fn delta1_terms_x86(
    rho: f64,
    xi: f64,
    eta: f64,
    x: f64,
    omega: f64,
    dom: f64,
    el: f64,
    ell: f64,
) -> (f64, f64, f64) {
    let ci = ci_x86(rho, xi, eta, x, ell);
    // store at +0x544
    let four_ell = f_mul_mesa(4.0_f64, ell);
    let br = f_sub_mesa(
        f_div_mesa(
            f_mul_mesa(
                f_sub_mesa(ell, 1.0_f64),
                f_mul_mesa(f_mul_mesa(xi, xi), x),
            ),
            f_sub_mesa(four_ell, 1.0_f64),
        ),
        f_div_mesa(
            f_mul_mesa(f_mul_mesa(x, f_mul_mesa(xi, eta)), ell),
            f_sub_mesa(four_ell, 3.0_f64),
        ),
    );
    let pre =
        f_mul_mesa(f_mul_mesa(f_mul_mesa(f_mul_mesa(rho, omega), dom), x), x);
    let f1 = f_mul_mesa(br, pre);
    // store at +0x77c
    let two_el = f_add_mesa(el, el);
    let pa = libm_pow(
        f_add_mesa(f_mul_mesa(eta, f_add_mesa(1.0_f64, el)), xi),
        2.0_f64,
    );
    let ca = f_div_mesa(
        f_mul_mesa(el, f_sub_mesa(el, 1.0_f64)),
        f_sub_mesa(two_el, 1.0_f64),
    );
    let pb = libm_pow(f_sub_mesa(xi, f_mul_mesa(eta, el)), 2.0_f64);
    let cb = f_div_mesa(
        f_mul_mesa(f_add_mesa(1.0_f64, el), f_add_mesa(2.0_f64, el)),
        f_add_mesa(3.0_f64, two_el),
    );
    let pre2 = f_div_mesa(
        f_mul_mesa(
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(f_add_mesa(rho, rho), x), x),
                omega,
            ),
            omega,
        ),
        f_add_mesa(1.0_f64, two_el),
    );
    let f2 =
        f_mul_mesa(f_add_mesa(f_mul_mesa(pa, ca), f_mul_mesa(pb, cb)), pre2);
    (ci, f1, f2)
}

/// `(ci, f2)` of `delta1` for `el <= 1e-6` in the operand order of
/// `delta1.d.o +0x7e7..+0x925`; called only when a native value is NaN.
#[cold]
#[inline(never)]
fn delta1_terms_l0_x86(rho: f64, xi: f64, x: f64, omega: f64) -> (f64, f64) {
    let pxi = libm_pow(xi, 2.0_f64);
    let ci = f_mul_mesa(libm_pow(x, 2.0_f64), f_mul_mesa(pxi, rho));
    let t = f_mul_mesa(pxi, f_mul_mesa(rho, f64::from(4.0_f32 / 3.0_f32)));
    let f2 = f_mul_mesa(
        omega,
        f_mul_mesa(f_mul_mesa(t, libm_pow(x, 2.0_f64)), omega),
    );
    (ci, f2)
}

/// `xi*xis(1,n) + ell*eta*xis(2,n)` as `delta2.d.o` evaluates it, with
/// `xis(2,n)` and `xi` the destinations.
fn xis_dot_x86(xi: f64, eta: f64, xs1: f64, xs2: f64, ell: f64) -> f64 {
    f_add_mesa(f_mul_mesa(xs2, f_mul_mesa(eta, ell)), f_mul_mesa(xi, xs1))
}

/// The `f3b` bracket of `delta2` in object operand order.
fn xis_bracket_x86(xi: f64, eta: f64, xs1: f64, xs2: f64, ell: f64) -> f64 {
    f_sub_mesa(
        f_sub_mesa(
            f_sub_mesa(
                xis_dot_x86(xi, eta, xs1, xs2, ell),
                f_mul_mesa(xs1, eta),
            ),
            f_mul_mesa(xi, xs2),
        ),
        f_mul_mesa(xs2, eta),
    )
}

/// `(f1, f2, f3a, f3b)` of `delta2` for `dom(nn) = 0` in the operand order
/// of `delta2.d.o` (stores at +0x4da, +0x5ae, +0x803, +0x966); called only
/// when a native value is NaN.
#[cold]
#[inline(never)]
pub(super) fn delta2_dom0_terms_x86(
    rho: f64,
    xi: f64,
    eta: f64,
    x: f64,
    xs1: f64,
    xs2: f64,
    el: f64,
    ell: f64,
    freq: f64,
) -> (f64, f64, f64, f64) {
    // store at +0x4da
    let s1 = f_add_mesa(
        f_mul_mesa(xi, f_mul_mesa(eta, 4.0_f64)),
        f_sub_mesa(
            f_mul_mesa(f_sub_mesa(2.0_f64, ell), f_mul_mesa(eta, eta)),
            f_mul_mesa(xi, xi),
        ),
    );
    let f1 =
        f_mul_mesa(x, f_mul_mesa(f_mul_mesa(f_mul_mesa(s1, 0.5_f64), rho), x));
    // store at +0x5ae, negated last (`xorpd`)
    let f2 = -f_mul_mesa(
        rho,
        f_mul_mesa(f_mul_mesa(xis_dot_x86(xi, eta, xs1, xs2, ell), x), x),
    );
    // store at +0x803, negated last (`xorpd`)
    let two_el = f_add_mesa(el, el);
    let ta = f_div_mesa(
        f_div_mesa(
            f_div_mesa(
                f_mul_mesa(
                    libm_pow(
                        f_add_mesa(
                            f_mul_mesa(eta, f_add_mesa(1.0_f64, el)),
                            xi,
                        ),
                        2.0_f64,
                    ),
                    f_sub_mesa(el, 1.0_f64),
                ),
                el,
            ),
            f_add_mesa(1.0_f64, two_el),
        ),
        f_sub_mesa(two_el, 1.0_f64),
    );
    let tb = f_div_mesa(
        f_div_mesa(
            f_div_mesa(
                f_mul_mesa(
                    f_add_mesa(2.0_f64, el),
                    libm_pow(f_sub_mesa(xi, f_mul_mesa(eta, el)), 2.0_f64),
                ),
                f_add_mesa(1.0_f64, two_el),
            ),
            f_add_mesa(3.0_f64, two_el),
        ),
        f_add_mesa(1.0_f64, el),
    );
    let f3a = -f_div_mesa(
        f_mul_mesa(
            x,
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(rho, 4.0_f64), f_add_mesa(ta, tb)),
                x,
            ),
        ),
        freq,
    );
    // store at +0x966
    let f3b = f_mul_mesa(
        x,
        f_mul_mesa(
            f_mul_mesa(
                f_add_mesa(rho, rho),
                xis_bracket_x86(xi, eta, xs1, xs2, ell),
            ),
            x,
        ),
    );
    (f1, f2, f3a, f3b)
}

/// `(f1, f2, f3)` of `delta2` for `dom(nn) /= 0` in the operand order of
/// `delta2.d.o` (stores at +0xc34, +0xcfc, +0x10ab); called only when a
/// native value is NaN.
#[cold]
#[inline(never)]
fn delta2_dom_terms_x86(
    rho: f64,
    xi: f64,
    eta: f64,
    x: f64,
    xs1: f64,
    xs2: f64,
    om: f64,
    dom: f64,
    el: f64,
    ell: f64,
) -> (f64, f64, f64) {
    // store at +0xc34
    let d43 = f_sub_mesa(f_mul_mesa(4.0_f64, ell), 3.0_f64);
    let t3 = f_mul_mesa(
        f_add_mesa(
            f_div_mesa(
                f_mul_mesa(6.0_f64, f_mul_mesa(f_mul_mesa(x, om), dom)),
                d43,
            ),
            f_mul_mesa(f_mul_mesa(om, 4.0_f64), om),
        ),
        f_mul_mesa(eta, xi),
    );
    let t1 = f_mul_mesa(
        f_mul_mesa(xi, xi),
        f_sub_mesa(
            f_div_mesa(
                f_mul_mesa(x, f_mul_mesa(f_mul_mesa(om, 4.0_f64), dom)),
                d43,
            ),
            f_mul_mesa(om, om),
        ),
    );
    let t2 = f_mul_mesa(
        om,
        f_mul_mesa(
            f_mul_mesa(f_mul_mesa(eta, eta), f_sub_mesa(2.0_f64, ell)),
            om,
        ),
    );
    let f1 = f_mul_mesa(
        x,
        f_mul_mesa(f_mul_mesa(f_add_mesa(t3, f_add_mesa(t1, t2)), rho), x),
    );
    // store at +0xcfc
    let f2 = f_mul_mesa(
        rho,
        f_mul_mesa(f_mul_mesa(xis_dot_x86(xi, eta, xs1, xs2, ell), x), x),
    );
    // store at +0x10ab
    let two_el = f_add_mesa(el, el);
    let a = f_add_mesa(f_mul_mesa(eta, f_add_mesa(1.0_f64, el)), xi);
    let b = f_sub_mesa(xi, f_mul_mesa(eta, el));
    let wa = f_mul_mesa(
        f_mul_mesa(
            f_div_mesa(
                f_sub_mesa(el, 1.0_f64),
                f_mul_mesa(
                    f_sub_mesa(two_el, 1.0_f64),
                    f_mul_mesa(el, f_add_mesa(1.0_f64, two_el)),
                ),
            ),
            a,
        ),
        a,
    );
    let wb = f_mul_mesa(
        f_mul_mesa(
            f_div_mesa(
                f_add_mesa(2.0_f64, el),
                f_mul_mesa(
                    f_mul_mesa(
                        f_add_mesa(3.0_f64, two_el),
                        f_add_mesa(1.0_f64, two_el),
                    ),
                    f_add_mesa(1.0_f64, el),
                ),
            ),
            b,
        ),
        b,
    );
    let u = f_mul_mesa(
        f_mul_mesa(f_add_mesa(rho, rho), om),
        xis_bracket_x86(xi, eta, xs1, xs2, ell),
    );
    let v = f_mul_mesa(
        f_add_mesa(wa, wb),
        f_mul_mesa(f_mul_mesa(f_mul_mesa(rho, 4.0_f64), om), om),
    );
    let f3 = f_mul_mesa(x, f_mul_mesa(f_sub_mesa(u, v), x));
    (f1, f2, f3)
}
