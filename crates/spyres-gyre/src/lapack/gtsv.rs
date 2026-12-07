// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 tridiagonal solvers `SRC/dgtsv.f` and
//! `SRC/zgtsv.f` (the `NRHS = 1` branch, the only one `deriv_spline_`
//! reaches, `interp/deriv_m.fypp:150`), transcribed from the netlib source.
//! The SDK object was not disassembled for this first pass.

use crate::fcomplex::Cplx;

/// `CABS1(Z) = ABS(DBLE(Z)) + ABS(DIMAG(Z))` (`zgtsv.f` statement function).
fn cabs1(z: Cplx) -> f64 {
    z.re.abs() + z.im.abs()
}

/// `DGTSV(n, 1, DL, D, DU, B, n, info)` with a single right-hand side
/// `B` (`SRC/dgtsv.f:149-285`). Returns `INFO`.
pub fn dgtsv(
    n: usize,
    dl: &mut [f64],
    d: &mut [f64],
    du: &mut [f64],
    b: &mut [f64],
) -> usize {
    if n == 0 {
        return 0;
    }
    // Zero-based arrays: element `X(I)` is `x[I-1]`.
    if n >= 3 {
        for i in 1..=n - 2 {
            if d[i - 1].abs() >= dl[i - 1].abs() {
                // No row interchange required
                if d[i - 1] != 0.0 {
                    let fact = dl[i - 1] / d[i - 1];
                    d[i] -= fact * du[i - 1];
                    b[i] -= fact * b[i - 1];
                } else {
                    return i;
                }
                dl[i - 1] = 0.0;
            } else {
                // Interchange rows I and I+1
                let fact = d[i - 1] / dl[i - 1];
                d[i - 1] = dl[i - 1];
                let temp = d[i];
                d[i] = du[i - 1] - fact * temp;
                dl[i - 1] = du[i];
                du[i] = -fact * dl[i - 1];
                du[i - 1] = temp;
                let temp = b[i - 1];
                b[i - 1] = b[i];
                b[i] = temp - fact * b[i];
            }
        }
    }
    if n > 1 {
        let i = n - 1;
        if d[i - 1].abs() >= dl[i - 1].abs() {
            if d[i - 1] != 0.0 {
                let fact = dl[i - 1] / d[i - 1];
                d[i] -= fact * du[i - 1];
                b[i] -= fact * b[i - 1];
            } else {
                return i;
            }
        } else {
            let fact = d[i - 1] / dl[i - 1];
            d[i - 1] = dl[i - 1];
            let temp = d[i];
            d[i] = du[i - 1] - fact * temp;
            du[i - 1] = temp;
            let temp = b[i - 1];
            b[i - 1] = b[i];
            b[i] = temp - fact * b[i];
        }
    }
    if d[n - 1] == 0.0 {
        return n;
    }
    // Back solve with the matrix U from the factorization
    b[n - 1] /= d[n - 1];
    if n > 1 {
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    }
    if n >= 3 {
        for i in (1..=n - 2).rev() {
            b[i - 1] =
                (b[i - 1] - du[i - 1] * b[i] - dl[i - 1] * b[i + 1]) / d[i - 1];
        }
    }
    0
}

/// `ZGTSV(n, 1, DL, D, DU, B, n, info)` with a single right-hand side
/// (`SRC/zgtsv.f:149-290`). Returns `INFO`.
pub fn zgtsv(
    n: usize,
    dl: &mut [Cplx],
    d: &mut [Cplx],
    du: &mut [Cplx],
    b: &mut [Cplx],
) -> usize {
    let zero = Cplx::new(0.0, 0.0);
    if n == 0 {
        return 0;
    }
    if n >= 3 {
        for i in 1..=n - 2 {
            if cabs1(d[i - 1]) >= cabs1(dl[i - 1]) {
                if cabs1(d[i - 1]) != 0.0 {
                    let fact = dl[i - 1] / d[i - 1];
                    d[i] = d[i] - fact * du[i - 1];
                    b[i] = b[i] - fact * b[i - 1];
                } else {
                    return i;
                }
                dl[i - 1] = zero;
            } else {
                let fact = d[i - 1] / dl[i - 1];
                d[i - 1] = dl[i - 1];
                let temp = d[i];
                d[i] = du[i - 1] - fact * temp;
                dl[i - 1] = du[i];
                du[i] = -(fact * dl[i - 1]);
                du[i - 1] = temp;
                let temp = b[i - 1];
                b[i - 1] = b[i];
                b[i] = temp - fact * b[i];
            }
        }
    }
    if n > 1 {
        let i = n - 1;
        if cabs1(d[i - 1]) >= cabs1(dl[i - 1]) {
            if cabs1(d[i - 1]) != 0.0 {
                let fact = dl[i - 1] / d[i - 1];
                d[i] = d[i] - fact * du[i - 1];
                b[i] = b[i] - fact * b[i - 1];
            } else {
                return i;
            }
        } else {
            let fact = d[i - 1] / dl[i - 1];
            d[i - 1] = dl[i - 1];
            let temp = d[i];
            d[i] = du[i - 1] - fact * temp;
            du[i - 1] = temp;
            let temp = b[i - 1];
            b[i - 1] = b[i];
            b[i] = temp - fact * b[i];
        }
    }
    if cabs1(d[n - 1]) == 0.0 {
        return n;
    }
    b[n - 1] = b[n - 1] / d[n - 1];
    if n > 1 {
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    }
    if n >= 3 {
        for i in (1..=n - 2).rev() {
            b[i - 1] =
                (b[i - 1] - du[i - 1] * b[i] - dl[i - 1] * b[i + 1]) / d[i - 1];
        }
    }
    0
}
