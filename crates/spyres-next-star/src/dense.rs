// SPDX-License-Identifier: GPL-3.0-or-later
//! Small dense LU factorization with partial pivoting, for the blocks of
//! the block-tridiagonal solver and the per-zone burn Jacobians.
//!
//! Matrices are `n x n`, column-major (`a[j * n + i]` is row `i`, column
//! `j`). Pivoting chooses the largest magnitude in each column, which is
//! deterministic and independent of thread count.

/// Factors `a` in place into `L U` with row pivots `piv` (length `n`).
///
/// Returns `Err(())` when a pivot is zero or not finite.
pub(crate) fn lu_factor(
    a: &mut [f64],
    n: usize,
    piv: &mut [usize],
) -> Result<(), ()> {
    for j in 0..n {
        let mut p = j;
        let mut best = a[j * n + j].abs();
        for i in j + 1..n {
            let v = a[j * n + i].abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return Err(());
        }
        piv[j] = p;
        if p != j {
            for c in 0..n {
                a.swap(c * n + j, c * n + p);
            }
        }
        let d = a[j * n + j];
        for i in j + 1..n {
            a[j * n + i] /= d;
        }
        for c in j + 1..n {
            let f = a[c * n + j];
            if f != 0.0 {
                for i in j + 1..n {
                    a[c * n + i] -= a[j * n + i] * f;
                }
            }
        }
    }
    Ok(())
}

/// Solves `A x = b` in place using the factors of [`lu_factor`].
pub(crate) fn lu_solve(lu: &[f64], n: usize, piv: &[usize], b: &mut [f64]) {
    for (j, &p) in piv.iter().enumerate().take(n) {
        b.swap(j, p);
    }
    for j in 0..n {
        let bj = b[j];
        if bj != 0.0 {
            for i in j + 1..n {
                b[i] -= lu[j * n + i] * bj;
            }
        }
    }
    for j in (0..n).rev() {
        b[j] /= lu[j * n + j];
        let bj = b[j];
        if bj != 0.0 {
            for i in 0..j {
                b[i] -= lu[j * n + i] * bj;
            }
        }
    }
}

/// [`lu_factor`] for a fixed size `N`, with the same operations in the
/// same order (bit-identical results); the fixed size lets the compiler
/// drop bounds checks and unroll.
pub(crate) fn lu_factor_n<const N: usize, const NN: usize>(
    a: &mut [f64; NN],
    piv: &mut [usize; N],
) -> Result<(), ()> {
    debug_assert_eq!(N * N, NN);
    for j in 0..N {
        let mut p = j;
        let mut best = a[j * N + j].abs();
        for i in j + 1..N {
            let v = a[j * N + i].abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return Err(());
        }
        piv[j] = p;
        if p != j {
            for c in 0..N {
                a.swap(c * N + j, c * N + p);
            }
        }
        let d = a[j * N + j];
        for i in j + 1..N {
            a[j * N + i] /= d;
        }
        for c in j + 1..N {
            let f = a[c * N + j];
            if f != 0.0 {
                for i in j + 1..N {
                    a[c * N + i] -= a[j * N + i] * f;
                }
            }
        }
    }
    Ok(())
}

/// [`lu_solve`] for a fixed size `N`, same operations in the same order.
pub(crate) fn lu_solve_n<const N: usize, const NN: usize>(
    lu: &[f64; NN],
    piv: &[usize; N],
    b: &mut [f64; N],
) {
    for (j, &p) in piv.iter().enumerate() {
        b.swap(j, p);
    }
    for j in 0..N {
        let bj = b[j];
        if bj != 0.0 {
            for i in j + 1..N {
                b[i] -= lu[j * N + i] * bj;
            }
        }
    }
    for j in (0..N).rev() {
        b[j] /= lu[j * N + j];
        let bj = b[j];
        if bj != 0.0 {
            for i in 0..j {
                b[i] -= lu[j * N + i] * bj;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{lu_factor, lu_solve};

    #[test]
    fn lu_solves_a_system_that_needs_a_row_swap() {
        // [[0, 1], [2, 3]] x = [1, 8] has x = [2.5, 1].
        let mut a = vec![0.0, 2.0, 1.0, 3.0];
        let mut piv = [0; 2];
        lu_factor(&mut a, 2, &mut piv).unwrap();
        let mut b = [1.0, 8.0];
        lu_solve(&a, 2, &piv, &mut b);
        assert_eq!(b, [2.5, 1.0]);
        let mut sing = vec![1.0, 2.0, 2.0, 4.0];
        assert!(lu_factor(&mut sing, 2, &mut piv).is_err());
    }
}
