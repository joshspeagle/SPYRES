// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 complex SVD building blocks: `SRC/zgebrd.f`
//! (blocked, with `zlabrd.f`), `zgebd2.f`, `zungbr.f`, `zungqr.f`,
//! `zung2r.f`, `zunglq.f`, `zungl2.f` (blocked and unblocked) and
//! `zbdsqr.f` (with and without vectors), double precision, as the MESA SDK
//! `26.6.1` builds them (`gfortran -O2 -fPIC`; `zbdsqr` with the SDK's
//! CRMATH tolerance, see [`zbdsqr`]), and [`zgesvd`], the
//! `ZGESVD('A','A')` call GYRE makes. The full `ZGESVD` is
//! [`super::zgesvd`].

use spyres_math::{
    f_add_mesa, f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_sqrt_mesa,
    f_sub_mesa,
};

use super::aux::{dlartg, dlas2, dlasv2, sign};
use super::dlasq::dlasq1;
use super::zaux::{zlacgv, zlarf, zlarfg, zlasr};
use super::zblas::{zdrot_in, zdscal, zgemm, zgemv, zscal, zswap_in};
use super::zgesvd::zgesvd_impl;
use super::zqr::{sub, vsub, zlarfb, zlarft};
use super::{dlamch, ix, lsame, LapackError};
use crate::fcomplex::Cplx;

const ZERO: Cplx = Cplx::new(0.0, 0.0);
const ONE: Cplx = Cplx::new(1.0, 0.0);

/// `ILAENV(1, name, ...)` for `ZGEQRF`, `ZGEBRD`, `ZUNGQR`, `ZUNGLQ`
/// (`SRC/ilaenv.f:287-293`, `:400-415`).
const NB32: usize = 32;
/// `ILAENV(3, name, ...)` crossover for the same routines
/// (`SRC/ilaenv.f:614-660`).
const NX128: usize = 128;

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `ZGEBD2` (`SRC/zgebd2.f`): unblocked reduction of the complex `m x n`
/// `A` to real bidiagonal form `Q**H*A*P = B` (upper for `m >= n`, lower
/// otherwise). `work` needs `max(m, n)` entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `lda < max(1, m)`; propagates
/// `ZLARF` errors.
#[allow(clippy::too_many_arguments)]
pub fn zgebd2(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [Cplx],
    taup: &mut [Cplx],
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    if lda < m.max(1) {
        return Err(bad("ZGEBD2", -4));
    }
    if m < n {
        return zgebd2_lower(m, n, a, lda, d, e, tauq, taup, work);
    }
    for i in 1..=n {
        // H(i) annihilates A(i+1:m, i) (zgebd2.f:244-255)
        let mut alpha = a[ix(i, i, lda)];
        let xs = ix(m.min(i + 1), i, lda);
        tauq[i - 1] = zlarfg(m - i + 1, &mut alpha, &mut a[xs..], 1);
        d[i - 1] = alpha.re;
        a[ix(i, i, lda)] = ONE;
        if i < n {
            let v: Vec<Cplx> = a[ix(i, i, lda)..=ix(m, i, lda)].to_vec();
            zlarf(
                b'L',
                m - i + 1,
                n - i,
                &v,
                1,
                tauq[i - 1].conj(),
                &mut a[ix(i, i + 1, lda)..],
                lda,
                work,
            )?;
        }
        a[ix(i, i, lda)] = Cplx::from_real(d[i - 1]);
        if i < n {
            // G(i) annihilates A(i, i+2:n) (zgebd2.f:262-274)
            zlacgv(n - i, &mut a[ix(i, i + 1, lda)..], lda);
            let mut alpha = a[ix(i, i + 1, lda)];
            let xs = ix(i, n.min(i + 2), lda);
            taup[i - 1] = zlarfg(n - i, &mut alpha, &mut a[xs..], lda);
            e[i - 1] = alpha.re;
            a[ix(i, i + 1, lda)] = ONE;
            let v: Vec<Cplx> = (i + 1..=n).map(|j| a[ix(i, j, lda)]).collect();
            zlarf(
                b'R',
                m - i,
                n - i,
                &v,
                1,
                taup[i - 1],
                &mut a[ix(i + 1, i + 1, lda)..],
                lda,
                work,
            )?;
            zlacgv(n - i, &mut a[ix(i, i + 1, lda)..], lda);
            a[ix(i, i + 1, lda)] = Cplx::from_real(e[i - 1]);
        } else {
            taup[i - 1] = ZERO;
        }
    }
    Ok(())
}

/// `ZGEBD2` for `m < n` (`SRC/zgebd2.f:279-322`): reduce to lower
/// bidiagonal form.
#[allow(clippy::too_many_arguments)]
fn zgebd2_lower(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [Cplx],
    taup: &mut [Cplx],
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    for i in 1..=m {
        // G(i) annihilates A(i, i+1:n) (zgebd2.f:284-296)
        zlacgv(n - i + 1, &mut a[ix(i, i, lda)..], lda);
        let mut alpha = a[ix(i, i, lda)];
        let xs = ix(i, n.min(i + 1), lda);
        taup[i - 1] = zlarfg(n - i + 1, &mut alpha, &mut a[xs..], lda);
        d[i - 1] = alpha.re;
        a[ix(i, i, lda)] = ONE;
        if i < m {
            let v = vsub(a, ix(i, i, lda), n - i + 1, lda);
            zlarf(
                b'R',
                m - i,
                n - i + 1,
                &v,
                lda,
                taup[i - 1],
                &mut a[ix(i + 1, i, lda)..],
                lda,
                work,
            )?;
        }
        zlacgv(n - i + 1, &mut a[ix(i, i, lda)..], lda);
        a[ix(i, i, lda)] = Cplx::from_real(d[i - 1]);
        if i < m {
            // H(i) annihilates A(i+2:m, i) (zgebd2.f:301-311)
            let mut alpha = a[ix(i + 1, i, lda)];
            let xs = ix(m.min(i + 2), i, lda);
            tauq[i - 1] = zlarfg(m - i, &mut alpha, &mut a[xs..], 1);
            e[i - 1] = alpha.re;
            a[ix(i + 1, i, lda)] = ONE;
            let v = vsub(a, ix(i + 1, i, lda), m - i, 1);
            zlarf(
                b'L',
                m - i,
                n - i,
                &v,
                1,
                tauq[i - 1].conj(),
                &mut a[ix(i + 1, i + 1, lda)..],
                lda,
                work,
            )?;
            a[ix(i + 1, i, lda)] = Cplx::from_real(e[i - 1]);
        } else {
            tauq[i - 1] = ZERO;
        }
    }
    Ok(())
}

/// `ZGEBRD` (`SRC/zgebrd.f`): reduction to bidiagonal form. With
/// `NB = 32` and crossover `NX = 128` the blocked loop ([`zlabrd`] plus
/// two `ZGEMM` updates, lines 304-338) runs for `min(m, n) > 128` when the
/// declared workspace `lwork` allows; the rest goes to [`zgebd2`].
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `lwork < max(1, m, n)`;
/// propagates errors of the routines called.
#[allow(clippy::too_many_arguments)]
pub fn zgebrd(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [Cplx],
    taup: &mut [Cplx],
    lwork: usize,
) -> Result<(), LapackError> {
    let mut nb = NB32.max(1);
    if lda < m.max(1) {
        return Err(bad("ZGEBRD", -4));
    } else if lwork < m.max(n).max(1) {
        return Err(bad("ZGEBRD", -10));
    }
    let minmn = m.min(n);
    if minmn == 0 {
        return Ok(());
    }
    // zgebrd.f:272-302
    let ldwrkx = m;
    let ldwrky = n;
    let mut nx;
    if nb > 1 && nb < minmn {
        // Set the crossover point NX
        nx = nb.max(NX128);
        // Determine when to switch from blocked to unblocked code
        if nx < minmn {
            let ws = (m + n) * nb;
            if lwork < ws {
                // Not enough work space for the optimal NB, consider using
                // a smaller block size (ILAENV(2) = 2)
                let nbmin = 2;
                if lwork >= (m + n) * nbmin {
                    nb = lwork / (m + n);
                } else {
                    nb = 1;
                    nx = minmn;
                }
            }
        }
    } else {
        nx = minmn;
    }
    let mut x = vec![ZERO; ldwrkx * nb];
    let mut y = vec![ZERO; ldwrky * nb];
    // zgebrd.f:304-338
    let mut i = 1;
    while i + nx <= minmn {
        // Reduce rows and columns i:i+nb-1 to bidiagonal form and return
        // the matrices X and Y which are needed to update the unreduced
        // part of the matrix
        zlabrd(
            m - i + 1,
            n - i + 1,
            nb,
            &mut a[ix(i, i, lda)..],
            lda,
            &mut d[i - 1..],
            &mut e[i - 1..],
            &mut tauq[i - 1..],
            &mut taup[i - 1..],
            &mut x,
            ldwrkx,
            &mut y,
            ldwrky,
        )?;
        // Update the trailing submatrix A(i+nb:m,i+nb:n), using an update
        // of the form A := A - V*Y**H - X*U**H
        let vpan = sub(a, ix(i + nb, i, lda), m - i - nb + 1, nb, lda);
        zgemm(
            b'N',
            b'C',
            m - i - nb + 1,
            n - i - nb + 1,
            nb,
            -ONE,
            &vpan,
            lda,
            &y[nb..],
            ldwrky,
            ONE,
            &mut a[ix(i + nb, i + nb, lda)..],
            lda,
        )?;
        let upan = sub(a, ix(i, i + nb, lda), nb, n - i - nb + 1, lda);
        zgemm(
            b'N',
            b'N',
            m - i - nb + 1,
            n - i - nb + 1,
            nb,
            -ONE,
            &x[nb..],
            ldwrkx,
            &upan,
            lda,
            ONE,
            &mut a[ix(i + nb, i + nb, lda)..],
            lda,
        )?;
        // Copy diagonal and off-diagonal elements of B back into A
        if m >= n {
            for j in i..i + nb {
                a[ix(j, j, lda)] = Cplx::from_real(d[j - 1]);
                a[ix(j, j + 1, lda)] = Cplx::from_real(e[j - 1]);
            }
        } else {
            for j in i..i + nb {
                a[ix(j, j, lda)] = Cplx::from_real(d[j - 1]);
                a[ix(j + 1, j, lda)] = Cplx::from_real(e[j - 1]);
            }
        }
        i += nb;
    }
    // Use unblocked code to reduce the remainder of the matrix
    // (zgebrd.f:342-343)
    let mut work = vec![ZERO; m.max(n)];
    zgebd2(
        m - i + 1,
        n - i + 1,
        &mut a[ix(i, i, lda)..],
        lda,
        &mut d[i - 1..],
        &mut e[i - 1..],
        &mut tauq[i - 1..],
        &mut taup[i - 1..],
        &mut work,
    )
}

/// `ZLABRD` (`SRC/zlabrd.f`): reduce the first `nb` rows and columns of
/// the `m x n` `A` to bidiagonal form and return the `m x nb` `X` and
/// `n x nb` `Y` that `ZGEBRD` needs to update the rest.
///
/// # Errors
///
/// Propagates `ZGEMV` errors.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn zlabrd(
    m: usize,
    n: usize,
    nb: usize,
    a: &mut [Cplx],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [Cplx],
    taup: &mut [Cplx],
    x: &mut [Cplx],
    ldx: usize,
    y: &mut [Cplx],
    ldy: usize,
) -> Result<(), LapackError> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let ia = |i: usize, j: usize| ix(i, j, lda);
    let ixx = |i: usize, j: usize| ix(i, j, ldx);
    let iy = |i: usize, j: usize| ix(i, j, ldy);
    if m >= n {
        // Reduce to upper bidiagonal form (zlabrd.f:254-329)
        for i in 1..=nb {
            // Update A(i:m,i)
            zlacgv(i - 1, &mut y[iy(i, 1)..], ldy);
            let am = sub(a, ia(i, 1), m - i + 1, i - 1, lda);
            zgemv(
                b'N',
                m - i + 1,
                i - 1,
                -ONE,
                &am,
                lda,
                &y[iy(i, 1)..],
                ldy,
                ONE,
                &mut a[ia(i, i)..],
                1,
            )?;
            zlacgv(i - 1, &mut y[iy(i, 1)..], ldy);
            let ac = vsub(a, ia(1, i), i - 1, 1);
            zgemv(
                b'N',
                m - i + 1,
                i - 1,
                -ONE,
                &x[ixx(i, 1)..],
                ldx,
                &ac,
                1,
                ONE,
                &mut a[ia(i, i)..],
                1,
            )?;
            // Generate reflection Q(i) to annihilate A(i+1:m,i)
            let mut alpha = a[ia(i, i)];
            let xs = ia(m.min(i + 1), i);
            tauq[i - 1] = zlarfg(m - i + 1, &mut alpha, &mut a[xs..], 1);
            d[i - 1] = alpha.re;
            if i < n {
                a[ia(i, i)] = ONE;
                // Compute Y(i+1:n,i)
                zgemv(
                    b'C',
                    m - i + 1,
                    n - i,
                    ONE,
                    &a[ia(i, i + 1)..],
                    lda,
                    &a[ia(i, i)..],
                    1,
                    ZERO,
                    &mut y[iy(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'C',
                    m - i + 1,
                    i - 1,
                    ONE,
                    &a[ia(i, 1)..],
                    lda,
                    &a[ia(i, i)..],
                    1,
                    ZERO,
                    &mut y[iy(1, i)..],
                    1,
                )?;
                let ym = sub(y, iy(i + 1, 1), n - i, i - 1, ldy);
                let yc = vsub(y, iy(1, i), i - 1, 1);
                zgemv(
                    b'N',
                    n - i,
                    i - 1,
                    -ONE,
                    &ym,
                    ldy,
                    &yc,
                    1,
                    ONE,
                    &mut y[iy(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'C',
                    m - i + 1,
                    i - 1,
                    ONE,
                    &x[ixx(i, 1)..],
                    ldx,
                    &a[ia(i, i)..],
                    1,
                    ZERO,
                    &mut y[iy(1, i)..],
                    1,
                )?;
                let yc = vsub(y, iy(1, i), i - 1, 1);
                zgemv(
                    b'C',
                    i - 1,
                    n - i,
                    -ONE,
                    &a[ia(1, i + 1)..],
                    lda,
                    &yc,
                    1,
                    ONE,
                    &mut y[iy(i + 1, i)..],
                    1,
                )?;
                zscal(n - i, tauq[i - 1], &mut y[iy(i + 1, i)..], 1);
                // Update A(i,i+1:n)
                zlacgv(n - i, &mut a[ia(i, i + 1)..], lda);
                zlacgv(i, &mut a[ia(i, 1)..], lda);
                let ar = vsub(a, ia(i, 1), i, lda);
                zgemv(
                    b'N',
                    n - i,
                    i,
                    -ONE,
                    &y[iy(i + 1, 1)..],
                    ldy,
                    &ar,
                    lda,
                    ONE,
                    &mut a[ia(i, i + 1)..],
                    lda,
                )?;
                zlacgv(i, &mut a[ia(i, 1)..], lda);
                zlacgv(i - 1, &mut x[ixx(i, 1)..], ldx);
                let am = sub(a, ia(1, i + 1), i - 1, n - i, lda);
                zgemv(
                    b'C',
                    i - 1,
                    n - i,
                    -ONE,
                    &am,
                    lda,
                    &x[ixx(i, 1)..],
                    ldx,
                    ONE,
                    &mut a[ia(i, i + 1)..],
                    lda,
                )?;
                zlacgv(i - 1, &mut x[ixx(i, 1)..], ldx);
                // Generate reflection P(i) to annihilate A(i,i+2:n)
                let mut alpha = a[ia(i, i + 1)];
                let xs = ia(i, n.min(i + 2));
                taup[i - 1] = zlarfg(n - i, &mut alpha, &mut a[xs..], lda);
                e[i - 1] = alpha.re;
                a[ia(i, i + 1)] = ONE;
                // Compute X(i+1:m,i)
                zgemv(
                    b'N',
                    m - i,
                    n - i,
                    ONE,
                    &a[ia(i + 1, i + 1)..],
                    lda,
                    &a[ia(i, i + 1)..],
                    lda,
                    ZERO,
                    &mut x[ixx(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'C',
                    n - i,
                    i,
                    ONE,
                    &y[iy(i + 1, 1)..],
                    ldy,
                    &a[ia(i, i + 1)..],
                    lda,
                    ZERO,
                    &mut x[ixx(1, i)..],
                    1,
                )?;
                let xc = vsub(x, ixx(1, i), i, 1);
                zgemv(
                    b'N',
                    m - i,
                    i,
                    -ONE,
                    &a[ia(i + 1, 1)..],
                    lda,
                    &xc,
                    1,
                    ONE,
                    &mut x[ixx(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'N',
                    i - 1,
                    n - i,
                    ONE,
                    &a[ia(1, i + 1)..],
                    lda,
                    &a[ia(i, i + 1)..],
                    lda,
                    ZERO,
                    &mut x[ixx(1, i)..],
                    1,
                )?;
                let xm = sub(x, ixx(i + 1, 1), m - i, i - 1, ldx);
                let xc = vsub(x, ixx(1, i), i - 1, 1);
                zgemv(
                    b'N',
                    m - i,
                    i - 1,
                    -ONE,
                    &xm,
                    ldx,
                    &xc,
                    1,
                    ONE,
                    &mut x[ixx(i + 1, i)..],
                    1,
                )?;
                zscal(m - i, taup[i - 1], &mut x[ixx(i + 1, i)..], 1);
                zlacgv(n - i, &mut a[ia(i, i + 1)..], lda);
            }
        }
    } else {
        // Reduce to lower bidiagonal form (zlabrd.f:334-411)
        for i in 1..=nb {
            // Update A(i,i:n)
            zlacgv(n - i + 1, &mut a[ia(i, i)..], lda);
            zlacgv(i - 1, &mut a[ia(i, 1)..], lda);
            let ar = vsub(a, ia(i, 1), i - 1, lda);
            zgemv(
                b'N',
                n - i + 1,
                i - 1,
                -ONE,
                &y[iy(i, 1)..],
                ldy,
                &ar,
                lda,
                ONE,
                &mut a[ia(i, i)..],
                lda,
            )?;
            zlacgv(i - 1, &mut a[ia(i, 1)..], lda);
            zlacgv(i - 1, &mut x[ixx(i, 1)..], ldx);
            let am = sub(a, ia(1, i), i - 1, n - i + 1, lda);
            zgemv(
                b'C',
                i - 1,
                n - i + 1,
                -ONE,
                &am,
                lda,
                &x[ixx(i, 1)..],
                ldx,
                ONE,
                &mut a[ia(i, i)..],
                lda,
            )?;
            zlacgv(i - 1, &mut x[ixx(i, 1)..], ldx);
            // Generate reflection P(i) to annihilate A(i,i+1:n)
            let mut alpha = a[ia(i, i)];
            let xs = ia(i, n.min(i + 1));
            taup[i - 1] = zlarfg(n - i + 1, &mut alpha, &mut a[xs..], lda);
            d[i - 1] = alpha.re;
            if i < m {
                a[ia(i, i)] = ONE;
                // Compute X(i+1:m,i)
                zgemv(
                    b'N',
                    m - i,
                    n - i + 1,
                    ONE,
                    &a[ia(i + 1, i)..],
                    lda,
                    &a[ia(i, i)..],
                    lda,
                    ZERO,
                    &mut x[ixx(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'C',
                    n - i + 1,
                    i - 1,
                    ONE,
                    &y[iy(i, 1)..],
                    ldy,
                    &a[ia(i, i)..],
                    lda,
                    ZERO,
                    &mut x[ixx(1, i)..],
                    1,
                )?;
                let xc = vsub(x, ixx(1, i), i - 1, 1);
                zgemv(
                    b'N',
                    m - i,
                    i - 1,
                    -ONE,
                    &a[ia(i + 1, 1)..],
                    lda,
                    &xc,
                    1,
                    ONE,
                    &mut x[ixx(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'N',
                    i - 1,
                    n - i + 1,
                    ONE,
                    &a[ia(1, i)..],
                    lda,
                    &a[ia(i, i)..],
                    lda,
                    ZERO,
                    &mut x[ixx(1, i)..],
                    1,
                )?;
                let xm = sub(x, ixx(i + 1, 1), m - i, i - 1, ldx);
                let xc = vsub(x, ixx(1, i), i - 1, 1);
                zgemv(
                    b'N',
                    m - i,
                    i - 1,
                    -ONE,
                    &xm,
                    ldx,
                    &xc,
                    1,
                    ONE,
                    &mut x[ixx(i + 1, i)..],
                    1,
                )?;
                zscal(m - i, taup[i - 1], &mut x[ixx(i + 1, i)..], 1);
                zlacgv(n - i + 1, &mut a[ia(i, i)..], lda);
                // Update A(i+1:m,i)
                zlacgv(i - 1, &mut y[iy(i, 1)..], ldy);
                let am = sub(a, ia(i + 1, 1), m - i, i - 1, lda);
                zgemv(
                    b'N',
                    m - i,
                    i - 1,
                    -ONE,
                    &am,
                    lda,
                    &y[iy(i, 1)..],
                    ldy,
                    ONE,
                    &mut a[ia(i + 1, i)..],
                    1,
                )?;
                zlacgv(i - 1, &mut y[iy(i, 1)..], ldy);
                let ac = vsub(a, ia(1, i), i, 1);
                zgemv(
                    b'N',
                    m - i,
                    i,
                    -ONE,
                    &x[ixx(i + 1, 1)..],
                    ldx,
                    &ac,
                    1,
                    ONE,
                    &mut a[ia(i + 1, i)..],
                    1,
                )?;
                // Generate reflection Q(i) to annihilate A(i+2:m,i)
                let mut alpha = a[ia(i + 1, i)];
                let xs = ia(m.min(i + 2), i);
                tauq[i - 1] = zlarfg(m - i, &mut alpha, &mut a[xs..], 1);
                e[i - 1] = alpha.re;
                a[ia(i + 1, i)] = ONE;
                // Compute Y(i+1:n,i)
                zgemv(
                    b'C',
                    m - i,
                    n - i,
                    ONE,
                    &a[ia(i + 1, i + 1)..],
                    lda,
                    &a[ia(i + 1, i)..],
                    1,
                    ZERO,
                    &mut y[iy(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'C',
                    m - i,
                    i - 1,
                    ONE,
                    &a[ia(i + 1, 1)..],
                    lda,
                    &a[ia(i + 1, i)..],
                    1,
                    ZERO,
                    &mut y[iy(1, i)..],
                    1,
                )?;
                let ym = sub(y, iy(i + 1, 1), n - i, i - 1, ldy);
                let yc = vsub(y, iy(1, i), i - 1, 1);
                zgemv(
                    b'N',
                    n - i,
                    i - 1,
                    -ONE,
                    &ym,
                    ldy,
                    &yc,
                    1,
                    ONE,
                    &mut y[iy(i + 1, i)..],
                    1,
                )?;
                zgemv(
                    b'C',
                    m - i,
                    i,
                    ONE,
                    &x[ixx(i + 1, 1)..],
                    ldx,
                    &a[ia(i + 1, i)..],
                    1,
                    ZERO,
                    &mut y[iy(1, i)..],
                    1,
                )?;
                let yc = vsub(y, iy(1, i), i, 1);
                zgemv(
                    b'C',
                    i,
                    n - i,
                    -ONE,
                    &a[ia(1, i + 1)..],
                    lda,
                    &yc,
                    1,
                    ONE,
                    &mut y[iy(i + 1, i)..],
                    1,
                )?;
                zscal(n - i, tauq[i - 1], &mut y[iy(i + 1, i)..], 1);
            } else {
                zlacgv(n - i + 1, &mut a[ia(i, i)..], lda);
            }
        }
    }
    Ok(())
}

/// `ZGEQRF(m, n, ..., LWORK = -1)` (`SRC/zgeqrf.f:180-203`): the optimal
/// workspace `WORK(1)` of the workspace query, `N*NB` (1 when
/// `min(m, n) = 0`). The factorisation is [`super::zqr::zgeqrf`].
#[must_use]
pub fn zgeqrf_lwkopt(m: usize, n: usize) -> usize {
    if m.min(n) == 0 {
        1
    } else {
        n * NB32
    }
}

/// `ZUNGQR(m, n, k, ..., LWORK = -1)` (`SRC/zungqr.f:166-168`):
/// `MAX(1, N)*NB`.
#[must_use]
pub fn zungqr_lwkopt(n: usize) -> usize {
    n.max(1) * NB32
}

/// `ZUNGLQ(m, n, k, ..., LWORK = -1)` (`SRC/zunglq.f:165-167`):
/// `MAX(1, M)*NB`.
#[must_use]
pub fn zunglq_lwkopt(m: usize) -> usize {
    m.max(1) * NB32
}

/// `ZUNGBR(vect, m, n, k, ..., LWORK = -1)` (`SRC/zungbr.f:215-237`).
#[must_use]
pub fn zungbr_lwkopt(vect: u8, m: usize, n: usize, k: usize) -> usize {
    let mut work1 = 1;
    if lsame(vect, b'Q') {
        if m >= k {
            work1 = zungqr_lwkopt(n);
        } else if m > 1 {
            work1 = zungqr_lwkopt(m - 1);
        }
    } else if k < n {
        work1 = zunglq_lwkopt(m);
    } else if n > 1 {
        work1 = zunglq_lwkopt(n - 1);
    }
    work1.max(m.min(n))
}

/// `ZUNG2R` (`SRC/zung2r.f`): form the `m x n` `Q` with orthonormal columns
/// from `k` reflectors. `work` needs `n` entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks;
/// propagates `ZLARF` errors.
pub fn zung2r(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    if n > m {
        return Err(bad("ZUNG2R", -2));
    } else if k > n {
        return Err(bad("ZUNG2R", -3));
    } else if lda < m.max(1) {
        return Err(bad("ZUNG2R", -5));
    }
    if n == 0 {
        return Ok(());
    }
    // Columns k+1:n to columns of the unit matrix (zung2r.f:168-173)
    for j in k + 1..=n {
        for l in 1..=m {
            a[ix(l, j, lda)] = ZERO;
        }
        a[ix(j, j, lda)] = ONE;
    }
    // zung2r.f:175-193
    for i in (1..=k).rev() {
        if i < n {
            a[ix(i, i, lda)] = ONE;
            let v: Vec<Cplx> = a[ix(i, i, lda)..=ix(m, i, lda)].to_vec();
            zlarf(
                b'L',
                m - i + 1,
                n - i,
                &v,
                1,
                tau[i - 1],
                &mut a[ix(i, i + 1, lda)..],
                lda,
                work,
            )?;
        }
        if i < m {
            zscal(m - i, -tau[i - 1], &mut a[ix(i + 1, i, lda)..], 1);
        }
        a[ix(i, i, lda)] = ONE - tau[i - 1];
        for l in 1..i {
            a[ix(l, i, lda)] = ZERO;
        }
    }
    Ok(())
}

/// `ZUNGQR` (`SRC/zungqr.f`): unblocked ([`zung2r`]) unless
/// `k > NX = 128`, then blocked ([`zlarft`]/[`zlarfb`], `NB = 32` or what
/// the declared `lwork` allows).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `lwork < max(1, n)` and as
/// [`zung2r`].
#[allow(clippy::too_many_arguments)]
pub fn zungqr(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    lwork: usize,
) -> Result<(), LapackError> {
    if n > m {
        return Err(bad("ZUNGQR", -2));
    } else if k > n {
        return Err(bad("ZUNGQR", -3));
    } else if lda < m.max(1) {
        return Err(bad("ZUNGQR", -5));
    } else if lwork < n.max(1) {
        return Err(bad("ZUNGQR", -8));
    }
    if n == 0 {
        return Ok(());
    }
    // zungqr.f:195-218
    let mut nb = NB32;
    let mut nbmin = 2;
    let mut nx = 0;
    let ldwork = n;
    if nb > 1 && nb < k {
        // Determine when to cross over from blocked to unblocked code
        nx = NX128;
        if nx < k {
            // Determine if workspace is large enough for blocked code
            let iws = ldwork * nb;
            if lwork < iws {
                // Not enough workspace to use optimal NB: reduce NB and
                // determine the minimum value of NB (ILAENV(2) = 2)
                nb = lwork / ldwork;
                nbmin = 2;
            }
        }
    }
    let mut work = vec![ZERO; n];
    let (ki, kk);
    if nb >= nbmin && nb < k && nx < k {
        // Use blocked code after the last block. The first kk columns are
        // handled by the block method (zungqr.f:225-234)
        ki = ((k - nx - 1) / nb) * nb;
        kk = k.min(ki + nb);
        // Set A(1:kk,kk+1:n) to zero
        for j in kk + 1..=n {
            for i in 1..=kk {
                a[ix(i, j, lda)] = ZERO;
            }
        }
    } else {
        ki = 0;
        kk = 0;
    }
    // Use unblocked code for the last or only block (zungqr.f:241-243)
    if kk < n {
        zung2r(
            m - kk,
            n - kk,
            k - kk,
            &mut a[ix(kk + 1, kk + 1, lda)..],
            lda,
            &tau[kk..],
            &mut work,
        )?;
    }
    if kk > 0 {
        // Use blocked code (zungqr.f:249-279)
        let mut t = vec![ZERO; nb * nb];
        let mut w = vec![ZERO; ldwork * nb];
        let mut i = ki + 1;
        loop {
            let ib = nb.min(k - i + 1);
            if i + ib <= n {
                // Form the triangular factor of the block reflector
                // H = H(i) H(i+1) . . . H(i+ib-1)
                let v = sub(a, ix(i, i, lda), m - i + 1, ib, lda);
                zlarft(
                    b'F',
                    b'C',
                    m - i + 1,
                    ib,
                    &v,
                    lda,
                    &tau[i - 1..],
                    &mut t,
                    nb,
                )?;
                // Apply H to A(i:m,i+ib:n) from the left
                zlarfb(
                    b'L',
                    b'N',
                    b'F',
                    b'C',
                    m - i + 1,
                    n - i - ib + 1,
                    ib,
                    &v,
                    lda,
                    &t,
                    nb,
                    &mut a[ix(i, i + ib, lda)..],
                    lda,
                    &mut w,
                    ldwork,
                )?;
            }
            // Apply H to rows i:m of current block
            zung2r(
                m - i + 1,
                ib,
                ib,
                &mut a[ix(i, i, lda)..],
                lda,
                &tau[i - 1..],
                &mut work,
            )?;
            // Set rows 1:i-1 of current block to zero
            for j in i..i + ib {
                for l in 1..i {
                    a[ix(l, j, lda)] = ZERO;
                }
            }
            if i <= nb {
                break;
            }
            i -= nb;
        }
    }
    Ok(())
}

/// `ZUNGL2` (`SRC/zungl2.f`): form the `m x n` `Q` with orthonormal rows
/// from `k` reflectors. `work` needs `m` entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks;
/// propagates `ZLARF` errors.
pub fn zungl2(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    if n < m {
        return Err(bad("ZUNGL2", -2));
    } else if k > m {
        return Err(bad("ZUNGL2", -3));
    } else if lda < m.max(1) {
        return Err(bad("ZUNGL2", -5));
    }
    if m == 0 {
        return Ok(());
    }
    if k < m {
        // Rows k+1:m to rows of the unit matrix (zungl2.f:165-176)
        for j in 1..=n {
            for l in k + 1..=m {
                a[ix(l, j, lda)] = ZERO;
            }
            if j > k && j <= m {
                a[ix(j, j, lda)] = ONE;
            }
        }
    }
    // zungl2.f:178-199
    for i in (1..=k).rev() {
        if i < n {
            zlacgv(n - i, &mut a[ix(i, i + 1, lda)..], lda);
            if i < m {
                a[ix(i, i, lda)] = ONE;
                let v: Vec<Cplx> = (i..=n).map(|j| a[ix(i, j, lda)]).collect();
                zlarf(
                    b'R',
                    m - i,
                    n - i + 1,
                    &v,
                    1,
                    tau[i - 1].conj(),
                    &mut a[ix(i + 1, i, lda)..],
                    lda,
                    work,
                )?;
            }
            zscal(n - i, -tau[i - 1], &mut a[ix(i, i + 1, lda)..], lda);
            zlacgv(n - i, &mut a[ix(i, i + 1, lda)..], lda);
        }
        a[ix(i, i, lda)] = ONE - tau[i - 1].conj();
        for l in 1..i {
            a[ix(i, l, lda)] = ZERO;
        }
    }
    Ok(())
}

/// `ZUNGLQ` (`SRC/zunglq.f`): unblocked ([`zungl2`]) unless
/// `k > NX = 128`, then blocked as [`zungqr`].
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `lwork < max(1, m)` and as
/// [`zungl2`].
#[allow(clippy::too_many_arguments)]
pub fn zunglq(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    lwork: usize,
) -> Result<(), LapackError> {
    if n < m {
        return Err(bad("ZUNGLQ", -2));
    } else if k > m {
        return Err(bad("ZUNGLQ", -3));
    } else if lda < m.max(1) {
        return Err(bad("ZUNGLQ", -5));
    } else if lwork < m.max(1) {
        return Err(bad("ZUNGLQ", -8));
    }
    if m == 0 {
        return Ok(());
    }
    // zunglq.f:194-217
    let mut nb = NB32;
    let mut nbmin = 2;
    let mut nx = 0;
    let ldwork = m;
    if nb > 1 && nb < k {
        nx = NX128;
        if nx < k {
            let iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = 2;
            }
        }
    }
    let mut work = vec![ZERO; m];
    let (ki, kk);
    if nb >= nbmin && nb < k && nx < k {
        // Use blocked code after the last block. The first kk rows are
        // handled by the block method (zunglq.f:224-233)
        ki = ((k - nx - 1) / nb) * nb;
        kk = k.min(ki + nb);
        // Set A(kk+1:m,1:kk) to zero
        for j in 1..=kk {
            for i in kk + 1..=m {
                a[ix(i, j, lda)] = ZERO;
            }
        }
    } else {
        ki = 0;
        kk = 0;
    }
    // Use unblocked code for the last or only block (zunglq.f:240-242)
    if kk < m {
        zungl2(
            m - kk,
            n - kk,
            k - kk,
            &mut a[ix(kk + 1, kk + 1, lda)..],
            lda,
            &tau[kk..],
            &mut work,
        )?;
    }
    if kk > 0 {
        // Use blocked code (zunglq.f:248-278)
        let mut t = vec![ZERO; nb * nb];
        let mut w = vec![ZERO; ldwork * nb];
        let mut i = ki + 1;
        loop {
            let ib = nb.min(k - i + 1);
            if i + ib <= m {
                // Form the triangular factor of the block reflector
                let v = sub(a, ix(i, i, lda), ib, n - i + 1, lda);
                zlarft(
                    b'F',
                    b'R',
                    n - i + 1,
                    ib,
                    &v,
                    lda,
                    &tau[i - 1..],
                    &mut t,
                    nb,
                )?;
                // Apply H**H to A(i+ib:m,i:n) from the right
                zlarfb(
                    b'R',
                    b'C',
                    b'F',
                    b'R',
                    m - i - ib + 1,
                    n - i + 1,
                    ib,
                    &v,
                    lda,
                    &t,
                    nb,
                    &mut a[ix(i + ib, i, lda)..],
                    lda,
                    &mut w,
                    ldwork,
                )?;
            }
            // Apply H**H to columns i:n of current block
            zungl2(
                ib,
                n - i + 1,
                ib,
                &mut a[ix(i, i, lda)..],
                lda,
                &tau[i - 1..],
                &mut work,
            )?;
            // Set columns 1:i-1 of current block to zero
            for j in 1..i {
                for l in i..i + ib {
                    a[ix(l, j, lda)] = ZERO;
                }
            }
            if i <= nb {
                break;
            }
            i -= nb;
        }
    }
    Ok(())
}

/// `ZUNGBR` (`SRC/zungbr.f`): generate `Q` (`vect = 'Q'`) or `P**H`
/// (`'P'`) from `ZGEBRD`'s reflectors.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks;
/// propagates [`zungqr`]/[`zunglq`] errors.
#[allow(clippy::too_many_arguments)]
pub fn zungbr(
    vect: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    lwork: usize,
) -> Result<(), LapackError> {
    let wantq = lsame(vect, b'Q');
    let mn = m.min(n);
    if !wantq && !lsame(vect, b'P') {
        return Err(bad("ZUNGBR", -1));
    } else if (wantq && (n > m || n < m.min(k)))
        || (!wantq && (m > n || m < n.min(k)))
    {
        return Err(bad("ZUNGBR", -3));
    } else if lda < m.max(1) {
        return Err(bad("ZUNGBR", -6));
    } else if lwork < mn.max(1) {
        return Err(bad("ZUNGBR", -9));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if wantq {
        if m >= k {
            // zungbr.f:260-264
            zungqr(m, n, k, a, lda, tau, lwork)
        } else {
            // Shift the reflector vectors one column right, first row and
            // column of Q to the unit vector (zungbr.f:274-290)
            for j in (2..=m).rev() {
                a[ix(1, j, lda)] = ZERO;
                for i in j + 1..=m {
                    a[ix(i, j, lda)] = a[ix(i, j - 1, lda)];
                }
            }
            a[ix(1, 1, lda)] = ONE;
            for i in 2..=m {
                a[ix(i, 1, lda)] = ZERO;
            }
            if m > 1 {
                let off = ix(2, 2, lda);
                zungqr(m - 1, m - 1, m - 1, &mut a[off..], lda, tau, lwork)?;
            }
            Ok(())
        }
    } else if k < n {
        // zungbr.f:297-301
        zunglq(m, n, k, a, lda, tau, lwork)
    } else {
        // Shift the reflector vectors one row down, first row and column
        // of P**H to the unit vector (zungbr.f:311-327)
        a[ix(1, 1, lda)] = ONE;
        for i in 2..=n {
            a[ix(i, 1, lda)] = ZERO;
        }
        for j in 2..=n {
            for i in (2..j).rev() {
                a[ix(i, j, lda)] = a[ix(i - 1, j, lda)];
            }
            a[ix(1, j, lda)] = ZERO;
        }
        if n > 1 {
            let off = ix(2, 2, lda);
            zunglq(n - 1, n - 1, n - 1, &mut a[off..], lda, tau, lwork)?;
        }
        Ok(())
    }
}

/// `ZBDSQR` (`SRC/zbdsqr.f`) with `ncc = 0`: SVD of a real bidiagonal
/// matrix by implicit zero-shift / shifted QR, applying the rotations to
/// the complex `VT` (`n x ncvt`) and `U` (`nru x n`); without singular
/// vectors (`ncvt = nru = 0`) by dqds ([`dlasq1`]). `uplo = 'U'` or `'L'`.
/// `d` (length `n`) receives the singular values in decreasing order, `e`
/// (length `n-1`) is destroyed. Returns `INFO` (`> 0`: number of
/// unconverged superdiagonals, or `DLASQ1`'s failure code).
///
/// **SDK difference.** As for `DBDSQR` ([`super::svd::dbdsqr`]), the MESA
/// SDK `crmath`-slot object evaluates
/// `TOLMUL = MAX(TEN, MIN(HNDRD, EPS**MEIGTH))` (`zbdsqr.f:374`) as
/// `MAX(TEN, MIN(HNDRD, exp(0*log(EPS))))`, so `TOLMUL = 10`, not netlib's
/// `EPS**(-1/8)`. This port reproduces the SDK.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for an invalid `uplo`, and when the
/// no-vector path ([`dlasq1`], `ncvt = nru = 0`) ends with `DLASQ1`'s
/// `INFO = 2` but `e` has fewer than `n` entries (upstream then writes
/// `E(N)` past the declared `E(N-1)`).
#[allow(clippy::too_many_arguments)]
pub fn zbdsqr(
    uplo: u8,
    n: usize,
    ncvt: usize,
    nru: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [Cplx],
    ldvt: usize,
    u: &mut [Cplx],
    ldu: usize,
) -> Result<usize, LapackError> {
    zbdsqr_tol(uplo, n, ncvt, nru, d, e, vt, ldvt, u, ldu, None)
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
pub(crate) fn zbdsqr_tol(
    uplo: u8,
    n: usize,
    ncvt: usize,
    nru: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [Cplx],
    ldvt: usize,
    u: &mut [Cplx],
    ldu: usize,
    tolmul_override: Option<f64>,
) -> Result<usize, LapackError> {
    const HNDRTH: f64 = 0.01;
    const TEN: f64 = 10.0;
    const HNDRD: f64 = 100.0;
    const MAXITR: usize = 6;
    let lower = lsame(uplo, b'L');
    if !lsame(uplo, b'U') && !lower {
        return Err(bad("ZBDSQR", -1));
    }
    if n == 0 {
        return Ok(0);
    }
    let mut info = 0;
    if n > 1 {
        let rotate = ncvt > 0 || nru > 0;
        if !rotate {
            // No singular vectors: dqds (zbdsqr.f:328-335); INFO = 2 falls
            // through to the QR iteration below
            let mut work = vec![0.0_f64; 4 * n];
            let qinfo = dlasq1(n, d, e, &mut work)?;
            if qinfo != 2 {
                // DLASQ1's INFO is 0, 1 or 3 here (its argument and
                // DLASQ2's negative-data errors cannot arise)
                return Ok(usize::try_from(qinfo).unwrap_or(0));
            }
        }
        let nm1 = n - 1;
        let nm12 = nm1 + nm1;
        let nm13 = nm12 + nm1;
        let mut rwork = vec![0.0_f64; 4 * nm1];
        let mut idir = 0;
        let eps = dlamch::EPS;
        let unfl = dlamch::SFMIN;
        if lower {
            // Rotate to upper bidiagonal (zbdsqr.f:350-368; zbdsqr.o +0x30c, +0x31f)
            for i in 1..n {
                let (cs, sn, r) = dlartg(d[i - 1], e[i - 1]);
                d[i - 1] = r;
                e[i - 1] = f_mul_mesa(d[i], sn);
                d[i] = f_mul_mesa(d[i], cs);
                rwork[i - 1] = cs;
                rwork[nm1 + i - 1] = sn;
            }
            if nru > 0 {
                zlasr(b'R', b'V', b'F', nru, n, &rwork, &rwork[nm1..], u, ldu)?;
            }
        }
        // SDK: EPS**MEIGTH evaluated as exp(0*log(EPS)) (zbdsqr.o +0x42e..+0x474)
        let tolmul = tolmul_override.unwrap_or_else(|| {
            f_max_mesa(
                f_min_mesa(
                    spyres_math::exp(f_mul_mesa(0.0, spyres_math::log(eps))),
                    HNDRD,
                ),
                TEN,
            )
        });
        let tol = f_mul_mesa(tolmul, eps);
        // zbdsqr.f:379-409 (zbdsqr.o +0x4ac..+0x5b7, +0x27d5..+0x27f1)
        let mut smax = 0.0_f64;
        for &di in d.iter().take(n) {
            smax = f_max_mesa(smax, di.abs());
        }
        for &ei in e.iter().take(n - 1) {
            smax = f_max_mesa(smax, ei.abs());
        }
        let mut smin;
        let thresh;
        let floor = f_mul_mesa(
            f_mul_mesa(f_mul_mesa(unfl, n as f64), n as f64),
            MAXITR as f64,
        );
        if tol >= 0.0 {
            let mut sminoa = d[0].abs();
            if sminoa != 0.0 {
                let mut mu = sminoa;
                for i in 2..=n {
                    let denom = f_add_mesa(e[i - 2].abs(), mu);
                    mu = f_mul_mesa(f_div_mesa(mu, denom), d[i - 1].abs());
                    sminoa = f_min_mesa(sminoa, mu);
                    if sminoa == 0.0 {
                        break;
                    }
                }
            }
            sminoa = f_div_mesa(sminoa, f_sqrt_mesa(n as f64));
            thresh = f_max_mesa(floor, f_mul_mesa(sminoa, tol));
        } else {
            thresh = f_max_mesa(floor, f_mul_mesa(smax, tol.abs()));
        }
        let maxitdivn = MAXITR * n;
        let mut iterdivn = 0;
        let mut iter: isize = -1;
        let mut oldll: isize = -1;
        let mut oldm: isize = -1;
        let mut m = n;
        let ni = n as isize;
        // Main loop (label 60, zbdsqr.f:427)
        'l60: loop {
            if m <= 1 {
                break 'l60;
            }
            if iter >= ni {
                iter -= ni;
                iterdivn += 1;
                if iterdivn >= maxitdivn {
                    // Failure to converge (label 200, zbdsqr.f:841-846)
                    info = 0;
                    for &ei in e.iter().take(n - 1) {
                        if ei != 0.0 {
                            info += 1;
                        }
                    }
                    return Ok(info);
                }
            }
            // Find diagonal block (zbdsqr.f:442-468)
            if tol < 0.0 && d[m - 1].abs() <= thresh {
                d[m - 1] = 0.0;
            }
            smax = d[m - 1].abs();
            let mut ll = 0;
            let mut split = false;
            for lll in 1..m {
                ll = m - lll;
                let abss = d[ll - 1].abs();
                let abse = e[ll - 1].abs();
                if tol < 0.0 && abss <= thresh {
                    d[ll - 1] = 0.0;
                }
                if abse <= thresh {
                    split = true;
                    break;
                }
                // zbdsqr.o +0x686, +0x68e
                smax = f_max_mesa(smax, f_max_mesa(abss, abse));
            }
            if split {
                // label 80
                e[ll - 1] = 0.0;
                if ll == m - 1 {
                    m -= 1;
                    continue 'l60;
                }
            } else {
                ll = 0;
            }
            // label 90
            ll += 1;
            if ll == m - 1 {
                // 2x2 block (zbdsqr.f:474-495)
                let r = dlasv2(d[m - 2], e[m - 2], d[m - 1]);
                d[m - 2] = r.ssmax;
                e[m - 2] = 0.0;
                d[m - 1] = r.ssmin;
                if ncvt > 0 {
                    zdrot_in(
                        ncvt,
                        vt,
                        ix(m - 1, 1, ldvt),
                        ldvt,
                        ix(m, 1, ldvt),
                        ldvt,
                        r.csr,
                        r.snr,
                    );
                }
                if nru > 0 {
                    zdrot_in(
                        nru,
                        u,
                        ix(1, m - 1, ldu),
                        1,
                        ix(1, m, ldu),
                        1,
                        r.csl,
                        r.snl,
                    );
                }
                m -= 2;
                continue 'l60;
            }
            let (lli, mi) = (ll as isize, m as isize);
            if lli > oldm || mi < oldll {
                idir = if d[ll - 1].abs() >= d[m - 1].abs() {
                    1
                } else {
                    2
                };
            }
            // Convergence tests (zbdsqr.f:517-572; zbdsqr.o +0x9a9, +0x11aa, +0x2060..+0x21b4)
            smin = 0.0;
            if idir == 1 {
                if e[m - 2].abs() <= f_mul_mesa(d[m - 1].abs(), tol.abs())
                    || (tol < 0.0 && e[m - 2].abs() <= thresh)
                {
                    e[m - 2] = 0.0;
                    continue 'l60;
                }
                if tol >= 0.0 {
                    let mut mu = d[ll - 1].abs();
                    smin = mu;
                    for lll in ll..m {
                        if e[lll - 1].abs() <= f_mul_mesa(mu, tol) {
                            e[lll - 1] = 0.0;
                            continue 'l60;
                        }
                        let denom = f_add_mesa(e[lll - 1].abs(), mu);
                        mu = f_mul_mesa(f_div_mesa(mu, denom), d[lll].abs());
                        smin = f_min_mesa(smin, mu);
                    }
                }
            } else {
                if e[ll - 1].abs() <= f_mul_mesa(tol.abs(), d[ll - 1].abs())
                    || (tol < 0.0 && e[ll - 1].abs() <= thresh)
                {
                    e[ll - 1] = 0.0;
                    continue 'l60;
                }
                if tol >= 0.0 {
                    let mut mu = d[m - 1].abs();
                    smin = mu;
                    for lll in (ll..m).rev() {
                        if e[lll - 1].abs() <= f_mul_mesa(mu, tol) {
                            e[lll - 1] = 0.0;
                            continue 'l60;
                        }
                        let denom = f_add_mesa(e[lll - 1].abs(), mu);
                        mu =
                            f_mul_mesa(f_div_mesa(mu, denom), d[lll - 1].abs());
                        smin = f_min_mesa(smin, mu);
                    }
                }
            }
            oldll = lli;
            oldm = mi;
            // Shift (zbdsqr.f:579-603; zbdsqr.o +0xaa9..+0xab1, +0x20ba..+0x20e6)
            let mut shift;
            if tol >= 0.0
                && f_mul_mesa(f_mul_mesa(n as f64, tol), f_div_mesa(smin, smax))
                    <= f_max_mesa(f_mul_mesa(HNDRTH, tol), eps)
            {
                shift = 0.0;
            } else {
                let sll;
                if idir == 1 {
                    sll = d[ll - 1].abs();
                    shift = dlas2(d[m - 2], e[m - 2], d[m - 1]).0;
                } else {
                    sll = d[m - 1].abs();
                    shift = dlas2(d[ll - 1], e[ll - 1], d[ll]).0;
                }
                if sll > 0.0 {
                    let q = f_div_mesa(shift, sll);
                    if f_mul_mesa(q, q) < eps {
                        shift = 0.0;
                    }
                }
            }
            iter += mi - lli;
            let w = |k: usize, off: usize| off + k - 1;
            if shift == 0.0 {
                if idir == 1 {
                    // Zero-shift QR, top to bottom (zbdsqr.f:617-649; zbdsqr.o +0x13d0..+0x154a)
                    let mut cs = 1.0;
                    let mut oldcs = 1.0;
                    let mut oldsn = 0.0;
                    for i in ll..m {
                        let (c1, s1, r) =
                            dlartg(f_mul_mesa(cs, d[i - 1]), e[i - 1]);
                        cs = c1;
                        let sn = s1;
                        if i > ll {
                            e[i - 2] = f_mul_mesa(oldsn, r);
                        }
                        let (c2, s2, r2) =
                            dlartg(f_mul_mesa(oldcs, r), f_mul_mesa(sn, d[i]));
                        oldcs = c2;
                        oldsn = s2;
                        d[i - 1] = r2;
                        rwork[w(i - ll + 1, 0)] = cs;
                        rwork[w(i - ll + 1, nm1)] = sn;
                        rwork[w(i - ll + 1, nm12)] = oldcs;
                        rwork[w(i - ll + 1, nm13)] = oldsn;
                    }
                    let h = f_mul_mesa(cs, d[m - 1]);
                    d[m - 1] = f_mul_mesa(oldcs, h);
                    e[m - 2] = f_mul_mesa(h, oldsn);
                    apply_rotations(
                        true,
                        m - ll + 1,
                        ncvt,
                        nru,
                        &rwork,
                        nm1,
                        nm12,
                        nm13,
                        vt,
                        ldvt,
                        u,
                        ldu,
                        ll,
                    )?;
                    if e[m - 2].abs() <= thresh {
                        e[m - 2] = 0.0;
                    }
                } else {
                    // Zero-shift QR, bottom to top (zbdsqr.f:655-687; zbdsqr.o +0x1c50..+0x1dca)
                    let mut cs = 1.0;
                    let mut oldcs = 1.0;
                    let mut oldsn = 0.0;
                    for i in (ll + 1..=m).rev() {
                        let (c1, s1, r) =
                            dlartg(f_mul_mesa(cs, d[i - 1]), e[i - 2]);
                        cs = c1;
                        let sn = s1;
                        if i < m {
                            e[i - 1] = f_mul_mesa(oldsn, r);
                        }
                        let (c2, s2, r2) = dlartg(
                            f_mul_mesa(oldcs, r),
                            f_mul_mesa(sn, d[i - 2]),
                        );
                        oldcs = c2;
                        oldsn = s2;
                        d[i - 1] = r2;
                        rwork[w(i - ll, 0)] = cs;
                        rwork[w(i - ll, nm1)] = -sn;
                        rwork[w(i - ll, nm12)] = oldcs;
                        rwork[w(i - ll, nm13)] = -oldsn;
                    }
                    let h = f_mul_mesa(cs, d[ll - 1]);
                    d[ll - 1] = f_mul_mesa(oldcs, h);
                    e[ll - 1] = f_mul_mesa(h, oldsn);
                    apply_rotations(
                        false,
                        m - ll + 1,
                        ncvt,
                        nru,
                        &rwork,
                        nm1,
                        nm12,
                        nm13,
                        vt,
                        ldvt,
                        u,
                        ldu,
                        ll,
                    )?;
                    if e[ll - 1].abs() <= thresh {
                        e[ll - 1] = 0.0;
                    }
                }
            } else if idir == 1 {
                // Shifted QR, top to bottom (zbdsqr.f:697-739; zbdsqr.o +0xb1d..+0xddd)
                let mut f = f_mul_mesa(
                    f_sub_mesa(d[ll - 1].abs(), shift),
                    f_add_mesa(
                        f_div_mesa(shift, d[ll - 1]),
                        sign(1.0, d[ll - 1]),
                    ),
                );
                let mut g = e[ll - 1];
                for i in ll..m {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i > ll {
                        e[i - 2] = r;
                    }
                    f = f_add_mesa(
                        f_mul_mesa(d[i - 1], cosr),
                        f_mul_mesa(e[i - 1], sinr),
                    );
                    e[i - 1] = f_sub_mesa(
                        f_mul_mesa(e[i - 1], cosr),
                        f_mul_mesa(d[i - 1], sinr),
                    );
                    g = f_mul_mesa(sinr, d[i]);
                    d[i] = f_mul_mesa(d[i], cosr);
                    let (cosl, sinl, r) = dlartg(f, g);
                    d[i - 1] = r;
                    f = f_add_mesa(
                        f_mul_mesa(e[i - 1], cosl),
                        f_mul_mesa(d[i], sinl),
                    );
                    d[i] = f_sub_mesa(
                        f_mul_mesa(d[i], cosl),
                        f_mul_mesa(e[i - 1], sinl),
                    );
                    if i < m - 1 {
                        g = f_mul_mesa(sinl, e[i]);
                        e[i] = f_mul_mesa(e[i], cosl);
                    }
                    rwork[w(i - ll + 1, 0)] = cosr;
                    rwork[w(i - ll + 1, nm1)] = sinr;
                    rwork[w(i - ll + 1, nm12)] = cosl;
                    rwork[w(i - ll + 1, nm13)] = sinl;
                }
                e[m - 2] = f;
                apply_rotations(
                    true,
                    m - ll + 1,
                    ncvt,
                    nru,
                    &rwork,
                    nm1,
                    nm12,
                    nm13,
                    vt,
                    ldvt,
                    u,
                    ldu,
                    ll,
                )?;
                if e[m - 2].abs() <= thresh {
                    e[m - 2] = 0.0;
                }
            } else {
                // Shifted QR, bottom to top (zbdsqr.f:745-788; zbdsqr.o +0x21fd..+0x24ae)
                let mut f = f_mul_mesa(
                    f_sub_mesa(d[m - 1].abs(), shift),
                    f_add_mesa(
                        f_div_mesa(shift, d[m - 1]),
                        sign(1.0, d[m - 1]),
                    ),
                );
                let mut g = e[m - 2];
                for i in (ll + 1..=m).rev() {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i < m {
                        e[i - 1] = r;
                    }
                    f = f_add_mesa(
                        f_mul_mesa(d[i - 1], cosr),
                        f_mul_mesa(e[i - 2], sinr),
                    );
                    e[i - 2] = f_sub_mesa(
                        f_mul_mesa(e[i - 2], cosr),
                        f_mul_mesa(d[i - 1], sinr),
                    );
                    g = f_mul_mesa(sinr, d[i - 2]);
                    d[i - 2] = f_mul_mesa(d[i - 2], cosr);
                    let (cosl, sinl, r) = dlartg(f, g);
                    d[i - 1] = r;
                    f = f_add_mesa(
                        f_mul_mesa(e[i - 2], cosl),
                        f_mul_mesa(d[i - 2], sinl),
                    );
                    d[i - 2] = f_sub_mesa(
                        f_mul_mesa(d[i - 2], cosl),
                        f_mul_mesa(e[i - 2], sinl),
                    );
                    if i > ll + 1 {
                        g = f_mul_mesa(sinl, e[i - 3]);
                        e[i - 3] = f_mul_mesa(e[i - 3], cosl);
                    }
                    rwork[w(i - ll, 0)] = cosr;
                    rwork[w(i - ll, nm1)] = -sinr;
                    rwork[w(i - ll, nm12)] = cosl;
                    rwork[w(i - ll, nm13)] = -sinl;
                }
                e[ll - 1] = f;
                if e[ll - 1].abs() <= thresh {
                    e[ll - 1] = 0.0;
                }
                apply_rotations(
                    false,
                    m - ll + 1,
                    ncvt,
                    nru,
                    &rwork,
                    nm1,
                    nm12,
                    nm13,
                    vt,
                    ldvt,
                    u,
                    ldu,
                    ll,
                )?;
            }
        }
    }
    // label 160: make singular values positive, then sort (zbdsqr.f:796-836)
    for i in 1..=n {
        if d[i - 1] < 0.0 {
            d[i - 1] = -d[i - 1];
            if ncvt > 0 {
                zdscal(ncvt, -1.0, &mut vt[ix(i, 1, ldvt)..], ldvt);
            }
        }
    }
    for i in 1..n {
        let mut isub = 1;
        let mut smin = d[0];
        for j in 2..=n + 1 - i {
            if d[j - 1] <= smin {
                isub = j;
                smin = d[j - 1];
            }
        }
        if isub != n + 1 - i {
            d[isub - 1] = d[n - i];
            d[n - i] = smin;
            if ncvt > 0 {
                zswap_in(
                    ncvt,
                    vt,
                    ix(isub, 1, ldvt),
                    ldvt,
                    ix(n + 1 - i, 1, ldvt),
                    ldvt,
                );
            }
            if nru > 0 {
                zswap_in(nru, u, ix(1, isub, ldu), 1, ix(1, n + 1 - i, ldu), 1);
            }
        }
    }
    Ok(info)
}

/// The `ZLASR` updates of `VT` and `U` after a QR sweep (forward: rows of
/// `VT` with `RWORK(1)`, `RWORK(N)`; columns of `U` with `RWORK(NM12+1)`,
/// `RWORK(NM13+1)`; backward: the roles swap).
#[allow(clippy::too_many_arguments)]
fn apply_rotations(
    forward: bool,
    len: usize,
    ncvt: usize,
    nru: usize,
    rwork: &[f64],
    nm1: usize,
    nm12: usize,
    nm13: usize,
    vt: &mut [Cplx],
    ldvt: usize,
    u: &mut [Cplx],
    ldu: usize,
    ll: usize,
) -> Result<(), LapackError> {
    // RWORK(N) is RWORK(NM1+1)
    let (vc, vs, uc, us, dir) = if forward {
        (0, nm1, nm12, nm13, b'F')
    } else {
        (nm12, nm13, 0, nm1, b'B')
    };
    if ncvt > 0 {
        zlasr(
            b'L',
            b'V',
            dir,
            len,
            ncvt,
            &rwork[vc..],
            &rwork[vs..],
            &mut vt[ix(ll, 1, ldvt)..],
            ldvt,
        )?;
    }
    if nru > 0 {
        zlasr(
            b'R',
            b'V',
            dir,
            nru,
            len,
            &rwork[uc..],
            &rwork[us..],
            &mut u[ix(1, ll, ldu)..],
            ldu,
        )?;
    }
    Ok(())
}

/// Output of [`zgesvd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Zgesvd {
    /// Singular values, decreasing.
    pub s: Vec<f64>,
    /// `WORK(1)` on exit (`MAXWRK`, imaginary part 0).
    pub work1: f64,
    /// `INFO` from `ZBDSQR` (`> 0`: unconverged superdiagonals).
    pub info: usize,
}

/// `ZGESVD` (`SRC/zgesvd.f`) with `JOBU = JOBVT = 'A'` and leading
/// dimensions `m`, `m`, `n` (the call GYRE makes): `A = U*S*VT`. `A` is
/// destroyed, `U` is `m x m`, `VT` is `n x n`. `lwork` is the complex
/// workspace size the caller declares (GYRE passes `3*n`); it enters the
/// size checks and selects the workspace variants, as upstream. The real
/// workspace `RWORK(5*min(m, n))` is allocated here. Every shape and job
/// is [`super::zgesvd::zgesvd_full`].
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] when `lwork` is below `MINWRK`;
/// propagates errors of the routines called.
pub fn zgesvd(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    u: &mut [Cplx],
    vt: &mut [Cplx],
    lwork: usize,
) -> Result<Zgesvd, LapackError> {
    zgesvd_tol(m, n, a, u, vt, lwork, None)
}

/// [`zgesvd`] with `ZBDSQR`'s `TOLMUL` replaced. Only for the negative
/// control that shows the SDK's `TOLMUL = 10` is observable in the
/// vectors; not part of the port.
///
/// # Errors
///
/// As [`zgesvd`].
#[doc(hidden)]
pub fn zgesvd_with_tolmul(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    u: &mut [Cplx],
    vt: &mut [Cplx],
    lwork: usize,
    tolmul: f64,
) -> Result<Zgesvd, LapackError> {
    zgesvd_tol(m, n, a, u, vt, lwork, Some(tolmul))
}

/// [`zbdsqr`] with `TOLMUL` replaced (negative control only).
///
/// # Errors
///
/// As [`zbdsqr`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn zbdsqr_with_tolmul(
    uplo: u8,
    n: usize,
    ncvt: usize,
    nru: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [Cplx],
    ldvt: usize,
    u: &mut [Cplx],
    ldu: usize,
    tolmul: f64,
) -> Result<usize, LapackError> {
    zbdsqr_tol(uplo, n, ncvt, nru, d, e, vt, ldvt, u, ldu, Some(tolmul))
}

fn zgesvd_tol(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    u: &mut [Cplx],
    vt: &mut [Cplx],
    lwork: usize,
    tolmul: Option<f64>,
) -> Result<Zgesvd, LapackError> {
    let minmn = m.min(n);
    let mut s = vec![0.0_f64; minmn];
    let mut rwork = vec![0.0_f64; 5 * minmn];
    let r = zgesvd_impl(
        b'A',
        b'A',
        m,
        n,
        a,
        m.max(1),
        &mut s,
        u,
        m.max(1),
        vt,
        n.max(1),
        lwork,
        &mut rwork,
        tolmul,
    )?;
    Ok(Zgesvd {
        s,
        work1: r.work1,
        info: r.info,
    })
}
