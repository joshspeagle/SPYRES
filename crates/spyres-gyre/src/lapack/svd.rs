// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 real SVD (`DGESVD` with `JOBU = JOBVT = 'A'`,
//! every shape, blocked and unblocked): `SRC/dgesvd.f`, `dgebrd.f`,
//! `dlabrd.f`, `dgebd2.f`, `dgeqrf.f`, `dgeqr2.f`, `dgelqf.f`, `dgelq2.f`,
//! `dorgbr.f`, `dorgqr.f`, `dorg2r.f`, `dorglq.f`, `dorgl2.f`, `dormbr.f`,
//! `dormqr.f`, `dormlq.f`, `dorml2.f`, `dbdsqr.f`, double precision, as the
//! MESA SDK `26.6.1` builds them (`gfortran -O2 -fPIC`; `dbdsqr` with the
//! SDK's CRMATH tolerance, see [`dbdsqr`]). `ILAENV` values are those of
//! `SRC/ilaenv.f` (`NB = 32`, `NBMIN = 2`, `NX = 128`).

use spyres_math::{
    f_add_mesa, f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_sqrt_mesa,
    f_sub_mesa,
};
use super::aux::{
    dlacpy, dlange, dlarf, dlarfg, dlartg, dlas2, dlasr, dlasv2, sign,
};
use super::blas::{dgemm, dgemv, drot_in, dscal, dswap_in};
use super::dlasq::dlasq1;
use super::eig::{dlascl_g, dlaset};
use super::{dlamch, ilaenv_mnthr, ilaenv_nb, ix, lsame, LapackError};
pub use spyres_mtx::lapack::larfb::{dlarfb, dlarft};
pub use spyres_mtx::lapack::orgqr::{dorg2r, dorgqr};
pub use spyres_mtx::lapack::orm::dormqr;


fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

fn nb(name: &str) -> usize {
    usize::try_from(ilaenv_nb(name)).unwrap_or(1)
}

/// `ILAENV(3, name, ...)` crossover point for the blocked QR, LQ and
/// bidiagonal reductions and the `Q`/`P` generators (`SRC/ilaenv.f:614-654`:
/// `NX = 128` for `xGEQRF`, `xGELQF`, `xGEBRD`, `xORGQR`, `xORGLQ`).
const NX_BLOCKED: usize = 128;
/// `ILAENV(2, name, ...)` minimum block size for the same routines and for
/// `DORMQR`/`DORMLQ` (`SRC/ilaenv.f:524-612`: `NBMIN = 2`).
const NBMIN_BLOCKED: usize = 2;
/// `ILAENV(1, 'DORMQR'/'DORMLQ', ...)` block size (`SRC/ilaenv.f:412-416`:
/// `NB = 32` for `xORMxx`; [`ilaenv_nb`] does not list these names).
const NB_ORM: usize = 32;

/// `len` elements of `v` from `off` with stride `inc` (a Fortran array
/// argument taken out of a larger array so the callee can borrow both).
fn gather(v: &[f64], off: usize, len: usize, inc: usize) -> Vec<f64> {
    (0..len).map(|k| v[off + k * inc]).collect()
}

/// Write `vals` back into `v` from `off` with stride `inc`.
fn scatter(v: &mut [f64], off: usize, inc: usize, vals: &[f64]) {
    for (k, &x) in vals.iter().enumerate() {
        v[off + k * inc] = x;
    }
}

/// The array argument starting at `off` (empty when a zero-size argument
/// points one past the end, as Fortran allows).
fn tail(v: &[f64], off: usize) -> &[f64] {
    &v[off.min(v.len())..]
}

/// Mutable [`tail`].
fn tail_mut(v: &mut [f64], off: usize) -> &mut [f64] {
    let o = off.min(v.len());
    &mut v[o..]
}

/// `DGEMV` with `x` and `y` passed as gathered vectors (unit stride), so
/// the matrix may live in the same Fortran array as either. The arithmetic
/// does not depend on the strides. Returns the updated `y`.
#[allow(clippy::too_many_arguments)]
fn gemv_v(
    trans: u8,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    x: &[f64],
    beta: f64,
    mut y: Vec<f64>,
) -> Result<Vec<f64>, LapackError> {
    dgemv(trans, m, n, alpha, a, lda, x, 1, beta, &mut y, 1)?;
    Ok(y)
}

/// Number of trips and final index of `DO I = 1, last, step` (`last` may
/// be below `1`): the loop variable after the loop is `1 + trips*step`.
fn do_end(last: isize, step: usize) -> usize {
    if last < 1 {
        1
    } else {
        #[allow(clippy::cast_sign_loss)]
        let trips = (last as usize - 1) / step + 1;
        1 + trips * step
    }
}

/// `DGEBD2` (`SRC/dgebd2.f`): unblocked reduction of a general `m x n`
/// matrix to upper (`m >= n`) or lower (`m < n`) bidiagonal form. `work`
/// needs `max(m, n)` entries.
///
/// # Errors
///
/// Propagates `DLARF` errors.
#[allow(clippy::too_many_arguments)]
pub fn dgebd2(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [f64],
    taup: &mut [f64],
    work: &mut [f64],
) -> Result<(), LapackError> {
    if m < n {
        // Reduce to lower bidiagonal form (dgebd2.f:273-311)
        for i in 1..=m {
            // G(i) annihilates A(i, i+1:n) (dgebd2.f:281-282)
            let mut alpha = a[ix(i, i, lda)];
            let xs = ix(i, n.min(i + 1), lda);
            taup[i - 1] = dlarfg(n - i + 1, &mut alpha, &mut a[xs..], lda);
            a[ix(i, i, lda)] = alpha;
            d[i - 1] = a[ix(i, i, lda)];
            a[ix(i, i, lda)] = 1.0;
            // Apply G(i) to A(i+1:m, i:n) from the right (dgebd2.f:288-290)
            if i < m {
                let v = gather(a, ix(i, i, lda), n - i + 1, lda);
                dlarf(
                    b'R',
                    m - i,
                    n - i + 1,
                    &v,
                    1,
                    taup[i - 1],
                    &mut a[ix(i + 1, i, lda)..],
                    lda,
                    work,
                )?;
            }
            a[ix(i, i, lda)] = d[i - 1];
            if i < m {
                // H(i) annihilates A(i+2:m, i) (dgebd2.f:298-299)
                let mut alpha = a[ix(i + 1, i, lda)];
                let xs = ix(m.min(i + 2), i, lda);
                tauq[i - 1] = dlarfg(m - i, &mut alpha, &mut a[xs..], 1);
                a[ix(i + 1, i, lda)] = alpha;
                e[i - 1] = a[ix(i + 1, i, lda)];
                a[ix(i + 1, i, lda)] = 1.0;
                // Apply H(i) to A(i+1:m, i+1:n) from the left
                // (dgebd2.f:305-306)
                let v = gather(a, ix(i + 1, i, lda), m - i, 1);
                dlarf(
                    b'L',
                    m - i,
                    n - i,
                    &v,
                    1,
                    tauq[i - 1],
                    &mut a[ix(i + 1, i + 1, lda)..],
                    lda,
                    work,
                )?;
                a[ix(i + 1, i, lda)] = e[i - 1];
            } else {
                tauq[i - 1] = 0.0;
            }
        }
        return Ok(());
    }
    for i in 1..=n {
        // H(i) annihilates A(i+1:m, i) (dgebd2.f:242-252)
        let mut alpha = a[ix(i, i, lda)];
        let xs = ix(m.min(i + 1), i, lda);
        tauq[i - 1] = dlarfg(m - i + 1, &mut alpha, &mut a[xs..], 1);
        a[ix(i, i, lda)] = alpha;
        d[i - 1] = a[ix(i, i, lda)];
        a[ix(i, i, lda)] = 1.0;
        if i < n {
            let v: Vec<f64> = a[ix(i, i, lda)..ix(m, i, lda) + 1].to_vec();
            dlarf(
                b'L',
                m - i + 1,
                n - i,
                &v,
                1,
                tauq[i - 1],
                &mut a[ix(i, i + 1, lda)..],
                lda,
                work,
            )?;
        }
        a[ix(i, i, lda)] = d[i - 1];
        if i < n {
            // G(i) annihilates A(i, i+2:n) (dgebd2.f:254-271)
            let mut alpha = a[ix(i, i + 1, lda)];
            let xs = ix(i, n.min(i + 2), lda);
            taup[i - 1] = dlarfg(n - i, &mut alpha, &mut a[xs..], lda);
            a[ix(i, i + 1, lda)] = alpha;
            e[i - 1] = a[ix(i, i + 1, lda)];
            a[ix(i, i + 1, lda)] = 1.0;
            let v: Vec<f64> = (i + 1..=n).map(|j| a[ix(i, j, lda)]).collect();
            if m > i {
                dlarf(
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
            }
            a[ix(i, i + 1, lda)] = e[i - 1];
        } else {
            taup[i - 1] = 0.0;
        }
    }
    Ok(())
}

/// `DLABRD` (`SRC/dlabrd.f`): reduce the first `nb` rows and columns of the
/// `m x n` matrix `A` to bidiagonal form and return the matrices `X`
/// (`m x nb`, leading dimension `ldx`) and `Y` (`n x nb`, `ldy`) needed to
/// update the rest (`A := A - V*Y**T - X*U**T`). Upper bidiagonal for
/// `m >= n`, lower otherwise.
///
/// Every `DGEMV` here reads and writes parts of the same arrays; the
/// vector operands are gathered into temporaries, which leaves
/// the arithmetic unchanged.
///
/// # Errors
///
/// Propagates `DGEMV` errors.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn dlabrd(
    m: usize,
    n: usize,
    nb: usize,
    a: &mut [f64],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [f64],
    taup: &mut [f64],
    x: &mut [f64],
    ldx: usize,
    y: &mut [f64],
    ldy: usize,
) -> Result<(), LapackError> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    if m >= n {
        // Reduce to upper bidiagonal form (dlabrd.f:249-308)
        for i in 1..=nb {
            // Update A(i:m, i) (dlabrd.f:253-256)
            let yv = gemv_v(
                b'N',
                m - i + 1,
                i - 1,
                -1.0,
                tail(a, ix(i, 1, lda)),
                lda,
                &gather(y, ix(i, 1, ldy), i - 1, ldy),
                1.0,
                gather(a, ix(i, i, lda), m - i + 1, 1),
            )?;
            scatter(a, ix(i, i, lda), 1, &yv);
            let yv = gemv_v(
                b'N',
                m - i + 1,
                i - 1,
                -1.0,
                tail(x, ix(i, 1, ldx)),
                ldx,
                &gather(a, ix(1, i, lda), i - 1, 1),
                1.0,
                gather(a, ix(i, i, lda), m - i + 1, 1),
            )?;
            scatter(a, ix(i, i, lda), 1, &yv);
            // Generate H(i) to annihilate A(i+1:m, i) (dlabrd.f:260-262)
            let mut alpha = a[ix(i, i, lda)];
            let xs = ix(m.min(i + 1), i, lda);
            tauq[i - 1] = dlarfg(m - i + 1, &mut alpha, &mut a[xs..], 1);
            a[ix(i, i, lda)] = alpha;
            d[i - 1] = a[ix(i, i, lda)];
            if i < n {
                a[ix(i, i, lda)] = 1.0;
                // Compute Y(i+1:n, i) (dlabrd.f:268-278)
                let ai = gather(a, ix(i, i, lda), m - i + 1, 1);
                let yv = gemv_v(
                    b'T',
                    m - i + 1,
                    n - i,
                    1.0,
                    tail(a, ix(i, i + 1, lda)),
                    lda,
                    &ai,
                    0.0,
                    gather(y, ix(i + 1, i, ldy), n - i, 1),
                )?;
                scatter(y, ix(i + 1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    m - i + 1,
                    i - 1,
                    1.0,
                    tail(a, ix(i, 1, lda)),
                    lda,
                    &ai,
                    0.0,
                    gather(y, ix(1, i, ldy), i - 1, 1),
                )?;
                scatter(y, ix(1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    n - i,
                    i - 1,
                    -1.0,
                    tail(y, ix(i + 1, 1, ldy)),
                    ldy,
                    &gather(y, ix(1, i, ldy), i - 1, 1),
                    1.0,
                    gather(y, ix(i + 1, i, ldy), n - i, 1),
                )?;
                scatter(y, ix(i + 1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    m - i + 1,
                    i - 1,
                    1.0,
                    tail(x, ix(i, 1, ldx)),
                    ldx,
                    &ai,
                    0.0,
                    gather(y, ix(1, i, ldy), i - 1, 1),
                )?;
                scatter(y, ix(1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    i - 1,
                    n - i,
                    -1.0,
                    tail(a, ix(1, i + 1, lda)),
                    lda,
                    &gather(y, ix(1, i, ldy), i - 1, 1),
                    1.0,
                    gather(y, ix(i + 1, i, ldy), n - i, 1),
                )?;
                scatter(y, ix(i + 1, i, ldy), 1, &yv);
                dscal(n - i, tauq[i - 1], &mut y[ix(i + 1, i, ldy)..], 1);
                // Update A(i, i+1:n) (dlabrd.f:282-285)
                let yv = gemv_v(
                    b'N',
                    n - i,
                    i,
                    -1.0,
                    tail(y, ix(i + 1, 1, ldy)),
                    ldy,
                    &gather(a, ix(i, 1, lda), i, lda),
                    1.0,
                    gather(a, ix(i, i + 1, lda), n - i, lda),
                )?;
                scatter(a, ix(i, i + 1, lda), lda, &yv);
                let yv = gemv_v(
                    b'T',
                    i - 1,
                    n - i,
                    -1.0,
                    tail(a, ix(1, i + 1, lda)),
                    lda,
                    &gather(x, ix(i, 1, ldx), i - 1, ldx),
                    1.0,
                    gather(a, ix(i, i + 1, lda), n - i, lda),
                )?;
                scatter(a, ix(i, i + 1, lda), lda, &yv);
                // Generate G(i) to annihilate A(i, i+2:n) (dlabrd.f:289-292)
                let mut alpha = a[ix(i, i + 1, lda)];
                let xs = ix(i, n.min(i + 2), lda);
                taup[i - 1] = dlarfg(n - i, &mut alpha, &mut a[xs..], lda);
                a[ix(i, i + 1, lda)] = alpha;
                e[i - 1] = a[ix(i, i + 1, lda)];
                a[ix(i, i + 1, lda)] = 1.0;
                // Compute X(i+1:m, i) (dlabrd.f:296-306)
                let ar = gather(a, ix(i, i + 1, lda), n - i, lda);
                let yv = gemv_v(
                    b'N',
                    m - i,
                    n - i,
                    1.0,
                    tail(a, ix(i + 1, i + 1, lda)),
                    lda,
                    &ar,
                    0.0,
                    gather(x, ix(i + 1, i, ldx), m - i, 1),
                )?;
                scatter(x, ix(i + 1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    n - i,
                    i,
                    1.0,
                    tail(y, ix(i + 1, 1, ldy)),
                    ldy,
                    &ar,
                    0.0,
                    gather(x, ix(1, i, ldx), i, 1),
                )?;
                scatter(x, ix(1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    m - i,
                    i,
                    -1.0,
                    tail(a, ix(i + 1, 1, lda)),
                    lda,
                    &gather(x, ix(1, i, ldx), i, 1),
                    1.0,
                    gather(x, ix(i + 1, i, ldx), m - i, 1),
                )?;
                scatter(x, ix(i + 1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    i - 1,
                    n - i,
                    1.0,
                    tail(a, ix(1, i + 1, lda)),
                    lda,
                    &ar,
                    0.0,
                    gather(x, ix(1, i, ldx), i - 1, 1),
                )?;
                scatter(x, ix(1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    m - i,
                    i - 1,
                    -1.0,
                    tail(x, ix(i + 1, 1, ldx)),
                    ldx,
                    &gather(x, ix(1, i, ldx), i - 1, 1),
                    1.0,
                    gather(x, ix(i + 1, i, ldx), m - i, 1),
                )?;
                scatter(x, ix(i + 1, i, ldx), 1, &yv);
                dscal(m - i, taup[i - 1], &mut x[ix(i + 1, i, ldx)..], 1);
            }
        }
    } else {
        // Reduce to lower bidiagonal form (dlabrd.f:313-372)
        for i in 1..=nb {
            // Update A(i, i:n) (dlabrd.f:317-320)
            let yv = gemv_v(
                b'N',
                n - i + 1,
                i - 1,
                -1.0,
                tail(y, ix(i, 1, ldy)),
                ldy,
                &gather(a, ix(i, 1, lda), i - 1, lda),
                1.0,
                gather(a, ix(i, i, lda), n - i + 1, lda),
            )?;
            scatter(a, ix(i, i, lda), lda, &yv);
            let yv = gemv_v(
                b'T',
                i - 1,
                n - i + 1,
                -1.0,
                tail(a, ix(1, i, lda)),
                lda,
                &gather(x, ix(i, 1, ldx), i - 1, ldx),
                1.0,
                gather(a, ix(i, i, lda), n - i + 1, lda),
            )?;
            scatter(a, ix(i, i, lda), lda, &yv);
            // Generate G(i) to annihilate A(i, i+1:n) (dlabrd.f:324-326)
            let mut alpha = a[ix(i, i, lda)];
            let xs = ix(i, n.min(i + 1), lda);
            taup[i - 1] = dlarfg(n - i + 1, &mut alpha, &mut a[xs..], lda);
            a[ix(i, i, lda)] = alpha;
            d[i - 1] = a[ix(i, i, lda)];
            if i < m {
                a[ix(i, i, lda)] = 1.0;
                // Compute X(i+1:m, i) (dlabrd.f:332-342)
                let ar = gather(a, ix(i, i, lda), n - i + 1, lda);
                let yv = gemv_v(
                    b'N',
                    m - i,
                    n - i + 1,
                    1.0,
                    tail(a, ix(i + 1, i, lda)),
                    lda,
                    &ar,
                    0.0,
                    gather(x, ix(i + 1, i, ldx), m - i, 1),
                )?;
                scatter(x, ix(i + 1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    n - i + 1,
                    i - 1,
                    1.0,
                    tail(y, ix(i, 1, ldy)),
                    ldy,
                    &ar,
                    0.0,
                    gather(x, ix(1, i, ldx), i - 1, 1),
                )?;
                scatter(x, ix(1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    m - i,
                    i - 1,
                    -1.0,
                    tail(a, ix(i + 1, 1, lda)),
                    lda,
                    &gather(x, ix(1, i, ldx), i - 1, 1),
                    1.0,
                    gather(x, ix(i + 1, i, ldx), m - i, 1),
                )?;
                scatter(x, ix(i + 1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    i - 1,
                    n - i + 1,
                    1.0,
                    tail(a, ix(1, i, lda)),
                    lda,
                    &ar,
                    0.0,
                    gather(x, ix(1, i, ldx), i - 1, 1),
                )?;
                scatter(x, ix(1, i, ldx), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    m - i,
                    i - 1,
                    -1.0,
                    tail(x, ix(i + 1, 1, ldx)),
                    ldx,
                    &gather(x, ix(1, i, ldx), i - 1, 1),
                    1.0,
                    gather(x, ix(i + 1, i, ldx), m - i, 1),
                )?;
                scatter(x, ix(i + 1, i, ldx), 1, &yv);
                dscal(m - i, taup[i - 1], &mut x[ix(i + 1, i, ldx)..], 1);
                // Update A(i+1:m, i) (dlabrd.f:346-349)
                let yv = gemv_v(
                    b'N',
                    m - i,
                    i - 1,
                    -1.0,
                    tail(a, ix(i + 1, 1, lda)),
                    lda,
                    &gather(y, ix(i, 1, ldy), i - 1, ldy),
                    1.0,
                    gather(a, ix(i + 1, i, lda), m - i, 1),
                )?;
                scatter(a, ix(i + 1, i, lda), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    m - i,
                    i,
                    -1.0,
                    tail(x, ix(i + 1, 1, ldx)),
                    ldx,
                    &gather(a, ix(1, i, lda), i, 1),
                    1.0,
                    gather(a, ix(i + 1, i, lda), m - i, 1),
                )?;
                scatter(a, ix(i + 1, i, lda), 1, &yv);
                // Generate H(i) to annihilate A(i+2:m, i) (dlabrd.f:353-356)
                let mut alpha = a[ix(i + 1, i, lda)];
                let xs = ix(m.min(i + 2), i, lda);
                tauq[i - 1] = dlarfg(m - i, &mut alpha, &mut a[xs..], 1);
                a[ix(i + 1, i, lda)] = alpha;
                e[i - 1] = a[ix(i + 1, i, lda)];
                a[ix(i + 1, i, lda)] = 1.0;
                // Compute Y(i+1:n, i) (dlabrd.f:360-370)
                let ac = gather(a, ix(i + 1, i, lda), m - i, 1);
                let yv = gemv_v(
                    b'T',
                    m - i,
                    n - i,
                    1.0,
                    tail(a, ix(i + 1, i + 1, lda)),
                    lda,
                    &ac,
                    0.0,
                    gather(y, ix(i + 1, i, ldy), n - i, 1),
                )?;
                scatter(y, ix(i + 1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    m - i,
                    i - 1,
                    1.0,
                    tail(a, ix(i + 1, 1, lda)),
                    lda,
                    &ac,
                    0.0,
                    gather(y, ix(1, i, ldy), i - 1, 1),
                )?;
                scatter(y, ix(1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'N',
                    n - i,
                    i - 1,
                    -1.0,
                    tail(y, ix(i + 1, 1, ldy)),
                    ldy,
                    &gather(y, ix(1, i, ldy), i - 1, 1),
                    1.0,
                    gather(y, ix(i + 1, i, ldy), n - i, 1),
                )?;
                scatter(y, ix(i + 1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    m - i,
                    i,
                    1.0,
                    tail(x, ix(i + 1, 1, ldx)),
                    ldx,
                    &ac,
                    0.0,
                    gather(y, ix(1, i, ldy), i, 1),
                )?;
                scatter(y, ix(1, i, ldy), 1, &yv);
                let yv = gemv_v(
                    b'T',
                    i,
                    n - i,
                    -1.0,
                    tail(a, ix(1, i + 1, lda)),
                    lda,
                    &gather(y, ix(1, i, ldy), i, 1),
                    1.0,
                    gather(y, ix(i + 1, i, ldy), n - i, 1),
                )?;
                scatter(y, ix(i + 1, i, ldy), 1, &yv);
                dscal(n - i, tauq[i - 1], &mut y[ix(i + 1, i, ldy)..], 1);
            }
        }
    }
    Ok(())
}

/// `DGEBRD` (`SRC/dgebrd.f`): reduce a general `m x n` matrix to bidiagonal
/// form, blocked (`DLABRD` plus two `DGEMM` updates per block) while more
/// than `NX = max(NB, 128)` rows/columns remain, then `DGEBD2`. `lwork` is
/// the workspace size the caller passes (`-1` is a query); it sets the block
/// size exactly as upstream (`dgebrd.f:276-302`). Returns `WORK(1)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dgebrd.f:248-262`), or
/// errors from the callees.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dgebrd(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [f64],
    taup: &mut [f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    let mut nbv = nb("DGEBRD").max(1);
    let lwkopt = (m + n) * nbv;
    let lquery = lwork == -1;
    if lda < m.max(1) {
        return Err(bad("DGEBRD", -4));
    } else if lwork < m.max(n).max(1) as isize && !lquery {
        return Err(bad("DGEBRD", -10));
    }
    if lquery {
        return Ok(lwkopt as f64);
    }
    let minmn = m.min(n);
    if minmn == 0 {
        return Ok(1.0);
    }
    let mut ws = m.max(n);
    let ldwrkx = m;
    let ldwrky = n;
    let mut nx;
    if nbv > 1 && nbv < minmn {
        // Crossover point (dgebrd.f:280)
        nx = nbv.max(NX_BLOCKED);
        if nx < minmn {
            ws = (m + n) * nbv;
            if (lwork as usize) < ws {
                // Reduce NB to what the workspace allows (dgebrd.f:291-297)
                let nbmin = NBMIN_BLOCKED;
                if lwork as usize >= (m + n) * nbmin {
                    nbv = lwork as usize / (m + n);
                } else {
                    nbv = 1;
                    nx = minmn;
                }
            }
        }
    } else {
        nx = minmn;
    }
    // X is WORK(1:LDWRKX*NB), Y is WORK(LDWRKX*NB+1:) (dgebrd.f:310-312)
    let mut xw = vec![0.0_f64; ldwrkx * nbv];
    let mut yw = vec![0.0_f64; ldwrky * nbv];
    let last = minmn as isize - nx as isize;
    let mut i = 1;
    while (i as isize) <= last {
        // Reduce rows and columns i:i+nb-1 (dgebrd.f:310-312)
        dlabrd(
            m - i + 1,
            n - i + 1,
            nbv,
            &mut a[ix(i, i, lda)..],
            lda,
            &mut d[i - 1..],
            &mut e[i - 1..],
            &mut tauq[i - 1..],
            &mut taup[i - 1..],
            &mut xw,
            ldwrkx,
            &mut yw,
            ldwrky,
        )?;
        // Update the trailing submatrix A(i+nb:m, i+nb:n) (dgebrd.f:317-323)
        let (left, right) = a.split_at_mut(ix(1, i + nbv, lda));
        dgemm(
            b'N',
            b'T',
            m - i - nbv + 1,
            n - i - nbv + 1,
            nbv,
            -1.0,
            tail(left, ix(i + nbv, i, lda)),
            lda,
            tail(&yw, ix(nbv + 1, 1, ldwrky)),
            ldwrky,
            1.0,
            tail_mut(right, ix(i + nbv, 1, lda)),
            lda,
        )?;
        // B operand A(i:i+nb-1, i+nb:n) shares columns with the result
        let ncol = n - i - nbv + 1;
        let mut bop = vec![0.0_f64; nbv * ncol];
        for jj in 1..=ncol {
            for ii in 1..=nbv {
                bop[ix(ii, jj, nbv)] = a[ix(i + ii - 1, i + nbv + jj - 1, lda)];
            }
        }
        dgemm(
            b'N',
            b'N',
            m - i - nbv + 1,
            ncol,
            nbv,
            -1.0,
            tail(&xw, ix(nbv + 1, 1, ldwrkx)),
            ldwrkx,
            &bop,
            nbv,
            1.0,
            tail_mut(a, ix(i + nbv, i + nbv, lda)),
            lda,
        )?;
        // Copy diagonal and off-diagonal elements of B back into A
        // (dgebrd.f:327-337)
        if m >= n {
            for j in i..i + nbv {
                a[ix(j, j, lda)] = d[j - 1];
                a[ix(j, j + 1, lda)] = e[j - 1];
            }
        } else {
            for j in i..i + nbv {
                a[ix(j, j, lda)] = d[j - 1];
                a[ix(j + 1, j, lda)] = e[j - 1];
            }
        }
        i += nbv;
    }
    debug_assert_eq!(i, do_end(last, nbv));
    // Reduce the remainder of the matrix (dgebrd.f:342-343)
    let mut work = vec![0.0_f64; m.max(n)];
    dgebd2(
        m - i + 1,
        n - i + 1,
        &mut a[ix(i, i, lda)..],
        lda,
        &mut d[i - 1..],
        &mut e[i - 1..],
        &mut tauq[i - 1..],
        &mut taup[i - 1..],
        &mut work,
    )?;
    Ok(ws as f64)
}

/// `DGEQR2` (`SRC/dgeqr2.f`): unblocked `QR` factorization `A = Q*R`.
/// `work` needs `n` entries.
///
/// # Errors
///
/// Propagates `DLARF` errors.
pub fn dgeqr2(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    work: &mut [f64],
) -> Result<(), LapackError> {
    let k = m.min(n);
    for i in 1..=k {
        // H(i) annihilates A(i+1:m, i) (dgeqr2.f:181-182)
        let mut alpha = a[ix(i, i, lda)];
        let xs = ix(m.min(i + 1), i, lda);
        tau[i - 1] = dlarfg(m - i + 1, &mut alpha, &mut a[xs..], 1);
        a[ix(i, i, lda)] = alpha;
        if i < n {
            // Apply H(i) to A(i:m, i+1:n) from the left (dgeqr2.f:187-191)
            let aii = a[ix(i, i, lda)];
            a[ix(i, i, lda)] = 1.0;
            let v = gather(a, ix(i, i, lda), m - i + 1, 1);
            dlarf(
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
            a[ix(i, i, lda)] = aii;
        }
    }
    Ok(())
}

/// `DGEQRF` (`SRC/dgeqrf.f`): blocked `QR` factorization. `lwork = -1` is a
/// query; otherwise `lwork` sets the block size as upstream
/// (`dgeqrf.f:213-237`). Returns `WORK(1)`.
///
/// The triangular factor `T` (`WORK(1:IB,1:IB)`) and the `DLARFB`
/// workspace (`WORK(IB+1)`, same leading dimension) are scratch written
/// before they are read, so they are separate temporaries here.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dgeqrf.f:183-204`), or
/// errors from the callees.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dgeqrf(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    let k = m.min(n);
    let mut nbv = nb("DGEQRF");
    let lquery = lwork == -1;
    if lda < m.max(1) {
        return Err(bad("DGEQRF", -4));
    } else if !lquery && (lwork <= 0 || (m > 0 && lwork < n.max(1) as isize)) {
        return Err(bad("DGEQRF", -7));
    }
    if lquery {
        return Ok(if k == 0 { 1.0 } else { (n * nbv) as f64 });
    }
    if k == 0 {
        return Ok(1.0);
    }
    let mut nbmin = 2;
    let mut nx = 0;
    let mut iws = n;
    let ldwork = n;
    if nbv > 1 && nbv < k {
        nx = NX_BLOCKED;
        if nx < k {
            iws = ldwork * nbv;
            if (lwork as usize) < iws {
                nbv = lwork as usize / ldwork;
                nbmin = NBMIN_BLOCKED;
            }
        }
    }
    let mut work = vec![0.0_f64; n.max(1)];
    let mut i = 1;
    if nbv >= nbmin && nbv < k && nx < k {
        // Use blocked code initially (dgeqrf.f:243-266)
        let mut t = vec![0.0_f64; ldwork * nbv];
        let mut w = vec![0.0_f64; ldwork * nbv];
        while i + nx <= k {
            let ib = (k - i + 1).min(nbv);
            dgeqr2(
                m - i + 1,
                ib,
                &mut a[ix(i, i, lda)..],
                lda,
                &mut tau[i - 1..],
                &mut work,
            )?;
            if i + ib <= n {
                // Form T, then apply H**T to A(i:m, i+ib:n) from the left
                dlarft(
                    b'F',
                    b'C',
                    m - i + 1,
                    ib,
                    &a[ix(i, i, lda)..],
                    lda,
                    &tau[i - 1..],
                    &mut t,
                    ldwork,
                )?;
                let (left, right) = a.split_at_mut(ix(1, i + ib, lda));
                dlarfb(
                    b'L',
                    b'T',
                    b'F',
                    b'C',
                    m - i + 1,
                    n - i - ib + 1,
                    ib,
                    &left[ix(i, i, lda)..],
                    lda,
                    &t,
                    ldwork,
                    &mut right[ix(i, 1, lda)..],
                    lda,
                    &mut w,
                    ldwork,
                )?;
            }
            i += nbv;
        }
    }
    // Use unblocked code to factor the last or only block
    // (dgeqrf.f:273-275)
    if i <= k {
        dgeqr2(
            m - i + 1,
            n - i + 1,
            &mut a[ix(i, i, lda)..],
            lda,
            &mut tau[i - 1..],
            &mut work,
        )?;
    }
    Ok(iws as f64)
}

/// `DGELQ2` (`SRC/dgelq2.f`): unblocked `LQ` factorization `A = L*Q`.
/// `work` needs `m` entries.
///
/// # Errors
///
/// Propagates `DLARF` errors.
pub fn dgelq2(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    work: &mut [f64],
) -> Result<(), LapackError> {
    let k = m.min(n);
    for i in 1..=k {
        // G(i) annihilates A(i, i+1:n) (dgelq2.f:180-181)
        let mut alpha = a[ix(i, i, lda)];
        let xs = ix(i, n.min(i + 1), lda);
        tau[i - 1] = dlarfg(n - i + 1, &mut alpha, &mut a[xs..], lda);
        a[ix(i, i, lda)] = alpha;
        if i < m {
            // Apply G(i) to A(i+1:m, i:n) from the right (dgelq2.f:186-190)
            let aii = a[ix(i, i, lda)];
            a[ix(i, i, lda)] = 1.0;
            let v = gather(a, ix(i, i, lda), n - i + 1, lda);
            dlarf(
                b'R',
                m - i,
                n - i + 1,
                &v,
                1,
                tau[i - 1],
                &mut a[ix(i + 1, i, lda)..],
                lda,
                work,
            )?;
            a[ix(i, i, lda)] = aii;
        }
    }
    Ok(())
}

/// The `k x ncol` block of `A` starting at `(i, j)`, copied with leading
/// dimension `k` (a row-stored `V` that shares columns with the matrix
/// `DLARFB` updates; `DLARFB`'s arithmetic does not depend on `LDV`).
fn row_block(
    a: &[f64],
    lda: usize,
    i: usize,
    j: usize,
    k: usize,
    ncol: usize,
) -> Vec<f64> {
    let mut v = vec![0.0_f64; k * ncol];
    for jj in 1..=ncol {
        for ii in 1..=k {
            v[ix(ii, jj, k)] = a[ix(i + ii - 1, j + jj - 1, lda)];
        }
    }
    v
}

/// `DGELQF` (`SRC/dgelqf.f`): blocked `LQ` factorization. `lwork = -1` is a
/// query; otherwise `lwork` sets the block size as upstream
/// (`dgelqf.f:205-229`). Returns `WORK(1)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dgelqf.f:181-195`), or
/// errors from the callees.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dgelqf(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    let mut nbv = nb("DGELQF");
    let lwkopt = m * nbv;
    let lquery = lwork == -1;
    if lda < m.max(1) {
        return Err(bad("DGELQF", -4));
    } else if lwork < m.max(1) as isize && !lquery {
        return Err(bad("DGELQF", -7));
    }
    if lquery {
        return Ok(lwkopt as f64);
    }
    let k = m.min(n);
    if k == 0 {
        return Ok(1.0);
    }
    let mut nbmin = 2;
    let mut nx = 0;
    let mut iws = m;
    let ldwork = m;
    if nbv > 1 && nbv < k {
        nx = NX_BLOCKED;
        if nx < k {
            iws = ldwork * nbv;
            if (lwork as usize) < iws {
                nbv = lwork as usize / ldwork;
                nbmin = NBMIN_BLOCKED;
            }
        }
    }
    let mut work = vec![0.0_f64; m.max(1)];
    let mut i = 1;
    if nbv >= nbmin && nbv < k && nx < k {
        // Use blocked code initially (dgelqf.f:235-258)
        let mut t = vec![0.0_f64; ldwork * nbv];
        let mut w = vec![0.0_f64; ldwork * nbv];
        while i + nx <= k {
            let ib = (k - i + 1).min(nbv);
            dgelq2(
                ib,
                n - i + 1,
                &mut a[ix(i, i, lda)..],
                lda,
                &mut tau[i - 1..],
                &mut work,
            )?;
            if i + ib <= m {
                // Form T, then apply H to A(i+ib:m, i:n) from the right
                dlarft(
                    b'F',
                    b'R',
                    n - i + 1,
                    ib,
                    &a[ix(i, i, lda)..],
                    lda,
                    &tau[i - 1..],
                    &mut t,
                    ldwork,
                )?;
                let v = row_block(a, lda, i, i, ib, n - i + 1);
                dlarfb(
                    b'R',
                    b'N',
                    b'F',
                    b'R',
                    m - i - ib + 1,
                    n - i + 1,
                    ib,
                    &v,
                    ib,
                    &t,
                    ldwork,
                    &mut a[ix(i + ib, i, lda)..],
                    lda,
                    &mut w,
                    ldwork,
                )?;
            }
            i += nbv;
        }
    }
    // Use unblocked code to factor the last or only block
    // (dgelqf.f:265-267)
    if i <= k {
        dgelq2(
            m - i + 1,
            n - i + 1,
            &mut a[ix(i, i, lda)..],
            lda,
            &mut tau[i - 1..],
            &mut work,
        )?;
    }
    Ok(iws as f64)
}

/// `DORGL2` (`SRC/dorgl2.f`): form the `m x n` `Q` with orthonormal rows
/// from `k` reflectors. `work` needs `m` entries.
///
/// # Errors
///
/// Propagates `DLARF` errors.
pub fn dorgl2(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    work: &mut [f64],
) -> Result<(), LapackError> {
    if m == 0 {
        return Ok(());
    }
    if k < m {
        for j in 1..=n {
            for l in k + 1..=m {
                a[ix(l, j, lda)] = 0.0;
            }
            if j > k && j <= m {
                a[ix(j, j, lda)] = 1.0;
            }
        }
    }
    for i in (1..=k).rev() {
        if i < n {
            if i < m {
                a[ix(i, i, lda)] = 1.0;
                let v: Vec<f64> = (i..=n).map(|j| a[ix(i, j, lda)]).collect();
                dlarf(
                    b'R',
                    m - i,
                    n - i + 1,
                    &v,
                    1,
                    tau[i - 1],
                    &mut a[ix(i + 1, i, lda)..],
                    lda,
                    work,
                )?;
            }
            dscal(n - i, -tau[i - 1], &mut a[ix(i, i + 1, lda)..], lda);
        }
        a[ix(i, i, lda)] = f_sub_mesa(1.0, tau[i - 1]);
        for l in 1..i {
            a[ix(i, l, lda)] = 0.0;
        }
    }
    Ok(())
}

/// `DORGLQ` (`SRC/dorglq.f`): form the `m x n` `Q` with orthonormal rows
/// from `k` reflectors, blocked when `NB = 32 < k` and `NX = 128 < k`.
/// `lwork = -1` is a query; otherwise `lwork` sets the block size as
/// upstream (`dorglq.f:194-217`). Returns `WORK(1)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dorglq.f:169-185`), or
/// errors from the callees.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dorglq(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    let mut nbv = nb("DORGLQ");
    let lwkopt = m.max(1) * nbv;
    let lquery = lwork == -1;
    if n < m {
        return Err(bad("DORGLQ", -2));
    } else if k > m {
        return Err(bad("DORGLQ", -3));
    } else if lda < m.max(1) {
        return Err(bad("DORGLQ", -5));
    } else if lwork < m.max(1) as isize && !lquery {
        return Err(bad("DORGLQ", -8));
    }
    if lquery {
        return Ok(lwkopt as f64);
    }
    if m == 0 {
        return Ok(1.0);
    }
    let mut nbmin = 2;
    let mut nx = 0;
    let mut iws = m;
    let ldwork = m;
    if nbv > 1 && nbv < k {
        nx = NX_BLOCKED;
        if nx < k {
            iws = ldwork * nbv;
            if (lwork as usize) < iws {
                nbv = lwork as usize / ldwork;
                nbmin = NBMIN_BLOCKED;
            }
        }
    }
    let (ki, kk);
    if nbv >= nbmin && nbv < k && nx < k {
        // The last block is handled first; zero A(kk+1:m, 1:kk)
        // (dorglq.f:224-233)
        ki = ((k - nx - 1) / nbv) * nbv;
        kk = k.min(ki + nbv);
        for j in 1..=kk {
            for i in kk + 1..=m {
                a[ix(i, j, lda)] = 0.0;
            }
        }
    } else {
        ki = 0;
        kk = 0;
    }
    let mut work = vec![0.0_f64; m.max(1)];
    // Use unblocked code for the last or only block (dorglq.f:240-242)
    if kk < m {
        dorgl2(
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
        // Use blocked code (dorglq.f:248-278)
        let mut t = vec![0.0_f64; ldwork * nbv];
        let mut w = vec![0.0_f64; ldwork * nbv];
        let mut i = ki + 1;
        loop {
            let ib = nbv.min(k - i + 1);
            if i + ib <= m {
                // Form T, then apply H**T to A(i+ib:m, i:n) from the right
                dlarft(
                    b'F',
                    b'R',
                    n - i + 1,
                    ib,
                    &a[ix(i, i, lda)..],
                    lda,
                    &tau[i - 1..],
                    &mut t,
                    ldwork,
                )?;
                let v = row_block(a, lda, i, i, ib, n - i + 1);
                dlarfb(
                    b'R',
                    b'T',
                    b'F',
                    b'R',
                    m - i - ib + 1,
                    n - i + 1,
                    ib,
                    &v,
                    ib,
                    &t,
                    ldwork,
                    &mut a[ix(i + ib, i, lda)..],
                    lda,
                    &mut w,
                    ldwork,
                )?;
            }
            // Apply H**T to columns i:n of the current block
            dorgl2(
                ib,
                n - i + 1,
                ib,
                &mut a[ix(i, i, lda)..],
                lda,
                &tau[i - 1..],
                &mut work,
            )?;
            // Set columns 1:i-1 of the current block to zero
            for j in 1..i {
                for l in i..i + ib {
                    a[ix(l, j, lda)] = 0.0;
                }
            }
            if i <= nbv {
                break;
            }
            i -= nbv;
        }
    }
    Ok(iws as f64)
}

/// `DORGBR` (`SRC/dorgbr.f`): generate `Q` (`vect = 'Q'`, `m x n`) or
/// `P**T` (`'P'`, `m x n`) from `DGEBRD`'s reflectors, through `DORGQR`
/// or `DORGLQ`. `lwork = -1` is a query. Returns `WORK(1)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dorgbr.f:198-212`), or
/// errors from the callees.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
pub fn dorgbr(
    vect: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    let wantq = lsame(vect, b'Q');
    let mn = m.min(n);
    let lquery = lwork == -1;
    if !wantq && !lsame(vect, b'P') {
        return Err(bad("DORGBR", -1));
    } else if (wantq && (n > m || n < m.min(k)))
        || (!wantq && (m > n || m < n.min(k)))
    {
        return Err(bad("DORGBR", -3));
    } else if lda < m.max(1) {
        return Err(bad("DORGBR", -6));
    } else if lwork < mn.max(1) as isize && !lquery {
        return Err(bad("DORGBR", -9));
    }
    // Workspace query of the callee (dorgbr.f:214-237)
    let mut work1 = 1.0_f64;
    if wantq {
        if m >= k {
            work1 = dorgqr(m, n, k, &mut [], lda, &[], -1)?;
        } else if m > 1 {
            work1 = dorgqr(m - 1, m - 1, m - 1, &mut [], lda, &[], -1)?;
        }
    } else if k < n {
        work1 = dorglq(m, n, k, &mut [], lda, &[], -1)?;
    } else if n > 1 {
        work1 = dorglq(n - 1, n - 1, n - 1, &mut [], lda, &[], -1)?;
    }
    let lwkopt = (work1 as usize).max(mn);
    if lquery {
        return Ok(lwkopt as f64);
    }
    if m == 0 || n == 0 {
        return Ok(1.0);
    }
    if wantq {
        if m >= k {
            // Q was determined by a call to DGEBRD with m >= k
            // (dorgbr.f:259-263)
            dorgqr(m, n, k, a, lda, tau, lwork)?;
        } else {
            // Shift the reflector vectors one column to the right and set
            // the first row and column of Q to the unit vector
            // (dorgbr.f:273-289)
            for j in (2..=m).rev() {
                a[ix(1, j, lda)] = 0.0;
                for i in j + 1..=m {
                    a[ix(i, j, lda)] = a[ix(i, j - 1, lda)];
                }
            }
            a[ix(1, 1, lda)] = 1.0;
            for i in 2..=m {
                a[ix(i, 1, lda)] = 0.0;
            }
            if m > 1 {
                let off = ix(2, 2, lda);
                dorgqr(m - 1, m - 1, m - 1, &mut a[off..], lda, tau, lwork)?;
            }
        }
    } else if k < n {
        // P**T was determined by a call to DGEBRD with k < n
        // (dorgbr.f:296-300)
        dorglq(m, n, k, a, lda, tau, lwork)?;
    } else {
        // Shift the reflector vectors one row down, first row/col of P**T
        // to the unit vector (dorgbr.f:310-326)
        a[ix(1, 1, lda)] = 1.0;
        for i in 2..=n {
            a[ix(i, 1, lda)] = 0.0;
        }
        for j in 2..=n {
            for i in (2..j).rev() {
                a[ix(i, j, lda)] = a[ix(i - 1, j, lda)];
            }
            a[ix(1, j, lda)] = 0.0;
        }
        if n > 1 {
            let off = ix(2, 2, lda);
            dorglq(n - 1, n - 1, n - 1, &mut a[off..], lda, tau, lwork)?;
        }
    }
    Ok(lwkopt as f64)
}

/// `DORML2` (`SRC/dorml2.f`): overwrite `C` with `Q*C`, `Q**T*C`, `C*Q` or
/// `C*Q**T`, `Q` from `k` row-stored reflectors (`DGELQF`). `work` needs
/// `n` (left) or `m` (right) entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dorml2.f:208-226`), or
/// `DLARF` errors.
#[allow(clippy::too_many_arguments)]
pub fn dorml2(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) -> Result<(), LapackError> {
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let nq = if left { m } else { n };
    if !left && !lsame(side, b'R') {
        return Err(bad("DORML2", -1));
    } else if !notran && !lsame(trans, b'T') {
        return Err(bad("DORML2", -2));
    } else if k > nq {
        return Err(bad("DORML2", -5));
    } else if lda < k.max(1) {
        return Err(bad("DORML2", -7));
    } else if ldc < m.max(1) {
        return Err(bad("DORML2", -10));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let order: Vec<usize> = if (left && notran) || (!left && !notran) {
        (1..=k).collect()
    } else {
        (1..=k).rev().collect()
    };
    let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1_usize, 1_usize);
    for i in order {
        if left {
            // H(i) is applied to C(i:m, 1:n) (dorml2.f:257-258)
            mi = m - i + 1;
            ic = i;
        } else {
            // H(i) is applied to C(1:m, i:n) (dorml2.f:263-264)
            ni = n - i + 1;
            jc = i;
        }
        // Apply H(i) (dorml2.f:269-273)
        let aii = a[ix(i, i, lda)];
        a[ix(i, i, lda)] = 1.0;
        dlarf(
            side,
            mi,
            ni,
            &a[ix(i, i, lda)..],
            lda,
            tau[i - 1],
            &mut c[ix(ic, jc, ldc)..],
            ldc,
            work,
        )?;
        a[ix(i, i, lda)] = aii;
    }
    Ok(())
}

/// `DORMLQ` (`SRC/dormlq.f`): blocked [`dorml2`]. `lwork = -1` is a
/// query; with `LWORK < LWKOPT` the block size is reduced to
/// `(LWORK - TSIZE)/LDWORK` (`dormlq.f:264-272`). Returns `WORK(1)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dormlq.f:222-255`), or
/// errors from the callees.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dormlq(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    lwork: isize,
) -> Result<f64, LapackError> {
    const NBMAX: usize = 64;
    const LDT: usize = NBMAX + 1;
    const TSIZE: usize = LDT * NBMAX;
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let lquery = lwork == -1;
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    if !left && !lsame(side, b'R') {
        return Err(bad("DORMLQ", -1));
    } else if !notran && !lsame(trans, b'T') {
        return Err(bad("DORMLQ", -2));
    } else if k > nq {
        return Err(bad("DORMLQ", -5));
    } else if lda < k.max(1) {
        return Err(bad("DORMLQ", -7));
    } else if ldc < m.max(1) {
        return Err(bad("DORMLQ", -10));
    } else if lwork < nw as isize && !lquery {
        return Err(bad("DORMLQ", -12));
    }
    // Workspace requirements (dormlq.f:244-247)
    let mut nbv = NBMAX.min(NB_ORM);
    let lwkopt = nw * nbv + TSIZE;
    if lquery {
        return Ok(lwkopt as f64);
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(1.0);
    }
    let mut nbmin: isize = 2;
    let ldwork = nw;
    // NB may come out zero or negative here (LWORK < TSIZE), which selects
    // the unblocked code (dormlq.f:266-276)
    let mut nbi = nbv as isize;
    if nbv > 1 && nbv < k && (lwork as usize) < lwkopt {
        nbi = (lwork - TSIZE as isize) / ldwork as isize;
        nbmin = NBMIN_BLOCKED as isize;
    }
    if nbi < nbmin || nbi >= k as isize {
        // Use unblocked code (dormlq.f:278-279)
        let mut work = vec![0.0_f64; nw];
        dorml2(side, trans, m, n, k, a, lda, tau, c, ldc, &mut work)?;
    } else {
        // Use blocked code (dormlq.f:284-337)
        nbv = nbi as usize;
        let starts: Vec<usize> = if (left && notran) || (!left && !notran) {
            (1..=k).step_by(nbv).collect()
        } else {
            let i1 = ((k - 1) / nbv) * nbv + 1;
            (0..=(i1 - 1) / nbv).map(|t| i1 - t * nbv).collect()
        };
        let transt = if notran { b'T' } else { b'N' };
        let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1_usize, 1_usize);
        let mut t = vec![0.0_f64; TSIZE];
        let mut w = vec![0.0_f64; ldwork * nbv];
        for i in starts {
            let ib = nbv.min(k - i + 1);
            // Form the triangular factor of the block reflector
            // (dormlq.f:316-317)
            dlarft(
                b'F',
                b'R',
                nq - i + 1,
                ib,
                &a[ix(i, i, lda)..],
                lda,
                &tau[i - 1..],
                &mut t,
                LDT,
            )?;
            if left {
                mi = m - i + 1;
                ic = i;
            } else {
                ni = n - i + 1;
                jc = i;
            }
            // Apply H or H**T (dormlq.f:334-336)
            dlarfb(
                side,
                transt,
                b'F',
                b'R',
                mi,
                ni,
                ib,
                &a[ix(i, i, lda)..],
                lda,
                &t,
                LDT,
                &mut c[ix(ic, jc, ldc)..],
                ldc,
                &mut w,
                ldwork,
            )?;
        }
    }
    Ok(lwkopt as f64)
}

/// `DORMBR` (`SRC/dormbr.f`): apply `Q` or `P` from `DGEBRD` to `C`
/// through `DORMQR` or `DORMLQ`. `lwork = -1` is a query. Returns
/// `WORK(1)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dormbr.f:245-265`), or
/// errors from the callees.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dormbr(
    vect: u8,
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    lwork: isize,
) -> Result<f64, LapackError> {
    let applyq = lsame(vect, b'Q');
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let lquery = lwork == -1;
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    if !applyq && !lsame(vect, b'P') {
        return Err(bad("DORMBR", -1));
    } else if !left && !lsame(side, b'R') {
        return Err(bad("DORMBR", -2));
    } else if !notran && !lsame(trans, b'T') {
        return Err(bad("DORMBR", -3));
    } else if (applyq && lda < nq.max(1)) || (!applyq && lda < nq.min(k).max(1))
    {
        return Err(bad("DORMBR", -8));
    } else if ldc < m.max(1) {
        return Err(bad("DORMBR", -11));
    } else if lwork < nw as isize && !lquery {
        return Err(bad("DORMBR", -13));
    }
    // ILAENV(1, 'DORMQR'/'DORMLQ', ...) = 32 (dormbr.f:268-286)
    let nbv = NB_ORM;
    let lwkopt = nw * nbv;
    if lquery {
        return Ok(lwkopt as f64);
    }
    if m == 0 || n == 0 {
        return Ok(1.0);
    }
    let lw = lwork as usize;
    if applyq {
        if nq >= k {
            // Q was determined by a call to DGEBRD with nq >= k
            // (dormbr.f:310-311)
            let mut work = vec![0.0_f64; lw];
            dormqr(
                side, trans, m, n, k, a, lda, tau, c, ldc, &mut work, lwork,
            )?;
        } else if nq > 1 {
            // (dormbr.f:316-328)
            let (mi, ni, i1, i2) = if left {
                (m - 1, n, 2, 1)
            } else {
                (m, n - 1, 1, 2)
            };
            let mut work = vec![0.0_f64; lw];
            dormqr(
                side,
                trans,
                mi,
                ni,
                nq - 1,
                &mut a[ix(2, 1, lda)..],
                lda,
                tau,
                &mut c[ix(i1, i2, ldc)..],
                ldc,
                &mut work,
                lwork,
            )?;
        }
    } else {
        let transt = if notran { b'T' } else { b'N' };
        if nq > k {
            // P was determined by a call to DGEBRD with nq > k
            // (dormbr.f:343-344)
            dormlq(side, transt, m, n, k, a, lda, tau, c, ldc, lwork)?;
        } else if nq > 1 {
            // (dormbr.f:349-361)
            let (mi, ni, i1, i2) = if left {
                (m - 1, n, 2, 1)
            } else {
                (m, n - 1, 1, 2)
            };
            dormlq(
                side,
                transt,
                mi,
                ni,
                nq - 1,
                &mut a[ix(1, 2, lda)..],
                lda,
                tau,
                &mut c[ix(i1, i2, ldc)..],
                ldc,
                lwork,
            )?;
        }
    }
    Ok(lwkopt as f64)
}

/// `DBDSQR` (`SRC/dbdsqr.f`), `UPLO = 'U'` or `'L'` with singular vectors
/// (`ncvt > 0` or `nru > 0`), `ncc = 0`: SVD of a bidiagonal matrix (a
/// lower one is first rotated to upper form, `dbdsqr.f:358-376`)
/// by implicit zero-shift / shifted QR. `d` (length `n`) receives the
/// singular values in decreasing order, `e` (length `n-1`) is destroyed,
/// `VT` (`n x ncvt`) and `U` (`nru x n`) are updated. Returns `INFO`
/// (`> 0`: number of unconverged superdiagonals).
///
/// **SDK difference.** The MESA SDK `crmath`-slot object evaluates
/// `TOLMUL = MAX(TEN, MIN(HNDRD, EPS**MEIGTH))` (`dbdsqr.f:382`) as
/// `MAX(TEN, MIN(HNDRD, exp(0*log(EPS))))`: the multiplier of `log(EPS)`
/// is a zero register (`pxor`) in the disassembly, so `TOLMUL = 10`, not
/// netlib's `EPS**(-1/8)`. This port reproduces the SDK.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `UPLO` other than `'U'`/`'L'`, and
/// from [`dlasq1`] when no singular vectors are wanted and `e` holds fewer
/// than `n` entries (`DLASQ1` writes `E(N)`, one past `DBDSQR`'s declared
/// `E(N-1)`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
pub fn dbdsqr(
    uplo: u8,
    n: usize,
    ncvt: usize,
    nru: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [f64],
    ldvt: usize,
    u: &mut [f64],
    ldu: usize,
) -> Result<usize, LapackError> {
    dbdsqr_tol(uplo, n, ncvt, nru, d, e, vt, ldvt, u, ldu, None)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
fn dbdsqr_tol(
    uplo: u8,
    n: usize,
    ncvt: usize,
    nru: usize,
    d: &mut [f64],
    e: &mut [f64],
    vt: &mut [f64],
    ldvt: usize,
    u: &mut [f64],
    ldu: usize,
    tolmul_override: Option<f64>,
) -> Result<usize, LapackError> {
    const HNDRTH: f64 = 0.01;
    const TEN: f64 = 10.0;
    const HNDRD: f64 = 100.0;
    const MAXITR: usize = 6;
    let lower = lsame(uplo, b'L');
    if !lsame(uplo, b'U') && !lower {
        return Err(LapackError::IllegalArgument {
            routine: "DBDSQR",
            info: -1,
        });
    }
    if n == 0 {
        return Ok(0);
    }
    let mut info = 0;
    if n > 1 {
        let rotate = ncvt > 0 || nru > 0;
        if !rotate {
            // No singular vectors: dqds (dbdsqr.f:336-343); INFO = 2 falls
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
        let mut work = vec![0.0_f64; 4 * nm1];
        let mut idir = 0;
        let eps = dlamch::EPS;
        let unfl = dlamch::SFMIN;
        // Rotate a lower bidiagonal matrix to upper bidiagonal form,
        // applying the rotations to U from the right (dbdsqr.f:358-376;
        // `NCC = 0`)
        if lower {
            for i in 1..n {
                let (cs, sn, r) = dlartg(d[i - 1], e[i - 1]);
                d[i - 1] = r;
                e[i - 1] = f_mul_mesa(d[i], sn);
                d[i] = f_mul_mesa(d[i], cs);
                work[i - 1] = cs;
                work[nm1 + i - 1] = sn;
            }
            if nru > 0 {
                dlasr(
                    b'R',
                    b'V',
                    b'F',
                    nru,
                    n,
                    &work[..],
                    &work[nm1..],
                    u,
                    ldu,
                )?;
            }
        }
        // SDK: EPS**MEIGTH evaluated as exp(0*log(EPS)) (see doc comment)
        let tolmul = tolmul_override.unwrap_or_else(|| {
            f_max_mesa(
                TEN,
                f_min_mesa(
                    HNDRD,
                    spyres_math::exp(f_mul_mesa(0.0, spyres_math::log(eps))),
                ),
            )
        });
        let tol = f_mul_mesa(tolmul, eps);
        let mut smax = 0.0_f64;
        for &di in d.iter().take(n) {
            smax = f_max_mesa(smax, di.abs());
        }
        for &ei in e.iter().take(n - 1) {
            smax = f_max_mesa(smax, ei.abs());
        }
        let mut smin;
        let thresh;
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
            thresh = f_max_mesa(
                f_mul_mesa(f_mul_mesa(MAXITR as f64, n as f64 * n as f64), unfl),
                f_mul_mesa(sminoa, tol),
            );
        } else {
            thresh = f_max_mesa(
                f_mul_mesa(f_mul_mesa(MAXITR as f64, n as f64 * n as f64), unfl),
                f_mul_mesa(tol.abs(), smax),
            );
        }
        let maxitdivn = MAXITR * n;
        let mut iterdivn = 0;
        let mut iter: isize = -1;
        let mut oldll: isize = -1;
        let mut oldm: isize = -1;
        let mut m = n;
        let ni = n as isize;
        // Main loop (label 60)
        'l60: loop {
            if m <= 1 {
                break 'l60;
            }
            if iter >= ni {
                iter -= ni;
                iterdivn += 1;
                if iterdivn >= maxitdivn {
                    // Failure to converge (label 200)
                    info = 0;
                    for &ei in e.iter().take(n - 1) {
                        if ei != 0.0 {
                            info += 1;
                        }
                    }
                    return Ok(info);
                }
            }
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
                smax = f_max_mesa(f_max_mesa(smax, abss), abse);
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
                // 2x2 block (dbdsqr.f:487-504)
                let r = dlasv2(d[m - 2], e[m - 2], d[m - 1]);
                d[m - 2] = r.ssmax;
                e[m - 2] = 0.0;
                d[m - 1] = r.ssmin;
                if ncvt > 0 {
                    drot_in(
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
                    drot_in(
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
            // Convergence tests (dbdsqr.f:526-581)
            smin = 0.0;
            if idir == 1 {
                if e[m - 2].abs() <= f_mul_mesa(tol.abs(), d[m - 1].abs())
                    || (tol < 0.0 && e[m - 2].abs() <= thresh)
                {
                    e[m - 2] = 0.0;
                    continue 'l60;
                }
                if tol >= 0.0 {
                    let mut mu = d[ll - 1].abs();
                    smin = mu;
                    for lll in ll..m {
                        if e[lll - 1].abs() <= f_mul_mesa(tol, mu) {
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
                        if e[lll - 1].abs() <= f_mul_mesa(tol, mu) {
                            e[lll - 1] = 0.0;
                            continue 'l60;
                        }
                        let denom = f_add_mesa(e[lll - 1].abs(), mu);
                        mu = f_mul_mesa(
                            f_div_mesa(mu, denom),
                            d[lll - 1].abs(),
                        );
                        smin = f_min_mesa(smin, mu);
                    }
                }
            }
            oldll = lli;
            oldm = mi;
            // Shift (dbdsqr.f:588-612)
            let mut shift;
            if tol >= 0.0
                && f_mul_mesa(f_div_mesa(smin, smax), f_mul_mesa(n as f64, tol))
                    <= f_max_mesa(eps, f_mul_mesa(HNDRTH, tol))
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
                    // Zero-shift QR, top to bottom (dbdsqr.f:626-657)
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
                        let (c2, s2, r2) = dlartg(
                            f_mul_mesa(oldcs, r),
                            f_mul_mesa(sn, d[i]),
                        );
                        oldcs = c2;
                        oldsn = s2;
                        d[i - 1] = r2;
                        work[w(i - ll + 1, 0)] = cs;
                        work[w(i - ll + 1, nm1)] = sn;
                        work[w(i - ll + 1, nm12)] = oldcs;
                        work[w(i - ll + 1, nm13)] = oldsn;
                    }
                    let h = f_mul_mesa(cs, d[m - 1]);
                    d[m - 1] = f_mul_mesa(oldcs, h);
                    e[m - 2] = f_mul_mesa(h, oldsn);
                    apply_rotations(
                        true,
                        m - ll + 1,
                        ncvt,
                        nru,
                        &work,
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
                    // Zero-shift QR, bottom to top (dbdsqr.f:664-695)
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
                        work[w(i - ll, 0)] = cs;
                        work[w(i - ll, nm1)] = -sn;
                        work[w(i - ll, nm12)] = oldcs;
                        work[w(i - ll, nm13)] = -oldsn;
                    }
                    let h = f_mul_mesa(cs, d[ll - 1]);
                    d[ll - 1] = f_mul_mesa(oldcs, h);
                    e[ll - 1] = f_mul_mesa(h, oldsn);
                    apply_rotations(
                        false,
                        m - ll + 1,
                        ncvt,
                        nru,
                        &work,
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
                // Shifted QR, top to bottom (dbdsqr.f:706-747)
                let mut f = f_mul_mesa(
                    f_sub_mesa(d[ll - 1].abs(), shift),
                    f_add_mesa(
                        sign(1.0, d[ll - 1]),
                        f_div_mesa(shift, d[ll - 1]),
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
                    work[w(i - ll + 1, 0)] = cosr;
                    work[w(i - ll + 1, nm1)] = sinr;
                    work[w(i - ll + 1, nm12)] = cosl;
                    work[w(i - ll + 1, nm13)] = sinl;
                }
                e[m - 2] = f;
                apply_rotations(
                    true,
                    m - ll + 1,
                    ncvt,
                    nru,
                    &work,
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
                // Shifted QR, bottom to top (dbdsqr.f:754-796)
                let mut f = f_mul_mesa(
                    f_sub_mesa(d[m - 1].abs(), shift),
                    f_add_mesa(
                        sign(1.0, d[m - 1]),
                        f_div_mesa(shift, d[m - 1]),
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
                    work[w(i - ll, 0)] = cosr;
                    work[w(i - ll, nm1)] = -sinr;
                    work[w(i - ll, nm12)] = cosl;
                    work[w(i - ll, nm13)] = -sinl;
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
                    &work,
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
    // label 160: make singular values positive, then sort (dbdsqr.f:806-846)
    for i in 1..=n {
        if d[i - 1] < 0.0 {
            d[i - 1] = -d[i - 1];
            if ncvt > 0 {
                dscal(ncvt, -1.0, &mut vt[ix(i, 1, ldvt)..], ldvt);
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
                dswap_in(
                    ncvt,
                    vt,
                    ix(isub, 1, ldvt),
                    ldvt,
                    ix(n + 1 - i, 1, ldvt),
                    ldvt,
                );
            }
            if nru > 0 {
                dswap_in(nru, u, ix(1, isub, ldu), 1, ix(1, n + 1 - i, ldu), 1);
            }
        }
    }
    Ok(info)
}

/// The `DLASR` updates of `VT` and `U` after a QR sweep (forward: rows of
/// `VT` with `WORK(1)`, `WORK(N)`; columns of `U` with `WORK(NM12+1)`,
/// `WORK(NM13+1)`; backward: the roles swap).
#[allow(clippy::too_many_arguments)]
fn apply_rotations(
    forward: bool,
    len: usize,
    ncvt: usize,
    nru: usize,
    work: &[f64],
    nm1: usize,
    nm12: usize,
    nm13: usize,
    vt: &mut [f64],
    ldvt: usize,
    u: &mut [f64],
    ldu: usize,
    ll: usize,
) -> Result<(), LapackError> {
    // WORK(N) is WORK(NM1+1)
    let (vc, vs, uc, us, dir) = if forward {
        (0, nm1, nm12, nm13, b'F')
    } else {
        (nm12, nm13, 0, nm1, b'B')
    };
    if ncvt > 0 {
        dlasr(
            b'L',
            b'V',
            dir,
            len,
            ncvt,
            &work[vc..],
            &work[vs..],
            &mut vt[ix(ll, 1, ldvt)..],
            ldvt,
        )?;
    }
    if nru > 0 {
        dlasr(
            b'R',
            b'V',
            dir,
            nru,
            len,
            &work[uc..],
            &work[us..],
            &mut u[ix(1, ll, ldu)..],
            ldu,
        )?;
    }
    Ok(())
}

/// Output of [`dgesvd`].
#[derive(Debug, Clone, PartialEq)]
pub struct Gesvd {
    /// Singular values, decreasing.
    pub s: Vec<f64>,
    /// `WORK(1)` on exit (`MAXWRK`).
    pub work1: f64,
    /// `INFO` from `DBDSQR`.
    pub info: usize,
    /// `WORK(2:MIN(M,N))` on exit when `INFO > 0`: the unconverged
    /// superdiagonal of the bidiagonal matrix (`dgesvd.f:3463-3474`,
    /// rescaled at `3482-3490`); empty when `INFO = 0`, where upstream
    /// leaves those entries undefined.
    pub e: Vec<f64>,
}

/// `DGESVD` (`SRC/dgesvd.f`) with `JOBU = JOBVT = 'A'`: `A = U*S*VT` for
/// any `m x n` shape (paths 9 and 10 for `m >= n`, 9t and 10t for
/// `m < n`, chosen by `MNTHR = INT(1.6*MIN(M,N))` and `lwork` as upstream).
/// `A` is destroyed, `U` is `m x m` and `VT` is `n x n` (leading
/// dimensions `max(m, 1)` and `max(n, 1)`). `lwork` is the workspace size
/// the caller declares (GYRE passes `5*n`); it selects the path variant
/// and the block sizes of the callees exactly as upstream. Matrices with
/// max-norm outside `[SMLNUM, BIGNUM]` are scaled with `DLASCL` and the
/// singular values scaled back (`dgesvd.f:652-666`, `3478-3491`).
///
/// Only `JOBU = JOBVT = 'A'` is exposed (what GYRE calls); the other job
/// options (paths 1-8 and 1t-8t) are not ported.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] when `lwork` is below `MINWRK`, or
/// errors from the callees.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub fn dgesvd(
    m: usize,
    n: usize,
    a: &mut [f64],
    u: &mut [f64],
    vt: &mut [f64],
    lwork: usize,
) -> Result<Gesvd, LapackError> {
    dgesvd_tol(m, n, a, u, vt, lwork, None)
}

/// [`dgesvd`] with `DBDSQR`'s `TOLMUL` replaced. Only for the negative
/// control that shows the SDK's `TOLMUL = 10` is observable in the
/// vectors; not part of the port.
///
/// # Errors
///
/// As [`dgesvd`].
#[doc(hidden)]
pub fn dgesvd_with_tolmul(
    m: usize,
    n: usize,
    a: &mut [f64],
    u: &mut [f64],
    vt: &mut [f64],
    lwork: usize,
    tolmul: f64,
) -> Result<Gesvd, LapackError> {
    dgesvd_tol(m, n, a, u, vt, lwork, Some(tolmul))
}

/// `INT(WORK(1))` of a workspace query.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn q(w: f64) -> usize {
    w as usize
}

/// `LWORK - IWORK + 1`, the workspace `DGESVD` hands a callee.
#[allow(clippy::cast_possible_wrap)]
fn lwi(lwork: usize, iwork: usize) -> isize {
    lwork as isize - iwork as isize + 1
}

/// `DGESVD` workspace sizes (`dgesvd.f:303-634`, `JOBU = JOBVT = 'A'`):
/// `(MNTHR, BDSPAC, WRKBL, MAXWRK, MINWRK)`.
fn dgesvd_workspace(
    m: usize,
    n: usize,
    lda: usize,
) -> Result<(usize, usize, usize, usize, usize), LapackError> {
    let minmn = m.min(n);
    let (mut mnthr, mut bdspac, mut wrkbl) = (0, 0, 0);
    let mut minwrk = 1;
    let mut maxwrk = 1;
    let mut dm: [f64; 0] = [];
    if m >= n && minmn > 0 {
        // dgesvd.f:310-331
        mnthr = ilaenv_mnthr(m, n);
        bdspac = 5 * n;
        let lwork_dgeqrf = q(dgeqrf(m, n, &mut dm, lda, &mut [], -1)?);
        let lwork_dorgqr_m = q(dorgqr(m, m, n, &mut dm, lda, &[], -1)?);
        let lwork_dgebrd = q(dgebrd(
            n,
            n,
            &mut dm,
            lda,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            -1,
        )?);
        let lwork_dorgbr_p = q(dorgbr(b'P', n, n, n, &mut dm, lda, &[], -1)?);
        let lwork_dorgbr_q = q(dorgbr(b'Q', n, n, n, &mut dm, lda, &[], -1)?);
        if m >= mnthr {
            // Path 9 (dgesvd.f:427-439)
            wrkbl = n + lwork_dgeqrf;
            wrkbl = wrkbl.max(n + lwork_dorgqr_m);
            wrkbl = wrkbl.max(3 * n + lwork_dgebrd);
            wrkbl = wrkbl.max(3 * n + lwork_dorgbr_q);
            wrkbl = wrkbl.max(3 * n + lwork_dorgbr_p);
            wrkbl = wrkbl.max(bdspac);
            maxwrk = n * n + wrkbl;
            minwrk = (3 * n + m).max(bdspac);
        } else {
            // Path 10 (dgesvd.f:445-465)
            let lwork_dgebrd = q(dgebrd(
                m,
                n,
                &mut dm,
                lda,
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                -1,
            )?);
            maxwrk = 3 * n + lwork_dgebrd;
            let lwork_dorgbr_q =
                q(dorgbr(b'Q', m, m, n, &mut dm, lda, &[], -1)?);
            maxwrk = maxwrk.max(3 * n + lwork_dorgbr_q);
            maxwrk = maxwrk.max(3 * n + lwork_dorgbr_p);
            maxwrk = maxwrk.max(bdspac);
            minwrk = (3 * n + m).max(bdspac);
        }
    } else if minmn > 0 {
        // dgesvd.f:471-492
        mnthr = ilaenv_mnthr(m, n);
        bdspac = 5 * m;
        let lwork_dgelqf = q(dgelqf(m, n, &mut dm, lda, &mut [], -1)?);
        let lwork_dorglq_n = q(dorglq(n, n, m, &mut dm, n, &[], -1)?);
        let lwork_dgebrd = q(dgebrd(
            m,
            m,
            &mut dm,
            lda,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            -1,
        )?);
        let lwork_dorgbr_p = q(dorgbr(b'P', m, m, m, &mut dm, n, &[], -1)?);
        let lwork_dorgbr_q = q(dorgbr(b'Q', m, m, m, &mut dm, n, &[], -1)?);
        if n >= mnthr {
            // Path 9t (dgesvd.f:587-599)
            wrkbl = m + lwork_dgelqf;
            wrkbl = wrkbl.max(m + lwork_dorglq_n);
            wrkbl = wrkbl.max(3 * m + lwork_dgebrd);
            wrkbl = wrkbl.max(3 * m + lwork_dorgbr_p);
            wrkbl = wrkbl.max(3 * m + lwork_dorgbr_q);
            wrkbl = wrkbl.max(bdspac);
            maxwrk = m * m + wrkbl;
            minwrk = (3 * m + n).max(bdspac);
        } else {
            // Path 10t (dgesvd.f:605-626)
            let lwork_dgebrd = q(dgebrd(
                m,
                n,
                &mut dm,
                lda,
                &mut [],
                &mut [],
                &mut [],
                &mut [],
                -1,
            )?);
            maxwrk = 3 * m + lwork_dgebrd;
            let lwork_dorgbr_p = q(dorgbr(b'P', n, n, m, &mut dm, n, &[], -1)?);
            maxwrk = maxwrk.max(3 * m + lwork_dorgbr_p);
            maxwrk = maxwrk.max(3 * m + lwork_dorgbr_q);
            maxwrk = maxwrk.max(bdspac);
            minwrk = (3 * m + n).max(bdspac);
        }
    }
    maxwrk = maxwrk.max(minwrk);
    Ok((mnthr, bdspac, wrkbl, maxwrk, minwrk))
}

#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn dgesvd_tol(
    m: usize,
    n: usize,
    a: &mut [f64],
    u: &mut [f64],
    vt: &mut [f64],
    lwork: usize,
    tolmul: Option<f64>,
) -> Result<Gesvd, LapackError> {
    let lda = m.max(1);
    let ldu = m.max(1);
    let ldvt = n.max(1);
    let minmn = m.min(n);
    // Workspace bookkeeping (dgesvd.f:303-636)
    let (mnthr, bdspac, wrkbl, maxwrk, minwrk) = dgesvd_workspace(m, n, lda)?;
    if lwork < minwrk {
        return Err(LapackError::IllegalArgument {
            routine: "DGESVD",
            info: -13,
        });
    }
    #[allow(clippy::cast_precision_loss)]
    let work1 = maxwrk as f64;
    // Quick return (dgesvd.f:646-648)
    if m == 0 || n == 0 {
        return Ok(Gesvd {
            s: Vec::new(),
            work1,
            info: 0,
            e: Vec::new(),
        });
    }
    // Machine constants and scaling (dgesvd.f:652-666)
    let eps = dlamch::PREC;
    let smlnum = f_div_mesa(f_sqrt_mesa(dlamch::SFMIN), eps);
    let bignum = f_div_mesa(1.0, smlnum);
    let anrm = dlange(b'M', m, n, a, lda)?;
    let mut iscl = false;
    if anrm > 0.0 && anrm < smlnum {
        iscl = true;
        dlascl_g(anrm, smlnum, m, n, a, lda)?;
    } else if anrm > bignum {
        iscl = true;
        dlascl_g(anrm, bignum, m, n, a, lda)?;
    }
    let mut s = vec![0.0_f64; minmn];
    let mut e = vec![0.0_f64; minmn];
    let mut tau = vec![0.0_f64; minmn];
    let mut tauq = vec![0.0_f64; minmn];
    let mut taup = vec![0.0_f64; minmn];
    let info;
    if m >= n {
        if m >= mnthr {
            if lwork >= n * n + (n + m).max(4 * n).max(bdspac) {
                // Path 9, sufficient workspace for a fast algorithm
                // (dgesvd.f:1813-1895)
                let ldwrku = if lwork >= wrkbl + lda * n { lda } else { n };
                let itau = 1 + ldwrku * n;
                let mut iwork = itau + n;
                let mut wu = vec![0.0_f64; ldwrku * n];
                // Compute A = Q*R, copying the result to U
                dgeqrf(m, n, a, lda, &mut tau, lwi(lwork, iwork))?;
                dlacpy(b'L', m, n, a, lda, u, ldu);
                // Generate Q in U
                dorgqr(m, m, n, u, ldu, &tau, lwi(lwork, iwork))?;
                // Copy R to WORK(IU), zeroing out below it
                dlacpy(b'U', n, n, a, lda, &mut wu, ldwrku);
                dlaset(
                    b'L',
                    n - 1,
                    n - 1,
                    0.0,
                    0.0,
                    tail_mut(&mut wu, 1),
                    ldwrku,
                );
                let ie = itau;
                let itauq = ie + n;
                let itaup = itauq + n;
                iwork = itaup + n;
                // Bidiagonalize R in WORK(IU), copying the result to VT
                dgebrd(
                    n,
                    n,
                    &mut wu,
                    ldwrku,
                    &mut s,
                    &mut e,
                    &mut tauq,
                    &mut taup,
                    lwi(lwork, iwork),
                )?;
                dlacpy(b'U', n, n, &wu, ldwrku, vt, ldvt);
                // Generate left bidiagonalizing vectors in WORK(IU)
                dorgbr(
                    b'Q',
                    n,
                    n,
                    n,
                    &mut wu,
                    ldwrku,
                    &tauq,
                    lwi(lwork, iwork),
                )?;
                // Generate right bidiagonalizing vectors in VT
                dorgbr(b'P', n, n, n, vt, ldvt, &taup, lwi(lwork, iwork))?;
                // SVD of R in WORK(IU) (dgesvd.f:1882-1884)
                info = dbdsqr_tol(
                    b'U', n, n, n, &mut s, &mut e, vt, ldvt, &mut wu, ldwrku,
                    tolmul,
                )?;
                // Multiply Q in U by left singular vectors of R in
                // WORK(IU), storing the result in A, copying to U
                dgemm(
                    b'N', b'N', m, n, n, 1.0, u, ldu, &wu, ldwrku, 0.0, a, lda,
                )?;
                dlacpy(b'F', m, n, a, lda, u, ldu);
            } else {
                // Path 9, insufficient workspace (dgesvd.f:1901-1957)
                let itau = 1;
                let mut iwork = itau + n;
                // Compute A = Q*R, copying the result to U; generate Q
                dgeqrf(m, n, a, lda, &mut tau, lwi(lwork, iwork))?;
                dlacpy(b'L', m, n, a, lda, u, ldu);
                dorgqr(m, m, n, u, ldu, &tau, lwi(lwork, iwork))?;
                // Copy R to VT, zeroing out below it
                dlacpy(b'U', n, n, a, lda, vt, ldvt);
                if n > 1 {
                    dlaset(
                        b'L',
                        n - 1,
                        n - 1,
                        0.0,
                        0.0,
                        &mut vt[ix(2, 1, ldvt)..],
                        ldvt,
                    );
                }
                let ie = itau;
                let itauq = ie + n;
                let itaup = itauq + n;
                iwork = itaup + n;
                // Bidiagonalize R in VT
                dgebrd(
                    n,
                    n,
                    vt,
                    ldvt,
                    &mut s,
                    &mut e,
                    &mut tauq,
                    &mut taup,
                    lwi(lwork, iwork),
                )?;
                // Multiply Q in U by left bidiagonalizing vectors in VT
                dormbr(
                    b'Q',
                    b'R',
                    b'N',
                    m,
                    n,
                    n,
                    vt,
                    ldvt,
                    &tauq,
                    u,
                    ldu,
                    lwi(lwork, iwork),
                )?;
                // Generate right bidiagonalizing vectors in VT
                dorgbr(b'P', n, n, n, vt, ldvt, &taup, lwi(lwork, iwork))?;
                // SVD of R in VT (dgesvd.f:1955-1957)
                info = dbdsqr_tol(
                    b'U', n, n, m, &mut s, &mut e, vt, ldvt, u, ldu, tolmul,
                )?;
            }
        } else {
            // Path 10, M at least N but not much larger
            // (dgesvd.f:1972-2042)
            let ie = 1;
            let itauq = ie + n;
            let itaup = itauq + n;
            let iwork = itaup + n;
            // Bidiagonalize A
            dgebrd(
                m,
                n,
                a,
                lda,
                &mut s,
                &mut e,
                &mut tauq,
                &mut taup,
                lwi(lwork, iwork),
            )?;
            // Left bidiagonalizing vectors in U (NCU = M)
            dlacpy(b'L', m, n, a, lda, u, ldu);
            dorgbr(b'Q', m, m, n, u, ldu, &tauq, lwi(lwork, iwork))?;
            // Right bidiagonalizing vectors in VT
            dlacpy(b'U', n, n, a, lda, vt, ldvt);
            dorgbr(b'P', n, n, n, vt, ldvt, &taup, lwi(lwork, iwork))?;
            // NRU = M, NCVT = N (dgesvd.f:2041-2042)
            info = dbdsqr_tol(
                b'U', n, n, m, &mut s, &mut e, vt, ldvt, u, ldu, tolmul,
            )?;
        }
    } else if n >= mnthr {
        if lwork >= m * m + (n + m).max(4 * m).max(bdspac) {
            // Path 9t, sufficient workspace for a fast algorithm
            // (dgesvd.f:3208-3289)
            let ldwrku = if lwork >= wrkbl + lda * m { lda } else { m };
            let itau = 1 + ldwrku * m;
            let mut iwork = itau + m;
            let mut wu = vec![0.0_f64; ldwrku * m];
            // Compute A = L*Q, copying the result to VT; generate Q
            dgelqf(m, n, a, lda, &mut tau, lwi(lwork, iwork))?;
            dlacpy(b'U', m, n, a, lda, vt, ldvt);
            dorglq(n, n, m, vt, ldvt, &tau, lwi(lwork, iwork))?;
            // Copy L to WORK(IU), zeroing out above it
            dlacpy(b'L', m, m, a, lda, &mut wu, ldwrku);
            dlaset(
                b'U',
                m - 1,
                m - 1,
                0.0,
                0.0,
                tail_mut(&mut wu, ldwrku),
                ldwrku,
            );
            let ie = itau;
            let itauq = ie + m;
            let itaup = itauq + m;
            iwork = itaup + m;
            // Bidiagonalize L in WORK(IU), copying the result to U
            dgebrd(
                m,
                m,
                &mut wu,
                ldwrku,
                &mut s,
                &mut e,
                &mut tauq,
                &mut taup,
                lwi(lwork, iwork),
            )?;
            dlacpy(b'L', m, m, &wu, ldwrku, u, ldu);
            // Right bidiagonalizing vectors in WORK(IU), left in U
            dorgbr(b'P', m, m, m, &mut wu, ldwrku, &taup, lwi(lwork, iwork))?;
            dorgbr(b'Q', m, m, m, u, ldu, &tauq, lwi(lwork, iwork))?;
            // SVD of L in WORK(IU) (dgesvd.f:3276-3278)
            info = dbdsqr_tol(
                b'U', m, m, m, &mut s, &mut e, &mut wu, ldwrku, u, ldu, tolmul,
            )?;
            // Multiply right singular vectors of L in WORK(IU) by Q in VT,
            // storing the result in A, copying to VT
            dgemm(
                b'N', b'N', m, n, m, 1.0, &wu, ldwrku, vt, ldvt, 0.0, a, lda,
            )?;
            dlacpy(b'F', m, n, a, lda, vt, ldvt);
        } else {
            // Path 9t, insufficient workspace (dgesvd.f:3295-3350)
            let itau = 1;
            let mut iwork = itau + m;
            // Compute A = L*Q, copying the result to VT; generate Q
            dgelqf(m, n, a, lda, &mut tau, lwi(lwork, iwork))?;
            dlacpy(b'U', m, n, a, lda, vt, ldvt);
            dorglq(n, n, m, vt, ldvt, &tau, lwi(lwork, iwork))?;
            // Copy L to U, zeroing out above it
            dlacpy(b'L', m, m, a, lda, u, ldu);
            dlaset(
                b'U',
                m - 1,
                m - 1,
                0.0,
                0.0,
                tail_mut(u, ix(1, 2, ldu)),
                ldu,
            );
            let ie = itau;
            let itauq = ie + m;
            let itaup = itauq + m;
            iwork = itaup + m;
            // Bidiagonalize L in U
            dgebrd(
                m,
                m,
                u,
                ldu,
                &mut s,
                &mut e,
                &mut tauq,
                &mut taup,
                lwi(lwork, iwork),
            )?;
            // Multiply right bidiagonalizing vectors in U by Q in VT
            dormbr(
                b'P',
                b'L',
                b'T',
                m,
                n,
                m,
                u,
                ldu,
                &taup,
                vt,
                ldvt,
                lwi(lwork, iwork),
            )?;
            // Generate left bidiagonalizing vectors in U
            dorgbr(b'Q', m, m, m, u, ldu, &tauq, lwi(lwork, iwork))?;
            // SVD (dgesvd.f:3348-3350)
            info = dbdsqr_tol(
                b'U', m, n, m, &mut s, &mut e, vt, ldvt, u, ldu, tolmul,
            )?;
        }
    } else {
        // Path 10t, N greater than M but not much larger
        // (dgesvd.f:3365-3435)
        let ie = 1;
        let itauq = ie + m;
        let itaup = itauq + m;
        let iwork = itaup + m;
        // Bidiagonalize A
        dgebrd(
            m,
            n,
            a,
            lda,
            &mut s,
            &mut e,
            &mut tauq,
            &mut taup,
            lwi(lwork, iwork),
        )?;
        // Left bidiagonalizing vectors in U
        dlacpy(b'L', m, m, a, lda, u, ldu);
        dorgbr(b'Q', m, m, n, u, ldu, &tauq, lwi(lwork, iwork))?;
        // Right bidiagonalizing vectors in VT (NRVT = N)
        dlacpy(b'U', m, n, a, lda, vt, ldvt);
        dorgbr(b'P', n, n, m, vt, ldvt, &taup, lwi(lwork, iwork))?;
        // NRU = M, NCVT = N (dgesvd.f:3434-3435)
        info = dbdsqr_tol(
            b'L', m, n, m, &mut s, &mut e, vt, ldvt, u, ldu, tolmul,
        )?;
    }
    // If DBDSQR failed to converge, WORK(2:MINMN) holds the unconverged
    // superdiagonal E(1:MINMN-1) after the shuffle (dgesvd.f:3463-3474)
    let mut ework = if info != 0 {
        e[..minmn - 1].to_vec()
    } else {
        Vec::new()
    };
    // Undo scaling if necessary (dgesvd.f:3478-3491)
    if iscl {
        if anrm > bignum {
            dlascl_g(bignum, anrm, minmn, 1, &mut s, minmn)?;
        }
        if info != 0 && anrm > bignum {
            dlascl_g(bignum, anrm, minmn - 1, 1, &mut ework, minmn)?;
        }
        if anrm < smlnum {
            dlascl_g(smlnum, anrm, minmn, 1, &mut s, minmn)?;
        }
        if info != 0 && anrm < smlnum {
            dlascl_g(smlnum, anrm, minmn - 1, 1, &mut ework, minmn)?;
        }
    }
    Ok(Gesvd {
        s,
        work1,
        info,
        e: ework,
    })
}
