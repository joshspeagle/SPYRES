// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 complex QR/LQ factorisations and block
//! reflectors that the blocked paths of `ZGESVD`, `ZGEBRD`, `ZUNGQR` and
//! `ZUNGLQ` reach: `SRC/zgeqr2.f`, `zgeqrf.f`, `zgelq2.f`, `zgelqf.f`,
//! `zlarft.f`, `zlarfb.f`, `zunm2r.f`, `zunml2.f`, `zunmqr.f`, `zunmlq.f`,
//! `zunmbr.f`, plus the BLAS `BLAS/SRC/zgemm.f` (all transposes),
//! `ztrmm.f` (`SIDE = 'R'`, the only side `ZLARFB` uses) and `ztrmv.f`
//! (no transpose, unit stride, as `ZLARFT` calls it), double precision, as
//! the MESA SDK `26.6.1` builds them (`gfortran -O2 -fPIC`).
//!
//! Where upstream passes two overlapping views of one array (a panel and
//! the trailing matrix of `A`, `T` and its column), the read-only view is
//! copied first; LAPACK guarantees the regions that are read and written do
//! not overlap, so the values are those upstream reads.

use super::zaux::{zlacgv, zlarf, zlarfg};
use super::zblas::{zcopy, zgemm, zgemv, ztrmm_right, ztrmv};
use super::{ix, lsame, LapackError};
use crate::fcomplex::Cplx;

const ZERO: Cplx = Cplx::new(0.0, 0.0);
const ONE: Cplx = Cplx::new(1.0, 0.0);

/// `ILAENV(1, name, ...)` for `ZGEQRF`, `ZGELQF`, `ZUNMQR`, `ZUNMLQ`
/// (`SRC/ilaenv.f:400-428`).
pub(crate) const NB32: usize = 32;
/// `ILAENV(3, name, ...)` crossover for `ZGEQRF`, `ZGELQF`
/// (`SRC/ilaenv.f:614-660`).
pub(crate) const NX128: usize = 128;
/// `ILAENV(2, name, ...)` (`SRC/ilaenv.f:523-603`).
pub(crate) const NBMIN2: usize = 2;

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// Copy of the `rows x cols` sub-matrix at `buf[off..]` (leading dimension
/// `ld`, the same layout), for a read-only view of an array that is also
/// written in the same call.
pub(crate) fn sub(
    buf: &[Cplx],
    off: usize,
    rows: usize,
    cols: usize,
    ld: usize,
) -> Vec<Cplx> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    buf[off..off + ld * (cols - 1) + rows].to_vec()
}

/// `&s[off..]`, empty when `off` is past the end (a zero-size view upstream
/// never reads).
pub(crate) fn tail(s: &[Cplx], off: usize) -> &[Cplx] {
    &s[off.min(s.len())..]
}

/// Copy of the `n`-vector with stride `inc` at `buf[off..]`.
pub(crate) fn vsub(
    buf: &[Cplx],
    off: usize,
    n: usize,
    inc: usize,
) -> Vec<Cplx> {
    if n == 0 {
        return Vec::new();
    }
    buf[off..=off + (n - 1) * inc].to_vec()
}

/// `ZLARFT` (`SRC/zlarft.f`): the `k x k` triangular factor `T` of the
/// block reflector `H = I - V*T*V**H` from `k` reflectors of order `n`,
/// stored columnwise (`storev = 'C'`) or rowwise (`'R'`) in `V`, forward
/// (`direct = 'F'`, `T` upper) or backward (`'B'`, `T` lower).
///
/// # Errors
///
/// Propagates `ZGEMV`/`ZGEMM` errors.
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
pub fn zlarft(
    direct: u8,
    storev: u8,
    n: usize,
    k: usize,
    v: &[Cplx],
    ldv: usize,
    tau: &[Cplx],
    t: &mut [Cplx],
    ldt: usize,
) -> Result<(), LapackError> {
    if n == 0 {
        return Ok(());
    }
    let colw = lsame(storev, b'C');
    if lsame(direct, b'F') {
        // zlarft.f:200-258
        let mut prevlastv = n;
        for i in 1..=k {
            prevlastv = prevlastv.max(i);
            if tau[i - 1].is_zero() {
                // H(i) = I
                for j in 1..=i {
                    t[ix(j, i, ldt)] = ZERO;
                }
            } else {
                // General case
                let mut lastv = n;
                if colw {
                    // Skip any trailing zeros
                    while lastv > i && v[ix(lastv, i, ldv)].is_zero() {
                        lastv -= 1;
                    }
                    for j in 1..i {
                        t[ix(j, i, ldt)] =
                            -tau[i - 1] * v[ix(i, j, ldv)].conj();
                    }
                    let j = lastv.min(prevlastv);
                    // T(1:i-1,i) := - tau(i) * V(i:j,1:i-1)**H * V(i:j,i)
                    zgemv(
                        b'C',
                        j - i,
                        i - 1,
                        -tau[i - 1],
                        tail(v, ix(i + 1, 1, ldv)),
                        ldv,
                        tail(v, ix(i + 1, i, ldv)),
                        1,
                        ONE,
                        &mut t[ix(1, i, ldt)..],
                        1,
                    )?;
                } else {
                    // Skip any trailing zeros
                    while lastv > i && v[ix(i, lastv, ldv)].is_zero() {
                        lastv -= 1;
                    }
                    for j in 1..i {
                        t[ix(j, i, ldt)] = -tau[i - 1] * v[ix(j, i, ldv)];
                    }
                    let j = lastv.min(prevlastv);
                    // T(1:i-1,i) := - tau(i) * V(1:i-1,i:j) * V(i,i:j)**H
                    zgemm(
                        b'N',
                        b'C',
                        i - 1,
                        1,
                        j - i,
                        -tau[i - 1],
                        tail(v, ix(1, i + 1, ldv)),
                        ldv,
                        tail(v, ix(i, i + 1, ldv)),
                        ldv,
                        ONE,
                        &mut t[ix(1, i, ldt)..],
                        ldt,
                    )?;
                }
                // T(1:i-1,i) := T(1:i-1,1:i-1) * T(1:i-1,i)
                {
                    let (tlo, thi) = t.split_at_mut(ix(1, i, ldt));
                    ztrmv(b'U', b'N', b'N', i - 1, tlo, ldt, thi)?;
                }
                t[ix(i, i, ldt)] = tau[i - 1];
                if i > 1 {
                    prevlastv = prevlastv.max(lastv);
                } else {
                    prevlastv = lastv;
                }
            }
        }
    } else {
        // zlarft.f:259-319
        let mut prevlastv = 1;
        for i in (1..=k).rev() {
            if tau[i - 1].is_zero() {
                // H(i) = I
                for j in i..=k {
                    t[ix(j, i, ldt)] = ZERO;
                }
            } else {
                // General case
                if i < k {
                    let mut lastv = 1;
                    let j;
                    if colw {
                        // Skip any leading zeros
                        while lastv < i && v[ix(lastv, i, ldv)].is_zero() {
                            lastv += 1;
                        }
                        for jj in i + 1..=k {
                            t[ix(jj, i, ldt)] =
                                -tau[i - 1] * v[ix(n - k + i, jj, ldv)].conj();
                        }
                        j = lastv.max(prevlastv);
                        // T(i+1:k,i) = -tau(i) * V(j:n-k+i,i+1:k)**H *
                        // V(j:n-k+i,i)
                        zgemv(
                            b'C',
                            n - k + i - j,
                            k - i,
                            -tau[i - 1],
                            tail(v, ix(j, i + 1, ldv)),
                            ldv,
                            tail(v, ix(j, i, ldv)),
                            1,
                            ONE,
                            &mut t[ix(i + 1, i, ldt)..],
                            1,
                        )?;
                    } else {
                        // Skip any leading zeros
                        while lastv < i && v[ix(i, lastv, ldv)].is_zero() {
                            lastv += 1;
                        }
                        for jj in i + 1..=k {
                            t[ix(jj, i, ldt)] =
                                -tau[i - 1] * v[ix(jj, n - k + i, ldv)];
                        }
                        j = lastv.max(prevlastv);
                        // T(i+1:k,i) = -tau(i) * V(i+1:k,j:n-k+i) *
                        // V(i,j:n-k+i)**H
                        zgemm(
                            b'N',
                            b'C',
                            k - i,
                            1,
                            n - k + i - j,
                            -tau[i - 1],
                            tail(v, ix(i + 1, j, ldv)),
                            ldv,
                            tail(v, ix(i, j, ldv)),
                            ldv,
                            ONE,
                            &mut t[ix(i + 1, i, ldt)..],
                            ldt,
                        )?;
                    }
                    // T(i+1:k,i) := T(i+1:k,i+1:k) * T(i+1:k,i)
                    {
                        let (tlo, thi) = t.split_at_mut(ix(1, i + 1, ldt));
                        ztrmv(
                            b'L',
                            b'N',
                            b'N',
                            k - i,
                            &thi[ix(i + 1, 1, ldt)..],
                            ldt,
                            &mut tlo[ix(i + 1, i, ldt)..],
                        )?;
                    }
                    if i > 1 {
                        prevlastv = prevlastv.min(lastv);
                    } else {
                        prevlastv = lastv;
                    }
                }
                t[ix(i, i, ldt)] = tau[i - 1];
            }
        }
    }
    Ok(())
}

/// `ZLARFB` (`SRC/zlarfb.f`): apply the block reflector `H` or `H**H`
/// (`trans = 'N'` or `'C'`) from the left (`side = 'L'`) or right to the
/// `m x n` `C`. `V` (read only) and `T` (`k x k`) are as [`zlarft`] forms
/// them; `work` (`ldwork x k`) is scratch.
///
/// # Errors
///
/// Propagates `ZGEMM` errors.
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub fn zlarfb(
    side: u8,
    trans: u8,
    direct: u8,
    storev: u8,
    m: usize,
    n: usize,
    k: usize,
    v: &[Cplx],
    ldv: usize,
    t: &[Cplx],
    ldt: usize,
    c: &mut [Cplx],
    ldc: usize,
    work: &mut [Cplx],
    ldwork: usize,
) -> Result<(), LapackError> {
    // zlarfb.f:235-242
    if m == 0 || n == 0 {
        return Ok(());
    }
    let transt = if lsame(trans, b'N') { b'C' } else { b'N' };
    let left = lsame(side, b'L');
    let right = lsame(side, b'R');
    let fwd = lsame(direct, b'F');
    // -ONE = (-1, -0)
    let neg_one = -ONE;
    let w = |i: usize, j: usize| ix(i, j, ldwork);
    if lsame(storev, b'C') {
        if fwd {
            // V = (V1; V2), V1 unit lower triangular (zlarfb.f:246-361)
            if left {
                // W := C**H * V = (C1**H * V1 + C2**H * V2) (stored in WORK)
                for j in 1..=k {
                    zcopy(n, &c[ix(j, 1, ldc)..], ldc, &mut work[w(1, j)..], 1);
                    zlacgv(n, &mut work[w(1, j)..], 1);
                }
                ztrmm_right(b'L', b'N', b'U', n, k, ONE, v, ldv, work, ldwork)?;
                if m > k {
                    zgemm(
                        b'C',
                        b'N',
                        n,
                        k,
                        m - k,
                        ONE,
                        &c[ix(k + 1, 1, ldc)..],
                        ldc,
                        &v[ix(k + 1, 1, ldv)..],
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'U', transt, b'N', n, k, ONE, t, ldt, work, ldwork,
                )?;
                // C := C - V * W**H
                if m > k {
                    zgemm(
                        b'N',
                        b'C',
                        m - k,
                        n,
                        k,
                        neg_one,
                        &v[ix(k + 1, 1, ldv)..],
                        ldv,
                        work,
                        ldwork,
                        ONE,
                        &mut c[ix(k + 1, 1, ldc)..],
                        ldc,
                    )?;
                }
                ztrmm_right(b'L', b'C', b'U', n, k, ONE, v, ldv, work, ldwork)?;
                for j in 1..=k {
                    for i in 1..=n {
                        let p = ix(j, i, ldc);
                        c[p] = c[p] - work[w(i, j)].conj();
                    }
                }
            } else if right {
                // W := C * V = (C1*V1 + C2*V2) (stored in WORK)
                for j in 1..=k {
                    zcopy(m, &c[ix(1, j, ldc)..], 1, &mut work[w(1, j)..], 1);
                }
                ztrmm_right(b'L', b'N', b'U', m, k, ONE, v, ldv, work, ldwork)?;
                if n > k {
                    zgemm(
                        b'N',
                        b'N',
                        m,
                        k,
                        n - k,
                        ONE,
                        &c[ix(1, k + 1, ldc)..],
                        ldc,
                        &v[ix(k + 1, 1, ldv)..],
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'U', trans, b'N', m, k, ONE, t, ldt, work, ldwork,
                )?;
                // C := C - W * V**H
                if n > k {
                    zgemm(
                        b'N',
                        b'C',
                        m,
                        n - k,
                        k,
                        neg_one,
                        work,
                        ldwork,
                        &v[ix(k + 1, 1, ldv)..],
                        ldv,
                        ONE,
                        &mut c[ix(1, k + 1, ldc)..],
                        ldc,
                    )?;
                }
                ztrmm_right(b'L', b'C', b'U', m, k, ONE, v, ldv, work, ldwork)?;
                for j in 1..=k {
                    for i in 1..=m {
                        let p = ix(i, j, ldc);
                        c[p] = c[p] - work[w(i, j)];
                    }
                }
            }
        } else {
            // V = (V1; V2), V2 unit upper triangular (zlarfb.f:363-481)
            if left {
                for j in 1..=k {
                    zcopy(
                        n,
                        &c[ix(m - k + j, 1, ldc)..],
                        ldc,
                        &mut work[w(1, j)..],
                        1,
                    );
                    zlacgv(n, &mut work[w(1, j)..], 1);
                }
                ztrmm_right(
                    b'U',
                    b'N',
                    b'U',
                    n,
                    k,
                    ONE,
                    &v[ix(m - k + 1, 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                if m > k {
                    zgemm(
                        b'C',
                        b'N',
                        n,
                        k,
                        m - k,
                        ONE,
                        c,
                        ldc,
                        v,
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'L', transt, b'N', n, k, ONE, t, ldt, work, ldwork,
                )?;
                if m > k {
                    zgemm(
                        b'N',
                        b'C',
                        m - k,
                        n,
                        k,
                        neg_one,
                        v,
                        ldv,
                        work,
                        ldwork,
                        ONE,
                        c,
                        ldc,
                    )?;
                }
                ztrmm_right(
                    b'U',
                    b'C',
                    b'U',
                    n,
                    k,
                    ONE,
                    &v[ix(m - k + 1, 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                for j in 1..=k {
                    for i in 1..=n {
                        let p = ix(m - k + j, i, ldc);
                        c[p] = c[p] - work[w(i, j)].conj();
                    }
                }
            } else if right {
                for j in 1..=k {
                    zcopy(
                        m,
                        &c[ix(1, n - k + j, ldc)..],
                        1,
                        &mut work[w(1, j)..],
                        1,
                    );
                }
                ztrmm_right(
                    b'U',
                    b'N',
                    b'U',
                    m,
                    k,
                    ONE,
                    &v[ix(n - k + 1, 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                if n > k {
                    zgemm(
                        b'N',
                        b'N',
                        m,
                        k,
                        n - k,
                        ONE,
                        c,
                        ldc,
                        v,
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'L', trans, b'N', m, k, ONE, t, ldt, work, ldwork,
                )?;
                if n > k {
                    zgemm(
                        b'N',
                        b'C',
                        m,
                        n - k,
                        k,
                        neg_one,
                        work,
                        ldwork,
                        v,
                        ldv,
                        ONE,
                        c,
                        ldc,
                    )?;
                }
                ztrmm_right(
                    b'U',
                    b'C',
                    b'U',
                    m,
                    k,
                    ONE,
                    &v[ix(n - k + 1, 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                for j in 1..=k {
                    for i in 1..=m {
                        let p = ix(i, n - k + j, ldc);
                        c[p] = c[p] - work[w(i, j)];
                    }
                }
            }
        }
    } else if lsame(storev, b'R') {
        if fwd {
            // V = (V1 V2), V1 unit upper triangular (zlarfb.f:485-602)
            if left {
                for j in 1..=k {
                    zcopy(n, &c[ix(j, 1, ldc)..], ldc, &mut work[w(1, j)..], 1);
                    zlacgv(n, &mut work[w(1, j)..], 1);
                }
                ztrmm_right(b'U', b'C', b'U', n, k, ONE, v, ldv, work, ldwork)?;
                if m > k {
                    zgemm(
                        b'C',
                        b'C',
                        n,
                        k,
                        m - k,
                        ONE,
                        &c[ix(k + 1, 1, ldc)..],
                        ldc,
                        &v[ix(1, k + 1, ldv)..],
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'U', transt, b'N', n, k, ONE, t, ldt, work, ldwork,
                )?;
                if m > k {
                    zgemm(
                        b'C',
                        b'C',
                        m - k,
                        n,
                        k,
                        neg_one,
                        &v[ix(1, k + 1, ldv)..],
                        ldv,
                        work,
                        ldwork,
                        ONE,
                        &mut c[ix(k + 1, 1, ldc)..],
                        ldc,
                    )?;
                }
                ztrmm_right(b'U', b'N', b'U', n, k, ONE, v, ldv, work, ldwork)?;
                for j in 1..=k {
                    for i in 1..=n {
                        let p = ix(j, i, ldc);
                        c[p] = c[p] - work[w(i, j)].conj();
                    }
                }
            } else if right {
                for j in 1..=k {
                    zcopy(m, &c[ix(1, j, ldc)..], 1, &mut work[w(1, j)..], 1);
                }
                ztrmm_right(b'U', b'C', b'U', m, k, ONE, v, ldv, work, ldwork)?;
                if n > k {
                    zgemm(
                        b'N',
                        b'C',
                        m,
                        k,
                        n - k,
                        ONE,
                        &c[ix(1, k + 1, ldc)..],
                        ldc,
                        &v[ix(1, k + 1, ldv)..],
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'U', trans, b'N', m, k, ONE, t, ldt, work, ldwork,
                )?;
                if n > k {
                    zgemm(
                        b'N',
                        b'N',
                        m,
                        n - k,
                        k,
                        neg_one,
                        work,
                        ldwork,
                        &v[ix(1, k + 1, ldv)..],
                        ldv,
                        ONE,
                        &mut c[ix(1, k + 1, ldc)..],
                        ldc,
                    )?;
                }
                ztrmm_right(b'U', b'N', b'U', m, k, ONE, v, ldv, work, ldwork)?;
                for j in 1..=k {
                    for i in 1..=m {
                        let p = ix(i, j, ldc);
                        c[p] = c[p] - work[w(i, j)];
                    }
                }
            }
        } else {
            // V = (V1 V2), V2 unit lower triangular (zlarfb.f:604-726)
            if left {
                for j in 1..=k {
                    zcopy(
                        n,
                        &c[ix(m - k + j, 1, ldc)..],
                        ldc,
                        &mut work[w(1, j)..],
                        1,
                    );
                    zlacgv(n, &mut work[w(1, j)..], 1);
                }
                ztrmm_right(
                    b'L',
                    b'C',
                    b'U',
                    n,
                    k,
                    ONE,
                    &v[ix(1, m - k + 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                if m > k {
                    zgemm(
                        b'C',
                        b'C',
                        n,
                        k,
                        m - k,
                        ONE,
                        c,
                        ldc,
                        v,
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'L', transt, b'N', n, k, ONE, t, ldt, work, ldwork,
                )?;
                if m > k {
                    zgemm(
                        b'C',
                        b'C',
                        m - k,
                        n,
                        k,
                        neg_one,
                        v,
                        ldv,
                        work,
                        ldwork,
                        ONE,
                        c,
                        ldc,
                    )?;
                }
                ztrmm_right(
                    b'L',
                    b'N',
                    b'U',
                    n,
                    k,
                    ONE,
                    &v[ix(1, m - k + 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                for j in 1..=k {
                    for i in 1..=n {
                        let p = ix(m - k + j, i, ldc);
                        c[p] = c[p] - work[w(i, j)].conj();
                    }
                }
            } else if right {
                for j in 1..=k {
                    zcopy(
                        m,
                        &c[ix(1, n - k + j, ldc)..],
                        1,
                        &mut work[w(1, j)..],
                        1,
                    );
                }
                ztrmm_right(
                    b'L',
                    b'C',
                    b'U',
                    m,
                    k,
                    ONE,
                    &v[ix(1, n - k + 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                if n > k {
                    zgemm(
                        b'N',
                        b'C',
                        m,
                        k,
                        n - k,
                        ONE,
                        c,
                        ldc,
                        v,
                        ldv,
                        ONE,
                        work,
                        ldwork,
                    )?;
                }
                ztrmm_right(
                    b'L', trans, b'N', m, k, ONE, t, ldt, work, ldwork,
                )?;
                if n > k {
                    zgemm(
                        b'N',
                        b'N',
                        m,
                        n - k,
                        k,
                        neg_one,
                        work,
                        ldwork,
                        v,
                        ldv,
                        ONE,
                        c,
                        ldc,
                    )?;
                }
                ztrmm_right(
                    b'L',
                    b'N',
                    b'U',
                    m,
                    k,
                    ONE,
                    &v[ix(1, n - k + 1, ldv)..],
                    ldv,
                    work,
                    ldwork,
                )?;
                for j in 1..=k {
                    for i in 1..=m {
                        let p = ix(i, n - k + j, ldc);
                        c[p] = c[p] - work[w(i, j)];
                    }
                }
            }
        }
    }
    Ok(())
}

/// `ZGEQR2` (`SRC/zgeqr2.f`): unblocked QR factorisation of the `m x n`
/// `A` (`R` on and above the diagonal, the reflectors below). `work` needs
/// `n` entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `lda < max(1, m)`; propagates
/// `ZLARF` errors.
pub fn zgeqr2(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &mut [Cplx],
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    if lda < m.max(1) {
        return Err(bad("ZGEQR2", -4));
    }
    let k = m.min(n);
    for i in 1..=k {
        // Generate H(i) to annihilate A(i+1:m,i) (zgeqr2.f:181-182)
        let mut alpha = a[ix(i, i, lda)];
        let xs = ix(m.min(i + 1), i, lda);
        tau[i - 1] = zlarfg(m - i + 1, &mut alpha, &mut a[xs..], 1);
        a[ix(i, i, lda)] = alpha;
        if i < n {
            // Apply H(i)**H to A(i:m,i+1:n) from the left (zgeqr2.f:187-191)
            let alpha = a[ix(i, i, lda)];
            a[ix(i, i, lda)] = ONE;
            let v = vsub(a, ix(i, i, lda), m - i + 1, 1);
            zlarf(
                b'L',
                m - i + 1,
                n - i,
                &v,
                1,
                tau[i - 1].conj(),
                &mut a[ix(i, i + 1, lda)..],
                lda,
                work,
            )?;
            a[ix(i, i, lda)] = alpha;
        }
    }
    Ok(())
}

/// `ZGELQ2` (`SRC/zgelq2.f`): unblocked LQ factorisation of the `m x n`
/// `A`. `work` needs `m` entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for `lda < max(1, m)`; propagates
/// `ZLARF` errors.
pub fn zgelq2(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &mut [Cplx],
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    if lda < m.max(1) {
        return Err(bad("ZGELQ2", -4));
    }
    let k = m.min(n);
    for i in 1..=k {
        // Generate G(i) to annihilate A(i,i+1:n) (zgelq2.f:180-183)
        zlacgv(n - i + 1, &mut a[ix(i, i, lda)..], lda);
        let mut alpha = a[ix(i, i, lda)];
        let xs = ix(i, n.min(i + 1), lda);
        tau[i - 1] = zlarfg(n - i + 1, &mut alpha, &mut a[xs..], lda);
        if i < m {
            // Apply G(i) to A(i+1:m,i:n) from the right (zgelq2.f:188-190)
            a[ix(i, i, lda)] = ONE;
            let v = vsub(a, ix(i, i, lda), n - i + 1, lda);
            zlarf(
                b'R',
                m - i,
                n - i + 1,
                &v,
                lda,
                tau[i - 1],
                &mut a[ix(i + 1, i, lda)..],
                lda,
                work,
            )?;
        }
        a[ix(i, i, lda)] = alpha;
        zlacgv(n - i + 1, &mut a[ix(i, i, lda)..], lda);
    }
    Ok(())
}

/// `ZGELQF(m, n, ..., LWORK = -1)` (`SRC/zgelqf.f:177-179`): `M*NB`.
#[must_use]
pub fn zgelqf_lwkopt(m: usize) -> usize {
    m * NB32
}

/// `ZGEQRF` (`SRC/zgeqrf.f`): QR factorisation of the `m x n` `A`, blocked
/// (`NB = 32`, [`zlarft`]/[`zlarfb`]) when `min(m, n) > NX = 128` and the
/// workspace `lwork` allows, otherwise [`zgeqr2`]. `lwork` is the size the
/// caller declares; it sets the block size as upstream.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
pub fn zgeqrf(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &mut [Cplx],
    lwork: usize,
) -> Result<(), LapackError> {
    let k = m.min(n);
    let mut nb = NB32;
    // zgeqrf.f:183-192
    if lda < m.max(1) {
        return Err(bad("ZGEQRF", -4));
    } else if lwork == 0 || (m > 0 && lwork < n.max(1)) {
        return Err(bad("ZGEQRF", -7));
    }
    if k == 0 {
        return Ok(());
    }
    // zgeqrf.f:213-237
    let mut nbmin = NBMIN2;
    let mut nx = 0;
    let ldwork = n;
    if nb > 1 && nb < k {
        nx = NX128;
        if nx < k {
            let iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = NBMIN2;
            }
        }
    }
    let mut work = vec![ZERO; n.max(1)];
    let mut i = 1;
    if nb >= nbmin && nb < k && nx < k {
        // Use blocked code initially (zgeqrf.f:243-266)
        let mut t = vec![ZERO; nb * nb];
        let mut w = vec![ZERO; ldwork * nb];
        while i <= k - nx {
            let ib = (k - i + 1).min(nb);
            // Compute the QR factorization of the current block
            // A(i:m,i:i+ib-1)
            zgeqr2(
                m - i + 1,
                ib,
                &mut a[ix(i, i, lda)..],
                lda,
                &mut tau[i - 1..],
                &mut work,
            )?;
            if i + ib <= n {
                // Form the triangular factor of the block reflector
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
                // Apply H**H to A(i:m,i+ib:n) from the left
                zlarfb(
                    b'L',
                    b'C',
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
            i += nb;
        }
    }
    // Use unblocked code to factor the last or only block (zgeqrf.f:273-275)
    if i <= k {
        zgeqr2(
            m - i + 1,
            n - i + 1,
            &mut a[ix(i, i, lda)..],
            lda,
            &mut tau[i - 1..],
            &mut work,
        )?;
    }
    Ok(())
}

/// `ZGELQF` (`SRC/zgelqf.f`): LQ factorisation of the `m x n` `A`, blocked
/// as [`zgeqrf`].
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
pub fn zgelqf(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &mut [Cplx],
    lwork: usize,
) -> Result<(), LapackError> {
    let mut nb = NB32;
    // zgelqf.f:181-189
    if lda < m.max(1) {
        return Err(bad("ZGELQF", -4));
    } else if lwork < m.max(1) {
        return Err(bad("ZGELQF", -7));
    }
    let k = m.min(n);
    if k == 0 {
        return Ok(());
    }
    // zgelqf.f:205-229
    let mut nbmin = NBMIN2;
    let mut nx = 0;
    let ldwork = m;
    if nb > 1 && nb < k {
        nx = NX128;
        if nx < k {
            let iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = NBMIN2;
            }
        }
    }
    let mut work = vec![ZERO; m.max(1)];
    let mut i = 1;
    if nb >= nbmin && nb < k && nx < k {
        // Use blocked code initially (zgelqf.f:235-258)
        let mut t = vec![ZERO; nb * nb];
        let mut w = vec![ZERO; ldwork * nb];
        while i <= k - nx {
            let ib = (k - i + 1).min(nb);
            zgelq2(
                ib,
                n - i + 1,
                &mut a[ix(i, i, lda)..],
                lda,
                &mut tau[i - 1..],
                &mut work,
            )?;
            if i + ib <= m {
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
                // Apply H to A(i+ib:m,i:n) from the right
                zlarfb(
                    b'R',
                    b'N',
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
            i += nb;
        }
    }
    // zgelqf.f:265-267
    if i <= k {
        zgelq2(
            m - i + 1,
            n - i + 1,
            &mut a[ix(i, i, lda)..],
            lda,
            &mut tau[i - 1..],
            &mut work,
        )?;
    }
    Ok(())
}

/// `ZUNM2R` (`SRC/zunm2r.f`): overwrite the `m x n` `C` with `Q*C`,
/// `Q**H*C`, `C*Q` or `C*Q**H`, `Q` the product of `k` reflectors from
/// `ZGEQRF` in `A` (`A` is restored on exit). `work` needs `n` (left) or
/// `m` (right) entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::too_many_arguments)]
pub fn zunm2r(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    c: &mut [Cplx],
    ldc: usize,
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let nq = if left { m } else { n };
    // zunm2r.f:208-226
    if !left && !lsame(side, b'R') {
        return Err(bad("ZUNM2R", -1));
    } else if !notran && !lsame(trans, b'C') {
        return Err(bad("ZUNM2R", -2));
    } else if k > nq {
        return Err(bad("ZUNM2R", -5));
    } else if lda < nq.max(1) {
        return Err(bad("ZUNM2R", -7));
    } else if ldc < m.max(1) {
        return Err(bad("ZUNM2R", -10));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    // zunm2r.f:233-278
    let forward = (left && !notran) || (!left && notran);
    let order: Vec<usize> = if forward {
        (1..=k).collect()
    } else {
        (1..=k).rev().collect()
    };
    let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1, 1);
    for i in order {
        if left {
            // H(i) or H(i)**H is applied to C(i:m,1:n)
            mi = m - i + 1;
            ic = i;
        } else {
            // H(i) or H(i)**H is applied to C(1:m,i:n)
            ni = n - i + 1;
            jc = i;
        }
        let taui = if notran {
            tau[i - 1]
        } else {
            tau[i - 1].conj()
        };
        let aii = a[ix(i, i, lda)];
        a[ix(i, i, lda)] = ONE;
        let v = vsub(a, ix(i, i, lda), nq - i + 1, 1);
        zlarf(
            side,
            mi,
            ni,
            &v,
            1,
            taui,
            &mut c[ix(ic, jc, ldc)..],
            ldc,
            work,
        )?;
        a[ix(i, i, lda)] = aii;
    }
    Ok(())
}

/// `ZUNML2` (`SRC/zunml2.f`): as [`zunm2r`] for `Q` the product of `k`
/// reflectors from `ZGELQF` (rows of `A`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::too_many_arguments)]
pub fn zunml2(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    c: &mut [Cplx],
    ldc: usize,
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let nq = if left { m } else { n };
    // zunml2.f:208-226
    if !left && !lsame(side, b'R') {
        return Err(bad("ZUNML2", -1));
    } else if !notran && !lsame(trans, b'C') {
        return Err(bad("ZUNML2", -2));
    } else if k > nq {
        return Err(bad("ZUNML2", -5));
    } else if lda < k.max(1) {
        return Err(bad("ZUNML2", -7));
    } else if ldc < m.max(1) {
        return Err(bad("ZUNML2", -10));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    // zunml2.f:233-282
    let forward = (left && notran) || (!left && !notran);
    let order: Vec<usize> = if forward {
        (1..=k).collect()
    } else {
        (1..=k).rev().collect()
    };
    let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1, 1);
    for i in order {
        if left {
            mi = m - i + 1;
            ic = i;
        } else {
            ni = n - i + 1;
            jc = i;
        }
        let taui = if notran {
            tau[i - 1].conj()
        } else {
            tau[i - 1]
        };
        if i < nq {
            zlacgv(nq - i, &mut a[ix(i, i + 1, lda)..], lda);
        }
        let aii = a[ix(i, i, lda)];
        a[ix(i, i, lda)] = ONE;
        let v = vsub(a, ix(i, i, lda), nq - i + 1, lda);
        zlarf(
            side,
            mi,
            ni,
            &v,
            lda,
            taui,
            &mut c[ix(ic, jc, ldc)..],
            ldc,
            work,
        )?;
        a[ix(i, i, lda)] = aii;
        if i < nq {
            zlacgv(nq - i, &mut a[ix(i, i + 1, lda)..], lda);
        }
    }
    Ok(())
}

/// `NBMAX` and `LDT` of `ZUNMQR`/`ZUNMLQ` (`SRC/zunmqr.f:184-185`).
const NBMAX: usize = 64;
const LDT: usize = NBMAX + 1;
const TSIZE: usize = LDT * NBMAX;

/// `ZUNMQR` / `ZUNMLQ` (`SRC/zunmqr.f`, `SRC/zunmlq.f`): blocked
/// application of `Q` from `ZGEQRF` (`rowwise = false`) or `ZGELQF`
/// (`true`). `lwork` is the declared workspace; it sets `NB` as upstream
/// (`NB = 32`, or `(LWORK-TSIZE)/LDWORK` when smaller than `NW*NB+TSIZE`).
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn zunm_blocked(
    rowwise: bool,
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    c: &mut [Cplx],
    ldc: usize,
    lwork: usize,
) -> Result<(), LapackError> {
    let name = if rowwise { "ZUNMLQ" } else { "ZUNMQR" };
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    // zunmqr.f:221-237, zunmlq.f:222-238
    if !left && !lsame(side, b'R') {
        return Err(bad(name, -1));
    } else if !notran && !lsame(trans, b'C') {
        return Err(bad(name, -2));
    } else if k > nq {
        return Err(bad(name, -5));
    } else if (!rowwise && lda < nq.max(1)) || (rowwise && lda < k.max(1)) {
        return Err(bad(name, -7));
    } else if ldc < m.max(1) {
        return Err(bad(name, -10));
    } else if lwork < nw {
        return Err(bad(name, -12));
    }
    // NB = MIN(NBMAX, ILAENV(1, ...)) = 32; LWKOPT = NW*NB + TSIZE
    let mut nb: isize = NB32.min(NBMAX) as isize;
    let lwkopt = nw * NB32 + TSIZE;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    // zunmqr.f:263-271
    let mut nbmin: isize = NBMIN2 as isize;
    let ldwork = nw;
    if nb > 1 && (nb as usize) < k && lwork < lwkopt {
        nb = (lwork as isize - TSIZE as isize) / ldwork as isize;
        nbmin = NBMIN2 as isize;
    }
    if nb < nbmin || nb as usize >= k {
        // Use unblocked code (zunmqr.f:277-278, zunmlq.f:278-279)
        let mut work = vec![ZERO; nw];
        return if rowwise {
            zunml2(side, trans, m, n, k, a, lda, tau, c, ldc, &mut work)
        } else {
            zunm2r(side, trans, m, n, k, a, lda, tau, c, ldc, &mut work)
        };
    }
    let nb = nb as usize;
    // Use blocked code (zunmqr.f:283-330, zunmlq.f:284-337)
    let forward = if rowwise {
        (left && notran) || (!left && !notran)
    } else {
        (left && !notran) || (!left && notran)
    };
    let starts: Vec<usize> = if forward {
        (1..=k).step_by(nb).collect()
    } else {
        let i1 = ((k - 1) / nb) * nb + 1;
        (0..=(i1 - 1) / nb).map(|q| i1 - q * nb).collect()
    };
    let transt = if notran { b'C' } else { b'N' };
    let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1, 1);
    let mut t = vec![ZERO; LDT * NBMAX];
    let mut w = vec![ZERO; ldwork * nb];
    for i in starts {
        let ib = nb.min(k - i + 1);
        // Form the triangular factor of the block reflector
        // H = H(i) H(i+1) . . . H(i+ib-1)
        let v = if rowwise {
            sub(a, ix(i, i, lda), ib, nq - i + 1, lda)
        } else {
            sub(a, ix(i, i, lda), nq - i + 1, ib, lda)
        };
        let storev = if rowwise { b'R' } else { b'C' };
        zlarft(
            b'F',
            storev,
            nq - i + 1,
            ib,
            &v,
            lda,
            &tau[i - 1..],
            &mut t,
            LDT,
        )?;
        if left {
            // H or H**H is applied to C(i:m,1:n)
            mi = m - i + 1;
            ic = i;
        } else {
            // H or H**H is applied to C(1:m,i:n)
            ni = n - i + 1;
            jc = i;
        }
        // Apply H or H**H
        let tr = if rowwise { transt } else { trans };
        zlarfb(
            side,
            tr,
            b'F',
            storev,
            mi,
            ni,
            ib,
            &v,
            lda,
            &t,
            LDT,
            &mut c[ix(ic, jc, ldc)..],
            ldc,
            &mut w,
            ldwork,
        )?;
    }
    Ok(())
}

/// `ZUNMQR` (`SRC/zunmqr.f`): overwrite the `m x n` `C` with `Q*C`,
/// `Q**H*C`, `C*Q` or `C*Q**H` for `Q` from [`zgeqrf`].
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::too_many_arguments)]
pub fn zunmqr(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    c: &mut [Cplx],
    ldc: usize,
    lwork: usize,
) -> Result<(), LapackError> {
    zunm_blocked(false, side, trans, m, n, k, a, lda, tau, c, ldc, lwork)
}

/// `ZUNMLQ` (`SRC/zunmlq.f`): as [`zunmqr`] for `Q` from [`zgelqf`].
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::too_many_arguments)]
pub fn zunmlq(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    c: &mut [Cplx],
    ldc: usize,
    lwork: usize,
) -> Result<(), LapackError> {
    zunm_blocked(true, side, trans, m, n, k, a, lda, tau, c, ldc, lwork)
}

/// `ZUNMBR` (`SRC/zunmbr.f`): apply `Q` (`vect = 'Q'`) or `P` (`'P'`) from
/// `ZGEBRD` to the `m x n` `C`. `A` is restored on exit.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::too_many_arguments)]
pub fn zunmbr(
    vect: u8,
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    c: &mut [Cplx],
    ldc: usize,
    lwork: usize,
) -> Result<(), LapackError> {
    let applyq = lsame(vect, b'Q');
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    // zunmbr.f:246-266
    if !applyq && !lsame(vect, b'P') {
        return Err(bad("ZUNMBR", -1));
    } else if !left && !lsame(side, b'R') {
        return Err(bad("ZUNMBR", -2));
    } else if !notran && !lsame(trans, b'C') {
        return Err(bad("ZUNMBR", -3));
    } else if (applyq && lda < nq.max(1)) || (!applyq && lda < nq.min(k).max(1))
    {
        return Err(bad("ZUNMBR", -8));
    } else if ldc < m.max(1) {
        return Err(bad("ZUNMBR", -11));
    } else if lwork < nw {
        return Err(bad("ZUNMBR", -13));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let (mi, ni, i1, i2) = if left {
        (m - 1, n, 2, 1)
    } else {
        (m, n - 1, 1, 2)
    };
    if applyq {
        // zunmbr.f:306-333
        if nq >= k {
            zunmqr(side, trans, m, n, k, a, lda, tau, c, ldc, lwork)?;
        } else if nq > 1 {
            zunmqr(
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
                lwork,
            )?;
        }
    } else {
        // zunmbr.f:338-366
        let transt = if notran { b'C' } else { b'N' };
        if nq > k {
            zunmlq(side, transt, m, n, k, a, lda, tau, c, ldc, lwork)?;
        } else if nq > 1 {
            zunmlq(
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
    Ok(())
}
