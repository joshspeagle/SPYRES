// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 complex expert linear solve (`SRC/zgesvx.f`
//! and the routines it calls: `zgeequ.f`, `zlaqge.f`, `zgetrs.f`,
//! `zgecon.f`, `zlacn2.f`, `zdrscl.f`, `zgerfs.f`, `zlantr.f`,
//! `dzsum1.f`, `izmax1.f`), double precision, as the MESA SDK `26.6.1`
//! builds them (`gfortran -O2 -fPIC`, `ABS` of a complex through CRMATH
//! `abs_c`). GYRE reaches it through `linear_solve_mat_c_`
//! (`matrix/linalg_m.fypp:448-493`) with `FACT = 'E'`, `TRANS = 'N'`.

use super::aux::{fmax, fmin};
use super::zaux::{zlacpy, zlange, zlaswp};
use super::zblas::{izamax, zaxpy, zcopy, zdscal, zgemv, ztrsm};
use super::zeig::zlatrs;
use super::zlu::zgetrf;
use super::{dlamch, ix, lsame, LapackError};
use crate::crmath;
use crate::fcomplex::Cplx;
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa};

const ONE: Cplx = Cplx::new(1.0, 0.0);
const ZERO: Cplx = Cplx::new(0.0, 0.0);

/// `CABS1(z) = ABS(DBLE(z)) + ABS(DIMAG(z))`.
fn cabs1(z: Cplx) -> f64 {
    f_add_mesa(z.re.abs(), z.im.abs())
}

/// `DZSUM1` (`SRC/dzsum1.f`): sum of `ABS(CX(i))` with unit stride.
#[must_use]
pub fn dzsum1(n: usize, cx: &[Cplx]) -> f64 {
    let mut stemp = 0.0_f64;
    for z in cx.iter().take(n) {
        stemp = f_add_mesa(stemp, crmath::abs_c(*z));
    }
    stemp
}

/// `IZMAX1` (`SRC/izmax1.f`): 1-based index of the first maximal `ABS`
/// (unit stride); 0 for `n < 1`.
#[must_use]
pub fn izmax1(n: usize, zx: &[Cplx]) -> usize {
    if n < 1 {
        return 0;
    }
    let mut r = 1;
    if n == 1 {
        return r;
    }
    let mut dmax = crmath::abs_c(zx[0]);
    for i in 2..=n {
        if crmath::abs_c(zx[i - 1]) > dmax {
            r = i;
            dmax = crmath::abs_c(zx[i - 1]);
        }
    }
    r
}

/// Reverse-communication state of [`zlacn2`] (`ISAVE`).
#[derive(Debug, Clone, Default)]
pub struct ZLacn2State {
    /// `KASE`: 0 on entry and on completion; 1 or 2 asks for `A*x` or
    /// `A**H*x`.
    pub kase: i32,
    isave: [usize; 3],
}

fn normalise(n: usize, x: &mut [Cplx], safmin: f64) {
    for xi in x.iter_mut().take(n) {
        let absxi = crmath::abs_c(*xi);
        if absxi > safmin {
            *xi = Cplx::new(f_div_mesa(xi.re, absxi), f_div_mesa(xi.im, absxi));
        } else {
            *xi = ONE;
        }
    }
}

/// `ZLACN2` (`SRC/zlacn2.f`): one-norm estimation by reverse
/// communication. `v` and `x` have length `n`; `est` is updated.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub fn zlacn2(
    n: usize,
    v: &mut [Cplx],
    x: &mut [Cplx],
    est: &mut f64,
    st: &mut ZLacn2State,
) {
    const ITMAX: usize = 5;
    let safmin = dlamch::SFMIN;
    if st.kase == 0 {
        for xi in x.iter_mut().take(n) {
            *xi = Cplx::new(1.0 / n as f64, 0.0);
        }
        st.kase = 1;
        st.isave[0] = 1;
        return;
    }
    // GO TO ( 20, 40, 70, 90, 120 ) ISAVE( 1 )
    let mut label = match st.isave[0] {
        1 => 20,
        2 => 40,
        3 => 70,
        4 => 90,
        _ => 120,
    };
    loop {
        match label {
            20 => {
                if n == 1 {
                    v[0] = x[0];
                    *est = crmath::abs_c(v[0]);
                    label = 130;
                    continue;
                }
                *est = dzsum1(n, x);
                normalise(n, x, safmin);
                st.kase = 2;
                st.isave[0] = 2;
                return;
            }
            40 => {
                st.isave[1] = izmax1(n, x);
                st.isave[2] = 2;
                label = 50;
            }
            50 => {
                for xi in x.iter_mut().take(n) {
                    *xi = ZERO;
                }
                x[st.isave[1] - 1] = ONE;
                st.kase = 1;
                st.isave[0] = 3;
                return;
            }
            70 => {
                zcopy(n, x, 1, v, 1);
                let estold = *est;
                *est = dzsum1(n, v);
                if *est <= estold {
                    label = 100;
                    continue;
                }
                normalise(n, x, safmin);
                st.kase = 2;
                st.isave[0] = 4;
                return;
            }
            90 => {
                let jlast = st.isave[1];
                st.isave[1] = izmax1(n, x);
                if crmath::abs_c(x[jlast - 1])
                    != crmath::abs_c(x[st.isave[1] - 1])
                    && st.isave[2] < ITMAX
                {
                    st.isave[2] += 1;
                    label = 50;
                    continue;
                }
                label = 100;
            }
            100 => {
                let mut altsgn = 1.0_f64;
                for i in 1..=n {
                    x[i - 1] = Cplx::new(
                        altsgn * (1.0 + (i - 1) as f64 / (n - 1) as f64),
                        0.0,
                    );
                    altsgn = -altsgn;
                }
                st.kase = 1;
                st.isave[0] = 5;
                return;
            }
            120 => {
                let temp =
                    f_mul_mesa(2.0, f_div_mesa(dzsum1(n, x), (3 * n) as f64));
                if temp > *est {
                    zcopy(n, x, 1, v, 1);
                    *est = temp;
                }
                label = 130;
            }
            _ => {
                st.kase = 0;
                return;
            }
        }
    }
}

/// `ZDRSCL` (`SRC/zdrscl.f`): `x = x / sa` without over/underflow.
#[allow(clippy::float_cmp)]
pub fn zdrscl(n: usize, sa: f64, sx: &mut [Cplx]) {
    if n == 0 {
        return;
    }
    let smlnum = dlamch::SFMIN;
    let bignum = 1.0 / smlnum;
    let mut cden = sa;
    let mut cnum = 1.0_f64;
    loop {
        let cden1 = f_mul_mesa(cden, smlnum);
        let cnum1 = f_div_mesa(cnum, bignum);
        let mul;
        let done;
        if cden1.abs() > cnum.abs() && cnum != 0.0 {
            mul = smlnum;
            done = false;
            cden = cden1;
        } else if cnum1.abs() > cden.abs() {
            mul = bignum;
            done = false;
            cnum = cnum1;
        } else {
            mul = f_div_mesa(cnum, cden);
            done = true;
        }
        zdscal(n, mul, sx, 1);
        if done {
            break;
        }
    }
}

/// `ZGEEQU` (`SRC/zgeequ.f`): `(r, c, rowcnd, colcnd, amax, info)`.
#[must_use]
pub fn zgeequ(
    m: usize,
    n: usize,
    a: &[Cplx],
    lda: usize,
) -> (Vec<f64>, Vec<f64>, f64, f64, f64, usize) {
    let mut r = vec![0.0_f64; m];
    let mut c = vec![0.0_f64; n];
    if m == 0 || n == 0 {
        return (r, c, 1.0, 1.0, 0.0, 0);
    }
    let smlnum = dlamch::SFMIN;
    let bignum = 1.0 / smlnum;
    for j in 1..=n {
        for i in 1..=m {
            // MAX(R(I), CABS1(A(I,J))): the SDK object compiles it with
            // CABS1 as the `maxsd` destination (`zgeequ.o` +0x1ea), i.e.
            // CABS1 > R(I) ? CABS1 : R(I).
            r[i - 1] = fmax(cabs1(a[ix(i, j, lda)]), r[i - 1]);
        }
    }
    let mut rcmin = bignum;
    let mut rcmax = 0.0_f64;
    for &ri in &r {
        rcmax = fmax(rcmax, ri);
        rcmin = fmin(rcmin, ri);
    }
    let amax = rcmax;
    let rowcnd;
    if rcmin == 0.0 {
        for (i, &ri) in r.iter().enumerate() {
            if ri == 0.0 {
                return (r, c, 0.0, 0.0, amax, i + 1);
            }
        }
        rowcnd = 0.0;
    } else {
        for ri in &mut r {
            *ri = f_div_mesa(1.0, fmin(fmax(*ri, smlnum), bignum));
        }
        rowcnd = f_div_mesa(fmax(rcmin, smlnum), fmin(rcmax, bignum));
    }
    for j in 1..=n {
        for i in 1..=m {
            c[j - 1] =
                fmax(c[j - 1], f_mul_mesa(cabs1(a[ix(i, j, lda)]), r[i - 1]));
        }
    }
    let mut rcmin = bignum;
    let mut rcmax = 0.0_f64;
    for &cj in &c {
        rcmin = fmin(rcmin, cj);
        rcmax = fmax(rcmax, cj);
    }
    let colcnd;
    if rcmin == 0.0 {
        for (j, &cj) in c.iter().enumerate() {
            if cj == 0.0 {
                return (r, c, rowcnd, 0.0, amax, m + j + 1);
            }
        }
        colcnd = 0.0;
    } else {
        for cj in &mut c {
            *cj = f_div_mesa(1.0, fmin(fmax(*cj, smlnum), bignum));
        }
        // MAX(RCMIN, SMLNUM) here compiles with SMLNUM as the destination
        // (`zgeequ.o` +0x514), unlike ROWCND (+0x313); the other sites of
        // ZGEEQU, ZGESVX and ZGERFS use the standard order (SDK objects).
        colcnd = f_div_mesa(fmax(smlnum, rcmin), fmin(rcmax, bignum));
    }
    (r, c, rowcnd, colcnd, amax, 0)
}

/// `ZLAQGE` (`SRC/zlaqge.f`): apply the equilibration; returns `EQUED`.
#[must_use]
pub fn zlaqge(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    r: &[f64],
    c: &[f64],
    rowcnd: f64,
    colcnd: f64,
    amax: f64,
) -> u8 {
    const THRESH: f64 = 0.1;
    if m == 0 || n == 0 {
        return b'N';
    }
    let small = dlamch::SFMIN / dlamch::PREC;
    let large = 1.0 / small;
    if rowcnd >= THRESH && amax >= small && amax <= large {
        if colcnd >= THRESH {
            b'N'
        } else {
            for j in 1..=n {
                let cj = c[j - 1];
                for i in 1..=m {
                    a[ix(i, j, lda)] = Cplx::real_mul(cj, a[ix(i, j, lda)]);
                }
            }
            b'C'
        }
    } else if colcnd >= THRESH {
        for j in 1..=n {
            for i in 1..=m {
                a[ix(i, j, lda)] = Cplx::real_mul(r[i - 1], a[ix(i, j, lda)]);
            }
        }
        b'R'
    } else {
        for j in 1..=n {
            let cj = c[j - 1];
            for i in 1..=m {
                a[ix(i, j, lda)] =
                    Cplx::real_mul(f_mul_mesa(cj, r[i - 1]), a[ix(i, j, lda)]);
            }
        }
        b'B'
    }
}

/// `ZLANTR` (`SRC/zlantr.f:181-219`) for `NORM = 'M'` (max abs) only. The
/// other norms (`'O'`/`'1'` at line 220, `'I'` at 257, `'F'`/`'E'` at 310)
/// are not ported because `ZGESVX` calls `ZLANTR` with `'M'` alone, so the
/// norm is not an argument. Always returns `Ok`; the `Result` keeps the
/// signature of the other routines in this module.
///
/// # Errors
///
/// None.
pub fn zlantr_max(
    uplo: u8,
    diag: u8,
    m: usize,
    n: usize,
    a: &[Cplx],
    lda: usize,
) -> Result<f64, LapackError> {
    if m.min(n) == 0 {
        return Ok(0.0);
    }
    let udiag = lsame(diag, b'U');
    let upper = lsame(uplo, b'U');
    let mut value = if udiag { 1.0 } else { 0.0 };
    for j in 1..=n {
        let (lo, hi) = match (udiag, upper) {
            (true, true) => (1, m.min(j.saturating_sub(1))),
            (true, false) => (j + 1, m),
            (false, true) => (1, m.min(j)),
            (false, false) => (j, m),
        };
        for i in lo..=hi {
            let sum = crmath::abs_c(a[ix(i, j, lda)]);
            if value < sum || sum.is_nan() {
                value = sum;
            }
        }
    }
    Ok(value)
}

/// `ZGETRS` (`SRC/zgetrs.f`): solve with the `ZGETRF` factors.
///
/// # Errors
///
/// Argument errors as upstream; propagates `ZTRSM` errors.
#[allow(clippy::too_many_arguments)]
pub fn zgetrs(
    trans: u8,
    n: usize,
    nrhs: usize,
    a: &[Cplx],
    lda: usize,
    ipiv: &[usize],
    b: &mut [Cplx],
    ldb: usize,
) -> Result<(), LapackError> {
    let notran = lsame(trans, b'N');
    if !notran && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return Err(LapackError::IllegalArgument {
            routine: "ZGETRS",
            info: -1,
        });
    }
    if lda < n.max(1) || ldb < n.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGETRS",
            info: if lda < n.max(1) { -5 } else { -8 },
        });
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if notran {
        zlaswp(nrhs, b, ldb, 1, n, ipiv, 1);
        ztrsm(b'L', b'L', b'N', b'U', n, nrhs, ONE, a, lda, b, ldb)?;
        ztrsm(b'L', b'U', b'N', b'N', n, nrhs, ONE, a, lda, b, ldb)?;
    } else {
        ztrsm(b'L', b'U', trans, b'N', n, nrhs, ONE, a, lda, b, ldb)?;
        ztrsm(b'L', b'L', trans, b'U', n, nrhs, ONE, a, lda, b, ldb)?;
        zlaswp(nrhs, b, ldb, 1, n, ipiv, -1);
    }
    Ok(())
}

/// `ZGECON` (`SRC/zgecon.f`): reciprocal condition number estimate from
/// the LU factors. Returns `(rcond, info)`.
///
/// # Errors
///
/// Argument errors as upstream; propagates `ZLATRS` errors.
#[allow(clippy::float_cmp)]
pub fn zgecon(
    norm: u8,
    n: usize,
    a: &[Cplx],
    lda: usize,
    anorm: f64,
) -> Result<(f64, i32), LapackError> {
    let hugeval = dlamch::RMAX;
    let onenrm = norm == b'1' || lsame(norm, b'O');
    if !onenrm && !lsame(norm, b'I') {
        return Err(LapackError::IllegalArgument {
            routine: "ZGECON",
            info: -1,
        });
    }
    if lda < n.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGECON",
            info: -4,
        });
    }
    if anorm < 0.0 {
        return Err(LapackError::IllegalArgument {
            routine: "ZGECON",
            info: -5,
        });
    }
    let mut rcond = 0.0_f64;
    if n == 0 {
        return Ok((1.0, 0));
    } else if anorm == 0.0 {
        return Ok((rcond, 0));
    } else if anorm.is_nan() {
        return Ok((anorm, -5));
    } else if anorm > hugeval {
        return Ok((rcond, -5));
    }
    let smlnum = dlamch::SFMIN;
    let mut ainvnm = 0.0_f64;
    let mut normin = b'N';
    let kase1 = if onenrm { 1 } else { 2 };
    let mut work = vec![ZERO; n];
    let mut v = vec![ZERO; n];
    let mut cl = vec![0.0_f64; n];
    let mut cu = vec![0.0_f64; n];
    let mut st = ZLacn2State::default();
    loop {
        zlacn2(n, &mut v, &mut work, &mut ainvnm, &mut st);
        if st.kase == 0 {
            break;
        }
        let (sl, su);
        if st.kase == kase1 {
            sl = zlatrs(
                b'L', b'N', b'U', normin, n, a, lda, &mut work, &mut cl,
            )?;
            su = zlatrs(
                b'U', b'N', b'N', normin, n, a, lda, &mut work, &mut cu,
            )?;
        } else {
            su = zlatrs(
                b'U', b'C', b'N', normin, n, a, lda, &mut work, &mut cu,
            )?;
            sl = zlatrs(
                b'L', b'C', b'U', normin, n, a, lda, &mut work, &mut cl,
            )?;
        }
        let scale = f_mul_mesa(sl, su);
        normin = b'Y';
        if scale != 1.0 {
            let ixm = izamax(n, &work, 1);
            if scale < f_mul_mesa(cabs1(work[ixm - 1]), smlnum) || scale == 0.0
            {
                return Ok((rcond, 0));
            }
            zdrscl(n, scale, &mut work);
        }
    }
    if ainvnm != 0.0 {
        rcond = f_div_mesa(f_div_mesa(1.0, ainvnm), anorm);
    } else {
        return Ok((rcond, 1));
    }
    let mut info = 0;
    if rcond.is_nan() || rcond > hugeval {
        info = 1;
    }
    Ok((rcond, info))
}

/// Output of [`zgerfs`].
#[derive(Debug, Clone, PartialEq)]
pub struct ZRefined {
    /// Forward error bounds, one per right-hand side.
    pub ferr: Vec<f64>,
    /// Componentwise backward errors.
    pub berr: Vec<f64>,
}

/// `ZGERFS` (`SRC/zgerfs.f`): iterative refinement and error bounds.
///
/// # Errors
///
/// Propagates BLAS and `ZGETRS` errors.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cast_precision_loss
)]
pub fn zgerfs(
    trans: u8,
    n: usize,
    nrhs: usize,
    a: &[Cplx],
    lda: usize,
    af: &[Cplx],
    ldaf: usize,
    ipiv: &[usize],
    b: &[Cplx],
    ldb: usize,
    x: &mut [Cplx],
    ldx: usize,
) -> Result<ZRefined, LapackError> {
    const ITMAX: usize = 5;
    let notran = lsame(trans, b'N');
    let mut out = ZRefined {
        ferr: vec![0.0; nrhs],
        berr: vec![0.0; nrhs],
    };
    if n == 0 || nrhs == 0 {
        return Ok(out);
    }
    let (transn, transt) = if notran { (b'N', b'C') } else { (b'C', b'N') };
    let nz = n + 1;
    let eps = dlamch::EPS;
    let safmin = dlamch::SFMIN;
    let safe1 = nz as f64 * safmin;
    let safe2 = safe1 / eps;
    let mut work = vec![ZERO; n];
    let mut w2 = vec![ZERO; n];
    let mut rwork = vec![0.0_f64; n];
    let neg_one = Cplx::new(-1.0, 0.0);
    for j in 1..=nrhs {
        let mut count = 1;
        let mut lstres = 3.0_f64;
        loop {
            zcopy(n, &b[ix(1, j, ldb)..], 1, &mut work, 1);
            zgemv(
                trans,
                n,
                n,
                neg_one,
                a,
                lda,
                &x[ix(1, j, ldx)..],
                1,
                ONE,
                &mut work,
                1,
            )?;
            for i in 1..=n {
                rwork[i - 1] = cabs1(b[ix(i, j, ldb)]);
            }
            if notran {
                for k in 1..=n {
                    let xk = cabs1(x[ix(k, j, ldx)]);
                    for i in 1..=n {
                        rwork[i - 1] = f_add_mesa(
                            rwork[i - 1],
                            f_mul_mesa(cabs1(a[ix(i, k, lda)]), xk),
                        );
                    }
                }
            } else {
                for k in 1..=n {
                    let mut s = 0.0_f64;
                    for i in 1..=n {
                        s = f_add_mesa(
                            s,
                            f_mul_mesa(
                                cabs1(a[ix(i, k, lda)]),
                                cabs1(x[ix(i, j, ldx)]),
                            ),
                        );
                    }
                    rwork[k - 1] = f_add_mesa(rwork[k - 1], s);
                }
            }
            let mut s = 0.0_f64;
            for i in 1..=n {
                if rwork[i - 1] > safe2 {
                    s = fmax(s, f_div_mesa(cabs1(work[i - 1]), rwork[i - 1]));
                } else {
                    s = fmax(
                        s,
                        f_div_mesa(
                            f_add_mesa(cabs1(work[i - 1]), safe1),
                            f_add_mesa(rwork[i - 1], safe1),
                        ),
                    );
                }
            }
            out.berr[j - 1] = s;
            if out.berr[j - 1] > eps
                && f_mul_mesa(2.0, out.berr[j - 1]) <= lstres
                && count <= ITMAX
            {
                zgetrs(trans, n, 1, af, ldaf, ipiv, &mut work, n)?;
                zaxpy(n, ONE, &work, 1, &mut x[ix(1, j, ldx)..], 1);
                lstres = out.berr[j - 1];
                count += 1;
                continue;
            }
            break;
        }
        for i in 1..=n {
            if rwork[i - 1] > safe2 {
                rwork[i - 1] = f_add_mesa(
                    cabs1(work[i - 1]),
                    f_mul_mesa(nz as f64 * eps, rwork[i - 1]),
                );
            } else {
                rwork[i - 1] = f_add_mesa(
                    f_add_mesa(
                        cabs1(work[i - 1]),
                        f_mul_mesa(nz as f64 * eps, rwork[i - 1]),
                    ),
                    safe1,
                );
            }
        }
        let mut kase_st = ZLacn2State::default();
        loop {
            zlacn2(n, &mut w2, &mut work, &mut out.ferr[j - 1], &mut kase_st);
            if kase_st.kase == 0 {
                break;
            }
            if kase_st.kase == 1 {
                zgetrs(transt, n, 1, af, ldaf, ipiv, &mut work, n)?;
                for i in 1..=n {
                    work[i - 1] = Cplx::real_mul(rwork[i - 1], work[i - 1]);
                }
            } else {
                for i in 1..=n {
                    work[i - 1] = Cplx::real_mul(rwork[i - 1], work[i - 1]);
                }
                zgetrs(transn, n, 1, af, ldaf, ipiv, &mut work, n)?;
            }
        }
        lstres = 0.0;
        for i in 1..=n {
            lstres = fmax(lstres, cabs1(x[ix(i, j, ldx)]));
        }
        if lstres != 0.0 {
            out.ferr[j - 1] = f_div_mesa(out.ferr[j - 1], lstres);
        }
    }
    Ok(out)
}

/// Output of [`zgesvx`].
#[derive(Debug, Clone, PartialEq)]
pub struct ZGesvx {
    /// `EQUED`.
    pub equed: u8,
    /// `RCOND`.
    pub rcond: f64,
    /// Forward error bounds.
    pub ferr: Vec<f64>,
    /// Backward errors.
    pub berr: Vec<f64>,
    /// `RWORK(1)`: reciprocal pivot growth.
    pub rpvgrw: f64,
    /// `INFO` (`> 0`: singular `U(info,info)`, or `n + 1` when
    /// `rcond < eps`).
    pub info: usize,
}

/// `ZGESVX` (`SRC/zgesvx.f`): solve `A*X = B` (or `A**T*X = B`,
/// `A**H*X = B`). `A` and `B` are overwritten by their equilibrated
/// forms and `x` receives the solution (column-major, leading dimension
/// `n`).
///
/// `equed`, `r` and `c` are upstream's in/out `EQUED`, `R(n)` and `C(n)`:
/// inputs for `FACT = 'F'` (with `af`/`ipiv` holding the factors of the
/// equilibrated `A`), outputs for `FACT = 'E'` (`r`/`c` are then the
/// scale factors, `equed` the equilibration applied) and set to `'N'` for
/// `FACT = 'N'` or `'E'` on entry (zgesvx.f:399-402).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for the argument checks of
/// zgesvx.f:410-466; propagates the errors of the routines it calls.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn zgesvx(
    fact: u8,
    trans: u8,
    n: usize,
    nrhs: usize,
    a: &mut [Cplx],
    af: &mut [Cplx],
    ipiv: &mut [usize],
    equed: &mut u8,
    r: &mut [f64],
    c: &mut [f64],
    b: &mut [Cplx],
    x: &mut [Cplx],
) -> Result<ZGesvx, LapackError> {
    let illegal = |info: i32| LapackError::IllegalArgument {
        routine: "ZGESVX",
        info,
    };
    // zgesvx.f:395-408
    let nofact = lsame(fact, b'N');
    let equil = lsame(fact, b'E');
    let notran = lsame(trans, b'N');
    let (mut rowequ, mut colequ);
    let (mut smlnum, mut bignum) = (0.0, 0.0);
    if nofact || equil {
        *equed = b'N';
        rowequ = false;
        colequ = false;
    } else {
        rowequ = lsame(*equed, b'R') || lsame(*equed, b'B');
        colequ = lsame(*equed, b'C') || lsame(*equed, b'B');
        smlnum = dlamch::SFMIN;
        bignum = 1.0 / smlnum;
    }
    // zgesvx.f:412-466 (N, NRHS, LDA, LDAF, LDB and LDX hold by
    // construction: usize dimensions, leading dimension max(1, n))
    let mut rowcnd = 0.0;
    let mut colcnd = 0.0;
    if !nofact && !equil && !lsame(fact, b'F') {
        return Err(illegal(-1));
    } else if !notran && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return Err(illegal(-2));
    } else if lsame(fact, b'F') && !(rowequ || colequ || lsame(*equed, b'N')) {
        return Err(illegal(-10));
    }
    if rowequ {
        let mut rcmin = bignum;
        let mut rcmax = 0.0;
        for &rj in &r[..n] {
            rcmin = fmin(rcmin, rj);
            rcmax = fmax(rcmax, rj);
        }
        if rcmin <= 0.0 {
            return Err(illegal(-11));
        } else if n > 0 {
            rowcnd = fmax(rcmin, smlnum) / fmin(rcmax, bignum);
        } else {
            rowcnd = 1.0;
        }
    }
    if colequ {
        let mut rcmin = bignum;
        let mut rcmax = 0.0;
        for &cj in &c[..n] {
            rcmin = fmin(rcmin, cj);
            rcmax = fmax(rcmax, cj);
        }
        if rcmin <= 0.0 {
            return Err(illegal(-12));
        } else if n > 0 {
            colcnd = fmax(rcmin, smlnum) / fmin(rcmax, bignum);
        } else {
            colcnd = 1.0;
        }
    }
    let ld = n.max(1);
    let mut out = ZGesvx {
        equed: b'N',
        rcond: 0.0,
        ferr: vec![0.0; nrhs],
        berr: vec![0.0; nrhs],
        rpvgrw: 0.0,
        info: 0,
    };
    if equil {
        // zgesvx.f:473-487
        let (rr, cc, rc, cd, amax, infequ) = zgeequ(n, n, a, ld);
        r[..n].copy_from_slice(&rr);
        c[..n].copy_from_slice(&cc);
        rowcnd = rc;
        colcnd = cd;
        if infequ == 0 {
            *equed = zlaqge(n, n, a, ld, r, c, rowcnd, colcnd, amax);
            rowequ = lsame(*equed, b'R') || lsame(*equed, b'B');
            colequ = lsame(*equed, b'C') || lsame(*equed, b'B');
        }
    }
    if notran {
        if rowequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    b[ix(i, j, ld)] = Cplx::real_mul(r[i - 1], b[ix(i, j, ld)]);
                }
            }
        }
    } else if colequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                b[ix(i, j, ld)] = Cplx::real_mul(c[i - 1], b[ix(i, j, ld)]);
            }
        }
    }
    if nofact || equil {
        // zgesvx.f:508-534; FACT = 'F' keeps the given AF and IPIV.
        zlacpy(b'F', n, n, a, ld, af, ld);
        out.info = zgetrf(n, n, af, ld, ipiv)?;
        if out.info > 0 {
            let info = out.info;
            let mut rpvgrw = zlantr_max(b'U', b'N', info, info, af, ld)?;
            if rpvgrw == 0.0 {
                rpvgrw = 1.0;
            } else {
                rpvgrw = f_div_mesa(zlange(b'M', n, info, a, ld)?, rpvgrw);
            }
            out.equed = *equed;
            out.rpvgrw = rpvgrw;
            out.rcond = 0.0;
            return Ok(out);
        }
    }
    let norm = if notran { b'1' } else { b'I' };
    let anorm = zlange(norm, n, n, a, ld)?;
    let mut rpvgrw = zlantr_max(b'U', b'N', n, n, af, ld)?;
    if rpvgrw == 0.0 {
        rpvgrw = 1.0;
    } else {
        rpvgrw = f_div_mesa(zlange(b'M', n, n, a, ld)?, rpvgrw);
    }
    let (rcond, _) = zgecon(norm, n, af, ld, anorm)?;
    out.rcond = rcond;
    zlacpy(b'F', n, nrhs, b, ld, x, ld);
    zgetrs(trans, n, nrhs, af, ld, ipiv, x, ld)?;
    let rf = zgerfs(trans, n, nrhs, a, ld, af, ld, ipiv, b, ld, x, ld)?;
    out.ferr = rf.ferr;
    out.berr = rf.berr;
    if notran {
        if colequ {
            for j in 1..=nrhs {
                for i in 1..=n {
                    x[ix(i, j, ld)] = Cplx::real_mul(c[i - 1], x[ix(i, j, ld)]);
                }
            }
            for f in &mut out.ferr {
                *f = f_div_mesa(*f, colcnd);
            }
        }
    } else if rowequ {
        for j in 1..=nrhs {
            for i in 1..=n {
                x[ix(i, j, ld)] = Cplx::real_mul(r[i - 1], x[ix(i, j, ld)]);
            }
        }
        for f in &mut out.ferr {
            *f = f_div_mesa(*f, rowcnd);
        }
    }
    out.equed = *equed;
    out.rpvgrw = rpvgrw;
    if out.rcond < dlamch::EPS {
        out.info = n + 1;
    }
    Ok(out)
}
