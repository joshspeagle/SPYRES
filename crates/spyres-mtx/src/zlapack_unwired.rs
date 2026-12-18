#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
//! Complex double-precision Reference LAPACK / Reference BLAS 3.12.0 LU and
//! banded LU routines (`SRC/zgetrf.f`, `SRC/zgetrf2.f`, `SRC/zgetrs.f`,
//! `SRC/zgbtf2.f`, `SRC/zgbtrf.f`, `SRC/zgbtrs.f`) supporting unwired `mtx`
//! `decsol` wrappers (`mtx/public/mtx_dble_decsol.dek`).
//!
//! Arithmetic follows GCC/gfortran `-fcx-fortran-rules -O2 -ffp-contract=off`
//! inline complex expansion (Smith division and componentwise `abs_c` via
//! `spyres_math::hypot`).

use crate::lapack::{dlamch, ix, lsame, LapackError};

/// Double-precision complex scalar following gfortran inline arithmetic rules.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Cplx {
    /// Real component.
    pub re: f64,
    /// Imaginary component.
    pub im: f64,
}

impl Cplx {
    /// Constructs a complex value `re + i * im`.
    #[must_use]
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Returns true if both components compare equal to `0.0`.
    #[must_use]
    #[inline]
    pub fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    /// Complex conjugate.
    #[must_use]
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

impl std::ops::Add for Cplx {
    type Output = Self;
    #[inline]
    fn add(self, b: Self) -> Self {
        Self {
            re: self.re + b.re,
            im: self.im + b.im,
        }
    }
}

impl std::ops::Sub for Cplx {
    type Output = Self;
    #[inline]
    fn sub(self, b: Self) -> Self {
        Self {
            re: self.re - b.re,
            im: self.im - b.im,
        }
    }
}

impl std::ops::Neg for Cplx {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl std::ops::Mul for Cplx {
    type Output = Self;
    #[inline]
    fn mul(self, b: Self) -> Self {
        Self {
            re: self.re * b.re - self.im * b.im,
            im: self.re * b.im + self.im * b.re,
        }
    }
}

impl std::ops::Div for Cplx {
    type Output = Self;
    /// Smith complex division matching GCC `expand_complex_div_wide`.
    #[inline]
    fn div(self, b: Self) -> Self {
        if b.re.abs() < b.im.abs() {
            let ratio = b.re / b.im;
            let div = b.im + b.re * ratio;
            let tr = self.im + self.re * ratio;
            let ti = self.im * ratio - self.re;
            Self {
                re: tr / div,
                im: ti / div,
            }
        } else {
            let ratio = b.im / b.re;
            let div = b.re + b.im * ratio;
            let tr = self.re + self.im * ratio;
            let ti = self.im - self.re * ratio;
            Self {
                re: tr / div,
                im: ti / div,
            }
        }
    }
}

const ZERO: Cplx = Cplx::new(0.0, 0.0);
const ONE: Cplx = Cplx::new(1.0, 0.0);
/// `ILAENV(1, 'ZGETRF', ...)` (`SRC/ilaenv.f:280-286`).
const NB_ZGETRF: usize = 64;

/// `DCABS1` (`BLAS/SRC/dcabs1.f:61`).
#[must_use]
#[inline]
pub fn dcabs1(z: Cplx) -> f64 {
    z.re.abs() + z.im.abs()
}

/// `IZAMAX` (`BLAS/SRC/izamax.f:80-127`).
#[must_use]
pub fn izamax(n: usize, zx: &[Cplx], incx: usize) -> usize {
    if n == 0 || incx == 0 {
        return 0;
    }
    if n == 1 {
        return 1;
    }
    let mut imax = 1;
    let mut dmax = dcabs1(zx[0]);
    for i in 2..=n {
        let v = dcabs1(zx[(i - 1) * incx]);
        if v > dmax {
            imax = i;
            dmax = v;
        }
    }
    imax
}

/// `ZCOPY` (`BLAS/SRC/zcopy.f:80-125`), positive unit/non-unit increments.
fn zcopy(n: usize, zx: &[Cplx], incx: isize, zy: &mut [Cplx], incy: isize) {
    if n == 0 {
        return;
    }
    if incx == 1 && incy == 1 {
        zy[..n].copy_from_slice(&zx[..n]);
    } else {
        let n_i = n as isize;
        let mut ix = if incx < 0 { (-n_i + 1) * incx } else { 0 };
        let mut iy = if incy < 0 { (-n_i + 1) * incy } else { 0 };
        for _ in 0..n {
            zy[iy as usize] = zx[ix as usize];
            ix += incx;
            iy += incy;
        }
    }
}

/// `ZSCAL` (`BLAS/SRC/zscal.f:77-121`).
fn zscal(n: usize, za: Cplx, zx: &mut [Cplx], incx: usize) {
    if n == 0 || incx == 0 || za == ONE {
        return;
    }
    if incx == 1 {
        for x in &mut zx[..n] {
            *x = za * *x;
        }
    } else {
        let mut idx = 0_usize;
        for _ in 0..n {
            zx[idx] = za * zx[idx];
            idx += incx;
        }
    }
}

/// `ZSWAP` (`BLAS/SRC/zswap.f:80-129`) between disjoint slices.
fn zswap(n: usize, zx: &mut [Cplx], incx: isize, zy: &mut [Cplx], incy: isize) {
    if n == 0 {
        return;
    }
    let n_i = n as isize;
    let mut ix = if incx < 0 { (-n_i + 1) * incx } else { 0 };
    let mut iy = if incy < 0 { (-n_i + 1) * incy } else { 0 };
    for _ in 0..n {
        std::mem::swap(&mut zx[ix as usize], &mut zy[iy as usize]);
        ix += incx;
        iy += incy;
    }
}

/// `ZSWAP` (`BLAS/SRC/zswap.f:80-129`) between offsets inside one buffer.
fn zswap_in_buf(
    buf: &mut [Cplx],
    n: usize,
    off_x: usize,
    incx: isize,
    off_y: usize,
    incy: isize,
) {
    if n == 0 {
        return;
    }
    let n_i = n as isize;
    let mut ix = off_x as isize + if incx < 0 { (-n_i + 1) * incx } else { 0 };
    let mut iy = off_y as isize + if incy < 0 { (-n_i + 1) * incy } else { 0 };
    for _ in 0..n {
        buf.swap(ix as usize, iy as usize);
        ix += incx;
        iy += incy;
    }
}

/// `ZGERU` (`BLAS/SRC/zgeru.f:129-224`): `A := alpha * x * y^T + A`.
fn zgeru(
    m: usize,
    n: usize,
    alpha: Cplx,
    x: &[Cplx],
    incx: isize,
    y: &[Cplx],
    incy: isize,
    a: &mut [Cplx],
    lda: usize,
) -> Result<(), LapackError> {
    if incx == 0 {
        return Err(LapackError::IllegalArgument {
            routine: "ZGERU",
            info: -5,
        });
    }
    if incy == 0 {
        return Err(LapackError::IllegalArgument {
            routine: "ZGERU",
            info: -7,
        });
    }
    if lda < m.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGERU",
            info: -9,
        });
    }
    if m == 0 || n == 0 || alpha.is_zero() {
        return Ok(());
    }
    let m_i = m as isize;
    let n_i = n as isize;
    let mut jy = if incy > 0 { 0 } else { -(n_i - 1) * incy };
    if incx == 1 {
        for j in 0..n {
            let yj = y[jy as usize];
            if !yj.is_zero() {
                let temp = alpha * yj;
                let col_off = j * lda;
                for i in 0..m {
                    a[col_off + i] = a[col_off + i] + x[i] * temp;
                }
            }
            jy += incy;
        }
    } else {
        let kx = if incx > 0 { 0 } else { -(m_i - 1) * incx };
        for j in 0..n {
            let yj = y[jy as usize];
            if !yj.is_zero() {
                let temp = alpha * yj;
                let mut ix_cur = kx;
                let col_off = j * lda;
                for i in 0..m {
                    a[col_off + i] = a[col_off + i] + x[ix_cur as usize] * temp;
                    ix_cur += incx;
                }
            }
            jy += incy;
        }
    }
    Ok(())
}

/// Rank-1 update `ZGERU` (`BLAS/SRC/zgeru.f:129-224`) inside a single band
/// storage buffer `ab` where `x` lies in column `j` and `(y, a)` lie in
/// columns `> j`.
fn zgeru_in_ab(
    ab: &mut [Cplx],
    m: usize,
    n: usize,
    alpha: Cplx,
    x_off: usize,
    y_off: usize,
    incy: isize,
    a_off: usize,
    lda: usize,
) {
    if m == 0 || n == 0 || alpha.is_zero() {
        return;
    }
    let n_i = n as isize;
    let mut jy = y_off as isize + if incy > 0 { 0 } else { -(n_i - 1) * incy };
    for j in 0..n {
        let yj = ab[jy as usize];
        if !yj.is_zero() {
            let temp = alpha * yj;
            let col_off = a_off + j * lda;
            for i in 0..m {
                let xi = ab[x_off + i];
                ab[col_off + i] = ab[col_off + i] + xi * temp;
            }
        }
        jy += incy;
    }
}

/// `ZTBSV` (`BLAS/SRC/ztbsv.f:188-431`) supporting `'U'`/`'N'`/`'N'` or `'U'`/`'U'`
/// banded triangular solve with unit increment `incx == 1`.
fn ztbsv(
    uplo: u8,
    trans: u8,
    diag: u8,
    n: usize,
    k: usize,
    a: &[Cplx],
    lda: usize,
    x: &mut [Cplx],
) -> Result<(), LapackError> {
    let is_upper = lsame(uplo, b'U');
    let is_lower = lsame(uplo, b'L');
    let is_n = lsame(trans, b'N');
    let is_t = lsame(trans, b'T');
    let is_c = lsame(trans, b'C');
    let is_u = lsame(diag, b'U');
    let is_nonunit = lsame(diag, b'N');
    if !is_upper && !is_lower {
        return Err(LapackError::IllegalArgument {
            routine: "ZTBSV",
            info: 1,
        });
    }
    if !is_n && !is_t && !is_c {
        return Err(LapackError::IllegalArgument {
            routine: "ZTBSV",
            info: 2,
        });
    }
    if !is_u && !is_nonunit {
        return Err(LapackError::IllegalArgument {
            routine: "ZTBSV",
            info: 3,
        });
    }
    if lda < k + 1 {
        return Err(LapackError::IllegalArgument {
            routine: "ZTBSV",
            info: 7,
        });
    }
    if n == 0 {
        return Ok(());
    }
    let nounit = is_nonunit;
    if is_n {
        if is_upper {
            let kplus1 = k + 1;
            for j in (1..=n).rev() {
                if !x[j - 1].is_zero() {
                    if nounit {
                        x[j - 1] = x[j - 1] / a[ix(kplus1, j, lda)];
                    }
                    let temp = x[j - 1];
                    let i_lo = j.saturating_sub(k).max(1);
                    for i in (i_lo..j).rev() {
                        let a_row = kplus1 + i - j;
                        x[i - 1] = x[i - 1] - temp * a[ix(a_row, j, lda)];
                    }
                }
            }
        } else {
            for j in 1..=n {
                if !x[j - 1].is_zero() {
                    if nounit {
                        x[j - 1] = x[j - 1] / a[ix(1, j, lda)];
                    }
                    let temp = x[j - 1];
                    let i_hi = (j + k).min(n);
                    for i in (j + 1)..=i_hi {
                        let a_row = 1 + i - j;
                        x[i - 1] = x[i - 1] - temp * a[ix(a_row, j, lda)];
                    }
                }
            }
        }
        return Ok(());
    }
    let noconj = is_t;
    if is_upper {
        let kplus1 = k + 1;
        for j in 1..=n {
            let mut temp = x[j - 1];
            let i_lo = j.saturating_sub(k).max(1);
            if noconj {
                for i in i_lo..j {
                    let a_row = kplus1 + i - j;
                    temp = temp - a[ix(a_row, j, lda)] * x[i - 1];
                }
                if nounit {
                    temp = temp / a[ix(kplus1, j, lda)];
                }
            } else {
                for i in i_lo..j {
                    let a_row = kplus1 + i - j;
                    temp = temp - a[ix(a_row, j, lda)].conj() * x[i - 1];
                }
                if nounit {
                    temp = temp / a[ix(kplus1, j, lda)].conj();
                }
            }
            x[j - 1] = temp;
        }
    } else {
        for j in (1..=n).rev() {
            let mut temp = x[j - 1];
            let i_hi = (j + k).min(n);
            if noconj {
                for i in ((j + 1)..=i_hi).rev() {
                    let a_row = 1 + i - j;
                    temp = temp - a[ix(a_row, j, lda)] * x[i - 1];
                }
                if nounit {
                    temp = temp / a[ix(1, j, lda)];
                }
            } else {
                for i in ((j + 1)..=i_hi).rev() {
                    let a_row = 1 + i - j;
                    temp = temp - a[ix(a_row, j, lda)].conj() * x[i - 1];
                }
                if nounit {
                    temp = temp / a[ix(1, j, lda)].conj();
                }
            }
            x[j - 1] = temp;
        }
    }
    Ok(())
}

/// `ZLASWP` (`SRC/zlaswp.f:114-190`): row interchanges `k1..=k2` with
/// 1-based `ipiv`.
pub fn zlaswp(
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    k1: usize,
    k2: usize,
    ipiv: &[usize],
    incx: isize,
) {
    if n == 0 || k1 == 0 || k2 < k1 || incx == 0 {
        return;
    }
    let (ix0, i1, i2, inc) = if incx > 0 {
        (k1 as isize, k1 as isize, k2 as isize, 1_isize)
    } else {
        (
            k1 as isize + (k1 as isize - k2 as isize) * incx,
            k2 as isize,
            k1 as isize,
            -1_isize,
        )
    };
    let n32 = (n / 32) * 32;
    if n32 != 0 {
        for j in (1..=n32).step_by(32) {
            let mut ix_cur = ix0;
            let mut i = i1;
            while (inc > 0 && i <= i2) || (inc < 0 && i >= i2) {
                let ip = ipiv[(ix_cur - 1) as usize];
                let iu = i as usize;
                if ip != iu {
                    for k in j..=(j + 31) {
                        a.swap(ix(iu, k, lda), ix(ip, k, lda));
                    }
                }
                ix_cur += incx;
                i += inc;
            }
        }
    }
    if n32 != n {
        let start = n32 + 1;
        let mut ix_cur = ix0;
        let mut i = i1;
        while (inc > 0 && i <= i2) || (inc < 0 && i >= i2) {
            let ip = ipiv[(ix_cur - 1) as usize];
            let iu = i as usize;
            if ip != iu {
                for k in start..=n {
                    a.swap(ix(iu, k, lda), ix(ip, k, lda));
                }
            }
            ix_cur += incx;
            i += inc;
        }
    }
}

/// `ZTRSM` (`BLAS/SRC/ztrsm.f:179-475`).
fn ztrsm(
    side: u8,
    uplo: u8,
    transa: u8,
    diag: u8,
    m: usize,
    n: usize,
    alpha: Cplx,
    a: &[Cplx],
    lda: usize,
    b: &mut [Cplx],
    ldb: usize,
) -> Result<(), LapackError> {
    let lside = lsame(side, b'L');
    let nrowa = if lside { m } else { n };
    let noconj = lsame(transa, b'T');
    let nounit = lsame(diag, b'N');
    let upper = lsame(uplo, b'U');
    if !lside && !lsame(side, b'R') {
        return Err(LapackError::IllegalArgument {
            routine: "ZTRSM",
            info: 1,
        });
    }
    if !upper && !lsame(uplo, b'L') {
        return Err(LapackError::IllegalArgument {
            routine: "ZTRSM",
            info: 2,
        });
    }
    if !lsame(transa, b'N') && !noconj && !lsame(transa, b'C') {
        return Err(LapackError::IllegalArgument {
            routine: "ZTRSM",
            info: 3,
        });
    }
    if !nounit && !lsame(diag, b'U') {
        return Err(LapackError::IllegalArgument {
            routine: "ZTRSM",
            info: 4,
        });
    }
    if lda < nrowa.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZTRSM",
            info: 9,
        });
    }
    if ldb < m.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZTRSM",
            info: 11,
        });
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha.is_zero() {
        for j in 1..=n {
            for i in 1..=m {
                b[ix(i, j, ldb)] = ZERO;
            }
        }
        return Ok(());
    }
    if lside {
        if lsame(transa, b'N') {
            if upper {
                for j in 1..=n {
                    if alpha != ONE {
                        for i in 1..=m {
                            b[ix(i, j, ldb)] = alpha * b[ix(i, j, ldb)];
                        }
                    }
                    for k in (1..=m).rev() {
                        if !b[ix(k, j, ldb)].is_zero() {
                            if nounit {
                                b[ix(k, j, ldb)] =
                                    b[ix(k, j, ldb)] / a[ix(k, k, lda)];
                            }
                            let bkj = b[ix(k, j, ldb)];
                            for i in 1..k {
                                b[ix(i, j, ldb)] =
                                    b[ix(i, j, ldb)] - bkj * a[ix(i, k, lda)];
                            }
                        }
                    }
                }
            } else {
                for j in 1..=n {
                    if alpha != ONE {
                        for i in 1..=m {
                            b[ix(i, j, ldb)] = alpha * b[ix(i, j, ldb)];
                        }
                    }
                    for k in 1..=m {
                        if !b[ix(k, j, ldb)].is_zero() {
                            if nounit {
                                b[ix(k, j, ldb)] =
                                    b[ix(k, j, ldb)] / a[ix(k, k, lda)];
                            }
                            let bkj = b[ix(k, j, ldb)];
                            for i in (k + 1)..=m {
                                b[ix(i, j, ldb)] =
                                    b[ix(i, j, ldb)] - bkj * a[ix(i, k, lda)];
                            }
                        }
                    }
                }
            }
        } else if upper {
            for j in 1..=n {
                for i in 1..=m {
                    let mut temp = alpha * b[ix(i, j, ldb)];
                    if noconj {
                        for k in 1..i {
                            temp = temp - a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                        }
                        if nounit {
                            temp = temp / a[ix(i, i, lda)];
                        }
                    } else {
                        for k in 1..i {
                            temp = temp
                                - a[ix(k, i, lda)].conj() * b[ix(k, j, ldb)];
                        }
                        if nounit {
                            temp = temp / a[ix(i, i, lda)].conj();
                        }
                    }
                    b[ix(i, j, ldb)] = temp;
                }
            }
        } else {
            for j in 1..=n {
                for i in (1..=m).rev() {
                    let mut temp = alpha * b[ix(i, j, ldb)];
                    if noconj {
                        for k in (i + 1)..=m {
                            temp = temp - a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                        }
                        if nounit {
                            temp = temp / a[ix(i, i, lda)];
                        }
                    } else {
                        for k in (i + 1)..=m {
                            temp = temp
                                - a[ix(k, i, lda)].conj() * b[ix(k, j, ldb)];
                        }
                        if nounit {
                            temp = temp / a[ix(i, i, lda)].conj();
                        }
                    }
                    b[ix(i, j, ldb)] = temp;
                }
            }
        }
    } else if lsame(transa, b'N') {
        // B := alpha*B*inv(A) (ztrsm.f:355-401)
        let js: Vec<usize> = if upper {
            (1..=n).collect()
        } else {
            (1..=n).rev().collect()
        };
        for j in js {
            if alpha != ONE {
                for i in 1..=m {
                    b[ix(i, j, ldb)] = alpha * b[ix(i, j, ldb)];
                }
            }
            let ks: Vec<usize> = if upper {
                (1..j).collect()
            } else {
                (j + 1..=n).collect()
            };
            for k in ks {
                let akj = a[ix(k, j, lda)];
                if !akj.is_zero() {
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] - akj * b[ix(i, k, ldb)];
                    }
                }
            }
            if nounit {
                let temp = ONE / a[ix(j, j, lda)];
                for i in 1..=m {
                    b[ix(i, j, ldb)] = temp * b[ix(i, j, ldb)];
                }
            }
        }
    } else {
        // B := alpha*B*inv(A**T) or alpha*B*inv(A**H) (ztrsm.f:402-468)
        let ks: Vec<usize> = if upper {
            (1..=n).rev().collect()
        } else {
            (1..=n).collect()
        };
        for k in ks {
            if nounit {
                let temp = if noconj {
                    ONE / a[ix(k, k, lda)]
                } else {
                    ONE / a[ix(k, k, lda)].conj()
                };
                for i in 1..=m {
                    b[ix(i, k, ldb)] = temp * b[ix(i, k, ldb)];
                }
            }
            let js: Vec<usize> = if upper {
                (1..k).collect()
            } else {
                (k + 1..=n).collect()
            };
            for j in js {
                let ajk = a[ix(j, k, lda)];
                if !ajk.is_zero() {
                    let temp = if noconj { ajk } else { ajk.conj() };
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] - temp * b[ix(i, k, ldb)];
                    }
                }
            }
            if alpha != ONE {
                for i in 1..=m {
                    b[ix(i, k, ldb)] = alpha * b[ix(i, k, ldb)];
                }
            }
        }
    }
    Ok(())
}

/// `ZGEMM` (`BLAS/SRC/zgemm.f:186-478`) for non-transposed operands `'N', 'N'`.
fn zgemm_nn(
    m: usize,
    n: usize,
    k: usize,
    alpha: Cplx,
    a: &[Cplx],
    lda: usize,
    b: &[Cplx],
    ldb: usize,
    beta: Cplx,
    c: &mut [Cplx],
    ldc: usize,
) -> Result<(), LapackError> {
    if lda < m.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGEMM",
            info: 8,
        });
    }
    if ldb < k.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGEMM",
            info: 10,
        });
    }
    if ldc < m.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGEMM",
            info: 13,
        });
    }
    if m == 0 || n == 0 || ((alpha.is_zero() || k == 0) && beta == ONE) {
        return Ok(());
    }
    if alpha.is_zero() {
        for j in 1..=n {
            for i in 1..=m {
                c[ix(i, j, ldc)] = if beta.is_zero() {
                    ZERO
                } else {
                    beta * c[ix(i, j, ldc)]
                };
            }
        }
        return Ok(());
    }
    for j in 1..=n {
        if beta.is_zero() {
            for i in 1..=m {
                c[ix(i, j, ldc)] = ZERO;
            }
        } else if beta != ONE {
            for i in 1..=m {
                c[ix(i, j, ldc)] = beta * c[ix(i, j, ldc)];
            }
        }
        for l in 1..=k {
            let temp = alpha * b[ix(l, j, ldb)];
            for i in 1..=m {
                c[ix(i, j, ldc)] = c[ix(i, j, ldc)] + temp * a[ix(i, l, lda)];
            }
        }
    }
    Ok(())
}

/// `ZGETRF2` (`SRC/zgetrf2.f:160-271`): recursive complex LU factorization
/// with partial pivoting.
///
/// # Errors
///
/// Returns [`LapackError::IllegalArgument`] if `lda < max(1, m)`.
pub fn zgetrf2(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    ipiv: &mut [usize],
) -> Result<usize, LapackError> {
    if lda < m.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGETRF2",
            info: -4,
        });
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let mut info = 0;
    if m == 1 {
        ipiv[0] = 1;
        if a[0].is_zero() {
            info = 1;
        }
    } else if n == 1 {
        let sfmin = dlamch::SFMIN;
        let i = izamax(m, a, 1);
        ipiv[0] = i;
        if a[i - 1].is_zero() {
            info = 1;
        } else {
            if i != 1 {
                a.swap(0, i - 1);
            }
            if spyres_math::hypot(a[0].re, a[0].im) >= sfmin {
                let scale = ONE / a[0];
                zscal(m - 1, scale, &mut a[1..], 1);
            } else {
                let piv = a[0];
                for k in 1..m {
                    a[k] = a[k] / piv;
                }
            }
        }
    } else {
        let n1 = m.min(n) / 2;
        let n2 = n - n1;
        let iinfo = zgetrf2(m, n1, a, lda, ipiv)?;
        if info == 0 && iinfo > 0 {
            info = iinfo;
        }
        zlaswp(n2, &mut a[ix(1, n1 + 1, lda)..], lda, 1, n1, ipiv, 1);
        let l11 = a[..=ix(n1, n1, lda)].to_vec();
        ztrsm(
            b'L',
            b'L',
            b'N',
            b'U',
            n1,
            n2,
            ONE,
            &l11,
            lda,
            &mut a[ix(1, n1 + 1, lda)..],
            lda,
        )?;
        let a21 = a[ix(n1 + 1, 1, lda)..].to_vec();
        let a12 = a[ix(1, n1 + 1, lda)..].to_vec();
        zgemm_nn(
            m - n1,
            n2,
            n1,
            -ONE,
            &a21,
            lda,
            &a12,
            lda,
            ONE,
            &mut a[ix(n1 + 1, n1 + 1, lda)..],
            lda,
        )?;
        let iinfo = zgetrf2(
            m - n1,
            n2,
            &mut a[ix(n1 + 1, n1 + 1, lda)..],
            lda,
            &mut ipiv[n1..],
        )?;
        if info == 0 && iinfo > 0 {
            info = iinfo + n1;
        }
        for p in &mut ipiv[n1..m.min(n)] {
            *p += n1;
        }
        zlaswp(n1, a, lda, n1 + 1, m.min(n), ipiv, 1);
    }
    Ok(info)
}

/// `ZGETRF` (`SRC/zgetrf.f:107-222`): complex LU factorization of an `m x n`
/// column-major matrix `a`, using both unblocked (`zgetrf2`) and blocked paths.
///
/// # Errors
///
/// Returns [`LapackError::IllegalArgument`] if `lda < max(1, m)`.
pub fn zgetrf(
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    ipiv: &mut [usize],
) -> Result<usize, LapackError> {
    if lda < m.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGETRF",
            info: -4,
        });
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    if NB_ZGETRF <= 1 || NB_ZGETRF >= m.min(n) {
        return zgetrf2(m, n, a, lda, ipiv);
    }
    let mut info = 0_usize;
    let mn = m.min(n);
    for j in (1..=mn).step_by(NB_ZGETRF) {
        let jb = (mn - j + 1).min(NB_ZGETRF);
        let iinfo = zgetrf2(
            m - j + 1,
            jb,
            &mut a[ix(j, j, lda)..],
            lda,
            &mut ipiv[(j - 1)..],
        )?;
        if info == 0 && iinfo > 0 {
            info = iinfo + j - 1;
        }
        for i in j..=m.min(j + jb - 1) {
            ipiv[i - 1] += j - 1;
        }
        zlaswp(j - 1, a, lda, j, j + jb - 1, ipiv, 1);
        if j + jb <= n {
            zlaswp(
                n - j - jb + 1,
                &mut a[ix(1, j + jb, lda)..],
                lda,
                j,
                j + jb - 1,
                ipiv,
                1,
            );
            let panel = a[ix(j, j, lda)..].to_vec();
            ztrsm(
                b'L',
                b'L',
                b'N',
                b'U',
                jb,
                n - j - jb + 1,
                ONE,
                &panel,
                lda,
                &mut a[ix(j, j + jb, lda)..],
                lda,
            )?;
            if j + jb <= m {
                let l_sub = a[ix(j + jb, j, lda)..].to_vec();
                let u_sub = a[ix(j, j + jb, lda)..].to_vec();
                zgemm_nn(
                    m - j - jb + 1,
                    n - j - jb + 1,
                    jb,
                    -ONE,
                    &l_sub,
                    lda,
                    &u_sub,
                    lda,
                    ONE,
                    &mut a[ix(j + jb, j + jb, lda)..],
                    lda,
                )?;
            }
        }
    }
    Ok(info)
}

/// `ZGETRS` (`SRC/zgetrs.f:120-222`): solve `op(A) * X = B` from complex LU
/// factors `(a, ipiv)`.
///
/// # Errors
///
/// Returns [`LapackError::IllegalArgument`] on invalid `trans`, `lda`, or
/// `ldb`.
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
    if lda < n.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGETRS",
            info: -5,
        });
    }
    if ldb < n.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGETRS",
            info: -8,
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

/// `ZGBTF2` (`SRC/zgbtf2.f:144-274`): unblocked complex banded LU
/// factorization with partial pivoting on column-major `AB(LDAB, N)`.
///
/// # Errors
///
/// Returns [`LapackError::IllegalArgument`] if `ldab < 2 * kl + ku + 1`.
pub fn zgbtf2(
    m: usize,
    n: usize,
    kl: usize,
    ku: usize,
    ab: &mut [Cplx],
    ldab: usize,
    ipiv: &mut [usize],
) -> Result<usize, LapackError> {
    let kv = ku + kl;
    if ldab < kl + kv + 1 {
        return Err(LapackError::IllegalArgument {
            routine: "ZGBTF2",
            info: -6,
        });
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let mut info = 0_usize;
    for j in (ku + 2)..=kv.min(n) {
        for i in (kv - j + 2)..=kl {
            ab[ix(i, j, ldab)] = ZERO;
        }
    }
    let mut ju = 1_usize;
    for j in 1..=m.min(n) {
        if j + kv <= n {
            for i in 1..=kl {
                ab[ix(i, j + kv, ldab)] = ZERO;
            }
        }
        let km = kl.min(m - j);
        let jp = izamax(km + 1, &ab[ix(kv + 1, j, ldab)..], 1);
        ipiv[j - 1] = jp + j - 1;
        if !ab[ix(kv + jp, j, ldab)].is_zero() {
            ju = ju.max((j + ku + jp - 1).min(n));
            if jp != 1 {
                zswap_in_buf(
                    ab,
                    ju - j + 1,
                    ix(kv + jp, j, ldab),
                    (ldab - 1) as isize,
                    ix(kv + 1, j, ldab),
                    (ldab - 1) as isize,
                );
            }
            if km > 0 {
                let scale = ONE / ab[ix(kv + 1, j, ldab)];
                zscal(km, scale, &mut ab[ix(kv + 2, j, ldab)..], 1);
                if ju > j {
                    zgeru_in_ab(
                        ab,
                        km,
                        ju - j,
                        -ONE,
                        ix(kv + 2, j, ldab),
                        ix(kv, j + 1, ldab),
                        (ldab - 1) as isize,
                        ix(kv + 1, j + 1, ldab),
                        ldab - 1,
                    );
                }
            }
        } else if info == 0 {
            info = j;
        }
    }
    Ok(info)
}

/// `ZGBTRF` (`SRC/zgbtrf.f:143-514`): blocked/unblocked complex banded LU
/// factorization with partial pivoting on column-major `AB(LDAB, N)`.
///
/// # Errors
///
/// Returns [`LapackError::IllegalArgument`] if `ldab < 2 * kl + ku + 1`.
pub fn zgbtrf(
    m: usize,
    n: usize,
    kl: usize,
    ku: usize,
    ab: &mut [Cplx],
    ldab: usize,
    ipiv: &mut [usize],
) -> Result<usize, LapackError> {
    const NBMAX: usize = 64;
    const LDWORK: usize = NBMAX + 1;

    let kv = ku + kl;
    if ldab < kl + kv + 1 {
        return Err(LapackError::IllegalArgument {
            routine: "ZGBTRF",
            info: -6,
        });
    }
    if m == 0 || n == 0 {
        return Ok(0);
    }
    // `ILAENV(1, 'ZGBTRF', ...)` (`SRC/ilaenv.f:433-448`): 1 if ku <= 64, else 32.
    let nb = if ku <= 64 { 1 } else { 32 }.min(NBMAX);
    if nb <= 1 || nb > kl {
        return zgbtf2(m, n, kl, ku, ab, ldab, ipiv);
    }

    let mut work13 = vec![ZERO; LDWORK * NBMAX];
    let mut work31 = vec![ZERO; LDWORK * NBMAX];
    let mut info = 0_usize;

    for j in (ku + 2)..=kv.min(n) {
        for i in (kv - j + 2)..=kl {
            ab[ix(i, j, ldab)] = ZERO;
        }
    }
    let mut ju = 1_usize;
    let mn = m.min(n);

    for j in (1..=mn).step_by(nb) {
        let jb = nb.min(mn - j + 1);
        // `I2 = MIN(KL-JB, M-J-JB+1)`, `I3 = MIN(JB, M-J-KL+1)`
        // (Reference LAPACK 3.12.0 (MESA SDK) `SRC/zgbtrf.f:281-282`) are
        // signed and may be zero or negative; every consumer tests `> 0`
        // (`:352`, `:401`, `:411`, `:439`, `:449`, `:503`), so the `usize`
        // copies clamp at zero (#1968).
        let (ji, jbi, kli) = (j as isize, jb as isize, kl as isize);
        let i2s = (kli - jbi).min(m as isize - ji - jbi + 1);
        let i3s = jbi.min(m as isize - ji - kli + 1);
        let i2 = i2s.max(0) as usize;
        let i3 = i3s.max(0) as usize;

        for jj in j..(j + jb) {
            if jj + kv <= n {
                for i in 1..=kl {
                    ab[ix(i, jj + kv, ldab)] = ZERO;
                }
            }
            let km = kl.min(m - jj);
            let jp = izamax(km + 1, &ab[ix(kv + 1, jj, ldab)..], 1);
            ipiv[jj - 1] = jp + jj - j;
            if !ab[ix(kv + jp, jj, ldab)].is_zero() {
                ju = ju.max((jj + ku + jp - 1).min(n));
                if jp != 1 {
                    if jp + jj - 1 < j + kl {
                        zswap_in_buf(
                            ab,
                            jb,
                            ix(kv + 1 + jj - j, j, ldab),
                            (ldab - 1) as isize,
                            ix(kv + jp + jj - j, j, ldab),
                            (ldab - 1) as isize,
                        );
                    } else {
                        let ab_off = ix(kv + 1 + jj - j, j, ldab);
                        let w_off = ix(jp + jj - j - kl, 1, LDWORK);
                        zswap(
                            jj - j,
                            &mut ab[ab_off..],
                            (ldab - 1) as isize,
                            &mut work31[w_off..],
                            LDWORK as isize,
                        );
                        zswap_in_buf(
                            ab,
                            j + jb - jj,
                            ix(kv + 1, jj, ldab),
                            (ldab - 1) as isize,
                            ix(kv + jp, jj, ldab),
                            (ldab - 1) as isize,
                        );
                    }
                }
                let scale = ONE / ab[ix(kv + 1, jj, ldab)];
                zscal(km, scale, &mut ab[ix(kv + 2, jj, ldab)..], 1);
                let jm = ju.min(j + jb - 1);
                if jm > jj {
                    zgeru_in_ab(
                        ab,
                        km,
                        jm - jj,
                        -ONE,
                        ix(kv + 2, jj, ldab),
                        ix(kv, jj + 1, ldab),
                        (ldab - 1) as isize,
                        ix(kv + 1, jj + 1, ldab),
                        ldab - 1,
                    );
                }
            } else if info == 0 {
                info = jj;
            }
            // `NW = MIN(JJ-J+1, I3)` (`zgbtrf.f:351`), skipped unless
            // `NW > 0` (`:352`).
            let nw = (jj - j + 1).min(i3);
            if nw > 0 {
                let src = &ab[ix(kv + kl + 1 - jj + j, jj, ldab)..];
                zcopy(nw, src, 1, &mut work31[ix(1, jj - j + 1, LDWORK)..], 1);
            }
        }

        if j + jb <= n {
            // `J2 = MIN(JU-J+1, KV) - JB`, `J3 = MAX(0, JU-J-KV+1)`
            // (`zgbtrf.f:360-361`): `J2` is negative when zero pivots
            // leave `JU` short of the block, and upstream then skips every
            // `J2 > 0` branch (`:393`) (#1968).
            let jui = ju as isize;
            let j2s = (jui - ji + 1).min(kv as isize) - jbi;
            let j3s = (jui - ji - kv as isize + 1).max(0);
            let j2 = j2s.max(0) as usize;
            let j3 = j3s as usize;
            if j2 > 0 {
                zlaswp(
                    j2,
                    &mut ab[ix(kv + 1 - jb, j + jb, ldab)..],
                    ldab - 1,
                    1,
                    jb,
                    &ipiv[(j - 1)..],
                    1,
                );
            }
            for i in j..(j + jb) {
                ipiv[i - 1] += j - 1;
            }
            // `K2 = J-1+JB+J2` (`zgbtrf.f:378`) is read only when
            // `J3 > 0`, which implies `J2 = KV - JB >= 0`, so the clamped
            // `j2` is exact.
            let k2 = j - 1 + jb + j2;
            for i in 1..=j3 {
                let jj = k2 + i;
                for ii in (j + i - 1)..(j + jb) {
                    let ip = ipiv[ii - 1];
                    if ip != ii {
                        ab.swap(
                            ix(kv + 1 + ii - jj, jj, ldab),
                            ix(kv + 1 + ip - jj, jj, ldab),
                        );
                    }
                }
            }
            if j2 > 0 {
                let diag_blk = ab[ix(kv + 1, j, ldab)..].to_vec();
                ztrsm(
                    b'L',
                    b'L',
                    b'N',
                    b'U',
                    jb,
                    j2,
                    ONE,
                    &diag_blk,
                    ldab - 1,
                    &mut ab[ix(kv + 1 - jb, j + jb, ldab)..],
                    ldab - 1,
                )?;
                if i2 > 0 {
                    let l21 = ab[ix(kv + 1 + jb, j, ldab)..].to_vec();
                    let u12 = ab[ix(kv + 1 - jb, j + jb, ldab)..].to_vec();
                    zgemm_nn(
                        i2,
                        j2,
                        jb,
                        -ONE,
                        &l21,
                        ldab - 1,
                        &u12,
                        ldab - 1,
                        ONE,
                        &mut ab[ix(kv + 1, j + jb, ldab)..],
                        ldab - 1,
                    )?;
                }
                if i3 > 0 {
                    let u12 = ab[ix(kv + 1 - jb, j + jb, ldab)..].to_vec();
                    zgemm_nn(
                        i3,
                        j2,
                        jb,
                        -ONE,
                        &work31,
                        LDWORK,
                        &u12,
                        ldab - 1,
                        ONE,
                        &mut ab[ix(kv + kl + 1 - jb, j + jb, ldab)..],
                        ldab - 1,
                    )?;
                }
            }
            if j3 > 0 {
                for jj in 1..=j3 {
                    for ii in jj..=jb {
                        work13[ix(ii, jj, LDWORK)] =
                            ab[ix(ii - jj + 1, jj + j + kv - 1, ldab)];
                    }
                }
                let diag_blk = ab[ix(kv + 1, j, ldab)..].to_vec();
                ztrsm(
                    b'L',
                    b'L',
                    b'N',
                    b'U',
                    jb,
                    j3,
                    ONE,
                    &diag_blk,
                    ldab - 1,
                    &mut work13,
                    LDWORK,
                )?;
                if i2 > 0 {
                    let l21 = ab[ix(kv + 1 + jb, j, ldab)..].to_vec();
                    zgemm_nn(
                        i2,
                        j3,
                        jb,
                        -ONE,
                        &l21,
                        ldab - 1,
                        &work13,
                        LDWORK,
                        ONE,
                        &mut ab[ix(1 + jb, j + kv, ldab)..],
                        ldab - 1,
                    )?;
                }
                if i3 > 0 {
                    zgemm_nn(
                        i3,
                        j3,
                        jb,
                        -ONE,
                        &work31,
                        LDWORK,
                        &work13,
                        LDWORK,
                        ONE,
                        &mut ab[ix(1 + kl, j + kv, ldab)..],
                        ldab - 1,
                    )?;
                }
                for jj in 1..=j3 {
                    for ii in jj..=jb {
                        ab[ix(ii - jj + 1, jj + j + kv - 1, ldab)] =
                            work13[ix(ii, jj, LDWORK)];
                    }
                }
            }
        } else {
            for i in j..(j + jb) {
                ipiv[i - 1] += j - 1;
            }
        }

        for jj in (j..(j + jb)).rev() {
            let jp = ipiv[jj - 1] + 1 - jj;
            if jp != 1 {
                if jp + jj - 1 < j + kl {
                    zswap_in_buf(
                        ab,
                        jj - j,
                        ix(kv + 1 + jj - j, j, ldab),
                        (ldab - 1) as isize,
                        ix(kv + jp + jj - j, j, ldab),
                        (ldab - 1) as isize,
                    );
                } else {
                    let ab_off = ix(kv + 1 + jj - j, j, ldab);
                    let w_off = ix(jp + jj - j - kl, 1, LDWORK);
                    zswap(
                        jj - j,
                        &mut ab[ab_off..],
                        (ldab - 1) as isize,
                        &mut work31[w_off..],
                        LDWORK as isize,
                    );
                }
            }
            let nw = i3.min(jj - j + 1);
            if nw > 0 {
                let dst = &mut ab[ix(kv + kl + 1 - jj + j, jj, ldab)..];
                zcopy(nw, &work31[ix(1, jj - j + 1, LDWORK)..], 1, dst, 1);
            }
        }
    }
    Ok(info)
}

/// `ZGBTRS` (`SRC/zgbtrs.f:136-294`): solve `A * X = B` (`trans = 'N'`) from
/// complex banded LU factors `(ab, ipiv)`.
///
/// # Errors
///
/// Returns [`LapackError::IllegalArgument`] for invalid `trans`, `ldab`, or
/// `ldb`. `'T'`/`'C'` follow `zgbtrs.f:237-289`.
pub fn zgbtrs(
    trans: u8,
    n: usize,
    kl: usize,
    ku: usize,
    nrhs: usize,
    ab: &[Cplx],
    ldab: usize,
    ipiv: &[usize],
    b: &mut [Cplx],
    ldb: usize,
) -> Result<(), LapackError> {
    let notran = lsame(trans, b'N');
    if !notran && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return Err(LapackError::IllegalArgument {
            routine: "ZGBTRS",
            info: -1,
        });
    }
    if ldab < 2 * kl + ku + 1 {
        return Err(LapackError::IllegalArgument {
            routine: "ZGBTRS",
            info: -7,
        });
    }
    if ldb < n.max(1) {
        return Err(LapackError::IllegalArgument {
            routine: "ZGBTRS",
            info: -10,
        });
    }
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    let kd = ku + kl + 1;
    let lnoti = kl > 0;
    if notran {
        if lnoti {
            for j in 1..n {
                let lm = kl.min(n - j);
                let l = ipiv[j - 1];
                if l != j {
                    zswap_in_buf(
                        b,
                        nrhs,
                        ix(l, 1, ldb),
                        ldb as isize,
                        ix(j, 1, ldb),
                        ldb as isize,
                    );
                }
                let row_j = b[ix(j, 1, ldb)..].to_vec();
                zgeru(
                    lm,
                    nrhs,
                    -ONE,
                    &ab[ix(kd + 1, j, ldab)..],
                    1,
                    &row_j,
                    ldb as isize,
                    &mut b[ix(j + 1, 1, ldb)..],
                    ldb,
                )?;
            }
        }
        for i in 1..=nrhs {
            ztbsv(
                b'U',
                b'N',
                b'N',
                n,
                kl + ku,
                ab,
                ldab,
                &mut b[ix(1, i, ldb)..],
            )?;
        }
        Ok(())
    } else {
        // zgbtrs.f:237-289: solve A**T * X = B ('T') or A**H * X = B ('C').
        let conj = !lsame(trans, b'T');
        for i in 1..=nrhs {
            ztbsv(
                b'U',
                if conj { b'C' } else { b'T' },
                b'N',
                n,
                kl + ku,
                ab,
                ldab,
                &mut b[ix(1, i, ldb)..],
            )?;
        }
        if lnoti {
            for j in (1..n).rev() {
                let lm = kl.min(n - j);
                if conj {
                    // ZLACGV( NRHS, B( J, 1 ), LDB )
                    for c in 1..=nrhs {
                        b[ix(j, c, ldb)] = b[ix(j, c, ldb)].conj();
                    }
                }
                // ZGEMV( 'T'/'C', LM, NRHS, -ONE, B( J+1, 1 ), LDB,
                //        AB( KD+1, J ), 1, ONE, B( J, 1 ), LDB )
                // (zgemv.f:300-311 with INCX = 1, BETA = ONE); the read-only
                // A = B(J+1:J+LM, :) lies in rows other than Y = B(J, :).
                for c in 1..=nrhs {
                    let mut temp = ZERO;
                    for r in 1..=lm {
                        let aij = b[ix(j + r, c, ldb)];
                        let aij = if conj { aij.conj() } else { aij };
                        temp = temp + aij * ab[ix(kd + r, j, ldab)];
                    }
                    b[ix(j, c, ldb)] = b[ix(j, c, ldb)] + (-ONE) * temp;
                }
                if conj {
                    for c in 1..=nrhs {
                        b[ix(j, c, ldb)] = b[ix(j, c, ldb)].conj();
                    }
                }
                let l = ipiv[j - 1];
                if l != j {
                    zswap_in_buf(
                        b,
                        nrhs,
                        ix(l, 1, ldb),
                        ldb as isize,
                        ix(j, 1, ldb),
                        ldb as isize,
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zgetrf_and_zgetrs_smoke() {
        let mut a = vec![
            Cplx::new(2.0, 1.0),
            Cplx::new(1.0, 0.0),
            Cplx::new(0.0, -1.0),
            Cplx::new(3.0, -2.0),
        ];
        let a_orig = a.clone();
        let mut ipiv = vec![0_usize; 2];
        assert_eq!(zgetrf(2, 2, &mut a, 2, &mut ipiv).expect("zgetrf"), 0);
        let x = [Cplx::new(1.0, 2.0), Cplx::new(-1.0, 0.5)];
        let mut b = vec![
            a_orig[0] * x[0] + a_orig[2] * x[1],
            a_orig[1] * x[0] + a_orig[3] * x[1],
        ];
        zgetrs(b'N', 2, 1, &a, 2, &ipiv, &mut b, 2).expect("zgetrs");
        assert!((b[0].re - x[0].re).abs() < 1e-13);
        assert!((b[0].im - x[0].im).abs() < 1e-13);
        assert!((b[1].re - x[1].re).abs() < 1e-13);
        assert!((b[1].im - x[1].im).abs() < 1e-13);
    }

    #[test]
    fn zgbtrf_and_zgbtrs_smoke() {
        let n = 3;
        let kl = 1;
        let ku = 1;
        let ldab = 2 * kl + ku + 1;
        let kv = kl + ku;
        let mut ab = vec![ZERO; ldab * n];
        // Dense matrix:
        // [4+i, -1, 0; 1, 5-i, 2i; 0, -i, 6+2i]
        let dense = [
            Cplx::new(4.0, 1.0),
            Cplx::new(1.0, 0.0),
            ZERO,
            Cplx::new(-1.0, 0.0),
            Cplx::new(5.0, -1.0),
            Cplx::new(0.0, -1.0),
            ZERO,
            Cplx::new(0.0, 2.0),
            Cplx::new(6.0, 2.0),
        ];
        for j in 1..=n {
            for i in j.saturating_sub(ku).max(1)..=(j + kl).min(n) {
                ab[ix(kv + 1 + i - j, j, ldab)] = dense[(i - 1) + (j - 1) * n];
            }
        }
        let mut ipiv = vec![0_usize; n];
        assert_eq!(
            zgbtrf(n, n, kl, ku, &mut ab, ldab, &mut ipiv).expect("zgbtrf"),
            0
        );
        let x = [
            Cplx::new(1.0, -1.0),
            Cplx::new(2.0, 0.5),
            Cplx::new(-0.5, 1.5),
        ];
        let mut b = vec![ZERO; n];
        for i in 0..n {
            for j in 0..n {
                b[i] = b[i] + dense[i + j * n] * x[j];
            }
        }
        zgbtrs(b'N', n, kl, ku, 1, &ab, ldab, &ipiv, &mut b, n)
            .expect("zgbtrs");
        for i in 0..n {
            assert!((b[i].re - x[i].re).abs() < 1e-13);
            assert!((b[i].im - x[i].im).abs() < 1e-13);
        }
    }
}
