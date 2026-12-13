// SPDX-License-Identifier: GPL-3.0-only
//! The two element types of GYRE's `${T}$` templates: `real(RD)` (`rt`
//! instances) and `complex(RD)` (`ct` instances), with their extended types
//! (`ext_rt`, `ext_ct`) and the LAPACK routines each instance calls.
//!
//! Every operation is the one gfortran 15.2.0 emits for that instance: for
//! `complex(RD)`, mixed real/complex operands widen the real one to
//! `(r, +0)` and keep the full complex operation (see
//! [`crate::fcomplex`]), and `abs` is GYRE `math_m`'s CRMATH `abs`.

use std::fmt::Debug;

use crate::crmath::abs_c;
use crate::ext_complex::{self, ExtC};
use crate::ext_real::{self, ExtR};
use crate::fcomplex::Cplx;
use crate::lapack::{
    aux, blas, gtsv, lu, svd, zaux, zblas, zlu, zsvd, LapackError,
};
use crate::{GyreError, GyreNumError};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};
use spyres_mtx::zlapack_unwired as zlapack;

/// An element type of GYRE's templated matrices.
pub trait Scalar: Copy + Debug + PartialEq {
    /// The matching extended-exponent type.
    type Ext: Copy + Debug;

    /// `0._RD` in this type.
    fn zero() -> Self;
    /// `1._RD` in this type.
    fn one() -> Self;
    /// `T(r)`: a real constant or real-valued expression in this type.
    fn from_r(r: f64) -> Self;
    /// `a + b`.
    #[must_use]
    fn add(self, b: Self) -> Self;
    /// `a - b`.
    #[must_use]
    fn sub(self, b: Self) -> Self;
    /// `a*b`.
    #[must_use]
    fn mul(self, b: Self) -> Self;
    /// `-a`.
    #[must_use]
    fn neg(self) -> Self;
    /// `r*a` with `r` real.
    fn real_mul(r: f64, a: Self) -> Self;
    /// `a/r` with `r` real.
    #[must_use]
    fn div_r(self, r: f64) -> Self;
    /// `a/b` (Smith's method for complex values, [`crate::fcomplex`]).
    #[must_use]
    fn div(self, b: Self) -> Self;
    /// GYRE `math_m` `abs` (CRMATH `abs` for complex values).
    fn abs_m(self) -> f64;
    /// `CONJG` (identity for reals).
    #[must_use]
    fn conj(self) -> Self;

    /// `ext_T(a)`.
    fn ext(self) -> Self::Ext;
    /// `ext_T(r)` for a real `r`.
    fn ext_r(r: f64) -> Self::Ext;
    /// `x*y` of extended values.
    fn ext_mul(x: Self::Ext, y: Self::Ext) -> Self::Ext;
    /// `-x`.
    fn ext_neg(x: Self::Ext) -> Self::Ext;
    /// `product(x)`.
    fn ext_product(x: &[Self::Ext]) -> Self::Ext;

    /// `XGETRF(m, n, A, lda, ipiv, info)`.
    ///
    /// # Errors
    ///
    /// LAPACK argument errors.
    fn getrf(
        m: usize,
        n: usize,
        a: &mut [Self],
        lda: usize,
        ipiv: &mut [usize],
    ) -> Result<usize, LapackError>;
    /// `XLASWP_inplace(n, A, lda, k1, k2, ipiv, 1)`.
    fn laswp(
        n: usize,
        a: &mut [Self],
        lda: usize,
        k1: usize,
        k2: usize,
        ipiv: &[usize],
    );
    /// `XTRSM_inplace('L', uplo, 'N', diag, m, n, ONE, A, lda, B, ldb)`.
    ///
    /// # Errors
    ///
    /// LAPACK argument errors.
    #[allow(clippy::too_many_arguments)]
    fn trsm_l(
        uplo: u8,
        diag: u8,
        m: usize,
        n: usize,
        a: &[Self],
        lda: usize,
        b: &mut [Self],
        ldb: usize,
    ) -> Result<(), LapackError>;
    /// `XGEMM_inplace('N', 'N', m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)`.
    ///
    /// # Errors
    ///
    /// LAPACK argument errors.
    #[allow(clippy::too_many_arguments)]
    fn gemm_nn(
        m: usize,
        n: usize,
        k: usize,
        alpha: Self,
        a: &[Self],
        lda: usize,
        b: &[Self],
        ldb: usize,
        beta: Self,
        c: &mut [Self],
        ldc: usize,
    ) -> Result<(), LapackError>;
    /// `XGEMV_inplace('N', m, n, alpha, A, lda, x, 1, beta, y, 1)`.
    ///
    /// # Errors
    ///
    /// LAPACK argument errors.
    #[allow(clippy::too_many_arguments)]
    fn gemv_n(
        m: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        lda: usize,
        x: &[Self],
        beta: Self,
        y: &mut [Self],
    ) -> Result<(), LapackError>;
    /// `XGTSV(n, 1, L, D, U, B, n, info)`; returns `INFO`.
    fn gtsv(
        n: usize,
        dl: &mut [Self],
        d: &mut [Self],
        du: &mut [Self],
        b: &mut [Self],
    ) -> usize;
    /// `MATMUL(A, B)` for `A (m x k)` and `B (k x n)`.
    ///
    /// # Errors
    ///
    /// [`GyreNumError::MatmulLibraryPath`] beyond the inline limit.
    fn matmul(
        a: &[Self],
        b: &[Self],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<Self>, GyreNumError>;
    /// `MATMUL(A, x)` for `A (m x k)` and a vector `x`, always inlined
    /// ([`crate::matmul`]).
    fn matvec(a: &[Self], x: &[Self], m: usize, k: usize) -> Vec<Self>;
    /// `linear_solve(A, B)` (`linalg_m.fypp:448-493`, `XGESVX('E', 'N', ...)`)
    /// for a square `A (n x n)` and `B (n x nrhs)`; returns `X`.
    ///
    /// # Errors
    ///
    /// LAPACK errors; non-zero `INFO` (`ASSERT`).
    fn linear_solve(
        n: usize,
        nrhs: usize,
        a: &[Self],
        b: &[Self],
    ) -> Result<Vec<Self>, GyreError>;
    /// `magnus_diff_t%build` from the slope matrix `dOmega`
    /// (`magnus_diff_m.fypp:145-256`): `(E_l, E_r, scl)`.
    ///
    /// # Errors
    ///
    /// Eigendecomposition errors.
    #[allow(clippy::type_complexity)]
    fn magnus_build(
        n_e: usize,
        dx: f64,
        domega: &mut [Self],
    ) -> Result<(Vec<Self>, Vec<Self>, Self::Ext), GyreError>;
    /// `sing_decompose(A, sigma, U, V_H)` (`matrix/linalg_m.fypp:703-768`)
    /// of a square column-major `n x n` matrix `a` (overwritten): `XGESVD('A',
    /// 'A', ...)` with `SIZE(work) = 5n` (real) or `3n` (complex, with
    /// `rwork(5n)`), then `@:ASSERT(info == 0, ...)`.
    ///
    /// # Errors
    ///
    /// LAPACK errors; [`GyreError::LapackInfo`] for a non-zero `info`.
    fn sing_decompose(
        n: usize,
        a: &mut [Self],
    ) -> Result<SingDecomp<Self>, GyreError>;
    /// `XGBTRF(m, n, kl, ku, AB, ldab, ipiv, info)` (LAPACK 3.12.0
    /// `DGBTRF`/`ZGBTRF` on column-major `AB(ldab, n)`): returns `INFO`.
    ///
    /// # Errors
    ///
    /// LAPACK argument errors (`XERBLA` stops).
    #[allow(clippy::too_many_arguments)]
    fn gbtrf(
        m: usize,
        n: usize,
        kl: usize,
        ku: usize,
        ab: &mut [Self],
        ldab: usize,
        ipiv: &mut [usize],
    ) -> Result<usize, GyreError>;
    /// `XGBTRS('N', n, kl, ku, nrhs, AB, ldab, ipiv, B, ldb, info)` (LAPACK
    /// 3.12.0 `DGBTRS`/`ZGBTRS`).
    ///
    /// # Errors
    ///
    /// LAPACK argument errors (`XERBLA` stops).
    #[allow(clippy::too_many_arguments)]
    fn gbtrs_n(
        n: usize,
        kl: usize,
        ku: usize,
        nrhs: usize,
        ab: &[Self],
        ldab: usize,
        ipiv: &[usize],
        b: &mut [Self],
        ldb: usize,
    ) -> Result<(), GyreError>;
}

/// Outputs of [`Scalar::sing_decompose`].
#[derive(Debug, Clone, PartialEq)]
pub struct SingDecomp<T> {
    /// Singular values `sigma(1..n)`, decreasing.
    pub sigma: Vec<f64>,
    /// Left singular vectors `U(n, n)`, column-major.
    pub u: Vec<T>,
    /// Conjugate-transposed right singular vectors `V_H(n, n)`,
    /// column-major.
    pub v_h: Vec<T>,
}

fn gesvd_info(info: usize) -> Result<(), GyreError> {
    if info == 0 {
        Ok(())
    } else {
        Err(GyreError::LapackInfo {
            routine: "XGESVD",
            info: i64::try_from(info).unwrap_or(i64::MAX),
        })
    }
}

impl Scalar for f64 {
    type Ext = ExtR;

    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_r(r: f64) -> Self {
        r
    }
    // Real arithmetic in text order through the x86 NaN helpers, so a NaN
    // created or met here has MESA's x86_64 bits on every host (#1606).
    fn add(self, b: Self) -> Self {
        f_add_mesa(self, b)
    }
    fn sub(self, b: Self) -> Self {
        f_sub_mesa(self, b)
    }
    fn mul(self, b: Self) -> Self {
        f_mul_mesa(self, b)
    }
    fn neg(self) -> Self {
        -self
    }
    fn real_mul(r: f64, a: Self) -> Self {
        f_mul_mesa(r, a)
    }
    fn div_r(self, r: f64) -> Self {
        f_div_mesa(self, r)
    }
    fn div(self, b: Self) -> Self {
        f_div_mesa(self, b)
    }
    fn abs_m(self) -> f64 {
        self.abs()
    }
    fn conj(self) -> Self {
        self
    }
    fn ext(self) -> ExtR {
        ExtR::from_real(self)
    }
    fn ext_r(r: f64) -> ExtR {
        ExtR::from_real(r)
    }
    fn ext_mul(x: ExtR, y: ExtR) -> ExtR {
        x.times(y)
    }
    fn ext_neg(x: ExtR) -> ExtR {
        x.negate()
    }
    fn ext_product(x: &[ExtR]) -> ExtR {
        ext_real::product(x)
    }
    fn getrf(
        m: usize,
        n: usize,
        a: &mut [Self],
        lda: usize,
        ipiv: &mut [usize],
    ) -> Result<usize, LapackError> {
        lu::dgetrf(m, n, a, lda, ipiv)
    }
    fn laswp(
        n: usize,
        a: &mut [Self],
        lda: usize,
        k1: usize,
        k2: usize,
        ipiv: &[usize],
    ) {
        aux::dlaswp(n, a, lda, k1, k2, ipiv, 1);
    }
    fn trsm_l(
        uplo: u8,
        diag: u8,
        m: usize,
        n: usize,
        a: &[Self],
        lda: usize,
        b: &mut [Self],
        ldb: usize,
    ) -> Result<(), LapackError> {
        blas::dtrsm(b'L', uplo, b'N', diag, m, n, 1.0, a, lda, b, ldb)
    }
    fn gemm_nn(
        m: usize,
        n: usize,
        k: usize,
        alpha: Self,
        a: &[Self],
        lda: usize,
        b: &[Self],
        ldb: usize,
        beta: Self,
        c: &mut [Self],
        ldc: usize,
    ) -> Result<(), LapackError> {
        blas::dgemm(b'N', b'N', m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }
    fn gemv_n(
        m: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        lda: usize,
        x: &[Self],
        beta: Self,
        y: &mut [Self],
    ) -> Result<(), LapackError> {
        blas::dgemv(b'N', m, n, alpha, a, lda, x, 1, beta, y, 1)
    }
    fn gtsv(
        n: usize,
        dl: &mut [Self],
        d: &mut [Self],
        du: &mut [Self],
        b: &mut [Self],
    ) -> usize {
        gtsv::dgtsv(n, dl, d, du, b)
    }

    fn matmul(
        a: &[Self],
        b: &[Self],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<Self>, GyreNumError> {
        crate::matmul::matmul_rr(a, b, m, k, n)
    }
    fn matvec(a: &[Self], x: &[Self], m: usize, k: usize) -> Vec<Self> {
        crate::matmul::matvec_r(a, x, m, k)
    }
    fn linear_solve(
        n: usize,
        nrhs: usize,
        a: &[Self],
        b: &[Self],
    ) -> Result<Vec<Self>, GyreError> {
        // linear_solve_mat_r_ (linalg_m.fypp:448-493)
        let mut a_ = a.to_vec();
        let mut b_ = b.to_vec();
        let mut af = vec![0.0_f64; n * n];
        let mut ipiv = vec![0usize; n];
        let mut x = vec![0.0_f64; n * nrhs];
        let o = lu::dgesvx(
            b'E',
            b'N',
            n,
            nrhs,
            &mut a_,
            &mut af,
            &mut ipiv,
            b'N',
            &[],
            &[],
            &mut b_,
            &mut x,
        )?;
        if o.info != 0 {
            return Err(GyreError::LapackInfo {
                routine: "XGESVX",
                info: i64::try_from(o.info).unwrap_or(i64::MAX),
            });
        }
        Ok(x)
    }
    fn magnus_build(
        n_e: usize,
        dx: f64,
        domega: &mut [Self],
    ) -> Result<(Vec<Self>, Vec<Self>, ExtR), GyreError> {
        crate::magnus::magnus_build_r(n_e, dx, domega)
    }
    fn sing_decompose(
        n: usize,
        a: &mut [Self],
    ) -> Result<SingDecomp<Self>, GyreError> {
        // sing_decompose_r_ (linalg_m.fypp:724-725)
        let mut u = vec![0.0; n * n];
        let mut v_h = vec![0.0; n * n];
        let o = svd::dgesvd(n, n, a, &mut u, &mut v_h, 5 * n)?;
        gesvd_info(o.info)?;
        Ok(SingDecomp { sigma: o.s, u, v_h })
    }
    fn gbtrf(
        m: usize,
        n: usize,
        kl: usize,
        ku: usize,
        ab: &mut [Self],
        ldab: usize,
        ipiv: &mut [usize],
    ) -> Result<usize, GyreError> {
        spyres_mtx::mtx_decsol_unwired::dgbtrf_col(m, n, kl, ku, ab, ldab, ipiv)
            .map_err(|_| GyreError::Assert("illegal DGBTRF argument (XERBLA)"))
    }
    fn gbtrs_n(
        n: usize,
        kl: usize,
        ku: usize,
        nrhs: usize,
        ab: &[Self],
        ldab: usize,
        ipiv: &[usize],
        b: &mut [Self],
        ldb: usize,
    ) -> Result<(), GyreError> {
        spyres_mtx::mtx_decsol_unwired::dgbtrs_col_notrans(
            n, kl, ku, nrhs, ab, ldab, ipiv, b, ldb,
        )
        .map_err(|_| GyreError::Assert("illegal DGBTRS argument (XERBLA)"))
    }
}

impl Scalar for Cplx {
    type Ext = ExtC;

    fn zero() -> Self {
        Self::new(0.0, 0.0)
    }
    fn one() -> Self {
        Self::new(1.0, 0.0)
    }
    fn from_r(r: f64) -> Self {
        Self::from_real(r)
    }
    fn add(self, b: Self) -> Self {
        self + b
    }
    fn sub(self, b: Self) -> Self {
        self - b
    }
    fn mul(self, b: Self) -> Self {
        self * b
    }
    fn neg(self) -> Self {
        -self
    }
    fn real_mul(r: f64, a: Self) -> Self {
        Self::real_mul(r, a)
    }
    fn div_r(self, r: f64) -> Self {
        self.div_real(r)
    }
    fn div(self, b: Self) -> Self {
        self / b
    }
    fn abs_m(self) -> f64 {
        abs_c(self)
    }
    fn conj(self) -> Self {
        Self::conj(self)
    }
    fn ext(self) -> ExtC {
        ExtC::from_cplx(self)
    }
    fn ext_r(r: f64) -> ExtC {
        ExtC::from_real(r)
    }
    fn ext_mul(x: ExtC, y: ExtC) -> ExtC {
        x.times(y)
    }
    fn ext_neg(x: ExtC) -> ExtC {
        x.negate()
    }
    fn ext_product(x: &[ExtC]) -> ExtC {
        ext_complex::product(x)
    }
    fn getrf(
        m: usize,
        n: usize,
        a: &mut [Self],
        lda: usize,
        ipiv: &mut [usize],
    ) -> Result<usize, LapackError> {
        zlu::zgetrf(m, n, a, lda, ipiv)
    }
    fn laswp(
        n: usize,
        a: &mut [Self],
        lda: usize,
        k1: usize,
        k2: usize,
        ipiv: &[usize],
    ) {
        zaux::zlaswp(n, a, lda, k1, k2, ipiv, 1);
    }
    fn trsm_l(
        uplo: u8,
        diag: u8,
        m: usize,
        n: usize,
        a: &[Self],
        lda: usize,
        b: &mut [Self],
        ldb: usize,
    ) -> Result<(), LapackError> {
        zblas::ztrsm(b'L', uplo, b'N', diag, m, n, Self::one(), a, lda, b, ldb)
    }
    fn gemm_nn(
        m: usize,
        n: usize,
        k: usize,
        alpha: Self,
        a: &[Self],
        lda: usize,
        b: &[Self],
        ldb: usize,
        beta: Self,
        c: &mut [Self],
        ldc: usize,
    ) -> Result<(), LapackError> {
        zblas::zgemm(b'N', b'N', m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
    }
    fn gemv_n(
        m: usize,
        n: usize,
        alpha: Self,
        a: &[Self],
        lda: usize,
        x: &[Self],
        beta: Self,
        y: &mut [Self],
    ) -> Result<(), LapackError> {
        zblas::zgemv(b'N', m, n, alpha, a, lda, x, 1, beta, y, 1)
    }
    fn gtsv(
        n: usize,
        dl: &mut [Self],
        d: &mut [Self],
        du: &mut [Self],
        b: &mut [Self],
    ) -> usize {
        gtsv::zgtsv(n, dl, d, du, b)
    }

    fn matmul(
        a: &[Self],
        b: &[Self],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<Self>, GyreNumError> {
        crate::matmul::matmul_cc(a, b, m, k, n)
    }
    fn matvec(a: &[Self], x: &[Self], m: usize, k: usize) -> Vec<Self> {
        crate::matmul::matvec_c(a, x, m, k)
    }
    fn linear_solve(
        n: usize,
        nrhs: usize,
        a: &[Self],
        b: &[Self],
    ) -> Result<Vec<Self>, GyreError> {
        // linear_solve_mat_c_ (linalg_m.fypp:448-493)
        let mut a_ = a.to_vec();
        let mut b_ = b.to_vec();
        let mut af = vec![Cplx::new(0.0, 0.0); n * n];
        let mut ipiv = vec![0usize; n];
        let mut x = vec![Cplx::new(0.0, 0.0); n * nrhs];
        let mut equed = b'N';
        let mut r = vec![0.0_f64; n];
        let mut c = vec![0.0_f64; n];
        let o = crate::lapack::zgesvx::zgesvx(
            b'E', b'N', n, nrhs, &mut a_, &mut af, &mut ipiv, &mut equed,
            &mut r, &mut c, &mut b_, &mut x,
        )?;
        if o.info != 0 {
            return Err(GyreError::LapackInfo {
                routine: "XGESVX",
                info: i64::try_from(o.info).unwrap_or(i64::MAX),
            });
        }
        Ok(x)
    }
    fn magnus_build(
        n_e: usize,
        dx: f64,
        domega: &mut [Self],
    ) -> Result<(Vec<Self>, Vec<Self>, ExtC), GyreError> {
        crate::magnus::magnus_build_c(n_e, dx, domega)
    }
    fn sing_decompose(
        n: usize,
        a: &mut [Self],
    ) -> Result<SingDecomp<Self>, GyreError> {
        // sing_decompose_c_ (linalg_m.fypp:759-760)
        let mut u = vec![Self::zero(); n * n];
        let mut v_h = vec![Self::zero(); n * n];
        let o = zsvd::zgesvd(n, n, a, &mut u, &mut v_h, 3 * n)?;
        gesvd_info(o.info)?;
        Ok(SingDecomp { sigma: o.s, u, v_h })
    }
    fn gbtrf(
        m: usize,
        n: usize,
        kl: usize,
        ku: usize,
        ab: &mut [Self],
        ldab: usize,
        ipiv: &mut [usize],
    ) -> Result<usize, GyreError> {
        let mut z = to_mtx(ab);
        let info = zlapack::zgbtrf(m, n, kl, ku, &mut z, ldab, ipiv)?;
        from_mtx(&z, ab);
        Ok(info)
    }
    fn gbtrs_n(
        n: usize,
        kl: usize,
        ku: usize,
        nrhs: usize,
        ab: &[Self],
        ldab: usize,
        ipiv: &[usize],
        b: &mut [Self],
        ldb: usize,
    ) -> Result<(), GyreError> {
        let z = to_mtx(ab);
        let mut zb = to_mtx(b);
        zlapack::zgbtrs(b'N', n, kl, ku, nrhs, &z, ldab, ipiv, &mut zb, ldb)?;
        from_mtx(&zb, b);
        Ok(())
    }
}

/// `spyres_mtx`'s complex type holds the same two `f64` parts.
fn to_mtx(a: &[Cplx]) -> Vec<zlapack::Cplx> {
    a.iter().map(|v| zlapack::Cplx::new(v.re, v.im)).collect()
}

/// Copies `spyres_mtx` complex values back.
fn from_mtx(z: &[zlapack::Cplx], a: &mut [Cplx]) {
    for (d, s) in a.iter_mut().zip(z) {
        *d = Cplx::new(s.re, s.im);
    }
}
