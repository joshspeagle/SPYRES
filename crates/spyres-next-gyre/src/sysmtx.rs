// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's block-bidiagonal system matrix (`block_sysmtx_rt` and
//! `block_sysmtx_ct`, `matrix/block_sysmtx_m.fypp`): row scaling, cyclic
//! structured-Gaussian-elimination factorisation, determinant, and the
//! homogeneous solution by SVD and back-substitution. Its `sing_decompose`
//! is `matrix/linalg_m.fypp:703-768`.

use crate::grid::fmax;
use crate::scalar::Scalar;
use crate::GyreError;

/// `block_sysmtx_rt` (`T = f64`) and `block_sysmtx_ct` (`T = Cplx`).
#[derive(Debug, Clone)]
pub struct BlockSysmtx<T: Scalar> {
    /// Number of blocks `n`.
    pub n: usize,
    /// Equations per point `n_e`.
    pub n_e: usize,
    /// Inner conditions `n_i`.
    pub n_i: usize,
    /// Outer conditions `n_o`.
    pub n_o: usize,
    /// `E_l(:,:,k)`, column-major `n_e x n_e` each.
    pub e_l: Vec<Vec<T>>,
    /// `E_r(:,:,k)`.
    pub e_r: Vec<Vec<T>>,
    /// `B_i(n_i, n_e)`, column-major.
    pub b_i: Vec<T>,
    /// `B_o(n_o, n_e)`, column-major.
    pub b_o: Vec<T>,
    /// `scl_i(n_i)`.
    pub scl_i: Vec<T>,
    /// `scl_o(n_o)`.
    pub scl_o: Vec<T>,
    /// `scl(n)`.
    pub scl: Vec<T::Ext>,
}

/// gfortran `MAXVAL(abs(x))` as compiled in the reference object
/// (`block_sysmtx_m.o`, `scale_rows_rt_` at `.text+0x2b00`: first loop
/// `comisd |x|, -Inf; jb` skips leading NaNs, then `maxsd` with the running
/// maximum as source, so a later NaN keeps the maximum). An empty array
/// gives `-HUGE`, an all-NaN array the positive quiet NaN
/// (`.LC23`, `.LC22`).
fn maxabs<T: Scalar>(it: impl Iterator<Item = T>) -> f64 {
    let mut m: Option<f64> = None;
    let mut any = false;
    for v in it {
        any = true;
        let a = v.abs_m();
        match m {
            None => {
                if a >= f64::NEG_INFINITY {
                    m = Some(a);
                }
            }
            Some(cur) => {
                if a > cur {
                    m = Some(a);
                }
            }
        }
    }
    match (m, any) {
        (Some(v), _) => v,
        (None, true) => f64::from_bits(0x7ff8_0000_0000_0000),
        (None, false) => -f64::MAX,
    }
}

impl<T: Scalar> BlockSysmtx<T> {
    /// `block_sysmtx_rt(n, n_e, n_i, n_o)` (`block_sysmtx_m.fypp:87-119`).
    #[must_use]
    pub fn new(n: usize, n_e: usize, n_i: usize, n_o: usize) -> Self {
        Self {
            n,
            n_e,
            n_i,
            n_o,
            e_l: vec![vec![T::zero(); n_e * n_e]; n],
            e_r: vec![vec![T::zero(); n_e * n_e]; n],
            b_i: vec![T::zero(); n_i * n_e],
            b_o: vec![T::zero(); n_o * n_e],
            scl_i: vec![T::zero(); n_i],
            scl_o: vec![T::zero(); n_o],
            scl: vec![T::ext_r(1.0); n],
        }
    }

    /// `set_B_i(B, scl)`.
    pub fn set_b_i(&mut self, b: &[T], scl: &[T]) {
        self.b_i.copy_from_slice(b);
        self.scl_i.copy_from_slice(scl);
    }

    /// `set_B_o(B, scl)`.
    pub fn set_b_o(&mut self, b: &[T], scl: &[T]) {
        self.b_o.copy_from_slice(b);
        self.scl_o.copy_from_slice(scl);
    }

    /// `set_E(k, E_l, E_r, scl)` with a 0-based `k`.
    pub fn set_e(&mut self, k: usize, e_l: &[T], e_r: &[T], scl: T::Ext) {
        self.e_l[k].copy_from_slice(e_l);
        self.e_r[k].copy_from_slice(e_r);
        self.scl[k] = scl;
    }

    /// `scale_rows_()` (`block_sysmtx_m.fypp:314-351`).
    fn scale_rows(&mut self) {
        let (n_e, n_i, n_o) = (self.n_e, self.n_i, self.n_o);
        for i in 0..n_i {
            let scl = maxabs((0..n_e).map(|c| self.b_i[i + c * n_i]));
            for c in 0..n_e {
                self.b_i[i + c * n_i] = self.b_i[i + c * n_i].div_r(scl);
            }
            self.scl_i[i] = self.scl_i[i].mul(T::from_r(scl));
        }
        for k in 0..self.n {
            for i in 0..n_e {
                let scl = fmax(
                    maxabs((0..n_e).map(|c| self.e_l[k][i + c * n_e])),
                    maxabs((0..n_e).map(|c| self.e_r[k][i + c * n_e])),
                );
                for c in 0..n_e {
                    self.e_l[k][i + c * n_e] =
                        self.e_l[k][i + c * n_e].div_r(scl);
                    self.e_r[k][i + c * n_e] =
                        self.e_r[k][i + c * n_e].div_r(scl);
                }
                self.scl[k] = T::ext_mul(self.scl[k], T::ext_r(scl));
            }
        }
        for i in 0..n_o {
            let scl = maxabs((0..n_e).map(|c| self.b_o[i + c * n_o]));
            for c in 0..n_e {
                self.b_o[i + c * n_o] = self.b_o[i + c * n_o].div_r(scl);
            }
            self.scl_o[i] = self.scl_o[i].mul(T::from_r(scl));
        }
    }

    /// `factor()` (`block_sysmtx_m.fypp:203-310`).
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn factor(&mut self) -> Result<(), GyreError> {
        let p_fac = crate::mesa::prof::start();
        let is_cplx = std::mem::size_of::<T>()
            == std::mem::size_of::<crate::fcomplex::Cplx>();
        let res = self.factor_inner();
        crate::mesa::prof::add_factor(is_cplx, p_fac);
        res
    }

    fn factor_inner(&mut self) -> Result<(), GyreError> {
        self.scale_rows();
        let (n, n_e) = (self.n, self.n_e);
        let ld = 2 * n_e;
        let block_len = ld * n_e;
        // Hoisted scratch buffers (zero per-block heap allocations, bit-exact).
        let mut m_g = vec![T::zero(); block_len];
        let mut m_u = vec![T::zero(); block_len];
        let mut m_e = vec![T::zero(); block_len];
        let mut b_top = vec![T::zero(); block_len];
        let mut ipiv = vec![0usize; n_e];
        let mut l = 1;
        while l < n {
            let mut k = 1;
            while k <= n - l {
                let (k0, kl) = (k - 1, k - 1 + l);
                for c in 0..n_e {
                    for r in 0..n_e {
                        m_g[r + c * ld] = self.e_l[k0][r + c * n_e];
                        m_g[n_e + r + c * ld] = T::zero();
                        m_u[r + c * ld] = self.e_r[k0][r + c * n_e];
                        m_u[n_e + r + c * ld] = self.e_l[kl][r + c * n_e];
                        m_e[r + c * ld] = T::zero();
                        m_e[n_e + r + c * ld] = self.e_r[kl][r + c * n_e];
                    }
                }
                ipiv.fill(0);
                let info = T::getrf(ld, n_e, &mut m_u, ld, &mut ipiv)?;
                // `@:ASSERT(info >= 0)` always holds for a returned INFO.
                let _ = info;
                for mm in [&mut m_e, &mut m_g] {
                    T::laswp(n_e, mm, ld, 1, n_e, &ipiv);
                    T::trsm_l(b'L', b'U', n_e, n_e, &m_u, ld, mm, ld)?;
                    // XGEMM_inplace('N','N', n_e, n_e, n_e, -1, M_U(n_e+1,1), 2n_e,
                    //               M(1,1), 2n_e, 1, M(n_e+1,1), 2n_e)
                    b_top.copy_from_slice(mm);
                    T::gemm_nn(
                        n_e,
                        n_e,
                        n_e,
                        T::one().neg(),
                        &m_u[n_e..],
                        ld,
                        &b_top,
                        ld,
                        T::one(),
                        &mut mm[n_e..],
                        ld,
                    )?;
                    T::trsm_l(b'U', b'N', n_e, n_e, &m_u, ld, mm, ld)?;
                }
                for c in 0..n_e {
                    for r in 0..n_e {
                        self.e_l[k0][r + c * n_e] = m_g[n_e + r + c * ld];
                        self.e_r[k0][r + c * n_e] = m_e[n_e + r + c * ld];
                        self.e_l[kl][r + c * n_e] = m_g[r + c * ld];
                        self.e_r[kl][r + c * n_e] = m_e[r + c * ld];
                    }
                }
                // scl(k) = scl(k)*PRODUCT(diagonal(M_U))
                // (PRODUCT starts from 1 and multiplies in index order.)
                let mut prod = T::one();
                for i in 0..n_e {
                    prod = prod.mul(m_u[i + i * ld]);
                }
                self.scl[k0] = T::ext_mul(self.scl[k0], prod.ext());
                for (i, &p) in ipiv.iter().enumerate() {
                    if p != i + 1 {
                        self.scl[k0] = T::ext_neg(self.scl[k0]);
                    }
                }
                k += 2 * l;
            }
            l *= 2;
        }
        Ok(())
    }

    /// The `2 n_e x 2 n_e` boundary matrix assembled by `det_` and
    /// `soln_vec_hom_` (`block_sysmtx_m.fypp:371-377`, `:432-438`).
    fn boundary_matrix(&self) -> Vec<T> {
        let (n_e, n_i, n_o) = (self.n_e, self.n_i, self.n_o);
        let ld = 2 * n_e;
        let mut m = vec![T::zero(); ld * ld];
        for c in 0..n_e {
            for r in 0..n_i {
                m[r + c * ld] = self.b_i[r + c * n_i];
            }
            for r in 0..n_e {
                m[n_i + r + c * ld] = self.e_l[0][r + c * n_e];
            }
            for r in n_i + n_e..ld {
                m[r + c * ld] = T::zero();
            }
            for r in 0..n_i {
                m[r + (n_e + c) * ld] = T::zero();
            }
            for r in 0..n_e {
                m[n_i + r + (n_e + c) * ld] = self.e_r[0][r + c * n_e];
            }
            for r in 0..n_o {
                m[n_i + n_e + r + (n_e + c) * ld] = self.b_o[r + c * n_o];
            }
        }
        m
    }

    /// `det()` (`block_sysmtx_m.fypp:355-398`).
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn det(&self) -> Result<T::Ext, GyreError> {
        let n_e = self.n_e;
        let ld = 2 * n_e;
        let mut m = self.boundary_matrix();
        let mut ipiv = vec![0usize; ld];
        let _info = T::getrf(ld, ld, &mut m, ld, &mut ipiv)?;
        let mut parts: Vec<T::Ext> =
            (0..ld).map(|i| m[i + i * ld].ext()).collect();
        parts.extend(self.scl_i.iter().map(|&s| s.ext()));
        parts.extend(self.scl.iter().copied());
        parts.extend(self.scl_o.iter().map(|&s| s.ext()));
        let mut det = T::ext_product(&parts);
        for (i, &p) in ipiv.iter().enumerate() {
            if p != i + 1 {
                det = T::ext_neg(det);
            }
        }
        Ok(det)
    }

    /// `soln_vec_hom()` (`block_sysmtx_m.fypp:402-496`) with `USE_SVD`.
    ///
    /// # Errors
    ///
    /// LAPACK errors and a non-zero `XGESVD` return (`ASSERT`).
    pub fn soln_vec_hom(&self) -> Result<Vec<T>, GyreError> {
        let n_e = self.n_e;
        let ld = 2 * n_e;
        let mut m = self.boundary_matrix();
        // `USE_SVD` is the compile-time constant `.TRUE.`
        // (`matrix/block_sysmtx_m.fypp:406`), so the LU branch
        // (`:452-480`) is dead code in the reference build.
        let sv_h = T::sing_decompose(ld, &mut m)?.v_h;
        // u_bound = sV_H(2*n_e,:) (real) or CONJG(sV_H(2*n_e,:)) (complex)
        let u_bound: Vec<T> =
            (0..ld).map(|c| sv_h[(ld - 1) + c * ld].conj()).collect();
        self.backsub(&u_bound)
    }

    /// `soln_vec_inhom(v_i, v_o)`
    /// (`gyre/gyre/src/matrix/block_sysmtx_m.fypp:500-560`): the solution
    /// of `S u = v` for a right-hand side that is non-zero only in the
    /// `n_i` first rows (`v_i`) and the `n_o` last rows (`v_o`), by LU of
    /// the reduced 2x2-block matrix (`XGETRF`, `XGETRS`) and
    /// back-substitution.
    ///
    /// # Errors
    ///
    /// LAPACK argument errors (`ASSERT(info >= 0)`).
    ///
    /// # Panics
    ///
    /// When `v_i` or `v_o` has the wrong length (`CHECK_BOUNDS`).
    pub fn soln_vec_inhom(
        &self,
        v_i: &[T],
        v_o: &[T],
    ) -> Result<Vec<T>, GyreError> {
        let (n_e, n_i, n_o) = (self.n_e, self.n_i, self.n_o);
        assert_eq!(v_i.len(), n_i, "CHECK_BOUNDS(SIZE(v_i), n_i)");
        assert_eq!(v_o.len(), n_o, "CHECK_BOUNDS(SIZE(v_o), n_o)");
        let ld = 2 * n_e;
        // :525-535
        let mut m = self.boundary_matrix();
        let mut b = vec![T::zero(); ld];
        for i in 0..n_i {
            b[i] = v_i[i].div(self.scl_i[i]);
        }
        for i in 0..n_o {
            b[n_i + n_e + i] = v_o[i].div(self.scl_o[i]);
        }
        // :540-544: XGETRF then XGETRS('N', 2*n_e, 1, ...), which is
        // XLASWP and the unit-lower and upper XTRSM solves
        // (LAPACK 3.12.0 SRC/dgetrs.f:184-196, SRC/zgetrs.f:184-196).
        let mut ipiv = vec![0usize; ld];
        let _info = T::getrf(ld, ld, &mut m, ld, &mut ipiv)?;
        T::laswp(1, &mut b, ld, 1, ld, &ipiv);
        T::trsm_l(b'L', b'U', ld, 1, &m, ld, &mut b, ld)?;
        T::trsm_l(b'U', b'N', ld, 1, &m, ld, &mut b, ld)?;
        // :546, :552
        self.backsub(&b)
    }

    /// `resd_vec_hom(u)` (`gyre/gyre/src/matrix/block_sysmtx_m.fypp:629-666`):
    /// the residual `dv = S u`.
    ///
    /// # Panics
    ///
    /// When `u` is not `n_e (n + 1)` long (`CHECK_BOUNDS`).
    #[must_use]
    pub fn resd_vec_hom(&self, u: &[T]) -> Vec<T> {
        let (n, n_e, n_i, n_o) = (self.n, self.n_e, self.n_i, self.n_o);
        assert_eq!(u.len(), n_e * (n + 1), "CHECK_BOUNDS(SIZE(u), n_e*(n+1))");
        let mut dv = vec![T::zero(); n_e * (n + 1)];
        let bi_u = T::matvec(&self.b_i, &u[..n_e], n_i, n_e);
        for i in 0..n_i {
            dv[i] = bi_u[i].mul(self.scl_i[i]);
        }
        for k in 0..n {
            let i_a = k * n_e;
            let i_b = i_a + n_i;
            let l = T::matvec(&self.e_l[k], &u[i_a..i_a + n_e], n_e, n_e);
            let r =
                T::matvec(&self.e_r[k], &u[i_a + n_e..i_a + 2 * n_e], n_e, n_e);
            for i in 0..n_e {
                dv[i_b + i] = l[i].add(r[i]);
            }
        }
        let bo_u = T::matvec(&self.b_o, &u[n_e * n..], n_o, n_e);
        for i in 0..n_o {
            dv[n_e * n + n_i + i] = bo_u[i].mul(self.scl_o[i]);
        }
        dv
    }

    /// `resd_vec_inhom(u, v_i, v_o)`
    /// (`gyre/gyre/src/matrix/block_sysmtx_m.fypp:670-707`): `dv = S u - v`.
    ///
    /// # Panics
    ///
    /// When `u`, `v_i` or `v_o` has the wrong length (`CHECK_BOUNDS`).
    #[must_use]
    pub fn resd_vec_inhom(&self, u: &[T], v_i: &[T], v_o: &[T]) -> Vec<T> {
        let (n, n_e, n_i) = (self.n, self.n_e, self.n_i);
        assert_eq!(v_i.len(), n_i, "CHECK_BOUNDS(SIZE(v_i), n_i)");
        assert_eq!(v_o.len(), self.n_o, "CHECK_BOUNDS(SIZE(v_o), n_o)");
        let mut dv = self.resd_vec_hom(u);
        for i in 0..n_i {
            dv[i] = dv[i].sub(v_i[i]);
        }
        // `dv(n_e*n+1:) = dv(n_e*n+1:) - v_o` (:700) subtracts arrays of
        // sizes n_e and n_o; the reference object (`block_sysmtx_m.o`,
        // `resd_vec_inhom_rt_` at `.text+0x1040`) loops over SIZE(v_o), so
        // the first n_o elements from n_e*n+1 change (the intended rows
        // start at n_e*n+n_i+1; recorded for the deferred register).
        for (d, &v) in dv[n_e * n..].iter_mut().zip(v_o) {
            *d = d.sub(v);
        }
        dv
    }

    /// `backsub_(u_bound, u)` (`block_sysmtx_m.fypp:564-625`).
    fn backsub(&self, u_bound: &[T]) -> Result<Vec<T>, GyreError> {
        let (n, n_e) = (self.n, self.n_e);
        let mut u = vec![T::zero(); n_e * (n + 1)];
        u[..n_e].copy_from_slice(&u_bound[..n_e]);
        u[n_e * n..].copy_from_slice(&u_bound[n_e..]);
        let mut l = 1;
        while l < n {
            l *= 2;
        }
        loop {
            l /= 2;
            if l == 0 {
                break Ok(u);
            }
            let mut k = 1;
            while k <= n - l {
                let i_a = (k - 1) * n_e;
                let i_b = i_a + l * n_e;
                let i_c = (i_b + l * n_e).min(n_e * n);
                for v in &mut u[i_b..i_b + n_e] {
                    *v = T::zero();
                }
                let x_a: Vec<T> = u[i_a..i_a + n_e].to_vec();
                let x_c: Vec<T> = u[i_c..i_c + n_e].to_vec();
                let (e_l, e_r) = (&self.e_l[k - 1 + l], &self.e_r[k - 1 + l]);
                let y = &mut u[i_b..i_b + n_e];
                // XGEMV_inplace('N', n_e, n_e, -1, E_l(1,1,k+l), n_e, u(i_a), 1, 0, u(i_b), 1)
                let (one, zero) = (T::one(), T::zero());
                T::gemv_n(n_e, n_e, one.neg(), e_l, n_e, &x_a, zero, y)?;
                T::gemv_n(n_e, n_e, one.neg(), e_r, n_e, &x_c, one, y)?;
                k += 2 * l;
            }
        }
    }
}
