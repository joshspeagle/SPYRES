// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's banded system matrix (`band_sysmtx_rt` and `band_sysmtx_ct`,
//! `gyre/gyre/src/matrix/band_sysmtx_m.fypp`), selected by
//! `matrix_type = 'BAND'` (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp:71-72`):
//! the whole `n_e (n+1)`-square system stored in LAPACK band form with
//! `n_ul = n_e + n_i - 1` sub- and super-diagonals, factorised by `XGBTRF`
//! and solved by `XGBTRS` (LAPACK 3.12.0, [`Scalar::gbtrf`],
//! [`Scalar::gbtrs_n`]).
//!
//! `dump_` (`band_sysmtx_m.fypp:618-681`) is not ported: no GYRE routine
//! calls a system matrix's `dump`, so it is dead code in the reference
//! build.

use crate::scalar::Scalar;
use crate::GyreError;

/// `band_sysmtx_rt` (`T = f64`) and `band_sysmtx_ct` (`T = Cplx`)
/// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:42-61`).
#[derive(Debug, Clone)]
pub struct BandSysmtx<T: Scalar> {
    /// Number of blocks `n`.
    pub n: usize,
    /// Equations per point `n_e`.
    pub n_e: usize,
    /// Inner conditions `n_i`.
    pub n_i: usize,
    /// Outer conditions `n_o`.
    pub n_o: usize,
    /// Number of sub-/super-diagonals `n_ul = n_e + n_i - 1`.
    pub n_ul: usize,
    /// `A_b(3*n_ul+1, n_e*(n+1))`, column-major.
    pub a_b: Vec<T>,
    /// `ipiv(n_e*(n+1))`, 1-based.
    pub ipiv: Vec<usize>,
    /// `scl_i(n_i)`.
    pub scl_i: Vec<T>,
    /// `scl_o(n_o)`.
    pub scl_o: Vec<T>,
    /// `scl(n)`.
    pub scl: Vec<T::Ext>,
}

impl<T: Scalar> BandSysmtx<T> {
    /// `band_sysmtx_T(n, n_e, n_i, n_o)`
    /// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:87-119`).
    ///
    /// Upstream allocates `A_b`, `ipiv`, `scl_i`, `scl_o` and `scl` without
    /// defining them (`-finit-real` does not cover allocatables); the
    /// `set_*` routines define every element `factor` reads, and `XGBTRF`
    /// zeroes its fill-in rows before use, so the initial values here
    /// (zeros, `scl = 1`) are never observed.
    #[must_use]
    pub fn new(n: usize, n_e: usize, n_i: usize, n_o: usize) -> Self {
        let n_ul = n_e + n_i - 1;
        let m = n_e * (n + 1);
        Self {
            n,
            n_e,
            n_i,
            n_o,
            n_ul,
            a_b: vec![T::zero(); (3 * n_ul + 1) * m],
            ipiv: vec![0; m],
            scl_i: vec![T::zero(); n_i],
            scl_o: vec![T::zero(); n_o],
            scl: vec![T::ext_r(1.0); n],
        }
    }

    /// Leading dimension `SIZE(A_b, 1)`.
    fn ld(&self) -> usize {
        3 * self.n_ul + 1
    }

    /// Matrix order `n_e*(n+1)`.
    fn m(&self) -> usize {
        self.n_e * (self.n + 1)
    }

    /// Index of `A_b(i_b, j_b)` for the matrix element `(i, j)`, 1-based:
    /// `i_b = 2*n_ul + 1 + i - j`, `j_b = j`.
    fn at(&self, i: usize, j: usize) -> usize {
        (2 * self.n_ul + i - j) + (j - 1) * self.ld()
    }

    /// `set_row_(i_0, j_0, R)`
    /// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:236-275`), 1-based.
    fn set_row(&mut self, i_0: usize, j_0: usize, r: &[T]) {
        let lo = i_0.saturating_sub(self.n_ul).max(1);
        for j in lo..j_0 {
            let k = self.at(i_0, j);
            self.a_b[k] = T::zero();
        }
        for j in j_0..j_0 + r.len() {
            let k = self.at(i_0, j);
            self.a_b[k] = r[j - j_0];
        }
        for j in j_0 + r.len()..=(i_0 + self.n_ul).min(self.m()) {
            let k = self.at(i_0, j);
            self.a_b[k] = T::zero();
        }
    }

    /// `get_row_(i_0, j_0, R)` for `SIZE(R) = len`
    /// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:279-305`), 1-based.
    fn get_row(&self, i_0: usize, j_0: usize, len: usize) -> Vec<T> {
        (j_0..j_0 + len)
            .map(|j| self.a_b[self.at(i_0, j)])
            .collect()
    }

    /// `set_B_i(B, scl)` with `B(n_i, n_e)` column-major
    /// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:123-153`).
    pub fn set_b_i(&mut self, b: &[T], scl: &[T]) {
        let (n_i, n_e) = (self.n_i, self.n_e);
        for i in 0..n_i {
            let row: Vec<T> = (0..n_e).map(|c| b[i + c * n_i]).collect();
            self.set_row(1 + i, 1, &row);
        }
        self.scl_i.copy_from_slice(scl);
    }

    /// `set_B_o(B, scl)` with `B(n_o, n_e)` column-major
    /// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:157-187`).
    pub fn set_b_o(&mut self, b: &[T], scl: &[T]) {
        let (n_o, n_e) = (self.n_o, self.n_e);
        let i_0 = self.n * n_e + self.n_i + 1;
        let j_0 = self.n * n_e + 1;
        for i in 0..n_o {
            let row: Vec<T> = (0..n_e).map(|c| b[i + c * n_o]).collect();
            self.set_row(i_0 + i, j_0, &row);
        }
        self.scl_o.copy_from_slice(scl);
    }

    /// `set_E(k, E_l, E_r, scl)` with a 0-based `k` and `n_e x n_e`
    /// column-major blocks (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:191-232`).
    pub fn set_e(&mut self, k: usize, e_l: &[T], e_r: &[T], scl: T::Ext) {
        let n_e = self.n_e;
        let i_0 = n_e * k + self.n_i + 1;
        let j_0 = n_e * k + 1;
        for i in 0..n_e {
            // R = [E_l(i,:), E_r(i,:)]
            let row: Vec<T> = (0..n_e)
                .map(|c| e_l[i + c * n_e])
                .chain((0..n_e).map(|c| e_r[i + c * n_e]))
                .collect();
            self.set_row(i_0 + i, j_0, &row);
        }
        self.scl[k] = scl;
    }

    /// `scale_rows_()` (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:335-387`).
    ///
    /// `scl = MAX(scl, abs(A_b(i_b,j_b)))` is `maxsd` with the running
    /// value as destination in `band_sysmtx_m.o` (`scale_rows_rt_` at
    /// `.text+0x7af2`, `scale_rows_ct_` at `.text+0x52c8`): the new value
    /// replaces the running one unless the running one is larger, so a NaN
    /// element sets `scl` to NaN and a later number replaces a NaN.
    fn scale_rows(&mut self) {
        let m = self.m();
        let (n, n_e, n_i, n_o, n_ul) =
            (self.n, self.n_e, self.n_i, self.n_o, self.n_ul);
        for i in 1..=m {
            let lo = i.saturating_sub(n_ul).max(1);
            let hi = (i + n_ul).min(m);
            let mut scl = 0.0_f64;
            for j in lo..=hi {
                let a = self.a_b[self.at(i, j)].abs_m();
                scl = if scl > a { scl } else { a };
            }
            for j in lo..=hi {
                let k = self.at(i, j);
                self.a_b[k] = self.a_b[k].div_r(scl);
            }
            if i <= n_i {
                self.scl_i[i - 1] = self.scl_i[i - 1].mul(T::from_r(scl));
            } else if i > n_e * n + n_i {
                let i_ = i - n_e * n - n_i;
                self.scl_o[i_ - 1] = self.scl_o[i_ - 1].mul(T::from_r(scl));
            } else {
                let k = (i - 1 + n_o) / n_e;
                self.scl[k - 1] = T::ext_mul(self.scl[k - 1], T::ext_r(scl));
            }
        }
    }

    /// `factor()` (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:309-331`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Assert`] when `XGBTRF` returns `0 < info <= m - n_e`
    /// (`band_sysmtx_m.fypp:325`), and LAPACK argument errors.
    pub fn factor(&mut self) -> Result<(), GyreError> {
        self.scale_rows();
        let ld = self.ld();
        let m = self.m();
        let n_ul = self.n_ul;
        let info =
            T::gbtrf(m, m, n_ul, n_ul, &mut self.a_b, ld, &mut self.ipiv)?;
        if !(info == 0 || info > m - self.n_e) {
            return Err(GyreError::Assert("non-zero return from XGBTRF"));
        }
        Ok(())
    }

    /// `det()` (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:391-413`).
    ///
    /// # Errors
    ///
    /// None; the `Result` matches [`crate::sysmtx::BlockSysmtx::det`].
    #[allow(clippy::unnecessary_wraps)]
    pub fn det(&self) -> Result<T::Ext, GyreError> {
        let diag = 2 * self.n_ul;
        let ld = self.ld();
        let mut parts: Vec<T::Ext> = (0..self.m())
            .map(|j| self.a_b[diag + j * ld].ext())
            .collect();
        parts.extend(self.scl_i.iter().map(|&s| s.ext()));
        parts.extend(self.scl.iter().copied());
        parts.extend(self.scl_o.iter().map(|&s| s.ext()));
        let mut det = T::ext_product(&parts);
        for (j, &p) in self.ipiv.iter().enumerate() {
            if p != j + 1 {
                det = T::ext_neg(det);
            }
        }
        Ok(det)
    }

    /// `soln_vec_hom()` (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:417-487`).
    ///
    /// # Errors
    ///
    /// [`GyreError::UndefinedUpstream`] when no diagonal element of the
    /// outer block compares below `HUGE` (all NaN or infinite): `i_s`
    /// stays `0` and upstream writes `u(0)` (`band_sysmtx_m.fypp:439-482`);
    /// [`GyreError::Assert`] for a non-zero `XGBTRS` return; LAPACK
    /// argument errors.
    pub fn soln_vec_hom(&self) -> Result<Vec<T>, GyreError> {
        let (n, n_e, n_ul) = (self.n, self.n_e, self.n_ul);
        let ld = self.ld();
        let diag = 2 * n_ul;
        // sing_loop (band_sysmtx_m.fypp:439-445)
        let mut i_s = 0_usize;
        let mut a_s = f64::MAX;
        for i in n_e * n + 1..=n_e * (n + 1) {
            let a = self.a_b[diag + (i - 1) * ld].abs_m();
            if a < a_s {
                a_s = a;
                i_s = i;
            }
        }
        if i_s == 0 {
            return Err(GyreError::UndefinedUpstream {
                what: "soln_vec_hom_ with no outer-block diagonal below HUGE \
                       (u(0) written)",
                at: "gyre/gyre/src/matrix/band_sysmtx_m.fypp:436-482",
            });
        }
        // Reduced banded system (band_sysmtx_m.fypp:449-466)
        let nc = i_s - 1;
        let mut a_b = vec![T::zero(); ld * nc];
        for j in 0..nc {
            for r in 0..=diag {
                a_b[r + j * ld] = self.a_b[r + j * ld];
            }
        }
        let n2 = (2 * n_ul).min(nc);
        let mut b = vec![T::zero(); nc];
        for (q, v) in b[nc - n2..].iter_mut().enumerate() {
            // B(i_s-n2:,1) = -A_b(2*n_ul+1-n2:2*n_ul, i_s)
            *v = self.a_b[(diag - n2 + q) + (i_s - 1) * ld].neg();
        }
        let ipiv: Vec<usize> = (1..=nc).collect();
        T::gbtrs_n(nc, n_ul, n_ul, 1, &a_b, ld, &ipiv, &mut b, nc)?;
        let mut u = vec![T::zero(); self.m()];
        u[..nc].copy_from_slice(&b);
        u[i_s - 1] = T::one();
        Ok(u)
    }

    /// `soln_vec_inhom(v_i, v_o)`
    /// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:491-533`).
    ///
    /// # Errors
    ///
    /// LAPACK argument errors.
    pub fn soln_vec_inhom(
        &self,
        v_i: &[T],
        v_o: &[T],
    ) -> Result<Vec<T>, GyreError> {
        let (n, n_e, n_i, n_ul) = (self.n, self.n_e, self.n_i, self.n_ul);
        debug_assert_eq!(v_i.len(), n_i);
        debug_assert_eq!(v_o.len(), self.n_o);
        let m = self.m();
        let mut b = vec![T::zero(); m];
        for k in 0..n_i {
            b[k] = v_i[k].div(self.scl_i[k]);
        }
        for (k, v) in b[n_i + n * n_e..].iter_mut().enumerate() {
            *v = v_o[k].div(self.scl_o[k]);
        }
        T::gbtrs_n(
            m,
            n_ul,
            n_ul,
            1,
            &self.a_b,
            self.ld(),
            &self.ipiv,
            &mut b,
            m,
        )?;
        Ok(b)
    }

    /// `resd_vec_hom(u)` (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:537-573`):
    /// `dv(i) = SUM(R(j_a:j_b)*u(j_a:j_b))`, accumulated from zero in index
    /// order.
    #[must_use]
    pub fn resd_vec_hom(&self, u: &[T]) -> Vec<T> {
        let m = self.m();
        debug_assert_eq!(u.len(), m);
        (1..=m)
            .map(|i| {
                let j_a = i.saturating_sub(self.n_ul).max(1);
                let j_b = (i + self.n_ul).min(m);
                let r = self.get_row(i, j_a, j_b - j_a + 1);
                let mut s = T::zero();
                for (q, &rv) in r.iter().enumerate() {
                    s = s.add(rv.mul(u[j_a - 1 + q]));
                }
                s
            })
            .collect()
    }

    /// `resd_vec_inhom(u, v_i, v_o)`
    /// (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:577-614`).
    ///
    /// Upstream subtracts `v_o` from `dv(n_e*n+1:)`, an `n_e`-element
    /// section, while `v_o` has `n_o` elements (`band_sysmtx_m.fypp:609`).
    /// The reference object (`resd_vec_inhom_rt_` at `.text+0x1239-0x1299`)
    /// loops over `SIZE(v_o)`, so rows `n_e*n+1 .. n_e*n+n_o` lose `v_o`
    /// rather than the outer-condition rows `n_e*n+n_i+1 ..`; that is
    /// reproduced here.
    #[must_use]
    pub fn resd_vec_inhom(&self, u: &[T], v_i: &[T], v_o: &[T]) -> Vec<T> {
        debug_assert_eq!(v_i.len(), self.n_i);
        debug_assert_eq!(v_o.len(), self.n_o);
        let mut dv = self.resd_vec_hom(u);
        for (d, &v) in dv.iter_mut().zip(v_i) {
            *d = d.sub(v);
        }
        let base = self.n_e * self.n;
        for (d, &v) in dv[base..].iter_mut().zip(v_o) {
            *d = d.sub(v);
        }
        dv
    }
}

#[cfg(test)]
mod tests {
    use super::BandSysmtx;
    use crate::ext_real::ExtR;

    /// A small `n = 3`, `n_e = 2`, `n_i = n_o = 1` real system.
    fn small() -> BandSysmtx<f64> {
        let mut sm = BandSysmtx::<f64>::new(3, 2, 1, 1);
        sm.set_b_i(&[1.0, -0.5], &[2.0]);
        for (k, f) in [1.0, 2.0, 3.0].into_iter().enumerate() {
            sm.set_e(
                k,
                &[1.0, 0.25 * f, -0.5, 2.0],
                &[-1.0, 0.5, f, -3.0],
                ExtR::from_real(1.0),
            );
        }
        sm.set_b_o(&[0.75, 1.5], &[0.5]);
        sm
    }

    #[test]
    fn rows_land_on_their_band_positions_and_zero_the_rest() {
        let sm = small();
        // Row 1 (B_i) holds [1, -0.5] in columns 1..2 and zeros to column 3.
        assert_eq!(sm.get_row(1, 1, 3), vec![1.0, -0.5, 0.0]);
        // Row 2 is E_l(1,:), E_r(1,:) of block 1 starting at column 1.
        assert_eq!(sm.get_row(2, 1, 4), vec![1.0, -0.5, -1.0, 1.0]);
        // Last row (B_o) starts at column n*n_e + 1 = 7.
        assert_eq!(sm.get_row(8, 7, 2), vec![0.75, 1.5]);
    }

    #[test]
    fn inhomogeneous_solution_satisfies_the_scaled_system() {
        let mut sm = small();
        let raw = sm.clone();
        sm.factor().unwrap();
        let (v_i, v_o) = ([1.0], [-2.0]);
        let u = sm.soln_vec_inhom(&v_i, &v_o).unwrap();
        // Row scaling multiplies scl_i and scl_o by the row maxima, so the
        // unscaled boundary rows give v_i/scl_i and v_o/scl_o of the inputs.
        let dv = raw.resd_vec_hom(&u);
        assert!((dv[0] - 1.0 / raw.scl_i[0]).abs() < 1e-12);
        assert!((dv[7] + 2.0 / raw.scl_o[0]).abs() < 1e-12);
        for d in &dv[1..7] {
            assert!(d.abs() < 1e-12, "{dv:?}");
        }
    }

    #[test]
    fn resd_vec_inhom_subtracts_v_o_from_rows_after_n_e_n() {
        let sm = small();
        let u = vec![0.0; 8];
        let dv = sm.resd_vec_inhom(&u, &[1.0], &[2.0]);
        // band_sysmtx_m.fypp:609 as compiled: row n_e*n + 1 = 7, not 8.
        assert_eq!(dv, vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0]);
    }
}
