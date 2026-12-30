// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's quasi-adiabatic eigenfunction evaluator `qad_eval_t`
//! (`gyre/gyre/src/nad/qad_eval_m.fypp`): it rebuilds the energy-equation
//! components `y_5` (entropy perturbation) and `y_6` (luminosity
//! perturbation) from an adiabatic solution, using the non-adiabatic
//! equations' RHS matrix. The adiabatic and radial BVPs use it when
//! `quasiad_eigfuncs` is set (`ad/ad_bvp_m.fypp:125-129`,
//! `rad/rad_bvp_m.fypp:134-138`).

use crate::context::{Context, StateC};
use crate::fcomplex::Cplx;
use crate::grid::Grid;
use crate::interp::deriv;
use crate::nad::NadEqns;
use crate::par::{ModePar, OscPar};
use crate::GyreError;

/// `xA(i,j)` of the 6x6 column-major matrix `nad_eqns_t%xA` returns.
fn xa_ix(i: usize, j: usize) -> usize {
    (i - 1) + 6 * (j - 1)
}

/// `qad_eval_t` (`gyre/gyre/src/nad/qad_eval_m.fypp:46-54`).
#[derive(Debug, Clone)]
pub struct QadEval {
    eq: NadEqns,
    gr: Grid,
    /// Number of points `n`.
    pub n: usize,
}

impl QadEval {
    /// `qad_eval_t(cx, gr, md_p, os_p)`
    /// (`gyre/gyre/src/nad/qad_eval_m.fypp:72-98`).
    ///
    /// # Errors
    ///
    /// Equation construction and stencil errors.
    pub fn new(
        cx: &Context<'_>,
        gr: &Grid,
        md_p: &ModePar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let mut eq = NadEqns::new(cx, md_p, os_p)?;
        eq.stencil(cx, &gr.pt)?;
        Ok(Self {
            eq,
            gr: gr.clone(),
            n: gr.n(),
        })
    }

    /// `y_qad(st, y_ad)` (`gyre/gyre/src/nad/qad_eval_m.fypp:102-169`):
    /// `y_qad(6, n)` column-major from the adiabatic `y_ad(4, n)`.
    ///
    /// # Errors
    ///
    /// Equation evaluation and derivative errors.
    ///
    /// # Panics
    ///
    /// When `y_ad` is not `4 n` long (`CHECK_BOUNDS`).
    pub fn y_qad(
        &self,
        cx: &Context<'_>,
        st: &StateC,
        y_ad: &[f64],
    ) -> Result<Vec<Cplx>, GyreError> {
        let n = self.n;
        assert_eq!(y_ad.len(), 4 * n, "CHECK_BOUNDS(SIZE(y_ad), (4, n))");
        let zero = Cplx::from_real(0.0);
        // :124: y_qad(1:4,:) = y_ad
        let mut y = vec![zero; 6 * n];
        for j in 0..n {
            for r in 0..4 {
                y[6 * j + r] = Cplx::from_real(y_ad[4 * j + r]);
            }
        }
        // :129-136: rows 5 and 6 of xA at every point
        let mut xa_5 = vec![[zero; 6]; n];
        let mut xa_6 = vec![[zero; 6]; n];
        for j in 0..n {
            let xa = self.eq.xa_st(cx, j, st)?;
            for c in 1..=6 {
                xa_5[j][c - 1] = xa[xa_ix(5, c)];
                xa_6[j][c - 1] = xa[xa_ix(6, c)];
            }
        }
        // :140-144: the luminosity perturbation
        for j in 0..n {
            y[6 * j + 5] = if self.gr.pt[j].x != 0.0 {
                let a = &xa_5[j];
                let s = a[0] * y[6 * j]
                    + a[1] * y[6 * j + 1]
                    + a[2] * y[6 * j + 2]
                    + a[3] * y[6 * j + 3];
                // `-(S)/D` is `-((S)/D)` in Fortran.
                -(s / a[5])
            } else {
                zero
            };
        }
        // :149-154: its gradient, segment by segment
        let mut dy_6 = vec![zero; n];
        let mut s = self.gr.s_i();
        while s <= self.gr.s_o() {
            let (j_i, j_o) = (self.gr.j_s_i(s), self.gr.j_s_o(s));
            if j_i <= j_o {
                let x: Vec<f64> =
                    self.gr.pt[j_i - 1..j_o].iter().map(|p| p.x).collect();
                let f: Vec<f64> =
                    (j_i - 1..j_o).map(|j| y[6 * j + 5].re).collect();
                let df = deriv::<f64>(&x, &f, "MONO", None, None)?;
                for (k, j) in (j_i - 1..j_o).enumerate() {
                    dy_6[j] = Cplx::from_real(x[k] * df[k]);
                }
            }
            s += 1;
        }
        // :158-163: the entropy perturbation
        for j in 0..n {
            y[6 * j + 4] = if self.gr.pt[j].x != 0.0 {
                let a = &xa_6[j];
                let t = a[0] * y[6 * j]
                    + a[1] * y[6 * j + 1]
                    + a[2] * y[6 * j + 2]
                    + a[3] * y[6 * j + 3]
                    + a[5] * y[6 * j + 5];
                (dy_6[j] - t) / a[4]
            } else {
                zero
            };
        }
        Ok(y)
    }
}
