// SPDX-License-Identifier: GPL-3.0-only
//! Nonadiabatic match conditions (`nad_match_m`) and difference equations
//! (`nad_diff_m`).

use crate::context::{Context, StateC};
use crate::crmath::sqrt_c;
use crate::diff::{diff_scheme, Diff, DiffScheme};
use crate::ext_complex::ExtC;
use crate::fcomplex::Cplx;
use crate::grid::Point;
use crate::model::idx;
use crate::par::{ModePar, NumPar, OscPar};
use crate::GyreError;

use super::eqns::NadEqns;
use super::trans::NadTrans;
use super::{c, ix, state_c, N_E};

/// `nad_match_t` (`nad/nad_match_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadMatch {
    tr: NadTrans,
    v_l: f64,
    v_r: f64,
    u_l: f64,
    u_r: f64,
    nabla_ad_l: f64,
    nabla_ad_r: f64,
}

impl NadMatch {
    /// `nad_match_t(cx, pt_a, pt_b, md_p, os_p)` (`nad_match_m.fypp:80-143`).
    ///
    /// # Errors
    ///
    /// Model evaluation errors.
    pub fn new(
        cx: &Context<'_>,
        pt_a: Point,
        pt_b: Point,
        md_p: &ModePar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let ml = cx.ml;
        ml.check(&[idx::V_2, idx::U, idx::NABLA_AD])?;
        let v_l = ml.coeff(idx::V_2, pt_a)? * (pt_a.x * pt_a.x);
        let v_r = ml.coeff(idx::V_2, pt_b)? * (pt_b.x * pt_b.x);
        let u_l = ml.coeff(idx::U, pt_a)?;
        let u_r = ml.coeff(idx::U, pt_b)?;
        let nabla_ad_l = ml.coeff(idx::NABLA_AD, pt_a)?;
        let nabla_ad_r = ml.coeff(idx::NABLA_AD, pt_b)?;
        let mut tr = NadTrans::new(md_p, os_p)?;
        tr.stencil(cx, &[pt_a, pt_b])?;
        Ok(Self {
            tr,
            v_l,
            v_r,
            u_l,
            u_r,
            nabla_ad_l,
            nabla_ad_r,
        })
    }

    /// `build(st, E_l, E_r, scl)` (`nad_match_m.fypp:147-273`).
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors from the transformation.
    pub fn build(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        self.build_st(cx, &state_c(omega))
    }

    /// [`Self::build`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors from the transformation.
    pub fn build_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        let mut e_l = [c(0.0); 36];
        let mut e_r = [c(0.0); 36];
        e_l[ix(1, 1)] = c(-1.0);
        e_l[ix(2, 1)] = c(self.u_l);
        e_l[ix(2, 2)] = c(-self.u_l);
        e_l[ix(3, 3)] = c(-1.0);
        e_l[ix(4, 1)] = c(-self.u_l);
        e_l[ix(4, 4)] = c(-1.0);
        e_l[ix(5, 1)] = c(self.v_l * self.nabla_ad_l);
        e_l[ix(5, 2)] = c(-self.v_l * self.nabla_ad_l);
        e_l[ix(5, 5)] = c(-1.0);
        e_l[ix(6, 6)] = c(-1.0);

        e_r[ix(1, 1)] = c(1.0);
        e_r[ix(2, 1)] = c(-self.u_r);
        e_r[ix(2, 2)] = c(self.u_r);
        e_r[ix(3, 3)] = c(1.0);
        e_r[ix(4, 1)] = c(self.u_r);
        e_r[ix(4, 4)] = c(1.0);
        e_r[ix(5, 1)] = c(-self.v_r * self.nabla_ad_r);
        e_r[ix(5, 2)] = c(self.v_r * self.nabla_ad_r);
        e_r[ix(5, 5)] = c(1.0);
        e_r[ix(6, 6)] = c(1.0);
        // Apply the variables transformation
        let e_l = self.tr.trans_cond_st(cx, &e_l, N_E, 0, st, true)?;
        let e_r = self.tr.trans_cond_st(cx, &e_r, N_E, 1, st, true)?;
        Ok((
            std::array::from_fn(|k| e_l[k]),
            std::array::from_fn(|k| e_r[k]),
            ExtC::from_real(1.0),
        ))
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum NadDiffKind {
    Diff {
        df: Diff<NadEqns>,
        /// `df%eq`, stenciled at the midpoint.
        mid_eq: NadEqns,
        dx: f64,
        omega_rot: f64,
    },
    Match(NadMatch),
}

/// `nad_diff_t` (`nad_diff_m.fypp:77-198`): the difference schemes of
/// `diff_factory_m.fypp` (with `TRAPZ` weights of `nad_diff_t_`) and
/// segment `nad_match_t`.
#[derive(Debug, Clone)]
pub struct NadDiff {
    kind: NadDiffKind,
}

impl NadDiff {
    /// `nad_diff_t(cx, pt_a, pt_b, md_p, nm_p, os_p)`
    /// (`nad_diff_m.fypp:77-123`).
    ///
    /// # Errors
    ///
    /// Stencil errors; invalid options (`ABORT`).
    pub fn new(
        cx: &Context<'_>,
        pt_a: Point,
        pt_b: Point,
        md_p: &ModePar,
        nm_p: &NumPar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        if pt_a.s != pt_b.s {
            return Ok(Self {
                kind: NadDiffKind::Match(NadMatch::new(
                    cx, pt_a, pt_b, md_p, os_p,
                )?),
            });
        }
        // Regular subinterval; use difference equations
        let eq = NadEqns::new(cx, md_p, os_p)?;
        let scheme = diff_scheme(&nm_p.diff_scheme)?;
        let w: Option<&[f64]> = if scheme == DiffScheme::Trapz {
            Some(&[0.5, 0.5, 0.5, 0.5, 0.0, 1.0])
        } else {
            None
        };
        let df = Diff::new::<Cplx>(eq.clone(), cx, pt_a, pt_b, scheme, w)?;
        // Set up midpoint eqns_t (used for regularization of Magnus schemes)
        let dx = pt_b.x - pt_a.x;
        let pt_m = Point {
            s: pt_a.s,
            x: pt_a.x + 0.5 * dx,
        };
        let mut mid_eq = eq;
        mid_eq.stencil(cx, &[pt_m])?;
        // Set up midpoint Omega_rot (used for regularization of colloc
        // schemes)
        let omega_rot = cx.omega_rot(pt_m)?;
        Ok(Self {
            kind: NadDiffKind::Diff {
                df,
                mid_eq,
                dx,
                omega_rot,
            },
        })
    }

    /// `build(st, E_l, E_r, scl)` (`nad_diff_m.fypp:142-198`).
    ///
    /// # Errors
    ///
    /// Context, eigendecomposition, and model errors.
    pub fn build(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        self.build_st(cx, &state_c(omega))
    }

    /// [`Self::build`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context, eigendecomposition, and model errors.
    pub fn build_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        let NadDiffKind::Diff {
            df,
            mid_eq,
            dx,
            omega_rot,
        } = &self.kind
        else {
            let NadDiffKind::Match(mt) = &self.kind else {
                unreachable!("two variants")
            };
            return mt.build_st(cx, st);
        };
        let (e_l, e_r, mut scl) = df.build::<Cplx>(cx, *st)?;
        // Apply regularization corrections
        if df.is_magnus() {
            // Rescale by the uncoupled eigenvalues, in order to help the root
            // finder (MAGNUS_EIGVAL_MASK = [.FALSE.,.FALSE.,.TRUE.])
            let a = mid_eq.a_st(cx, 0, st)?;
            let _lambda1 = sqrt_c(a[ix(2, 1)] * a[ix(1, 2)]);
            let _lambda2 = sqrt_c(a[ix(4, 3)] * a[ix(3, 4)]);
            let lambda3 = sqrt_c(a[ix(6, 5)] * a[ix(5, 6)]);
            // -SUM(lambda, MASK)*dx = -(SUM*dx): SUM accumulates from
            // (+0,+0) (pxor at nad_diff_m.o build+0x575, masked addpd at
            // +0x59e), the real dx widens to a full complex product
            // (+0x5c8..0x5f3) and the sign flip is last (xorpd with the sign
            // mask at +0x603).
            let sum = Cplx::new(0.0, 0.0) + lambda3;
            let arg = -sum.mul_real(*dx);
            scl = scl.times(ExtC::from_cplx(arg).exp());
        } else if df.is_colloc() {
            let omega_c = cx.omega_c_c(*omega_rot, st.omega);
            scl = scl.divide(ExtC::from_cplx(sqrt_c(omega_c)));
        }
        Ok((
            std::array::from_fn(|k| e_l[k]),
            std::array::from_fn(|k| e_r[k]),
            scl,
        ))
    }
}
