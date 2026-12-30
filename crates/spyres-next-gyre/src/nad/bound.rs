// SPDX-License-Identifier: GPL-3.0-only
//! Nonadiabatic boundary conditions (`nad_bound_m`).

use crate::atmos::{
    atmos_chi_c, eval_atmos_coeffs_isothrm, eval_atmos_coeffs_unno,
};
use crate::context::{Context, StateC};
use crate::crmath::sqrt_c;
use crate::fcomplex::Cplx;
use crate::grid::Point;
use crate::model::idx;
use crate::par::{ModePar, OscPar};
use crate::GyreError;

use super::trans::NadTrans;
use super::{c, state_c};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NadInnerBound {
    Regular,
    ZeroR,
    ZeroH,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NadOuterBound {
    Vacuum,
    Dziem,
    Isothrm,
    Unno,
    Jcd,
}

// `J_V` ... `J_UPS_T` (`nad_bound_m.fypp:57-64`), 0-based.
const J_V: usize = 0;
const J_AS: usize = 1;
const J_U: usize = 2;
const J_C_1: usize = 3;
const J_GAMMA_1: usize = 4;
const J_NABLA_AD: usize = 5;
const J_C_THN: usize = 6;
const J_LAST: usize = 8;

/// `nad_bound_t` (`nad/nad_bound_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadBound {
    tr: NadTrans,
    alpha_grv: f64,
    alpha_gbc: f64,
    alpha_rht: f64,
    alpha_omg: f64,
    inner: NadInnerBound,
    outer: NadOuterBound,
    branch_o: String,
    /// `coeff(1:2, J_V:J_UPS_T)`; entries the stencil leaves unset are 0.
    coeff: [[f64; J_LAST]; 2],
    pt: [Point; 2],
}

pub(super) fn bx(i: usize, j: usize) -> usize {
    (i - 1) + 3 * (j - 1)
}

impl NadBound {
    /// `n_i`, `n_o`, `n_e`.
    pub const N_I: usize = 3;
    /// See [`Self::N_I`].
    pub const N_O: usize = 3;
    /// See [`Self::N_I`].
    pub const N_E: usize = 6;

    /// `nad_bound_t(cx, md_p, os_p)` (`nad_bound_m.fypp:116-208`) and
    /// `stencil_` (`:212-286`).
    ///
    /// # Errors
    ///
    /// Invalid options (`ABORT`), boundary-condition assertions, and model
    /// evaluation errors.
    pub fn new(
        cx: &Context<'_>,
        md_p: &ModePar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let tr = NadTrans::new(md_p, os_p)?;
        let ml = cx.ml;
        let (pt_i, pt_o) = (cx.pt_i, cx.pt_o);
        let inner = match os_p.inner_bound.as_str() {
            "REGULAR" => {
                if pt_i.x != 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x /= 0",
                    ));
                }
                NadInnerBound::Regular
            }
            "ZERO_R" => {
                if pt_i.x == 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x == 0",
                    ));
                }
                NadInnerBound::ZeroR
            }
            "ZERO_H" => {
                if pt_i.x == 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x == 0",
                    ));
                }
                NadInnerBound::ZeroH
            }
            _ => return Err(GyreError::Abort("invalid inner_bound")),
        };
        let outer = match os_p.outer_bound.as_str() {
            "VACUUM" => NadOuterBound::Vacuum,
            "DZIEM" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Dziem
                }
            }
            "ISOTHERMAL" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Isothrm
                }
            }
            "UNNO" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Unno
                }
            }
            "JCD" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Jcd
                }
            }
            _ => return Err(GyreError::Abort("invalid outer_bound")),
        };
        let alpha_omg = match os_p.time_factor.as_str() {
            "OSC" => 1.0,
            "EXP" => -1.0,
            _ => return Err(GyreError::Abort("invalid time_factor")),
        };
        let mut bd = Self {
            tr,
            alpha_grv: os_p.alpha_grv,
            alpha_gbc: os_p.alpha_gbc,
            alpha_rht: os_p.alpha_rht,
            alpha_omg,
            inner,
            outer,
            branch_o: os_p.outer_bound_branch.clone(),
            coeff: [[0.0; J_LAST]; 2],
            pt: [pt_i, pt_o],
        };
        bd.stencil(cx, pt_i, pt_o)?;
        Ok(bd)
    }

    /// `stencil_(pt_i, pt_o)` (`nad_bound_m.fypp:212-286`).
    pub(super) fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt_i: Point,
        pt_o: Point,
    ) -> Result<(), GyreError> {
        let ml = cx.ml;
        ml.check(&[
            idx::V_2,
            idx::U,
            idx::C_1,
            idx::GAMMA_1,
            idx::NABLA_AD,
            idx::C_THN,
        ])?;
        self.coeff = [[0.0; J_LAST]; 2];
        match self.inner {
            NadInnerBound::Regular => {
                self.coeff[0][J_C_1] = ml.coeff(idx::C_1, pt_i)?;
            }
            NadInnerBound::ZeroR | NadInnerBound::ZeroH => {}
        }
        match self.outer {
            NadOuterBound::Vacuum => {
                self.coeff[1][J_V] =
                    ml.coeff(idx::V_2, pt_o)? * (pt_o.x * pt_o.x);
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
            NadOuterBound::Dziem => {
                self.coeff[1][J_V] =
                    ml.coeff(idx::V_2, pt_o)? * (pt_o.x * pt_o.x);
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
                self.coeff[1][J_C_1] = ml.coeff(idx::C_1, pt_o)?;
            }
            NadOuterBound::Isothrm | NadOuterBound::Jcd => {
                let (v, a_s, c_1, gamma_1) =
                    eval_atmos_coeffs_isothrm(ml, pt_o)?;
                self.coeff[1][J_V] = v;
                self.coeff[1][J_AS] = a_s;
                self.coeff[1][J_C_1] = c_1;
                self.coeff[1][J_GAMMA_1] = gamma_1;
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
            NadOuterBound::Unno => {
                let (v, a_s, c_1, gamma_1) = eval_atmos_coeffs_unno(ml, pt_o)?;
                self.coeff[1][J_V] = v;
                self.coeff[1][J_AS] = a_s;
                self.coeff[1][J_C_1] = c_1;
                self.coeff[1][J_GAMMA_1] = gamma_1;
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
        }
        self.coeff[1][J_NABLA_AD] = ml.coeff(idx::NABLA_AD, pt_o)?;
        self.coeff[1][J_C_THN] = ml.coeff(idx::C_THN, pt_o)?;
        self.tr.stencil(cx, &[pt_i, pt_o])?;
        self.pt = [pt_i, pt_o];
        Ok(())
    }

    /// `build_i(st, B, scl)` (`nad_bound_m.fypp:290-318`) with
    /// `build_regular_i_`, `build_zero_r_i_` and `build_zero_h_i_`
    /// (`:322-491`): `B(3, 6)` column-major.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_i(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        self.build_i_st(cx, &state_c(omega))
    }

    /// [`Self::build_i`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_i_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        let omega = st.omega;
        let alpha_grv = self.alpha_grv;
        let mut b = [c(0.0); 18];
        match self.inner {
            NadInnerBound::Regular => {
                let c_1 = self.coeff[0][J_C_1];
                let omega_rot = cx.omega_rot(self.pt[0])?;
                let omega_c = cx.omega_c_c(omega_rot, omega);
                let l_i = cx.l_e_c_st(omega_rot, st)?;
                b[bx(1, 1)] = c(c_1 * self.alpha_omg) * omega_c.powi2();
                b[bx(1, 2)] = -l_i;
                b[bx(1, 3)] = c(alpha_grv) * (-l_i);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                b[bx(2, 1)] = c(alpha_grv * 0.0);
                b[bx(2, 2)] = c(alpha_grv * 0.0);
                b[bx(2, 3)] = c(alpha_grv) * l_i;
                b[bx(2, 4)] = c((-alpha_grv) + (1.0 - alpha_grv));
                b[bx(2, 5)] = c(alpha_grv * 0.0);
                b[bx(2, 6)] = c(alpha_grv * 0.0);
                b[bx(3, 1)] = c(0.0);
                b[bx(3, 2)] = c(0.0);
                b[bx(3, 3)] = c(alpha_grv * 0.0);
                b[bx(3, 4)] = c(alpha_grv * 0.0);
                b[bx(3, 5)] = c(1.0);
                b[bx(3, 6)] = c(0.0);
            }
            NadInnerBound::ZeroR => {
                b[bx(1, 1)] = c(1.0);
                b[bx(1, 2)] = c(0.0);
                b[bx(1, 3)] = c(alpha_grv * 0.0);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                b[bx(2, 1)] = c(alpha_grv * 0.0);
                b[bx(2, 2)] = c(alpha_grv * 0.0);
                b[bx(2, 3)] = c(alpha_grv * 0.0);
                b[bx(2, 4)] = c(alpha_grv * 1.0 + (1.0 - alpha_grv));
                b[bx(2, 5)] = c(alpha_grv * 0.0);
                b[bx(2, 6)] = c(alpha_grv * 0.0);
                b[bx(3, 1)] = c(0.0);
                b[bx(3, 2)] = c(0.0);
                b[bx(3, 3)] = c(alpha_grv * 0.0);
                b[bx(3, 4)] = c(alpha_grv * 0.0);
                b[bx(3, 5)] = c(1.0);
                b[bx(3, 6)] = c(0.0);
            }
            NadInnerBound::ZeroH => {
                b[bx(1, 1)] = c(0.0);
                b[bx(1, 2)] = c(1.0);
                b[bx(1, 3)] = c(alpha_grv * 1.0);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                b[bx(2, 1)] = c(alpha_grv * 0.0);
                b[bx(2, 2)] = c(alpha_grv * 0.0);
                b[bx(2, 3)] = c(alpha_grv * 0.0);
                b[bx(2, 4)] = c(alpha_grv * 1.0 + (1.0 - alpha_grv));
                b[bx(2, 5)] = c(alpha_grv * 0.0);
                b[bx(2, 6)] = c(alpha_grv * 0.0);
                b[bx(3, 1)] = c(0.0);
                b[bx(3, 2)] = c(0.0);
                b[bx(3, 3)] = c(alpha_grv * 0.0);
                b[bx(3, 4)] = c(alpha_grv * 0.0);
                b[bx(3, 5)] = c(1.0);
                b[bx(3, 6)] = c(0.0);
            }
        }
        let r = self.tr.trans_cond_st(cx, &b, 3, 0, st, true)?;
        Ok((std::array::from_fn(|k| r[k]), [c(1.0); 3]))
    }

    /// `build_o(st, B, scl)` (`nad_bound_m.fypp:495-531`) over the outer
    /// boundary builders (`:535-...`): `B(3, 6)` column-major.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_o(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        self.build_o_st(cx, &state_c(omega))
    }

    /// [`Self::build_o`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_o_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        let omega = st.omega;
        let [v, a_s, u, c_1, gamma_1, nabla_ad, c_thn, _] = self.coeff[1];
        let (alpha_grv, alpha_gbc, alpha_rht, alpha_omg) = (
            self.alpha_grv,
            self.alpha_gbc,
            self.alpha_rht,
            self.alpha_omg,
        );
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let omega_c = cx.omega_c_c(omega_rot, omega);
        let i_omega_c = Cplx::new(0.0, 1.0) * sqrt_c(c(alpha_omg)) * omega_c;
        let l_e = cx.l_e_c_st(omega_rot, st)?;
        let f_rht = c(1.0) - c(0.25 * alpha_rht) * i_omega_c * c(c_thn);
        let mut b = [c(0.0); 18];
        // Rows 2 and 3 are common to every outer type
        // (`B(2,:)` and `B(3,:)` of each `build_*_o_`).
        let common = |b: &mut [Cplx; 18]| {
            b[bx(2, 1)] = c(alpha_grv * alpha_gbc * u);
            b[bx(2, 2)] = c(alpha_grv * 0.0);
            b[bx(2, 3)] = c(alpha_grv) * (l_e + c(1.0)) + c(1.0 - alpha_grv);
            b[bx(2, 4)] = c(alpha_grv * 1.0);
            b[bx(2, 5)] = c(alpha_grv * 0.0);
            b[bx(2, 6)] = c(alpha_grv * 0.0);
            b[bx(3, 1)] = c(2.0 - 4.0 * nabla_ad * v);
            b[bx(3, 2)] = c(4.0 * nabla_ad * v);
            b[bx(3, 3)] = c(alpha_grv * 0.0);
            b[bx(3, 4)] = c(alpha_grv * 0.0);
            b[bx(3, 5)] = c(4.0) * f_rht;
            b[bx(3, 6)] = c(-1.0);
        };
        // c_1*alpha_omg*omega_c**2
        let c1ao2 = c(c_1 * alpha_omg) * omega_c.powi2();
        match self.outer {
            NadOuterBound::Vacuum => {
                // build_vacuum_o_ (nad_bound_m.fypp:535-...)
                b[bx(1, 1)] = c(1.0);
                b[bx(1, 2)] = c(-1.0);
                b[bx(1, 3)] = c(alpha_grv * 0.0);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
            NadOuterBound::Dziem => {
                // build_dziem_o_
                let lambda = cx.lambda_c_st(omega_rot, st)?;
                b[bx(1, 1)] = c(1.0) + (lambda / c1ao2 - c(4.0) - c1ao2) / c(v);
                b[bx(1, 2)] = c(-1.0);
                b[bx(1, 3)] =
                    c(alpha_grv) * ((lambda / c1ao2 - l_e - c(1.0)) / c(v));
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
            NadOuterBound::Isothrm | NadOuterBound::Unno => {
                // build_decomp_o_
                let lambda = cx.lambda_c_st(omega_rot, st)?;
                let a_11 = c(v / gamma_1 - 3.0);
                let a_12 = lambda / c1ao2 - c(v / gamma_1);
                let a_13 = c(alpha_grv) * (lambda / c1ao2);
                let a_14 = c(alpha_grv * 0.0);
                let a_23 = c(alpha_grv * 0.0);
                let a_24 = c(-alpha_grv);
                let chi = atmos_chi_c(
                    v,
                    a_s,
                    c_1,
                    gamma_1,
                    alpha_omg,
                    omega_c,
                    lambda,
                    &self.branch_o,
                )?;
                // H_(l, chi); upstream bug reproduced: #1362
                // (nad_bound_m.fypp:793-794): the denominator subtracts a_12
                // where the adiabatic H_ subtracts a_22.
                let h_ = |l: Cplx, chi: Cplx| -> Cplx {
                    ((a_11 - chi) * (a_13 - a_14 * (c(1.0) - l))
                        + a_12 * (a_23 - a_24 * (c(1.0) - l)))
                        / (chi + l - a_11 - a_12)
                };
                let g_1 = (l_e * h_(-l_e, chi)
                    + (l_e + c(1.0)) * h_(l_e + c(1.0), chi))
                    / (Cplx::real_mul(2.0, l_e) + c(1.0));
                let g_2 = (h_(-l_e, chi) - h_(l_e + c(1.0), chi))
                    / (Cplx::real_mul(2.0, l_e) + c(1.0));
                b[bx(1, 1)] = -(chi - a_11);
                b[bx(1, 2)] = a_12;
                // -alpha_grv*G_1 = -(alpha_grv*G_1): the widened product, then
                // xorpd .LC42 on both parts (nad_bound_m.o build_decomp_o_
                // +0xb49 and +0xb57, the real part first)
                b[bx(1, 3)] = -(c(alpha_grv) * g_1);
                b[bx(1, 4)] = c(alpha_grv) * g_2;
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
            NadOuterBound::Jcd => {
                // build_jcd_o_
                let lambda = cx.lambda_c_st(omega_rot, st)?;
                let chi = atmos_chi_c(
                    v,
                    a_s,
                    c_1,
                    gamma_1,
                    alpha_omg,
                    omega_c,
                    lambda,
                    &self.branch_o,
                )?;
                let b_11 = c(v / gamma_1 - 3.0);
                let b_12 = lambda / c1ao2 - c(v / gamma_1);
                b[bx(1, 1)] = chi - b_11;
                b[bx(1, 2)] = -b_12;
                b[bx(1, 3)] = c(alpha_grv)
                    * ((lambda / c1ao2 - l_e - c(1.0)) * b_12
                        / c(v / gamma_1 + a_s));
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
        }
        let r = self.tr.trans_cond_st(cx, &b, 3, 1, st, true)?;
        Ok((std::array::from_fn(|k| r[k]), [c(1.0); 3]))
    }
}
