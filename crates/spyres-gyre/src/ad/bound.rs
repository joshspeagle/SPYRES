// SPDX-License-Identifier: GPL-3.0-only
//! Adiabatic boundary conditions (`ad_bound_m`).

use crate::atmos::{eval_atmos_coeffs_isothrm, eval_atmos_coeffs_unno};
use crate::context::Context;
use crate::grid::Point;
use crate::model::idx;
use crate::par::{ModePar, OscPar};
use crate::rad::atmos_chi_r;
use crate::GyreError;

use super::diff::bx;
use super::sq;
use super::trans::AdTrans;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdInnerBound {
    Regular,
    ZeroR,
    ZeroH,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdOuterBound {
    Vacuum,
    Dziem,
    Isothrm,
    Unno,
    Jcd,
    Gamma1,
    Gamma2,
}

// `J_V`, `J_AS`, `J_U`, `J_C_1`, `J_GAMMA_1` (`ad_bound_m.fypp:56-60`), 0-based.
const J_V: usize = 0;
const J_AS: usize = 1;
const J_U: usize = 2;
const J_C_1: usize = 3;
const J_GAMMA_1: usize = 4;

/// `ad_bound_t` (`ad/ad_bound_m.fypp`).
#[derive(Debug, Clone)]
pub struct AdBound {
    tr: AdTrans,
    alpha_grv: f64,
    alpha_gbc: f64,
    alpha_omg: f64,
    inner: AdInnerBound,
    outer: AdOuterBound,
    /// `coeff(1:2, J_V:J_GAMMA_1)`; entries the stencil leaves unset are 0.
    coeff: [[f64; 5]; 2],
    pt: [Point; 2],
}

impl AdBound {
    /// `n_i`, `n_o`, `n_e`.
    pub const N_I: usize = 2;
    /// See [`Self::N_I`].
    pub const N_O: usize = 2;
    /// See [`Self::N_I`].
    pub const N_E: usize = 4;

    /// `ad_bound_t(cx, md_p, os_p)` (`ad_bound_m.fypp:110-203`) and
    /// `stencil_` (`:207-277`).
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
        let tr = AdTrans::new(md_p, os_p)?;
        let ml = cx.ml;
        let (pt_i, pt_o) = (cx.pt_i, cx.pt_o);
        let inner = match os_p.inner_bound.as_str() {
            "REGULAR" => {
                if pt_i.x != 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x /= 0",
                    ));
                }
                AdInnerBound::Regular
            }
            "ZERO_R" => {
                if pt_i.x == 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x == 0",
                    ));
                }
                AdInnerBound::ZeroR
            }
            "ZERO_H" => {
                if pt_i.x == 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x == 0",
                    ));
                }
                AdInnerBound::ZeroH
            }
            _ => return Err(GyreError::Abort("invalid inner_bound")),
        };
        let outer = match os_p.outer_bound.as_str() {
            "VACUUM" => AdOuterBound::Vacuum,
            "DZIEM" => {
                if ml.is_vacuum(pt_o)? {
                    AdOuterBound::Vacuum
                } else {
                    AdOuterBound::Dziem
                }
            }
            "ISOTHERMAL" => {
                if ml.is_vacuum(pt_o)? {
                    AdOuterBound::Vacuum
                } else {
                    AdOuterBound::Isothrm
                }
            }
            "UNNO" => {
                if ml.is_vacuum(pt_o)? {
                    AdOuterBound::Vacuum
                } else {
                    AdOuterBound::Unno
                }
            }
            "JCD" => {
                if ml.is_vacuum(pt_o)? {
                    AdOuterBound::Vacuum
                } else {
                    AdOuterBound::Jcd
                }
            }
            "GAMMA1" => AdOuterBound::Gamma1,
            "GAMMA2" => AdOuterBound::Gamma2,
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
            alpha_omg,
            inner,
            outer,
            coeff: [[0.0; 5]; 2],
            pt: [pt_i, pt_o],
        };
        bd.stencil(cx, pt_i, pt_o)?;
        Ok(bd)
    }

    /// `stencil_(pt_i, pt_o)` (`ad_bound_m.fypp:207-277`).
    pub(super) fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt_i: Point,
        pt_o: Point,
    ) -> Result<(), GyreError> {
        let ml = cx.ml;
        ml.check(&[idx::V_2, idx::U, idx::C_1, idx::GAMMA_1])?;
        self.coeff = [[0.0; 5]; 2];
        match self.inner {
            AdInnerBound::Regular => {
                self.coeff[0][J_C_1] = ml.coeff(idx::C_1, pt_i)?;
            }
            AdInnerBound::ZeroR | AdInnerBound::ZeroH => {}
        }
        match self.outer {
            AdOuterBound::Vacuum => {
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
            AdOuterBound::Dziem => {
                self.coeff[1][J_V] = ml.coeff(idx::V_2, pt_o)? * sq(pt_o.x);
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
                self.coeff[1][J_C_1] = ml.coeff(idx::C_1, pt_o)?;
            }
            AdOuterBound::Isothrm | AdOuterBound::Jcd => {
                let (v, a_s, c_1, gamma_1) =
                    eval_atmos_coeffs_isothrm(ml, pt_o)?;
                self.coeff[1][J_V] = v;
                self.coeff[1][J_AS] = a_s;
                self.coeff[1][J_C_1] = c_1;
                self.coeff[1][J_GAMMA_1] = gamma_1;
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
            AdOuterBound::Unno => {
                let (v, a_s, c_1, gamma_1) = eval_atmos_coeffs_unno(ml, pt_o)?;
                self.coeff[1][J_V] = v;
                self.coeff[1][J_AS] = a_s;
                self.coeff[1][J_C_1] = c_1;
                self.coeff[1][J_GAMMA_1] = gamma_1;
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
            AdOuterBound::Gamma1 => {}
            AdOuterBound::Gamma2 => {
                self.coeff[1][J_C_1] = ml.coeff(idx::C_1, pt_o)?;
                self.coeff[1][J_GAMMA_1] = ml.coeff(idx::GAMMA_1, pt_o)?;
                self.coeff[1][J_V] = ml.coeff(idx::V_2, pt_o)?;
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
        }
        self.tr.stencil(cx, &[pt_i, pt_o])?;
        self.pt = [pt_i, pt_o];
        Ok(())
    }

    /// `build_i(st, B, scl)` (`ad_bound_m.fypp:281-309`) with
    /// `build_regular_i_`, `build_zero_r_i_` and `build_zero_h_i_`
    /// (`:313-447`): `B(2, 4)` column-major.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_i(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<([f64; 8], [f64; 2]), GyreError> {
        let mut b = [0.0_f64; 8];
        let bx = |i: usize, j: usize| (i - 1) + 2 * (j - 1);
        let alpha_grv = self.alpha_grv;
        match self.inner {
            AdInnerBound::Regular => {
                let c_1 = self.coeff[0][J_C_1];
                let omega_rot = cx.omega_rot(self.pt[0])?;
                let omega_c = cx.omega_c_r(omega_rot, omega);
                let l_i = cx.l_e_r(omega_rot, omega)?;
                b[bx(1, 1)] = c_1 * self.alpha_omg * sq(omega_c);
                b[bx(1, 2)] = -l_i;
                b[bx(1, 3)] = alpha_grv * (-l_i);
                b[bx(1, 4)] = alpha_grv * 0.0;
                b[bx(2, 1)] = alpha_grv * 0.0;
                b[bx(2, 2)] = alpha_grv * 0.0;
                b[bx(2, 3)] = alpha_grv * l_i;
                b[bx(2, 4)] = (-alpha_grv) + (1.0 - alpha_grv);
            }
            AdInnerBound::ZeroR => {
                b[bx(1, 1)] = 1.0;
                b[bx(1, 2)] = 0.0;
                b[bx(1, 3)] = alpha_grv * 0.0;
                b[bx(1, 4)] = alpha_grv * 0.0;
                b[bx(2, 1)] = alpha_grv * 0.0;
                b[bx(2, 2)] = alpha_grv * 0.0;
                b[bx(2, 3)] = alpha_grv * 0.0;
                b[bx(2, 4)] = alpha_grv * 1.0 + (1.0 - alpha_grv);
            }
            AdInnerBound::ZeroH => {
                b[bx(1, 1)] = 0.0;
                b[bx(1, 2)] = 1.0;
                b[bx(1, 3)] = alpha_grv * 1.0;
                b[bx(1, 4)] = alpha_grv * 0.0;
                b[bx(2, 1)] = alpha_grv * 0.0;
                b[bx(2, 2)] = alpha_grv * 0.0;
                b[bx(2, 3)] = alpha_grv * 0.0;
                b[bx(2, 4)] = alpha_grv * 1.0 + (1.0 - alpha_grv);
            }
        }
        let b = self.tr.trans_cond_2x4(cx, &b, 0, omega)?;
        Ok((b, [1.0, 1.0]))
    }

    /// `build_o(st, B, scl)` (`ad_bound_m.fypp:451-487`) over the outer
    /// boundary builders (`:491-901`): `B(2, 4)` column-major.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_o(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<([f64; 8], [f64; 2]), GyreError> {
        let b = match self.outer {
            AdOuterBound::Vacuum => self.build_vacuum_o(cx, omega)?,
            AdOuterBound::Dziem => self.build_dziem_o(cx, omega)?,
            AdOuterBound::Isothrm | AdOuterBound::Unno => {
                self.build_decomp_o(cx, omega)?
            }
            AdOuterBound::Jcd => self.build_jcd_o(cx, omega)?,
            AdOuterBound::Gamma1 => self.build_gamma1_o(cx, omega)?,
            AdOuterBound::Gamma2 => self.build_gamma2_o(cx, omega)?,
        };
        let b = self.tr.trans_cond_2x4(cx, &b, 1, omega)?;
        Ok((b, [1.0, 1.0]))
    }

    /// `build_vacuum_o_` (`ad_bound_m.fypp:491-538`).
    fn build_vacuum_o(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<[f64; 8], GyreError> {
        let mut b = [0.0_f64; 8];
        let u = self.coeff[1][J_U];
        let (alpha_grv, alpha_gbc) = (self.alpha_grv, self.alpha_gbc);
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let l_e = cx.l_e_r(omega_rot, omega)?;
        b[bx(1, 1)] = 1.0;
        b[bx(1, 2)] = -1.0;
        b[bx(1, 3)] = alpha_grv * 0.0;
        b[bx(1, 4)] = alpha_grv * 0.0;
        b[bx(2, 1)] = alpha_grv * alpha_gbc * u;
        b[bx(2, 2)] = alpha_grv * 0.0;
        b[bx(2, 3)] = alpha_grv * (l_e + 1.0) + (1.0 - alpha_grv);
        b[bx(2, 4)] = alpha_grv * 1.0;
        Ok(b)
    }

    /// `build_dziem_o_` (`ad_bound_m.fypp:542-597`).
    fn build_dziem_o(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<[f64; 8], GyreError> {
        let mut b = [0.0_f64; 8];
        let (v, u, c_1) =
            (self.coeff[1][J_V], self.coeff[1][J_U], self.coeff[1][J_C_1]);
        let (alpha_grv, alpha_gbc, alpha_omg) =
            (self.alpha_grv, self.alpha_gbc, self.alpha_omg);
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let omega_c = cx.omega_c_r(omega_rot, omega);
        let lambda = cx.lambda_r(omega_rot, omega)?;
        let l_e = cx.l_e_r(omega_rot, omega)?;
        b[bx(1, 1)] = 1.0
            + (lambda / (c_1 * alpha_omg * sq(omega_c))
                - 4.0
                - c_1 * alpha_omg * sq(omega_c))
                / v;
        b[bx(1, 2)] = -1.0;
        b[bx(1, 3)] = alpha_grv
            * ((lambda / (c_1 * alpha_omg * sq(omega_c)) - l_e - 1.0) / v);
        b[bx(1, 4)] = alpha_grv * 0.0;
        b[bx(2, 1)] = alpha_grv * alpha_gbc * u;
        b[bx(2, 2)] = alpha_grv * 0.0;
        b[bx(2, 3)] = alpha_grv * (l_e + 1.0) + (1.0 - alpha_grv);
        b[bx(2, 4)] = alpha_grv * 1.0;
        Ok(b)
    }

    /// `build_decomp_o_` (`ad_bound_m.fypp:601-711`), with its internal
    /// function `H_`.
    fn build_decomp_o(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<[f64; 8], GyreError> {
        let mut b = [0.0_f64; 8];
        let [v, a_s, u, c_1, gamma_1] = self.coeff[1];
        let (alpha_grv, alpha_gbc, alpha_omg) =
            (self.alpha_grv, self.alpha_gbc, self.alpha_omg);
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let omega_c = cx.omega_c_r(omega_rot, omega);
        let lambda = cx.lambda_r(omega_rot, omega)?;
        let l_e = cx.l_e_r(omega_rot, omega)?;
        let a_11 = v / gamma_1 - 3.0;
        let a_12 = lambda / (c_1 * alpha_omg * sq(omega_c)) - v / gamma_1;
        let a_13 = alpha_grv * (lambda / (c_1 * alpha_omg * sq(omega_c)));
        let a_14 = alpha_grv * 0.0;
        let a_22 = a_s + 1.0;
        let a_23 = alpha_grv * 0.0;
        let a_24 = -alpha_grv;
        let chi = atmos_chi_r(v, a_s, c_1, gamma_1, alpha_omg, omega_c, lambda);
        // `H_(l, chi)` (`ad_bound_m.fypp:693-709`)
        let h_ = |l: f64, chi: f64| -> f64 {
            ((a_11 - chi) * (a_13 - a_14 * (1.0 - l))
                + a_12 * (a_23 - a_24 * (1.0 - l)))
                / (chi + l - a_11 - a_22)
        };
        let g_1 = (l_e * h_(-l_e, chi) + (l_e + 1.0) * h_(l_e + 1.0, chi))
            / (2.0 * l_e + 1.0);
        let g_2 = (h_(-l_e, chi) - h_(l_e + 1.0, chi)) / (2.0 * l_e + 1.0);
        b[bx(1, 1)] = -(chi - a_11);
        b[bx(1, 2)] = a_12;
        b[bx(1, 3)] = -alpha_grv * g_1;
        b[bx(1, 4)] = alpha_grv * g_2;
        b[bx(2, 1)] = alpha_grv * alpha_gbc * u;
        b[bx(2, 2)] = alpha_grv * 0.0;
        b[bx(2, 3)] = alpha_grv * (l_e + 1.0) + (1.0 - alpha_grv);
        b[bx(2, 4)] = alpha_grv * 1.0;
        Ok(b)
    }

    /// `build_jcd_o_` (`ad_bound_m.fypp:715-780`).
    fn build_jcd_o(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<[f64; 8], GyreError> {
        let mut b = [0.0_f64; 8];
        let [v, a_s, u, c_1, gamma_1] = self.coeff[1];
        let (alpha_grv, alpha_gbc, alpha_omg) =
            (self.alpha_grv, self.alpha_gbc, self.alpha_omg);
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let omega_c = cx.omega_c_r(omega_rot, omega);
        let lambda = cx.lambda_r(omega_rot, omega)?;
        let l_e = cx.l_e_r(omega_rot, omega)?;
        let chi = atmos_chi_r(v, a_s, c_1, gamma_1, alpha_omg, omega_c, lambda);
        let b_11 = v / gamma_1 - 3.0;
        let b_12 = lambda / (c_1 * alpha_omg * sq(omega_c)) - v / gamma_1;
        b[bx(1, 1)] = chi - b_11;
        b[bx(1, 2)] = -b_12;
        b[bx(1, 3)] = alpha_grv
            * ((lambda / (c_1 * alpha_omg * sq(omega_c)) - l_e - 1.0) * b_12
                / (v / gamma_1 + a_s));
        b[bx(1, 4)] = alpha_grv * 0.0;
        b[bx(2, 1)] = alpha_grv * alpha_gbc * u;
        b[bx(2, 2)] = alpha_grv * 0.0;
        b[bx(2, 3)] = alpha_grv * (l_e + 1.0) + (1.0 - alpha_grv);
        b[bx(2, 4)] = alpha_grv * 1.0;
        Ok(b)
    }

    /// `build_gamma1_o_` (`ad_bound_m.fypp:784-835`).
    fn build_gamma1_o(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<[f64; 8], GyreError> {
        let mut b = [0.0_f64; 8];
        let alpha_grv = self.alpha_grv;
        // Evaluated upstream (`Omega_rot`, `omega_c`, `l_e`, `lambda`) though
        // unused; the context calls have no side effects beyond errors.
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let _omega_c = cx.omega_c_r(omega_rot, omega);
        let _l_e = cx.l_e_r(omega_rot, omega)?;
        let _lambda = cx.lambda_r(omega_rot, omega)?;
        b[bx(1, 1)] = 1.0;
        b[bx(1, 2)] = 0.0;
        b[bx(1, 3)] = 0.0;
        b[bx(1, 4)] = 0.0;
        b[bx(2, 1)] = 0.0;
        b[bx(2, 2)] = 1.0;
        b[bx(2, 3)] = alpha_grv * 1.0;
        b[bx(2, 4)] = 0.0;
        Ok(b)
    }

    /// `build_gamma2_o_` (`ad_bound_m.fypp:839-901`).
    fn build_gamma2_o(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<[f64; 8], GyreError> {
        let mut b = [0.0_f64; 8];
        let [v, _, _, c_1, gamma_1] = self.coeff[1];
        let alpha_grv = self.alpha_grv;
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let omega_c = cx.omega_c_r(omega_rot, omega);
        let l_e = cx.l_e_r(omega_rot, omega)?;
        let lambda = cx.lambda_r(omega_rot, omega)?;
        // xi_r ~ r^-(l+2)
        b[bx(1, 1)] = v / gamma_1 + l_e;
        b[bx(1, 2)] = lambda / c_1 / sq(omega_c);
        b[bx(1, 3)] = lambda / c_1 / sq(omega_c);
        b[bx(1, 4)] = 0.0;
        b[bx(2, 1)] = alpha_grv * 0.0;
        b[bx(2, 2)] = alpha_grv * 0.0;
        b[bx(2, 3)] = alpha_grv * (l_e + 1.0) + (1.0 - alpha_grv);
        b[bx(2, 4)] = alpha_grv * 1.0;
        Ok(b)
    }
}
