// SPDX-License-Identifier: GPL-3.0-only
//! Adiabatic oscillation equations (`ad_eqns_m`).

use crate::context::Context;
use crate::diff::Eqns;
use crate::grid::Point;
use crate::model::idx;
use crate::par::{ModePar, OscPar};
use crate::GyreError;

use super::trans::AdTrans;
use super::{ix, sq, N_E};

#[derive(Debug, Clone, Copy)]
struct AdCoeff {
    v: f64,
    a_s: f64,
    u: f64,
    c_1: f64,
    gamma_1: f64,
}

/// `ad_eqns_t` (`ad/ad_eqns_m.fypp`).
#[derive(Debug, Clone)]
pub struct AdEqns {
    tr: AdTrans,
    alpha_grv: f64,
    alpha_gam: f64,
    alpha_pi: f64,
    alpha_omg: f64,
    x_atm: f64,
    coeff: Vec<AdCoeff>,
    pt: Vec<Point>,
}

impl AdEqns {
    /// `ad_eqns_t(cx, md_p, os_p)` (`ad_eqns_m.fypp:88-128`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Unported`] or invalid options.
    pub fn new(
        cx: &Context<'_>,
        md_p: &ModePar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let tr = AdTrans::new(md_p, os_p)?;
        let alpha_omg = match os_p.time_factor.as_str() {
            "OSC" => 1.0,
            "EXP" => -1.0,
            _ => return Err(GyreError::Abort("invalid time_factor")),
        };
        let x_atm = if os_p.x_atm < 0.0 {
            cx.pt_o.x
        } else {
            os_p.x_atm
        };
        Ok(Self {
            tr,
            alpha_grv: os_p.alpha_grv,
            alpha_gam: os_p.alpha_gam,
            alpha_pi: os_p.alpha_pi,
            alpha_omg,
            x_atm,
            coeff: Vec::new(),
            pt: Vec::new(),
        })
    }

    /// `stencil(pt)` (`ad_eqns_m.fypp:132-176`).
    ///
    /// # Errors
    ///
    /// Model evaluation errors; vacuum stencil point (`ASSERT`).
    pub fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt: &[Point],
    ) -> Result<(), GyreError> {
        let ml = cx.ml;
        ml.check(&[idx::V_2, idx::AS, idx::U, idx::C_1, idx::GAMMA_1])?;
        self.coeff = Vec::with_capacity(pt.len());
        for &p in pt {
            if ml.is_vacuum(p)? {
                return Err(GyreError::Assert(
                    "Attempt to stencil at vacuum point",
                ));
            }
            self.coeff.push(AdCoeff {
                v: ml.coeff(idx::V_2, p)? * sq(p.x),
                a_s: ml.coeff(idx::AS, p)?,
                u: ml.coeff(idx::U, p)?,
                c_1: ml.coeff(idx::C_1, p)?,
                gamma_1: ml.coeff(idx::GAMMA_1, p)?,
            });
        }
        self.tr.stencil(cx, pt)?;
        self.pt = pt.to_vec();
        Ok(())
    }

    /// `xA(i, st)` (`ad_eqns_m.fypp:199-269`).
    ///
    /// # Errors
    ///
    /// Context and model errors.
    pub fn xa(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        let co = self.coeff[i];
        let pt = self.pt[i];
        let omega_rot = cx.omega_rot(pt)?;
        let omega_rot_i = cx.omega_rot(cx.pt_i)?;
        let omega_c = cx.omega_c_r(omega_rot, omega);
        let lambda = cx.lambda_r(omega_rot, omega)?;
        let l_i = cx.l_e_r(omega_rot_i, omega)?;
        let ca = co.c_1 * self.alpha_omg * sq(omega_c);
        let mut a = [0.0_f64; 16];
        a[ix(1, 1)] = co.v / co.gamma_1 - 1.0 - l_i;
        a[ix(1, 2)] = lambda / ca - co.v / co.gamma_1 * self.alpha_gam;
        a[ix(1, 3)] = self.alpha_grv * (lambda / ca);
        a[ix(1, 4)] = self.alpha_grv * 0.0;

        let as_fac = if co.a_s > 0.0 {
            if pt.x < self.x_atm {
                self.alpha_pi
            } else {
                self.alpha_gam
            }
        } else {
            1.0
        };
        a[ix(2, 1)] = ca - co.a_s * as_fac;
        a[ix(2, 2)] = co.a_s - co.u + 3.0 - l_i;
        a[ix(2, 3)] = self.alpha_grv * 0.0;
        a[ix(2, 4)] = -self.alpha_grv;

        a[ix(3, 1)] = self.alpha_grv * 0.0;
        a[ix(3, 2)] = self.alpha_grv * 0.0;
        a[ix(3, 3)] = self.alpha_grv * (3.0 - co.u - l_i);
        a[ix(3, 4)] = self.alpha_grv * 1.0;

        a[ix(4, 1)] = self.alpha_grv * (co.u * co.a_s);
        a[ix(4, 2)] = self.alpha_grv * (co.u * co.v / co.gamma_1);
        a[ix(4, 3)] = self.alpha_grv * lambda;
        a[ix(4, 4)] = self.alpha_grv * (-co.u - l_i + 2.0);
        self.tr.trans_eqns(cx, &a, i, omega)
    }

    /// `A(i, st) = xA(i, st)/pt(i)%x` (`ad_eqns_m.fypp:180-195`).
    ///
    /// # Errors
    ///
    /// Context and model errors.
    pub fn a(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        let xa = self.xa(cx, i, omega)?;
        let x = self.pt[i].x;
        Ok(xa.map(|v| spyres_math::f_div_mesa(v, x)))
    }
}

impl Eqns<f64> for AdEqns {
    type State = f64;

    fn n_e(&self) -> usize {
        N_E
    }

    fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt: &[Point],
    ) -> Result<(), GyreError> {
        AdEqns::stencil(self, cx, pt)
    }

    fn a(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: f64,
    ) -> Result<Vec<f64>, GyreError> {
        Ok(AdEqns::a(self, cx, i, st)?.to_vec())
    }

    fn xa(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: f64,
    ) -> Result<Vec<f64>, GyreError> {
        Ok(AdEqns::xa(self, cx, i, st)?.to_vec())
    }
}
