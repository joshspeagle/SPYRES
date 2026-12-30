// SPDX-License-Identifier: GPL-3.0-only
//! Nonadiabatic oscillation equations (`nad_eqns_m`).

use crate::context::{Context, StateC};
use crate::crmath::sqrt_c;
use crate::diff::Eqns;
use crate::fcomplex::Cplx;
use crate::grid::Point;
use crate::model::idx;
use crate::par::{ModePar, OscPar};
use crate::GyreError;

use super::trans::NadTrans;
use super::{c, ix, N_E};

/// Stencilled coefficients of `nad_eqns_t` (`J_V .. J_KAP_T`).
#[derive(Debug, Clone, Copy)]
struct NadCoeff {
    v: f64,
    a_s: f64,
    u: f64,
    c_1: f64,
    gamma_1: f64,
    ups_t: f64,
    nabla_ad: f64,
    dnabla_ad: f64,
    nabla: f64,
    c_lum: f64,
    dc_lum: f64,
    c_rad: f64,
    dc_rad: f64,
    c_thn: f64,
    dc_thn: f64,
    c_thk: f64,
    c_eps: f64,
    c_egv: f64,
    kap_rho: f64,
    kap_t: f64,
}

/// `nad_eqns_t` (`nad_eqns_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadEqns {
    tr: NadTrans,
    alpha_grv: f64,
    alpha_thm: f64,
    alpha_hfl: f64,
    alpha_gam: f64,
    alpha_pi: f64,
    alpha_kar: f64,
    alpha_kat: f64,
    alpha_rht: f64,
    alpha_egv: f64,
    alpha_omg: f64,
    x_atm: f64,
    /// `conv_scheme == P4_CONV_SCHEME` (otherwise `P1_CONV_SCHEME`).
    conv_p4: bool,
    coeff: Vec<NadCoeff>,
    pt: Vec<Point>,
}

impl NadEqns {
    /// `nad_eqns_t(cx, md_p, os_p)` (`nad_eqns_m.fypp:115-170`).
    ///
    /// # Errors
    ///
    /// Invalid options (`ABORT`).
    pub fn new(
        cx: &Context<'_>,
        md_p: &ModePar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let tr = NadTrans::new(md_p, os_p)?;
        let alpha_omg = match os_p.time_factor.as_str() {
            "OSC" => 1.0,
            "EXP" => -1.0,
            _ => return Err(GyreError::Abort("invalid time_factor")),
        };
        let conv_p4 = match os_p.conv_scheme.as_str() {
            "FROZEN_PESNELL_1" => false,
            "FROZEN_PESNELL_4" => true,
            _ => return Err(GyreError::Abort("invalid conv_scheme")),
        };
        let x_atm = if os_p.x_atm < 0.0 {
            cx.pt_o.x
        } else {
            os_p.x_atm
        };
        Ok(Self {
            tr,
            alpha_grv: os_p.alpha_grv,
            alpha_thm: os_p.alpha_thm,
            alpha_hfl: os_p.alpha_hfl,
            alpha_gam: os_p.alpha_gam,
            alpha_pi: os_p.alpha_pi,
            alpha_kar: os_p.alpha_kar,
            alpha_kat: os_p.alpha_kat,
            alpha_rht: os_p.alpha_rht,
            alpha_egv: os_p.alpha_egv,
            alpha_omg,
            x_atm,
            conv_p4,
            coeff: Vec::new(),
            pt: Vec::new(),
        })
    }

    /// `stencil(pt)` (`nad_eqns_m.fypp:174-236`).
    ///
    /// # Errors
    ///
    /// Model evaluation errors; a vacuum stencil point (`ASSERT`).
    pub fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt: &[Point],
    ) -> Result<(), GyreError> {
        let ml = cx.ml;
        ml.check(&[
            idx::V_2,
            idx::AS,
            idx::U,
            idx::C_1,
            idx::GAMMA_1,
            idx::NABLA,
            idx::NABLA_AD,
            idx::UPS_T,
            idx::C_LUM,
            idx::C_RAD,
            idx::C_THN,
            idx::C_THK,
            idx::C_EPS,
            idx::C_EGV,
            idx::KAP_RHO,
            idx::KAP_T,
        ])?;
        self.coeff = Vec::with_capacity(pt.len());
        for &p in pt {
            if ml.is_vacuum(p)? {
                return Err(GyreError::Assert(
                    "attempt to stencil at vacuum point",
                ));
            }
            let v = ml.coeff(idx::V_2, p)? * (p.x * p.x);
            let co = NadCoeff {
                v,
                a_s: ml.coeff(idx::AS, p)?,
                u: ml.coeff(idx::U, p)?,
                c_1: ml.coeff(idx::C_1, p)?,
                gamma_1: ml.coeff(idx::GAMMA_1, p)?,
                nabla_ad: ml.coeff(idx::NABLA_AD, p)?,
                dnabla_ad: ml.dcoeff(idx::NABLA_AD, p)?,
                nabla: ml.coeff(idx::NABLA, p)?,
                ups_t: ml.coeff(idx::UPS_T, p)?,
                c_lum: ml.coeff(idx::C_LUM, p)?,
                dc_lum: ml.dcoeff(idx::C_LUM, p)?,
                c_rad: 0.0,
                dc_rad: 0.0,
                c_thn: 0.0,
                dc_thn: 0.0,
                c_thk: 0.0,
                c_eps: 0.0,
                c_egv: 0.0,
                kap_rho: 0.0,
                kap_t: 0.0,
            };
            self.coeff.push(NadCoeff {
                c_rad: ml.coeff(idx::C_RAD, p)?,
                dc_rad: ml.dcoeff(idx::C_RAD, p)?,
                c_thn: ml.coeff(idx::C_THN, p)?,
                dc_thn: ml.dcoeff(idx::C_THN, p)?,
                c_thk: ml.coeff(idx::C_THK, p)?,
                c_eps: ml.coeff(idx::C_EPS, p)?,
                c_egv: ml.coeff(idx::C_EGV, p)?,
                kap_rho: ml.coeff(idx::KAP_RHO, p)?,
                kap_t: ml.coeff(idx::KAP_T, p)?,
                ..co
            });
        }
        self.tr.stencil(cx, pt)?;
        self.pt = pt.to_vec();
        Ok(())
    }

    /// `A(i, st) = xA(i, st)/pt(i)%x` (`nad_eqns_m.fypp:240-255`), `i`
    /// 0-based.
    ///
    /// # Errors
    ///
    /// Context and model errors; [`GyreError::Abort`] for a FILE `deps_source`
    /// (the state's `omega_r` is not threaded here).
    pub fn a(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: Cplx,
    ) -> Result<[Cplx; 36], GyreError> {
        cx.require_state_free_eps()?;
        self.a_st(
            cx,
            i,
            &StateC {
                omega,
                omega_r: omega.re,
            },
        )
    }

    /// [`Self::a`] with the full state (`st%omega`, `st%omega_r`).
    ///
    /// # Errors
    ///
    /// Context and model errors.
    pub fn a_st(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        let xa = self.xa_st(cx, i, st)?;
        let x = self.pt[i].x;
        Ok(xa.map(|z| z.div_real(x)))
    }

    /// `xA(i, st)` (`nad_eqns_m.fypp:259-411`).
    ///
    /// # Errors
    ///
    /// Context and model errors; [`GyreError::Abort`] for a FILE `deps_source`
    /// (the state's `omega_r` is not threaded here).
    pub fn xa(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: Cplx,
    ) -> Result<[Cplx; 36], GyreError> {
        cx.require_state_free_eps()?;
        self.xa_st(
            cx,
            i,
            &StateC {
                omega,
                omega_r: omega.re,
            },
        )
    }

    /// [`Self::xa`] with the full state: `eps_rho(st, pt)` and
    /// `eps_T(st, pt)` read `st%omega_r` (`nad_eqns_m.fypp:342-343`).
    ///
    /// # Errors
    ///
    /// Context and model errors.
    #[allow(clippy::too_many_lines)]
    pub fn xa_st(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        let omega = st.omega;
        let co = self.coeff[i];
        let pt = self.pt[i];
        let x = pt.x;
        let NadCoeff {
            v,
            a_s,
            u,
            c_1,
            gamma_1,
            ups_t,
            nabla_ad,
            dnabla_ad,
            nabla,
            c_lum,
            dc_lum,
            c_rad,
            dc_rad,
            c_thn,
            dc_thn,
            c_thk,
            c_eps,
            c_egv,
            kap_rho,
            kap_t,
        } = co;
        let (alpha_grv, alpha_thm, alpha_hfl, alpha_rht, alpha_omg) = (
            self.alpha_grv,
            self.alpha_thm,
            self.alpha_hfl,
            self.alpha_rht,
            self.alpha_omg,
        );
        let (alpha_gam, alpha_pi, alpha_kar, alpha_kat, alpha_egv) = (
            self.alpha_gam,
            self.alpha_pi,
            self.alpha_kar,
            self.alpha_kat,
            self.alpha_egv,
        );

        let omega_rot = cx.omega_rot(pt)?;
        let omega_rot_i = cx.omega_rot(cx.pt_i)?;
        let omega_c = cx.omega_c_c(omega_rot, omega);
        let i_omega_c = Cplx::new(0.0, 1.0) * sqrt_c(c(alpha_omg)) * omega_c;
        let lambda = cx.lambda_c_st(omega_rot, st)?;
        let l_i = cx.l_e_c_st(omega_rot_i, st)?;
        let oc2 = omega_c.powi2();
        // c_1*alpha_omg*omega_c**2, written out each time upstream
        let c1ao2 = c(c_1 * alpha_omg) * oc2;

        let f_rh = c(1.0) - c(0.25 * alpha_rht) * i_omega_c * c(c_thn);
        let df_rh =
            -(c(0.25 * alpha_rht) * i_omega_c * c(c_thn) * c(dc_thn) / f_rh);
        let conv_term = if self.conv_p4 {
            // P4_CONV_SCHEME (nad_eqns_m.fypp:345-346)
            lambda * (c(c_lum * (3.0 + dc_lum)) - c(c_lum - c_rad)) / c1ao2
        } else {
            // P1_CONV_SCHEME (nad_eqns_m.fypp:343-344)
            lambda * c(c_rad) * c(3.0 + dc_rad) / c1ao2
        };

        let eps_rho = cx.eps_rho_c_st(st, pt)?;
        let eps_t = cx.eps_t_c_st(st, pt)?;
        let c_eps_ad = c(c_eps) * (c(nabla_ad) * eps_t + eps_rho / c(gamma_1));
        let c_eps_s = c(c_eps) * (eps_t - c(ups_t) * eps_rho);
        let c_kap_ad =
            nabla_ad * alpha_kat * kap_t + alpha_kar * kap_rho / gamma_1;
        let c_kap_s = alpha_kat * kap_t - ups_t * alpha_kar * kap_rho;
        let c_dif = -4.0 * nabla_ad * v * nabla + nabla_ad * (dnabla_ad + v);

        let mut a = [c(0.0); 36];
        a[ix(1, 1)] = c(v / gamma_1 - 1.0) - l_i;
        a[ix(1, 2)] = lambda / c1ao2 - c(v / gamma_1 * alpha_gam);
        a[ix(1, 3)] = c(alpha_grv) * (lambda / c1ao2);
        a[ix(1, 4)] = c(alpha_grv * 0.0);
        a[ix(1, 5)] = c(ups_t);
        a[ix(1, 6)] = c(0.0);

        let as_fac = if a_s > 0.0 {
            if x < self.x_atm {
                alpha_pi
            } else {
                alpha_gam
            }
        } else {
            1.0
        };
        a[ix(2, 1)] = c1ao2 - c(a_s * as_fac);
        a[ix(2, 2)] = c(a_s - u + 3.0) - l_i;
        a[ix(2, 3)] = c(alpha_grv * 0.0);
        // alpha_grv*(-1._RD), exactly -alpha_grv
        a[ix(2, 4)] = c(-alpha_grv);
        a[ix(2, 5)] = c(ups_t);
        a[ix(2, 6)] = c(0.0);

        a[ix(3, 1)] = c(alpha_grv * 0.0);
        a[ix(3, 2)] = c(alpha_grv * 0.0);
        a[ix(3, 3)] = c(alpha_grv) * (c(3.0 - u) - l_i);
        a[ix(3, 4)] = c(alpha_grv * 1.0);
        a[ix(3, 5)] = c(alpha_grv * 0.0);
        a[ix(3, 6)] = c(alpha_grv * 0.0);

        a[ix(4, 1)] = c(alpha_grv * (u * a_s));
        a[ix(4, 2)] = c(alpha_grv * (u * v / gamma_1));
        a[ix(4, 3)] = c(alpha_grv) * lambda;
        a[ix(4, 4)] = c(alpha_grv) * (c(-u) - l_i + c(2.0));
        a[ix(4, 5)] = c(alpha_grv * (-u * ups_t));
        a[ix(4, 6)] = c(alpha_grv * 0.0);

        a[ix(5, 1)] = c(v)
            * (c(nabla_ad) * (c(u) - c1ao2) - c(4.0 * (nabla_ad - nabla))
                + c(c_kap_ad * v * nabla)
                + c(c_dif))
            / f_rh;
        a[ix(5, 2)] = c(v)
            * (lambda / c1ao2 * c(nabla_ad - nabla)
                - c(c_kap_ad * v * nabla)
                - c(c_dif))
            / f_rh;
        a[ix(5, 3)] =
            c(alpha_grv) * (c(v) * lambda / c1ao2 * c(nabla_ad - nabla)) / f_rh;
        a[ix(5, 4)] = c(alpha_grv * (v * nabla_ad)) / f_rh;
        a[ix(5, 5)] = c(v * nabla) * (c(4.0) * f_rh - c(c_kap_s)) / f_rh
            - df_rh
            - (l_i - c(2.0));
        a[ix(5, 6)] = -(c(v * nabla) / (c(c_rad) * f_rh));

        a[ix(6, 1)] =
            c(alpha_hfl) * lambda * c(nabla_ad / nabla - 1.0) * c(c_rad)
                - c(v) * c_eps_ad
                - c(alpha_egv * c_egv * nabla_ad * v);
        a[ix(6, 2)] = c(v) * c_eps_ad
            - lambda * c(c_rad) * c(alpha_hfl) * c(nabla_ad) / c(nabla)
            + conv_term
            + c(alpha_egv * c_egv * nabla_ad * v);
        a[ix(6, 3)] = c(alpha_grv) * conv_term;
        a[ix(6, 4)] = c(alpha_grv * 0.0);
        a[ix(6, 5)] = if x > 0.0 {
            c_eps_s - c(alpha_hfl) * lambda * c(c_rad) / c(nabla * v)
                + c(alpha_thm) * i_omega_c * c(c_thk)
                + c(alpha_egv * c_egv)
        } else {
            c(-(alpha_hfl * f64::MAX))
        };
        a[ix(6, 6)] = c(-1.0) - l_i;
        // Apply the variables transformation
        self.tr.trans_eqns(cx, &a, i, omega)
    }
}

impl Eqns<Cplx> for NadEqns {
    type State = StateC;

    fn n_e(&self) -> usize {
        N_E
    }

    fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt: &[Point],
    ) -> Result<(), GyreError> {
        NadEqns::stencil(self, cx, pt)
    }

    fn a(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: StateC,
    ) -> Result<Vec<Cplx>, GyreError> {
        Ok(NadEqns::a_st(self, cx, i, &st)?.to_vec())
    }

    fn xa(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: StateC,
    ) -> Result<Vec<Cplx>, GyreError> {
        Ok(NadEqns::xa_st(self, cx, i, &st)?.to_vec())
    }
}
