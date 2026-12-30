// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `wave_t` global integrals, energetics, inertias, and rotation kernels
//! (`mode/wave_m.fypp`).

use crate::crmath::{abs_c, atan2};
use crate::fcomplex::Cplx;
use crate::integ::{integrate, integrate_c};
use crate::math_m::pow_rc;
use crate::model::idx;
use crate::GyreError;

use super::{sq, Wave};

impl Wave<'_> {
    /// `dW_eps_dx(j)` (`wave_m.fypp:1227-1279`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn dw_eps_dx(&self, j: usize) -> Result<f64, GyreError> {
        // `select type` arm as in [`Self::dw_dx`].
        let ml = self.cx.ml;
        let g = self.cx.k.g_gravity;
        let t_dyn =
            (crate::powi::powi_const(ml.r_star, 3)? / (g * ml.m_star)).sqrt();
        let t_kh = (g * sq(ml.m_star) / ml.r_star) / ml.l_star;
        let pt = self.gr.pt[j - 1];
        let lag_rho = self.lag_rho(j)?;
        let lag_t = self.lag_t(j)?;
        let c_eps = ml.coeff(idx::C_EPS, pt)?;
        let st = self.state();
        let eps_rho = self.cx.eps_rho_c_st(&st, pt)?;
        let eps_t = self.cx.eps_t_c_st(&st, pt)?;
        let omega_r = self.st_omega.re;
        Ok(self.cx.k.math.pi / omega_r
            * (lag_t.conj().mul_real(c_eps)
                * (eps_rho * lag_rho + eps_t * lag_t))
                .re
            * sq(pt.x)
            * t_dyn
            / t_kh)
    }

    /// `dQ_dx(j)` (`wave_m.fypp:1190-1223`); `x**(l+1)` has an integer
    /// exponent.
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn dq_dx(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let xi_r = self.xi_r(j)?;
        let xi_h = self.xi_h(j)?;
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        let l = f64::from(self.l);
        let lp1 = f64::from(self.l + 1);
        let num = Cplx::real_mul(l, xi_r + Cplx::real_mul(lp1, xi_h))
            .mul_real(u)
            .mul_real(crate::powi::powi_var(pt.x, self.l + 1));
        Ok(num.div_real(4.0 * self.cx.k.math.pi * c_1))
    }

    /// `dzeta_dx(j)` (`wave_m.fypp:1283-1378`). A vacuum point needs
    /// `U_D`, which `evol_model_t` does not provide (upstream aborts); a
    /// point with `l_i /= 0` and `x /= 0` carries the factor `x**(2*l_i)`
    /// (glibc `cpow`, [`spyres_math::libm_cpow`]).
    ///
    /// # Errors
    ///
    /// Model errors; [`GyreError::Abort`] at a vacuum point.
    pub fn dzeta_dx(&self, j: usize) -> Result<Cplx, GyreError> {
        let ml = self.cx.ml;
        let pt = self.gr.pt[j - 1];
        let y_1 = self.y_i(1, j);
        let y_2 = self.y_i(2, j);
        let y_3 = self.y_i(3, j);
        let y_4 = self.y_i(4, j);
        let u = ml.coeff(idx::U, pt)?;
        let c_1 = ml.coeff(idx::C_1, pt)?;
        let gamma_1 = ml.coeff(idx::GAMMA_1, pt)?;
        let omega_rot = self.cx.omega_rot(pt)?;
        let l_e = self.cx.l_e_c_st(omega_rot, &self.state())?;
        let one = Cplx::from_real(1.0);
        if ml.is_vacuum(pt)? {
            return Err(GyreError::Abort(
                "unable to evaluate U_D at vacuum point",
            ));
        }
        let v_2 = ml.coeff(idx::V_2, pt)?;
        let a_s = ml.coeff(idx::AS, pt)?;
        let t4 = sq(abs_c(y_4 + (l_e + one) * y_3));
        let body = (sq(abs_c(y_2)) * u * v_2 * sq(pt.x) / gamma_1
            + sq(abs_c(y_1)) * u * a_s
            - t4)
            / sq(c_1);
        if !self.l_i.feq(Cplx::from_real(0.0)) {
            if pt.x != 0.0 {
                let e = Cplx::real_mul(2.0, self.l_i);
                let (pr, pi) =
                    spyres_math::libm_cpow((pt.x, 0.0), (e.re, e.im));
                Ok(Cplx::real_mul(body, Cplx::new(pr, pi)))
            } else {
                Ok(Cplx::from_real(0.0))
            }
        } else {
            Ok(Cplx::from_real(body))
        }
    }

    /// `dbeta_dx(j)` (`wave_m.fypp:1382-1424`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn dbeta_dx(&self, j: usize) -> Result<f64, GyreError> {
        let pt = self.gr.pt[j - 1];
        let xi_r = self.xi_r(j)?;
        let xi_h = self.xi_h(j)?;
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        let lambda = self.lambda(j)?;
        let e = self.e();
        let sum = Cplx::from_real(sq(abs_c(xi_r)))
            + (lambda - Cplx::from_real(1.0)).mul_real(sq(abs_c(xi_h)))
            - Cplx::real_mul(2.0, xi_r) * xi_h.conj();
        Ok(sum.mul_real(u).mul_real(sq(pt.x)).div_real(c_1).re / e)
    }

    /// `dtau_ss_dx(j)` (`wave_m.fypp:1428-1465`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn dtau_ss_dx(&self, j: usize) -> Result<f64, GyreError> {
        let pt = self.gr.pt[j - 1];
        let lag_p = self.lag_p(j)?;
        let lag_rho = self.lag_rho(j)?;
        let v_2 = self.cx.ml.coeff(idx::V_2, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        let u = self.cx.ml.coeff(idx::U, pt)?;
        Ok(f64::from(self.m)
            * sq(pt.x)
            * (lag_rho * lag_p.conj()).im
            * (u / (2.0 * sq(c_1) * v_2)))
    }

    /// `dtau_tr_dx(j)` (`wave_m.fypp:1469-1523`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn dtau_tr_dx(&self, j: usize) -> Result<f64, GyreError> {
        let pt = self.gr.pt[j - 1];
        let xi_r = self.xi_r(j)?;
        let eul_p = self.eul_p(j)?;
        let lag_rho = self.lag_rho(j)?;
        let eul_rho = self.eul_rho(j)?;
        let eul_phi = self.eul_phi(j)?;
        let v_2 = self.cx.ml.coeff(idx::V_2, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let omega_rot = self.cx.omega_rot(pt)?;
        let omega_c = self.cx.omega_c_c(omega_rot, self.st_omega);
        let ratio = omega_c / omega_c.conj() - Cplx::from_real(1.0);
        let inner = (lag_rho * eul_p.conj()).div_real(c_1 * v_2)
            + eul_rho * eul_phi.conj()
            + (xi_r * eul_rho.conj()).mul_real(pt.x).div_real(c_1);
        Ok(f64::from(self.m)
            * sq(pt.x)
            * (ratio * inner).im
            * (u / (2.0 * c_1)))
    }

    /// `I_0(j)` (`wave_m.fypp:1588-1625`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn i_0(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let y_1 = self.y_i(1, j);
        let y_4 = self.y_i(4, j);
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        if pt.x != 0.0 {
            Ok((pow_rc(pt.x, self.l_i + Cplx::from_real(1.0))
                * (Cplx::real_mul(u, y_1) + y_4))
                .div_real(c_1))
        } else {
            Ok(Cplx::from_real(0.0))
        }
    }

    /// `I_1(j)` (`wave_m.fypp:1629-1677`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn i_1(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let y_1 = self.y_i(1, j);
        let y_2 = self.y_i(2, j);
        let y_3 = self.y_i(3, j);
        let y_4 = self.y_i(4, j);
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        let omega_rot = self.cx.omega_rot(pt)?;
        let omega_c = self.cx.omega_c_c(omega_rot, self.st_omega);
        if pt.x != 0.0 {
            let c1w2 = Cplx::real_mul(c_1, omega_c.powi2());
            let t1 = c1w2.mul_real(u) * y_1;
            let t2 = Cplx::real_mul(u, y_2);
            let t3 = (c1w2 + Cplx::from_real(2.0)) * y_3;
            let t4 = (c1w2 - Cplx::from_real(1.0)) * y_4;
            Ok((pow_rc(pt.x, self.l_i + Cplx::from_real(2.0))
                * (t1 - t2 - t3 + t4))
                .div_real(sq(c_1)))
        } else {
            Ok(Cplx::from_real(0.0))
        }
    }

    /// `alpha_0(j)` (`wave_m.fypp:1681-1716`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn alpha_0(&self, j: usize) -> Result<f64, GyreError> {
        let pt = self.gr.pt[j - 1];
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        let omega_rot = self.cx.omega_rot(pt)?;
        let omega_c = self.cx.omega_c_c(omega_rot, self.st_omega);
        let lambda = self.cx.lambda_c_st(omega_rot, &self.state())?;
        let aw2 = sq(abs_c(omega_c));
        Ok(4.0 - u - abs_c(lambda) / (c_1 * aw2) + c_1 * aw2)
    }

    /// `alpha_1(j)` (`wave_m.fypp:1720-1775`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn alpha_1(&self, j: usize) -> Result<f64, GyreError> {
        let ml = self.cx.ml;
        let pt = self.gr.pt[j - 1];
        let alpha_0 = self.alpha_0(j)?;
        let v = ml.coeff(idx::V_2, pt)? * sq(pt.x);
        let u = ml.coeff(idx::U, pt)?;
        let c_1 = ml.coeff(idx::C_1, pt)?;
        let gamma_1 = ml.coeff(idx::GAMMA_1, pt)?;
        let nabla_ad = ml.coeff(idx::NABLA_AD, pt)?;
        let kap_t = ml.coeff(idx::KAP_T, pt)?;
        let kap_rho = ml.coeff(idx::KAP_RHO, pt)?;
        let omega_rot = self.cx.omega_rot(pt)?;
        let omega_c = self.cx.omega_c_c(omega_rot, self.st_omega);
        let lambda = self.cx.lambda_c_st(omega_rot, &self.state())?;
        let aw2 = sq(abs_c(omega_c));
        if v != 0.0 {
            Ok(
                4.0 - 1.0 / nabla_ad - kap_t - kap_rho / (nabla_ad * gamma_1)
                    + (1.0 - abs_c(lambda) / (c_1 * aw2 * v)) * (c_1 * aw2 - u)
                        / (nabla_ad * alpha_0),
            )
        } else {
            Ok(f64::MAX.copysign((c_1 * aw2 - u) / (nabla_ad * alpha_0)))
        }
    }

    /// `lag_T_eff()` (`wave_m.fypp:1858-1884`).
    ///
    /// # Errors
    ///
    /// As [`Self::xi_r`].
    pub fn lag_t_eff(&self) -> Result<Cplx, GyreError> {
        let j = self.j_ref;
        let xi_r = self.xi_r(j)?;
        let lag_l = self.lag_l(j);
        Ok(Cplx::real_mul(0.25, lag_l - Cplx::real_mul(2.0, xi_r)))
    }

    /// `lag_g_eff()` (`wave_m.fypp:1888-1922`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn lag_g_eff(&self) -> Result<Cplx, GyreError> {
        let j = self.j_ref;
        let pt = self.gr.pt[j - 1];
        let xi_r = self.xi_r(j)?;
        let deul_phi = self.deul_phi(j)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let om2 = Cplx::real_mul(c_1, self.st_omega.powi2());
        Ok(Cplx::real_mul(c_1 / pt.x, deul_phi)
            + ((Cplx::from_real(u) - (Cplx::from_real(2.0) + om2)) * xi_r)
                .div_real(pt.x))
    }

    /// `f_T()` (`wave_m.fypp:1926-1948`).
    ///
    /// # Errors
    ///
    /// As [`Self::lag_t_eff`].
    pub fn f_t(&self) -> Result<f64, GyreError> {
        let c_t = self.lag_t_eff()? / self.xi_r(self.j_ref)?;
        Ok(abs_c(c_t))
    }

    /// `f_g()` (`wave_m.fypp:1952-1974`).
    ///
    /// # Errors
    ///
    /// As [`Self::lag_g_eff`].
    pub fn f_g(&self) -> Result<f64, GyreError> {
        let c_g = self.lag_g_eff()? / self.xi_r(self.j_ref)?;
        Ok(-abs_c(c_g))
    }

    /// `psi_T()` (`wave_m.fypp:1978-2000`), in radians.
    ///
    /// # Errors
    ///
    /// As [`Self::lag_t_eff`]; `atan2(0, 0)` is undefined upstream.
    pub fn psi_t(&self) -> Result<f64, GyreError> {
        let c_t = self.lag_t_eff()? / self.xi_r(self.j_ref)?;
        Ok(atan2(c_t.im, c_t.re)?)
    }

    /// `psi_g()` (`wave_m.fypp:2004-2017`).
    #[must_use]
    pub fn psi_g(&self) -> f64 {
        self.cx.k.math.pi
    }

    /// `E(use_cache)` (`wave_m.fypp:2021-2063`): the cached or integrated
    /// inertia.
    ///
    /// # Errors
    ///
    /// As [`Self::de_dx`].
    pub fn e_with_cache(&self, use_cache: bool) -> Result<f64, GyreError> {
        if use_cache {
            Ok(self.e())
        } else {
            self.e_uncached()
        }
    }

    fn integrate_dx<F>(&self, f: F) -> Result<f64, GyreError>
    where
        F: Fn(usize) -> Result<f64, GyreError>,
    {
        let mut v = Vec::with_capacity(self.n);
        for j in 1..=self.n {
            v.push(f(j)?);
        }
        Ok(integrate(&self.gr.xs(), &v, None))
    }

    /// `E_p()` (`wave_m.fypp:2067-2093`).
    ///
    /// # Errors
    ///
    /// As [`Self::de_dx`], [`Self::prop_type`].
    pub fn e_p(&self) -> Result<f64, GyreError> {
        self.integrate_dx(|j| {
            if self.prop_type(j)? == 1 {
                self.de_dx(j)
            } else {
                Ok(0.0)
            }
        })
    }

    /// `E_g()` (`wave_m.fypp:2097-2123`).
    ///
    /// # Errors
    ///
    /// As [`Self::e_p`].
    pub fn e_g(&self) -> Result<f64, GyreError> {
        self.integrate_dx(|j| {
            if self.prop_type(j)? == -1 {
                self.de_dx(j)
            } else {
                Ok(0.0)
            }
        })
    }

    /// `E_ratio()` (`wave_m.fypp:2178-2218`).
    ///
    /// # Errors
    ///
    /// As [`Self::de_dx`].
    pub fn e_ratio(&self) -> Result<f64, GyreError> {
        let mut de = Vec::with_capacity(self.n);
        for j in 1..=self.n {
            de.push(self.de_dx(j)?);
        }
        let x = self.gr.xs();
        let e_above = if self.j_ref < self.n {
            let (a, b) = (self.j_ref, self.n);
            integrate(&x[a - 1..b], &de[a - 1..b], None)
        } else {
            0.0
        };
        let e_below = if self.j_ref > 1 {
            let (a, b) = (1, self.j_ref);
            integrate(&x[a - 1..b], &de[a - 1..b], None)
        } else {
            0.0
        };
        Ok(e_above / (e_below + e_above))
    }

    /// `H()` (`wave_m.fypp:2222-2236`).
    #[must_use]
    pub fn h(&self) -> f64 {
        0.5 * sq(self.st_omega.re) * self.e()
    }

    /// `W()` (`wave_m.fypp:2240-2261`).
    ///
    /// # Errors
    ///
    /// As [`Self::dw_dx`].
    pub fn w(&self) -> Result<f64, GyreError> {
        self.integrate_dx(|j| self.dw_dx(j))
    }

    /// `W_eps()` (`wave_m.fypp:2265-2287`).
    ///
    /// # Errors
    ///
    /// As [`Self::dw_eps_dx`].
    pub fn w_eps(&self) -> Result<f64, GyreError> {
        self.integrate_dx(|j| self.dw_eps_dx(j))
    }

    fn integrate_dx_c<F>(&self, f: F) -> Result<Cplx, GyreError>
    where
        F: Fn(usize) -> Result<Cplx, GyreError>,
    {
        let mut v = Vec::with_capacity(self.n);
        for j in 1..=self.n {
            v.push(f(j)?);
        }
        Ok(integrate_c(&self.gr.xs(), &v, None))
    }

    /// `Q()` (`wave_m.fypp:2291-2312`).
    ///
    /// # Errors
    ///
    /// As [`Self::dq_dx`].
    pub fn q(&self) -> Result<Cplx, GyreError> {
        self.integrate_dx_c(|j| self.dq_dx(j))
    }

    /// `tau_ss()` (`wave_m.fypp:2316-2339`).
    ///
    /// # Errors
    ///
    /// As [`Self::dtau_ss_dx`].
    pub fn tau_ss(&self) -> Result<f64, GyreError> {
        self.integrate_dx(|j| self.dtau_ss_dx(j))
    }

    /// `tau_tr()` (`wave_m.fypp:2343-2366`).
    ///
    /// # Errors
    ///
    /// As [`Self::dtau_tr_dx`].
    pub fn tau_tr(&self) -> Result<f64, GyreError> {
        self.integrate_dx(|j| self.dtau_tr_dx(j))
    }

    /// `zeta()` (`wave_m.fypp:2370-2424`).
    ///
    /// # Errors
    ///
    /// As [`Self::dzeta_dx`].
    pub fn zeta(&self) -> Result<Cplx, GyreError> {
        let mut zeta = self.integrate_dx_c(|j| self.dzeta_dx(j))?;
        // Corrections for discontinuities at double points
        for s in self.gr.s_i()..self.gr.s_o() {
            let j_l = self.gr.j_s_o(s);
            let j_r = self.gr.j_s_i(s + 1);
            let ml = self.cx.ml;
            let pt_l = self.gr.pt[j_l - 1];
            let pt_r = self.gr.pt[j_r - 1];
            let xi_r = self.xi_r(j_l)?;
            let u_l = ml.coeff(idx::U, pt_l)?;
            let u_r = ml.coeff(idx::U, pt_r)?;
            let c_1 = ml.coeff(idx::C_1, pt_l)?;
            zeta = zeta
                - (xi_r.conj() * xi_r)
                    .mul_real(crate::powi::powi_const(pt_l.x, 3)?)
                    .mul_real(u_r - u_l)
                    .div_real(sq(c_1));
        }
        Ok(zeta)
    }

    /// `beta()` (`wave_m.fypp:2428-2451`).
    ///
    /// # Errors
    ///
    /// As [`Self::dbeta_dx`].
    pub fn beta(&self) -> Result<f64, GyreError> {
        self.integrate_dx(|j| self.dbeta_dx(j))
    }

    /// `dOmega_rot()` (`wave_m.fypp:2455-2488`), the `domega_rot`
    /// function (Fortran names are case-insensitive).
    ///
    /// # Errors
    ///
    /// As [`Self::dbeta_dx`]; model errors.
    pub fn domega_rot(&self) -> Result<Cplx, GyreError> {
        let mut y = Vec::with_capacity(self.n);
        for j in 1..=self.n {
            let db = self.dbeta_dx(j)?;
            let om = self.cx.omega_rot(self.gr.pt[j - 1])?;
            y.push(db * om);
        }
        Ok(Cplx::from_real(integrate(&self.gr.xs(), &y, None)))
    }

    /// `eta()` (`wave_m.fypp:2492-2518`).
    ///
    /// # Errors
    ///
    /// As [`Self::dw_dx`].
    pub fn eta(&self) -> Result<f64, GyreError> {
        let mut dw = Vec::with_capacity(self.n);
        for j in 1..=self.n {
            dw.push(self.dw_dx(j)?);
        }
        let x = self.gr.xs();
        let aw: Vec<f64> = dw.iter().map(|v| v.abs()).collect();
        let d = integrate(&x, &aw, None);
        Ok(if d != 0.0 {
            integrate(&x, &dw, None) / d
        } else {
            0.0
        })
    }

    /// `E(use_cache=.FALSE.)`: the inertia integral.
    ///
    /// # Errors
    ///
    /// As [`Self::de_dx`].
    pub fn e_uncached(&self) -> Result<f64, GyreError> {
        let x = self.gr.xs();
        let mut de = Vec::with_capacity(self.n);
        for j in 1..=self.n {
            de.push(self.de_dx(j)?);
        }
        Ok(integrate(&x, &de, None))
    }

    /// `E()` with the cache (`wave_m.fypp:2021-2063`).
    #[must_use]
    pub fn e(&self) -> f64 {
        self.e_scl2 * sq(abs_c(self.scl))
    }

    /// `E_norm()` (`wave_m.fypp:2127-2174`).
    ///
    /// # Errors
    ///
    /// As [`Self::xi_r`]; invalid `inertia_norm`.
    pub fn e_norm(&self) -> Result<f64, GyreError> {
        let j = self.j_ref;
        let e = self.e();
        let xi_r = self.xi_r(j)?;
        let xi_h = self.xi_h(j)?;
        let lambda = self.lambda(j)?;
        let a2 = match self.os_p.inertia_norm.as_str() {
            "RADIAL" => sq(abs_c(xi_r)),
            "HORIZ" => abs_c(lambda) * sq(abs_c(xi_h)),
            "BOTH" => sq(abs_c(xi_r)) + abs_c(lambda) * sq(abs_c(xi_h)),
            _ => return Err(GyreError::Abort("Invalid inertia_norm")),
        };
        // `mode/wave_m.fypp:2161-2166`.
        Ok(if a2 == 0.0 {
            crate::warn::warn(
                "gyre/gyre/src/mode/wave_m.fypp",
                2162,
                "Amplitude at x_ref is zero; not normalizing inertia",
            );
            e
        } else {
            e / a2
        })
    }
}
