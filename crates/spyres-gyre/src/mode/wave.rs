// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `wave_t` state, grid/frequency accessors, and local perturbations
//! (`mode/wave_m.fypp`).

use crate::context::{Context, StateC};
use crate::crmath::{abs_c, sqrt_c};
use crate::ext_complex::ExtC;
use crate::fcomplex::Cplx;
use crate::grid::{fmax, fmin, Grid};
use crate::math_m::pow_rc;
use crate::model::{idx, EvolModel};
use crate::par::{ModePar, NumPar, OscPar};
use crate::GyreError;
use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa,
};

use super::{masked_extremum, sq};

/// `wave_t` for the states GYRE's real radial path builds.
#[derive(Debug, Clone)]
pub struct Wave<'a> {
    /// Complex state frequency `st%omega`.
    pub st_omega: Cplx,
    /// Real state frequency `st%omega_r` (the callers that carry no separate
    /// `omega_r` pass `omega%re`).
    pub st_omega_r: f64,
    /// The context.
    pub cx: &'a Context<'a>,
    /// The grid.
    pub gr: Grid,
    /// `md_p`.
    pub md_p: ModePar,
    /// `nm_p`.
    pub nm_p: NumPar,
    /// `os_p`.
    pub os_p: OscPar,
    /// `y_c(6, n)`, column-major (`y_c[i + 6*j]`).
    pub y_c: Vec<Cplx>,
    pub(super) e_scl2: f64,
    /// Discriminant.
    pub discrim: ExtC,
    /// Eigenfunction scale `scl`.
    pub scl: Cplx,
    /// `omega`.
    pub omega: Cplx,
    /// Effective harmonic degree `l_i`.
    pub l_i: Cplx,
    /// Number of points.
    pub n: usize,
    /// Reference point index (1-based).
    pub j_ref: usize,
    /// Harmonic degree.
    pub l: i32,
    /// Azimuthal order.
    pub m: i32,
    /// Mode identifier.
    pub id: i32,
    /// Vacuum outer boundary.
    pub is_vacuum: bool,
    /// Static mode flag.
    pub static_mode: bool,
}

impl<'a> Wave<'a> {
    /// `wave_t(st, y_c, discrim, cx, gr, md_p, nm_p, os_p, id)`
    /// (`wave_m.fypp:166-246`) without `static`, with
    /// `st = state_ct(omega, omega%re)`.
    ///
    /// # Errors
    ///
    /// Model and unported-path errors from the eigenfunction functions.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        omega: Cplx,
        y_c: Vec<Cplx>,
        discrim: ExtC,
        cx: &'a Context<'a>,
        gr: &Grid,
        md_p: &ModePar,
        nm_p: &NumPar,
        os_p: &OscPar,
        id: i32,
    ) -> Result<Self, GyreError> {
        Self::new_with_state(
            StateC {
                omega,
                omega_r: omega.re,
            },
            false,
            y_c,
            discrim,
            cx,
            gr,
            md_p,
            nm_p,
            os_p,
            id,
        )
    }

    /// `wave_t(st, y_c, discrim, cx, gr, md_p, nm_p, os_p, id, static)`
    /// (`wave_m.fypp:166-246`) with `st = state_ct(omega, omega_r)` and the
    /// optional `static` argument given.
    ///
    /// # Errors
    ///
    /// Model and unported-path errors from the eigenfunction functions.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_state(
        st: StateC,
        static_mode: bool,
        y_c: Vec<Cplx>,
        discrim: ExtC,
        cx: &'a Context<'a>,
        gr: &Grid,
        md_p: &ModePar,
        nm_p: &NumPar,
        os_p: &OscPar,
        id: i32,
    ) -> Result<Self, GyreError> {
        let omega = st.omega;
        let l_i = cx.l_e_c_st(cx.omega_rot(cx.pt_i)?, &st)?;
        let pt_i = gr.pt_i();
        let pt_o = gr.pt_o();
        let x_ref = fmin(fmax(os_p.x_ref, pt_i.x), pt_o.x);
        // MINLOC(abs(gr%pt%x - x_ref), DIM=1): first minimum.
        let mut j_ref = 1;
        let mut best = f64::INFINITY;
        let mut first = true;
        for (j, p) in gr.pt.iter().enumerate() {
            let d = (p.x - x_ref).abs();
            if first || d < best {
                best = d;
                j_ref = j + 1;
                first = false;
            }
        }
        let mut wv = Self {
            st_omega: omega,
            st_omega_r: st.omega_r,
            cx,
            gr: gr.clone(),
            md_p: md_p.clone(),
            nm_p: nm_p.clone(),
            os_p: os_p.clone(),
            y_c,
            e_scl2: 0.0,
            discrim,
            scl: Cplx::new(1.0, 0.0),
            omega,
            l_i,
            n: gr.n(),
            j_ref,
            l: md_p.l,
            m: md_p.m,
            id,
            is_vacuum: false,
            static_mode,
        };
        wv.e_scl2 = wv.e_uncached()? / sq(abs_c(wv.scl));
        wv.is_vacuum = cx.ml.is_vacuum(pt_o)?;
        Ok(wv)
    }

    /// `x(j)` (1-based).
    #[must_use]
    pub fn x(&self, j: usize) -> f64 {
        self.gr.pt[j - 1].x
    }

    /// `y_i(i, j)` (1-based): `scl*y_c(i, j)`.
    #[must_use]
    pub fn y_i(&self, i: usize, j: usize) -> Cplx {
        self.scl * self.y_c[(i - 1) + 6 * (j - 1)]
    }

    /// `state()` (`wave_m.fypp:254-267`).
    #[must_use]
    pub fn state(&self) -> StateC {
        StateC {
            omega: self.st_omega,
            omega_r: self.st_omega_r,
        }
    }

    /// `context()` (`wave_m.fypp:271-284`).
    #[must_use]
    pub fn context(&self) -> &'a Context<'a> {
        self.cx
    }

    /// `model()` (`wave_m.fypp:288-301`).
    #[must_use]
    pub fn model(&self) -> &'a EvolModel {
        self.cx.model()
    }

    /// `grid()` (`wave_m.fypp:305-318`).
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.gr.clone()
    }

    /// `freq(freq_units)` without a frame (`wave_m.fypp:322-347`).
    ///
    /// # Errors
    ///
    /// As [`Context::freq_scale`].
    pub fn freq(&self, units: &str) -> Result<Cplx, GyreError> {
        Ok(self.st_omega.mul_real(self.cx.freq_scale(units)?))
    }

    /// `freq(freq_units, freq_frame)` (`wave_m.fypp:322-347`):
    /// `(st%omega + freq_shift(frame))*freq_scale(units)`.
    ///
    /// # Errors
    ///
    /// As [`Context::freq_shift`] and [`Context::freq_scale`].
    pub fn freq_in_frame(
        &self,
        units: &str,
        frame: &str,
    ) -> Result<Cplx, GyreError> {
        let shift = self.cx.freq_shift(frame)?;
        Ok((self.st_omega + Cplx::from_real(shift))
            .mul_real(self.cx.freq_scale(units)?))
    }

    /// `dfreq_rot(freq_units)` (`wave_m.fypp:351-364`): the real part of
    /// `dOmega_rot()*freq_scale(units)`, assigned to a real result.
    ///
    /// # Errors
    ///
    /// As [`Self::domega_rot`] and [`Context::freq_scale`].
    pub fn dfreq_rot(&self, units: &str) -> Result<f64, GyreError> {
        Ok(self.domega_rot()?.mul_real(self.cx.freq_scale(units)?).re)
    }

    /// `omega_int()` (`wave_m.fypp:368-430`). `x**(2*l_e+1)` is a real base
    /// to a complex power, compiled to a glibc `cpow` call
    /// ([`spyres_math::libm_cpow`]).
    ///
    /// # Errors
    ///
    /// Model errors from [`Self::zeta`] and the coefficients.
    pub fn omega_int(&self) -> Result<Cplx, GyreError> {
        let w = self.zeta()?;
        let s = if self.is_vacuum {
            Cplx::from_real(0.0)
        } else {
            let ml = self.cx.ml;
            let y_1 = self.y_i(1, self.n);
            let y_2 = self.y_i(2, self.n);
            let y_3 = self.y_i(3, self.n);
            let y_4 = self.y_i(4, self.n);
            let pt = self.gr.pt_o();
            let u = ml.coeff(idx::U, pt)?;
            let c_1 = ml.coeff(idx::C_1, pt)?;
            let omega_rot = self.cx.omega_rot(pt)?;
            let l_e = self.cx.l_e_c_st(omega_rot, &self.state())?;
            let one = Cplx::from_real(1.0);
            let e = Cplx::real_mul(2.0, l_e) + one;
            let (pr, pi) = spyres_math::libm_cpow((pt.x, 0.0), (e.re, e.im));
            let num = Cplx::real_mul(u, y_2 + y_3) * y_1.conj()
                + y_3 * (y_4 + (l_e + one) * y_3).conj();
            num.div_real(sq(c_1)) * Cplx::new(pr, pi)
        };
        Ok(sqrt_c((w + s).div_real(self.e())))
    }

    /// `dx = this%gr%pt(2:)%x - this%gr%pt(:this%n)%x` as `wave_m.o`
    /// compiles it (`__wave_m_MOD_dx_min` +0x1212..+0x127b, the same loop in
    /// `dx_max` and `dx_rms`): the operands do not conform, and the loop
    /// runs over the `SIZE(pt) - 1 = n - 1` elements of `pt(2:)`, giving
    /// `dx(i) = x(i+1) - x(i)` with no read past either array.
    fn dx(&self) -> Vec<f64> {
        let pt = &self.gr.pt;
        (1..pt.len())
            .map(|i| f_sub_mesa(pt[i].x, pt[i - 1].x))
            .collect()
    }

    /// `dx_min()` (`mode/wave_m.fypp:452-469`): `MINVAL(dx, MASK=dx/=0)`.
    ///
    /// MINVAL as compiled in `wave_m.o` `__wave_m_MOD_dx_min`
    /// (+0x1288..+0x1300): the first masked `dx <= +Inf` starts the
    /// running minimum (`minsd` with `dx` as destination); masked NaNs
    /// before it give a quiet NaN if nothing follows, an empty mask gives
    /// `HUGE`.
    #[must_use]
    pub fn dx_min(&self) -> f64 {
        masked_extremum(&self.dx(), true)
    }

    /// `dx_max()` (`mode/wave_m.fypp:473-490`): `MAXVAL(dx, MASK=dx/=0)`,
    /// compiled as [`Self::dx_min`] with `-Inf`, `>=`, `maxsd` and `-HUGE`
    /// (`wave_m.o` `__wave_m_MOD_dx_max` +0x10a8..+0x1167).
    #[must_use]
    pub fn dx_max(&self) -> f64 {
        masked_extremum(&self.dx(), false)
    }

    /// `dx_rms()` (`mode/wave_m.fypp:494-511`):
    /// `sqrt(SUM(dx**2, MASK=dx/=0)/COUNT(dx/=0))`, summed in index order
    /// (`wave_m.o` `__wave_m_MOD_dx_rms` +0x8548..+0x85b0); an empty mask
    /// gives `sqrt(0/0)`.
    #[must_use]
    pub fn dx_rms(&self) -> f64 {
        let dx = self.dx();
        let mut sum = 0.0;
        let mut count = 0_i32;
        for &d in &dx {
            if d != 0.0 {
                sum = f_add_mesa(sum, f_mul_mesa(d, d));
            }
        }
        for &d in &dx {
            if d != 0.0 {
                count += 1;
            }
        }
        f_sqrt_mesa(f_div_mesa(sum, f64::from(count)))
    }

    /// `xi_r(j)` (`wave_m.fypp:534-573`).
    ///
    /// # Errors
    ///
    /// Propagates errors symmetry-wise.
    pub fn xi_r(&self, j: usize) -> Result<Cplx, GyreError> {
        let x = self.x(j);
        let y_1 = self.y_i(1, j);
        if self.l_i.feq(Cplx::from_real(1.0)) {
            Ok(y_1)
        } else if x != 0.0 {
            Ok(y_1 * pow_rc(x, self.l_i - Cplx::from_real(1.0)))
        } else {
            Ok(Cplx::from_real(0.0))
        }
    }

    /// `xi_h(j)` (`wave_m.fypp:577-671`).
    ///
    /// # Errors
    ///
    /// Model and context errors.
    pub fn xi_h(&self, j: usize) -> Result<Cplx, GyreError> {
        if self.l == 0 {
            return Ok(Cplx::from_real(0.0));
        }
        let pt = self.gr.pt[j - 1];
        let y_3 = self.y_i(3, j);
        let omega_rot = self.cx.omega_rot(pt)?;
        if self.static_mode {
            let y_4 = self.y_i(4, j);
            let u = self.cx.ml.coeff(idx::U, pt)?;
            let lambda = self.cx.lambda_c_st(omega_rot, &self.state())?;
            // Fortran unary minus binds below `*` and `/`: the whole
            // quotient is negated.
            let expr = Cplx::real_mul(4.0 - u, y_3) + y_4;
            if self.l_i.feq(Cplx::from_real(1.0)) {
                Ok(-(expr / lambda))
            } else if pt.x != 0.0 {
                Ok(-(expr * pow_rc(pt.x, self.l_i - Cplx::from_real(1.0))
                    / lambda))
            } else {
                Ok(Cplx::from_real(0.0))
            }
        } else {
            let y_2 = self.y_i(2, j);
            let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
            let omega_c = self.cx.omega_c_c(omega_rot, self.st_omega);
            let denom = Cplx::from_real(c_1) * omega_c.powi2();
            if self.l_i.feq(Cplx::from_real(1.0)) {
                Ok((y_2 + y_3) / denom)
            } else if pt.x != 0.0 {
                Ok((y_2 + y_3) * pow_rc(pt.x, self.l_i - Cplx::from_real(1.0))
                    / denom)
            } else {
                Ok(Cplx::from_real(0.0))
            }
        }
    }

    /// `lambda(j)` (`wave_m.fypp:1077-1100`).
    ///
    /// # Errors
    ///
    /// Model and context errors.
    pub fn lambda(&self, j: usize) -> Result<Cplx, GyreError> {
        let omega_rot = self.cx.omega_rot(self.gr.pt[j - 1])?;
        self.cx.lambda_c_st(omega_rot, &self.state())
    }

    /// `lag_S(j)` (`wave_m.fypp:765-794`).
    ///
    /// # Errors
    ///
    /// None in practice; kept fallible for symmetry.
    pub fn lag_s(&self, j: usize) -> Result<Cplx, GyreError> {
        let x = self.x(j);
        let y_5 = self.y_i(5, j);
        if x != 0.0 {
            Ok(y_5 * pow_rc(x, self.l_i - Cplx::from_real(2.0)))
        } else {
            Ok(Cplx::from_real(0.0))
        }
    }

    /// `lag_P(j)` (`wave_m.fypp:875-917`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn lag_p(&self, j: usize) -> Result<Cplx, GyreError> {
        let y_1 = self.y_i(1, j);
        let y_2 = self.y_i(2, j);
        let pt = self.gr.pt[j - 1];
        let v_2 = self.cx.ml.coeff(idx::V_2, pt)?;
        if !self.l_i.feq(Cplx::from_real(0.0)) {
            if pt.x != 0.0 {
                Ok(Cplx::real_mul(v_2, y_2 - y_1) * pow_rc(pt.x, self.l_i))
            } else {
                Ok(Cplx::from_real(0.0))
            }
        } else {
            Ok(Cplx::real_mul(v_2, y_2 - y_1))
        }
    }

    /// `Yt_1(j)` (`wave_m.fypp:1527-1559`), Takata dipole discriminant function.
    ///
    /// # Errors
    ///
    /// Model coefficient errors.
    pub fn yt_1(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let y_1 = self.y_i(1, j);
        let y_3 = self.y_i(3, j);
        let y_4 = self.y_i(4, j);
        let jt = 1.0 - self.cx.ml.coeff(idx::U, pt)? / 3.0;
        Ok(Cplx::real_mul(jt, y_1) + (y_3 - y_4).div_real(3.0))
    }

    /// `Yt_2(j)` (`wave_m.fypp:1563-1584`), Takata second dipole function.
    #[must_use]
    pub fn yt_2(&self, j: usize) -> Cplx {
        self.y_i(2, j) - self.y_i(1, j)
    }

    /// `prop_type(j)` (`wave_m.fypp:1779-1854`): `0` evanescent, `1` p-zone,
    /// `-1` g-zone.
    ///
    /// # Errors
    ///
    /// Model and context errors.
    pub fn prop_type(&self, j: usize) -> Result<i32, GyreError> {
        let ml = self.cx.ml;
        let pt = self.gr.pt[j - 1];
        if ml.is_vacuum(pt)? {
            return Ok(0);
        }
        let v = ml.coeff(idx::V_2, pt)? * sq(pt.x);
        let a_s = ml.coeff(idx::AS, pt)?;
        let u = ml.coeff(idx::U, pt)?;
        let c_1 = ml.coeff(idx::C_1, pt)?;
        let gamma_1 = ml.coeff(idx::GAMMA_1, pt)?;
        let omega_rot = self.cx.omega_rot(pt)?;
        let lambda = self.lambda(j)?.re;
        let omega_c = self.cx.omega_c_c(omega_rot, self.st_omega).re;
        let g_4 = -4.0 * v / gamma_1 * c_1;
        let d = a_s - v / gamma_1 - u + 4.0;
        let g_2 = d * d + 4.0 * v / gamma_1 * a_s + 4.0 * lambda;
        let g_0 = -4.0 * lambda * a_s / c_1;
        let oc2 = sq(omega_c);
        let gamma = (g_4 * (oc2 * oc2) + g_2 * oc2 + g_0) / oc2;
        if gamma > 0.0 {
            Ok(0)
        } else if c_1 * oc2 < a_s {
            Ok(-1)
        } else {
            Ok(1)
        }
    }

    /// `lag_T(j)` (`wave_m.fypp:1043-1073`).
    ///
    /// # Errors
    ///
    /// As [`Self::lag_p`].
    pub fn lag_t(&self, j: usize) -> Result<Cplx, GyreError> {
        let lag_p = self.lag_p(j)?;
        let lag_s = self.lag_s(j)?;
        let nabla_ad = self.cx.ml.coeff(idx::NABLA_AD, self.gr.pt[j - 1])?;
        Ok(Cplx::real_mul(nabla_ad, lag_p) + lag_s)
    }

    /// `dE_dx(j)` (`wave_m.fypp:1104-1139`).
    ///
    /// # Errors
    ///
    /// As [`Self::xi_r`], [`Self::xi_h`], [`Self::lambda`].
    pub fn de_dx(&self, j: usize) -> Result<f64, GyreError> {
        let pt = self.gr.pt[j - 1];
        let xi_r = self.xi_r(j)?;
        let xi_h = self.xi_h(j)?;
        let lambda = self.lambda(j)?;
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        Ok(
            (sq(abs_c(xi_r)) + abs_c(lambda) * sq(abs_c(xi_h))) * u * sq(pt.x)
                / c_1,
        )
    }

    /// `dW_dx(j)` (`wave_m.fypp:1143-1186`).
    ///
    /// # Errors
    ///
    /// As [`Self::lag_t`].
    pub fn dw_dx(&self, j: usize) -> Result<f64, GyreError> {
        // `select type (ml => this%cx%model())` (`mode/wave_m.fypp:1160-1167`):
        // the port's context always holds an `EvolModel`, so the
        // `class is (evol_model_t)` arm is taken; `class default`
        // (`t_dyn = t_kh = 1`) serves the analytic model types, which are
        // not model types of the port (`#170`).
        let ml = self.cx.ml;
        let g = self.cx.k.g_gravity;
        let t_dyn =
            (crate::powi::powi_const(ml.r_star, 3)? / (g * ml.m_star)).sqrt();
        let t_kh = (g * sq(ml.m_star) / ml.r_star) / ml.l_star;
        let pt = self.gr.pt[j - 1];
        let lag_t = self.lag_t(j)?;
        let lag_s = self.lag_s(j)?;
        let c_thk = ml.coeff(idx::C_THK, pt)?;
        Ok(self.cx.k.math.pi
            * (lag_t.conj() * lag_s).im
            * c_thk
            * sq(pt.x)
            * t_dyn
            / t_kh)
    }

    /// `eul_Phi(j)` (`wave_m.fypp:675-716`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn eul_phi(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let y_3 = self.y_i(3, j);
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        if !self.l_i.feq(Cplx::from_real(0.0)) {
            if pt.x != 0.0 {
                Ok((y_3 * pow_rc(pt.x, self.l_i)).div_real(c_1))
            } else {
                Ok(Cplx::from_real(0.0))
            }
        } else {
            Ok(y_3.div_real(c_1))
        }
    }

    /// `deul_Phi(j)` (`wave_m.fypp:720-761`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn deul_phi(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let y_4 = self.y_i(4, j);
        let c_1 = self.cx.ml.coeff(idx::C_1, pt)?;
        if !self.l_i.feq(Cplx::from_real(1.0)) {
            if pt.x != 0.0 {
                Ok((y_4 * pow_rc(pt.x, self.l_i - Cplx::from_real(1.0)))
                    .div_real(c_1))
            } else {
                Ok(Cplx::from_real(0.0))
            }
        } else {
            Ok(y_4.div_real(c_1))
        }
    }

    /// `lag_L(j)` (`wave_m.fypp:798-827`).
    #[must_use]
    pub fn lag_l(&self, j: usize) -> Cplx {
        let x = self.x(j);
        let y_6 = self.y_i(6, j);
        if x != 0.0 {
            y_6 * pow_rc(x, self.l_i + Cplx::from_real(1.0))
        } else {
            Cplx::from_real(0.0)
        }
    }

    /// `eul_P(j)` (`wave_m.fypp:831-871`); `V_2` is a complex local upstream.
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn eul_p(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let y_2 = self.y_i(2, j);
        let v_2 = Cplx::from_real(self.cx.ml.coeff(idx::V_2, pt)?);
        if !self.l_i.feq(Cplx::from_real(0.0)) {
            if pt.x != 0.0 {
                Ok(v_2 * y_2 * pow_rc(pt.x, self.l_i))
            } else {
                Ok(Cplx::from_real(0.0))
            }
        } else {
            Ok(v_2 * y_2)
        }
    }

    /// `eul_rho(j)` (`wave_m.fypp:921-959`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn eul_rho(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let xi_r = self.xi_r(j)?;
        let lag_rho = self.lag_rho(j)?;
        let u = self.cx.ml.coeff(idx::U, pt)?;
        let du = self.cx.ml.dcoeff(idx::U, pt)?;
        let d = du + u - 3.0;
        if pt.x != 0.0 {
            Ok(lag_rho - Cplx::real_mul(d, xi_r).div_real(pt.x))
        } else {
            Ok(lag_rho)
        }
    }

    /// `lag_rho(j)` (`wave_m.fypp:963-1004`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn lag_rho(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let lag_p = self.lag_p(j)?;
        let lag_s = self.lag_s(j)?;
        let gamma_1 = self.cx.ml.coeff(idx::GAMMA_1, pt)?;
        if !lag_s.is_zero() {
            let ups_t = self.cx.ml.coeff(idx::UPS_T, pt)?;
            Ok(lag_p.div_real(gamma_1) - Cplx::real_mul(ups_t, lag_s))
        } else {
            Ok(lag_p.div_real(gamma_1))
        }
    }

    /// `eul_T(j)` (`wave_m.fypp:1008-1039`).
    ///
    /// # Errors
    ///
    /// Model errors.
    pub fn eul_t(&self, j: usize) -> Result<Cplx, GyreError> {
        let pt = self.gr.pt[j - 1];
        let xi_r = self.xi_r(j)?;
        let lag_t = self.lag_t(j)?;
        let v_2 = self.cx.ml.coeff(idx::V_2, pt)?;
        let nabla = self.cx.ml.coeff(idx::NABLA, pt)?;
        Ok(lag_t + Cplx::real_mul(nabla * v_2 * pt.x, xi_r))
    }
}
