// SPDX-License-Identifier: GPL-3.0-only
//! GYRE waves and modes: `wave_t` (`mode/wave_m.fypp`), its construction
//! from the radial BVP (`rad/rad_bvp_m.fypp:152-339`), and `mode_t` with
//! radial classification (`mode/mode_m.fypp:79-317`).

use crate::context::{Context, StateC};
use crate::crmath::{abs_c, atan2, sqrt_c};
use crate::ext_complex::ExtC;
use crate::fcomplex::Cplx;
use crate::grid::{fmax, fmin, Grid};
use crate::integ::{integral, integrate, integrate_c};
use crate::math_m::pow_rc;
use crate::model::idx;
use crate::model::EvolModel;
use crate::par::{ModePar, NumPar, OscPar};
use crate::rad::{GyreTap, RadBvp};
use crate::search::find_turn;
use crate::GyreError;
use spyres_math::{
    f_add_mesa, f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_sqrt_mesa,
    f_sub_mesa,
};

fn sq(x: f64) -> f64 {
    x * x
}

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
    e_scl2: f64,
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

/// `find_turn_parfait_(ml, gr, omega, l, j_i, x_i)` (`mode_m.fypp:321-348`):
/// the first grid point with `x > 0`, as a 1-based index and abscissa. The
/// `parfait_model_t` argument is not read and the crate has no such model.
///
/// # Errors
///
/// [`GyreError::Abort`] when no point has `x > 0`: upstream leaves `j_i` and
/// `x_i` unset on that path.
// Deferred: #1395 (unset j_i and x_i when no point has x > 0)
pub fn find_turn_parfait(gr: &Grid) -> Result<(usize, f64), GyreError> {
    for (j, p) in gr.pt.iter().enumerate() {
        if p.x > 0.0 {
            return Ok((j + 1, p.x));
        }
    }
    Err(GyreError::Abort(
        "find_turn_parfait_: no grid point has x > 0 (outputs unset upstream)",
    ))
}

/// `mode_t`: a wave with its classification.
#[derive(Debug, Clone)]
pub struct Mode<'a> {
    /// The normalised wave.
    pub wave: Wave<'a>,
    /// `n_pg`.
    pub n_pg: i32,
    /// `n_p`.
    pub n_p: i32,
    /// `n_g`.
    pub n_g: i32,
}

/// `count_windings_(y_1, y_2, n_c, n_a)` (`mode_m.fypp:255-317`).
fn count_windings(y_1: &[f64], y_2: &[f64]) -> (i32, i32) {
    let (mut n_c, mut n_a) = (0, 0);
    for j in 0..y_1.len().saturating_sub(1) {
        if y_1[j] >= 0.0 && y_1[j + 1] < 0.0 {
            let y_2_cross =
                y_2[j] - y_1[j] * (y_2[j + 1] - y_2[j]) / (y_1[j + 1] - y_1[j]);
            if y_2_cross >= 0.0 {
                n_a += 1;
            } else {
                n_c += 1;
            }
        } else if y_1[j] <= 0.0 && y_1[j + 1] > 0.0 {
            let y_2_cross =
                y_2[j] - y_1[j] * (y_2[j + 1] - y_2[j]) / (y_1[j + 1] - y_1[j]);
            if y_2_cross <= 0.0 {
                n_a += 1;
            } else {
                n_c += 1;
            }
        }
    }
    (n_c, n_a)
}

impl<'a> Mode<'a> {
    /// `mode_t(wv)` (`mode_m.fypp:79-112`).
    ///
    /// # Errors
    ///
    /// Eigenfunction, model, or turning-point errors during classification.
    pub fn new(wv: Wave<'a>) -> Result<Self, GyreError> {
        let mut wave = wv;
        let y_1_ref = wave.y_i(1, wave.j_ref);
        let f_phase = if abs_c(y_1_ref) > f64::MIN_POSITIVE {
            y_1_ref.conj().div_real(abs_c(y_1_ref))
        } else {
            Cplx::from_real(1.0)
        };
        wave.scl = wave.scl.div_real(wave.e().sqrt()) * f_phase;
        let mut md = Self {
            wave,
            n_pg: 0,
            n_p: 0,
            n_g: 0,
        };
        md.classify()?;
        Ok(md)
    }

    /// `classify_()` (`mode_m.fypp:116-251`).
    fn classify(&mut self) -> Result<(), GyreError> {
        let n = self.wave.n;
        if self.wave.l == 0 {
            let y_1: Vec<f64> =
                (1..=n).map(|j| self.wave.y_i(1, j).re).collect();
            let y_2: Vec<f64> =
                (1..=n).map(|j| self.wave.y_i(2, j).re).collect();
            let mut j_i = n;
            for j in 2..n {
                let (a, b, c) = (y_1[j - 2], y_1[j - 1], y_1[j]);
                if (b >= a && c >= b) || (b <= a && c <= b) {
                    j_i = j;
                    break;
                }
            }
            let (n_c, n_a) = count_windings(&y_1[j_i - 1..], &y_2[j_i - 1..]);
            self.n_p = n_a + n_c + 1;
            self.n_g = 0;
            self.n_pg = self.n_p - self.n_g;
        } else if self.wave.l == 1 && self.wave.os_p.alpha_grv != 0.0 {
            let mut y_1 = Vec::with_capacity(n);
            let mut y_2 = Vec::with_capacity(n);
            for j in 1..=n {
                y_1.push(self.wave.yt_1(j)?.re);
                y_2.push(self.wave.yt_2(j).re);
            }
            // `select type (ml)` (`mode/mode_m.fypp:184-191`): the port's
            // context holds an `EvolModel` (`evol_model_t`), so the
            // `class default` arm is the one taken; the `parfait_model_t`
            // arm (`find_turn_parfait`) needs a PARFAIT model, which is not
            // a model type of the port (`#170`).
            let (j_turn, _) = find_turn(
                self.wave.cx,
                &self.wave.gr,
                self.wave.omega.re,
                &self.wave.nm_p,
                &self.wave.os_p,
            )?;
            let j_i = j_turn + 1;
            let j_o = if y_1[n - 1] == 0.0 { n - 1 } else { n };
            let (n_c, n_a) = if j_i <= j_o {
                count_windings(&y_1[j_i - 1..j_o], &y_2[j_i - 1..j_o])
            } else {
                (0, 0)
            };
            self.n_p = n_a;
            self.n_g = n_c;
            self.n_pg = if self.n_p >= self.n_g {
                self.n_p - self.n_g + 1
            } else {
                self.n_p - self.n_g
            };
        } else {
            let y_1: Vec<f64> =
                (1..=n).map(|j| self.wave.y_i(1, j).re).collect();
            let y_2: Vec<f64> = (1..=n)
                .map(|j| (self.wave.y_i(2, j) + self.wave.y_i(3, j)).re)
                .collect();
            let j_i = if self.wave.os_p.inner_bound == "ZERO_R" {
                2
            } else {
                1
            };
            let (n_c, n_a) = count_windings(&y_1[j_i - 1..], &y_2[j_i - 1..]);
            self.n_p = n_a;
            self.n_g = n_c;
            self.n_pg = self.n_p - self.n_g;
        }
        Ok(())
    }

    /// `E_norm()`.
    ///
    /// # Errors
    ///
    /// As [`Wave::e_norm`].
    pub fn e_norm(&self) -> Result<f64, GyreError> {
        self.wave.e_norm()
    }

    /// `freq(units)`.
    ///
    /// # Errors
    ///
    /// As [`Wave::freq`].
    pub fn freq(&self, units: &str) -> Result<Cplx, GyreError> {
        self.wave.freq(units)
    }
}

/// `wave_t(bp, st, id)` for the radial BVP (`wave_t_hom_`,
/// `gyre/gyre/src/rad/rad_bvp_m.fypp:152-184`).
///
/// # Errors
///
/// Component and wave construction errors.
pub fn rad_wave_hom<'a>(
    bp: &mut RadBvp<'a>,
    omega: f64,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_hom()?;
    rad_wave_canonical(bp, omega, y, id)
}

/// `wave_t(bp, st, z_i, z_o, id)` for the radial BVP (`wave_t_inhom_`,
/// `gyre/gyre/src/rad/rad_bvp_m.fypp:188-225`).
///
/// # Errors
///
/// Component and wave construction errors.
///
/// # Panics
///
/// When `z_i` or `z_o` has the wrong length (`CHECK_BOUNDS`).
pub fn rad_wave_inhom<'a>(
    bp: &mut RadBvp<'a>,
    omega: f64,
    z_i: &[f64],
    z_o: &[f64],
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    assert_eq!(z_i.len(), bp.n_i(), "CHECK_BOUNDS(SIZE(z_i), n_i)");
    assert_eq!(z_o.len(), bp.n_o(), "CHECK_BOUNDS(SIZE(z_o), n_o)");
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_inhom(z_i, z_o)?;
    rad_wave_canonical(bp, omega, y, id)
}

/// Conversion to canonical form (`trans_vars(..., from=.FALSE.)`), then
/// `wave_t_y_`.
fn rad_wave_canonical<'a>(
    bp: &RadBvp<'a>,
    omega: f64,
    mut y: Vec<f64>,
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    for j in 0..bp.n() {
        let yj = bp.tr.trans_vars_to([y[2 * j], y[2 * j + 1]], j, omega)?;
        y[2 * j] = yj[0];
        y[2 * j + 1] = yj[1];
    }
    rad_wave_y(bp, omega, &y, id)
}

/// `wave_t_y_(bp, st, y, id)` for the radial BVP
/// (`gyre/gyre/src/rad/rad_bvp_m.fypp:229-339`).
///
/// # Errors
///
/// Model, quasi-adiabatic evaluation and wave construction errors.
///
/// # Panics
///
/// When `y` is not `2 n` long (`CHECK_BOUNDS`).
pub fn rad_wave_y<'a>(
    bp: &RadBvp<'a>,
    omega: f64,
    y: &[f64],
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    let n = bp.n();
    assert_eq!(y.len(), 2 * n, "CHECK_BOUNDS(SHAPE(y), (n_e, n))");
    let cx = bp.cx;
    let ml = cx.ml;
    let mut c_1 = vec![0.0; n];
    let mut y_4 = vec![0.0; n];
    let mut deul_phi = vec![0.0; n];
    for j in 0..n {
        let pt = bp.gr.pt[j];
        let u = ml.coeff(idx::U, pt)?;
        c_1[j] = ml.coeff(idx::C_1, pt)?;
        y_4[j] = -u * y[2 * j];
        deul_phi[j] = if pt.x != 0.0 {
            y_4[j] / (c_1[j] * pt.x)
        } else {
            0.0
        };
    }
    let mut eul_phi = vec![0.0_f64; n];
    let s_i = bp.gr.s_i();
    for s in s_i..=bp.gr.s_o() {
        let j_i = bp.gr.j_s_i(s);
        let j_o = bp.gr.j_s_o(s);
        let x_seg: Vec<f64> =
            bp.gr.pt[j_i - 1..j_o].iter().map(|p| p.x).collect();
        let seg_int = integral(&x_seg, &deul_phi[j_i - 1..j_o]);
        let offset = if s > s_i { eul_phi[j_i - 2] } else { 0.0 };
        for (k, &v) in seg_int.iter().enumerate() {
            eul_phi[j_i - 1 + k] = v + offset;
        }
    }
    let (e_n, y4_n) = (eul_phi[n - 1], y_4[n - 1]);
    for v in &mut eul_phi {
        *v = *v - e_n - y4_n;
    }
    // y_g(1:2,:) = y; y_g(3,:) = y_3 = c_1*eul_phi; y_g(4,:) = y_4
    let mut y_g = vec![0.0; 4 * n];
    for j in 0..n {
        y_g[4 * j] = y[2 * j];
        y_g[4 * j + 1] = y[2 * j + 1];
        y_g[4 * j + 2] = c_1[j] * eul_phi[j];
        y_g[4 * j + 3] = y_4[j];
    }
    // st_c = state_ct(CMPLX(st%omega, KIND=RD), st%omega)
    let st_c = StateC {
        omega: Cplx::from_real(omega),
        omega_r: omega,
    };
    let y_c = if let Some(qe) = &bp.qe {
        // `gyre/gyre/src/rad/rad_bvp_m.fypp:320`
        qe.y_qad(cx, &st_c, &y_g)?
    } else {
        let mut y_c = vec![Cplx::from_real(0.0); 6 * n];
        for j in 0..n {
            for r in 0..4 {
                y_c[6 * j + r] = Cplx::from_real(y_g[4 * j + r]);
            }
        }
        y_c
    };
    let discrim = ExtC::from_extr(bp.det()?);
    Wave::new(
        st_c.omega, y_c, discrim, cx, &bp.gr, &bp.md_p, &bp.nm_p, &bp.os_p, id,
    )
}

/// gfortran's masked `MINVAL` (`min = true`) or `MAXVAL` of `x` with
/// `MASK = x /= 0` as `wave_m.o` compiles it for `dx_min`/`dx_max`.
fn masked_extremum(x: &[f64], min: bool) -> f64 {
    let mut seen_nan = false;
    let mut start = None;
    for (i, &v) in x.iter().enumerate() {
        if v != 0.0 {
            let ok = if min {
                v <= f64::INFINITY
            } else {
                v >= f64::NEG_INFINITY
            };
            if ok {
                start = Some(i);
                break;
            }
            seen_nan = true;
        }
    }
    let Some(i0) = start else {
        return if seen_nan {
            f64::from_bits(0x7FF8_0000_0000_0000)
        } else if min {
            f64::MAX
        } else {
            -f64::MAX
        };
    };
    let mut limit = x[i0];
    for &v in &x[i0 + 1..] {
        if v != 0.0 {
            limit = if min {
                f_min_mesa(v, limit)
            } else {
                f_max_mesa(v, limit)
            };
        }
    }
    limit
}
