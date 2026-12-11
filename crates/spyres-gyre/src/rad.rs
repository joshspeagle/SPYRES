// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's reduced-order radial adiabatic problem: variable transforms
//! (`rad/rad_trans_m.fypp`), oscillation equations (`rad/rad_eqns_m.fypp`),
//! boundary conditions (`rad/rad_bound_m.fypp`, with
//! `common/atmos_m.fypp`), difference equations (`rad/rad_diff_m.fypp`
//! over `diff/colloc_diff_m.fypp`), and the boundary-value problem
//! (`rad/rad_bvp_m.fypp` over `bvp/bvp_m.fypp`).
//!
//! All `2 x 2` matrices are column-major `[a11, a21, a12, a22]`.

use crate::atmos::{eval_atmos_coeffs_isothrm, eval_atmos_coeffs_unno};
use crate::context::Context;
use crate::diff::{diff_scheme, Diff, Eqns};
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::grid::{Grid, Point};
use crate::matmul::matmul_rr;
use crate::model::idx;
use crate::par::{ModePar, NumPar, OscPar};
use crate::GyreError;

fn sq(x: f64) -> f64 {
    x * x
}

/// Variable sets of `rad_trans_t` (`rad_trans_m.fypp:46-50`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadTransSet {
    /// `SET`.
    Gyre,
    /// `DZIEM_SET`.
    Dziem,
    /// `JCD_SET`.
    Jcd,
    /// `MIX_SET`.
    Mix,
    /// `LAGP_SET`.
    Lagp,
}

/// `rad_trans_t` (`rad_trans_m.fypp`).
#[derive(Debug, Clone)]
pub struct RadTrans {
    /// Per stencil point: `[V_2, dV_2, c_1, dc_1]` (`J_V_2 .. J_DC_1`).
    coeff: Vec<[f64; 4]>,
    set: RadTransSet,
}

impl RadTrans {
    /// `rad_trans_t(cx, md_p, os_p)` (`rad_trans_m.fypp:96-128`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for an invalid `variables_set`.
    pub fn new(os_p: &OscPar) -> Result<Self, GyreError> {
        let set = match os_p.variables_set.as_str() {
            "GYRE" => RadTransSet::Gyre,
            "DZIEM" => RadTransSet::Dziem,
            "JCD" => RadTransSet::Jcd,
            "MIX" => RadTransSet::Mix,
            "LAGP" => RadTransSet::Lagp,
            _ => return Err(GyreError::Abort("invalid variables_set")),
        };
        Ok(Self {
            coeff: Vec::new(),
            set,
        })
    }

    /// `set` is one of those for which `trans_*` apply a transformation
    /// (`set /= SET .AND. set /= DZIEM_SET .AND. set /= MIX_SET`).
    fn active(&self) -> bool {
        !matches!(
            self.set,
            RadTransSet::Gyre | RadTransSet::Dziem | RadTransSet::Mix
        )
    }

    /// `stencil(pt)` (`rad_trans_m.fypp:132-168`).
    ///
    /// # Errors
    ///
    /// Model evaluation errors.
    pub fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt: &[Point],
    ) -> Result<(), GyreError> {
        let ml = cx.ml;
        ml.check(&[idx::V_2, idx::U, idx::C_1])?;
        self.coeff = Vec::with_capacity(pt.len());
        for &p in pt {
            let (v_2, dv_2) = if ml.is_vacuum(p)? {
                (f64::MAX, f64::MAX)
            } else {
                (ml.coeff(idx::V_2, p)?, ml.dcoeff(idx::V_2, p)?)
            };
            let c_1 = ml.coeff(idx::C_1, p)?;
            let dc_1 = ml.dcoeff(idx::C_1, p)?;
            self.coeff.push([v_2, dv_2, c_1, dc_1]);
        }
        Ok(())
    }

    /// `G_(i, st)` (`rad_trans_m.fypp:333-356`); `i` is 0-based.
    fn g(&self, i: usize, omega: f64) -> Result<[f64; 4], GyreError> {
        match self.set {
            // G_jcd_ (:360-392)
            RadTransSet::Jcd => {
                let c_1 = self.coeff[i][2];
                Ok([1.0, 0.0, 0.0, 1.0 / (c_1 * sq(omega))])
            }
            // G_lagp_ (:396-423)
            RadTransSet::Lagp => {
                let v_2 = self.coeff[i][0];
                Ok([1.0, -v_2, 0.0, v_2])
            }
            _ => Err(GyreError::Abort("invalid set")),
        }
    }

    /// `H_(i, st)` (`rad_trans_m.fypp:427-450`).
    fn h(&self, i: usize, omega: f64) -> Result<[f64; 4], GyreError> {
        match self.set {
            // H_jcd_ (:454-486)
            RadTransSet::Jcd => {
                let c_1 = self.coeff[i][2];
                Ok([1.0, 0.0, 0.0, c_1 * sq(omega)])
            }
            // H_lagp_ (:490-517)
            RadTransSet::Lagp => {
                let v_2 = self.coeff[i][0];
                Ok([1.0, 1.0, 0.0, 1.0 / v_2])
            }
            _ => Err(GyreError::Abort("invalid vars")),
        }
    }

    /// `dH_(i, st)` (`rad_trans_m.fypp:521-543`).
    fn dh(&self, i: usize, omega: f64) -> Result<[f64; 4], GyreError> {
        match self.set {
            // dH_jcd_ (:547-580)
            RadTransSet::Jcd => {
                let c_1 = self.coeff[i][2];
                let dc_1 = self.coeff[i][3];
                Ok([0.0, 0.0, 0.0, c_1 * dc_1 * sq(omega)])
            }
            // dH_lagp_ (:584-612)
            RadTransSet::Lagp => {
                let v_2 = self.coeff[i][0];
                let dv_2 = self.coeff[i][1];
                Ok([0.0, 0.0, 0.0, -dv_2 / v_2])
            }
            _ => Err(GyreError::Abort("invalid set")),
        }
    }

    /// `trans_eqns(xA, i, st, from)` with `from = .TRUE.`
    /// (`rad_trans_m.fypp:172-221`): `xA = MATMUL(G, MATMUL(xA, H) - dH)`.
    ///
    /// # Errors
    ///
    /// [`GyreError::Num`] if `MATMUL` were not inlined; invalid set.
    pub fn trans_eqns(
        &self,
        xa: &[f64; 4],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 4], GyreError> {
        if !self.active() {
            return Ok(*xa);
        }
        let g = self.g(i, omega)?;
        let h = self.h(i, omega)?;
        let dh = self.dh(i, omega)?;
        let xah = matmul_rr(xa, &h, 2, 2, 2)?;
        let t: Vec<f64> =
            xah.iter().zip(dh.iter()).map(|(a, b)| a - b).collect();
        let r = matmul_rr(&g, &t, 2, 2, 2)?;
        Ok([r[0], r[1], r[2], r[3]])
    }

    /// `trans_eqns` with `from = .FALSE.` (`rad_trans_m.fypp:218-220`).
    ///
    /// # Errors
    ///
    /// Always [`GyreError::Abort`] (`not currently supported`).
    pub fn trans_eqns_to(&self) -> Result<[f64; 4], GyreError> {
        Err(GyreError::Abort("not currently supported"))
    }

    /// `trans_cond(C, i, st, from)` for a `rows x 2` column-major `C`
    /// (`rad_trans_m.fypp:225-275`): `C = MATMUL(C, H)` (`from`) or
    /// `C = MATMUL(C, G)`.
    ///
    /// # Errors
    ///
    /// [`GyreError::Num`] if `MATMUL` were not inlined; invalid set.
    pub fn trans_cond_dir(
        &self,
        c: &[f64],
        rows: usize,
        i: usize,
        omega: f64,
        from: bool,
    ) -> Result<Vec<f64>, GyreError> {
        if !self.active() {
            return Ok(c.to_vec());
        }
        let m = if from {
            self.h(i, omega)?
        } else {
            self.g(i, omega)?
        };
        Ok(matmul_rr(c, &m, rows, 2, 2)?)
    }

    /// [`Self::trans_cond_dir`] with `from = .TRUE.` for a `1 x 2` `C`.
    ///
    /// # Errors
    ///
    /// As [`Self::trans_cond_dir`].
    pub fn trans_cond(
        &self,
        c: &[f64; 2],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 2], GyreError> {
        let r = self.trans_cond_dir(c, 1, i, omega, true)?;
        Ok([r[0], r[1]])
    }

    /// [`Self::trans_cond_dir`] with `from = .TRUE.` for a `2 x 2` `C`
    /// (`rad_match`).
    ///
    /// # Errors
    ///
    /// As [`Self::trans_cond_dir`].
    pub fn trans_cond_2x2(
        &self,
        c: &[f64; 4],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 4], GyreError> {
        let r = self.trans_cond_dir(c, 2, i, omega, true)?;
        Ok([r[0], r[1], r[2], r[3]])
    }

    /// `trans_vars(y, i, st, from)` (`rad_trans_m.fypp:279-329`):
    /// `y = MATMUL(G, y)` (`from`) or `y = MATMUL(H, y)`.
    ///
    /// # Errors
    ///
    /// Invalid set.
    pub fn trans_vars(
        &self,
        y: [f64; 2],
        i: usize,
        omega: f64,
        from: bool,
    ) -> Result<[f64; 2], GyreError> {
        if !self.active() {
            return Ok(y);
        }
        let m = if from {
            self.g(i, omega)?
        } else {
            self.h(i, omega)?
        };
        let r = crate::matmul::matvec_r(&m, &y, 2, 2);
        Ok([r[0], r[1]])
    }

    /// `trans_vars(..., from=.FALSE.)`.
    ///
    /// # Errors
    ///
    /// Invalid set.
    pub fn trans_vars_to(
        &self,
        y: [f64; 2],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 2], GyreError> {
        self.trans_vars(y, i, omega, false)
    }
}

/// `rad_eqns_t` (`rad_eqns_m.fypp`).
#[derive(Debug, Clone)]
pub struct RadEqns {
    tr: RadTrans,
    alpha_omg: f64,
    /// Per stencil point `[V, As, U, c_1, Gamma_1]`.
    coeff: Vec<[f64; 5]>,
    x: Vec<f64>,
}

fn alpha_omg(os_p: &OscPar) -> Result<f64, GyreError> {
    match os_p.time_factor.as_str() {
        "OSC" => Ok(1.0),
        "EXP" => Ok(-1.0),
        _ => Err(GyreError::Abort("invalid time_factor")),
    }
}

impl RadEqns {
    /// `rad_eqns_t(cx, md_p, os_p)` (`rad_eqns_m.fypp:84-112`).
    ///
    /// # Errors
    ///
    /// As [`RadTrans::new`]; invalid `time_factor`.
    pub fn new(os_p: &OscPar) -> Result<Self, GyreError> {
        Ok(Self {
            tr: RadTrans::new(os_p)?,
            alpha_omg: alpha_omg(os_p)?,
            coeff: Vec::new(),
            x: Vec::new(),
        })
    }

    /// `stencil(pt)` (`rad_eqns_m.fypp:116-160`).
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
        ml.check(&[idx::V_2, idx::AS, idx::U, idx::C_1, idx::GAMMA_1])?;
        self.coeff = Vec::with_capacity(pt.len());
        for &p in pt {
            if ml.is_vacuum(p)? {
                return Err(GyreError::Assert(
                    "Attempt to stencil at vacuum point",
                ));
            }
            self.coeff.push([
                ml.coeff(idx::V_2, p)? * sq(p.x),
                ml.coeff(idx::AS, p)?,
                ml.coeff(idx::U, p)?,
                ml.coeff(idx::C_1, p)?,
                ml.coeff(idx::GAMMA_1, p)?,
            ]);
        }
        self.tr.stencil(cx, pt)?;
        self.x = pt.iter().map(|p| p.x).collect();
        Ok(())
    }

    /// `xA(i, st)` (`rad_eqns_m.fypp:183-...`).
    ///
    /// # Errors
    ///
    /// Context and model errors.
    pub fn xa(&self, i: usize, omega: f64) -> Result<[f64; 4], GyreError> {
        let [v, a_s, u, c_1, gamma_1] = self.coeff[i];
        let omega_c = omega;
        let xa = [
            v / gamma_1 - 1.0,
            c_1 * self.alpha_omg * sq(omega_c) + u - a_s,
            -(v / gamma_1),
            a_s - u + 3.0,
        ];
        self.tr.trans_eqns(&xa, i, omega)
    }

    /// `A(i, st) = xA(i, st)/pt(i)%x` (`rad_eqns_m.fypp:164-...`).
    ///
    /// # Errors
    ///
    /// As [`RadTrans::trans_eqns`].
    pub fn a(&self, i: usize, omega: f64) -> Result<[f64; 4], GyreError> {
        let xa = self.xa(i, omega)?;
        let x = self.x[i];
        Ok([
            spyres_math::f_div_mesa(xa[0], x),
            spyres_math::f_div_mesa(xa[1], x),
            spyres_math::f_div_mesa(xa[2], x),
            spyres_math::f_div_mesa(xa[3], x),
        ])
    }
}

/// `warned` of `atmos_chi_r_` (`common/atmos_m.fypp:77`, `SAVE`).
static ATMOS_CHI_R_WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// `atmos_chi(V, As, c_1, Gamma_1, alpha_omg, omega, lambda)` for real
/// arguments (`atmos_chi_r_`, `common/atmos_m.fypp:59-114`).
#[must_use]
pub fn atmos_chi_r(
    v: f64,
    a_s: f64,
    c_1: f64,
    gamma_1: f64,
    alpha_omg: f64,
    omega: f64,
    lambda: f64,
) -> f64 {
    let a_11 = v / gamma_1 - 3.0;
    let a_12 = lambda / (c_1 * alpha_omg * sq(omega)) - v / gamma_1;
    let a_21 = c_1 * alpha_omg * sq(omega) - a_s;
    let a_22 = a_s + 1.0;
    let b = -(a_11 + a_22);
    let c = a_11 * a_22 - a_12 * a_21;
    let psi2 = sq(b) - 4.0 * c;
    if psi2 < 0.0 {
        // `logical, save :: warned` (`common/atmos_m.fypp:77`): the warning
        // is written once per process (`common/atmos_m.fypp:93-96`).
        if !ATMOS_CHI_R_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            crate::warn::warn(
                "gyre/gyre/src/common/atmos_m.fypp",
                94,
                "Discarding imaginary part of atmospheric radial wavenumber",
            );
        }
        -b / 2.0
    } else if b >= 0.0 {
        (-b - spyres_math::f_sqrt_mesa(psi2)) / 2.0
    } else {
        2.0 * c / (-b + spyres_math::f_sqrt_mesa(psi2))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RadOuterBound {
    Vacuum,
    Dziem,
    Isothrm,
    Unno,
    Jcd,
}

/// `rad_bound_t` (`rad_bound_m.fypp`).
#[derive(Debug, Clone)]
pub struct RadBound {
    tr: RadTrans,
    alpha_omg: f64,
    zero_r: bool,
    /// `coeff(1, J_C_1)`.
    c_1_i: f64,
    /// `coeff(2, [J_V, J_AS, J_C_1, J_GAMMA_1])`.
    atm_o: [f64; 4],
    outer: RadOuterBound,
}

impl RadBound {
    /// `n_i`, `n_o`, `n_e`.
    pub const N_I: usize = 1;
    /// See [`Self::N_I`].
    pub const N_O: usize = 1;
    /// See [`Self::N_I`].
    pub const N_E: usize = 2;

    /// `rad_bound_t(cx, md_p, os_p)` (`rad_bound_m.fypp:100-183`) and its
    /// `stencil_` (`:187-242`).
    ///
    /// # Errors
    ///
    /// Invalid options (`ABORT`), boundary assertions, model errors.
    pub fn new(cx: &Context<'_>, os_p: &OscPar) -> Result<Self, GyreError> {
        let tr = RadTrans::new(os_p)?;
        let ml = cx.ml;
        let pt_i = cx.pt_i;
        let pt_o = cx.pt_o;
        let zero_r = match os_p.inner_bound.as_str() {
            "REGULAR" => {
                if pt_i.x != 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x /= 0",
                    ));
                }
                false
            }
            "ZERO_R" => {
                if pt_i.x == 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x == 0",
                    ));
                }
                true
            }
            _ => return Err(GyreError::Abort("invalid inner_bound")),
        };
        let non_vac = |t: RadOuterBound| -> Result<RadOuterBound, GyreError> {
            Ok(if ml.is_vacuum(pt_o)? {
                RadOuterBound::Vacuum
            } else {
                t
            })
        };
        let outer = match os_p.outer_bound.as_str() {
            "VACUUM" => RadOuterBound::Vacuum,
            "DZIEM" => non_vac(RadOuterBound::Dziem)?,
            "ISOTHERMAL" => non_vac(RadOuterBound::Isothrm)?,
            "UNNO" => non_vac(RadOuterBound::Unno)?,
            "JCD" => non_vac(RadOuterBound::Jcd)?,
            _ => return Err(GyreError::Abort("invalid outer_bound")),
        };
        let alpha_omg = match os_p.time_factor.as_str() {
            "OSC" => 1.0,
            "EXP" => -1.0,
            _ => return Err(GyreError::Abort("invalid time_factor")),
        };
        // stencil_
        ml.check(&[idx::V_2, idx::U, idx::C_1, idx::GAMMA_1])?;
        let c_1_i = if zero_r {
            0.0
        } else {
            ml.coeff(idx::C_1, pt_i)?
        };
        let atm_o = match outer {
            RadOuterBound::Vacuum => {
                // coeff(2,J_U) (rad_bound_m.fypp:217), not used
                let _ = ml.coeff(idx::U, pt_o)?;
                [0.0; 4]
            }
            RadOuterBound::Dziem => [
                ml.coeff(idx::V_2, pt_o)? * sq(pt_o.x),
                0.0,
                ml.coeff(idx::C_1, pt_o)?,
                0.0,
            ],
            RadOuterBound::Isothrm | RadOuterBound::Jcd => {
                let (v, a_s, c_1, g1) = eval_atmos_coeffs_isothrm(ml, pt_o)?;
                [v, a_s, c_1, g1]
            }
            RadOuterBound::Unno => {
                let (v, a_s, c_1, g1) = eval_atmos_coeffs_unno(ml, pt_o)?;
                [v, a_s, c_1, g1]
            }
        };
        let mut bd = Self {
            tr,
            alpha_omg,
            zero_r,
            c_1_i,
            atm_o,
            outer,
        };
        bd.tr.stencil(cx, &[pt_i, pt_o])?;
        Ok(bd)
    }

    /// `build_i(st, B, scl)` (`rad_bound_m.fypp:246-347`).
    ///
    /// # Errors
    ///
    /// As [`RadTrans::trans_cond`].
    pub fn build_i(
        &self,
        omega: f64,
    ) -> Result<([f64; 2], [f64; 1]), GyreError> {
        let omega_c = omega;
        let b = if self.zero_r {
            [1.0, 0.0]
        } else {
            [self.c_1_i * self.alpha_omg * sq(omega_c), 0.0]
        };
        Ok((self.tr.trans_cond(&b, 0, omega)?, [1.0]))
    }

    /// `build_o(st, B, scl)` over `build_vacuum_o_`, `build_dziem_o_`,
    /// `build_decomp_o_` and `build_jcd_o_` (`rad_bound_m.fypp:351-567`).
    ///
    /// # Errors
    ///
    /// As [`RadTrans::trans_cond`].
    pub fn build_o(
        &self,
        omega: f64,
    ) -> Result<([f64; 2], [f64; 1]), GyreError> {
        let [v, a_s, c_1, gamma_1] = self.atm_o;
        let omega_c = omega;
        let b = match self.outer {
            RadOuterBound::Vacuum => [1.0, -1.0],
            RadOuterBound::Dziem => {
                [1.0 - (4.0 + c_1 * self.alpha_omg * sq(omega_c)) / v, -1.0]
            }
            RadOuterBound::Isothrm | RadOuterBound::Unno => {
                let a_11 = v / gamma_1 - 3.0;
                let a_12 = -v / gamma_1;
                let chi = atmos_chi_r(
                    v,
                    a_s,
                    c_1,
                    gamma_1,
                    self.alpha_omg,
                    omega_c,
                    0.0,
                );
                [-(chi - a_11), a_12]
            }
            RadOuterBound::Jcd => {
                let chi = atmos_chi_r(
                    v,
                    a_s,
                    c_1,
                    gamma_1,
                    self.alpha_omg,
                    omega_c,
                    0.0,
                );
                let b_11 = v / gamma_1 - 3.0;
                let b_12 = -v / gamma_1;
                [chi - b_11, -b_12]
            }
        };
        Ok((self.tr.trans_cond(&b, 1, omega)?, [1.0]))
    }
}

/// `rad_match_t` (`rad/rad_match_m.fypp`).
#[derive(Debug, Clone)]
pub struct RadMatch {
    u_l: f64,
    u_r: f64,
    tr: RadTrans,
}

impl RadMatch {
    /// `rad_match_t(cx, pt_a, pt_b, md_p, os_p)` (`rad_match_m.fypp:80-132`).
    ///
    /// # Errors
    ///
    /// Model evaluation or transform errors.
    pub fn new(
        cx: &Context<'_>,
        pt_a: Point,
        pt_b: Point,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let ml = cx.ml;
        ml.check(&[idx::U])?;
        let u_l = ml.coeff(idx::U, pt_a)?;
        let u_r = ml.coeff(idx::U, pt_b)?;
        let mut tr = RadTrans::new(os_p)?;
        tr.stencil(cx, &[pt_a, pt_b])?;
        Ok(Self { u_l, u_r, tr })
    }

    /// `build(st, E_l, E_r, scl)` (`rad_match_m.fypp:136-187`).
    ///
    /// # Errors
    ///
    /// Transform errors.
    pub fn build(
        &self,
        omega: f64,
    ) -> Result<([f64; 4], [f64; 4], ExtR), GyreError> {
        let e_l = self.tr.trans_cond_2x2(
            &[-1.0, self.u_l, 0.0, -self.u_l],
            0,
            omega,
        )?;
        let e_r = self.tr.trans_cond_2x2(
            &[1.0, -self.u_r, 0.0, self.u_r],
            1,
            omega,
        )?;
        Ok((e_l, e_r, ExtR::from_real(1.0)))
    }
}

#[derive(Debug, Clone)]
enum RadDiffKind {
    Diff(Diff<RadEqns>),
    Match(RadMatch),
}

/// `rad_diff_t` (`rad_diff_m.fypp:69-131`): the difference scheme of
/// `diff_factory_m.fypp` on a regular subinterval and `rad_match_t` at a
/// segment boundary.
#[derive(Debug, Clone)]
pub struct RadDiff {
    kind: RadDiffKind,
}

impl Eqns<f64> for RadEqns {
    type State = f64;

    fn n_e(&self) -> usize {
        2
    }

    fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt: &[Point],
    ) -> Result<(), GyreError> {
        RadEqns::stencil(self, cx, pt)
    }

    fn a(
        &self,
        _cx: &Context<'_>,
        i: usize,
        st: f64,
    ) -> Result<Vec<f64>, GyreError> {
        Ok(RadEqns::a(self, i, st)?.to_vec())
    }

    fn xa(
        &self,
        _cx: &Context<'_>,
        i: usize,
        st: f64,
    ) -> Result<Vec<f64>, GyreError> {
        Ok(RadEqns::xa(self, i, st)?.to_vec())
    }
}

impl RadDiff {
    /// `rad_diff_t(cx, pt_a, pt_b, md_p, nm_p, os_p)`.
    ///
    /// # Errors
    ///
    /// Stencil errors; invalid `diff_scheme` (`ABORT`).
    pub fn new(
        cx: &Context<'_>,
        pt_a: Point,
        pt_b: Point,
        nm_p: &NumPar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        if pt_a.s != pt_b.s {
            return Ok(Self {
                kind: RadDiffKind::Match(RadMatch::new(cx, pt_a, pt_b, os_p)?),
            });
        }
        let eq = RadEqns::new(os_p)?;
        let scheme = diff_scheme(&nm_p.diff_scheme)?;
        Ok(Self {
            kind: RadDiffKind::Diff(Diff::new::<f64>(
                eq, cx, pt_a, pt_b, scheme, None,
            )?),
        })
    }

    /// `build(st, E_l, E_r, scl)` (`rad_diff_m.fypp:109-131`).
    ///
    /// # Errors
    ///
    /// LAPACK errors, eigendecomposition errors, and nonzero `XGESVX` info.
    pub fn build(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<([f64; 4], [f64; 4], ExtR), GyreError> {
        let (e_l, e_r, scl) = match &self.kind {
            RadDiffKind::Match(mt) => return mt.build(omega),
            RadDiffKind::Diff(df) => df.build::<f64>(cx, omega)?,
        };
        Ok((
            [e_l[0], e_l[1], e_l[2], e_l[3]],
            [e_r[0], e_r[1], e_r[2], e_r[3]],
            scl,
        ))
    }
}

/// `rad_bvp_t` (`rad_bvp_m.fypp:84-148`) over `bvp_rt` (`bvp_m.fypp`).
#[derive(Debug, Clone)]
pub struct RadBvp<'a> {
    /// The context.
    pub cx: &'a Context<'a>,
    /// The (refined) grid.
    pub gr: Grid,
    bd: RadBound,
    df: Vec<RadDiff>,
    /// Variable transform on the full grid.
    pub tr: RadTrans,
    /// The system matrix.
    pub sm: crate::sysmtx_factory::Sysmtx<f64>,
    factored: bool,
    /// The quasi-adiabatic evaluator `qe`, set when `quasiad_eigfuncs`.
    pub qe: Option<crate::qad_eval::QadEval>,
    /// `md_p`, `nm_p`, `os_p`.
    pub md_p: ModePar,
    /// See [`Self::md_p`].
    pub nm_p: NumPar,
    /// See [`Self::md_p`].
    pub os_p: OscPar,
}

/// Observer of intermediate values at the points where the G0 oracle
/// taps sit (`benchmarks/fortran_mesa/gyre_oracles/apply_taps.py`). The
/// default methods do nothing.
pub trait GyreTap {
    /// After `refine_grid` (`lib/gyre_mesa_m.fypp:319`): the refined grid
    /// and the real scan frequencies.
    fn grid_scan(&mut self, _gr: &Grid, _omega_re: &[f64]) {}
    /// Start of `bvp%build` after the boundary rows are set
    /// (`bvp_m.fypp:155`); `mode_build` marks builds made to construct a
    /// mode.
    fn build(
        &mut self,
        _n: usize,
        _mode_build: bool,
        _omega: f64,
        _b_i: &[f64; 2],
        _b_o: &[f64; 2],
    ) {
    }
    /// After `set_E(j, ...)` (`bvp_m.fypp:162`), `j` 1-based.
    fn block(
        &mut self,
        _j: usize,
        _e_l: &[f64; 4],
        _e_r: &[f64; 4],
        _scl: ExtR,
    ) {
    }
    /// After `discrim = bp%det()` (`search/discrim_m.fypp:67`).
    fn discrim(&mut self, _omega: f64, _det: ExtR) {}
    /// [`Self::build`] for a complex (`bvp_ct`) build: `B_i(3, 6)` and
    /// `B_o(3, 6)` column-major.
    fn build_c(
        &mut self,
        _n: usize,
        _mode_build: bool,
        _omega: Cplx,
        _b_i: &[Cplx; 18],
        _b_o: &[Cplx; 18],
    ) {
    }
    /// [`Self::block`] for a complex build: `6 x 6` blocks, column-major.
    fn block_c(
        &mut self,
        _j: usize,
        _e_l: &[Cplx; 36],
        _e_r: &[Cplx; 36],
        _scl: ExtC,
    ) {
    }
    /// [`Self::discrim`] for a complex discriminant.
    fn discrim_c(&mut self, _omega: Cplx, _det: ExtC) {}
    /// [`Self::build`] for a 4x4 adiabatic (`ad_bvp_t`) build:
    /// `B_i(2, 4)` and `B_o(2, 4)` column-major.
    fn build_ad(
        &mut self,
        _n: usize,
        _mode_build: bool,
        _omega: f64,
        _b_i: &[f64; 8],
        _b_o: &[f64; 8],
    ) {
    }
    /// [`Self::block`] for a 4x4 adiabatic build: `4 x 4` blocks, column-major.
    fn block_ad(
        &mut self,
        _j: usize,
        _e_l: &[f64; 16],
        _e_r: &[f64; 16],
        _scl: ExtR,
    ) {
    }
    /// An adiabatic mode that passed the `n_pg` filter of
    /// `process_mode_ad` (`lib/gyre_mesa_m.fypp:417`): `omega` and
    /// `[l, n_p, n_g, n_pg, n]`.
    fn mode_ad(&mut self, _omega: Cplx, _ints: [i64; 5]) {}
    /// A nonadiabatic mode passed to `process_mode_nad`
    /// (`lib/gyre_mesa_m.fypp:462`).
    fn mode_nad(&mut self, _omega: Cplx, _ints: [i64; 5]) {}
    /// Start of a mode-parameter group in `get_modes`.
    fn mode_par(&mut self, _l: i32, _i: usize) {}
}

/// A tap that records nothing.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoTap;

impl GyreTap for NoTap {}

impl<'a> RadBvp<'a> {
    /// `rad_bvp_t(cx, gr, md_p, nm_p, os_p)`.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for an invalid `matrix_type`; component and
    /// quasi-adiabatic evaluator construction errors.
    pub fn new(
        cx: &'a Context<'a>,
        gr: &Grid,
        md_p: &ModePar,
        nm_p: &NumPar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        // `rad/rad_bvp_m.fypp:102-104`: `alpha_grv /= 1` only warns.
        if os_p.alpha_grv != 1.0 {
            crate::warn::warn(
                "gyre/gyre/src/rad/rad_bvp_m.fypp",
                103,
                "alpha_grv is ignored in 2nd-order radial equations",
            );
        }
        let bd = RadBound::new(cx, os_p)?;
        let mut df = Vec::with_capacity(gr.n() - 1);
        for j in 0..gr.n() - 1 {
            df.push(RadDiff::new(cx, gr.pt[j], gr.pt[j + 1], nm_p, os_p)?);
        }
        let n = df.len() + 1;
        // `sysmtx_r_(...)` (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp:59-81`)
        let sm = crate::sysmtx_factory::sysmtx(
            n - 1,
            RadBound::N_E,
            RadBound::N_I,
            RadBound::N_O,
            &nm_p.matrix_type,
        )?;
        let mut tr = RadTrans::new(os_p)?;
        tr.stencil(cx, &gr.pt)?;
        // `gyre/gyre/src/rad/rad_bvp_m.fypp:134-138`
        let qe = if os_p.quasiad_eigfuncs {
            let mut qad_os_p = os_p.clone();
            qad_os_p.variables_set = "GYRE".into();
            Some(crate::qad_eval::QadEval::new(cx, gr, md_p, &qad_os_p)?)
        } else {
            None
        };
        Ok(Self {
            cx,
            gr: gr.clone(),
            bd,
            df,
            tr,
            sm,
            factored: false,
            qe,
            md_p: md_p.clone(),
            nm_p: nm_p.clone(),
            os_p: os_p.clone(),
        })
    }

    /// Number of grid points `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.df.len() + 1
    }

    /// `build(st)` (`bvp_m.fypp:133-173`).
    ///
    /// # Errors
    ///
    /// Component errors.
    pub fn build(
        &mut self,
        omega: f64,
        mode_build: bool,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        let (b_i, scl_i) = self.bd.build_i(omega)?;
        self.sm.set_b_i(&b_i, &scl_i);
        let (b_o, scl_o) = self.bd.build_o(omega)?;
        self.sm.set_b_o(&b_o, &scl_o);
        tap.build(self.n(), mode_build, omega, &b_i, &b_o);
        for j in 0..self.n() - 1 {
            let (e_l, e_r, scl) = self.df[j].build(self.cx, omega)?;
            self.sm.set_e(j, &e_l, &e_r, scl);
            tap.block(j + 1, &e_l, &e_r, scl);
        }
        self.factored = false;
        Ok(())
    }

    /// `factor()` (`bvp_m.fypp:177-191`).
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn factor(&mut self) -> Result<(), GyreError> {
        self.sm.factor()?;
        self.factored = true;
        Ok(())
    }

    /// `det()` (`bvp_m.fypp:195-210`).
    ///
    /// # Errors
    ///
    /// Unfactored matrix (`ASSERT`), LAPACK errors.
    pub fn det(&self) -> Result<ExtR, GyreError> {
        if !self.factored {
            return Err(GyreError::Assert("matrix has not been factorized"));
        }
        self.sm.det()
    }

    /// `soln_vec_hom()` (`bvp_m.fypp:214-233`): `y(n_e, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_hom(&self) -> Result<Vec<f64>, GyreError> {
        self.sm.soln_vec_hom()
    }

    /// Inner conditions `n_i`.
    #[must_use]
    pub fn n_i(&self) -> usize {
        RadBound::N_I
    }

    /// Outer conditions `n_o`.
    #[must_use]
    pub fn n_o(&self) -> usize {
        RadBound::N_O
    }

    /// `soln_vec_inhom(z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:237-261`):
    /// `y(n_e, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_inhom(
        &self,
        z_i: &[f64],
        z_o: &[f64],
    ) -> Result<Vec<f64>, GyreError> {
        self.sm.soln_vec_inhom(z_i, z_o)
    }

    /// `resd_vec_hom(y)` (`gyre/gyre/src/bvp/bvp_m.fypp:265-291`).
    #[must_use]
    pub fn resd_vec_hom(&self, y: &[f64]) -> Vec<f64> {
        self.sm.resd_vec_hom(y)
    }

    /// `resd_vec_inhom(y, z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:295-326`).
    #[must_use]
    pub fn resd_vec_inhom(
        &self,
        y: &[f64],
        z_i: &[f64],
        z_o: &[f64],
    ) -> Vec<f64> {
        self.sm.resd_vec_inhom(y, z_i, z_o)
    }
}
