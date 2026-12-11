// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's non-radial adiabatic problem (`ad/*_m.fypp`): variable transforms
//! (`ad_trans_m`), oscillation equations (`ad_eqns_m`), boundary conditions
//! (`ad_bound_m`), match conditions (`ad_match_m`), difference equations
//! (`ad_diff_m`), and the BVP (`ad_bvp_m`).
//!
//! All `4 x 4` matrices are column-major (`a[(i-1) + 4*(j-1)]`).

use crate::atmos::{eval_atmos_coeffs_isothrm, eval_atmos_coeffs_unno};
use crate::context::{Context, StateC};
use crate::diff::{diff_scheme, Diff, Eqns};
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::grid::{Grid, Point};
use crate::matmul::{matmul_rr, matvec_r};
use crate::mode::Wave;
use crate::model::idx;
use crate::par::{ModePar, NumPar, OscPar};
use crate::qad_eval::QadEval;
use crate::rad::{atmos_chi_r, GyreTap};
use crate::sysmtx_factory::{sysmtx, Sysmtx};
use crate::GyreError;

const N_E: usize = 4;

fn sq(x: f64) -> f64 {
    x * x
}

fn ix(i: usize, j: usize) -> usize {
    (i - 1) + N_E * (j - 1)
}

/// Variable sets of `ad_trans_t` (`SET`, `DZIEM_SET`, `JCD_SET`, `MIX_SET`,
/// `LAGP_SET`; `ad_trans_m.fypp:46-52`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdTransSet {
    /// `SET` (GYRE's canonical variables).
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

/// Builds a column-major `4 x 4` matrix from its rows, mirroring upstream's
/// element-by-element `G(i,j) = ...` assignments.
fn m4(r: [[f64; 4]; 4]) -> [f64; 16] {
    let mut a = [0.0_f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            a[ix(i + 1, j + 1)] = r[i][j];
        }
    }
    a
}

/// `ad_trans_t` (`ad/ad_trans_m.fypp`).
#[derive(Debug, Clone)]
pub struct AdTrans {
    pt: Vec<Point>,
    /// `[V_2, dV_2, U, dU, c_1, dc_1]` per stencil point.
    coeff: Vec<[f64; 6]>,
    l: i32,
    set: AdTransSet,
}

impl AdTrans {
    /// `ad_trans_t(cx, md_p, os_p)` (`ad_trans_m.fypp:105-139`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for unrecognized `variables_set`.
    pub fn new(md_p: &ModePar, os_p: &OscPar) -> Result<Self, GyreError> {
        // ad_trans_m.fypp:116-129
        let set = match os_p.variables_set.as_str() {
            "GYRE" => AdTransSet::Gyre,
            "DZIEM" => AdTransSet::Dziem,
            "JCD" => AdTransSet::Jcd,
            "MIX" => AdTransSet::Mix,
            "LAGP" => AdTransSet::Lagp,
            _ => return Err(GyreError::Abort("invalid variables_set")),
        };
        Ok(Self {
            pt: Vec::new(),
            coeff: Vec::new(),
            l: md_p.l,
            set,
        })
    }

    /// `stencil(pt)` (`ad_trans_m.fypp:143-186`).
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
            let (v_2, dv_2, du) = if ml.is_vacuum(p)? {
                (f64::MAX, f64::MAX, -f64::MAX)
            } else {
                (
                    ml.coeff(idx::V_2, p)?,
                    ml.dcoeff(idx::V_2, p)?,
                    ml.dcoeff(idx::U, p)?,
                )
            };
            let u = ml.coeff(idx::U, p)?;
            let c_1 = ml.coeff(idx::C_1, p)?;
            let dc_1 = ml.dcoeff(idx::C_1, p)?;
            self.coeff.push([v_2, dv_2, u, du, c_1, dc_1]);
        }
        self.pt = pt.to_vec();
        Ok(())
    }

    /// `omega_c**2` and `lambda` at stencil point `i` (shared head of
    /// `G_jcd_`, `H_jcd_`, `dH_jcd_`).
    fn jcd_scales(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<(f64, f64), GyreError> {
        let omega_rot = cx.omega_rot(self.pt[i])?;
        let omega_c = cx.omega_c_r(omega_rot, omega);
        let lambda = cx.lambda_r(omega_rot, omega)?;
        Ok((sq(omega_c), lambda))
    }

    /// `G_(i, st)` (`ad_trans_m.fypp:341-368`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for `SET`; context rotation errors.
    pub fn g(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        match self.set {
            AdTransSet::Dziem => Ok(Self::g_dziem()),
            AdTransSet::Jcd => self.g_jcd(cx, i, omega),
            AdTransSet::Mix => Ok(self.g_mix(i)),
            AdTransSet::Lagp => Ok(self.g_lagp(i)),
            AdTransSet::Gyre => Err(GyreError::Abort("invalid set")),
        }
    }

    /// `G_dziem_` (`ad_trans_m.fypp:372-408`).
    fn g_dziem() -> [f64; 16] {
        m4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// `G_jcd_(i, st)` (`ad_trans_m.fypp:412-491`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// Context rotation errors.
    pub fn g_jcd(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        let [_, _, u, _, c_1, _] = self.coeff[i];
        let (w2, lambda) = self.jcd_scales(cx, i, omega)?;
        if self.l != 0 {
            Ok(m4([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, lambda / (c_1 * w2), lambda / (c_1 * w2), 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, -(1.0 - u), -1.0],
            ]))
        } else {
            Ok(m4([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0 / (c_1 * w2), 1.0 / (c_1 * w2), 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, -(1.0 - u), -1.0],
            ]))
        }
    }

    /// `G_mix_` (`ad_trans_m.fypp:495-536`).
    fn g_mix(&self, i: usize) -> [f64; 16] {
        let u = self.coeff[i][2];
        m4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, -(1.0 - u), -1.0],
        ])
    }

    /// `G_lagp_` (`ad_trans_m.fypp:540-581`).
    fn g_lagp(&self, i: usize) -> [f64; 16] {
        let v_2 = self.coeff[i][0];
        m4([
            [1.0, 0.0, 0.0, 0.0],
            [-v_2, v_2, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// `H_(i, st)` (`ad_trans_m.fypp:585-612`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for `SET`; context rotation errors.
    pub fn h(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        match self.set {
            AdTransSet::Dziem => Ok(Self::h_dziem()),
            AdTransSet::Jcd => self.h_jcd(cx, i, omega),
            AdTransSet::Mix => Ok(self.h_mix(i)),
            AdTransSet::Lagp => Ok(self.h_lagp(i)),
            AdTransSet::Gyre => Err(GyreError::Abort("invalid set")),
        }
    }

    /// `H_dziem_` (`ad_trans_m.fypp:616-652`).
    fn h_dziem() -> [f64; 16] {
        m4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// `H_jcd_(i, st)` (`ad_trans_m.fypp:656-735`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// Context rotation errors.
    pub fn h_jcd(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        let [_, _, u, _, c_1, _] = self.coeff[i];
        let (w2, lambda) = self.jcd_scales(cx, i, omega)?;
        // ad_trans_m.fypp:672: `this%l /= 0._RD`
        if f64::from(self.l) != 0.0 {
            Ok(m4([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c_1 * w2 / lambda, 1.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0 - u, -1.0],
            ]))
        } else {
            Ok(m4([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c_1 * w2, 1.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0 - u, -1.0],
            ]))
        }
    }

    /// `H_mix_` (`ad_trans_m.fypp:739-780`).
    fn h_mix(&self, i: usize) -> [f64; 16] {
        let u = self.coeff[i][2];
        m4([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0 - u, -1.0],
        ])
    }

    /// `H_lagp_` (`ad_trans_m.fypp:784-825`).
    fn h_lagp(&self, i: usize) -> [f64; 16] {
        let v_2 = self.coeff[i][0];
        m4([
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0 / v_2, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// `dH_(i, st)` (`ad_trans_m.fypp:829-857`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// Context rotation errors.
    pub fn dh(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        match self.set {
            AdTransSet::Gyre | AdTransSet::Dziem => Ok([0.0; 16]),
            AdTransSet::Jcd => self.dh_jcd(cx, i, omega),
            AdTransSet::Mix => Ok(self.dh_mix(i)),
            AdTransSet::Lagp => Ok(self.dh_lagp(i)),
        }
    }

    /// `dH_jcd_(i, st)` (`ad_trans_m.fypp:861-943`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// Context rotation errors.
    pub fn dh_jcd(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        let [_, _, u, du, c_1, dc_1] = self.coeff[i];
        let (w2, lambda) = self.jcd_scales(cx, i, omega)?;
        // nb: the derivatives of omega_c and lambda are neglected upstream.
        if f64::from(self.l) != 0.0 {
            Ok(m4([
                [0.0, 0.0, 0.0, 0.0],
                [0.0, c_1 * dc_1 * w2 / lambda, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -u * du, 0.0],
            ]))
        } else {
            Ok(m4([
                [0.0, 0.0, 0.0, 0.0],
                [0.0, c_1 * dc_1 * w2, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -u * du, 0.0],
            ]))
        }
    }

    /// `dH_mix_` (`ad_trans_m.fypp:947-991`).
    fn dh_mix(&self, i: usize) -> [f64; 16] {
        let u = self.coeff[i][2];
        let du = self.coeff[i][3];
        m4([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -u * du, 0.0],
        ])
    }

    /// `dH_lagp_` (`ad_trans_m.fypp:995-1037`).
    fn dh_lagp(&self, i: usize) -> [f64; 16] {
        let v_2 = self.coeff[i][0];
        let dv_2 = self.coeff[i][1];
        m4([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, -dv_2 / v_2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
    }

    /// `trans_eqns(xA, i, st, from)` (`ad_trans_m.fypp:190-237`);
    /// `from = .TRUE.` gives `xA = MATMUL(G, MATMUL(xA, H) - dH)`.
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors; [`GyreError::Abort`] for
    /// `from = .FALSE.`.
    pub fn trans_eqns_dir(
        &self,
        cx: &Context<'_>,
        xa: &[f64; 16],
        i: usize,
        omega: f64,
        from: bool,
    ) -> Result<[f64; 16], GyreError> {
        if !from {
            return Err(GyreError::Abort("not currently supported"));
        }
        if self.set == AdTransSet::Gyre {
            return Ok(*xa);
        }
        let g = self.g(cx, i, omega)?;
        let h = self.h(cx, i, omega)?;
        let dh = self.dh(cx, i, omega)?;
        let xah = matmul_rr(xa, &h, 4, 4, 4)?;
        let mut t = [0.0_f64; 16];
        for k in 0..16 {
            t[k] = xah[k] - dh[k];
        }
        let r = matmul_rr(&g, &t, 4, 4, 4)?;
        Ok(std::array::from_fn(|k| r[k]))
    }

    /// [`Self::trans_eqns_dir`] with `from` absent (`.TRUE.`).
    ///
    /// # Errors
    ///
    /// As [`Self::trans_eqns_dir`].
    pub fn trans_eqns(
        &self,
        cx: &Context<'_>,
        xa: &[f64; 16],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        self.trans_eqns_dir(cx, xa, i, omega, true)
    }

    /// `trans_cond(C, i, st, from)` (`ad_trans_m.fypp:241-287`) for a
    /// `rows x 4` column-major `C`: `C = MATMUL(C, H)` (`from`) or
    /// `C = MATMUL(C, G)`.
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors.
    pub fn trans_cond(
        &self,
        cx: &Context<'_>,
        c: &[f64],
        rows: usize,
        i: usize,
        omega: f64,
        from: bool,
    ) -> Result<Vec<f64>, GyreError> {
        if self.set == AdTransSet::Gyre {
            return Ok(c.to_vec());
        }
        let m = if from {
            self.h(cx, i, omega)?
        } else {
            self.g(cx, i, omega)?
        };
        Ok(matmul_rr(c, &m, rows, 4, 4)?)
    }

    /// `trans_cond` with `from = .TRUE.` for a `2 x 4` `C` (`ad_bound`).
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors.
    pub fn trans_cond_2x4(
        &self,
        cx: &Context<'_>,
        c: &[f64; 8],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 8], GyreError> {
        let r = self.trans_cond(cx, c, 2, i, omega, true)?;
        Ok(std::array::from_fn(|k| r[k]))
    }

    /// `trans_cond` with `from = .TRUE.` for a `4 x 4` `C` (`ad_match`).
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors.
    pub fn trans_cond_4x4(
        &self,
        cx: &Context<'_>,
        c: &[f64; 16],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 16], GyreError> {
        let r = self.trans_cond(cx, c, 4, i, omega, true)?;
        Ok(std::array::from_fn(|k| r[k]))
    }

    /// `trans_vars(y, i, st, from)` (`ad_trans_m.fypp:291-337`):
    /// `y = MATMUL(G, y)` (`from`) or `y = MATMUL(H, y)`.
    ///
    /// # Errors
    ///
    /// Context rotation errors.
    pub fn trans_vars(
        &self,
        cx: &Context<'_>,
        y: [f64; 4],
        i: usize,
        omega: f64,
        from: bool,
    ) -> Result<[f64; 4], GyreError> {
        if self.set == AdTransSet::Gyre {
            return Ok(y);
        }
        let m = if from {
            self.g(cx, i, omega)?
        } else {
            self.h(cx, i, omega)?
        };
        let r = matvec_r(&m, &y, 4, 4);
        Ok([r[0], r[1], r[2], r[3]])
    }

    /// `trans_vars` with `from = .FALSE.`.
    ///
    /// # Errors
    ///
    /// As [`Self::trans_vars`].
    pub fn trans_vars_to(
        &self,
        cx: &Context<'_>,
        y: [f64; 4],
        i: usize,
        omega: f64,
    ) -> Result<[f64; 4], GyreError> {
        self.trans_vars(cx, y, i, omega, false)
    }
}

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
    fn stencil(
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

fn bx(i: usize, j: usize) -> usize {
    (i - 1) + 2 * (j - 1)
}

/// `ad_match_t` (`ad/ad_match_m.fypp`).
#[derive(Debug, Clone)]
pub struct AdMatch {
    tr: AdTrans,
    u_l: f64,
    u_r: f64,
}

impl AdMatch {
    /// `ad_match_t(cx, pt_a, pt_b, md_p, os_p)` (`ad_match_m.fypp:80-136`).
    ///
    /// # Errors
    ///
    /// Model or transform errors.
    pub fn new(
        cx: &Context<'_>,
        pt_a: Point,
        pt_b: Point,
        md_p: &ModePar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let ml = cx.ml;
        ml.check(&[idx::U])?;
        let u_l = ml.coeff(idx::U, pt_a)?;
        let u_r = ml.coeff(idx::U, pt_b)?;
        let mut tr = AdTrans::new(md_p, os_p)?;
        tr.stencil(cx, &[pt_a, pt_b])?;
        Ok(Self { tr, u_l, u_r })
    }

    /// `build(st, E_l, E_r, scl)` (`ad_match_m.fypp:140-220`).
    ///
    /// # Errors
    ///
    /// Context rotation or transform errors.
    pub fn build(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<([f64; 16], [f64; 16], ExtR), GyreError> {
        let mut e_l = [0.0_f64; 16];
        let mut e_r = [0.0_f64; 16];
        e_l[ix(1, 1)] = -1.0;
        e_l[ix(2, 1)] = self.u_l;
        e_l[ix(2, 2)] = -self.u_l;
        e_l[ix(3, 3)] = -1.0;
        e_l[ix(4, 1)] = -self.u_l;
        e_l[ix(4, 4)] = -1.0;

        e_r[ix(1, 1)] = 1.0;
        e_r[ix(2, 1)] = -self.u_r;
        e_r[ix(2, 2)] = self.u_r;
        e_r[ix(3, 3)] = 1.0;
        e_r[ix(4, 1)] = self.u_r;
        e_r[ix(4, 4)] = 1.0;
        let e_l = self.tr.trans_cond_4x4(cx, &e_l, 0, omega)?;
        let e_r = self.tr.trans_cond_4x4(cx, &e_r, 1, omega)?;
        Ok((e_l, e_r, ExtR::from_real(1.0)))
    }
}

#[derive(Debug, Clone)]
enum AdDiffKind {
    Diff(Diff<AdEqns>),
    Match(AdMatch),
}

/// `ad_diff_t` (`ad/ad_diff_m.fypp`): the difference scheme of
/// `diff_factory_m.fypp` on a regular subinterval and `ad_match_t` at a
/// segment boundary.
#[derive(Debug, Clone)]
pub struct AdDiff {
    kind: AdDiffKind,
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

impl AdDiff {
    /// `ad_diff_t(cx, pt_a, pt_b, md_p, nm_p, os_p)` (`ad_diff_m.fypp:69-95`).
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
            // Segment boundary; use match conditions
            return Ok(Self {
                kind: AdDiffKind::Match(AdMatch::new(
                    cx, pt_a, pt_b, md_p, os_p,
                )?),
            });
        }
        // Regular subinterval; use difference equations
        let eq = AdEqns::new(cx, md_p, os_p)?;
        let scheme = diff_scheme(&nm_p.diff_scheme)?;
        Ok(Self {
            kind: AdDiffKind::Diff(Diff::new::<f64>(
                eq, cx, pt_a, pt_b, scheme, None,
            )?),
        })
    }

    /// `build(st, E_l, E_r, scl)` (`ad_diff_m.fypp:99-125`).
    ///
    /// # Errors
    ///
    /// Context, LAPACK, and eigendecomposition errors.
    pub fn build(
        &self,
        cx: &Context<'_>,
        omega: f64,
    ) -> Result<([f64; 16], [f64; 16], ExtR), GyreError> {
        let (e_l, e_r, scl) = match &self.kind {
            AdDiffKind::Match(mt) => return mt.build(cx, omega),
            AdDiffKind::Diff(df) => df.build::<f64>(cx, omega)?,
        };
        Ok((
            std::array::from_fn(|k| e_l[k]),
            std::array::from_fn(|k| e_r[k]),
            scl,
        ))
    }
}

/// `ad_bvp_t` (`ad/ad_bvp_m.fypp:84-139`) over `bvp_rt` (`bvp_m.fypp`).
#[derive(Debug, Clone)]
pub struct AdBvp<'a> {
    /// The context.
    pub cx: &'a Context<'a>,
    /// The grid.
    pub gr: Grid,
    bd: AdBound,
    df: Vec<AdDiff>,
    /// Variable transform on the full grid.
    pub tr: AdTrans,
    /// The system matrix.
    pub sm: Sysmtx<f64>,
    factored: bool,
    /// The quasi-adiabatic evaluator `qe`, set when `quasiad_eigfuncs`.
    pub qe: Option<QadEval>,
    /// `md_p`.
    pub md_p: ModePar,
    /// `nm_p`.
    pub nm_p: NumPar,
    /// `os_p`.
    pub os_p: OscPar,
}

impl<'a> AdBvp<'a> {
    /// `ad_bvp_t(cx, gr, md_p, nm_p, os_p)`.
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
        let bd = AdBound::new(cx, md_p, os_p)?;
        let mut df = Vec::with_capacity(gr.n() - 1);
        for j in 0..gr.n() - 1 {
            df.push(AdDiff::new(cx, gr.pt[j], gr.pt[j + 1], md_p, nm_p, os_p)?);
        }
        // `sysmtx_r_(...)` (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp:59-81`)
        let sm = sysmtx(
            gr.n() - 1,
            N_E,
            AdBound::N_I,
            AdBound::N_O,
            &nm_p.matrix_type,
        )?;
        let mut tr = AdTrans::new(md_p, os_p)?;
        tr.stencil(cx, &gr.pt)?;
        // `gyre/gyre/src/ad/ad_bvp_m.fypp:125-129`
        let qe = if os_p.quasiad_eigfuncs {
            let mut qad_os_p = os_p.clone();
            qad_os_p.variables_set = "GYRE".into();
            Some(QadEval::new(cx, gr, md_p, &qad_os_p)?)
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
    /// Component build errors.
    pub fn build(
        &mut self,
        omega: f64,
        mode_build: bool,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        let (b_i, scl_i) = self.bd.build_i(self.cx, omega)?;
        self.sm.set_b_i(&b_i, &scl_i);
        let (b_o, scl_o) = self.bd.build_o(self.cx, omega)?;
        self.sm.set_b_o(&b_o, &scl_o);
        tap.build_ad(self.n(), mode_build, omega, &b_i, &b_o);
        for j in 0..self.n() - 1 {
            let (e_l, e_r, scl) = self.df[j].build(self.cx, omega)?;
            self.sm.set_e(j, &e_l, &e_r, scl);
            tap.block_ad(j + 1, &e_l, &e_r, scl);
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

    /// `soln_vec_hom()` (`bvp_m.fypp:214-233`): `y(4, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_hom(&self) -> Result<Vec<f64>, GyreError> {
        self.sm.soln_vec_hom()
    }

    /// `soln_vec_inhom(z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:237-261`):
    /// `y(4, n)` column-major. `ASSERT_DEBUG(factored)` is compiled out.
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

/// `wave_t(bp, st, id)` for the adiabatic BVP (`wave_t_hom_`,
/// `gyre/gyre/src/ad/ad_bvp_m.fypp:143-175`).
///
/// # Errors
///
/// BVP and wave construction errors.
pub fn ad_wave_hom<'a>(
    bp: &mut AdBvp<'a>,
    omega: f64,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_hom()?;
    ad_wave_canonical(bp, omega, &y, id)
}

/// `wave_t(bp, st, z_i, z_o, id)` for the adiabatic BVP (`wave_t_inhom_`,
/// `gyre/gyre/src/ad/ad_bvp_m.fypp:179-216`).
///
/// # Errors
///
/// BVP and wave construction errors.
///
/// # Panics
///
/// When `z_i` or `z_o` has the wrong length (`CHECK_BOUNDS`).
pub fn ad_wave_inhom<'a>(
    bp: &mut AdBvp<'a>,
    omega: f64,
    z_i: &[f64],
    z_o: &[f64],
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    assert_eq!(z_i.len(), AdBound::N_I, "CHECK_BOUNDS(SIZE(z_i), n_i)");
    assert_eq!(z_o.len(), AdBound::N_O, "CHECK_BOUNDS(SIZE(z_o), n_o)");
    bp.build(omega, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_inhom(z_i, z_o)?;
    ad_wave_canonical(bp, omega, &y, id)
}

/// The shared tail of `wave_t_hom_`/`wave_t_inhom_`: conversion to
/// canonical form (`trans_vars(..., from=.FALSE.)`) and `wave_t_y_`.
fn ad_wave_canonical<'a>(
    bp: &AdBvp<'a>,
    omega: f64,
    y: &[f64],
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    let n = bp.n();
    let mut y_can = vec![0.0; 4 * n];
    for j in 0..n {
        let yj = bp.tr.trans_vars_to(
            bp.cx,
            [y[4 * j], y[4 * j + 1], y[4 * j + 2], y[4 * j + 3]],
            j,
            omega,
        )?;
        y_can[4 * j..4 * j + 4].copy_from_slice(&yj);
    }
    ad_wave_y(bp, omega, &y_can, id)
}

/// `wave_t_y_(bp, st, y, id)` (`gyre/gyre/src/ad/ad_bvp_m.fypp:220-260`).
///
/// # Errors
///
/// Quasi-adiabatic evaluation and wave construction errors.
///
/// # Panics
///
/// When `y` is not `4 n` long (`CHECK_BOUNDS`).
pub fn ad_wave_y<'a>(
    bp: &AdBvp<'a>,
    omega: f64,
    y: &[f64],
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    let n = bp.n();
    assert_eq!(y.len(), 4 * n, "CHECK_BOUNDS(SHAPE(y), (n_e, n))");
    // :235: st_c = state_ct(CMPLX(st%omega, KIND=RD), st%omega)
    let st_c = StateC {
        omega: Cplx::from_real(omega),
        omega_r: omega,
    };
    let y_c = if let Some(qe) = &bp.qe {
        // :241
        qe.y_qad(bp.cx, &st_c, y)?
    } else {
        // :245-246
        let mut y_c = vec![Cplx::from_real(0.0); 6 * n];
        for j in 0..n {
            for r in 0..4 {
                y_c[6 * j + r] = Cplx::from_real(y[4 * j + r]);
            }
        }
        y_c
    };
    let discrim = ExtC::from_extr(bp.det()?);
    Wave::new(
        st_c.omega, y_c, discrim, bp.cx, &bp.gr, &bp.md_p, &bp.nm_p, &bp.os_p,
        id,
    )
}
