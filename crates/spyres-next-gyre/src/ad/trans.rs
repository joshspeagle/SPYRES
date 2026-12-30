// SPDX-License-Identifier: GPL-3.0-only
//! Adiabatic variable transforms (`ad_trans_m`).

use crate::context::Context;
use crate::grid::Point;
use crate::matmul::{matmul_rr, matvec_r};
use crate::model::idx;
use crate::par::{ModePar, OscPar};
use crate::GyreError;

use super::{ix, sq};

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
