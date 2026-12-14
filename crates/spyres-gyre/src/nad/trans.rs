// SPDX-License-Identifier: GPL-3.0-only
//! Nonadiabatic variable transforms (`nad_trans_m`).

use crate::context::{Context, StateC};
use crate::fcomplex::Cplx;
use crate::grid::Point;
use crate::matmul::{matmul_cc, matvec_c};
use crate::model::idx;
use crate::par::{ModePar, OscPar};
use crate::GyreError;

use super::{c, ix, state_c, N_E};

/// Variable sets of `nad_trans_t` (`SET`, `DZIEM_SET`, `JCD_SET`,
/// `LAGP_SET`; `nad_trans_m.fypp:44-49`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NadTransSet {
    /// `SET` (GYRE's canonical variables).
    Gyre,
    /// `DZIEM_SET`.
    Dziem,
    /// `JCD_SET`.
    Jcd,
    /// `LAGP_SET`.
    Lagp,
}

/// Builds a column-major `6 x 6` complex matrix from its nonzero entries
/// `(i, j, value)` (1-based); every other element is the `0._RD`
/// upstream assigns explicitly.
fn m6(entries: &[(usize, usize, Cplx)]) -> [Cplx; 36] {
    let mut a = [c(0.0); 36];
    for &(i, j, v) in entries {
        a[ix(i, j)] = v;
    }
    a
}

/// `nad_trans_t` (`nad/nad_trans_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadTrans {
    pt: Vec<Point>,
    /// `[V_2, dV_2, U, dU, c_1, dc_1]` per stencil point.
    coeff: Vec<[f64; 6]>,
    l: i32,
    set: NadTransSet,
}

impl NadTrans {
    /// `nad_trans_t(cx, md_p, os_p)` (`nad_trans_m.fypp:102-135`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for unrecognized `variables_set`.
    pub fn new(md_p: &ModePar, os_p: &OscPar) -> Result<Self, GyreError> {
        let set = match os_p.variables_set.as_str() {
            "GYRE" => NadTransSet::Gyre,
            "DZIEM" => NadTransSet::Dziem,
            "JCD" => NadTransSet::Jcd,
            "LAGP" => NadTransSet::Lagp,
            _ => return Err(GyreError::Abort("invalid variables_set")),
        };
        Ok(Self {
            pt: Vec::new(),
            coeff: Vec::new(),
            l: md_p.l,
            set,
        })
    }

    /// `stencil(pt)` (`nad_trans_m.fypp:139-182`).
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

    /// `omega_c` and `lambda` at stencil point `i` (head of `G_jcd_`,
    /// `H_jcd_`, `dH_jcd_`).
    fn jcd_scales_st(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<(Cplx, Cplx), GyreError> {
        let omega_rot = cx.omega_rot(self.pt[i])?;
        let omega_c = cx.omega_c_c(omega_rot, st.omega);
        let lambda = cx.lambda_c_st(omega_rot, st)?;
        Ok((omega_c, lambda))
    }

    /// `G_(i, st)` (`nad_trans_m.fypp:337-362`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for `SET`; context errors.
    pub fn g(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: Cplx,
    ) -> Result<[Cplx; 36], GyreError> {
        self.g_st(cx, i, &state_c(omega))
    }

    /// [`Self::g`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// As [`Self::g`].
    pub fn g_st(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        match self.set {
            NadTransSet::Dziem => Ok(Self::g_dziem()),
            NadTransSet::Jcd => self.g_jcd(cx, i, st),
            NadTransSet::Lagp => Ok(self.g_lagp(i)),
            NadTransSet::Gyre => Err(GyreError::Abort("invalid set")),
        }
    }

    /// `G_dziem_` (`nad_trans_m.fypp:366-424`).
    fn g_dziem() -> [Cplx; 36] {
        m6(&[
            (1, 1, c(1.0)),
            (2, 2, c(1.0)),
            (2, 3, c(1.0)),
            (3, 3, c(1.0)),
            (4, 4, c(1.0)),
            (5, 5, c(1.0)),
            (6, 6, c(1.0)),
        ])
    }

    /// `G_jcd_` (`nad_trans_m.fypp:428-551`).
    fn g_jcd(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        let [_, _, u, _, c_1, _] = self.coeff[i];
        let (omega_c, lambda) = self.jcd_scales_st(cx, i, st)?;
        // c_1*omega_c**2
        let c1oc2 = Cplx::real_mul(c_1, omega_c.powi2());
        let g22 = if self.l != 0 {
            lambda / c1oc2
        } else {
            Cplx::real_div(1.0, c1oc2)
        };
        Ok(m6(&[
            (1, 1, c(1.0)),
            (2, 2, g22),
            (2, 3, g22),
            (3, 3, c(-1.0)),
            (4, 3, c(-(1.0 - u))),
            (4, 4, c(-1.0)),
            (5, 5, c(1.0)),
            (6, 6, c(1.0)),
        ]))
    }

    /// `G_lagp_` (`nad_trans_m.fypp:555-618`).
    fn g_lagp(&self, i: usize) -> [Cplx; 36] {
        let v_2 = self.coeff[i][0];
        m6(&[
            (1, 1, c(1.0)),
            (2, 1, c(-v_2)),
            (2, 2, c(v_2)),
            (3, 3, c(1.0)),
            (4, 4, c(1.0)),
            (5, 5, c(1.0)),
            (6, 6, c(1.0)),
        ])
    }

    /// `H_(i, st)` (`nad_trans_m.fypp:622-647`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// [`GyreError::Abort`] for `SET`; context errors.
    pub fn h(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: Cplx,
    ) -> Result<[Cplx; 36], GyreError> {
        self.h_st(cx, i, &state_c(omega))
    }

    /// [`Self::h`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// As [`Self::h`].
    pub fn h_st(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        match self.set {
            NadTransSet::Dziem => Ok(Self::h_dziem()),
            NadTransSet::Jcd => self.h_jcd(cx, i, st),
            NadTransSet::Lagp => Ok(self.h_lagp(i)),
            NadTransSet::Gyre => Err(GyreError::Abort("invalid set")),
        }
    }

    /// `H_dziem_` (`nad_trans_m.fypp:651-709`).
    fn h_dziem() -> [Cplx; 36] {
        m6(&[
            (1, 1, c(1.0)),
            (2, 2, c(1.0)),
            (2, 3, c(-1.0)),
            (3, 3, c(1.0)),
            (4, 4, c(1.0)),
            (5, 5, c(1.0)),
            (6, 6, c(1.0)),
        ])
    }

    /// `H_jcd_` (`nad_trans_m.fypp:713-836`).
    fn h_jcd(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        let [_, _, u, _, c_1, _] = self.coeff[i];
        let (omega_c, lambda) = self.jcd_scales_st(cx, i, st)?;
        // c_1*omega_c**2
        let c1oc2 = Cplx::real_mul(c_1, omega_c.powi2());
        let h22 = if self.l != 0 { c1oc2 / lambda } else { c1oc2 };
        Ok(m6(&[
            (1, 1, c(1.0)),
            (2, 2, h22),
            (2, 3, c(1.0)),
            (3, 3, c(-1.0)),
            (4, 3, c(1.0 - u)),
            (4, 4, c(-1.0)),
            (5, 5, c(1.0)),
            (6, 6, c(1.0)),
        ]))
    }

    /// `H_lagp_` (`nad_trans_m.fypp:840-903`).
    fn h_lagp(&self, i: usize) -> [Cplx; 36] {
        let v_2 = self.coeff[i][0];
        m6(&[
            (1, 1, c(1.0)),
            (2, 1, c(1.0)),
            (2, 2, c(1.0 / v_2)),
            (3, 3, c(1.0)),
            (4, 4, c(1.0)),
            (5, 5, c(1.0)),
            (6, 6, c(1.0)),
        ])
    }

    /// `dH_(i, st)` (`nad_trans_m.fypp:907-931`); `i` is 0-based.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn dh(
        &self,
        cx: &Context<'_>,
        i: usize,
        omega: Cplx,
    ) -> Result<[Cplx; 36], GyreError> {
        self.dh_st(cx, i, &state_c(omega))
    }

    /// [`Self::dh`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// As [`Self::dh`].
    pub fn dh_st(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        match self.set {
            NadTransSet::Gyre | NadTransSet::Dziem => Ok([c(0.0); 36]),
            NadTransSet::Jcd => self.dh_jcd(cx, i, st),
            NadTransSet::Lagp => Ok(self.dh_lagp(i)),
        }
    }

    /// `dH_jcd_` (`nad_trans_m.fypp:935-1063`).
    fn dh_jcd(
        &self,
        cx: &Context<'_>,
        i: usize,
        st: &StateC,
    ) -> Result<[Cplx; 36], GyreError> {
        let [_, _, u, du, c_1, dc_1] = self.coeff[i];
        let (omega_c, lambda) = self.jcd_scales_st(cx, i, st)?;
        // c_1*dc_1*omega_c**2: (c_1*dc_1) real, then real*complex
        let t = Cplx::real_mul(c_1 * dc_1, omega_c.powi2());
        let d22 = if self.l != 0 { t / lambda } else { t };
        Ok(m6(&[(2, 2, d22), (4, 3, c(-u * du))]))
    }

    /// `dH_lagp_` (`nad_trans_m.fypp:1067-1100`).
    fn dh_lagp(&self, i: usize) -> [Cplx; 36] {
        let v_2 = self.coeff[i][0];
        let dv_2 = self.coeff[i][1];
        m6(&[(2, 2, c(-dv_2 / v_2))])
    }

    /// `trans_eqns(xA, i, st, from)` (`nad_trans_m.fypp:186-233`);
    /// `from = .TRUE.` gives `xA = MATMUL(G, MATMUL(xA, H) - dH)`.
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors; [`GyreError::Abort`] for
    /// `from = .FALSE.`.
    pub fn trans_eqns_dir(
        &self,
        cx: &Context<'_>,
        xa: &[Cplx; 36],
        i: usize,
        omega: Cplx,
        from: bool,
    ) -> Result<[Cplx; 36], GyreError> {
        self.trans_eqns_dir_st(cx, xa, i, &state_c(omega), from)
    }

    /// [`Self::trans_eqns_dir`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// As [`Self::trans_eqns_dir`].
    pub fn trans_eqns_dir_st(
        &self,
        cx: &Context<'_>,
        xa: &[Cplx; 36],
        i: usize,
        st: &StateC,
        from: bool,
    ) -> Result<[Cplx; 36], GyreError> {
        if !from {
            return Err(GyreError::Abort("not currently supported"));
        }
        if self.set == NadTransSet::Gyre {
            return Ok(*xa);
        }
        let g = self.g_st(cx, i, st)?;
        let h = self.h_st(cx, i, st)?;
        let dh = self.dh_st(cx, i, st)?;
        let xah = matmul_cc(xa, &h, N_E, N_E, N_E)?;
        let mut t = [c(0.0); 36];
        for k in 0..36 {
            t[k] = xah[k] - dh[k];
        }
        let r = matmul_cc(&g, &t, N_E, N_E, N_E)?;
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
        xa: &[Cplx; 36],
        i: usize,
        omega: Cplx,
    ) -> Result<[Cplx; 36], GyreError> {
        self.trans_eqns_dir(cx, xa, i, omega, true)
    }

    /// `trans_cond(C, i, st, from)` (`nad_trans_m.fypp:237-283`) for a
    /// `rows x 6` column-major `C`: `C = MATMUL(C, H)` (`from`) or
    /// `C = MATMUL(C, G)`.
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors.
    pub fn trans_cond(
        &self,
        cx: &Context<'_>,
        cm: &[Cplx],
        rows: usize,
        i: usize,
        omega: Cplx,
        from: bool,
    ) -> Result<Vec<Cplx>, GyreError> {
        self.trans_cond_st(cx, cm, rows, i, &state_c(omega), from)
    }

    /// [`Self::trans_cond`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// As [`Self::trans_cond`].
    pub fn trans_cond_st(
        &self,
        cx: &Context<'_>,
        cm: &[Cplx],
        rows: usize,
        i: usize,
        st: &StateC,
        from: bool,
    ) -> Result<Vec<Cplx>, GyreError> {
        if self.set == NadTransSet::Gyre {
            return Ok(cm.to_vec());
        }
        let m = if from {
            self.h_st(cx, i, st)?
        } else {
            self.g_st(cx, i, st)?
        };
        Ok(matmul_cc(cm, &m, rows, N_E, N_E)?)
    }

    /// `trans_vars(y, i, st, from)` (`nad_trans_m.fypp:287-333`):
    /// `y = MATMUL(G, y)` (`from`) or `y = MATMUL(H, y)`.
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors.
    pub fn trans_vars(
        &self,
        cx: &Context<'_>,
        y: [Cplx; 6],
        i: usize,
        omega: Cplx,
        from: bool,
    ) -> Result<[Cplx; 6], GyreError> {
        self.trans_vars_st(cx, y, i, &state_c(omega), from)
    }

    /// [`Self::trans_vars`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// As [`Self::trans_vars`].
    pub fn trans_vars_st(
        &self,
        cx: &Context<'_>,
        y: [Cplx; 6],
        i: usize,
        st: &StateC,
        from: bool,
    ) -> Result<[Cplx; 6], GyreError> {
        if self.set == NadTransSet::Gyre {
            return Ok(y);
        }
        let m = if from {
            self.g_st(cx, i, st)?
        } else {
            self.h_st(cx, i, st)?
        };
        let r = matvec_c(&m, &y, N_E, N_E);
        Ok(std::array::from_fn(|k| r[k]))
    }
}
