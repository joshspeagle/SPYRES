// SPDX-License-Identifier: GPL-3.0-only
//! GYRE's nonadiabatic problem (`nad/*_m.fypp`): variable transforms
//! (`nad_trans_m`), oscillation equations (`nad_eqns_m`), boundary
//! conditions (`nad_bound_m`), difference equations (`nad_diff_m` over the
//! complex collocation of `diff/colloc_diff_m.fypp`), and the BVP
//! (`nad_bvp_m` over `bvp_ct`).
//!
//! Complex expressions follow the Fortran parse with gfortran's semantics:
//! a real operand of a complex operation is widened to `(r, +0)` and the
//! full complex operation is kept (`crate::fcomplex`, checked against the
//! `-fdump-tree-optimized` output of GYRE's own build of these modules).
//! All `6 x 6` matrices are column-major (`a[(i-1) + 6*(j-1)]`).

use crate::atmos::{
    atmos_chi_c, eval_atmos_coeffs_isothrm, eval_atmos_coeffs_unno,
};
use crate::context::{Context, StateC};
use crate::crmath::sqrt_c;
use crate::diff::{diff_scheme, Diff, DiffScheme, Eqns};
use crate::ext_complex::ExtC;
use crate::fcomplex::Cplx;
use crate::grid::{Grid, Point};
use crate::matmul::{matmul_cc, matvec_c};
use crate::mode::Wave;
use crate::model::idx;
use crate::par::{ModePar, NumPar, OscPar};
use crate::rad::GyreTap;
use crate::sysmtx_factory::{sysmtx, Sysmtx};
use crate::GyreError;

const N_E: usize = 6;

/// `(r, +0)`: a real operand widened to complex.
fn c(r: f64) -> Cplx {
    Cplx::from_real(r)
}

fn state_c(omega: Cplx) -> StateC {
    StateC {
        omega,
        omega_r: omega.re,
    }
}

fn ix(i: usize, j: usize) -> usize {
    (i - 1) + N_E * (j - 1)
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NadInnerBound {
    Regular,
    ZeroR,
    ZeroH,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NadOuterBound {
    Vacuum,
    Dziem,
    Isothrm,
    Unno,
    Jcd,
}

// `J_V` ... `J_UPS_T` (`nad_bound_m.fypp:57-64`), 0-based.
const J_V: usize = 0;
const J_AS: usize = 1;
const J_U: usize = 2;
const J_C_1: usize = 3;
const J_GAMMA_1: usize = 4;
const J_NABLA_AD: usize = 5;
const J_C_THN: usize = 6;
const J_LAST: usize = 8;

/// `nad_bound_t` (`nad/nad_bound_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadBound {
    tr: NadTrans,
    alpha_grv: f64,
    alpha_gbc: f64,
    alpha_rht: f64,
    alpha_omg: f64,
    inner: NadInnerBound,
    outer: NadOuterBound,
    branch_o: String,
    /// `coeff(1:2, J_V:J_UPS_T)`; entries the stencil leaves unset are 0.
    coeff: [[f64; J_LAST]; 2],
    pt: [Point; 2],
}

fn bx(i: usize, j: usize) -> usize {
    (i - 1) + 3 * (j - 1)
}

impl NadBound {
    /// `n_i`, `n_o`, `n_e`.
    pub const N_I: usize = 3;
    /// See [`Self::N_I`].
    pub const N_O: usize = 3;
    /// See [`Self::N_I`].
    pub const N_E: usize = 6;

    /// `nad_bound_t(cx, md_p, os_p)` (`nad_bound_m.fypp:116-208`) and
    /// `stencil_` (`:212-286`).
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
        let tr = NadTrans::new(md_p, os_p)?;
        let ml = cx.ml;
        let (pt_i, pt_o) = (cx.pt_i, cx.pt_o);
        let inner = match os_p.inner_bound.as_str() {
            "REGULAR" => {
                if pt_i.x != 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x /= 0",
                    ));
                }
                NadInnerBound::Regular
            }
            "ZERO_R" => {
                if pt_i.x == 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x == 0",
                    ));
                }
                NadInnerBound::ZeroR
            }
            "ZERO_H" => {
                if pt_i.x == 0.0 {
                    return Err(GyreError::Assert(
                        "boundary condition invalid for x == 0",
                    ));
                }
                NadInnerBound::ZeroH
            }
            _ => return Err(GyreError::Abort("invalid inner_bound")),
        };
        let outer = match os_p.outer_bound.as_str() {
            "VACUUM" => NadOuterBound::Vacuum,
            "DZIEM" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Dziem
                }
            }
            "ISOTHERMAL" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Isothrm
                }
            }
            "UNNO" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Unno
                }
            }
            "JCD" => {
                if ml.is_vacuum(pt_o)? {
                    NadOuterBound::Vacuum
                } else {
                    NadOuterBound::Jcd
                }
            }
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
            alpha_rht: os_p.alpha_rht,
            alpha_omg,
            inner,
            outer,
            branch_o: os_p.outer_bound_branch.clone(),
            coeff: [[0.0; J_LAST]; 2],
            pt: [pt_i, pt_o],
        };
        bd.stencil(cx, pt_i, pt_o)?;
        Ok(bd)
    }

    /// `stencil_(pt_i, pt_o)` (`nad_bound_m.fypp:212-286`).
    fn stencil(
        &mut self,
        cx: &Context<'_>,
        pt_i: Point,
        pt_o: Point,
    ) -> Result<(), GyreError> {
        let ml = cx.ml;
        ml.check(&[
            idx::V_2,
            idx::U,
            idx::C_1,
            idx::GAMMA_1,
            idx::NABLA_AD,
            idx::C_THN,
        ])?;
        self.coeff = [[0.0; J_LAST]; 2];
        match self.inner {
            NadInnerBound::Regular => {
                self.coeff[0][J_C_1] = ml.coeff(idx::C_1, pt_i)?;
            }
            NadInnerBound::ZeroR | NadInnerBound::ZeroH => {}
        }
        match self.outer {
            NadOuterBound::Vacuum => {
                self.coeff[1][J_V] =
                    ml.coeff(idx::V_2, pt_o)? * (pt_o.x * pt_o.x);
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
            NadOuterBound::Dziem => {
                self.coeff[1][J_V] =
                    ml.coeff(idx::V_2, pt_o)? * (pt_o.x * pt_o.x);
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
                self.coeff[1][J_C_1] = ml.coeff(idx::C_1, pt_o)?;
            }
            NadOuterBound::Isothrm | NadOuterBound::Jcd => {
                let (v, a_s, c_1, gamma_1) =
                    eval_atmos_coeffs_isothrm(ml, pt_o)?;
                self.coeff[1][J_V] = v;
                self.coeff[1][J_AS] = a_s;
                self.coeff[1][J_C_1] = c_1;
                self.coeff[1][J_GAMMA_1] = gamma_1;
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
            NadOuterBound::Unno => {
                let (v, a_s, c_1, gamma_1) = eval_atmos_coeffs_unno(ml, pt_o)?;
                self.coeff[1][J_V] = v;
                self.coeff[1][J_AS] = a_s;
                self.coeff[1][J_C_1] = c_1;
                self.coeff[1][J_GAMMA_1] = gamma_1;
                self.coeff[1][J_U] = ml.coeff(idx::U, pt_o)?;
            }
        }
        self.coeff[1][J_NABLA_AD] = ml.coeff(idx::NABLA_AD, pt_o)?;
        self.coeff[1][J_C_THN] = ml.coeff(idx::C_THN, pt_o)?;
        self.tr.stencil(cx, &[pt_i, pt_o])?;
        self.pt = [pt_i, pt_o];
        Ok(())
    }

    /// `build_i(st, B, scl)` (`nad_bound_m.fypp:290-318`) with
    /// `build_regular_i_`, `build_zero_r_i_` and `build_zero_h_i_`
    /// (`:322-491`): `B(3, 6)` column-major.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_i(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        self.build_i_st(cx, &state_c(omega))
    }

    /// [`Self::build_i`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_i_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        let omega = st.omega;
        let alpha_grv = self.alpha_grv;
        let mut b = [c(0.0); 18];
        match self.inner {
            NadInnerBound::Regular => {
                let c_1 = self.coeff[0][J_C_1];
                let omega_rot = cx.omega_rot(self.pt[0])?;
                let omega_c = cx.omega_c_c(omega_rot, omega);
                let l_i = cx.l_e_c_st(omega_rot, st)?;
                b[bx(1, 1)] = c(c_1 * self.alpha_omg) * omega_c.powi2();
                b[bx(1, 2)] = -l_i;
                b[bx(1, 3)] = c(alpha_grv) * (-l_i);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                b[bx(2, 1)] = c(alpha_grv * 0.0);
                b[bx(2, 2)] = c(alpha_grv * 0.0);
                b[bx(2, 3)] = c(alpha_grv) * l_i;
                b[bx(2, 4)] = c((-alpha_grv) + (1.0 - alpha_grv));
                b[bx(2, 5)] = c(alpha_grv * 0.0);
                b[bx(2, 6)] = c(alpha_grv * 0.0);
                b[bx(3, 1)] = c(0.0);
                b[bx(3, 2)] = c(0.0);
                b[bx(3, 3)] = c(alpha_grv * 0.0);
                b[bx(3, 4)] = c(alpha_grv * 0.0);
                b[bx(3, 5)] = c(1.0);
                b[bx(3, 6)] = c(0.0);
            }
            NadInnerBound::ZeroR => {
                b[bx(1, 1)] = c(1.0);
                b[bx(1, 2)] = c(0.0);
                b[bx(1, 3)] = c(alpha_grv * 0.0);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                b[bx(2, 1)] = c(alpha_grv * 0.0);
                b[bx(2, 2)] = c(alpha_grv * 0.0);
                b[bx(2, 3)] = c(alpha_grv * 0.0);
                b[bx(2, 4)] = c(alpha_grv * 1.0 + (1.0 - alpha_grv));
                b[bx(2, 5)] = c(alpha_grv * 0.0);
                b[bx(2, 6)] = c(alpha_grv * 0.0);
                b[bx(3, 1)] = c(0.0);
                b[bx(3, 2)] = c(0.0);
                b[bx(3, 3)] = c(alpha_grv * 0.0);
                b[bx(3, 4)] = c(alpha_grv * 0.0);
                b[bx(3, 5)] = c(1.0);
                b[bx(3, 6)] = c(0.0);
            }
            NadInnerBound::ZeroH => {
                b[bx(1, 1)] = c(0.0);
                b[bx(1, 2)] = c(1.0);
                b[bx(1, 3)] = c(alpha_grv * 1.0);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                b[bx(2, 1)] = c(alpha_grv * 0.0);
                b[bx(2, 2)] = c(alpha_grv * 0.0);
                b[bx(2, 3)] = c(alpha_grv * 0.0);
                b[bx(2, 4)] = c(alpha_grv * 1.0 + (1.0 - alpha_grv));
                b[bx(2, 5)] = c(alpha_grv * 0.0);
                b[bx(2, 6)] = c(alpha_grv * 0.0);
                b[bx(3, 1)] = c(0.0);
                b[bx(3, 2)] = c(0.0);
                b[bx(3, 3)] = c(alpha_grv * 0.0);
                b[bx(3, 4)] = c(alpha_grv * 0.0);
                b[bx(3, 5)] = c(1.0);
                b[bx(3, 6)] = c(0.0);
            }
        }
        let r = self.tr.trans_cond_st(cx, &b, 3, 0, st, true)?;
        Ok((std::array::from_fn(|k| r[k]), [c(1.0); 3]))
    }

    /// `build_o(st, B, scl)` (`nad_bound_m.fypp:495-531`) over the outer
    /// boundary builders (`:535-...`): `B(3, 6)` column-major.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_o(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        self.build_o_st(cx, &state_c(omega))
    }

    /// [`Self::build_o`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context errors.
    pub fn build_o_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 18], [Cplx; 3]), GyreError> {
        let omega = st.omega;
        let [v, a_s, u, c_1, gamma_1, nabla_ad, c_thn, _] = self.coeff[1];
        let (alpha_grv, alpha_gbc, alpha_rht, alpha_omg) = (
            self.alpha_grv,
            self.alpha_gbc,
            self.alpha_rht,
            self.alpha_omg,
        );
        let omega_rot = cx.omega_rot(self.pt[1])?;
        let omega_c = cx.omega_c_c(omega_rot, omega);
        let i_omega_c = Cplx::new(0.0, 1.0) * sqrt_c(c(alpha_omg)) * omega_c;
        let l_e = cx.l_e_c_st(omega_rot, st)?;
        let f_rht = c(1.0) - c(0.25 * alpha_rht) * i_omega_c * c(c_thn);
        let mut b = [c(0.0); 18];
        // Rows 2 and 3 are common to every outer type
        // (`B(2,:)` and `B(3,:)` of each `build_*_o_`).
        let common = |b: &mut [Cplx; 18]| {
            b[bx(2, 1)] = c(alpha_grv * alpha_gbc * u);
            b[bx(2, 2)] = c(alpha_grv * 0.0);
            b[bx(2, 3)] = c(alpha_grv) * (l_e + c(1.0)) + c(1.0 - alpha_grv);
            b[bx(2, 4)] = c(alpha_grv * 1.0);
            b[bx(2, 5)] = c(alpha_grv * 0.0);
            b[bx(2, 6)] = c(alpha_grv * 0.0);
            b[bx(3, 1)] = c(2.0 - 4.0 * nabla_ad * v);
            b[bx(3, 2)] = c(4.0 * nabla_ad * v);
            b[bx(3, 3)] = c(alpha_grv * 0.0);
            b[bx(3, 4)] = c(alpha_grv * 0.0);
            b[bx(3, 5)] = c(4.0) * f_rht;
            b[bx(3, 6)] = c(-1.0);
        };
        // c_1*alpha_omg*omega_c**2
        let c1ao2 = c(c_1 * alpha_omg) * omega_c.powi2();
        match self.outer {
            NadOuterBound::Vacuum => {
                // build_vacuum_o_ (nad_bound_m.fypp:535-...)
                b[bx(1, 1)] = c(1.0);
                b[bx(1, 2)] = c(-1.0);
                b[bx(1, 3)] = c(alpha_grv * 0.0);
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
            NadOuterBound::Dziem => {
                // build_dziem_o_
                let lambda = cx.lambda_c_st(omega_rot, st)?;
                b[bx(1, 1)] = c(1.0) + (lambda / c1ao2 - c(4.0) - c1ao2) / c(v);
                b[bx(1, 2)] = c(-1.0);
                b[bx(1, 3)] =
                    c(alpha_grv) * ((lambda / c1ao2 - l_e - c(1.0)) / c(v));
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
            NadOuterBound::Isothrm | NadOuterBound::Unno => {
                // build_decomp_o_
                let lambda = cx.lambda_c_st(omega_rot, st)?;
                let a_11 = c(v / gamma_1 - 3.0);
                let a_12 = lambda / c1ao2 - c(v / gamma_1);
                let a_13 = c(alpha_grv) * (lambda / c1ao2);
                let a_14 = c(alpha_grv * 0.0);
                let a_23 = c(alpha_grv * 0.0);
                let a_24 = c(-alpha_grv);
                let chi = atmos_chi_c(
                    v,
                    a_s,
                    c_1,
                    gamma_1,
                    alpha_omg,
                    omega_c,
                    lambda,
                    &self.branch_o,
                )?;
                // H_(l, chi); upstream bug reproduced: #1362
                // (nad_bound_m.fypp:793-794): the denominator subtracts a_12
                // where the adiabatic H_ subtracts a_22.
                let h_ = |l: Cplx, chi: Cplx| -> Cplx {
                    ((a_11 - chi) * (a_13 - a_14 * (c(1.0) - l))
                        + a_12 * (a_23 - a_24 * (c(1.0) - l)))
                        / (chi + l - a_11 - a_12)
                };
                let g_1 = (l_e * h_(-l_e, chi)
                    + (l_e + c(1.0)) * h_(l_e + c(1.0), chi))
                    / (Cplx::real_mul(2.0, l_e) + c(1.0));
                let g_2 = (h_(-l_e, chi) - h_(l_e + c(1.0), chi))
                    / (Cplx::real_mul(2.0, l_e) + c(1.0));
                b[bx(1, 1)] = -(chi - a_11);
                b[bx(1, 2)] = a_12;
                // -alpha_grv*G_1 = -(alpha_grv*G_1): the widened product, then
                // xorpd .LC42 on both parts (nad_bound_m.o build_decomp_o_
                // +0xb49 and +0xb57, the real part first)
                b[bx(1, 3)] = -(c(alpha_grv) * g_1);
                b[bx(1, 4)] = c(alpha_grv) * g_2;
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
            NadOuterBound::Jcd => {
                // build_jcd_o_
                let lambda = cx.lambda_c_st(omega_rot, st)?;
                let chi = atmos_chi_c(
                    v,
                    a_s,
                    c_1,
                    gamma_1,
                    alpha_omg,
                    omega_c,
                    lambda,
                    &self.branch_o,
                )?;
                let b_11 = c(v / gamma_1 - 3.0);
                let b_12 = lambda / c1ao2 - c(v / gamma_1);
                b[bx(1, 1)] = chi - b_11;
                b[bx(1, 2)] = -b_12;
                b[bx(1, 3)] = c(alpha_grv)
                    * ((lambda / c1ao2 - l_e - c(1.0)) * b_12
                        / c(v / gamma_1 + a_s));
                b[bx(1, 4)] = c(alpha_grv * 0.0);
                b[bx(1, 5)] = c(0.0);
                b[bx(1, 6)] = c(0.0);
                common(&mut b);
            }
        }
        let r = self.tr.trans_cond_st(cx, &b, 3, 1, st, true)?;
        Ok((std::array::from_fn(|k| r[k]), [c(1.0); 3]))
    }
}

/// `nad_match_t` (`nad/nad_match_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadMatch {
    tr: NadTrans,
    v_l: f64,
    v_r: f64,
    u_l: f64,
    u_r: f64,
    nabla_ad_l: f64,
    nabla_ad_r: f64,
}

impl NadMatch {
    /// `nad_match_t(cx, pt_a, pt_b, md_p, os_p)` (`nad_match_m.fypp:80-143`).
    ///
    /// # Errors
    ///
    /// Model evaluation errors.
    pub fn new(
        cx: &Context<'_>,
        pt_a: Point,
        pt_b: Point,
        md_p: &ModePar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let ml = cx.ml;
        ml.check(&[idx::V_2, idx::U, idx::NABLA_AD])?;
        let v_l = ml.coeff(idx::V_2, pt_a)? * (pt_a.x * pt_a.x);
        let v_r = ml.coeff(idx::V_2, pt_b)? * (pt_b.x * pt_b.x);
        let u_l = ml.coeff(idx::U, pt_a)?;
        let u_r = ml.coeff(idx::U, pt_b)?;
        let nabla_ad_l = ml.coeff(idx::NABLA_AD, pt_a)?;
        let nabla_ad_r = ml.coeff(idx::NABLA_AD, pt_b)?;
        let mut tr = NadTrans::new(md_p, os_p)?;
        tr.stencil(cx, &[pt_a, pt_b])?;
        Ok(Self {
            tr,
            v_l,
            v_r,
            u_l,
            u_r,
            nabla_ad_l,
            nabla_ad_r,
        })
    }

    /// `build(st, E_l, E_r, scl)` (`nad_match_m.fypp:147-273`).
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors from the transformation.
    pub fn build(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        self.build_st(cx, &state_c(omega))
    }

    /// [`Self::build`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context or matrix multiplication errors from the transformation.
    pub fn build_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        let mut e_l = [c(0.0); 36];
        let mut e_r = [c(0.0); 36];
        e_l[ix(1, 1)] = c(-1.0);
        e_l[ix(2, 1)] = c(self.u_l);
        e_l[ix(2, 2)] = c(-self.u_l);
        e_l[ix(3, 3)] = c(-1.0);
        e_l[ix(4, 1)] = c(-self.u_l);
        e_l[ix(4, 4)] = c(-1.0);
        e_l[ix(5, 1)] = c(self.v_l * self.nabla_ad_l);
        e_l[ix(5, 2)] = c(-self.v_l * self.nabla_ad_l);
        e_l[ix(5, 5)] = c(-1.0);
        e_l[ix(6, 6)] = c(-1.0);

        e_r[ix(1, 1)] = c(1.0);
        e_r[ix(2, 1)] = c(-self.u_r);
        e_r[ix(2, 2)] = c(self.u_r);
        e_r[ix(3, 3)] = c(1.0);
        e_r[ix(4, 1)] = c(self.u_r);
        e_r[ix(4, 4)] = c(1.0);
        e_r[ix(5, 1)] = c(-self.v_r * self.nabla_ad_r);
        e_r[ix(5, 2)] = c(self.v_r * self.nabla_ad_r);
        e_r[ix(5, 5)] = c(1.0);
        e_r[ix(6, 6)] = c(1.0);
        // Apply the variables transformation
        let e_l = self.tr.trans_cond_st(cx, &e_l, N_E, 0, st, true)?;
        let e_r = self.tr.trans_cond_st(cx, &e_r, N_E, 1, st, true)?;
        Ok((
            std::array::from_fn(|k| e_l[k]),
            std::array::from_fn(|k| e_r[k]),
            ExtC::from_real(1.0),
        ))
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum NadDiffKind {
    Diff {
        df: Diff<NadEqns>,
        /// `df%eq`, stenciled at the midpoint.
        mid_eq: NadEqns,
        dx: f64,
        omega_rot: f64,
    },
    Match(NadMatch),
}

/// `nad_diff_t` (`nad_diff_m.fypp:77-198`): the difference schemes of
/// `diff_factory_m.fypp` (with `TRAPZ` weights of `nad_diff_t_`) and
/// segment `nad_match_t`.
#[derive(Debug, Clone)]
pub struct NadDiff {
    kind: NadDiffKind,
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

impl NadDiff {
    /// `nad_diff_t(cx, pt_a, pt_b, md_p, nm_p, os_p)`
    /// (`nad_diff_m.fypp:77-123`).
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
            return Ok(Self {
                kind: NadDiffKind::Match(NadMatch::new(
                    cx, pt_a, pt_b, md_p, os_p,
                )?),
            });
        }
        // Regular subinterval; use difference equations
        let eq = NadEqns::new(cx, md_p, os_p)?;
        let scheme = diff_scheme(&nm_p.diff_scheme)?;
        let w: Option<&[f64]> = if scheme == DiffScheme::Trapz {
            Some(&[0.5, 0.5, 0.5, 0.5, 0.0, 1.0])
        } else {
            None
        };
        let df = Diff::new::<Cplx>(eq.clone(), cx, pt_a, pt_b, scheme, w)?;
        // Set up midpoint eqns_t (used for regularization of Magnus schemes)
        let dx = pt_b.x - pt_a.x;
        let pt_m = Point {
            s: pt_a.s,
            x: pt_a.x + 0.5 * dx,
        };
        let mut mid_eq = eq;
        mid_eq.stencil(cx, &[pt_m])?;
        // Set up midpoint Omega_rot (used for regularization of colloc
        // schemes)
        let omega_rot = cx.omega_rot(pt_m)?;
        Ok(Self {
            kind: NadDiffKind::Diff {
                df,
                mid_eq,
                dx,
                omega_rot,
            },
        })
    }

    /// `build(st, E_l, E_r, scl)` (`nad_diff_m.fypp:142-198`).
    ///
    /// # Errors
    ///
    /// Context, eigendecomposition, and model errors.
    pub fn build(
        &self,
        cx: &Context<'_>,
        omega: Cplx,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        self.build_st(cx, &state_c(omega))
    }

    /// [`Self::build`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Context, eigendecomposition, and model errors.
    pub fn build_st(
        &self,
        cx: &Context<'_>,
        st: &StateC,
    ) -> Result<([Cplx; 36], [Cplx; 36], ExtC), GyreError> {
        let NadDiffKind::Diff {
            df,
            mid_eq,
            dx,
            omega_rot,
        } = &self.kind
        else {
            let NadDiffKind::Match(mt) = &self.kind else {
                unreachable!("two variants")
            };
            return mt.build_st(cx, st);
        };
        let (e_l, e_r, mut scl) = df.build::<Cplx>(cx, *st)?;
        // Apply regularization corrections
        if df.is_magnus() {
            // Rescale by the uncoupled eigenvalues, in order to help the root
            // finder (MAGNUS_EIGVAL_MASK = [.FALSE.,.FALSE.,.TRUE.])
            let a = mid_eq.a_st(cx, 0, st)?;
            let _lambda1 = sqrt_c(a[ix(2, 1)] * a[ix(1, 2)]);
            let _lambda2 = sqrt_c(a[ix(4, 3)] * a[ix(3, 4)]);
            let lambda3 = sqrt_c(a[ix(6, 5)] * a[ix(5, 6)]);
            // -SUM(lambda, MASK)*dx = -(SUM*dx): SUM accumulates from
            // (+0,+0) (pxor at nad_diff_m.o build+0x575, masked addpd at
            // +0x59e), the real dx widens to a full complex product
            // (+0x5c8..0x5f3) and the sign flip is last (xorpd with the sign
            // mask at +0x603).
            let sum = Cplx::new(0.0, 0.0) + lambda3;
            let arg = -sum.mul_real(*dx);
            scl = scl.times(ExtC::from_cplx(arg).exp());
        } else if df.is_colloc() {
            let omega_c = cx.omega_c_c(*omega_rot, st.omega);
            scl = scl.divide(ExtC::from_cplx(sqrt_c(omega_c)));
        }
        Ok((
            std::array::from_fn(|k| e_l[k]),
            std::array::from_fn(|k| e_r[k]),
            scl,
        ))
    }
}

/// `nad_bvp_t` (`nad_bvp_m.fypp:81-129`) over `bvp_ct` (`bvp_m.fypp`).
#[derive(Debug, Clone)]
pub struct NadBvp<'a> {
    /// The context.
    pub cx: &'a Context<'a>,
    /// The grid.
    pub gr: Grid,
    bd: NadBound,
    df: Vec<NadDiff>,
    /// `tr`, the stencilled variables transformation.
    pub tr: NadTrans,
    /// The system matrix.
    pub sm: Sysmtx<Cplx>,
    factored: bool,
    /// `md_p`.
    pub md_p: ModePar,
    /// `nm_p`.
    pub nm_p: NumPar,
    /// `os_p`.
    pub os_p: OscPar,
}

impl<'a> NadBvp<'a> {
    /// `nad_bvp_t(cx, gr, md_p, nm_p, os_p)`.
    ///
    /// # Errors
    ///
    /// Component errors.
    pub fn new(
        cx: &'a Context<'a>,
        gr: &Grid,
        md_p: &ModePar,
        nm_p: &NumPar,
        os_p: &OscPar,
    ) -> Result<Self, GyreError> {
        let bd = NadBound::new(cx, md_p, os_p)?;
        let mut df = Vec::with_capacity(gr.n() - 1);
        for j in 0..gr.n() - 1 {
            df.push(NadDiff::new(
                cx,
                gr.pt[j],
                gr.pt[j + 1],
                md_p,
                nm_p,
                os_p,
            )?);
        }
        // `sysmtx_c_(...)` (`gyre/gyre/src/matrix/sysmtx_factory_m.fypp:59-81`)
        let sm = sysmtx(
            gr.n() - 1,
            N_E,
            NadBound::N_I,
            NadBound::N_O,
            &nm_p.matrix_type,
        )?;
        // bp%tr = nad_trans_t(...); call bp%tr%stencil(gr%pt)
        let mut tr = NadTrans::new(md_p, os_p)?;
        tr.stencil(cx, &gr.pt)?;
        Ok(Self {
            cx,
            gr: gr.clone(),
            bd,
            df,
            tr,
            sm,
            factored: false,
            md_p: md_p.clone(),
            nm_p: nm_p.clone(),
            os_p: os_p.clone(),
        })
    }

    /// Number of grid points.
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
        omega: Cplx,
        mode_build: bool,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        self.build_st(&state_c(omega), mode_build, tap)
    }

    /// [`Self::build`] with the full state `st`.
    ///
    /// # Errors
    ///
    /// Component errors.
    pub fn build_st(
        &mut self,
        st: &StateC,
        mode_build: bool,
        tap: &mut dyn GyreTap,
    ) -> Result<(), GyreError> {
        let omega = st.omega;
        let (b_i, scl_i) = self.bd.build_i_st(self.cx, st)?;
        self.sm.set_b_i(&b_i, &scl_i);
        let (b_o, scl_o) = self.bd.build_o_st(self.cx, st)?;
        self.sm.set_b_o(&b_o, &scl_o);
        tap.build_c(self.n(), mode_build, omega, &b_i, &b_o);
        for j in 0..self.n() - 1 {
            let (e_l, e_r, scl) = self.df[j].build_st(self.cx, st)?;
            self.sm.set_e(j, &e_l, &e_r, scl);
            tap.block_c(j + 1, &e_l, &e_r, scl);
        }
        self.factored = false;
        Ok(())
    }

    /// `factor()`.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn factor(&mut self) -> Result<(), GyreError> {
        self.sm.factor()?;
        self.factored = true;
        Ok(())
    }

    /// `det()`.
    ///
    /// # Errors
    ///
    /// Unfactored matrix (`ASSERT`); LAPACK errors.
    pub fn det(&self) -> Result<ExtC, GyreError> {
        if !self.factored {
            return Err(GyreError::Assert("matrix has not been factorized"));
        }
        self.sm.det()
    }

    /// `soln_vec_hom()`: `y(6, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_hom(&self) -> Result<Vec<Cplx>, GyreError> {
        self.sm.soln_vec_hom()
    }

    /// `soln_vec_inhom(z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:237-261`):
    /// `y(6, n)` column-major.
    ///
    /// # Errors
    ///
    /// LAPACK errors.
    pub fn soln_vec_inhom(
        &self,
        z_i: &[Cplx],
        z_o: &[Cplx],
    ) -> Result<Vec<Cplx>, GyreError> {
        self.sm.soln_vec_inhom(z_i, z_o)
    }

    /// `resd_vec_hom(y)` (`gyre/gyre/src/bvp/bvp_m.fypp:265-291`).
    #[must_use]
    pub fn resd_vec_hom(&self, y: &[Cplx]) -> Vec<Cplx> {
        self.sm.resd_vec_hom(y)
    }

    /// `resd_vec_inhom(y, z_i, z_o)` (`gyre/gyre/src/bvp/bvp_m.fypp:295-326`).
    #[must_use]
    pub fn resd_vec_inhom(
        &self,
        y: &[Cplx],
        z_i: &[Cplx],
        z_o: &[Cplx],
    ) -> Vec<Cplx> {
        self.sm.resd_vec_inhom(y, z_i, z_o)
    }
}

/// `wave_t(bp, st, id)` for the nonadiabatic BVP (`wave_t_hom_` and
/// `wave_t_y_`, `nad_bvp_m.fypp:133-229`), including the variables
/// transformation back to GYRE's canonical form (`nad_trans_m.fypp:287-333`).
///
/// # Errors
///
/// Component errors.
pub fn nad_wave_hom<'a>(
    bp: &mut NadBvp<'a>,
    omega: Cplx,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    nad_wave_hom_st(bp, &state_c(omega), id, tap)
}

/// [`nad_wave_hom`] with the full state `st` (preserving `st.omega_r` across
/// proximity searches).
///
/// # Errors
///
/// Component errors.
pub fn nad_wave_hom_st<'a>(
    bp: &mut NadBvp<'a>,
    st: &StateC,
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    bp.build_st(st, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_hom()?;
    nad_wave_canonical(bp, st, y, id)
}

/// `wave_t(bp, st, z_i, z_o, id)` for the nonadiabatic BVP
/// (`wave_t_inhom_`, `gyre/gyre/src/nad/nad_bvp_m.fypp:167-202`).
///
/// # Errors
///
/// Component errors.
///
/// # Panics
///
/// When `z_i` or `z_o` has the wrong length (`CHECK_BOUNDS`).
pub fn nad_wave_inhom<'a>(
    bp: &mut NadBvp<'a>,
    st: &StateC,
    z_i: &[Cplx],
    z_o: &[Cplx],
    id: i32,
    tap: &mut dyn GyreTap,
) -> Result<Wave<'a>, GyreError> {
    assert_eq!(z_i.len(), NadBound::N_I, "CHECK_BOUNDS(SIZE(z_i), n_i)");
    assert_eq!(z_o.len(), NadBound::N_O, "CHECK_BOUNDS(SIZE(z_o), n_o)");
    bp.build_st(st, true, tap)?;
    bp.factor()?;
    let y = bp.soln_vec_inhom(z_i, z_o)?;
    nad_wave_canonical(bp, st, y, id)
}

/// Conversion to canonical form and `wave_t_y_`
/// (`gyre/gyre/src/nad/nad_bvp_m.fypp:206-229`).
fn nad_wave_canonical<'a>(
    bp: &NadBvp<'a>,
    st: &StateC,
    mut y: Vec<Cplx>,
    id: i32,
) -> Result<Wave<'a>, GyreError> {
    // Convert to canonical form (nad_bvp_m.fypp:150-153)
    for j in 0..bp.n() {
        let yj = bp.tr.trans_vars_st(
            bp.cx,
            std::array::from_fn(|r| y[6 * j + r]),
            j,
            st,
            false,
        )?;
        y[6 * j..6 * j + 6].copy_from_slice(&yj);
    }
    let discrim = bp.det()?;
    Wave::new_with_state(
        *st, false, y, discrim, bp.cx, &bp.gr, &bp.md_p, &bp.nm_p, &bp.os_p, id,
    )
}
