// SPDX-License-Identifier: GPL-3.0-only
//! Adiabatic match conditions (`ad_match_m`) and difference equations
//! (`ad_diff_m`).

use crate::context::Context;
use crate::diff::{diff_scheme, Diff};
use crate::ext_real::ExtR;
use crate::grid::Point;
use crate::model::idx;
use crate::par::{ModePar, NumPar, OscPar};
use crate::GyreError;

use super::eqns::AdEqns;
use super::ix;
use super::trans::AdTrans;

pub(super) fn bx(i: usize, j: usize) -> usize {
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
