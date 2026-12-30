// SPDX-License-Identifier: GPL-3.0-or-later
//! `diffusion_smoothness` end-of-run check
//! (`star/test_suite/diffusion_smoothness/src/run_star_extras.f90:70-101`).
//!
//! Reports MESA's **literal** `run_star_extras.f90:84-91` loop as the verdict
//! (returning `Err` on `literal >= 5e-2` or unavailable `brunt_N2_composition_term`):
//! - `N200 = N2m1` precedes `N2p1 = N200`, so `N2p1 == N200` on every iteration
//!   and the summand reduces to the first difference `0.5 * |n2(k) - N200| / N200`:
//!   `0.5 * |n2(nz-2) - n2(nz)| / n2(nz)` on the first iteration and
//!   `0.5 * |n2(k) - n2(k+1)| / n2(k+1)` thereafter.
//!
//! Also prints the intended 3-point second-difference stencil
//! `|0.5 * (N2(k) + N2(k+2)) - N2(k+1)| / N2(k+1)` as an informational note
//! only (not part of the verdict).

use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    StarHooks,
};

use crate::CaseValues;

/// Window length `n = 150` (`src/run_star_extras.f90:83`).
pub const SMOOTHNESS_WINDOW: usize = 150;

/// Pass threshold `sum_d2N2 / n < 5d-2` (`src/run_star_extras.f90:92`).
pub const SMOOTHNESS_LIMIT: f64 = 5.0e-2;

/// Computed smoothness metrics for `diffusion_smoothness`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothnessMetrics {
    /// Average from MESA's literal `run_star_extras.f90:84-91` loop.
    pub literal: f64,
    /// Average from the intended 3-point second-difference stencil.
    pub stencil_3pt: f64,
    /// Number of terms summed (`<= 149`).
    pub count: usize,
    /// Whether `literal < SMOOTHNESS_LIMIT`.
    pub literal_good: bool,
    /// Whether `stencil_3pt < SMOOTHNESS_LIMIT`.
    pub stencil_good: bool,
}

/// Computes both the literal MESA `run_star_extras.f90:84-91` metric and the
/// intended 3-point second-difference metric from `n2_comp` (`s^-2`, surface
/// first, length `nz`, where 1-based Fortran `k = nz` is 0-based `nz - 1`).
///
/// # Errors
/// Returns an error if `nz <= SMOOTHNESS_WINDOW` or a denominator is zero or
/// non-finite.
pub fn diffusion_smoothness_metrics(
    n2_comp: &[f64],
) -> Result<SmoothnessMetrics, String> {
    let nz = n2_comp.len();
    if nz <= SMOOTHNESS_WINDOW {
        return Err(format!(
            "diffusion_smoothness needs nz > {SMOOTHNESS_WINDOW}, got {nz}"
        ));
    }
    let n = SMOOTHNESS_WINDOW;
    // Literal Fortran loop (`src/run_star_extras.f90:84-91`):
    //   N2m1 = n2(nz)          -> n2_comp[nz - 1]
    //   N200 = n2(nz - 1)      -> overwritten before first read!
    //   do k = nz-2, nz-n, -1  -> 0-based (nz - n - 1)..=(nz - 3)
    //     N200 = N2m1          -> n2(nz) at k=nz-2, then n2(k+1) thereafter
    //     N2p1 = N200
    //     N2m1 = n2(k)
    //     sum += |0.5*(N2m1 + N2p1) - N200| / N200  (= 0.5*|n2(k)-N200|/N200)
    let mut sum_literal = 0.0_f64;
    let mut sum_stencil = 0.0_f64;
    let mut n2_m1_lit = n2_comp[nz - 1];
    let mut count = 0usize;
    for k0 in (nz - n - 1..=nz - 3).rev() {
        let n2_00_lit = n2_m1_lit;
        let n2_p1_lit = n2_00_lit;
        n2_m1_lit = n2_comp[k0];
        if !(n2_00_lit.is_finite() && n2_00_lit != 0.0) {
            return Err(format!(
                "diffusion_smoothness literal denominator invalid at k0={k0}: {n2_00_lit}"
            ));
        }
        sum_literal +=
            (0.5 * (n2_m1_lit + n2_p1_lit) - n2_00_lit).abs() / n2_00_lit;

        let n2_k = n2_comp[k0];
        let n2_k1 = n2_comp[k0 + 1];
        let n2_k2 = n2_comp[k0 + 2];
        if !(n2_k1.is_finite() && n2_k1 != 0.0) {
            return Err(format!(
                "diffusion_smoothness 3pt denominator invalid at k0={}: {n2_k1}",
                k0 + 1
            ));
        }
        sum_stencil += (0.5 * (n2_k + n2_k2) - n2_k1).abs() / n2_k1;
        count += 1;
    }
    #[allow(clippy::cast_precision_loss)]
    let denom = n as f64;
    let literal = sum_literal / denom;
    let stencil_3pt = sum_stencil / denom;
    Ok(SmoothnessMetrics {
        literal,
        stencil_3pt,
        count,
        literal_good: literal.is_finite() && literal < SMOOTHNESS_LIMIT,
        stencil_good: stencil_3pt.is_finite() && stencil_3pt < SMOOTHNESS_LIMIT,
    })
}

/// Hook implementation for `diffusion_smoothness`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiffusionSmoothness {
    /// `x_integer_ctrl(1)` (`1` enables the end-of-run check).
    pub part: i64,
}

impl DiffusionSmoothness {
    /// Builds [`DiffusionSmoothness`] from intake `values`.
    ///
    /// # Errors
    /// Returns an error if `x_integer_ctrl(1)` cannot be parsed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let part = match values.value("x_integer_ctrl(1)") {
            Some(s) => s
                .trim()
                .parse::<i64>()
                .map_err(|e| format!("x_integer_ctrl(1) = {s:?}: {e}"))?,
            None => 0,
        };
        Ok(Self { part })
    }
}

impl StarHooks for DiffusionSmoothness {
    fn declaration(&self) -> &Declaration {
        &DIFFUSION_SMOOTHNESS_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.part != 1 {
            return Ok(None);
        }
        let Some(n2_comp) = view.brunt_n2_comp else {
            let line = "diffusion_smoothness: brunt_N2_composition_term \
                        unavailable at end of run (0 checked, BAD)";
            eprintln!("{line}");
            return Ok(Some(Ending {
                values: Vec::new(),
                lines: vec![line.to_owned()],
                verdict: CheckVerdict::Failed,
            }));
        };
        let m = diffusion_smoothness_metrics(n2_comp)?;
        let lit_tag = if m.literal_good { "GOOD" } else { "BAD" };
        let msg = if m.literal_good {
            "brunt_N2_composition_term is smooth enough"
        } else {
            "avg d2N2 is too large"
        };
        let line1 = format!(
            "diffusion_smoothness: {} checked, literal={:.6e} \
             limit={SMOOTHNESS_LIMIT:.1e} [{lit_tag}] ({msg})",
            m.count, m.literal
        );
        let note = format!(
            "diffusion_smoothness note (not verdict): \
             stencil_3pt={:.6e} (n={}, terms={})",
            m.stencil_3pt, SMOOTHNESS_WINDOW, m.count
        );
        eprintln!("{line1}");
        eprintln!("{note}");
        Ok(Some(Ending {
            values: vec![
                ("sum_d2N2_div_150_literal", m.literal),
                ("limit", SMOOTHNESS_LIMIT),
            ],
            lines: vec![line1, note],
            verdict: if m.literal_good {
                CheckVerdict::Passed
            } else {
                CheckVerdict::Failed
            },
        }))
    }
}

const CONTROLS: &[ControlDecl] = &[ControlDecl {
    name: "x_integer_ctrl(1)",
    usage: ControlUse::Hook("after_evolve"),
    reads: "src/run_star_extras.f90:80",
}];

/// Declaration for `diffusion_smoothness`.
pub const DIFFUSION_SMOOTHNESS_DECL: Declaration = Declaration {
    extras_sha256:
        "85c36c600e29097c93c739da4710ce091f5a962ad9f43c397628e08129dc9c91",
    controls: CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};
