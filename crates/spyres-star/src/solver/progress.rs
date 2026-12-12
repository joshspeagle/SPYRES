// SPDX-License-Identifier: GPL-3.0-or-later
//! Terminal lines of the stellar solver: the `report_solver_progress` lines
//! (`write_msg` and the `dbg_msg` writes of `do_solver_work`), the give-up
//! diagnostics, the slow-first-model notice and the `max_residual` warning
//! (`star/private/star_solver.f90:260-329, 340-344, 516-536, 568-578,
//! 614-616, 701-709, 1695-1788`).

use spyres_kap::op_mono::fortran_write::d26_16;

use crate::controls::StarError;
use crate::solver::norms::{
    fortran_a, fortran_e, size_b, sizequ, FlailingTracker,
};
use crate::solver::test_partials::fortran_f;
use crate::state::model::StarModel;
use crate::state::star_utils_ext::model_var_and_equ_names;

/// Format `1` of `include/formats`: `(a55, 99(1pd26.16))`.
#[must_use]
pub fn fmt1(label: &str, vals: &[f64]) -> String {
    let mut s = fortran_a(label, 55);
    for &v in vals {
        s.push_str(&d26_16(v));
    }
    s
}

/// Format `2` of `include/formats`: `(a55, i12, 99(1pd26.16))`.
#[must_use]
pub fn fmt2(label: &str, i: i64, vals: &[f64]) -> String {
    let mut s = format!("{}{}", fortran_a(label, 55), fortran_i(i, 12));
    for &v in vals {
        s.push_str(&d26_16(v));
    }
    s
}

/// Formats `2` to `8` of `include/formats`: `(a55, Ni12, 99(1pd26.16))`
/// with `N = ints.len()`.
#[must_use]
pub fn fmt_ints(label: &str, ints: &[i64], vals: &[f64]) -> String {
    let mut s = fortran_a(label, 55);
    for &i in ints {
        s.push_str(&fortran_i(i, 12));
    }
    for &v in vals {
        s.push_str(&d26_16(v));
    }
    s
}

/// Fortran `Iw` output (asterisks on overflow).
#[must_use]
fn fortran_i(i: i64, w: usize) -> String {
    let s = i.to_string();
    if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

/// A list-directed `write(*,*) text, i` line of `gfortran`: a leading blank,
/// the text, then the default integer right-justified in 12 columns with
/// its separator.
#[must_use]
pub fn list_text_int(text: &str, i: i64) -> String {
    format!(
        " {text}{}",
        spyres_kap::op_mono::fortran_write::int(
            i32::try_from(i).unwrap_or(i32::MAX),
        )
    )
}

/// `store_mix_type_str` (`star/private/star_solver.f90:1695-1711`) for the
/// five cells `k-2..k+2` (1-based): the mixing-type digit, `x` outside
/// `1..nz`, `?` for a type of 10 or more.
///
/// # Errors
/// [`StarError::InvalidInput`] for a negative mixing type (crystallized,
/// `-1`): upstream then takes `integer_string(0:0)`, before the start of
/// the string, so there is no defined character to reproduce (#169).
fn mix_type_str(model: &StarModel, k: i64) -> Result<String, StarError> {
    let mut out = String::with_capacity(5);
    for kk in (k - 2)..=(k + 2) {
        let in_range =
            kk >= 1 && usize::try_from(kk).is_ok_and(|u| u <= model.nz);
        if !in_range {
            out.push('x');
            continue;
        }
        let mix_type = model
            .mixing_type
            .get(kk as usize - 1)
            .map_or(0, |&m| m as i32);
        if mix_type < 0 {
            return Err(StarError::InvalidInput(format!(
                "write_msg: mixing_type({kk}) = {mix_type} indexes before \
                 integer_string; upstream reads outside the string here, so \
                 there is no defined value to reproduce (#169)"
            )));
        } else if mix_type < 10 {
            out.push(char::from(b'0' + mix_type as u8));
        } else {
            out.push('?');
        }
    }
    Ok(out)
}

/// The solver state `write_msg` reads by host association in
/// `do_solver_work` (`star/private/star_solver.f90:1714-1788`), kept in
/// step with upstream's host variables.
#[derive(Debug, Clone)]
pub struct SolverProgress {
    /// `dbg_msg = s% report_solver_progress` (`:194`).
    pub dbg_msg: bool,
    /// `coeff`, set to 1 at the start (`:247`) and by `adjust_correction`.
    pub coeff: f64,
    /// `residual_norm` as last assigned (raw from `sizequ`, then its
    /// magnitude).
    pub residual_norm: f64,
    /// `max_residual`, likewise.
    pub max_residual: f64,
    /// `max_resid_k` (1-based zone).
    pub max_resid_k: i64,
    /// `max_resid_j` (1-based equation; `-1` after the reset at the top of
    /// each iteration, `:306`).
    pub max_resid_j: i64,
    /// `correction_norm` as last assigned.
    pub correction_norm: f64,
    /// `max_correction`: the signed value from `sizeB`.
    pub max_correction: f64,
    /// `max_corr_k` (1-based zone).
    pub max_corr_k: i64,
    /// `max_corr_j` (1-based variable; `-1` after the reset, `:307`).
    pub max_corr_j: i64,
    /// `slope`.
    pub slope: f64,
    /// `B`: the right-hand side `-equ` of the last `solve_equ` in this solve,
    /// or zeros after a failed one (`star/private/star_solver.f90:1010-1013,
    /// 1040-1043`). `None` before the first `solve_equ` of the call, when
    /// upstream's `B` still holds an earlier solve's values.
    pub b: Option<Vec<f64>>,
}

impl SolverProgress {
    /// The state at the start of `do_solver_work`.
    #[must_use]
    pub fn new(model: &StarModel) -> Self {
        Self {
            dbg_msg: model.controls.report_solver_progress,
            coeff: 1.0,
            residual_norm: 0.0,
            max_residual: 0.0,
            max_resid_k: 0,
            max_resid_j: 0,
            // An unset local `real(dp)` of `solver` holds the signalling NaN
            // of `-finit-real=snan` (`utils/makefile_header:132`, #1491)
            // until the first `sizeB` assigns it.
            correction_norm: f64::from_bits(0x7FF4_0000_0000_0000),
            max_correction: 0.0,
            max_corr_k: 0,
            max_corr_j: 0,
            slope: 0.0,
            b: None,
        }
    }

    /// Records a `sizequ` result (raw norms and the 1-based location).
    pub fn set_resid(&mut self, rn: f64, mr: f64, k: usize, j: usize) {
        self.residual_norm = rn;
        self.max_residual = mr;
        self.max_resid_k = k as i64;
        self.max_resid_j = j as i64;
    }

    /// Records a `sizeB` result (raw norms and the 1-based location).
    pub fn set_corr(&mut self, cn: f64, mc: f64, k: usize, j: usize) {
        self.correction_norm = cn;
        self.max_correction = mc;
        self.max_corr_k = k as i64;
        self.max_corr_j = j as i64;
    }

    /// `write_msg` (`star/private/star_solver.f90:1714-1788`): when
    /// `dbg_msg`, recomputes the residual (`sizequ` on `equ`) or correction
    /// (`sizeB` on `B`) summary if this iteration has not computed it, then
    /// prints format `111`. `equ` is `None` when upstream's `equ` holds a
    /// partially written evaluation.
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] when a recomputation would read `equ`
    /// left by a failed evaluation or `B` left by an earlier solve (#169),
    /// errors from `sizequ`, `sizeB` or the mixing-type string, and the
    /// closing `mesa_error('write_msg')` when `slope` is bad (`:1786`).
    #[allow(clippy::too_many_arguments)]
    pub fn write_msg(
        &mut self,
        model: &mut StarModel,
        nvar: usize,
        equ: Option<&[f64]>,
        x_scale: &[f64],
        tol_max_correction: f64,
        flailing: &mut FlailingTracker,
        iter: usize,
        msg: &str,
    ) -> Result<(), StarError> {
        if !self.dbg_msg {
            return Ok(());
        }
        if self.max_resid_j < 0 {
            let Some(equ) = equ else {
                return Err(StarError::InvalidInput(String::from(
                    "write_msg: sizequ would read equ left by a failed \
                     evaluation, which has no defined value to reproduce (#169)",
                )));
            };
            let sq = sizequ(model, nvar, equ)?;
            self.set_resid(sq.equ_norm, sq.equ_max, sq.k_max, sq.j_max);
        }
        let (vars, equs) = model_var_and_equ_names(model);
        let max_resid_str = if self.max_resid_j > 0 {
            let name = equs
                .get(self.max_resid_j as usize - 1)
                .map_or("", |s| s.trim_end());
            format!(" max resid {name}")
        } else {
            String::new()
        };
        if self.max_corr_j < 0 {
            let Some(b) = self.b.clone() else {
                return Err(StarError::InvalidInput(String::from(
                    "write_msg: sizeB would read B left by an earlier solver \
                     call, which has no defined value to reproduce (#169)",
                )));
            };
            let sb =
                size_b(model, nvar, &b, x_scale, tol_max_correction, flailing)?;
            self.set_corr(
                sb.correction_norm,
                sb.max_correction,
                sb.max_zone,
                sb.max_var,
            );
        }
        let max_corr_str = if self.max_corr_j > 0 {
            let name = vars
                .get(self.max_corr_j as usize - 1)
                .map_or("", |s| s.trim_end());
            format!(" max corr {name}")
        } else {
            String::new()
        };
        let corr_mix = mix_type_str(model, self.max_corr_k)?;
        let resid_mix = mix_type_str(model, self.max_resid_k)?;
        println!(
            "{}",
            format_111(&Fmt111 {
                model_number: model.model_number as i64,
                iter: iter as i64,
                coeff: self.coeff,
                residual_norm: self.residual_norm,
                max_resid_str: &max_resid_str,
                max_resid_k: self.max_resid_k,
                max_residual: self.max_residual,
                resid_mix: &resid_mix,
                correction_norm: self.correction_norm,
                max_corr_str: &max_corr_str,
                max_corr_k: self.max_corr_k,
                max_correction: self.max_correction,
                corr_mix: &corr_mix,
                msg,
            })
        );
        if !self.slope.is_finite() {
            return Err(StarError::InvalidInput(String::from(
                "mesa_error: write_msg (star/private/star_solver.f90:1786)",
            )));
        }
        Ok(())
    }
}

/// The items of `write_msg`'s format `111`.
#[derive(Debug, Clone, Copy)]
pub struct Fmt111<'a> {
    /// `s% model_number` (`i6`).
    pub model_number: i64,
    /// `iter` (`i3`).
    pub iter: i64,
    /// `coeff` (`f7.4`).
    pub coeff: f64,
    /// `residual_norm` (`e10.3`).
    pub residual_norm: f64,
    /// `trim(max_resid_str)` (`a18`).
    pub max_resid_str: &'a str,
    /// `max_resid_k` (`i5`).
    pub max_resid_k: i64,
    /// `max_residual` (`e13.5`).
    pub max_residual: f64,
    /// `max_resid_mix_type_str`.
    pub resid_mix: &'a str,
    /// `correction_norm` (`e10.3`).
    pub correction_norm: f64,
    /// `trim(max_corr_str)` (`a16`).
    pub max_corr_str: &'a str,
    /// `max_corr_k` (`i5`).
    pub max_corr_k: i64,
    /// `max_correction` (`e13.5`).
    pub max_correction: f64,
    /// `max_corr_mix_type_str`.
    pub corr_mix: &'a str,
    /// `msg`.
    pub msg: &'a str,
}

/// Format `111` of `write_msg` (`star/private/star_solver.f90:1757-1774`):
/// `(i6, i3, 2x, a, f7.4, 1x, a, 1x, e10.3, 2x, a18, 1x, i5, e13.5, a, 1x,
/// a, 1x, e10.3, 2x, a16, 1x, i5, e13.5, a, 1x, a)`.
#[must_use]
pub fn format_111(f: &Fmt111<'_>) -> String {
    format!(
        "{}{}  coeff{} avg resid {}  {} {}{} mix type {} avg corr {}  {} {}{} mix type {}  {}",
        fortran_i(f.model_number, 6),
        fortran_i(f.iter, 3),
        fortran_f(f.coeff, 7, 4),
        fortran_e(f.residual_norm, 10, 3),
        fortran_a(f.max_resid_str.trim_end(), 18),
        fortran_i(f.max_resid_k, 5),
        fortran_e(f.max_residual, 13, 5),
        f.resid_mix.trim_end(),
        fortran_e(f.correction_norm, 10, 3),
        fortran_a(f.max_corr_str.trim_end(), 16),
        fortran_i(f.max_corr_k, 5),
        fortran_e(f.max_correction, 13, 5),
        f.corr_mix.trim_end(),
        f.msg.trim_end(),
    )
}

/// The unconditional lines written when the solver gives up at `max_tries`
/// (`star/private/star_solver.f90:517-536`), format `2`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn give_up_lines(
    model_number: i64,
    pass_resid_tests: bool,
    disabled_resid_tests: bool,
    residual_norm: f64,
    tol_residual_norm: f64,
    max_residual: f64,
    tol_max_residual: f64,
    correction_norm: f64,
    tol_correction_norm: f64,
    max_abs_correction: f64,
    tol_max_correction: f64,
    coeff: f64,
) -> Vec<String> {
    let mut out = Vec::new();
    if !pass_resid_tests && !disabled_resid_tests {
        if residual_norm > tol_residual_norm {
            out.push(fmt2(
                "residual_norm > tol_residual_norm",
                model_number,
                &[residual_norm, tol_residual_norm],
            ));
        }
        if max_residual > tol_max_residual {
            out.push(fmt2(
                "max_residual > tol_max_residual",
                model_number,
                &[max_residual, tol_max_residual],
            ));
        }
    }
    if disabled_resid_tests {
        if correction_norm > tol_correction_norm {
            out.push(fmt2(
                "correction_norm > tol_correction_norm",
                model_number,
                &[correction_norm, tol_correction_norm, coeff],
            ));
        }
        if max_abs_correction > tol_max_correction {
            out.push(fmt2(
                "max_abs_correction > tol_max_correction",
                model_number,
                &[max_abs_correction, tol_max_correction, coeff],
            ));
        }
    } else {
        if correction_norm > tol_correction_norm * coeff {
            out.push(fmt2(
                "correction_norm > tol_correction_norm*coeff",
                model_number,
                &[correction_norm, tol_correction_norm * coeff, coeff],
            ));
        }
        if max_abs_correction > tol_max_correction * coeff {
            out.push(fmt2(
                "max_abs_correction > tol_max_correction*coeff",
                model_number,
                &[max_abs_correction, tol_max_correction * coeff, coeff],
            ));
        }
    }
    out
}

/// A list-directed `write(*,*) text, x` line of `gfortran` for a
/// non-finite `real(dp)` `x`: a leading blank, the text, a blank separator
/// and `x` right-justified in 25 columns (measured with the MESA SDK
/// `gfortran` 15.2.0).
#[must_use]
pub fn list_text_nonfinite(text: &str, x: f64) -> String {
    let body = if x.is_nan() {
        "NaN"
    } else if x > 0.0 {
        "Infinity"
    } else {
        "-Infinity"
    };
    format!(" {text} {body:>25}")
}

#[cfg(test)]
#[path = "../unit_tests/inline/solver_progress.rs"]
mod tests;
