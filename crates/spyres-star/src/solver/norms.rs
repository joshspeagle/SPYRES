// SPDX-License-Identifier: GPL-3.0-or-later
//! Residual norms (`sizequ`), per-variable filtered correction norms (`sizeB`),
//! 3-iteration flailing detection, high-$T$ correction tolerance relaxation
//! (`set_tol_correction`), `max_tries` retry schedule, and 3-stage `gold` /
//! `gold2` solver tolerance schedules (`star/private/solver_support.f90` and
//! `star/private/struct_burn_mix.f90`).

use spyres_autodiff::f_max_mesa;

use crate::state::model::StarModel;

/// Three-iteration monotonic correction-growth tracker (`sizeB` in
/// `star/private/solver_support.f90:539-567`).
#[derive(Debug, Clone, Default)]
pub struct FlailingTracker {
    abs_max_corr1: f64,
    abs_max_corr2: f64,
    max_var1: Option<usize>,
    max_var2: Option<usize>,
    max_zone1: Option<usize>,
    max_zone2: Option<usize>,
}

impl FlailingTracker {
    /// Resets the tracker before iteration 1 of a Newton solve.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// The history shift of `sizeB` (`star/private/solver_support.f90:539-541`):
    /// `abs_max_corr2 = abs_max_corr1; abs_max_corr1 = abs_corr`, and the same
    /// for the 1-based `max_zone` and `max_var`.
    pub fn shift(&mut self, abs_corr: f64, max_zone: usize, max_var: usize) {
        self.abs_max_corr2 = self.abs_max_corr1;
        self.abs_max_corr1 = abs_corr;
        self.max_var2 = self.max_var1;
        self.max_var1 = Some(max_var);
        self.max_zone2 = self.max_zone1;
        self.max_zone1 = Some(max_zone);
    }

    /// The flailing test of `sizeB` after [`Self::shift`]
    /// (`star/private/solver_support.f90:558-561`); always false in MESA
    /// `26.4.1`, because `abs_max_corr1 = abs_corr` (#260).
    #[must_use]
    pub fn flailing(
        &self,
        abs_corr: f64,
        tol_max_correction: f64,
        max_zone: usize,
        max_var: usize,
    ) -> bool {
        abs_corr > tol_max_correction
            && abs_corr > self.abs_max_corr1
            && self.abs_max_corr1 > self.abs_max_corr2
            && Some(max_zone) == self.max_zone1
            && self.max_zone1 == self.max_zone2
            && Some(max_var) == self.max_var1
            && self.max_var1 == self.max_var2
    }

    /// Applies the upstream `sizeB` history shift and diverging-solve check
    /// (`solver_support.f90:537-567`).
    ///
    /// Upstream overwrites `abs_max_corr1 = abs_corr` (`:539`) BEFORE testing
    /// `abs_corr > abs_max_corr1` (`:560`), so the flailing branch is always
    /// false in MESA `26.4.1` (reproduced unconditionally per `#260` / `#169`).
    pub fn observe(
        &mut self,
        solver_iter: usize,
        tol_max_correction: f64,
        raw_max_corr: f64,
        arg_max: Option<(usize, usize)>,
    ) -> f64 {
        if solver_iter <= 1 {
            self.reset();
        }
        let (zone_opt, var_opt) = match arg_max {
            Some((z, v)) => (Some(z), Some(v)),
            None => (None, None),
        };
        // `solver_support.f90:539-541` (`#260`): shift history BEFORE comparing.
        self.abs_max_corr2 = self.abs_max_corr1;
        self.abs_max_corr1 = raw_max_corr;
        self.max_zone2 = self.max_zone1;
        self.max_zone1 = zone_opt;
        self.max_var2 = self.max_var1;
        self.max_var1 = var_opt;
        if solver_iter < 3 {
            return raw_max_corr;
        }
        // `solver_support.f90:558-567` (`#260`): `raw_max_corr > self.abs_max_corr1`
        // is always false because `self.abs_max_corr1 == raw_max_corr`.
        if let Some((zone, var)) = arg_max {
            if raw_max_corr > tol_max_correction
                && raw_max_corr > self.abs_max_corr1
                && self.abs_max_corr1 > self.abs_max_corr2
                && Some(zone) == self.max_zone1
                && self.max_zone1 == self.max_zone2
                && Some(var) == self.max_var1
                && self.max_var1 == self.max_var2
            {
                return 1.0e99;
            }
        }
        raw_max_corr
    }
}

/// Outputs of `sizequ` (`star/private/solver_support.f90:185-313`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizequOut {
    /// `equ_norm`: mean weighted absolute residual.
    pub equ_norm: f64,
    /// `equ_max`: largest weighted absolute residual.
    pub equ_max: f64,
    /// 1-based zone of `equ_max` (`k_max`, `0` when no residual exceeds 0).
    pub k_max: usize,
    /// 1-based equation of `equ_max` (`j_max`, `0` when none).
    pub j_max: usize,
    /// `ierr`: `0`, `1` (a bad `equ` with `do_burn .or. do_mix`) or `-1` (a
    /// bad running sum otherwise).
    pub ierr: i32,
}

/// `sizequ` (`star/private/solver_support.f90:185-313`), with
/// `residual_weight = 1` (`star/private/solver_support.f90:126`) and `equ`
/// laid out zone-major (`equ[k*nvar + j]`, length `nz*nvar`).
///
/// # Errors
/// The `mesa_error` stops of `stop_for_bad_nums` and `solver_check_everything`
/// (`star/private/solver_support.f90:250-262`), and an explicit error where
/// the `solver_check_everything` trace would read `nameofequ(0)` (#1683).
pub fn sizequ(
    model: &StarModel,
    nvar: usize,
    equ: &[f64],
) -> Result<SizequOut, crate::controls::StarError> {
    use crate::controls::StarError;
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let mut out = SizequOut {
        equ_norm: 0.0,
        equ_max: 0.0,
        k_max: 0,
        j_max: 0,
        ierr: 0,
    };
    let c = &model.controls;
    let dbg = c.solver_check_everything;
    let layout = &model.layout;
    let nvar_hydro = nvar.min(layout.nvar_hydro);
    let nvar_chem = nvar - nvar_hydro;
    let nz = model.nz;
    if equ.len() < nz * nvar {
        return Err(StarError::InvalidInput(format!(
            "sizequ: equ has {} entries for nz*nvar = {}",
            equ.len(),
            nz * nvar
        )));
    }
    let names =
        || crate::state::star_utils_ext::model_var_and_equ_names(model).1;
    // 1-based skip indices, `0` for none (`:212-218`).
    let skip_eqn1 =
        if c.convergence_ignore_equl_residuals && layout.i_equ_l < nvar {
            layout.i_equ_l + 1
        } else {
            0
        };
    let skip_eqn2 = if c.convergence_ignore_alpha_rti_residuals {
        layout.i_dalpha_rti_dt.map_or(0, |i| i + 1)
    } else {
        0
    };
    let skip_eqn3 = 0_usize;
    let mut num_terms: i64 = 0;
    let mut sumequ = 0.0_f64;
    let nz_i = nz as i64;
    if c.do_burn || c.do_mix {
        // `:219-236`.
        num_terms += (nvar * nz) as i64;
        if skip_eqn1 > 0 {
            num_terms -= nz_i;
        }
        if skip_eqn2 > 0 {
            num_terms -= nz_i;
        }
        if skip_eqn3 > 0 {
            num_terms -= nz_i;
        }
        for k in 1..=nz {
            for j in 1..=nvar {
                if j == skip_eqn1 || j == skip_eqn2 || j == skip_eqn3 {
                    continue;
                }
                let e = equ[(k - 1) * nvar + (j - 1)];
                if !e.is_finite() {
                    out.ierr = 1;
                    return Ok(out);
                }
                let absq = e.abs();
                sumequ += absq;
                if absq > out.equ_max {
                    out.equ_max = absq;
                    out.j_max = j;
                    out.k_max = k;
                }
            }
        }
    } else {
        // `:237-271`.
        if skip_eqn1 == 0 && skip_eqn2 == 0 {
            num_terms += (nvar_hydro * nz) as i64;
        } else if skip_eqn1 > 0 && skip_eqn2 > 0 {
            num_terms += (nvar_hydro as i64 - 2) * nz_i;
        } else {
            num_terms += (nvar_hydro as i64 - 1) * nz_i;
        }
        for k in 1..=nz {
            for j in 1..=nvar_hydro {
                if j == skip_eqn1 || j == skip_eqn2 {
                    continue;
                }
                let e = equ[(k - 1) * nvar + (j - 1)];
                let absq = e.abs();
                sumequ += absq;
                if !sumequ.is_finite() {
                    let name = names().get(j - 1).cloned().unwrap_or_default();
                    if dbg {
                        println!(
                            "{}{:>12}{:>12}{}",
                            a55(&format!("{} sumequ", name.trim())),
                            j,
                            k,
                            d26_16(sumequ)
                        );
                        return Err(StarError::InvalidInput(String::from(
                            "mesa_error in sizequ: sizeq 1 \
                             (star/private/solver_support.f90:253)",
                        )));
                    }
                    out.ierr = -1;
                    if c.output.report_ierr {
                        println!(
                            "{}{:>12}{:>12}{}",
                            a55(&format!(
                                "bad equ(j,k)*s% residual_weight(j,k) {}",
                                name.trim()
                            )),
                            j,
                            k,
                            d26_16(e)
                        );
                    }
                    if c.stop_for_bad_nums {
                        return Err(
                            crate::solver::support::fatal_bad_num_error(
                                "sizequ",
                                "sizeq 2 (star/private/solver_support.f90:260)",
                            ),
                        );
                    }
                    return Ok(out);
                }
                if absq > out.equ_max {
                    out.equ_max = absq;
                    out.j_max = j;
                    out.k_max = k;
                }
            }
        }
    }
    if c.do_burn || c.do_mix {
        // `:273-286`: the chemistry terms again (#177).
        num_terms += (nvar_chem * nz) as i64;
        for k in 1..=nz {
            for j in nvar_hydro + 1..=nvar {
                let absq = equ[(k - 1) * nvar + (j - 1)].abs();
                sumequ += absq;
                if absq > out.equ_max {
                    out.equ_max = absq;
                    out.j_max = j;
                    out.k_max = k;
                }
            }
        }
    }
    // `:288`: integer `num_terms` converted to `real(dp)`.
    out.equ_norm = sumequ / (num_terms as f64);
    if dbg {
        // `:289-290`: `nameofequ(j_max)` with `j_max = 0` reads before the
        // array (#1683).
        if out.j_max == 0 {
            return Err(StarError::InvalidInput(String::from(
                "sizequ: solver_check_everything trace reads nameofequ(0) \
                 when no residual exceeds 0 (star/private/solver_support.f90:289-290, #1683)",
            )));
        }
        let all = names();
        println!(
            "{}{:>12}{:>12}{:>12}{}{}",
            a55(&format!(
                "{} sizequ equ_max norm",
                all.get(out.j_max - 1).map_or("", |n| n.trim())
            )),
            out.k_max,
            model.aux.solver_iter,
            model.model_number,
            d26_16(out.equ_max),
            d26_16(out.equ_norm)
        );
        // `dump_equ` (`:298-309`): format `3`, then a blank line per zone.
        for k in 1..=nz {
            for j in 1..=nvar {
                println!(
                    "{}{:>12}{:>12}{}",
                    a55(&format!(
                        "equ {}",
                        all.get(j - 1).map_or("", |n| n.trim())
                    )),
                    k,
                    model.aux.solver_iter,
                    d26_16(equ[(k - 1) * nvar + (j - 1)])
                );
            }
            println!();
        }
    }
    Ok(out)
}

/// Computes `(residual_norm, max_residual, arg_max_zone_equ)` with [`sizequ`]
/// (`star/private/solver_support.f90:185-313`). The location is the 0-based
/// `(zone, equation)` of `equ_max`, `None` when no residual exceeds 0. The
/// chemistry residuals count twice when `do_burn || do_mix` (#177).
///
/// # Errors
/// The errors of [`sizequ`], and [`crate::controls::StarError::ConvergenceFailure`]
/// where `sizequ` sets `ierr` (a bad residual, `:244-262`), for which
/// upstream leaves the norms unset (#1606).
pub fn compute_residual_norms_with_argmax(
    model: &StarModel,
    nvar: usize,
    equ: &[f64],
) -> Result<(f64, f64, Option<(usize, usize)>), crate::controls::StarError> {
    let sq = sizequ(model, nvar, equ)?;
    let loc =
        (sq.k_max > 0 && sq.j_max > 0).then(|| (sq.k_max - 1, sq.j_max - 1));
    if sq.ierr != 0 {
        return Err(crate::controls::StarError::ConvergenceFailure(format!(
            "sizequ: ierr = {} at 0-based (zone, equation) {loc:?} \
             (star/private/solver_support.f90:185-313)",
            sq.ierr
        )));
    }
    Ok((sq.equ_norm, sq.equ_max, loc))
}

/// Computes `(residual_norm, max_residual)` (`sizequ` in
/// `star/private/solver_support.f90:185-294`).
///
/// # Errors
/// As [`compute_residual_norms_with_argmax`].
pub fn compute_residual_norms(
    model: &StarModel,
    nvar: usize,
    equ: &[f64],
) -> Result<(f64, f64), crate::controls::StarError> {
    let (rn, mr, _) = compute_residual_norms_with_argmax(model, nvar, equ)?;
    Ok((rn, mr))
}

/// Outputs of `sizeB` (`star/private/solver_support.f90:316-617`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizeBOut {
    /// `max_correction`: the signed weighted correction `B(j,k)*correction_weight(j,k)`
    /// of largest magnitude, or `1d99` when the solve is flailing.
    pub max_correction: f64,
    /// `correction_norm`: `sum_corr/num_terms`. Not set when `ierr /= 0`
    /// (left at `0`).
    pub correction_norm: f64,
    /// 1-based zone of `max_correction` (`max_zone`, `0` when none).
    pub max_zone: usize,
    /// 1-based variable of `max_correction` (`max_var`, `0` when none).
    pub max_var: usize,
    /// `ierr`: `0` or `-1` (a bad correction or a bad sum).
    pub ierr: i32,
}

/// `correction_weight(j,k)` of `sizeB`: `1` as set by `eval_equations`
/// (`star/private/solver_support.f90:127`), replaced for `L`, `u`/`v` and `w`
/// when they are in the correction limits (`:343-379`). `None` for a skipped
/// variable (`skip1`-`skip5`, `i_alpha_RTI`; `:342-382, 405-411`). `j` is
/// 0-based.
fn size_b_weight(
    model: &StarModel,
    j: usize,
    k: usize,
) -> Result<Option<f64>, crate::controls::StarError> {
    const FRAC: f64 = 0.1;
    let c = &model.controls;
    let layout = &model.layout;
    if layout.i_hp == Some(j) || layout.i_alpha_rti == Some(j) {
        return Ok(None);
    }
    if j == layout.i_lum {
        if !c.include_l_in_correction_limits {
            return Ok(None);
        }
        // `s% L_start(1)` (`:346`) is set at the start of every step; outside
        // a step there is none to read, so that is an error, not a value.
        let Some(&l_start_1) = model.lum_start.first() else {
            return Err(crate::controls::StarError::InvalidInput(
                String::from(
                    "sizeB: include_L_in_correction_limits needs L_start(1), \
                 which is unset outside a step \
                 (star/private/solver_support.f90:343-346; #1606)",
                ),
            ));
        };
        return Ok(Some(1.0 / (FRAC * l_start_1 + model.lum[k].abs())));
    }
    if layout.i_u == Some(j) {
        if c.u_flag && c.include_u_in_correction_limits {
            return Ok(Some(
                1.0 / (FRAC * model.aux.csound_start[k] + model.u[k].abs()),
            ));
        }
        return Ok(None);
    }
    if layout.i_v == Some(j) {
        // `u_flag` and `v_flag` exclude each other, so `skip2 = i_v` unless
        // `v` is in the limits.
        if c.v_flag && c.include_v_in_correction_limits {
            return Ok(Some(
                1.0 / (FRAC * model.aux.csound_start[k] + model.v[k].abs()),
            ));
        }
        return Ok(None);
    }
    if layout.i_w == Some(j) {
        if !(c.rsp2_flag && c.include_w_in_correction_limits) {
            return Ok(None);
        }
        // `w(k)`, as packed into `xh(i_w,k)` (`star/private/hydro_vars.f90`).
        let w_k = model.aux.rsp.w[k];
        return Ok(Some(if w_k.abs() < 1.0 {
            0.0
        } else {
            1.0 / (1.0e3 + w_k.abs())
        }));
    }
    Ok(Some(1.0))
}

/// `sizeB` (`star/private/solver_support.f90:316-617`) on the scaled
/// correction `b` (`B`, zone-major `b[k*nvar + j]`, length `nz*nvar`).
/// Stores `max_abs_xa_corr(k)` in `model.aux.max_abs_xa_corr`. The flailing
/// history (`abs_max_corr1/2`, `max_var1/2`, `max_zone1/2`) is `tracker`.
///
/// # Errors
/// The `mesa_error` stops of `stop_for_bad_nums`
/// (`star/private/solver_support.f90:416-424, 476-481`).
pub fn size_b(
    model: &mut StarModel,
    nvar: usize,
    b: &[f64],
    x_scale: &[f64],
    tol_max_correction: f64,
    tracker: &mut FlailingTracker,
) -> Result<SizeBOut, crate::controls::StarError> {
    use crate::controls::StarError;
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let nz = model.nz;
    if b.len() < nz * nvar {
        return Err(StarError::InvalidInput(format!(
            "sizeB: B has {} entries for nz*nvar = {}",
            b.len(),
            nz * nvar
        )));
    }
    let nvar_hydro = nvar.min(model.layout.nvar_hydro);
    let species = model.species;
    let x_limit = model.controls.correction_xa_limit;
    let report = model.controls.output.report_ierr;
    let stop = model.controls.stop_for_bad_nums;
    let ignore_species = model.controls.ignore_species_in_max_correction;
    let burn_or_mix = model.controls.do_burn || model.controls.do_mix;
    let jmax = if burn_or_mix { nvar } else { nvar_hydro };
    let name = |model: &StarModel, j: usize| {
        crate::state::star_utils_ext::model_var_and_equ_names(model)
            .0
            .get(j)
            .cloned()
            .unwrap_or_default()
    };
    if jmax > nvar_hydro && model.xa_start.len() < nz * species {
        return Err(StarError::InvalidInput(String::from(
            "sizeB: xa_start is not set",
        )));
    }
    let xa_start =
        |model: &StarModel, i: usize, k: usize| model.xa_start[k * species + i];

    let mut out = SizeBOut {
        max_correction: 0.0,
        correction_norm: 0.0,
        max_zone: 0,
        max_var: 0,
        ierr: 0,
    };
    let mut num_terms: i64 = 0;
    let mut num_xa_terms: i64 = 0;
    let mut sum_corr = 0.0_f64;
    let mut sum_xa_corr = 0.0_f64;
    let mut max_abs_correction = 0.0_f64;
    let mut found_bad_num = false;
    let mut found_nan = false;
    let mut max_abs_xa_corr = std::mem::take(&mut model.aux.max_abs_xa_corr);
    max_abs_xa_corr.resize(nz, 0.0);

    'cell_loop: for k in 0..nz {
        let mut max_abs_corr_for_k = 0.0_f64;
        let mut max_abs_xa_corr_for_k = 0.0_f64;
        for j in 0..jmax {
            let Some(w) = size_b_weight(model, j, k)? else {
                continue;
            };
            let bw = b[k * nvar + j] * w;
            // `check_for_bad_nums` (`:412-427`).
            if !bw.is_finite() {
                found_bad_num = true;
                if report {
                    println!(
                        "{}{:>12}{}",
                        fortran_a(
                            &format!(
                                "sizeB: bad num for correction {:<80}",
                                name(model, j)
                            ),
                            55
                        ),
                        k + 1,
                        d26_16(bw)
                    );
                }
                if stop {
                    println!(
                        "{}{:>12}{:>12}{}",
                        fortran_a(
                            &format!(
                                "{:<80} B(j,k)*s% correction_weight(j,k)",
                                name(model, j)
                            ),
                            55
                        ),
                        j + 1,
                        k + 1,
                        d26_16(bw)
                    );
                    model.aux.max_abs_xa_corr = max_abs_xa_corr;
                    return Err(crate::solver::support::fatal_bad_num_error(
                        "sizeB",
                        "star/private/solver_support.f90:423",
                    ));
                }
                out.max_zone = k + 1;
                out.max_var = j + 1;
                break 'cell_loop;
            }
            if j >= nvar_hydro && xa_start(model, j - nvar_hydro, k) < x_limit {
                continue;
            }
            let abs_corr = bw.abs();
            if !abs_corr.is_finite() {
                found_bad_num = true;
                if report {
                    println!(
                        "{}{:>12}{:>12}{}",
                        a55("B(j,k)*s% correction_weight(j,k)"),
                        j + 1,
                        k + 1,
                        d26_16(bw)
                    );
                }
                if stop {
                    found_nan = true;
                }
            }
            let counts = !(j >= nvar_hydro && ignore_species);
            if abs_corr > max_abs_corr_for_k && counts {
                max_abs_corr_for_k = abs_corr;
            }
            if abs_corr > max_abs_correction && counts {
                out.max_correction = bw;
                max_abs_correction = abs_corr;
                out.max_zone = k + 1;
                out.max_var = j + 1;
            }
            if j >= nvar_hydro {
                num_xa_terms += 1;
                sum_xa_corr += abs_corr;
                if abs_corr > max_abs_xa_corr_for_k {
                    max_abs_xa_corr_for_k = abs_corr;
                }
            } else {
                num_terms += 1;
                sum_corr += abs_corr;
            }
        }
        // `num_xa_terms` and `sum_xa_corr` are not reset per cell (`:452-455`,
        // #251).
        if num_xa_terms > 0 {
            num_terms += 1;
            sum_corr += sum_xa_corr / (num_xa_terms as f64);
        }
        if burn_or_mix {
            // `species_loop` (`:456-497`): the species again (#251).
            for j in nvar_hydro..nvar {
                let i = j - model.layout.nvar_hydro;
                // `correction_weight(j,k) = 1` for species (`:127`).
                let bw = b[k * nvar + j] * 1.0;
                if !bw.is_finite() {
                    found_bad_num = true;
                    if report {
                        println!(
                            "{}{:>12}{:>12}{}",
                            a55("chem B(j,k)*s% correction_weight(j,k)"),
                            j + 1,
                            k + 1,
                            d26_16(bw)
                        );
                    }
                    if stop {
                        println!(
                            "{}{:>12}{:>12}{}",
                            a55("chem B(j,k)*s% correction_weight(j,k)"),
                            j + 1,
                            k + 1,
                            d26_16(bw)
                        );
                        model.aux.max_abs_xa_corr = max_abs_xa_corr;
                        return Err(
                            crate::solver::support::fatal_bad_num_error(
                                "sizeB",
                                "star/private/solver_support.f90:470",
                            ),
                        );
                    }
                }
                if xa_start(model, i, k) >= x_limit {
                    let abs_corr = bw.abs();
                    if !ignore_species {
                        if abs_corr > max_abs_corr_for_k {
                            max_abs_corr_for_k = abs_corr;
                        }
                        if abs_corr > max_abs_correction {
                            max_abs_correction = abs_corr;
                            out.max_correction = bw;
                            out.max_zone = k + 1;
                            out.max_var = j + 1;
                        }
                    }
                    sum_corr += abs_corr;
                    num_terms += 1;
                }
            }
        }
        max_abs_xa_corr[k] = max_abs_xa_corr_for_k;
    }
    model.aux.max_abs_xa_corr = max_abs_xa_corr;

    // `:499-506`.
    if found_bad_num {
        out.ierr = -1;
        if found_nan && stop {
            println!(" found bad num");
            return Err(crate::solver::support::fatal_bad_num_error(
                "sizeB",
                "star/private/solver_support.f90:503",
            ));
        }
        return Ok(out);
    }
    // `:508-516`.
    if !sum_corr.is_finite() {
        out.ierr = -1;
        if stop {
            if report {
                println!(" sum_corr {sum_corr}");
            }
            return Err(crate::solver::support::fatal_bad_num_error(
                "sizeB",
                "star/private/solver_support.f90:512",
            ));
        }
        return Ok(out);
    }
    // `:518`: integer `num_terms` converted to `real(dp)`.
    out.correction_norm = sum_corr / (num_terms as f64);
    if model.controls.solver_show_correction_info {
        println!(
            "{}",
            size_b_show_stuff(model, nvar_hydro, b, x_scale, nvar, &out)?
        );
    }
    // `:537-541`.
    let abs_corr = max_abs_correction;
    tracker.shift(abs_corr, out.max_zone, out.max_var);
    // `:545-554`.
    if !out.max_correction.is_finite() {
        out.ierr = -1;
        if stop {
            if report {
                println!(" max_correction {}", out.max_correction);
            }
            return Err(crate::solver::support::fatal_bad_num_error(
                "sizeB",
                "star/private/solver_support.f90:549",
            ));
        }
        return Ok(out);
    }
    // `:556-567`: never true, since `abs_max_corr1 = abs_corr` (#260).
    if model.aux.solver_iter < 3 {
        return Ok(out);
    }
    if tracker.flailing(abs_corr, tol_max_correction, out.max_zone, out.max_var)
    {
        if model.controls.solver_show_correction_info {
            println!(" give up because diverging");
        }
        out.max_correction = 1.0e99;
    }
    Ok(out)
}

/// Fortran `Ew.d` without a scale factor (`0.ddddE+ee`; three exponent
/// digits without the letter past 99), as `gfortran` writes it.
pub(crate) fn fortran_e(v: f64, w: usize, d: usize) -> String {
    if let Some(s) = fortran_infnan(v, w) {
        return s;
    }
    let body = {
        // `-fno-sign-zero` (`utils/makefile_header:132`): no sign on zero.
        let sign = if v < 0.0 { "-" } else { "" };
        let (digits, f_exp) = if v == 0.0 {
            ("0".repeat(d), 0_i64)
        } else {
            let s = format!("{:.*e}", d - 1, v.abs());
            let (mant, e) = s.split_once('e').unwrap_or((s.as_str(), "0"));
            let exp: i64 = e.parse().unwrap_or(0);
            (mant.chars().filter(|&c| c != '.').collect(), exp + 1)
        };
        let es = if f_exp < 0 { '-' } else { '+' };
        let ea = f_exp.unsigned_abs();
        if ea > 99 {
            format!("{sign}0.{digits}{es}{ea:03}")
        } else {
            format!("{sign}0.{digits}E{es}{ea:02}")
        }
    };
    if body.len() > w {
        "*".repeat(w)
    } else {
        format!("{body:>w$}")
    }
}

/// A non-finite value in a numeric edit descriptor of width `w`, as the
/// MESA SDK `gfortran` 15.2.0 writes it (measured): `NaN`; `Inf` below width
/// 8 and `Infinity` from 8 (`-Inf` from width 4, `-Infinity` from 9);
/// asterisks when even the short form does not fit. `None` for a finite
/// value.
pub(crate) fn fortran_infnan(v: f64, w: usize) -> Option<String> {
    if v.is_finite() {
        return None;
    }
    let body = if v.is_nan() {
        "NaN"
    } else if v > 0.0 {
        if w >= 8 {
            "Infinity"
        } else {
            "Inf"
        }
    } else if w >= 9 {
        "-Infinity"
    } else {
        "-Inf"
    };
    Some(if body.len() > w {
        "*".repeat(w)
    } else {
        format!("{body:>w$}")
    })
}

/// Fortran `Aw` output: right-justified, or the leftmost `w` characters.
pub(crate) fn fortran_a(s: &str, w: usize) -> String {
    if s.len() > w {
        s[..w].to_string()
    } else {
        format!("{s:>w$}")
    }
}

/// The `show_stuff` lines of `sizeB` (`star/private/solver_support.f90:570-600`):
/// a header at `solver_iter == 1`, then the variable and zone of the largest
/// correction.
///
/// # Errors
/// An explicit error when `max_zone = 0` or `max_var = 0`: upstream then reads
/// `B(0,0)` (#1683).
fn size_b_show_stuff(
    model: &StarModel,
    nvar_hydro: usize,
    b: &[f64],
    x_scale: &[f64],
    nvar: usize,
    out: &SizeBOut,
) -> Result<String, crate::controls::StarError> {
    use std::fmt::Write as _;
    let mut text = String::new();
    if model.aux.solver_iter == 1 {
        text.push('\n');
        for h in ["model", "iter", "var", "zone"] {
            text.push_str(&fortran_a(h, 7));
        }
        for h in [
            "corr norm",
            "max corr",
            "xscale",
            "dx",
            "new-prev",
            "new",
            "prev",
            "mass loc",
            "log dt/yr",
            "lgE",
            "lgT",
            "lgRho",
        ] {
            text.push_str(&fortran_a(h, 16));
        }
        text.push('\n');
    }
    if out.max_zone == 0 || out.max_var == 0 {
        return Err(crate::controls::StarError::InvalidInput(String::from(
            "sizeB: solver_show_correction_info with no correction above 0 \
             reads B(0,0) (star/private/solver_support.f90:582-591, #1683)",
        )));
    }
    let k = out.max_zone - 1;
    let j = out.max_var - 1;
    let prev = if j >= nvar_hydro {
        model.xa_start[k * model.species + (j - nvar_hydro)]
    } else {
        model.xh_start[k * model.layout.nvar_hydro + j]
    };
    let bw = b[k * nvar + j] * size_b_weight(model, j, k)?.unwrap_or(1.0);
    let xs = x_scale[k * nvar + j];
    let dx = bw * xs;
    let new = prev + dx;
    let name = crate::state::star_utils_ext::model_var_and_equ_names(model)
        .0
        .get(j)
        .cloned()
        .unwrap_or_default();
    let ln10 = spyres_const::LN10;
    let _ = write!(
        text,
        "{:>7}{:>7}{}{:>7}",
        model.model_number,
        model.aux.solver_iter,
        fortran_a(name.trim(), 7),
        k + 1
    );
    for v in [
        out.correction_norm,
        bw,
        xs,
        dx,
        new - prev,
        new,
        prev,
        model.m[k] / spyres_const::M_SUN,
        spyres_math::log10(model.dt / spyres_const::SECYER),
        model.ln_e[k] / ln10,
        model.ln_t[k] / ln10,
        model.lnd[k] / ln10,
    ] {
        text.push_str(&fortran_e(v, 16, 8));
    }
    Ok(text)
}

/// Computes `(correction_norm, max_correction, arg_max_zone_var)` with full
/// upstream `sizeB` variable weighting, species filtering, and optional
/// 3-iteration flailing detection (`star/private/solver_support.f90:316-568`).
///
/// Note that `dx_scaled` (`B` in upstream MESA) is already scaled by
/// `1 / x_scale` (`solver_dx = B * x_scale`); upstream `sizeB` multiplies `B`
/// by `correction_weight` without multiplying by `x_scale`
/// (`solver_support.f90:366-384, 428`).
///
/// # Errors
/// As [`compute_model_correction_norms_in_solver`].
pub fn compute_model_correction_norms_with_argmax(
    model: &StarModel,
    nz: usize,
    nvar: usize,
    dx_scaled: &[f64],
    _x_scale: &[f64],
) -> Result<(f64, f64, Option<(usize, usize)>), crate::controls::StarError> {
    compute_model_correction_norms_in_solver(model, nz, nvar, dx_scaled, None)
}

/// `(correction_norm, |max_correction|, arg_max_zone_var)` from [`size_b`]
/// on a copy of `model` (`star/private/solver_support.f90:316-617`), for
/// callers outside the Newton loop. The location is 0-based, `None` when no
/// correction exceeds 0. `flailing` supplies `(solver_iter, tol_max_correction,
/// tracker)`. The `solver_show_correction_info` lines are not written.
///
/// # Errors
/// The errors of [`size_b`], and
/// [`crate::controls::StarError::ConvergenceFailure`] where `sizeB` sets
/// `ierr` (a bad correction or a bad sum, `:412-427, 474-490`), for which
/// upstream's `correction_norm` is not set (#1606).
pub fn compute_model_correction_norms_in_solver(
    model: &StarModel,
    nz: usize,
    nvar: usize,
    dx_scaled: &[f64],
    flailing: Option<(usize, f64, &mut FlailingTracker)>,
) -> Result<(f64, f64, Option<(usize, usize)>), crate::controls::StarError> {
    let mut m = model.clone();
    m.nz = nz;
    m.with_internal_controls_diff(
        "solver_norms:solver_show_correction_info",
        "star/private/star_newton.f90",
        |c| c.solver_show_correction_info = false,
    );
    let mut local = FlailingTracker::default();
    let (tol, tracker) = match flailing {
        Some((iter, tol, tracker)) => {
            m.aux.solver_iter = iter;
            (tol, tracker)
        }
        None => (f64::INFINITY, &mut local),
    };
    let sb = size_b(&mut m, nvar, dx_scaled, &[], tol, tracker)?;
    let loc = (sb.max_zone > 0 && sb.max_var > 0)
        .then(|| (sb.max_zone - 1, sb.max_var - 1));
    if sb.ierr != 0 {
        return Err(crate::controls::StarError::ConvergenceFailure(format!(
            "sizeB: ierr = {} at 0-based (zone, variable) {loc:?} \
             (star/private/solver_support.f90:316-617)",
            sb.ierr
        )));
    }
    Ok((sb.correction_norm, sb.max_correction.abs(), loc))
}

/// Computes `(correction_norm, max_correction)` with full upstream `sizeB`
/// per-variable and species filtering (`star/private/solver_support.f90:316-568`).
///
/// # Errors
/// As [`compute_model_correction_norms_in_solver`].
pub fn compute_model_correction_norms(
    model: &StarModel,
    nz: usize,
    nvar: usize,
    dx_scaled: &[f64],
    x_scale: &[f64],
) -> Result<(f64, f64), crate::controls::StarError> {
    let (cn, mc, _) = compute_model_correction_norms_with_argmax(
        model, nz, nvar, dx_scaled, x_scale,
    )?;
    Ok((cn, mc))
}

/// Selects `(tol_correction_norm, tol_max_correction)` using peak temperature
/// relaxation (`set_tol_correction` in `star/private/struct_burn_mix.f90:467-483`
/// and `relax.f90:4002-4005`).
#[must_use]
pub fn active_correction_tolerances(model: &StarModel) -> (f64, f64) {
    let c = &model.controls;
    // `set_tol_correction(s, maxval(s% T(1:s% nz)), ...)`
    // (`star/private/struct_burn_mix.f90:146-147, 467-483`). While relaxing,
    // `do_internal_evolve` has already copied any nonzero
    // `relax_tol_correction_norm` and `relax_tol_max_correction` into
    // `tol_correction_norm` and `tol_max_correction`
    // (`star/private/relax.f90:4002-4005`).
    // `struct_burn_mix.o:290a`: `maxsd %xmm0, %xmm1` (`dst = elem`, `src = acc`).
    let t_max = crate::evolve::timestep::maxval_mesa(&model.t[..model.nz]);
    if t_max >= c.tol_correction_extreme_t_limit {
        (
            c.tol_correction_norm_extreme_t,
            c.tol_max_correction_extreme_t,
        )
    } else if t_max >= c.tol_correction_high_t_limit {
        (c.tol_correction_norm_high_t, c.tol_max_correction_high_t)
    } else {
        (c.tol_correction_norm, c.tol_max_correction)
    }
}

/// Determines the active gold tolerance level (`0`, `1`, or `2`,
/// `star/private/struct_burn_mix.f90:514-537`).
#[must_use]
pub fn active_gold_level(model: &StarModel) -> u8 {
    let c = &model.controls;
    if model.aux.doing_relax {
        if !c.relax_use_gold_tolerances {
            return 0;
        }
        let max_t_lim = if c.relax_maxt_for_gold_tolerances > 0.0 {
            c.relax_maxt_for_gold_tolerances
        } else {
            c.max_t_for_gold_tolerances
        };
        if max_t_lim > 0.0 {
            let max_lnt = model
                .ln_t
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |acc, x| f_max_mesa(x, acc));
            if max_lnt.is_finite() && spyres_math::exp(max_lnt) > max_t_lim {
                return 0;
            }
        }
        return 1;
    }

    let mnum = model.model_number as isize;
    let init_offset = model.init_model_number.max(0);
    let gold2_on = (c.use_gold2_tolerances
        && c.steps_before_use_gold2_tolerances < 0)
        || (c.steps_before_use_gold2_tolerances >= 0
            && mnum > c.steps_before_use_gold2_tolerances + init_offset);
    if gold2_on {
        return 2;
    }

    let gold1_on = (c.use_gold_tolerances
        && c.steps_before_use_gold_tolerances < 0)
        || (c.steps_before_use_gold_tolerances >= 0
            && mnum > c.steps_before_use_gold_tolerances + init_offset);
    if gold1_on {
        if c.max_t_for_gold_tolerances > 0.0 {
            let max_lnt = model
                .ln_t
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |acc, x| f_max_mesa(x, acc));
            if max_lnt.is_finite()
                && spyres_math::exp(max_lnt) > c.max_t_for_gold_tolerances
            {
                return 0;
            }
        }
        return 1;
    }
    0
}

/// Computes `max_tries` for the current solve (`star/private/star_solver.f90:285-297`).
#[must_use]
pub fn active_max_tries(model: &StarModel) -> usize {
    let c = &model.controls;
    if model.doing_first_model_of_run {
        c.max_tries1
    } else if model.step_retry_cnt > 20 {
        c.max_tries_after_20_retries
    } else if model.step_retry_cnt > 10 {
        c.max_tries_after_10_retries
    } else if model.step_retry_cnt > 5 {
        c.max_tries_after_5_retries
    } else if model.step_retry_cnt > 0 {
        c.max_tries_for_retry
    } else {
        c.solver_max_tries_before_reject
    }
}

/// Returns `(tol_residual_norm, tol_max_residual)` for `iter` (1-based) and a
/// fixed `gold_level` (`star_solver.f90:196-236, 309-322`).
#[must_use]
pub fn active_residual_tolerances_with_gold(
    c: &crate::controls::StarControls,
    doing_relax: bool,
    level: u8,
    iter: usize,
) -> (f64, f64) {
    let (it2, it3, rn1, mr1, rn2, mr2, rn3, mr3) =
        residual_tolerance_schedule(c, doing_relax, level);
    if iter >= it2 {
        if iter < it3 {
            (rn2, mr2)
        } else {
            (rn3, mr3)
        }
    } else {
        (rn1, mr1)
    }
}

/// The residual tolerance schedule of `do_solver_work`
/// (`star_solver.f90:196-236`): `(iter_for_resid_tol2, iter_for_resid_tol3,
/// tol_residual_norm1, tol_max_residual1, tol_residual_norm2,
/// tol_max_residual2, tol_residual_norm3, tol_max_residual3)`.
#[must_use]
pub fn residual_tolerance_schedule(
    c: &crate::controls::StarControls,
    doing_relax: bool,
    level: u8,
) -> (usize, usize, f64, f64, f64, f64, f64, f64) {
    match level {
        2 => (
            c.gold2_iter_for_resid_tol2,
            c.gold2_iter_for_resid_tol3,
            c.gold2_tol_residual_norm1,
            c.gold2_tol_max_residual1,
            c.gold2_tol_residual_norm2,
            c.gold2_tol_max_residual2,
            c.gold2_tol_residual_norm3,
            c.gold2_tol_max_residual3,
        ),
        1 => (
            c.gold_iter_for_resid_tol2,
            c.gold_iter_for_resid_tol3,
            c.gold_tol_residual_norm1,
            c.gold_tol_max_residual1,
            c.gold_tol_residual_norm2,
            c.gold_tol_max_residual2,
            c.gold_tol_residual_norm3,
            c.gold_tol_max_residual3,
        ),
        _ if doing_relax => (
            if c.relax_iter_for_resid_tol2 == 0 {
                c.iter_for_resid_tol2
            } else {
                c.relax_iter_for_resid_tol2
            },
            if c.relax_iter_for_resid_tol3 == 0 {
                c.iter_for_resid_tol3
            } else {
                c.relax_iter_for_resid_tol3
            },
            if c.relax_tol_residual_norm1 == 0.0 {
                c.tol_residual_norm1
            } else {
                c.relax_tol_residual_norm1
            },
            if c.relax_tol_max_residual1 == 0.0 {
                c.tol_max_residual1
            } else {
                c.relax_tol_max_residual1
            },
            if c.relax_tol_residual_norm2 == 0.0 {
                c.tol_residual_norm2
            } else {
                c.relax_tol_residual_norm2
            },
            if c.relax_tol_max_residual2 == 0.0 {
                c.tol_max_residual2
            } else {
                c.relax_tol_max_residual2
            },
            if c.relax_tol_residual_norm3 == 0.0 {
                c.tol_residual_norm3
            } else {
                c.relax_tol_residual_norm3
            },
            if c.relax_tol_max_residual3 == 0.0 {
                c.tol_max_residual3
            } else {
                c.relax_tol_max_residual3
            },
        ),
        _ => (
            c.iter_for_resid_tol2,
            c.iter_for_resid_tol3,
            c.tol_residual_norm1,
            c.tol_max_residual1,
            c.tol_residual_norm2,
            c.tol_max_residual2,
            c.tol_residual_norm3,
            c.tol_max_residual3,
        ),
    }
}

/// Returns `(tol_residual_norm, tol_max_residual, tol_correction_norm, tol_max_correction)`
/// for `iter` (1-based) using the 3-stage `gold2` / `gold` / standard tolerance
/// schedule (`star_solver.f90:196-236, 309-322` and `struct_burn_mix.f90:467-537`).
#[must_use]
pub fn active_solver_tolerances(
    model: &StarModel,
    iter: usize,
) -> (f64, f64, f64, f64) {
    let (tol_corr_norm, tol_max_corr) = active_correction_tolerances(model);
    let level = active_gold_level(model);
    let (tol_rn, tol_mr) = active_residual_tolerances_with_gold(
        &model.controls,
        model.aux.doing_relax,
        level,
        iter,
    );
    (tol_rn, tol_mr, tol_corr_norm, tol_max_corr)
}
