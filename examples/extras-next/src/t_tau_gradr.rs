// SPDX-License-Identifier: GPL-3.0-or-later
//! `T_tau_gradr`'s extras (`#2225`): each model checks the temperature of
//! the faces above `tau = 0.1` against the `T(tau)` relation, and every
//! tenth model moves to the next relation
//! (`src/run_star_extras.f90:100-149`).

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StepAction, StepEdit,
};
use spyres_next_star::surface::TTauRelation;

use crate::stops::real;
use crate::CaseValues;

const T_TAU_GRADR: Declaration = Declaration {
    extras_sha256:
        "415d28efd8dc9fc45ec9a5561742f3093a19c40ad4701b8fe090d0930a8f99d1",
    controls: &[ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("check_model"),
        reads: "src/run_star_extras.f90:127,128",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "'T_rms larger than target' message printed by extras_check_model \
         (src/run_star_extras.f90:128)",
        "'all values are within tolerance' message printed by \
         extras_after_evolve (src/run_star_extras.f90:83)",
    ],
};

/// The case's own `q(tau)` of each relation
/// (`src/run_star_extras.f90:220-246`), which for `Trampedach_solar` is
/// a fit of its own, not the atmosphere module's.
pub(crate) fn q(relation: TTauRelation, tau: f64) -> f64 {
    match relation {
        TTauRelation::Eddington => 2.0 / 3.0,
        TTauRelation::SolarHopf => {
            1.0361
                - 0.3134 * Exact::exp(-2.447_999_95 * tau)
                - 0.295_899_99 * Exact::exp(-30.0 * tau)
        }
        TTauRelation::KrishnaSwamy => {
            1.39 - 0.815 * Exact::exp(-2.54 * tau)
                - 0.025 * Exact::exp(-30.0 * tau)
        }
        TTauRelation::TrampedachSolar => {
            let x = Exact::log10(tau);
            0.688_730_200_592_965_6
                + 0.066_869_786_083_344_9 * (x - 0.114_874_290_276_943_3)
                + 0.765_785_689_340_246_6
                    * Exact::exp(
                        (x - 0.926_212_649_769_125) / 0.765_785_689_340_246_6,
                    )
        }
    }
}

/// The next relation of the cycle (`src/run_star_extras.f90:132-146`).
pub(crate) fn next(relation: TTauRelation) -> TTauRelation {
    match relation {
        TTauRelation::Eddington => TTauRelation::SolarHopf,
        TTauRelation::SolarHopf => TTauRelation::KrishnaSwamy,
        TTauRelation::KrishnaSwamy => TTauRelation::TrampedachSolar,
        TTauRelation::TrampedachSolar => TTauRelation::Eddington,
    }
}

/// `T_tau_gradr`'s `extras_check_model` and `extras_after_evolve`.
///
/// Each accepted model forms `T_rms`, the root-mean-square difference
/// between the face temperatures `T_face` (interpolated in `ln T` with
/// `dq` weights) and `Teff (3/4 (tau + q(tau)))^(1/4)`, over faces 2 on
/// until the first with `tau > 0.1`, and records a failure when it
/// exceeds `x_ctrl(1)` (K); upstream only prints the result
/// (`:113-130`, `:83`), so the run carries on. Every model whose number
/// is a multiple of 10 moves the run to the next relation for the next
/// step (`:132-146`).
///
/// Differences from upstream: `dq` is the cell mass (the ratio is the
/// same up to rounding), and `Teff` and `tau` are formed on the accepted
/// state's opacities, where MESA keeps those of the last iterate.
#[derive(Debug, Clone)]
pub struct TTauGradr {
    target: f64,
    relation: TTauRelation,
    tau_factor: f64,
    /// MESA's `tau_base`, the starting relation's
    /// ([`spyres_next_star::surface::TTau::tau_base`]).
    tau_base: f64,
    /// `T_rms` of each accepted model (K), with its relation.
    pub t_rms: Vec<(u64, TTauRelation, f64)>,
    /// `failed`: some model's `T_rms` above `x_ctrl(1)`.
    pub failed: bool,
}

pub(crate) fn text(values: &dyn CaseValues, name: &str) -> Option<String> {
    values
        .value(name)
        .filter(|v| v != "(default)" && v != "(unset)")
        .map(|v| v.trim().trim_matches(|c| c == '\'' || c == '"').to_owned())
}

impl TTauGradr {
    /// The values of the case.
    ///
    /// # Errors
    /// When `x_ctrl(1)` or the `tau_factor` cannot be parsed, or the
    /// relation is not one of MESA's four.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let relation = match text(values, "atm_t_tau_relation") {
            None => TTauRelation::Eddington,
            Some(n) => TTauRelation::from_mesa(&n).ok_or_else(|| {
                format!("atm_T_tau_relation {n} is not known")
            })?,
        };
        let on = |n: &str| {
            text(values, n).is_some_and(|v| {
                matches!(
                    v.to_ascii_lowercase().as_str(),
                    ".true." | "t" | "true"
                )
            })
        };
        let tau_factor = if on("set_tau_factor") || on("set_initial_tau_factor")
        {
            real(values, "set_to_this_tau_factor")?
        } else {
            1.0
        };
        let target = match values.value("x_ctrl(1)") {
            None => 0.0,
            Some(v) if v == "(default)" || v == "(unset)" => 0.0,
            Some(_) => real(values, "x_ctrl(1)")?,
        };
        Ok(Self {
            target,
            relation,
            tau_factor,
            tau_base: relation.tau_base(),
            t_rms: Vec::new(),
            failed: false,
        })
    }
}

impl StarHooks for TTauGradr {
    fn declaration(&self) -> &Declaration {
        &T_TAU_GRADR
    }

    fn sets_live(&self) -> bool {
        true
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let s = view.state;
        let kap = &view.derived.kap.kap.val;
        let tau = spyres_next_star::photosphere::tau::<Exact>(
            s,
            kap,
            (self.tau_factor, self.tau_base),
        )?;
        let teff = spyres_next_star::photosphere::teff::<Exact>(
            s,
            kap,
            (self.tau_factor, self.tau_base),
        );
        let (mut sum, mut n) = (0.0, 0_u32);
        for k in 1..s.n_zones() {
            let (dq0, dq1) = (s.dm[k - 1], s.dm[k]);
            let t_face = Exact::exp(
                (dq0 * s.ln_t[k] + dq1 * s.ln_t[k - 1]) / (dq0 + dq1),
            );
            let t_check = teff
                * Exact::pow(0.75 * (tau[k] + q(self.relation, tau[k])), 0.25);
            sum += (t_face - t_check) * (t_face - t_check);
            n += 1;
            if tau[k] > 0.1 {
                break;
            }
        }
        let t_rms = Exact::sqrt(sum / f64::from(n.max(1)));
        self.t_rms.push((s.model_number, self.relation, t_rms));
        if t_rms > self.target {
            self.failed = true;
        }
        Ok(StepAction::Continue)
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        if !view.state.model_number.is_multiple_of(10) {
            return Ok(StepEdit::default());
        }
        self.relation = next(self.relation);
        Ok(StepEdit {
            t_tau_relation: Some(self.relation),
            ..StepEdit::default()
        })
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let _ = view;
        Ok(Some(check_summary(&self.t_rms, self.target, self.failed)?))
    }
}

/// Formats the `T_tau_gradr` verdict under the strict check rule: prints
/// `(number checked, value, limit, GOOD|BAD)`, treats `0` checked as `BAD`,
/// and returns `Err` on `BAD` so the run exits non-zero.
fn check_summary(
    records: &[(u64, TTauRelation, f64)],
    target: f64,
    failed: bool,
) -> Result<Ending, String> {
    let checked = records.len();
    let worst = records.iter().map(|r| r.2).fold(0.0, f64::max);
    let is_bad = checked == 0 || failed || worst > target || !worst.is_finite();
    let verdict = if is_bad { "BAD" } else { "GOOD" };
    let msg = format!(
        "T_tau_gradr: {checked} checked, worst T_rms {worst:.6} K, \
         limit {target} K, {verdict}"
    );
    eprintln!("{msg}");
    Ok(Ending {
        values: vec![("checked", checked as f64), ("worst_t_rms_k", worst)],
        lines: vec![msg],
        verdict: if is_bad {
            CheckVerdict::Failed
        } else {
            CheckVerdict::Passed
        },
    })
}

#[cfg(test)]
mod tests {
    use super::check_summary;
    use spyres_next_star::hooks::CheckVerdict;
    use spyres_next_star::surface::TTauRelation;

    #[test]
    fn check_summary_reports_good_bad_and_zero_checked_as_bad() {
        let zero = check_summary(&[], 1.0, false).expect("ending");
        assert_eq!(zero.verdict, CheckVerdict::Failed);
        assert!(zero.lines[0].contains("0 checked"), "{}", zero.lines[0]);
        assert!(zero.lines[0].contains("BAD"), "{}", zero.lines[0]);

        let ok =
            check_summary(&[(10, TTauRelation::Eddington, 0.2)], 1.0, false)
                .expect("within limit");
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        assert!(ok.lines[0].contains("1 checked"), "{}", ok.lines[0]);
        assert!(ok.lines[0].contains("GOOD"), "{}", ok.lines[0]);

        let bad =
            check_summary(&[(10, TTauRelation::Eddington, 2.0)], 1.0, true)
                .expect("ending");
        assert_eq!(bad.verdict, CheckVerdict::Failed);
        assert!(bad.lines[0].contains("1 checked"), "{}", bad.lines[0]);
        assert!(bad.lines[0].contains("BAD"), "{}", bad.lines[0]);
    }
}
