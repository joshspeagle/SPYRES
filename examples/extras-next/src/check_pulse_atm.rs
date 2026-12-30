// SPDX-License-Identifier: GPL-3.0-or-later
//! `check_pulse_atm`'s extras (`#2225`): every fifth model forms the
//! pulsation data with the atmosphere added, checks its temperatures
//! above `tau = 0.1` against the `T(tau)` relation and moves to the next
//! relation; every twentieth model moves to the next opacity choice
//! (`src/run_star_extras.f90:100-226`).

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StepAction, StepEdit,
};
use spyres_next_star::pulse_atm::AtmBuild;
use spyres_next_star::surface::{TTauOpacity, TTauRelation};

use crate::t_tau_gradr::{next, q, text};
use crate::CaseValues;

const CHECK_PULSE_ATM: Declaration = Declaration {
    extras_sha256:
        "dc5d899005677ec4e247645278410e0c2ea73f94206ff8b371e80412a037a7db",
    controls: &[ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("check_model"),
        reads: "src/run_star_extras.f90:189,190",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "pulsation data file check.fgong written by extras_check_model \
         (src/run_star_extras.f90:124-132); the hook forms the columns it \
         reads in memory",
        "'T_rms larger than target' message printed by extras_check_model \
         (src/run_star_extras.f90:190)",
        "'all values are within tolerance' message printed by \
         extras_after_evolve (src/run_star_extras.f90:83)",
        "profile column T_check (src/run_star_extras.f90:250-280)",
    ],
};

/// The FGONG file's number format, `1P5E16.9` (`pulse_fgong.f90`,
/// `write_fgong_data`): the case reads its values back from the file.
fn as_written(v: f64) -> f64 {
    format!("{v:.9E}").parse().unwrap_or(v)
}

/// The next opacity choice of the cycle (`src/run_star_extras.f90:211-223`).
fn next_opacity(
    o: TTauOpacity,
    iterated: TTauOpacity,
    varying: TTauOpacity,
) -> TTauOpacity {
    match o {
        TTauOpacity::Fixed => iterated,
        TTauOpacity::Iterated { .. } => varying,
        TTauOpacity::Varying { .. } => TTauOpacity::Fixed,
    }
}

/// `check_pulse_atm`'s `extras_check_model` and `extras_after_evolve`.
///
/// Every model whose number is a multiple of 5 forms the pulsation data
/// with the atmosphere ([`spyres_next_star::pulse_atm`]), rounded as the
/// file holds it, and its `T_rms`: the root-mean-square difference
/// between each point's temperature and `Teff (3/4 (tau + q(tau)))^(1/4)`
/// from the outermost point on, with `tau` from `atm_build_tau_outer`
/// accumulated as `<rho><kap> dr`, until the first `tau > 0.1`; a `T_rms`
/// above `x_ctrl(1)` (K) records a failure, which upstream only prints
/// (`:166-192`, `:83`). Such a model then moves to the next relation, and
/// every multiple of 20 to the next opacity choice, for the next step
/// (`:194-223`).
#[derive(Debug, Clone)]
pub struct CheckPulseAtm {
    target: f64,
    build: AtmBuild,
    /// The case's pulse-data switches are those the data are formed under.
    formed: bool,
    relation: TTauRelation,
    opacity: TTauOpacity,
    iterated: TTauOpacity,
    varying: TTauOpacity,
    pending: StepEdit,
    /// `T_rms` of each checked model (K), with its relation and opacity.
    pub t_rms: Vec<(u64, TTauRelation, TTauOpacity, f64)>,
    /// `failed`: some model's `T_rms` above `x_ctrl(1)`.
    pub failed: bool,
}

fn real_or(
    values: &dyn CaseValues,
    name: &str,
    default: f64,
) -> Result<f64, String> {
    text(values, name).map_or(Ok(default), |v| {
        v.replace(['d', 'D'], "e")
            .parse::<f64>()
            .map_err(|e| format!("{name} = {v}: {e}"))
    })
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn count_or(
    values: &dyn CaseValues,
    name: &str,
    default: u32,
) -> Result<u32, String> {
    Ok(real_or(values, name, f64::from(default))?.max(0.0) as u32)
}

impl CheckPulseAtm {
    /// The values of the case, with MESA's defaults
    /// (`star/defaults/controls.defaults`) for the atmosphere controls it
    /// leaves unset.
    ///
    /// # Errors
    /// When a value cannot be parsed, or the relation or opacity choice is
    /// not one of MESA's.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let relation = match text(values, "atm_t_tau_relation") {
            None => TTauRelation::Eddington,
            Some(n) => TTauRelation::from_mesa(&n).ok_or_else(|| {
                format!("atm_T_tau_relation {n} is not known")
            })?,
        };
        let errtol = real_or(values, "atm_t_tau_errtol", 1e-7)?;
        let iterated = TTauOpacity::Iterated {
            errtol,
            max_iters: count_or(values, "atm_t_tau_max_iters", 50)?,
        };
        let varying = TTauOpacity::Varying {
            errtol,
            max_steps: count_or(values, "atm_t_tau_max_steps", 500)?,
        };
        let opacity = match text(values, "atm_t_tau_opacity").as_deref() {
            None | Some("fixed") => TTauOpacity::Fixed,
            Some("iterated") => iterated,
            Some("varying") => varying,
            Some(n) => {
                return Err(format!("atm_T_tau_opacity {n} is not known"))
            }
        };
        // The extras pass the run's switches to `star_export_pulse_data`
        // (`:124-128`); the data are formed only with the atmosphere,
        // without the surface point or double points, and with the face
        // densities interpolated ([`spyres_next_star::pulse_atm`]).
        let on = |n: &str, default: bool| {
            text(values, n).map_or(default, |v| {
                matches!(
                    v.to_ascii_lowercase().as_str(),
                    ".true." | "t" | "true"
                )
            })
        };
        let formed = on("add_atmosphere_to_pulse_data", false)
            && !on("keep_surface_point_for_pulse_data", false)
            && !on("add_double_points_to_pulse_data", false)
            && on("interpolate_rho_for_pulse_data", true);
        let d = AtmBuild::default();
        Ok(Self {
            formed,
            target: real_or(values, "x_ctrl(1)", 0.0)?,
            build: AtmBuild {
                tau_outer: real_or(values, "atm_build_tau_outer", d.tau_outer)?,
                dlogtau: real_or(values, "atm_build_dlogtau", d.dlogtau)?,
                errtol: real_or(values, "atm_build_errtol", d.errtol)?,
            },
            relation,
            opacity,
            iterated,
            varying,
            pending: StepEdit::default(),
            t_rms: Vec::new(),
            failed: false,
        })
    }
}

impl StarHooks for CheckPulseAtm {
    fn declaration(&self) -> &Declaration {
        &CHECK_PULSE_ATM
    }

    fn sets_live(&self) -> bool {
        true
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let model = view.state.model_number;
        self.pending = StepEdit::default();
        if model.is_multiple_of(5) {
            if !self.formed {
                return Err(
                    "check_pulse_atm's pulsation data are formed only \
                            with add_atmosphere_to_pulse_data, without \
                            keep_surface_point_for_pulse_data and \
                            add_double_points_to_pulse_data, and with \
                            interpolate_rho_for_pulse_data"
                        .to_owned(),
                );
            }
            let source = view.pulse.ok_or(
                "check_pulse_atm needs the pulsation data with the atmosphere",
            )?;
            let data = source.get(&self.build)?;
            let teff = as_written(data.teff);
            let p: Vec<[f64; 4]> = data
                .points
                .iter()
                .map(|x| [x.r, x.t, x.rho, x.kap].map(as_written))
                .collect();
            let (mut sum, mut n) = (0.0, 0_u32);
            let mut tau = self.build.tau_outer;
            for k in 0..p.len().saturating_sub(1) {
                let t_check = teff
                    * Exact::pow(0.75 * (tau + q(self.relation, tau)), 0.25);
                sum += (p[k][1] - t_check) * (p[k][1] - t_check);
                n += 1;
                tau += 0.25
                    * (p[k][2] + p[k + 1][2])
                    * (p[k][3] + p[k + 1][3])
                    * (p[k][0] - p[k + 1][0]);
                if tau > 0.1 {
                    break;
                }
            }
            let t_rms = Exact::sqrt(sum / f64::from(n.max(1)));
            self.t_rms.push((model, self.relation, self.opacity, t_rms));
            if t_rms > self.target {
                self.failed = true;
            }
            self.relation = next(self.relation);
            self.pending.t_tau_relation = Some(self.relation);
        }
        if model.is_multiple_of(20) {
            self.opacity =
                next_opacity(self.opacity, self.iterated, self.varying);
            self.pending.t_tau_opacity = Some(self.opacity);
        }
        Ok(StepAction::Continue)
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        let _ = view;
        Ok(core::mem::take(&mut self.pending))
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let _ = view;
        Ok(Some(check_summary(&self.t_rms, self.target, self.failed)?))
    }
}

/// Formats the `check_pulse_atm` verdict under the strict check rule:
/// prints `(number checked, value, limit, GOOD|BAD)`, treats `0` checked as
/// `BAD`, and returns `Err` on `BAD` so the run exits non-zero.
fn check_summary(
    records: &[(u64, TTauRelation, TTauOpacity, f64)],
    target: f64,
    failed: bool,
) -> Result<Ending, String> {
    let checked = records.len();
    let worst = records.iter().map(|r| r.3).fold(0.0, f64::max);
    let is_bad = checked == 0 || failed || worst > target || !worst.is_finite();
    let verdict = if is_bad { "BAD" } else { "GOOD" };
    let msg = format!(
        "check_pulse_atm: {checked} checked, worst T_rms {worst:.6} K, \
         limit {target} K, {verdict}"
    );
    eprintln!("{msg}");
    let mut lines = vec![msg.clone()];
    for (m, r, o, t) in records {
        let ln = format!(
            "check_pulse_atm: model {m} {r:?} {} T_rms {t:.6} K",
            o.describe()
        );
        eprintln!("{ln}");
        lines.push(ln);
    }
    Ok(Ending {
        values: vec![("checked", checked as f64), ("worst_t_rms_k", worst)],
        lines,
        verdict: if is_bad {
            CheckVerdict::Failed
        } else {
            CheckVerdict::Passed
        },
    })
}

#[cfg(test)]
mod tests {
    use super::{as_written, check_summary, next_opacity};
    use spyres_next_star::hooks::CheckVerdict;
    use spyres_next_star::surface::{TTauOpacity, TTauRelation};

    #[test]
    fn check_summary_reports_good_bad_and_zero_checked_as_bad() {
        let zero = check_summary(&[], 0.05, false).expect("ending");
        assert_eq!(zero.verdict, CheckVerdict::Failed);
        assert!(zero.lines[0].contains("0 checked"), "{}", zero.lines[0]);
        assert!(zero.lines[0].contains("BAD"), "{}", zero.lines[0]);

        let ok = check_summary(
            &[(10, TTauRelation::Eddington, TTauOpacity::Fixed, 0.01)],
            0.05,
            false,
        )
        .expect("within limit");
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        assert!(ok.lines[0].contains("1 checked"), "{}", ok.lines[0]);
        assert!(ok.lines[0].contains("GOOD"), "{}", ok.lines[0]);

        let bad = check_summary(
            &[(10, TTauRelation::Eddington, TTauOpacity::Fixed, 0.2)],
            0.05,
            true,
        )
        .expect("ending");
        assert_eq!(bad.verdict, CheckVerdict::Failed);
        assert!(bad.lines[0].contains("1 checked"), "{}", bad.lines[0]);
        assert!(bad.lines[0].contains("BAD"), "{}", bad.lines[0]);
    }

    #[test]
    fn the_opacity_cycle_is_fixed_then_iterated_then_varying() {
        let it = TTauOpacity::Iterated {
            errtol: 1e-7,
            max_iters: 50,
        };
        let va = TTauOpacity::Varying {
            errtol: 1e-7,
            max_steps: 500,
        };
        assert_eq!(next_opacity(TTauOpacity::Fixed, it, va), it);
        assert_eq!(next_opacity(it, it, va), va);
        assert_eq!(next_opacity(va, it, va), TTauOpacity::Fixed);
    }

    #[test]
    fn values_are_read_back_at_the_files_ten_significant_digits() {
        assert_eq!(
            as_written(5_794.506_040_3).to_bits(),
            5_794.506_04_f64.to_bits()
        );
        assert_eq!(
            as_written(64_510_908_123.45).to_bits(),
            64_510_908_120.0_f64.to_bits()
        );
    }
}
