// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared `star/job/gyre_in_mesa_extras_finish_step.inc` hook for all six
//! `gyre_in_mesa_{bcep,envelope,ms,rsg,spb,wd}` cases (`#2555`).
//!
//! Strictly **read-only** on the star: `finish_step` always returns
//! `StepAction::Continue` and `edit_step` always returns `StepEdit::default()`.
//! Reuses `spyres_next_astero::gyre` (`compute_grad_t_and_brunt_n2` and
//! `gyre_model_from_state`) to build a schema-120 GYRE model (`[M, R_phot, L]`
//! + 19 columns in center-to-surface order) from opt-in [`FinishView::gyre_aux`],
//! calls `spyres_next_gyre::mesa::GyreMesa`, and prints the MESA mode table so
//! periods can be compared directly against the reference `out.txt`.

use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::{CLIGHT, CRAD, LSUN, MSUN, RSUN, STANDARD_CGRAV};
use spyres_next_astero::gyre::{
    compute_grad_t_and_brunt_n2, gyre_model_from_state, GyreModel120,
};
use spyres_next_gyre::mesa::GyreMesa;
use spyres_next_gyre::mode::Mode;
use spyres_next_gyre::GyreError;
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, StarHooks, StepAction, StepEdit,
};

use crate::CaseValues;

const GYRE_SHA: &str =
    "83466a517973f2a6b82003c94920769f77791954405e5848114a521f3ebb380d";

const GYRE_CONTROLS: [ControlDecl; 8] = [
    ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("finish_step"),
        reads: "star/job/gyre_in_mesa_extras_finish_step.inc:33",
    },
    ControlDecl {
        name: "x_integer_ctrl(2)",
        usage: ControlUse::Hook("finish_step"),
        reads: "star/job/gyre_in_mesa_extras_finish_step.inc:103",
    },
    ControlDecl {
        name: "x_integer_ctrl(3)",
        usage: ControlUse::Hook("finish_step"),
        reads: "star/job/gyre_in_mesa_extras_finish_step.inc:34",
    },
    ControlDecl {
        name: "x_integer_ctrl(4)",
        usage: ControlUse::Unread,
        reads: "",
    },
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("finish_step"),
        reads: "star/job/gyre_in_mesa_extras_finish_step.inc:109",
    },
    ControlDecl {
        name: "x_ctrl(2)",
        usage: ControlUse::Hook("finish_step"),
        reads: "star/job/gyre_in_mesa_extras_finish_step.inc:35, 110",
    },
    ControlDecl {
        name: "x_logical_ctrl(1)",
        usage: ControlUse::OutputOnly("GYRE call at profile saves"),
        reads: "star/job/gyre_in_mesa_extras_finish_step.inc:37",
    },
    ControlDecl {
        name: "x_logical_ctrl(2)",
        usage: ControlUse::OutputOnly("GYRE eigenfunction files"),
        reads: "star/job/gyre_in_mesa_extras_finish_step.inc:111",
    },
];

/// Declaration for `gyre_in_mesa_{bcep,envelope,ms,spb,wd}`.
pub const GYRE_IN_MESA_DECL: Declaration = Declaration {
    extras_sha256: GYRE_SHA,
    controls: &GYRE_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "eigfunc.<model>.<n_pg>.dat files \
         (star/job/gyre_in_mesa_extras_finish_step.inc:148-171)",
        "xtra/ixtra arrays (star/job/gyre_in_mesa_extras_finish_step.inc:139-146)",
    ],
};

/// Declaration for `gyre_in_mesa_rsg` (includes unused `x_ctrl(21..24)`).
pub const GYRE_IN_MESA_RSG_DECL: Declaration = Declaration {
    extras_sha256: GYRE_SHA,
    controls: &[
        GYRE_CONTROLS[0],
        GYRE_CONTROLS[1],
        GYRE_CONTROLS[2],
        GYRE_CONTROLS[3],
        GYRE_CONTROLS[4],
        GYRE_CONTROLS[5],
        GYRE_CONTROLS[6],
        GYRE_CONTROLS[7],
        ControlDecl {
            name: "x_ctrl(21)",
            usage: ControlUse::Unread,
            reads: "",
        },
        ControlDecl {
            name: "x_ctrl(22)",
            usage: ControlUse::Unread,
            reads: "",
        },
        ControlDecl {
            name: "x_ctrl(23)",
            usage: ControlUse::Unread,
            reads: "",
        },
        ControlDecl {
            name: "x_ctrl(24)",
            usage: ControlUse::Unread,
            reads: "",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: GYRE_IN_MESA_DECL.not_written,
};

/// Shared read-only `gyre_in_mesa` finish-step hook.
#[derive(Debug, Clone, PartialEq)]
pub struct GyreInMesa {
    /// Whether this is `gyre_in_mesa_rsg`.
    pub is_rsg: bool,
    /// `x_integer_ctrl(1)`: call GYRE every `step_interval` models.
    pub step_interval: u64,
    /// `x_integer_ctrl(2)`: max number of modes printed per call.
    pub max_modes: usize,
    /// `x_integer_ctrl(3)`: spherical harmonic degree `l`.
    pub mode_l: i32,
    /// `x_ctrl(1)`: target frequency (`Hz`, `3%` match window).
    pub freq_target_hz: f64,
    /// `x_ctrl(2)`: growth limit (`growth < this` when `> 0`; `<= 0` ignores
    /// growth check; `gyre_in_mesa_extras_finish_step.inc:114-129`).
    pub growth_lim_days: f64,
    /// Case folder (beside the header inlist) from which `gyre.in` is read.
    pub case_dir: Option<PathBuf>,
    /// Number of models on which GYRE actually ran (`set_model` + `get_modes`).
    pub models_examined: u64,
    /// Total modes reported across examined models.
    pub modes_found: u64,
    /// Whether any emitted mode satisfied the case's target rule.
    pub matched_any: bool,
    /// Best mode seen: `(model, n_pg, freq_hz, growth_hz)`.
    pub best_match: Option<(u64, i32, f64, f64)>,
}

impl GyreInMesa {
    /// Builds [`GyreInMesa`] from intake `values`.
    ///
    /// Upstream pass rules (all six include
    /// `star/job/gyre_in_mesa_extras_finish_step.inc:109-129`, checking
    /// `|freq - x_ctrl(1)| < 0.03 * x_ctrl(1)` and, when `x_ctrl(2) > 0`,
    /// `growth > 0 && growth < x_ctrl(2)`):
    /// - `bcep`: `inlist_gyre_in_mesa_bcep:44-54` (`l=0, n_pg=1, f=0.6e-4, g<0.3e4`)
    /// - `envelope`: `inlist_pulse:33-43` (`l=0, n_pg=1, f=0.62e-4, g<0.2e3`)
    /// - `ms`: `inlist_gyre_in_mesa_ms:44-54` (`l=0, n_pg=1, f=0.2e-3, g<1e99`)
    /// - `rsg`: `inlist_gyre_in_mesa_rsg:43-53` (`l=0, n_pg=1, f=0.2238e-7, g<1.5e4`)
    /// - `spb`: `inlist_gyre_in_mesa_spb:45-55` (`l=1, n_pg=-19, f=0.7e-5, g<0.23e5`)
    /// - `wd`: `inlist_pulse_wd:34-44` (`l=1, n_pg=-9, f=0.22e-2, g=-1` skip growth)
    ///
    /// # Errors
    /// Returns an error if any declared `x_*ctrl` value cannot be parsed.
    pub fn from_values(
        is_rsg: bool,
        values: &dyn CaseValues,
    ) -> Result<Self, String> {
        let parse_i64 = |name: &str, default: i64| -> Result<i64, String> {
            match values.value(name) {
                Some(s) => s
                    .trim()
                    .parse::<i64>()
                    .map_err(|e| format!("gyre_in_mesa: {name}={s:?}: {e}")),
                None => Ok(default),
            }
        };
        let parse_f64 = |name: &str, default: f64| -> Result<f64, String> {
            match values.value(name) {
                Some(s) => s
                    .trim()
                    .replace(['d', 'D'], "e")
                    .parse::<f64>()
                    .map_err(|e| format!("gyre_in_mesa: {name}={s:?}: {e}")),
                None => Ok(default),
            }
        };
        let step_interval =
            u64::try_from(parse_i64("x_integer_ctrl(1)", 0)?.max(0))
                .unwrap_or(0);
        let max_modes =
            usize::try_from(parse_i64("x_integer_ctrl(2)", 0)?.max(0))
                .unwrap_or(0);
        let mode_l = i32::try_from(parse_i64("x_integer_ctrl(3)", 0)?)
            .map_err(|e| format!("gyre_in_mesa: x_integer_ctrl(3): {e}"))?;
        let freq_target_hz = parse_f64("x_ctrl(1)", 0.0)?;
        let growth_lim_days = parse_f64("x_ctrl(2)", 0.0)?;
        let case_dir = values.case_dir().map(Path::to_path_buf);
        Ok(Self {
            is_rsg,
            step_interval,
            max_modes,
            mode_l,
            freq_target_hz,
            growth_lim_days,
            case_dir,
            models_examined: 0,
            modes_found: 0,
            matched_any: false,
            best_match: None,
        })
    }

    /// Formats the single end-of-run verdict line.
    #[must_use]
    pub fn verdict_line(&self) -> String {
        let verdict = if self.models_examined > 0 && self.matched_any {
            "good"
        } else {
            "BAD"
        };
        let matched = if self.matched_any { "yes" } else { "no" };
        let freq_s = match self.best_match {
            Some((m, n_pg, f, g)) => {
                let gdays_note = if g > 0.0 && g.is_finite() {
                    let days =
                        1.0 / (2.0 * std::f64::consts::PI * 86_400.0 * g);
                    if self.growth_lim_days > 0.0 {
                        let cmp = if days < self.growth_lim_days {
                            "below"
                        } else {
                            "above"
                        };
                        format!("{days:.1} d ({cmp} lim)")
                    } else {
                        format!("{days:.1} d")
                    }
                } else {
                    "n/a".to_owned()
                };
                format!(
                    "{f:.4e} Hz (model {m}, n_pg={n_pg}, growth={g:.4e} Hz, \
                     growth_days={gdays_note})"
                )
            }
            None => "none".to_owned(),
        };
        let growth_s = if self.growth_lim_days > 0.0 {
            format!("{:.4e}", self.growth_lim_days)
        } else {
            "off".to_owned()
        };
        format!(
            "gyre_in_mesa: verdict: models_examined={} modes_found={} \
             matched={matched} freq={freq_s} target={:.4e} Hz limit=3% \
             growth_lim={growth_s} -> {verdict}",
            self.models_examined, self.modes_found, self.freq_target_hz
        )
    }

    #[allow(clippy::cast_precision_loss)]
    fn finish_verdict(&self) -> Result<Ending, String> {
        if self.freq_target_hz == 0.0
            && self.step_interval == 0
            && self.models_examined == 0
        {
            return Ok(Ending {
                values: vec![
                    ("models_examined", 0.0),
                    ("modes_found", 0.0),
                    ("matched", 0.0),
                ],
                lines: vec![
                    "gyre_in_mesa: non-GYRE prep stage (no target and no \
                     interval set); skipping verdict"
                        .to_owned(),
                ],
                verdict: CheckVerdict::None,
            });
        }
        let line = self.verdict_line();
        eprintln!("{line}");
        let verdict = if self.models_examined == 0 || !self.matched_any {
            CheckVerdict::Failed
        } else {
            CheckVerdict::Passed
        };
        Ok(Ending {
            values: vec![
                ("models_examined", self.models_examined as f64),
                ("modes_found", self.modes_found as f64),
                ("matched", if self.matched_any { 1.0 } else { 0.0 }),
            ],
            lines: vec![line],
            verdict,
        })
    }
}

/// Reads `gyre.in` from the case folder (beside the header inlist), never cwd.
///
/// # Errors
/// Returns an error if `case_dir` is `None` or `<case_dir>/gyre.in` is missing
/// or unreadable.
pub fn read_gyre_in(
    case_dir: Option<&Path>,
) -> Result<(PathBuf, String), String> {
    let dir = case_dir.ok_or_else(|| {
        "gyre_in_mesa: case directory unknown; cannot locate gyre.in \
         (refusing to fall back to cwd)"
            .to_owned()
    })?;
    let path = dir.join("gyre.in");
    let text = fs::read_to_string(&path).map_err(|e| {
        format!(
            "gyre_in_mesa: failed to read {} (case folder, not cwd): {e}",
            path.display()
        )
    })?;
    Ok((path, text))
}

/// Checks whether a mode matches the target frequency within 3% (and, when
/// `growth_lim_days > 0`, `growth_hz > 0` and `growth_hz < growth_lim_days`
/// matching `gyre_in_mesa_extras_finish_step.inc:109-129`).
#[must_use]
pub fn mode_matches_target(
    freq_hz: f64,
    growth_hz: f64,
    freq_target_hz: f64,
    growth_lim_days: f64,
) -> bool {
    let freq_okay = (freq_hz - freq_target_hz).abs() < 0.03 * freq_target_hz;
    if growth_lim_days > 0.0 {
        freq_okay && growth_hz > 0.0 && growth_hz < growth_lim_days
    } else {
        freq_okay
    }
}

/// Formats one mode line matching `gyre_in_mesa_extras_finish_step.inc:112-135`.
#[must_use]
pub fn format_mode_row(
    model_number: u64,
    n_pg: i32,
    freq_hz: f64,
    growth_hz: f64,
    freq_target_hz: f64,
    growth_lim_days: f64,
) -> (String, bool) {
    let matched = mode_matches_target(
        freq_hz,
        growth_hz,
        freq_target_hz,
        growth_lim_days,
    );
    let period_s = if freq_hz != 0.0 && growth_lim_days > 0.0 && growth_hz > 0.0
    {
        1.0 / freq_hz
    } else {
        0.0
    };
    let period_d = period_s / 86_400.0;
    let line = if growth_lim_days > 0.0 {
        if growth_hz > 0.0 {
            let growth_d = 1.0 / (std::f64::consts::TAU * 86_400.0 * growth_hz);
            let growth_dimless = std::f64::consts::TAU * growth_hz / freq_hz;
            let cycles = freq_hz / (std::f64::consts::TAU * growth_hz);
            format!(
                "{model_number:8}{n_pg:8}{freq_hz:20.4e}{period_s:20.4}\
                 {period_d:20.4}{growth_d:20.4}{growth_dimless:20.4}{cycles:20.4}"
            )
        } else {
            format!(
                "{model_number:8}{n_pg:8}{freq_hz:20.4e}{period_s:20.4}\
                 {period_d:20.4}{:>20}",
                "stable"
            )
        }
    } else {
        format!(
            "{model_number:8}{n_pg:8}{freq_hz:20.4e}{period_s:20.4}{period_d:20.4}"
        )
    };
    (line, matched)
}

/// Builds a GYRE schema-120 model (`[M_grav_surf, R_phot, L_surf]` and 19 real
/// columns per point in center-to-surface order) by reusing
/// `spyres_next_astero::gyre::{compute_grad_t_and_brunt_n2, gyre_model_from_state}`.
///
/// # Errors
/// Returns an error if [`FinishView::gyre_aux`] is missing, if any opt-in
/// slice length disagrees with `state.n_zones()`, or if
/// [`gyre_model_from_state`] rejects the inputs.
pub fn build_gyre_model(view: &FinishView<'_>) -> Result<GyreModel120, String> {
    let aux = view.gyre_aux.ok_or_else(|| {
        "gyre_in_mesa: FinishView.gyre_aux is missing; refusing to feed \
         placeholder brunt_N2/grad_T values into GYRE"
            .to_owned()
    })?;
    let nz = view.state.n_zones();
    if aux.brunt_b.len() != nz {
        return Err(format!(
            "gyre_in_mesa: brunt_b has len {}, expected {nz}",
            aux.brunt_b.len()
        ));
    }
    if let Some(eg) = aux.eps_grav {
        if eg.len() != nz {
            return Err(format!(
                "gyre_in_mesa: eps_grav has len {}, expected {nz}",
                eg.len()
            ));
        }
    }
    if let Some(om) = aux.omega_rot {
        if om.len() != nz {
            return Err(format!(
                "gyre_in_mesa: omega_rot has len {}, expected {nz}",
                om.len()
            ));
        }
    }
    let (grad_t, brunt_n2, _mix_class) = compute_grad_t_and_brunt_n2(
        view.state,
        view.derived,
        aux.conv,
        aux.brunt_b,
        0.0,
        1.0,
    );
    let eps_grav = aux.eps_grav.unwrap_or(&[]);
    let omega_rot = aux.omega_rot.unwrap_or(&[]);
    gyre_model_from_state(
        view.state,
        view.derived,
        &view.net.eps_nuc.val,
        &view.net.eps_nuc.d_ln_t,
        &view.net.eps_nuc.d_ln_rho,
        &grad_t,
        &brunt_n2,
        eps_grav,
        omega_rot,
        aux.r_phot_cm,
        true,
        false,
    )
}

/// Returns `true` when non-comment lines in `gyre.in` request non-adiabatic
/// mode evaluation (`nad_search` or `nonadiabatic = .true.`).
fn gyre_in_uses_nonad(text: &str) -> bool {
    text.lines().any(|line| {
        let code = line.split('!').next().unwrap_or("").to_ascii_lowercase();
        code.contains("nad_search")
            || (code.contains("nonadiabatic") && code.contains(".true."))
    })
}

fn set_constants(gyre: &mut GyreMesa) -> Result<(), GyreError> {
    for (name, value) in [
        ("G_GRAVITY", STANDARD_CGRAV),
        ("C_LIGHT", CLIGHT),
        ("A_RADIATION", CRAD),
        ("M_SUN", MSUN),
        ("R_SUN", RSUN),
        ("L_SUN", LSUN),
    ] {
        gyre.set_constant(name, value)?;
    }
    let mesa_dir = std::env::var("MESA_DIR").unwrap_or_else(|_| "mesa".into());
    gyre.set_constant_str(
        "GYRE_DIR",
        &format!("{}/gyre/gyre", mesa_dir.trim_end()),
    )
}

impl StarHooks for GyreInMesa {
    fn declaration(&self) -> &Declaration {
        if self.is_rsg {
            &GYRE_IN_MESA_RSG_DECL
        } else {
            &GYRE_IN_MESA_DECL
        }
    }

    fn wants_gyre_step(&self, model_number: u64) -> bool {
        self.step_interval > 0
            && self.max_modes > 0
            && model_number % self.step_interval == 0
    }

    fn edit_step(
        &mut self,
        _view: &FinishView<'_>,
    ) -> Result<StepEdit, String> {
        Ok(StepEdit::default())
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        let model = view.state.model_number;
        if !self.wants_gyre_step(model) {
            return Ok(StepAction::Continue);
        }
        let (_gyre_in_path, gyre_in) = read_gyre_in(self.case_dir.as_deref())?;
        let mut gyre = GyreMesa::init(&gyre_in).map_err(|e| {
            format!("gyre_in_mesa: init failed at model {model}: {e}")
        })?;
        set_constants(&mut gyre).map_err(|e| {
            format!("gyre_in_mesa: constants failed at model {model}: {e}")
        })?;
        if view.gyre_aux.is_some_and(|aux| aux.eps_grav.is_none())
            && (self.growth_lim_days > 0.0 || gyre_in_uses_nonad(&gyre_in))
        {
            return Err(format!(
                "gyre_in_mesa: eps_grav unavailable at model {model} \
                 (non-adiabatic call requires eps_grav)"
            ));
        }
        let gyre_model = build_gyre_model(view)?;
        gyre.set_model(
            &gyre_model.global_data,
            &gyre_model.point_data,
            gyre_model.version,
        )
        .map_err(|e| {
            format!("gyre_in_mesa: set_model failed at model {model}: {e}")
        })?;
        if self.growth_lim_days > 0.0 {
            eprintln!(
                "{:>8}{:>8}{:>20}{:>20}{:>20}{:>20}{:>20}{:>20}",
                "model",
                "order",
                "freq (Hz)",
                "P (sec)",
                "P (day)",
                "growth (day)",
                "growth",
                "cycles to double"
            );
        } else {
            eprintln!(
                "{:>8}{:>8}{:>20}{:>20}{:>20}",
                "model", "order", "freq (Hz)", "P (sec)", "P (day)"
            );
        }
        let mut num_written = 0usize;
        let max_modes = self.max_modes;
        let target = self.freq_target_hz;
        let growth_lim = self.growth_lim_days;
        let mut modes_this_step = 0_u64;
        let mut matched_this_step = false;
        let mut best_this_step: Option<(u64, i32, f64, f64)> = self.best_match;
        let mut cb = |md: &Mode<'_>| -> Result<i32, GyreError> {
            if num_written >= max_modes {
                return Ok(0);
            }
            num_written += 1;
            modes_this_step += 1;
            let cfreq = md.freq("HZ")?;
            let (line, matched) = format_mode_row(
                model, md.n_pg, cfreq.re, cfreq.im, target, growth_lim,
            );
            eprintln!("{line}");
            let already_matched = self.matched_any || matched_this_step;
            if matched {
                matched_this_step = true;
                eprintln!("matched target frequency");
            }
            let dist = (cfreq.re - target).abs();
            let replace = match best_this_step {
                None => true,
                Some((_, _, prev_f, _)) => {
                    if matched && !already_matched {
                        // Lock in the FIRST passing mode (matching MESA's
                        // print order; never overwrite with a later closer
                        // frequency that might fail the growth limit).
                        true
                    } else if !already_matched {
                        dist < (prev_f - target).abs()
                    } else {
                        false
                    }
                }
            };
            if replace {
                best_this_step = Some((model, md.n_pg, cfreq.re, cfreq.im));
            }
            Ok(0)
        };
        let max_opt = (max_modes > 0).then_some(max_modes);
        gyre.get_modes_limited(self.mode_l, max_opt, &mut cb)
            .map_err(|e| {
                format!("gyre_in_mesa: get_modes failed at model {model}: {e}")
            })?;
        self.models_examined += 1;
        self.modes_found += modes_this_step;
        self.matched_any |= matched_this_step;
        self.best_match = best_this_step;
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        _view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        self.finish_verdict().map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyValues(Option<PathBuf>);

    impl CaseValues for DummyValues {
        fn value(&self, name: &str) -> Option<String> {
            match name {
                "x_integer_ctrl(1)" => Some("2".to_owned()),
                "x_integer_ctrl(2)" => Some("2".to_owned()),
                "x_integer_ctrl(3)" => Some("0".to_owned()),
                "x_ctrl(1)" => Some("0.2d-3".to_owned()),
                "x_ctrl(2)" => Some("1d99".to_owned()),
                _ => None,
            }
        }

        fn case_dir(&self) -> Option<&Path> {
            self.0.as_deref()
        }
    }

    #[test]
    fn missing_gyre_in_returns_error() {
        assert!(read_gyre_in(None).is_err());
        let dir = std::env::temp_dir()
            .join(format!("spyres_next_gyre_missing_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let err = read_gyre_in(Some(&dir)).expect_err("must fail");
        let _ = fs::remove_dir_all(&dir);
        assert!(err.contains("gyre.in"), "{err}");
    }

    #[test]
    fn gyre_in_resolves_from_case_dir_not_cwd() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_next_gyre_casedir_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let expected = "&mode l = 0 / ! unique-case-dir-marker\n";
        fs::write(dir.join("gyre.in"), expected).expect("write gyre.in");
        let hook =
            GyreInMesa::from_values(false, &DummyValues(Some(dir.clone())))
                .expect("from_values");
        let (path, got) =
            read_gyre_in(hook.case_dir.as_deref()).expect("read gyre.in");
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(path, dir.join("gyre.in"));
        assert_eq!(got, expected);
    }

    #[test]
    fn zero_models_examined_verdict_is_bad_and_errors() {
        let mut hook =
            GyreInMesa::from_values(false, &DummyValues(None)).expect("hook");
        let line = hook.verdict_line();
        assert!(line.contains("models_examined=0"), "{line}");
        assert!(line.contains("BAD"), "{line}");
        let err = hook.finish_verdict().expect("0 examined returns ending");
        assert_eq!(err.verdict, CheckVerdict::Failed);
        assert!(err.lines[0].contains("BAD"), "{}", err.lines[0]);

        hook.models_examined = 2;
        hook.modes_found = 4;
        hook.matched_any = false;
        let err_nomatch =
            hook.finish_verdict().expect("no match returns ending");
        assert_eq!(err_nomatch.verdict, CheckVerdict::Failed);
        assert!(
            err_nomatch.lines[0].contains("BAD"),
            "{}",
            err_nomatch.lines[0]
        );

        hook.matched_any = true;
        hook.best_match = Some((10, 1, 2.0e-4, 1.0e-9));
        let ok = hook.finish_verdict().expect("matched must succeed");
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        assert!(ok.lines[0].contains("good"), "{}", ok.lines[0]);
        assert!(ok.lines[0].contains("matched=yes"), "{}", ok.lines[0]);
    }
}
