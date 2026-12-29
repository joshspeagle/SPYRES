// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared `star/job/gyre_in_mesa_extras_finish_step.inc` hook for all six
//! `gyre_in_mesa_{bcep,envelope,ms,rsg,spb,wd}` cases (`#2555`).
//!
//! Strictly **read-only** on the star: `finish_step` always returns
//! `StepAction::Continue` and `edit_step` always returns `StepEdit::default()`.
//! Reuses `spyres_next_astero::gyre` (`compute_grad_t_and_brunt_n2` and
//! `gyre_model_from_state`) to build a schema-120 GYRE model (`[M, R_phot, L]`
//! + 19 columns in center-to-surface order) from opt-in [`FinishView::gyre_aux`],
//! calls `spyres_gyre::mesa::GyreMesa`, and prints the MESA mode table so
//! periods can be compared directly against the reference `out.txt`.

use std::fs;
use std::path::Path;

use spyres_const::{CLIGHT, CRAD, LSUN, MSUN, RSUN, STANDARD_CGRAV};
use spyres_gyre::mesa::GyreMesa;
use spyres_gyre::mode::Mode;
use spyres_gyre::GyreError;
use spyres_next_astero::gyre::{
    compute_grad_t_and_brunt_n2, gyre_model_from_state, GyreModel120,
};
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, StarHooks, StepAction,
    StepEdit,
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
    /// `x_ctrl(2)`: growth limit (`days`; `<= 0` ignores growth columns).
    pub growth_lim_days: f64,
    /// Cached flag so missing `gyre.in` is warned at most once.
    warned_missing: bool,
}

impl GyreInMesa {
    /// Builds [`GyreInMesa`] from intake `values`.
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
        Ok(Self {
            is_rsg,
            step_interval,
            max_modes,
            mode_l,
            freq_target_hz,
            growth_lim_days,
            warned_missing: false,
        })
    }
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
        let gyre_in_path = Path::new("gyre.in");
        let Ok(gyre_in) = fs::read_to_string(gyre_in_path) else {
            if !self.warned_missing {
                eprintln!(
                    "gyre_in_mesa: gyre.in not found in cwd; skipping mode table"
                );
                self.warned_missing = true;
            }
            return Ok(StepAction::Continue);
        };
        let mut gyre = match GyreMesa::init(&gyre_in) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("gyre_in_mesa: init failed at model {model}: {e}");
                return Ok(StepAction::Continue);
            }
        };
        if let Err(e) = set_constants(&mut gyre) {
            eprintln!("gyre_in_mesa: constants failed at model {model}: {e}");
            return Ok(StepAction::Continue);
        }
        if view.gyre_aux.is_some_and(|aux| aux.eps_grav.is_none())
            && (self.growth_lim_days > 0.0 || gyre_in_uses_nonad(&gyre_in))
        {
            eprintln!(
                "gyre_in_mesa: eps_grav unavailable at model {model} \
                 (no post-remesh start state or zero-dt step); \
                 skipping non-adiabatic call"
            );
            return Ok(StepAction::Continue);
        }
        let gyre_model = build_gyre_model(view)?;
        if let Err(e) = gyre.set_model(
            &gyre_model.global_data,
            &gyre_model.point_data,
            gyre_model.version,
        ) {
            eprintln!("gyre_in_mesa: set_model failed at model {model}: {e}");
            return Ok(StepAction::Continue);
        }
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
        let mut cb = |md: &Mode<'_>| -> Result<i32, GyreError> {
            if num_written >= max_modes {
                return Ok(0);
            }
            num_written += 1;
            let cfreq = md.freq("HZ")?;
            let (line, matched) = format_mode_row(
                model, md.n_pg, cfreq.re, cfreq.im, target, growth_lim,
            );
            eprintln!("{line}");
            if matched {
                eprintln!("matched target frequency");
            }
            Ok(0)
        };
        if let Err(e) = gyre.get_modes(self.mode_l, &mut cb) {
            eprintln!("gyre_in_mesa: get_modes failed at model {model}: {e}");
        }
        Ok(StepAction::Continue)
    }
}
