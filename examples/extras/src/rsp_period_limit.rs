// SPDX-License-Identifier: GPL-3.0-or-later
//! Period-limit termination, optional initial `LINA` summary output, eight
//! RSP history columns, and `sign_Lc` profile column ported from
//! `tests/case_extras/rsp_extras.py::RspPeriodLimitExtras`.

use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::SECDAY;
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

use crate::rsp_format::fortran_d;

#[derive(Debug, Clone, Copy)]
struct RspPeriodLimitOptions {
    emit_eight_history_columns: bool,
    write_lina_file: bool,
    emit_sign_lc: bool,
}

/// Upstream period-limit extras handler shared across the `rsp_*` cases
/// (`star/test_suite/rsp_Cepheid/src/run_star_extras.f90:57-218` and sibling
/// cases listed in [`crate::star`]).
#[derive(Debug, Clone)]
pub struct RspPeriodLimitExtras {
    options: RspPeriodLimitOptions,
    need_lina_file: bool,
    case_dir: Option<PathBuf>,
}

impl RspPeriodLimitExtras {
    /// Constructs a period-limit handler configured to match an upstream
    /// `run_star_extras.f90` file's enabled sections.
    #[must_use]
    pub const fn new(
        emit_eight_history_columns: bool,
        write_lina_file: bool,
        emit_sign_lc: bool,
    ) -> Self {
        Self {
            options: RspPeriodLimitOptions {
                emit_eight_history_columns,
                write_lina_file,
                emit_sign_lc,
            },
            need_lina_file: false,
            case_dir: None,
        }
    }

    /// Returns whether this handler emits the 8 RSP history columns.
    #[must_use]
    pub const fn emits_eight_history_columns(&self) -> bool {
        self.options.emit_eight_history_columns
    }

    /// Returns whether this handler writes `x_character_ctrl(10)` on step 1.
    #[must_use]
    pub const fn writes_lina_file(&self) -> bool {
        self.options.write_lina_file
    }

    /// Returns whether this handler emits the `sign_Lc` profile column.
    #[must_use]
    pub const fn emits_sign_lc(&self) -> bool {
        self.options.emit_sign_lc
    }

    /// Returns the pending flag set by [`StarExtras::extras_startup`].
    #[must_use]
    pub const fn need_lina_file(&self) -> bool {
        self.need_lina_file
    }
}

impl StarExtras for RspPeriodLimitExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !self.options.write_lina_file {
            return Ok(());
        }
        let out_name = model
            .controls
            .x_character_ctrl
            .get(9)
            .map_or("", |s| s.trim());
        self.need_lina_file = !restart && !out_name.is_empty();
        Ok(())
    }

    fn extras_start_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if !self.need_lina_file {
            return ExtrasDirective::KeepGoing;
        }
        let out_name = model
            .controls
            .x_character_ctrl
            .get(9)
            .map_or("", |s| s.trim());
        if out_name.is_empty() {
            self.need_lina_file = false;
            return ExtrasDirective::KeepGoing;
        }
        let Some(case_dir) = self.case_dir.as_deref() else {
            return ExtrasDirective::Error(format!(
                "rsp_period_limit: cannot write LINA file '{out_name}' \
                 because set_staged_case_dir was not called \
                 (trait/runner gap tracked in #1833)"
            ));
        };
        let nmodes = model.controls.rsp.nmodes;
        let stored = model.aux.rsp.lina_periods.len();
        if nmodes > stored {
            return ExtrasDirective::Error(format!(
                "rsp_period_limit: rsp.nmodes={nmodes} exceeds fixed \
                 RspState::lina_periods capacity {stored} \
                 (trait/state gap tracked in #1833)"
            ));
        }
        // Upstream format `'(99d16.5)'`
        // (`star/test_suite/rsp_Cepheid/src/run_star_extras.f90:85-87`).
        let mut line = String::with_capacity(16 * (3 + 2 * nmodes) + 1);
        line.push_str(&fortran_d(model.controls.rsp_mass, 16, 5));
        line.push_str(&fortran_d(model.controls.rsp_l, 16, 5));
        line.push_str(&fortran_d(model.controls.rsp_teff, 16, 5));
        for idx in 0..nmodes {
            line.push_str(&fortran_d(model.aux.rsp.lina_periods[idx], 16, 5));
            line.push_str(&fortran_d(
                model.aux.rsp.lina_growth_rates[idx],
                16,
                5,
            ));
        }
        line.push('\n');
        let out_path = case_dir.join(out_name);
        if let Err(err) = fs::write(&out_path, line) {
            return ExtrasDirective::Error(format!(
                "rsp_period_limit: failed writing '{}': {err}",
                out_path.display()
            ));
        }
        self.need_lina_file = false;
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let target_periods =
            model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if target_periods <= 0 {
            return ExtrasDirective::KeepGoing;
        }
        if (model.aux.rsp.num_periods as i128) < i128::from(target_periods) {
            return ExtrasDirective::KeepGoing;
        }
        // Upstream sets `extras_finish_step = terminate` with
        // `s% termination_code == 0`
        // (`star/test_suite/rsp_Cepheid/src/run_star_extras.f90:125`).
        ExtrasDirective::Terminate(String::new())
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        if !self.options.emit_eight_history_columns {
            return Ok(Vec::new());
        }
        #[allow(clippy::cast_precision_loss)]
        let num_periods = model.aux.rsp.num_periods as f64;
        Ok(vec![
            (String::from("num_periods"), num_periods),
            (String::from("period"), model.aux.rsp.period / SECDAY),
            (String::from("growth"), model.aux.rsp.grekm_avg_abs),
            (String::from("max_v_div_cs"), 0.0),
            (String::from("delta_R"), model.aux.rsp.delta_r),
            (String::from("delta_Teff"), 0.0),
            (String::from("delta_logL"), model.aux.rsp.delta_mag / 2.5),
            (String::from("delta_Mag"), 0.0),
        ])
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        if !self.options.emit_sign_lc {
            return Ok(Vec::new());
        }
        if model.aux.rsp.lc_rsp.len() < model.nz {
            return Err(StarError::InvalidInput(format!(
                "rsp_period_limit: lc_rsp len {} < nz {} when emitting sign_Lc",
                model.aux.rsp.lc_rsp.len(),
                model.nz
            )));
        }
        let vals = model.aux.rsp.lc_rsp[..model.nz]
            .iter()
            .copied()
            .map(|lc| {
                if lc.abs() < 1.0e-6 {
                    0.0
                } else {
                    1.0_f64.copysign(lc)
                }
            })
            .collect();
        Ok(vec![(String::from("sign_Lc"), vals)])
    }
}
