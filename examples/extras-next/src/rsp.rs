// SPDX-License-Identifier: GPL-3.0-or-later
//! Declarations and end-of-run period/energy verdicts for the supported
//! `rsp_Cepheid`, `rsp_BEP`, `rsp_Cepheid_6M`, `rsp_RR_Lyrae`,
//! `rsp_Delta_Scuti`, `rsp_BLAP`, `rsp_Type_II_Cepheid`, and
//! `rsp_save_and_load_file`.

use std::fmt;

use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, StarHooks,
};

use crate::CaseValues;

/// End-of-run verdict matching the case's `extras_finish_step` checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RspVerdict {
    /// Energy error and period are both within the case's tolerances.
    GoodMatch {
        /// Final pulsation period (`days`).
        period_days: f64,
        /// Target period from `x_ctrl(1)` (`days`).
        target_period_days: f64,
        /// Maximum allowed `|period_days - target_period_days|` (`days`).
        max_period_err_days: f64,
        /// Cumulative relative energy error.
        rel_run_e_err: f64,
        /// Maximum allowed `|rel_run_E_err|`.
        max_rel_run_e_err: f64,
    },
    /// `|rel_run_E_err| > max_rel_run_e_err`.
    BadEnergy {
        /// Cumulative relative energy error.
        rel_run_e_err: f64,
        /// Maximum allowed `|rel_run_E_err|`.
        max_rel_run_e_err: f64,
    },
    /// `|period_days - target_period_days| > max_period_err_days`.
    BadPeriod {
        /// Signed difference `period_days - target_period_days` (`days`).
        diff_days: f64,
        /// Final pulsation period (`days`).
        period_days: f64,
        /// Target period from `x_ctrl(1)` (`days`).
        target_period_days: f64,
        /// Maximum allowed `|period_days - target_period_days|` (`days`).
        max_period_err_days: f64,
        /// Cumulative relative energy error.
        rel_run_e_err: f64,
        /// Maximum allowed `|rel_run_E_err|`.
        max_rel_run_e_err: f64,
    },
}

impl fmt::Display for RspVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::GoodMatch {
                period_days,
                target_period_days,
                max_period_err_days,
                rel_run_e_err,
                max_rel_run_e_err,
            } => write!(
                f,
                "good match for period {period_days:.16} \
                 {target_period_days:.16} (limit {max_period_err_days:e} d, \
                 rel_run_E_err {rel_run_e_err:.6e}, \
                 limit {max_rel_run_e_err:e})"
            ),
            Self::BadEnergy {
                rel_run_e_err,
                max_rel_run_e_err,
            } => {
                write!(
                    f,
                    "*** BAD rel_run_E_error *** {rel_run_e_err:.16e} \
                     (limit {max_rel_run_e_err:e})"
                )
            }
            Self::BadPeriod {
                diff_days,
                period_days,
                target_period_days,
                max_period_err_days,
                rel_run_e_err,
                max_rel_run_e_err,
            } => write!(
                f,
                "*** BAD *** {diff_days:.16e} {period_days:.16} \
                 {target_period_days:.16} (limit {max_period_err_days:e} d, \
                 rel_run_E_err {rel_run_e_err:.6e}, \
                 limit {max_rel_run_e_err:e})"
            ),
        }
    }
}

const RSP_CEPHEID_CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("rsp_period_stop"),
        reads: "src/run_star_extras.f90:104, 105",
    },
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("rsp_verdict"),
        reads: "src/run_star_extras.f90:109",
    },
    ControlDecl {
        name: "x_character_ctrl(10)",
        usage: ControlUse::OutputOnly("LINA mode summary output path"),
        reads: "src/run_star_extras.f90:67, 84, 88",
    },
];

const RSP_CEPHEID_NOT_WRITTEN: &[&str] = &[
    "8 extra history columns (src/run_star_extras.f90:153-183)",
    "1 extra profile column (src/run_star_extras.f90:186-218)",
    "optional LINA mode file from x_character_ctrl(10) \
     (src/run_star_extras.f90:67-88)",
];

const RSP_SIBLING_CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("rsp_period_stop"),
        reads: "src/run_star_extras.f90:103, 104",
    },
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("rsp_verdict"),
        reads: "src/run_star_extras.f90:108",
    },
    ControlDecl {
        name: "x_character_ctrl(10)",
        usage: ControlUse::OutputOnly("LINA mode summary output path"),
        reads: "src/run_star_extras.f90:66, 83, 87",
    },
];

const RSP_SIBLING_NOT_WRITTEN: &[&str] = &[
    "8 extra history columns (src/run_star_extras.f90:152-182)",
    "1 extra profile column (src/run_star_extras.f90:185-217)",
    "optional LINA mode file from x_character_ctrl(10) \
     (src/run_star_extras.f90:66-87)",
];

const RSP_CEPHEID_DECL: Declaration = Declaration {
    extras_sha256:
        "67bf30006bd764fa3bf5f4f665ff9967df55b5a1f54852af684de23bba92b508",
    controls: RSP_CEPHEID_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: RSP_CEPHEID_NOT_WRITTEN,
};

const RSP_RR_LYRAE_DECL: Declaration = Declaration {
    extras_sha256:
        "65545ec0b482f4e7a45a01ff5087084ba30d5ac91a6603b05baef13ebff9d0ea",
    controls: RSP_SIBLING_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: RSP_SIBLING_NOT_WRITTEN,
};

const RSP_DELTA_SCUTI_DECL: Declaration = Declaration {
    extras_sha256:
        "bb8d551831ef62ac168603a1f41430d1fce60335185dab65dc4ade9ed7dbf556",
    controls: RSP_SIBLING_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: RSP_SIBLING_NOT_WRITTEN,
};

const RSP_TYPE_II_CEPHEID_DECL: Declaration = Declaration {
    extras_sha256:
        "f59a369a1f7095b54e605286d8c37d9d62d2c25a41b2792135d0bba1d261bf9e",
    controls: RSP_SIBLING_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: RSP_SIBLING_NOT_WRITTEN,
};

const RSP_SAVE_AND_LOAD_NOT_WRITTEN: &[&str] =
    &["optional LINA mode file from x_character_ctrl(10) \
     (src/run_star_extras.f90:67-88)"];

const RSP_SAVE_AND_LOAD_DECL: Declaration = Declaration {
    extras_sha256:
        "281d328a4fdaf7a9c28cb5276c658593a21ee2f6f9b65ba2819cbcf15571d37e",
    controls: RSP_CEPHEID_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: RSP_SAVE_AND_LOAD_NOT_WRITTEN,
};

/// Case declaration, period stop count, and verdict tolerances for one `RSP`
/// test-suite case.
#[derive(Debug, Clone, Copy)]
pub struct RspCase {
    /// Upstream `run_star_extras.f90` declaration.
    pub decl: &'static Declaration,
    /// Number of completed pulsation cycles before terminating (`x_integer_ctrl(1)`).
    pub target_periods: usize,
    /// Target pulsation period in days (`x_ctrl(1)`).
    pub target_period_days: f64,
    /// Maximum allowed `|rel_run_E_err|` in the case's verdict check.
    pub max_rel_run_e_err: f64,
    /// Maximum allowed `|period_days - target_period_days|` in the verdict check.
    pub max_period_err_days: f64,
}

impl RspCase {
    /// Returns the declaration and verdict tolerances for `case`, if it is one
    /// of the six supported `RSP` cases.
    #[must_use]
    pub fn spec_for(case: &str) -> Option<(&'static Declaration, f64, f64)> {
        match case {
            "rsp_Cepheid" | "rsp_BEP" | "rsp_Cepheid_6M" => {
                Some((&RSP_CEPHEID_DECL, 1.0e-5, 1.0e-2))
            }
            "rsp_RR_Lyrae" => Some((&RSP_RR_LYRAE_DECL, 1.0e-5, 1.0e-2)),
            "rsp_Delta_Scuti" | "rsp_BLAP" => {
                Some((&RSP_DELTA_SCUTI_DECL, 1.0e-5, 1.0e-2))
            }
            "rsp_Type_II_Cepheid" => {
                Some((&RSP_TYPE_II_CEPHEID_DECL, 1.0e-4, 3.0e-2))
            }
            "rsp_save_and_load_file" => {
                Some((&RSP_SAVE_AND_LOAD_DECL, 1.0e-5, 1.0e-2))
            }
            _ => None,
        }
    }

    /// Builds an [`RspCase`] for `case` from intake `values`.
    ///
    /// # Errors
    /// Returns an error if `x_integer_ctrl(1)` or `x_ctrl(1)` cannot be parsed.
    pub fn from_values(
        case: &str,
        values: &dyn CaseValues,
    ) -> Result<Option<Self>, String> {
        let Some((decl, max_rel_run_e_err, max_period_err_days)) =
            Self::spec_for(case)
        else {
            return Ok(None);
        };
        let target_periods = match values.value("x_integer_ctrl(1)") {
            Some(raw) => {
                let n: i64 = raw.trim().parse().map_err(|e| {
                    format!("{case}: bad x_integer_ctrl(1)={raw:?}: {e}")
                })?;
                if n > 0 {
                    usize::try_from(n).map_err(|e| {
                        format!("{case}: x_integer_ctrl(1)={n}: {e}")
                    })?
                } else {
                    0
                }
            }
            None => 0,
        };
        let target_period_days = match values.value("x_ctrl(1)") {
            Some(raw) => {
                let norm = raw.trim().replace(['d', 'D'], "e");
                norm.parse::<f64>().map_err(|e| {
                    format!("{case}: bad x_ctrl(1)={raw:?}: {e}")
                })?
            }
            None => 0.0,
        };
        Ok(Some(Self {
            decl,
            target_periods,
            target_period_days,
            max_rel_run_e_err,
            max_period_err_days,
        }))
    }

    /// Evaluates the case's end-of-run energy and period check against an
    /// explicit `target_period_days`.
    #[must_use]
    pub fn verdict_for(
        &self,
        period_days: f64,
        target_period_days: f64,
        rel_run_e_err: f64,
    ) -> RspVerdict {
        if rel_run_e_err.abs() > self.max_rel_run_e_err {
            return RspVerdict::BadEnergy {
                rel_run_e_err,
                max_rel_run_e_err: self.max_rel_run_e_err,
            };
        }
        let diff_days = period_days - target_period_days;
        if diff_days.abs() > self.max_period_err_days {
            return RspVerdict::BadPeriod {
                diff_days,
                period_days,
                target_period_days,
                max_period_err_days: self.max_period_err_days,
                rel_run_e_err,
                max_rel_run_e_err: self.max_rel_run_e_err,
            };
        }
        RspVerdict::GoodMatch {
            period_days,
            target_period_days,
            max_period_err_days: self.max_period_err_days,
            rel_run_e_err,
            max_rel_run_e_err: self.max_rel_run_e_err,
        }
    }

    /// Evaluates the case's end-of-run energy and period check.
    #[must_use]
    pub fn verdict(&self, period_days: f64, rel_run_e_err: f64) -> RspVerdict {
        self.verdict_for(period_days, self.target_period_days, rel_run_e_err)
    }
}

impl StarHooks for RspCase {
    fn declaration(&self) -> &Declaration {
        self.decl
    }

    fn rsp_verdict(
        &self,
        period_days: f64,
        target_period_days: Option<f64>,
        rel_run_e_err: f64,
    ) -> Option<String> {
        let target = target_period_days
            .or((self.target_period_days > 0.0)
                .then_some(self.target_period_days))?;
        Some(
            self.verdict_for(period_days, target, rel_run_e_err)
                .to_string(),
        )
    }
}

/// Builds [`RspCase`] hooks when `case` is one of the six supported `RSP`
/// cases.
///
/// # Errors
/// Propagates value-parsing errors from [`RspCase::from_values`].
pub fn for_case(
    case: &str,
    values: &dyn CaseValues,
) -> Result<Option<Box<dyn StarHooks>>, String> {
    RspCase::from_values(case, values)
        .map(|opt| opt.map(|c| Box::new(c) as Box<dyn StarHooks>))
}
