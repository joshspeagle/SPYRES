// SPDX-License-Identifier: GPL-3.0-or-later
//! `hot_cool_wind` end-of-run check
//! (`star/test_suite/hot_cool_wind/src/run_star_extras.f90:69-90`).

use spyres_next_star::consts::M_SUN;
use spyres_next_star::hooks::{
    CheckVerdict, Declaration, EndView, Ending, StarHooks,
};

use crate::CaseValues;

/// Lower bound on final stellar mass (`Msun`, `src/run_star_extras.f90:82`).
pub const MASS_LOW_MSUN: f64 = 6.73;

/// Upper bound on final stellar mass (`Msun`, `src/run_star_extras.f90:82`).
pub const MASS_HIGH_MSUN: f64 = 6.77;

/// Declaration for `star/test_suite/hot_cool_wind/src/run_star_extras.f90`
/// at MESA `26.4.1`.
pub const HOT_COOL_WIND_DECL: Declaration = Declaration {
    extras_sha256:
        "c3933ef9b055130c7265b4320146efa7931e91ee1e419ecd44c1861da7695f43",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Hook implementing `hot_cool_wind`'s `extras_after_evolve` tolerance check
/// (`src/run_star_extras.f90:81-86`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotCoolWind {
    /// `log_L_upper_limit` from the run's `&controls` (default `4.1` in
    /// `inlist_hot_cool_wind:41`).
    pub log_l_upper_limit: f64,
}

impl Default for HotCoolWind {
    fn default() -> Self {
        Self {
            log_l_upper_limit: 4.1,
        }
    }
}

impl HotCoolWind {
    /// Builds [`HotCoolWind`] from intake values, reading `log_L_upper_limit`
    /// if present.
    ///
    /// # Errors
    /// Returns an error if `log_L_upper_limit` is present and cannot be parsed
    /// as a finite float.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let log_l_upper_limit = match values.value("log_L_upper_limit") {
            Some(raw) => {
                let norm = raw.trim().replace(['d', 'D'], "e");
                let v = norm.parse::<f64>().map_err(|e| {
                    format!("hot_cool_wind: log_L_upper_limit={raw:?}: {e}")
                })?;
                if !v.is_finite() {
                    return Err(format!(
                        "hot_cool_wind: log_L_upper_limit={raw:?} is not finite"
                    ));
                }
                v
            }
            None => 4.1,
        };
        Ok(Self { log_l_upper_limit })
    }

    /// Evaluates MESA's check `log_L >= log_L_upper_limit && 6.73 < M < 6.77`
    /// (`src/run_star_extras.f90:81-86`).
    #[must_use]
    pub fn evaluate_end(
        &self,
        log_l: f64,
        mass_msun: f64,
        stop: &str,
    ) -> Ending {
        let values = vec![
            ("star_mass", mass_msun),
            ("log_L", log_l),
            ("log_L_upper_limit", self.log_l_upper_limit),
        ];
        if stop.starts_with("max_steps") {
            return Ending {
                values,
                lines: vec![format!(
                    "hot_cool_wind: end check not reached ({stop})"
                )],
                verdict: CheckVerdict::None,
            };
        }
        let ok = log_l.is_finite()
            && mass_msun.is_finite()
            && log_l >= self.log_l_upper_limit
            && mass_msun > MASS_LOW_MSUN
            && mass_msun < MASS_HIGH_MSUN;
        if ok {
            Ending {
                values,
                lines: vec![format!(
                    "all values are within tolerance (log_L={log_l:.6} >= \
                     {:.6}, star_mass={mass_msun:.6} in \
                     ({MASS_LOW_MSUN}, {MASS_HIGH_MSUN}))",
                    self.log_l_upper_limit
                )],
                verdict: CheckVerdict::Passed,
            }
        } else {
            Ending {
                values,
                lines: vec![format!(
                    "test failed! (log_L={log_l:.6}, limit >= {:.6}; \
                     star_mass={mass_msun:.6}, limit \
                     ({MASS_LOW_MSUN}, {MASS_HIGH_MSUN}))",
                    self.log_l_upper_limit
                )],
                verdict: CheckVerdict::Failed,
            }
        }
    }
}

impl StarHooks for HotCoolWind {
    fn declaration(&self) -> &Declaration {
        &HOT_COOL_WIND_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let mass_msun = view.report.mstar() / M_SUN;
        let l_surf = view.report.l_surf();
        let log_l = if l_surf > 0.0 && l_surf.is_finite() {
            l_surf.log10()
        } else {
            f64::NAN
        };
        Ok(Some(self.evaluate_end(log_l, mass_msun, view.stop)))
    }
}

#[cfg(test)]
mod tests {
    use super::HotCoolWind;
    use spyres_next_star::hooks::CheckVerdict;

    #[test]
    fn checks_mass_window_and_luminosity_limit() {
        let h = HotCoolWind {
            log_l_upper_limit: 4.1,
        };
        let ok = h.evaluate_end(4.1, 6.75, "log_L_upper_limit");
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        assert!(ok.lines[0].contains("all values are within tolerance"));

        let bad_low_m = h.evaluate_end(4.1, 6.73, "log_L_upper_limit");
        assert_eq!(bad_low_m.verdict, CheckVerdict::Failed);
        assert!(bad_low_m.lines[0].contains("test failed!"));

        let bad_hi_m = h.evaluate_end(4.1, 6.77, "log_L_upper_limit");
        assert_eq!(bad_hi_m.verdict, CheckVerdict::Failed);

        let bad_l = h.evaluate_end(4.09, 6.75, "max_model_number");
        assert_eq!(bad_l.verdict, CheckVerdict::Failed);

        let early = h.evaluate_end(3.5, 7.0, "max_steps 10");
        assert_eq!(early.verdict, CheckVerdict::None);
    }
}
