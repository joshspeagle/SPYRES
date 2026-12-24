// SPDX-License-Identifier: GPL-3.0-or-later
//! The speed preset and its two dials (`docs/design/spyres-engine-v030.md`
//! §4).
//!
//! **Accuracy** scales the error budget: every effect is a numerical error
//! that shrinks as the value falls. **Fidelity** chooses the physical model:
//! below `full`, components may substitute declared model approximations.
//! The two are kept apart so that resolution error (which converges) is
//! never mixed with model error (which does not). Calibration of the preset
//! mapping is `#2207`.

use std::fmt;

use crate::error::ConfigError;

/// The accuracy dial: a multiplier on every tolerance of the error budget.
///
/// `One` is calibrated to the resolution of MESA's default controls on the
/// canaries; `Two` doubles every tolerance, `Half` halves it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum Accuracy {
    /// `0.5`: tighter than the default.
    Half,
    /// `1`: the default.
    #[default]
    One,
    /// `2`.
    Two,
    /// `4`.
    Four,
    /// `8`: the coarsest setting.
    Eight,
}

impl Accuracy {
    /// The tolerance multiplier (dimensionless).
    #[must_use]
    pub const fn factor(self) -> f64 {
        match self {
            Self::Half => 0.5,
            Self::One => 1.0,
            Self::Two => 2.0,
            Self::Four => 4.0,
            Self::Eight => 8.0,
        }
    }

    /// Parses the value written in configuration files.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidSetting`] unless `value` is one of
    /// `0.5`, `1`, `2`, `4`, `8`.
    pub fn from_factor(value: f64) -> Result<Self, ConfigError> {
        [Self::Half, Self::One, Self::Two, Self::Four, Self::Eight]
            .into_iter()
            .find(|a| a.factor().to_bits() == value.to_bits())
            .ok_or_else(|| ConfigError::InvalidSetting {
                name: "accuracy",
                value: value.to_string(),
            })
    }
}

/// The fidelity dial: which physical model is solved.
///
/// Ordered `Low < Reduced < Full`. A component declares the highest
/// fidelity it may run at ([`crate::recipe::Component::max_fidelity`]); a
/// model approximation declares `Reduced` or `Low` and is refused at
/// `Full`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum Fidelity {
    /// Coarse substitutes allowed (NSE tables, smaller networks); indicators
    /// may be advisory only.
    Low,
    /// Declared model approximations with per-zone indicators and fallback
    /// to the full model (adaptive networks, QSE groups, subspace tables).
    Reduced,
    /// The full model of the configuration; only numerical approximations
    /// that converge with accuracy, and approved in-band departures.
    #[default]
    Full,
}

impl fmt::Display for Fidelity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Low => "low",
            Self::Reduced => "reduced",
            Self::Full => "full",
        })
    }
}

/// The user-facing speed preset.
///
/// The preset sets accuracy and fidelity only; the arithmetic setting
/// (`exact`, `fast`) is independent of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpeedPreset {
    /// Production runs: accuracy `1`, fidelity `full`.
    #[default]
    Full,
    /// Faster runs with the full physics: accuracy `2`, fidelity `full`.
    Balanced,
    /// Prototyping with declared model approximations: accuracy `4`,
    /// fidelity `reduced`.
    Approximate,
    /// Quick exploration and scans: accuracy `8`, fidelity `low`.
    Sketch,
}

impl SpeedPreset {
    /// The preset's name as written in configuration files and records.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Balanced => "balanced",
            Self::Approximate => "approximate",
            Self::Sketch => "sketch",
        }
    }

    /// Parses the value written in configuration files.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidSetting`] unless `value` is one of
    /// `full`, `balanced`, `approximate`, `sketch`.
    pub fn parse(value: &str) -> Result<Self, ConfigError> {
        [Self::Full, Self::Balanced, Self::Approximate, Self::Sketch]
            .into_iter()
            .find(|p| p.as_str() == value)
            .ok_or_else(|| ConfigError::InvalidSetting {
                name: "preset",
                value: value.to_owned(),
            })
    }

    /// The dials this preset maps to (proposal, tuned under `#2207`).
    #[must_use]
    pub const fn dials(self) -> Dials {
        let (accuracy, fidelity) = match self {
            Self::Full => (Accuracy::One, Fidelity::Full),
            Self::Balanced => (Accuracy::Two, Fidelity::Full),
            Self::Approximate => (Accuracy::Four, Fidelity::Reduced),
            Self::Sketch => (Accuracy::Eight, Fidelity::Low),
        };
        Dials { accuracy, fidelity }
    }
}

/// The two expert dials, both recorded in every run record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Dials {
    /// Tolerance multiplier.
    pub accuracy: Accuracy,
    /// Physical-model level.
    pub fidelity: Fidelity,
}

impl Dials {
    /// Whether a run with these dials counts toward the speed target
    /// (only `full` fidelity does).
    #[must_use]
    pub fn counts_for_speed_target(&self) -> bool {
        self.fidelity == Fidelity::Full
    }
}

#[cfg(test)]
mod tests {
    use super::{Accuracy, Fidelity, SpeedPreset};

    #[test]
    fn presets_map_to_the_design_table() {
        let d = SpeedPreset::Balanced.dials();
        assert_eq!((d.accuracy, d.fidelity), (Accuracy::Two, Fidelity::Full));
        assert!(SpeedPreset::Full.dials().counts_for_speed_target());
        assert!(!SpeedPreset::Approximate.dials().counts_for_speed_target());
        assert_eq!(SpeedPreset::Sketch.dials().accuracy.factor(), 8.0);
    }

    #[test]
    fn preset_names_round_trip_and_the_old_fast_name_is_refused() {
        for p in [
            SpeedPreset::Full,
            SpeedPreset::Balanced,
            SpeedPreset::Approximate,
            SpeedPreset::Sketch,
        ] {
            assert_eq!(SpeedPreset::parse(p.as_str()), Ok(p));
        }
        assert!(SpeedPreset::parse("fast").is_err());
    }

    #[test]
    fn accuracy_accepts_only_the_five_dial_values() {
        assert_eq!(Accuracy::from_factor(0.5), Ok(Accuracy::Half));
        assert!(Accuracy::from_factor(3.0).is_err());
        assert!(
            Fidelity::Low < Fidelity::Reduced
                && Fidelity::Reduced < Fidelity::Full
        );
    }
}
