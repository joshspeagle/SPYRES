// SPDX-License-Identifier: GPL-3.0-or-later
//! Features a run lacks that act only after a condition the step's history
//! row can test (`#2225`, case intake class *not reached*).
//!
//! A case may ask for physics the engine does not have but that MESA turns
//! on only later in the evolution: the AGB wind after the RGB-to-AGB
//! switch, or a stop condition the run has not met yet. Such a case may
//! start; [`NotReached::met`] is tested after every accepted step, and the
//! run stops with an error on the first step where the condition holds,
//! because from there on it would no longer do what the case asks. The
//! tests are MESA's own, on the quantities of [`HistoryRow`], and trip at
//! or before the step where MESA would act.

use spyres_next_num::{Exact, MathPolicy};

use crate::run::HistoryRow;

/// The condition under which MESA turns the missing feature on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reach {
    /// `center_h1 < h1 .and. center_he4 < he4`, the switch to the AGB wind
    /// scheme (`star/private/winds.f90:157`). MESA also requires the
    /// surface to be cool enough for the cool wind; this test leaves that
    /// out and so trips at or before MESA's switch.
    CenterH1He4Below {
        /// Central H mass fraction bound (MESA's `0.01`).
        h1: f64,
        /// Central He-4 bound (`RGB_to_AGB_wind_switch`).
        he4: f64,
    },
    /// `Teff <= limit` (`do_one_utils.f90:958`), tested as
    /// `log10 Teff <= log10 limit` on the row.
    TeffAtMost(f64),
    /// `Teff >= limit` (`do_one_utils.f90:962`).
    TeffAtLeast(f64),
    /// `log_Teff <= limit` (`do_one_utils.f90:1005`).
    LogTeffAtMost(f64),
    /// `log_Teff >= limit`.
    LogTeffAtLeast(f64),
    /// `log_surface_luminosity <= limit` (`do_one_utils.f90:1045`).
    LogLAtMost(f64),
    /// `star_age >= limit` (yr; `do_one_utils.f90:769`).
    AgeAtLeast(f64),
    /// `star_mass <= limit` (Msun; `do_one_utils.f90:877`).
    MassAtMost(f64),
    /// `star_mass >= limit` (Msun; `do_one_utils.f90:881`).
    MassAtLeast(f64),
}

impl Reach {
    /// Whether the condition holds on `row`.
    #[must_use]
    pub fn met(&self, row: &HistoryRow) -> bool {
        match *self {
            Self::CenterH1He4Below { h1, he4 } => {
                row.center_h1 < h1 && row.center_he4 < he4
            }
            Self::TeffAtMost(t) => row.log_teff <= Exact::log10(t),
            Self::TeffAtLeast(t) => row.log_teff >= Exact::log10(t),
            Self::LogTeffAtMost(t) => row.log_teff <= t,
            Self::LogTeffAtLeast(t) => row.log_teff >= t,
            Self::LogLAtMost(l) => row.log_l <= l,
            Self::AgeAtLeast(a) => row.star_age >= a,
            Self::MassAtMost(m) => row.star_mass <= m,
            Self::MassAtLeast(m) => row.star_mass >= m,
        }
    }
}

/// A missing feature with the condition that turns it on.
#[derive(Debug, Clone, PartialEq)]
pub struct NotReached {
    /// The control that asks for it (MESA's name, lower case).
    pub control: String,
    /// When MESA turns it on.
    pub reach: Reach,
    /// What the engine lacks.
    pub lacks: String,
}

impl NotReached {
    /// Whether the condition holds on `row`.
    #[must_use]
    pub fn met(&self, row: &HistoryRow) -> bool {
        self.reach.met(row)
    }
}
