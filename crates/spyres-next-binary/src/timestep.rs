// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary timestep controller (`binary_pick_next_timestep`) and hard-limit retry
//! checks.
//!
//! On finite in-domain inputs, matches `spyres-binary::step::timestep` (from
//! MESA `binary/private/binary_timestep.f90:33-322`) without depending on
//! `spyres-star`. Controls are separated from per-step state so `Default` on
//! [`BinaryTimestepControls`] represents MESA's `binary_controls.defaults`
//! values only.

use spyres_const::SECYER;
use spyres_math::{exp10, log10};

use crate::{require_finite, BinaryKernelError};

/// Limiting reason for the next binary timestep (`b_tlim_*`,
/// `binary_private_def.f90:223-231`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryTimestepReason {
    /// Companion-limited timestep (`b_companion`, code `1`).
    Companion,
    /// Roche-lobe gap change limit (`b_RL`, code `2`).
    RocheLobe,
    /// Orbital angular-momentum change limit (`b_jorb`, code `3`).
    AngularMomentum,
    /// Donor envelope-mass change limit (`b_envelope`, code `4`).
    EnvelopeMass,
    /// Orbital separation change limit (`b_separation`, code `5`).
    Separation,
    /// Eccentricity change limit (`b_eccentricity`, code `6`).
    Eccentricity,
    /// Component mass change limit (`b_deltam`, code `7`).
    ComponentMass,
}

impl BinaryTimestepReason {
    /// Returns MESA's `binary_dt_why_str` label
    /// (`binary_private_def.f90:223-231`).
    #[must_use]
    pub const fn as_mesa_str(self) -> &'static str {
        match self {
            Self::Companion => "b_companion",
            Self::RocheLobe => "b_RL",
            Self::AngularMomentum => "b_jorb",
            Self::EnvelopeMass => "b_envelope",
            Self::Separation => "b_separation",
            Self::Eccentricity => "b_eccentricity",
            Self::ComponentMass => "b_deltam",
        }
    }

    /// Returns MESA's 1-based integer reason code (`B_TLIM_*`).
    #[must_use]
    pub const fn mesa_code(self) -> i32 {
        match self {
            Self::Companion => 1,
            Self::RocheLobe => 2,
            Self::AngularMomentum => 3,
            Self::EnvelopeMass => 4,
            Self::Separation => 5,
            Self::Eccentricity => 6,
            Self::ComponentMass => 7,
        }
    }
}

/// Specific binary hard-limit violation triggered inside
/// `binary_pick_next_timestep` (`binary_timestep.f90:168-262`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryHardLimitViolation {
    /// Orbital angular-momentum relative change exceeded
    /// `fj_hard * time_delta_coeff`.
    FjHard,
    /// Donor envelope-mass relative change exceeded
    /// `fm_hard * time_delta_coeff`.
    FmHard,
    /// Donor Roche-lobe gap relative change exceeded
    /// `fr_hard * time_delta_coeff`.
    FrHardDonor,
    /// Accretor Roche-lobe gap relative change exceeded
    /// `fr_hard * time_delta_coeff`.
    FrHardAccretor,
    /// Orbital separation relative change exceeded
    /// `fa_hard * time_delta_coeff`.
    FaHard,
    /// Eccentricity relative change exceeded `fe_hard * time_delta_coeff`.
    FeHard,
    /// Donor mass relative change exceeded `fdm_hard * time_delta_coeff`.
    FdmHardDonor,
    /// Accretor mass relative change exceeded `fdm_hard * time_delta_coeff`.
    FdmHardAccretor,
}

impl BinaryHardLimitViolation {
    /// Whether this violation sets `have_to_reduce_timestep_due_to_j = .true.`
    /// (`binary_timestep.f90:173`).
    #[must_use]
    pub const fn reduces_timestep_due_to_j(self) -> bool {
        matches!(self, Self::FjHard)
    }
}

/// MESA `&binary_controls` timestep parameters only.
///
/// Defaults match `binary/defaults/binary_controls.defaults` verbatim.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinaryTimestepControls {
    /// Global timestep scaling factor (`time_delta_coeff`, line 203).
    pub time_delta_coeff: f64,
    /// Log-space timestep softening weight (`dt_softening_factor`, line 328).
    pub dt_softening_factor: f64,
    /// Donor envelope-mass relative change soft limit (`fm`, line 249).
    pub fm: f64,
    /// Donor envelope-mass relative change hard limit (`fm_hard`, line 250).
    pub fm_hard: f64,
    /// Floor on donor envelope mass in `fm` (`Msun`; `fm_limit`, line 282).
    pub fm_limit: f64,
    /// Relative Roche-lobe gap change soft limit (`fr`, line 253).
    pub fr: f64,
    /// Relative Roche-lobe gap change hard limit (`fr_hard`, line 254).
    pub fr_hard: f64,
    /// Floor on `|g_i|` in `fr` (dimensionless; `fr_limit`, line 283).
    pub fr_limit: f64,
    /// Minimum timestep floor for `fr` (`yr`; `fr_dt_limit`, line 294).
    pub fr_dt_limit: f64,
    /// Relative orbital angular-momentum change soft limit (`fj`, line 255).
    pub fj: f64,
    /// Relative orbital angular-momentum change hard limit (`fj_hard`,
    /// line 256).
    pub fj_hard: f64,
    /// Relative orbital separation change soft limit (`fa`, line 251).
    pub fa: f64,
    /// Relative orbital separation change hard limit (`fa_hard`, line 252).
    pub fa_hard: f64,
    /// Relative eccentricity change soft limit (`fe`, line 257).
    pub fe: f64,
    /// Relative eccentricity change hard limit (`fe_hard`, line 258).
    pub fe_hard: f64,
    /// Floor on `e` in `fe` (dimensionless; `fe_limit`, line 284).
    pub fe_limit: f64,
    /// Relative component mass change soft limit (`fdm`, line 308).
    pub fdm: f64,
    /// Relative component mass change hard limit (`fdm_hard`, line 309).
    pub fdm_hard: f64,
}

impl Default for BinaryTimestepControls {
    fn default() -> Self {
        Self {
            time_delta_coeff: 1.0,
            dt_softening_factor: 0.5,
            fm: 0.01,
            fm_hard: -1.0,
            fm_limit: 1.0e-3,
            fr: 0.10,
            fr_hard: -1.0,
            fr_limit: 1.0e-2,
            fr_dt_limit: 10.0,
            fj: 0.001,
            fj_hard: 0.01,
            fa: 0.01,
            fa_hard: 0.02,
            fe: 0.01,
            fe_hard: -1.0,
            fe_limit: 1.0e-1,
            fdm: 0.005,
            fdm_hard: 0.01,
        }
    }
}

/// Per-step dynamic state supplied to [`binary_pick_next_timestep`] and
/// [`check_binary_hard_limits`].
///
/// Intentionally does not implement `Default` so callers provide explicit
/// orbital and stellar values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinaryStepState {
    /// Completed donor step duration (`yr`; `s%time_step`).
    pub donor_time_step_yr: f64,
    /// Completed donor step duration (`s`; `s%dt`).
    pub donor_dt_sec: f64,
    /// Previous maximum binary timestep (`s`; `b%max_timestep`).
    pub max_timestep_sec: f64,
    /// Relative Roche-lobe gap for `[donor, accretor]` (dimensionless).
    pub rl_relative_gap: [f64; 2],
    /// Previous step relative Roche-lobe gap for `[donor, accretor]`.
    pub rl_relative_gap_old: [f64; 2],
    /// Current orbital angular momentum `J_orb` (`g cm^2 s^-1`).
    pub angular_momentum_j: f64,
    /// Previous orbital angular momentum `J_orb,old` (`g cm^2 s^-1`).
    pub angular_momentum_j_old: f64,
    /// Current orbital separation `a` (`cm`).
    pub separation: f64,
    /// Previous orbital separation `a_old` (`cm`).
    pub separation_old: f64,
    /// Current eccentricity `e` (dimensionless).
    pub eccentricity: f64,
    /// Previous eccentricity `e_old` (dimensionless).
    pub eccentricity_old: f64,
    /// Current donor envelope mass (`Msun`).
    pub env_donor: f64,
    /// Previous donor envelope mass (`Msun`).
    pub env_donor_old: f64,
    /// Current component masses `[m_donor, m_accretor]` (`g`).
    pub m: [f64; 2],
    /// Previous component masses `[m_donor_old, m_accretor_old]` (`g`).
    pub m_old: [f64; 2],
    /// Whether the companion is a point mass (`point_mass_i != 0`).
    pub is_point_mass_companion: bool,
    /// Whether this is the first evolutionary step of the run.
    pub doing_first_model_of_run: bool,
    /// Whether hard limits are suppressed on this step.
    pub ignore_hard_limits_this_step: bool,
}

fn validate_state_and_controls(
    state: &BinaryStepState,
    ctrl: &BinaryTimestepControls,
) -> Result<(), BinaryKernelError> {
    require_finite(state.donor_time_step_yr, "state.donor_time_step_yr")?;
    require_finite(state.donor_dt_sec, "state.donor_dt_sec")?;
    require_finite(state.max_timestep_sec, "state.max_timestep_sec")?;
    require_finite(state.rl_relative_gap[0], "state.rl_relative_gap[0]")?;
    require_finite(state.rl_relative_gap[1], "state.rl_relative_gap[1]")?;
    require_finite(
        state.rl_relative_gap_old[0],
        "state.rl_relative_gap_old[0]",
    )?;
    require_finite(
        state.rl_relative_gap_old[1],
        "state.rl_relative_gap_old[1]",
    )?;
    require_finite(state.angular_momentum_j, "state.angular_momentum_j")?;
    require_finite(
        state.angular_momentum_j_old,
        "state.angular_momentum_j_old",
    )?;
    require_finite(state.separation, "state.separation")?;
    require_finite(state.separation_old, "state.separation_old")?;
    require_finite(state.eccentricity, "state.eccentricity")?;
    require_finite(state.eccentricity_old, "state.eccentricity_old")?;
    require_finite(state.env_donor, "state.env_donor")?;
    require_finite(state.env_donor_old, "state.env_donor_old")?;
    require_finite(state.m[0], "state.m[0]")?;
    require_finite(state.m[1], "state.m[1]")?;
    require_finite(state.m_old[0], "state.m_old[0]")?;
    require_finite(state.m_old[1], "state.m_old[1]")?;
    require_finite(ctrl.time_delta_coeff, "ctrl.time_delta_coeff")?;
    require_finite(ctrl.dt_softening_factor, "ctrl.dt_softening_factor")?;
    require_finite(ctrl.fm, "ctrl.fm")?;
    require_finite(ctrl.fm_hard, "ctrl.fm_hard")?;
    require_finite(ctrl.fm_limit, "ctrl.fm_limit")?;
    require_finite(ctrl.fr, "ctrl.fr")?;
    require_finite(ctrl.fr_hard, "ctrl.fr_hard")?;
    require_finite(ctrl.fr_limit, "ctrl.fr_limit")?;
    require_finite(ctrl.fr_dt_limit, "ctrl.fr_dt_limit")?;
    require_finite(ctrl.fj, "ctrl.fj")?;
    require_finite(ctrl.fj_hard, "ctrl.fj_hard")?;
    require_finite(ctrl.fa, "ctrl.fa")?;
    require_finite(ctrl.fa_hard, "ctrl.fa_hard")?;
    require_finite(ctrl.fe, "ctrl.fe")?;
    require_finite(ctrl.fe_hard, "ctrl.fe_hard")?;
    require_finite(ctrl.fe_limit, "ctrl.fe_limit")?;
    require_finite(ctrl.fdm, "ctrl.fdm")?;
    require_finite(ctrl.fdm_hard, "ctrl.fdm_hard")
}

fn step_changes(state: &BinaryStepState) -> (f64, f64, f64, f64, f64) {
    if state.doing_first_model_of_run {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let env_change = if state.env_donor_old == 0.0 {
            0.0
        } else {
            state.env_donor - state.env_donor_old
        };
        let rel_gap_change_d = if state.rl_relative_gap_old[0] == 0.0 {
            0.0
        } else {
            state.rl_relative_gap_old[0] - state.rl_relative_gap[0]
        };
        let j_change = if state.angular_momentum_j_old == 0.0 {
            0.0
        } else {
            state.angular_momentum_j - state.angular_momentum_j_old
        };
        let sep_change = if state.separation_old == 0.0 {
            0.0
        } else {
            state.separation - state.separation_old
        };
        let e_change = if state.eccentricity_old == 0.0 {
            0.0
        } else {
            state.eccentricity - state.eccentricity_old
        };
        (env_change, rel_gap_change_d, j_change, sep_change, e_change)
    }
}

/// Evaluates the next maximum binary timestep (`s`) and limiting reason,
/// matching the soft-limit part of `binary_pick_next_timestep`
/// (`binary/private/binary_timestep.f90:99-283`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any input is non-finite, or
/// [`BinaryKernelError::InvalidTimestepLimit`] if no limit equals the minimum.
#[allow(clippy::float_cmp, clippy::similar_names)]
pub fn binary_pick_next_timestep(
    state: &BinaryStepState,
    ctrl: &BinaryTimestepControls,
) -> Result<(f64, BinaryTimestepReason), BinaryKernelError> {
    validate_state_and_controls(state, ctrl)?;

    let dt_yr = state.donor_time_step_yr;
    let c_dt = ctrl.time_delta_coeff;
    let limit_dt =
        |rel: f64, f_lim: f64| dt_yr / (rel / (f_lim * c_dt) + 1.0e-99);

    let prev_max = if state.max_timestep_sec < 0.0 {
        state.donor_dt_sec
    } else {
        state.max_timestep_sec
    };

    let (env_change, rel_gap_change_d, j_change, sep_change, e_change) =
        step_changes(state);

    let mut dtm = 1.0e99_f64;
    let mut dtr = 1.0e99_f64;
    let mut dtj = 1.0e99_f64;
    let mut dta = 1.0e99_f64;
    let mut dte = 1.0e99_f64;
    let mut dtdm = 1.0e99_f64;

    if ctrl.fj > 0.0 {
        let rj = (j_change / state.angular_momentum_j).abs();
        dtj = limit_dt(rj, ctrl.fj);
    }
    if ctrl.fm > 0.0 {
        let rm =
            (env_change / state.env_donor.max(ctrl.fm_limit)).abs();
        dtm = limit_dt(rm, ctrl.fm);
    }
    if ctrl.fr > 0.0 {
        let rr_d = (rel_gap_change_d
            / state.rl_relative_gap[0].abs().max(ctrl.fr_limit))
        .abs();
        let dtr_d = limit_dt(rr_d, ctrl.fr);
        let rel_gap_change_a = if state.rl_relative_gap_old[1] == 0.0 {
            0.0
        } else {
            state.rl_relative_gap_old[1] - state.rl_relative_gap[1]
        };
        let rr_a = (rel_gap_change_a
            / state.rl_relative_gap[1].abs().max(ctrl.fr_limit))
        .abs();
        dtr = limit_dt(rr_a, ctrl.fr).min(dtr_d);
    }
    if dtr < ctrl.fr_dt_limit {
        dtr = ctrl.fr_dt_limit;
    }
    if ctrl.fa > 0.0 {
        let ra = (sep_change / state.separation).abs();
        dta = limit_dt(ra, ctrl.fa);
    }
    if ctrl.fe > 0.0 {
        let re = (e_change / state.eccentricity.max(ctrl.fe_limit)).abs();
        dte = limit_dt(re, ctrl.fe);
    }
    if ctrl.fdm > 0.0 {
        let rdm_d = (state.m[0] - state.m_old[0]).abs() / state.m_old[0];
        dtdm = limit_dt(rdm_d, ctrl.fdm);
        let rdm_a = (state.m[1] - state.m_old[1]).abs() / state.m_old[1];
        dtdm = limit_dt(rdm_a, ctrl.fdm).min(dtdm);
    }

    let dt_set_raw = dtr.min(dtj).min(dtdm).min(dte.min(dtm).min(dta));
    let reason = if dt_set_raw == dtm {
        BinaryTimestepReason::EnvelopeMass
    } else if dt_set_raw == dtr {
        BinaryTimestepReason::RocheLobe
    } else if dt_set_raw == dtj {
        BinaryTimestepReason::AngularMomentum
    } else if dt_set_raw == dta {
        BinaryTimestepReason::Separation
    } else if dt_set_raw == dte {
        BinaryTimestepReason::Eccentricity
    } else if dt_set_raw == dtdm {
        BinaryTimestepReason::ComponentMass
    } else {
        return Err(BinaryKernelError::InvalidTimestepLimit(String::from(
            "Something wrong in binary timestep (binary_timestep.f90:280)",
        )));
    };
    let dt_set_yr = dt_set_raw.max(1.0e-7);

    let f_soft = ctrl.dt_softening_factor;
    let max_timestep_new = exp10(
        f_soft * log10(prev_max) + (1.0 - f_soft) * log10(dt_set_yr * SECYER),
    );
    Ok((max_timestep_new, reason))
}

/// Checks binary hard relative-change limits (`fm_hard`, `fr_hard`, `fj_hard`,
/// `fa_hard`, `fe_hard`, `fdm_hard`; `binary_timestep.f90:166-264`), returning
/// the first violated limit when `state.ignore_hard_limits_this_step` is
/// `false`.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any input is non-finite.
#[allow(clippy::similar_names)]
pub fn check_binary_hard_limits(
    state: &BinaryStepState,
    ctrl: &BinaryTimestepControls,
) -> Result<Option<BinaryHardLimitViolation>, BinaryKernelError> {
    validate_state_and_controls(state, ctrl)?;
    if state.ignore_hard_limits_this_step {
        return Ok(None);
    }
    let c_dt = ctrl.time_delta_coeff;
    let (env_change, rel_gap_change_d, j_change, sep_change, e_change) =
        step_changes(state);

    if ctrl.fj > 0.0 && ctrl.fj_hard > 0.0 {
        let rj = (j_change / state.angular_momentum_j).abs();
        if rj > ctrl.fj_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FjHard));
        }
    }
    if ctrl.fm > 0.0 && ctrl.fm_hard > 0.0 {
        let rm = (env_change / state.env_donor.max(ctrl.fm_limit)).abs();
        if rm > ctrl.fm_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FmHard));
        }
    }
    if ctrl.fr > 0.0 && ctrl.fr_hard > 0.0 {
        let rr_d = (rel_gap_change_d
            / state.rl_relative_gap[0].abs().max(ctrl.fr_limit))
        .abs();
        if rr_d > ctrl.fr_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FrHardDonor));
        }
        let rel_gap_change_a = if state.rl_relative_gap_old[1] == 0.0 {
            0.0
        } else {
            state.rl_relative_gap_old[1] - state.rl_relative_gap[1]
        };
        let rr_a = (rel_gap_change_a
            / state.rl_relative_gap[1].abs().max(ctrl.fr_limit))
        .abs();
        if rr_a > ctrl.fr_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FrHardAccretor));
        }
    }
    if ctrl.fa > 0.0 && ctrl.fa_hard > 0.0 {
        let ra = (sep_change / state.separation).abs();
        if ra > ctrl.fa_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FaHard));
        }
    }
    if ctrl.fe > 0.0 && ctrl.fe_hard > 0.0 {
        let re = (e_change / state.eccentricity.max(ctrl.fe_limit)).abs();
        if re > ctrl.fe_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FeHard));
        }
    }
    if ctrl.fdm > 0.0 && ctrl.fdm_hard > 0.0 {
        let rdm_d = (state.m[0] - state.m_old[0]).abs() / state.m_old[0];
        if rdm_d > ctrl.fdm_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FdmHardDonor));
        }
        let rdm_a = (state.m[1] - state.m_old[1]).abs() / state.m_old[1];
        if rdm_a > ctrl.fdm_hard * c_dt {
            return Ok(Some(BinaryHardLimitViolation::FdmHardAccretor));
        }
    }
    Ok(None)
}
