// SPDX-License-Identifier: GPL-3.0-or-later
//! Detached two-star lockstep binary driver (`#2205`, P13 Step 2).
//!
//! Coordinates two [`Engine<Exact, StarRecipe, _>`] instances in exact
//! lockstep (`age`, `dt`, `model_number`) without calling
//! [`Engine::enable_redo`]. Orbital angular-momentum losses follow MESA
//! `26.4.1` timing:
//! - `(qconv_core, qconv_env)` are snapshotted from the start-of-step accepted
//!   `(state, derived)` before `try_step`
//!   (`recalc_mix_info_after_evolve = .false.`, `controls.defaults:3681`,
//!   `evolve.f90:632`, `hydro_vars.f90:125`);
//! - end-of-step `(m, r)` are read from `trial_state`
//!   (`binary_evolve.f90:277-281, 289-293`);
//! - `jdot_gr`, `jdot_mb`, `jdot_ml` (`0.0` for windless detached), and
//!   `jdot_ls` (`0.0`) are evaluated with **end-of-step** `(m, r)`
//!   (`binary_evolve.f90:277-293`) and **start-of-step** `J_orb`, `a`, `P`,
//!   `rl`, and `e` (`binary_evolve.f90:312`), then `J_orb`, `a`, `P`, `rl`,
//!   and `rl_relative_gap` are updated (`:313-363`).

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use spyres_const::{AMU, CRAD, KERG, LSUN, MSUN, RSUN, SECYER, STANDARD_CGRAV};
use spyres_math::exp;
use spyres_next_engine::engine::{Prepared, TryResult, TryVerdict};
use spyres_next_engine::error::{EngineError, RetryCause};
use spyres_next_engine::extras::Extras;
use spyres_next_engine::mesh::MassRate;
use spyres_next_engine::products::MixingType;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_num::Exact;
use spyres_next_star::binary_diag::conv_core_and_env_q;
use spyres_next_star::conv_speed::MLT_VC;
use spyres_next_star::hooks::OtherWindRule;
use spyres_next_star::mixing::face_profile_with;
use spyres_next_star::mlt::{Convection, MixClass, MltOption};
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::run::{
    start_v_div_v_crit, wind_mass_rate, wind_mass_rate_with_hook,
};
use spyres_next_star::species::Species;
use spyres_next_star::{StarConfig, StarError, StarRecipe};

use crate::jdot::{
    cap_accretion_rate_with_radiation, check_jdot_mb_conditions,
    eval_bondi_hoyle_wind_fraction, eval_jdot_gr, eval_jdot_ls, eval_jdot_mb,
    eval_jdot_missing_wind, eval_jdot_ml, eval_kerr_r_isco_and_eq_mass,
    eval_mdot_edd, EddingtonParams, MagneticBrakingLimits,
    MagneticBrakingParams, MassLossRates, MissingWindParams,
    SpinOrbitComponent, SpinOrbitState,
};
use crate::orbit::{
    eval_j_orb, eval_l2_overflow_limit, eval_rl_relative_gap, eval_rlobe,
    period_from_separation, separation_from_j_orb, separation_from_period,
    BinaryOrbit,
};
use crate::ritter::{eval_kolb_mdot, eval_ritter_mdot_thin};
use crate::rlof::{
    donor_surface_state, removed_surface_x, smooth_and_cap_explicit_mdot,
    update_change_factor, ImplicitAction, ImplicitRitterSolver, MdotScheme,
    RlofControls,
};
use crate::tides::{ConvectiveEnvelopeInfo, SyncMode, SyncType};
use crate::timestep::{
    binary_pick_next_timestep, check_binary_hard_limits,
    BinaryHardLimitViolation, BinaryStepState, BinaryTimestepControls,
    BinaryTimestepReason,
};
use crate::BinaryKernelError;

/// Controls for detached two-star evolution (CGS / dimensionless defaults
/// matching MESA `binary_controls.defaults`).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryControls {
    /// Enable gravitational-wave angular-momentum loss (`do_jdot_gr`).
    pub do_jdot_gr: bool,
    /// Enable Rappaport, Verbunt & Joss (1983) magnetic braking
    /// (`do_jdot_mb`).
    pub do_jdot_mb: bool,
    /// Enable orbital angular-momentum loss due to system mass loss
    /// (`do_jdot_ml`).
    pub do_jdot_ml: bool,
    /// Enable spin-orbit angular-momentum exchange (`do_jdot_ls`).
    pub do_jdot_ls: bool,
    /// Enable missing accretor wind angular-momentum loss
    /// (`do_jdot_missing_wind`, default `false`).
    pub do_jdot_missing_wind: bool,
    /// Fraction of transferred mass lost from the donor vicinity
    /// (`mass_transfer_alpha`).
    pub mass_transfer_alpha: f64,
    /// Fraction of transferred mass lost from the accretor vicinity
    /// (`mass_transfer_beta`).
    pub mass_transfer_beta: f64,
    /// Fraction of transferred mass lost from a circumbinary coplanar toroid
    /// (`mass_transfer_delta`).
    pub mass_transfer_delta: f64,
    /// Dimensionless circumbinary coplanar toroid radius
    /// (`mass_transfer_gamma`).
    pub mass_transfer_gamma: f64,
    /// Whether the companion is modeled as a point mass (`point_mass_i != 0`).
    pub is_point_mass_companion: bool,
    /// Cap point-mass accretion at the Eddington rate
    /// (`limit_retention_by_mdot_edd`).
    pub limit_retention_by_mdot_edd: bool,
    /// Use electron-scattering opacity `0.2 * (1 + X_surf)` for `mdot_edd`
    /// (`use_es_opacity_for_mdot_edd`, default `true`).
    pub use_es_opacity_for_mdot_edd: bool,
    /// Override radiative efficiency `eta` when `> 0`
    /// (`use_this_for_mdot_edd_eta`).
    pub use_this_for_mdot_edd_eta: f64,
    /// Override Eddington rate (`Msun yr^-1`) when `> 0`
    /// (`use_this_for_mdot_edd`).
    pub use_this_for_mdot_edd_msun_yr: f64,
    /// Equivalent zero-spin BH mass (`Msun`; `< 0` uses initial `m2`).
    pub eq_initial_bh_mass_msun: f64,
    /// Dimensionless Kerr spin parameter for point-mass BH accretor
    /// (`initial_bh_spin`, clamped to `[0, 1]`).
    pub initial_bh_spin: f64,
    /// Subtract rest-mass energy radiated away from point-mass accretion
    /// (`use_radiation_corrected_transfer_rate`).
    pub use_radiation_corrected_transfer_rate: bool,
    /// Enable Bondi-Hoyle-Lyttleton wind accretion from star 1
    /// (`do_wind_mass_transfer_1`).
    pub do_wind_mass_transfer_1: bool,
    /// BHL wind accretion efficiency parameter (`wind_BH_alpha_1`, default
    /// `1.5`).
    pub wind_bh_alpha_1: f64,
    /// BHL wind velocity factor (`wind_BH_beta_1`, default `0.125`).
    pub wind_bh_beta_1: f64,
    /// Maximum fraction of wind captured (`max_wind_transfer_fraction_1`,
    /// default `0.5`).
    pub max_wind_transfer_fraction_1: f64,
    /// Enable tidal synchronization torques (`do_tidal_sync`).
    pub do_tidal_sync: bool,
    /// Synchronize star 1 initially to orbital period
    /// (`do_initial_orbit_sync_1`).
    pub do_initial_orbit_sync_1: bool,
    /// Tidal synchronization timescale law (`sync_type_1`).
    pub sync_type_1: SyncType,
    /// Tidal angular-momentum deposition mode (`sync_mode_1`).
    pub sync_mode_1: SyncMode,
    /// Tidal strength multiplier (`Ftid_1`, default `1.0`).
    pub f_tid_1: f64,
    /// Synchronize star 2 initially to orbital period
    /// (`do_initial_orbit_sync_2`).
    pub do_initial_orbit_sync_2: bool,
    /// Tidal synchronization timescale law for star 2 (`sync_type_2`).
    pub sync_type_2: SyncType,
    /// Tidal angular-momentum deposition mode for star 2 (`sync_mode_2`).
    pub sync_mode_2: SyncMode,
    /// Tidal strength multiplier for star 2 (`Ftid_2`, default `1.0`).
    pub f_tid_2: f64,
    /// Terminate when either star overflows its Roche lobe at start
    /// (`terminate_if_initial_overflow`, default `true`).
    pub terminate_if_initial_overflow: bool,
    /// Case-A mass-transfer `varcontrol_target` (`varcontrol_case_a`,
    /// default `-1.0`, parsed and carried).
    pub varcontrol_case_a: f64,
    /// Case-B mass-transfer `varcontrol_target` (`varcontrol_case_b`,
    /// default `-1.0`, parsed and carried).
    pub varcontrol_case_b: f64,
    /// Main-sequence `varcontrol_target` (`varcontrol_ms`,
    /// default `-1.0`, parsed and carried).
    pub varcontrol_ms: f64,
    /// Post-MS `varcontrol_target` (`varcontrol_post_ms`,
    /// default `-1.0`, parsed and carried).
    pub varcontrol_post_ms: f64,
    /// Effective stellar `varcontrol_target` of `[star 1, star 2]`
    /// (defaults to MESA's `[1e-3, 1e-3]`, `controls.defaults:9758`).
    /// Used to refuse `varcontrol_{case_a,case_b,ms,post_ms} > 0` when they
    /// differ from a live star's own target until dynamic per-phase
    /// switching (`binary_timestep.f90:291-318`) is wired.
    pub star_varcontrol_targets: [f64; 2],
    /// Convective tidal damping exponent (`tidal_reduction`, default `2.0`).
    pub tidal_reduction: f64,
    /// Apply magnetic braking to the accretor as well as the donor
    /// (`include_accretor_mb`, defaults to `false`).
    pub include_accretor_mb: bool,
    /// Magnetic-braking index (`magnetic_braking_gamma`).
    pub magnetic_braking_gamma: f64,
    /// Apply Podsiadlowski et al. (2002) low-convective-envelope damping
    /// (`jdot_mb_scale_for_low_qconv_env`).
    pub jdot_mb_scale_for_low_qconv_env: bool,
    /// Mass-fraction damping scale (`jdot_mb_mass_frac_for_scale`).
    pub jdot_mb_mass_frac_for_scale: f64,
    /// Activation thresholds for magnetic braking.
    pub jdot_mb_limits: MagneticBrakingLimits,
    /// Multiplier on total orbital angular-momentum loss (`jdot_multiplier`).
    pub jdot_multiplier: f64,
    /// Soft and hard binary timestep controls.
    pub timestep: BinaryTimestepControls,
    /// Retry cut factor on `FjHard` or non-positive `J_orb`
    /// (`dt_reduction_factor_for_j`).
    pub dt_reduction_factor_for_j: f64,
    /// Retry cut factor on non-`J` binary hard limits.
    ///
    /// Mirrors MESA's star retry reduction factor
    /// `timestep_factor_for_retries = 0.5d0`
    /// (`star/defaults/controls.defaults:9705`), rather than a separate
    /// `&binary_controls` parameter; `dt_reduction_factor_for_j = 0.1d0`
    /// (`binary/defaults/binary_controls.defaults:361`) applies specifically
    /// to `fj_hard` / non-positive `J_orb`, while non-`J` binary hard limits
    /// fall back to the star retry factor.
    pub dt_reduction_factor_for_hard_limit: f64,
    /// Terminate if accretor relative gap exceeds this value
    /// (`accretor_overflow_terminate`).
    pub accretor_overflow_terminate: f64,
    /// Terminate on outer `L_2` overflow (`terminate_if_L2_overflow`).
    pub terminate_if_l2_overflow: bool,
    /// Maximum synchronized retries per step.
    pub max_tries: u32,
    /// Minimum allowed step (s).
    pub min_dt_s: f64,
    /// Maximum allowed step (s).
    pub max_dt_s: f64,
    /// Controls forwarded to [`Report`] (carrying MESA defaults
    /// `he_core_boundary_h1_fraction = 0.1` and `min_boundary_fraction = 0.1`,
    /// `star/defaults/controls.defaults:872, 929`) for `[star 1, star 2]`.
    pub report_controls: [ReportControls; 2],
    /// Suppress hard binary timestep limits on the next step.
    pub ignore_hard_limits_this_step: bool,
    /// Enable implicit conservative Ritter mass transfer (`#2205`, RLOF PR (b)).
    /// When `false` (default), behaves as a purely detached driver without
    /// calling `Engine::enable_redo` or `Engine::set_mass_rate`.
    pub do_rlof: bool,
    /// Suppress RLOF mass transfer and RLOF overflow termination while
    /// `true` (`ignore_rlof_flag`, default `false`).
    pub ignore_rlof_flag: bool,
    /// Compute specific angular momentum of accreted material following
    /// A.3.3 of de Mink et al. (2013) (`do_j_accretion`, default `false`).
    pub do_j_accretion: bool,
    /// Enable Roche-potential tidal distortion tables
    /// (`use_tidal_deformation`, default `false`).
    pub use_tidal_deformation: bool,
    /// Fallback `initial_period_in_days` for synchronicity blending when
    /// current period is unset (`<= 0`).
    pub initial_period_in_days: f64,
    /// Synchronicity sigmoid midpoint (`f_sync_switch_from_rot_defor`).
    pub f_sync_switch_from_rot_defor: f64,
    /// Synchronicity sigmoid width (`f_sync_switch_width`).
    pub f_sync_switch_width: f64,
    /// Synchronicity sigmoid cutoff (`f_sync_switch_lim`).
    pub f_sync_switch_lim: f64,
    /// Controls for implicit conservative Ritter RLOF (used when `do_rlof` is
    /// `true`).
    pub rlof: RlofControls,
    /// Retry cut factor when implicit RLOF exceeds `max_tries_to_achieve`.
    pub dt_reduction_factor_for_implicit_rlo: f64,
    /// Keep star 1 as donor outside `"contact"` (`keep_donor_fixed`,
    /// MESA default `.true.`).
    pub keep_donor_fixed: bool,
    /// Maximum `|mtransfer_rate|` (`Msun yr^-1`) allowing a donor switch
    /// (`mdot_limit_donor_switch`, MESA default `1e-20`).
    pub mdot_limit_donor_switch: f64,
    /// Print implicit RLOF solver / donor-switch progress
    /// (`report_rlo_solver_progress`).
    pub report_rlo_solver_progress: bool,
    /// Donor star index (`0` = star 1, `1` = star 2).
    pub donor_index: usize,
}

impl Default for BinaryControls {
    fn default() -> Self {
        Self {
            do_jdot_gr: true,
            do_jdot_mb: true,
            do_jdot_ml: true,
            do_jdot_ls: false,
            do_jdot_missing_wind: false,
            mass_transfer_alpha: 0.0,
            mass_transfer_beta: 0.0,
            mass_transfer_delta: 0.0,
            mass_transfer_gamma: 0.0,
            is_point_mass_companion: false,
            limit_retention_by_mdot_edd: false,
            use_es_opacity_for_mdot_edd: true,
            use_this_for_mdot_edd_eta: -1.0,
            use_this_for_mdot_edd_msun_yr: -1.0,
            eq_initial_bh_mass_msun: -1.0,
            initial_bh_spin: 0.0,
            use_radiation_corrected_transfer_rate: false,
            do_wind_mass_transfer_1: false,
            wind_bh_alpha_1: 1.5,
            wind_bh_beta_1: 0.125,
            max_wind_transfer_fraction_1: 0.5,
            do_tidal_sync: false,
            do_initial_orbit_sync_1: false,
            sync_type_1: SyncType::HutConv,
            sync_mode_1: SyncMode::Uniform,
            f_tid_1: 1.0,
            do_initial_orbit_sync_2: false,
            sync_type_2: SyncType::HutConv,
            sync_mode_2: SyncMode::Uniform,
            f_tid_2: 1.0,
            terminate_if_initial_overflow: true,
            varcontrol_case_a: -1.0,
            varcontrol_case_b: -1.0,
            varcontrol_ms: -1.0,
            varcontrol_post_ms: -1.0,
            star_varcontrol_targets: [1.0e-3, 1.0e-3],
            tidal_reduction: 2.0,
            include_accretor_mb: false,
            magnetic_braking_gamma: 3.0,
            jdot_mb_scale_for_low_qconv_env: true,
            jdot_mb_mass_frac_for_scale: 0.02,
            jdot_mb_limits: MagneticBrakingLimits::default(),
            jdot_multiplier: 1.0,
            timestep: BinaryTimestepControls::default(),
            dt_reduction_factor_for_j: 0.1,
            dt_reduction_factor_for_hard_limit: 0.5,
            accretor_overflow_terminate: 0.0,
            terminate_if_l2_overflow: false,
            max_tries: 12,
            min_dt_s: 1.0,
            max_dt_s: 1.0e9 * SECYER,
            report_controls: [ReportControls::default(); 2],
            ignore_hard_limits_this_step: false,
            do_rlof: false,
            ignore_rlof_flag: false,
            do_j_accretion: false,
            use_tidal_deformation: false,
            initial_period_in_days: 0.0,
            f_sync_switch_from_rot_defor:
                crate::roche_deformation::DEFAULT_F_SYNC_SWITCH_FROM_ROT_DEFOR,
            f_sync_switch_width:
                crate::roche_deformation::DEFAULT_F_SYNC_SWITCH_WIDTH,
            f_sync_switch_lim:
                crate::roche_deformation::DEFAULT_F_SYNC_SWITCH_LIM,
            rlof: RlofControls::default(),
            dt_reduction_factor_for_implicit_rlo: 0.5,
            keep_donor_fixed: true,
            mdot_limit_donor_switch: 1.0e-20,
            report_rlo_solver_progress: false,
            donor_index: 0,
        }
    }
}

/// Orbital and diagnostic state of a detached two-star binary (CGS).
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryState {
    /// Component masses `[star 1, star 2]` (`g`).
    pub m: [f64; 2],
    /// Component photospheric radii `[star 1, star 2]` (`cm`).
    pub r: [f64; 2],
    /// Component Roche-lobe radii `[star 1, star 2]` (`cm`).
    pub rl: [f64; 2],
    /// Relative Roche-lobe gaps `[star 1, star 2]` (dimensionless).
    pub rl_relative_gap: [f64; 2],
    /// Orbital separation (`cm`).
    pub separation: f64,
    /// Orbital period (`s`).
    pub period: f64,
    /// Orbital angular momentum (`g cm^2 s^-1`).
    pub angular_momentum_j: f64,
    /// Orbital eccentricity (dimensionless).
    pub eccentricity: f64,
    /// Binary age (`s`).
    pub age: f64,
    /// Accepted binary step count.
    pub model_number: u64,
    /// Previous maximum binary timestep (`s`; `< 0` uses donor `dt`).
    pub max_timestep_sec: f64,
    /// Last step `jdot_gr` (`g cm^2 s^-2`).
    pub jdot_gr: f64,
    /// Last step `jdot_mb` (`g cm^2 s^-2`).
    pub jdot_mb: f64,
    /// Last step `jdot_ml` (`g cm^2 s^-2`).
    pub jdot_ml: f64,
    /// Last step `jdot_ls` (`g cm^2 s^-2`).
    pub jdot_ls: f64,
    /// Last step `jdot_missing_wind` (`g cm^2 s^-2`).
    pub jdot_missing_wind: f64,
    /// Last step total `jdot` (`g cm^2 s^-2`).
    pub jdot: f64,
    /// Whether magnetic braking was active for `[star 1, star 2]`.
    pub using_jdot_mb: [bool; 2],
    /// Start-of-step convective-core mass fractions `[star 1, star 2]`.
    pub qconv_core: [f64; 2],
    /// Start-of-step convective-envelope mass fractions `[star 1, star 2]`.
    pub qconv_env: [f64; 2],
    /// Envelope masses `[star 1, star 2]` (`Msun`).
    pub env_mass_msun: [f64; 2],
    /// Last accepted mass-transfer rate (`g s^-1`, `<= 0` for mass loss from
    /// donor; `0.0` when detached).
    pub mtransfer_rate: f64,
    /// Multiplicative step factor carried across steps for implicit RLOF.
    pub change_factor: f64,
    /// Limiting reason of the last binary timestep calculation.
    pub dt_reason: Option<BinaryTimestepReason>,
}

impl BinaryState {
    /// Initializes a detached binary from component masses (`g`), radii
    /// (`cm`), orbital period (`s`), and eccentricity.
    ///
    /// # Errors
    /// Returns [`BinaryKernelError`] if any orbital parameter is out of
    /// domain or non-finite.
    pub fn from_period(
        m: [f64; 2],
        r: [f64; 2],
        period: f64,
        eccentricity: f64,
    ) -> Result<Self, BinaryKernelError> {
        let separation = separation_from_period(m[0], m[1], period)?;
        let orbit = BinaryOrbit {
            m_donor: m[0],
            m_accretor: m[1],
            separation,
            eccentricity,
        };
        let angular_momentum_j = eval_j_orb(orbit)?;
        let rl = [
            eval_rlobe(m[0], m[1], separation)?,
            eval_rlobe(m[1], m[0], separation)?,
        ];
        let rl_relative_gap = [
            eval_rl_relative_gap(r[0], rl[0], eccentricity)?,
            eval_rl_relative_gap(r[1], rl[1], eccentricity)?,
        ];
        Ok(Self {
            m,
            r,
            rl,
            rl_relative_gap,
            separation,
            period,
            angular_momentum_j,
            eccentricity,
            age: 0.0,
            model_number: 0,
            max_timestep_sec: -1.0,
            jdot_gr: 0.0,
            jdot_mb: 0.0,
            jdot_ml: 0.0,
            jdot_ls: 0.0,
            jdot_missing_wind: 0.0,
            jdot: 0.0,
            using_jdot_mb: [false, false],
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [m[0] / MSUN, m[1] / MSUN],
            mtransfer_rate: 0.0,
            change_factor: RlofControls::default().initial_change_factor,
            dt_reason: None,
        })
    }

    /// Initializes a binary from component masses (`g`), radii (`cm`),
    /// orbital separation (`cm`), and eccentricity.
    ///
    /// # Errors
    /// Returns [`BinaryKernelError`] if any orbital parameter is out of
    /// domain or non-finite.
    pub fn from_separation(
        m: [f64; 2],
        r: [f64; 2],
        separation: f64,
        eccentricity: f64,
    ) -> Result<Self, BinaryKernelError> {
        let period = period_from_separation(m[0], m[1], separation)?;
        let orbit = BinaryOrbit {
            m_donor: m[0],
            m_accretor: m[1],
            separation,
            eccentricity,
        };
        let angular_momentum_j = eval_j_orb(orbit)?;
        let rl = [
            eval_rlobe(m[0], m[1], separation)?,
            eval_rlobe(m[1], m[0], separation)?,
        ];
        let rl_relative_gap = [
            eval_rl_relative_gap(r[0], rl[0], eccentricity)?,
            eval_rl_relative_gap(r[1], rl[1], eccentricity)?,
        ];
        Ok(Self {
            m,
            r,
            rl,
            rl_relative_gap,
            separation,
            period,
            angular_momentum_j,
            eccentricity,
            age: 0.0,
            model_number: 0,
            max_timestep_sec: -1.0,
            jdot_gr: 0.0,
            jdot_mb: 0.0,
            jdot_ml: 0.0,
            jdot_ls: 0.0,
            jdot_missing_wind: 0.0,
            jdot: 0.0,
            using_jdot_mb: [false, false],
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [m[0] / MSUN, m[1] / MSUN],
            mtransfer_rate: 0.0,
            change_factor: RlofControls::default().initial_change_factor,
            dt_reason: None,
        })
    }
}

/// Inputs for one isolated detached orbit step ([`advance_detached_orbit_step`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetachedOrbitInputs {
    /// End-of-step component masses `[star 1, star 2]` (`g`).
    pub m_new: [f64; 2],
    /// End-of-step component radii `[star 1, star 2]` (`cm`).
    pub r_new: [f64; 2],
    /// Start-of-step convective-core mass fractions `[star 1, star 2]`.
    pub qconv_core: [f64; 2],
    /// Start-of-step convective-envelope mass fractions `[star 1, star 2]`.
    pub qconv_env: [f64; 2],
    /// End-of-step envelope masses `[star 1, star 2]` (`Msun`).
    pub env_mass_msun: [f64; 2],
    /// Step duration (`s`).
    pub dt: f64,
}

/// Successful detached orbit update before hard-limit/termination handling.
#[derive(Debug, Clone, PartialEq)]
pub struct DetachedOrbitAdvance {
    /// Updated orbital state.
    pub next: BinaryState,
    /// Triggered binary hard limit, if any.
    pub hard_limit: Option<BinaryHardLimitViolation>,
    /// Soft-limited next maximum binary timestep (`s`).
    pub next_max_timestep_s: f64,
    /// Limiting reason for `next_max_timestep_s`.
    pub reason: BinaryTimestepReason,
    /// Termination reason if an overflow guard fired.
    pub terminate: Option<String>,
}

/// Result of [`advance_detached_orbit_step`].
#[derive(Debug, Clone, PartialEq)]
pub enum DetachedOrbitStep {
    /// Orbit advanced cleanly (check `hard_limit` and `terminate`).
    Advanced(Box<DetachedOrbitAdvance>),
    /// Angular momentum became non-positive or non-finite; retry with
    /// `dt * dt_factor`.
    NegativeJ {
        /// Resulting angular momentum (`g cm^2 s^-1`).
        j_orb: f64,
        /// Recommended retry multiplier.
        dt_factor: f64,
    },
}

/// Error returned by [`BinaryDriver`].
#[derive(Debug)]
pub enum BinaryDriverError {
    /// One of the component engines returned an error.
    Engine {
        /// Star index (`1` or `2`).
        star: usize,
        /// Underlying engine error.
        source: EngineError,
    },
    /// A stellar report diagnostic returned an error.
    Report {
        /// Star index (`1` or `2`).
        star: usize,
        /// Underlying report error.
        source: StarError,
    },
    /// An orbital or timestep kernel returned an error.
    Kernel(BinaryKernelError),
    /// Invalid driver configuration or state.
    Config(String),
    /// Synchronized retry limit was exceeded.
    TooManyTries {
        /// Retry limit.
        tries: u32,
        /// Step duration at failure (`s`).
        dt: f64,
        /// Last retry cause, if known.
        last_cause: Option<String>,
    },
    /// Synchronized timestep dropped below the minimum rail.
    TimeStepTooSmall {
        /// Step duration (`s`).
        dt: f64,
        /// Minimum rail (`s`).
        min_dt: f64,
    },
}

impl fmt::Display for BinaryDriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine { star, source } => {
                write!(f, "star {star} engine error: {source}")
            }
            Self::Report { star, source } => {
                write!(f, "star {star} report error: {source}")
            }
            Self::Kernel(e) => write!(f, "binary kernel error: {e}"),
            Self::Config(msg) => write!(f, "binary config error: {msg}"),
            Self::TooManyTries {
                tries,
                dt,
                last_cause,
            } => {
                write!(
                    f,
                    "binary exceeded {tries} synchronized tries at dt={dt:e} s (last_cause={last_cause:?})"
                )
            }
            Self::TimeStepTooSmall { dt, min_dt } => {
                write!(f, "binary dt={dt:e} s below minimum {min_dt:e} s")
            }
        }
    }
}

impl std::error::Error for BinaryDriverError {}

impl From<BinaryKernelError> for BinaryDriverError {
    fn from(e: BinaryKernelError) -> Self {
        Self::Kernel(e)
    }
}

/// Wind-fed accretion and Eddington-cap diagnostics for one committed
/// point-mass step (all rates in `g s^-1`, luminosities in `erg s^-1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindEddingtonDiag {
    /// Rate retained by the point-mass accretor (`g s^-1`, `>= 0`).
    pub component_mdot_accretor: f64,
    /// Eddington accretion limit (`g s^-1`).
    pub mdot_edd: f64,
    /// Radiative efficiency `eta` (dimensionless).
    pub mdot_edd_eta: f64,
    /// Mass lost from the vicinity of the accretor (`g s^-1`, `<= 0`).
    pub mdot_system_transfer_accretor: f64,
    /// Donor wind mass-transfer rate onto the accretor (`g s^-1`, `<= 0`).
    pub mdot_wind_transfer: f64,
    /// Donor wind lost directly from the system (`g s^-1`, `<= 0`).
    pub mdot_system_wind_donor: f64,
    /// Bondi-Hoyle wind capture fraction (dimensionless).
    pub wind_xfer_fraction: f64,
    /// Donor wind mass-loss rate (`g s^-1`, `<= 0`).
    pub donor_wind_mdot: f64,
    /// Accretion luminosity `eta * mdot_acc * c^2` (`erg s^-1`, `>= 0`).
    pub accretion_luminosity: f64,
}

/// Diagnostic record for one committed binary step.
#[derive(Debug, Clone, PartialEq)]
pub struct BinaryStepRecord {
    /// Committed binary model number.
    pub model_number: u64,
    /// Step taken (`s`).
    pub dt: f64,
    /// Proposed next synchronized step (`s`).
    pub next_dt: f64,
    /// Binary age after commit (`s`).
    pub age: f64,
    /// Synchronized retries taken in this step.
    pub retries: u32,
    /// Redos taken in this step (always `0` for detached evolution).
    pub redos: u32,
    /// Wall-clock duration of the step (`s`).
    pub step_wall_s: f64,
    /// Limiting binary timestep reason.
    pub dt_reason: BinaryTimestepReason,
    /// Orbital angular momentum after commit (`g cm^2 s^-1`).
    pub j_orb: f64,
    /// Orbital separation after commit (`cm`).
    pub separation: f64,
    /// Orbital period after commit (`s`).
    pub period: f64,
    /// Relative Roche-lobe gaps `[star 1, star 2]` after commit.
    pub rl_relative_gap: [f64; 2],
    /// `jdot_gr` applied during the step (`g cm^2 s^-2`).
    pub jdot_gr: f64,
    /// `jdot_mb` applied during the step (`g cm^2 s^-2`).
    pub jdot_mb: f64,
    /// Whether magnetic braking was active for `[star 1, star 2]`.
    pub using_jdot_mb: [bool; 2],
    /// Accepted mass-transfer rate for the next step (`g s^-1`, `<= 0` for
    /// donor loss).
    pub mtransfer_rate: f64,
    /// Mass-transfer rate actually applied during this step (`mdot_try`,
    /// `g s^-1`, MESA `b% step_mtransfer_rate` at `run_binary_support.f90:413-415`).
    pub step_mtransfer_rate: f64,
    /// Wind-fed accretion and Eddington-cap diagnostics when
    /// `do_wind_mass_transfer_1` is active on a point-mass step.
    pub wind_edd: Option<WindEddingtonDiag>,
    /// Active donor index (`0` = star 1, `1` = star 2) after the step.
    pub donor_index: usize,
    /// Spin angular momentum removed by winds during this step
    /// (`g cm^2 s^-1`, `0.0` on step 1 or when `do_jdot_ls` is off), matching
    /// the wind terms in `default_jdot_ls` (`binary_jdot.f90:155-166`).
    pub wind_am_loss: f64,
}

/// Outcome of one call to [`BinaryDriver::step`] or
/// [`BinaryDriver::step_with_cap`].
#[derive(Debug, Clone, PartialEq)]
pub enum BinaryOutcome {
    /// Both stars and the orbit committed the step.
    Accepted(BinaryStepRecord),
    /// A termination condition triggered after committing the step (or before
    /// starting a step if `record` is `None`).
    Terminated {
        /// Human-readable termination reason.
        reason: String,
        /// Step record if a step was committed before terminating.
        record: Option<BinaryStepRecord>,
    },
}

/// Builds windless [`MassLossRates`] for a binary mass-transfer rate
/// `mtransfer_rate` (`g s^-1`, `<= 0` for transfer from donor) using MESA's
/// fixed inefficiency fractions (`binary/private/binary_mdot.f90:605-620`).
#[must_use]
pub fn mass_loss_rates_from_transfer(
    mtransfer_rate: f64,
    alpha: f64,
    beta: f64,
    delta: f64,
    gamma: f64,
) -> MassLossRates {
    if mtransfer_rate >= 0.0 {
        return MassLossRates {
            mdot_sys_tr_donor: 0.0,
            mdot_sys_wind_donor: 0.0,
            mdot_sys_tr_accretor: 0.0,
            mdot_sys_wind_accretor: 0.0,
            mdot_sys_cct: 0.0,
            gamma_mt: gamma,
        };
    }
    MassLossRates {
        mdot_sys_tr_donor: mtransfer_rate * alpha,
        mdot_sys_wind_donor: 0.0,
        mdot_sys_tr_accretor: mtransfer_rate * beta,
        mdot_sys_wind_accretor: 0.0,
        mdot_sys_cct: mtransfer_rate * delta,
        gamma_mt: gamma,
    }
}

/// Advances a detached binary orbit over `inputs.dt` using exact MESA
/// `26.4.1` timing: torques are evaluated at start-of-step `prev`, and
/// separation, period, Roche lobes, and relative gaps are updated using
/// `inputs.m_new` and `inputs.r_new`.
///
/// # Errors
/// Returns [`BinaryKernelError`] if `donor_index` is invalid, `dt <= 0`, or
/// any orbital/timestep kernel rejects its inputs.
pub fn advance_detached_orbit_step(
    prev: &BinaryState,
    inputs: &DetachedOrbitInputs,
    ctrl: &BinaryControls,
) -> Result<DetachedOrbitStep, BinaryKernelError> {
    advance_orbit_impl(prev, inputs, ctrl, 0.0, None, None, None, false)
}

/// Advances a binary orbit over `inputs.dt` with explicit system mass-loss
/// rates (for `jdot_ml`) and spin-orbit state (for `jdot_ls`).
///
/// When `rates` is `None` and `ctrl.do_jdot_ml` is `true`, derives windless
/// system loss rates from `mtransfer_rate` and `ctrl.mass_transfer_*`.
///
/// # Errors
/// Returns [`BinaryKernelError`] if `donor_index` is invalid, `dt <= 0`, or
/// any orbital/timestep kernel rejects its inputs.
pub fn advance_orbit_step_with_rates(
    prev: &BinaryState,
    inputs: &DetachedOrbitInputs,
    ctrl: &BinaryControls,
    mtransfer_rate: f64,
    rates: Option<MassLossRates>,
    spin_orbit: Option<SpinOrbitState>,
    allow_donor_rlof: bool,
) -> Result<DetachedOrbitStep, BinaryKernelError> {
    advance_orbit_impl(
        prev,
        inputs,
        ctrl,
        mtransfer_rate,
        rates,
        spin_orbit,
        None,
        allow_donor_rlof,
    )
}

/// As [`advance_orbit_step_with_rates`], additionally applying MESA's
/// `default_jdot_missing_wind` (`binary_jdot.f90:176-199`) when
/// `ctrl.do_jdot_missing_wind` is `true` and `missing_wind` is provided.
///
/// # Errors
/// As [`advance_orbit_step_with_rates`].
#[allow(clippy::too_many_arguments)]
pub fn advance_orbit_step_with_missing_wind(
    prev: &BinaryState,
    inputs: &DetachedOrbitInputs,
    ctrl: &BinaryControls,
    mtransfer_rate: f64,
    rates: Option<MassLossRates>,
    spin_orbit: Option<SpinOrbitState>,
    missing_wind: Option<MissingWindParams>,
    allow_donor_rlof: bool,
) -> Result<DetachedOrbitStep, BinaryKernelError> {
    advance_orbit_impl(
        prev,
        inputs,
        ctrl,
        mtransfer_rate,
        rates,
        spin_orbit,
        missing_wind,
        allow_donor_rlof,
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn advance_orbit_impl(
    prev: &BinaryState,
    inputs: &DetachedOrbitInputs,
    ctrl: &BinaryControls,
    mtransfer_rate: f64,
    rates: Option<MassLossRates>,
    spin_orbit: Option<SpinOrbitState>,
    missing_wind: Option<MissingWindParams>,
    allow_donor_rlof: bool,
) -> Result<DetachedOrbitStep, BinaryKernelError> {
    if ctrl.donor_index > 1 {
        return Err(BinaryKernelError::InvalidInput("ctrl.donor_index"));
    }
    if !(inputs.dt.is_finite() && inputs.dt > 0.0) {
        return Err(BinaryKernelError::InvalidInput("inputs.dt"));
    }
    let d_i = ctrl.donor_index;
    let a_i = 1 - d_i;

    let start_orbit = BinaryOrbit {
        m_donor: inputs.m_new[d_i],
        m_accretor: inputs.m_new[a_i],
        separation: prev.separation,
        eccentricity: prev.eccentricity,
    };

    let jdot_gr = if ctrl.do_jdot_gr {
        eval_jdot_gr(start_orbit, prev.angular_momentum_j)?
    } else {
        0.0
    };

    let mut using_jdot_mb = [false, false];
    let mut jdot_mb = 0.0;
    let mut change_factor = prev.change_factor;
    for i in [d_i, a_i] {
        if i == a_i && !ctrl.include_accretor_mb {
            continue;
        }
        let active = ctrl.do_jdot_mb
            && check_jdot_mb_conditions(
                inputs.qconv_core[i],
                inputs.qconv_env[i],
                &ctrl.jdot_mb_limits,
            );
        using_jdot_mb[i] = active;
        if active {
            let params = MagneticBrakingParams {
                m_star: inputs.m_new[i],
                r_star: inputs.r_new[i],
                rl_star: prev.rl[i],
                period: prev.period,
                gamma_mb: ctrl.magnetic_braking_gamma,
                q_conv_env: inputs.qconv_env[i],
                scale_for_low_qconv_env: ctrl.jdot_mb_scale_for_low_qconv_env,
                mass_frac_for_scale: ctrl.jdot_mb_mass_frac_for_scale,
            };
            jdot_mb += eval_jdot_mb(&params)?;
        } else if prev.using_jdot_mb[i] {
            // MESA `binary_jdot.f90:289,319`: turning MB off resets
            // `change_factor = max_change_factor` so the implicit solver does
            // not get stuck after a sharp drop in required |mdot|.
            change_factor = ctrl.rlof.max_change_factor;
        }
    }

    let mass_loss_jdot = if ctrl.do_jdot_ml {
        let r = rates.unwrap_or_else(|| {
            mass_loss_rates_from_transfer(
                mtransfer_rate,
                ctrl.mass_transfer_alpha,
                ctrl.mass_transfer_beta,
                ctrl.mass_transfer_delta,
                ctrl.mass_transfer_gamma,
            )
        });
        eval_jdot_ml(start_orbit, prev.period, &r)?
    } else {
        0.0
    };
    let spin_orbit_jdot = if ctrl.do_jdot_ls {
        match spin_orbit {
            Some(ls) => eval_jdot_ls(&ls)?,
            None => 0.0,
        }
    } else {
        0.0
    };
    let jdot_missing_wind =
        if ctrl.do_jdot_missing_wind && !ctrl.is_point_mass_companion {
            match missing_wind {
                Some(mw) => eval_jdot_missing_wind(&mw)?,
                None => 0.0,
            }
        } else {
            0.0
        };
    // MESA `binary_jdot.f90:87-88` does not scale `jdot_ls` by
    // `jdot_multiplier`.
    let jdot = (jdot_gr + jdot_mb + mass_loss_jdot + jdot_missing_wind)
        * ctrl.jdot_multiplier
        + spin_orbit_jdot;
    let j_new = prev.angular_momentum_j + jdot * inputs.dt;
    if !(j_new.is_finite() && j_new > 0.0) {
        return Ok(DetachedOrbitStep::NegativeJ {
            j_orb: j_new,
            dt_factor: ctrl.dt_reduction_factor_for_j,
        });
    }

    let e_new = prev.eccentricity;
    let sep_new =
        separation_from_j_orb(inputs.m_new[0], inputs.m_new[1], j_new, e_new)?;
    let period_new =
        period_from_separation(inputs.m_new[0], inputs.m_new[1], sep_new)?;
    let rl_new = [
        eval_rlobe(inputs.m_new[0], inputs.m_new[1], sep_new)?,
        eval_rlobe(inputs.m_new[1], inputs.m_new[0], sep_new)?,
    ];
    let gap_new = [
        eval_rl_relative_gap(inputs.r_new[0], rl_new[0], e_new)?,
        eval_rl_relative_gap(inputs.r_new[1], rl_new[1], e_new)?,
    ];

    let step_state = BinaryStepState {
        donor_time_step_yr: inputs.dt / SECYER,
        donor_dt_sec: inputs.dt,
        max_timestep_sec: prev.max_timestep_sec,
        rl_relative_gap: [gap_new[d_i], gap_new[a_i]],
        rl_relative_gap_old: [
            prev.rl_relative_gap[d_i],
            prev.rl_relative_gap[a_i],
        ],
        angular_momentum_j: j_new,
        angular_momentum_j_old: prev.angular_momentum_j,
        separation: sep_new,
        separation_old: prev.separation,
        eccentricity: e_new,
        eccentricity_old: prev.eccentricity,
        env_donor: inputs.env_mass_msun[d_i],
        env_donor_old: prev.env_mass_msun[d_i],
        m: [inputs.m_new[d_i], inputs.m_new[a_i]],
        m_old: [prev.m[d_i], prev.m[a_i]],
        is_point_mass_companion: ctrl.is_point_mass_companion,
        doing_first_model_of_run: prev.model_number == 0,
        ignore_hard_limits_this_step: ctrl.ignore_hard_limits_this_step,
    };

    let hard_limit = check_binary_hard_limits(&step_state, &ctrl.timestep)?;
    let (next_max_timestep_s, reason) =
        binary_pick_next_timestep(&step_state, &ctrl.timestep)?;

    let mut terminate = None;
    if !ctrl.ignore_rlof_flag {
        let accretor_overflow = if allow_donor_rlof {
            gap_new[a_i] >= 0.0
                && gap_new[a_i] >= ctrl.accretor_overflow_terminate
        } else {
            gap_new[a_i] > ctrl.accretor_overflow_terminate
        };
        if !allow_donor_rlof && gap_new[d_i] >= 0.0 {
            terminate = Some(format!(
                "donor (star {}) filled Roche lobe (gap={:e}); detached driver does not evolve RLOF",
                d_i + 1,
                gap_new[d_i]
            ));
        } else if accretor_overflow {
            terminate = Some(format!(
                "accretor (star {}) overflowed Roche lobe (gap={:e} >= {:e})",
                a_i + 1,
                gap_new[a_i],
                ctrl.accretor_overflow_terminate
            ));
        } else if ctrl.terminate_if_l2_overflow {
            let l2_lim =
                eval_l2_overflow_limit(inputs.m_new[d_i], inputs.m_new[a_i])?;
            if gap_new[d_i] > l2_lim || gap_new[a_i] > l2_lim {
                terminate = Some(format!(
                    "L2 overflow (gaps={gap_new:?}, limit={l2_lim:e})"
                ));
            }
        }
    }

    let next = BinaryState {
        m: inputs.m_new,
        r: inputs.r_new,
        rl: rl_new,
        rl_relative_gap: gap_new,
        separation: sep_new,
        period: period_new,
        angular_momentum_j: j_new,
        eccentricity: e_new,
        age: prev.age + inputs.dt,
        model_number: prev.model_number + 1,
        max_timestep_sec: next_max_timestep_s,
        jdot_gr,
        jdot_mb,
        jdot_ml: mass_loss_jdot,
        jdot_ls: spin_orbit_jdot,
        jdot_missing_wind,
        jdot,
        using_jdot_mb,
        qconv_core: inputs.qconv_core,
        qconv_env: inputs.qconv_env,
        env_mass_msun: inputs.env_mass_msun,
        mtransfer_rate,
        change_factor,
        dt_reason: Some(reason),
    };

    Ok(DetachedOrbitStep::Advanced(Box::new(
        DetachedOrbitAdvance {
            next,
            hard_limit,
            next_max_timestep_s,
            reason,
            terminate,
        },
    )))
}

fn star_mass_g(state: &State) -> f64 {
    state.dm.iter().sum::<f64>() + state.inner.m
}

fn star_radius_cm(state: &State) -> f64 {
    exp(state.ln_r[0])
}

fn star_env_mass_msun(
    star: usize,
    mass_g: f64,
    state: &State,
    species: &Species,
    report_controls: ReportControls,
) -> Result<f64, BinaryDriverError> {
    let he_core_msun = Report::new(state, species, &[], report_controls)
        .he_core_mass()
        .map_err(|source| BinaryDriverError::Report { star, source })?;
    Ok(mass_g / MSUN - he_core_msun)
}

/// Lockstep driver coupling two [`StarRecipe`] engines through detached
/// orbital evolution (`enable_redo` is never called).
pub struct BinaryDriver<E1: Extras, E2: Extras> {
    /// Star 1 engine.
    pub star1: Engine<Exact, StarRecipe, E1>,
    /// Star 2 engine.
    pub star2: Engine<Exact, StarRecipe, E2>,
    /// Current binary orbital state.
    pub state: BinaryState,
    /// Binary evolution controls.
    pub controls: BinaryControls,
    conv: [Convection; 2],
    species: [Species; 2],
    star_wind_cfgs: [Option<StarConfig>; 2],
    other_wind_rules: [Option<OtherWindRule>; 2],
    last_mstar_dot: [f64; 2],
    tidal_slots: [Option<spyres_next_star::rotation::TidalSlot>; 2],
    tidal_orbits: [Option<Arc<Mutex<TidalOrbitSnapshot>>>; 2],
    j_ledgers: [Option<spyres_next_star::rotation::JLedger>; 2],
    point_mass_i: usize,
    eq_initial_bh_mass: f64,
}

impl<E1: Extras, E2: Extras> BinaryDriver<E1, E2> {
    /// Constructs a detached binary driver from two initialized engines.
    ///
    /// # Errors
    /// Returns [`BinaryDriverError::Config`] if `controls.donor_index > 1`.
    /// Returns [`BinaryDriverError::Kernel`] if the initial orbit is invalid.
    /// Returns [`BinaryDriverError::Report`] if computing either initial
    /// helium core mass fails.
    pub fn new(
        star1: Engine<Exact, StarRecipe, E1>,
        star2: Engine<Exact, StarRecipe, E2>,
        conv: [Convection; 2],
        species: [Species; 2],
        period_s: f64,
        eccentricity: f64,
        controls: BinaryControls,
    ) -> Result<Self, BinaryDriverError> {
        if controls.donor_index > 1 {
            return Err(BinaryDriverError::Config(
                "donor_index must be 0 or 1".to_owned(),
            ));
        }
        check_binary_step_controls(&controls, 0)?;
        let m = [star_mass_g(star1.state()), star_mass_g(star2.state())];
        let r = [star_radius_cm(star1.state()), star_radius_cm(star2.state())];
        let mut state = BinaryState::from_period(m, r, period_s, eccentricity)?;
        state.age = star1.state().age;
        state.model_number = star1.state().model_number;
        state.change_factor = controls.rlof.initial_change_factor;
        state.env_mass_msun = [
            star_env_mass_msun(
                1,
                m[0],
                star1.state(),
                &species[0],
                controls.report_controls[0],
            )?,
            star_env_mass_msun(
                2,
                m[1],
                star2.state(),
                &species[1],
                controls.report_controls[1],
            )?,
        ];
        Ok(Self {
            star1,
            star2,
            state,
            controls,
            conv,
            species,
            star_wind_cfgs: [None, None],
            other_wind_rules: [None, None],
            last_mstar_dot: [0.0, 0.0],
            tidal_slots: [None, None],
            tidal_orbits: [None, None],
            j_ledgers: [None, None],
            point_mass_i: 0,
            eq_initial_bh_mass: 0.0,
        })
    }

    /// Installs per-star angular-momentum loss ledgers used by `do_jdot_ls`
    /// to exclude wind angular-momentum loss from spin-orbit coupling.
    #[must_use]
    pub fn with_j_ledgers(
        mut self,
        ledgers: [Option<spyres_next_star::rotation::JLedger>; 2],
    ) -> Self {
        self.j_ledgers = ledgers;
        self
    }

    fn reset_j_ledgers(&self) {
        for l in self.j_ledgers.iter().flatten() {
            l.reset_try();
        }
    }

    /// Installs per-star orbital snapshots driving `other_torque` tidal
    /// synchronization in two-star mode.
    #[must_use]
    pub fn with_tidal_orbits(
        mut self,
        orbits: [Option<Arc<Mutex<TidalOrbitSnapshot>>>; 2],
    ) -> Self {
        self.tidal_orbits = orbits;
        self
    }

    /// Turns component `idx` (`1` or `2`) into a point-mass black hole
    /// (`binary_set_point_mass_i`, `eq_initial_bh_mass = m(idx)`).
    ///
    /// # Errors
    /// Returns [`BinaryDriverError::Config`] if `idx` is not `1` or `2`.
    pub fn set_point_mass_i(
        &mut self,
        idx: usize,
    ) -> Result<(), BinaryDriverError> {
        if idx != 1 && idx != 2 {
            return Err(BinaryDriverError::Config(format!(
                "set_point_mass_i: expected 1 or 2, got {idx}"
            )));
        }
        self.point_mass_i = idx;
        self.eq_initial_bh_mass = self.state.m[idx - 1];
        self.controls.is_point_mass_companion = true;
        self.state.r[idx - 1] = 0.0;
        if let Some(slot) = &self.tidal_slots[idx - 1] {
            slot.set(None);
        }
        Ok(())
    }

    /// Active point-mass component (`0` = both stars evolving, `1` or `2`).
    #[must_use]
    pub const fn point_mass_i(&self) -> usize {
        self.point_mass_i
    }

    /// Species tables for both stars.
    #[must_use]
    pub const fn species(&self) -> &[Species; 2] {
        &self.species
    }

    /// Optional per-star wind configs.
    #[must_use]
    pub const fn wind_configs(&self) -> &[Option<StarConfig>; 2] {
        &self.star_wind_cfgs
    }

    /// Optional per-star angular-momentum ledgers.
    #[must_use]
    pub const fn j_ledgers(
        &self,
    ) -> &[Option<spyres_next_star::rotation::JLedger>; 2] {
        &self.j_ledgers
    }

    /// Optional per-star tidal deformation slots.
    #[must_use]
    pub const fn tidal_slots(
        &self,
    ) -> &[Option<spyres_next_star::rotation::TidalSlot>; 2] {
        &self.tidal_slots
    }

    /// Atomically replaces star 1's engine and all net-dependent handles
    /// (`species`, `star_wind_cfgs[0]`, `tidal_slots[0]`, `tidal_orbits[0]`,
    /// `j_ledgers[0]`), e.g. after `auto_extend_net`.
    pub fn replace_star1(
        &mut self,
        star: Engine<Exact, StarRecipe, E1>,
        species: Species,
        wind_cfg: Option<StarConfig>,
        tidal_slot: Option<spyres_next_star::rotation::TidalSlot>,
        tidal_orbit: Option<Arc<Mutex<TidalOrbitSnapshot>>>,
        j_ledger: Option<spyres_next_star::rotation::JLedger>,
    ) {
        self.star1 = star;
        self.species[0] = species;
        self.star_wind_cfgs[0] = wind_cfg;
        self.tidal_slots[0] = tidal_slot;
        self.tidal_orbits[0] = tidal_orbit;
        self.j_ledgers[0] = j_ledger;
    }

    /// Atomically replaces star 2's engine and all net-dependent handles
    /// (`species`, `star_wind_cfgs[1]`, `tidal_slots[1]`, `tidal_orbits[1]`,
    /// `j_ledgers[1]`), e.g. after `auto_extend_net`.
    pub fn replace_star2(
        &mut self,
        star: Engine<Exact, StarRecipe, E2>,
        species: Species,
        wind_cfg: Option<StarConfig>,
        tidal_slot: Option<spyres_next_star::rotation::TidalSlot>,
        tidal_orbit: Option<Arc<Mutex<TidalOrbitSnapshot>>>,
        j_ledger: Option<spyres_next_star::rotation::JLedger>,
    ) {
        self.star2 = star;
        self.species[1] = species;
        self.star_wind_cfgs[1] = wind_cfg;
        self.tidal_slots[1] = tidal_slot;
        self.tidal_orbits[1] = tidal_orbit;
        self.j_ledgers[1] = j_ledger;
    }

    /// Mass of the first component turned into a black hole (`g`).
    #[must_use]
    pub const fn eq_initial_bh_mass(&self) -> f64 {
        self.eq_initial_bh_mass
    }

    /// Updates `controls.ignore_rlof_flag` (`binary_set_ignore_rlof_flag`).
    pub fn set_ignore_rlof_flag(&mut self, flag: bool) {
        self.controls.ignore_rlof_flag = flag;
    }

    /// Updates `controls.terminate_if_l2_overflow`.
    pub fn set_terminate_if_l2_overflow(&mut self, flag: bool) {
        self.controls.terminate_if_l2_overflow = flag;
    }

    /// Updates `controls.rlof.max_implicit_abs_mdot_msun_yr`.
    pub fn set_max_implicit_abs_mdot(&mut self, val_msun_yr: f64) {
        self.controls.rlof.max_implicit_abs_mdot_msun_yr = val_msun_yr;
    }

    /// Resets orbital period (`s`) and eccentricity, recomputing separation,
    /// `J_orb`, and Roche-lobe radii (`binary_set_period_eccentricity`).
    ///
    /// # Errors
    /// Returns [`BinaryDriverError::Kernel`] if the orbit parameters are
    /// invalid.
    pub fn set_period_eccentricity(
        &mut self,
        period_s: f64,
        eccentricity: f64,
    ) -> Result<(), BinaryDriverError> {
        let mut next = BinaryState::from_period(
            self.state.m,
            self.state.r,
            period_s,
            eccentricity,
        )?;
        next.age = self.state.age;
        next.model_number = self.state.model_number;
        next.max_timestep_sec = self.state.max_timestep_sec;
        next.change_factor = self.state.change_factor;
        next.mtransfer_rate = self.state.mtransfer_rate;
        next.env_mass_msun = self.state.env_mass_msun;
        self.state = next;
        Ok(())
    }

    fn update_tidal_orbit(&self, i: usize) -> Result<(), BinaryDriverError> {
        let Some(slot) = &self.tidal_orbits[i] else {
            return Ok(());
        };
        let first_model = self.state.model_number == 0;
        let conv_env = if first_model {
            None
        } else {
            let (st, dv, prods) = if i == 0 {
                (
                    self.star1.state(),
                    self.star1.derived(),
                    self.star1.products(),
                )
            } else {
                (
                    self.star2.state(),
                    self.star2.derived(),
                    self.star2.products(),
                )
            };
            let nz = st.n_zones();
            if prods.mix_type.len() == nz {
                Some(conv_env_info_scan(st, &prods.mix_type)?)
            } else {
                let mix_types = convective_mix_types(st, dv, self.conv[i]);
                Some(conv_env_info_scan(st, &mix_types)?)
            }
        };
        let mut snap = slot.lock().map_err(|_| {
            BinaryDriverError::Config("poisoned tidal orbit state".to_owned())
        })?;
        *snap = TidalOrbitSnapshot {
            period_s: self.state.period,
            separation_cm: self.state.separation,
            m_companion_g: self.state.m[1 - i],
            eccentricity: self.state.eccentricity,
            doing_first_model_of_run: first_model,
            conv_env,
        };
        Ok(())
    }

    /// Installs per-star [`spyres_next_star::rotation::TidalSlot`] handles
    /// updated before each step when `controls.use_tidal_deformation` is
    /// enabled.
    #[must_use]
    pub fn with_tidal_slots(
        mut self,
        slots: [Option<spyres_next_star::rotation::TidalSlot>; 2],
    ) -> Self {
        self.tidal_slots = slots;
        self
    }

    fn update_tidal_slots(&self) -> Result<(), BinaryDriverError> {
        if !self.controls.use_tidal_deformation {
            for slot in self.tidal_slots.iter().flatten() {
                slot.set(None);
            }
            return Ok(());
        }
        let c = &self.controls;
        for (i, slot_opt) in self.tidal_slots.iter().enumerate() {
            if self.point_mass_i == i + 1 {
                if let Some(slot) = slot_opt {
                    slot.set(None);
                }
                continue;
            }
            let slot = slot_opt.as_ref().ok_or_else(|| {
                BinaryDriverError::Config(format!(
                    "use_tidal_deformation is enabled, but star {} has no \
                     tidal deformation slot attached",
                    i + 1
                ))
            })?;
            let other = 1 - i;
            let td = crate::roche_deformation::BinaryTidalDeformation::new(
                self.state.m[i],
                self.state.m[other],
                self.state.separation,
                self.state.rl[i],
                self.state.period,
                c.initial_period_in_days,
                c.f_sync_switch_from_rot_defor,
                c.f_sync_switch_width,
                c.f_sync_switch_lim,
            )
            .map_err(BinaryDriverError::Config)?;
            slot.set(Some(td));
        }
        Ok(())
    }

    /// Sets optional per-star wind configurations `[star 1, star 2]`.
    #[must_use]
    pub fn with_wind_configs(mut self, cfgs: [Option<StarConfig>; 2]) -> Self {
        self.star_wind_cfgs = cfgs;
        self
    }

    /// Installs an optional `other_wind` hook for `star_idx` (`0` = star 1,
    /// `1` = star 2). Indices outside `0..=1` are ignored.
    #[must_use]
    pub fn with_other_wind(
        mut self,
        star_idx: usize,
        rule: Option<OtherWindRule>,
    ) -> Self {
        if let Some(slot) = self.other_wind_rules.get_mut(star_idx) {
            *slot = rule;
        }
        self
    }

    /// Evaluates the configured stellar wind rate (`g s^-1`, negative for
    /// mass loss) for `star_idx` (`0` = star 1, `1` = star 2), passing its
    /// installed [`OtherWindRule`] and rotational wind boost inputs when
    /// present.
    ///
    /// # Errors
    /// Returns [`BinaryDriverError::Config`] for `star_idx > 1`, or
    /// [`BinaryDriverError::Report`] if wind evaluation fails.
    pub fn eval_wind_rate(
        &self,
        star_idx: usize,
    ) -> Result<f64, BinaryDriverError> {
        let Some(wcfg) = self
            .star_wind_cfgs
            .get(star_idx)
            .ok_or_else(|| {
                BinaryDriverError::Config("star_idx must be 0 or 1".to_owned())
            })?
            .as_ref()
        else {
            return Ok(0.0);
        };
        let rule = self.other_wind_rules[star_idx].as_ref();
        if rule.is_none() && !wcfg.has_active_winds() {
            return Ok(0.0);
        }
        let (state, derived) = if star_idx == 0 {
            (self.star1.state(), self.star1.derived())
        } else {
            (self.star2.state(), self.star2.derived())
        };
        let rot = if wcfg.rotation_run.is_some() && state.j_rot.is_some() {
            let v_div_v_crit =
                start_v_div_v_crit(wcfg, state, &derived.kap.kap.val).map_err(
                    |source| BinaryDriverError::Report {
                        star: star_idx + 1,
                        source,
                    },
                )?;
            Some(spyres_next_star::winds::RotationalWindInputs {
                v_div_v_crit,
                mstar_dot_old: self.last_mstar_dot[star_idx],
            })
        } else {
            None
        };
        let rate = if rule.is_some() || rot.is_some() {
            wind_mass_rate_with_hook::<Exact>(
                wcfg,
                state,
                &self.species[star_idx],
                None,
                rot,
                rule,
            )
        } else {
            wind_mass_rate(wcfg, state, &self.species[star_idx])
        }
        .map_err(|source| BinaryDriverError::Report {
            star: star_idx + 1,
            source,
        })?;
        Ok(rate.map_or(0.0, |r| r.mdot.min(0.0)))
    }

    fn apply_mass_rates(
        &mut self,
        mdot_donor: f64,
        wind_rates: [f64; 2],
        dt_try: f64,
    ) -> Result<[f64; 2], BinaryDriverError> {
        let rlof_mdot =
            if self.controls.do_rlof && !self.controls.ignore_rlof_flag {
                mdot_donor
            } else {
                0.0
            };
        let d_i = self.controls.donor_index;
        let a_i = 1 - d_i;
        let donor_net = rlof_mdot + wind_rates[d_i];
        let acc_net = rlof_accreted_rate(
            rlof_mdot,
            wind_rates[a_i],
            self.controls.mass_transfer_alpha,
            self.controls.mass_transfer_beta,
            self.controls.mass_transfer_delta,
        )?;
        if donor_net == 0.0 && acc_net == 0.0 {
            self.star1.set_mass_rate(None).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            })?;
            self.star2.set_mass_rate(None).map_err(|source| {
                BinaryDriverError::Engine { star: 2, source }
            })?;
            return Ok([0.0, 0.0]);
        }
        let (donor_state, acc_state) = if d_i == 0 {
            (self.star1.state(), self.star2.state())
        } else {
            (self.star2.state(), self.star1.state())
        };
        let donor_xa =
            removed_surface_x(donor_state, (-donor_net).max(0.0) * dt_try);
        let donor_rate = (donor_net != 0.0).then_some(MassRate {
            mdot: donor_net,
            accreted_x: donor_xa.clone(),
            accreted_j: 0.0,
        });
        let acc_rate = if acc_net == 0.0 {
            None
        } else if acc_net > 0.0 {
            let accreted_j = if self.controls.do_j_accretion {
                eval_accreted_material_j(
                    self.state.m[d_i],
                    self.state.m[a_i],
                    self.state.r[a_i],
                    self.state.separation,
                )?
                .accreted_j
            } else {
                0.0
            };
            Some(MassRate {
                mdot: acc_net,
                accreted_x: donor_xa,
                accreted_j,
            })
        } else {
            Some(MassRate {
                mdot: acc_net,
                accreted_x: removed_surface_x(acc_state, (-acc_net) * dt_try),
                accreted_j: 0.0,
            })
        };
        let (r1, r2, out) = if d_i == 0 {
            (donor_rate, acc_rate, [donor_net, acc_net])
        } else {
            (acc_rate, donor_rate, [acc_net, donor_net])
        };
        self.star1
            .set_mass_rate(r1)
            .map_err(|source| BinaryDriverError::Engine { star: 1, source })?;
        self.star2
            .set_mass_rate(r2)
            .map_err(|source| BinaryDriverError::Engine { star: 2, source })?;
        Ok(out)
    }

    fn eval_explicit_ritter_mdot(
        &self,
        m_new: [f64; 2],
        r_new: [f64; 2],
        roche_new: [f64; 2],
    ) -> Result<f64, BinaryDriverError> {
        let d_i = self.controls.donor_index;
        let a_i = 1 - d_i;
        let (st, drv) = if d_i == 0 {
            (self.star1.trial_state(), self.star1.trial_derived())
        } else {
            (self.star2.trial_state(), self.star2.trial_derived())
        };
        let ds = donor_surface_state(
            st,
            drv,
            m_new[d_i],
            m_new[a_i],
            r_new[d_i],
            roche_new[d_i],
        )?;
        Ok(eval_ritter_mdot_thin(&ds, false)?)
    }

    /// Takes one synchronized binary step using the binary and stellar step
    /// controls.
    ///
    /// # Errors
    /// See [`BinaryDriver::step_with_cap`].
    pub fn step(&mut self) -> Result<BinaryOutcome, BinaryDriverError> {
        self.step_with_cap(None)
    }

    /// Takes one synchronized binary step capped to at most `external_dt_cap`
    /// (`s`) when given.
    ///
    /// # Errors
    /// Returns [`BinaryDriverError`] if either engine fails unrecoverably,
    /// the synchronized retry limit is exceeded, the timestep falls below
    /// `controls.min_dt_s`, or an orbital kernel rejects its inputs.
    #[allow(clippy::too_many_lines)]
    pub fn step_with_cap(
        &mut self,
        external_dt_cap: Option<f64>,
    ) -> Result<BinaryOutcome, BinaryDriverError> {
        let t0 = Instant::now();
        check_binary_step_controls(&self.controls, self.point_mass_i)?;
        if self.point_mass_i != 0 {
            return self.step_with_one_point_mass(
                self.point_mass_i - 1,
                external_dt_cap,
            );
        }
        self.update_tidal_slots()?;
        let limits = &self.controls.jdot_mb_limits;

        // MESA 26.4.1 timing: snapshot (qconv_core, qconv_env) from the
        // start-of-step accepted (state, derived) before try_step.
        let (qc1, qe1) = conv_core_and_env_q(
            self.star1.state(),
            self.star1.derived(),
            self.conv[0],
            None,
            limits.qlim_for_check_rad_core,
            limits.qlim_for_check_conv_env,
        );
        let (qc2, qe2) = conv_core_and_env_q(
            self.star2.state(),
            self.star2.derived(),
            self.conv[1],
            None,
            limits.qlim_for_check_rad_core,
            limits.qlim_for_check_conv_env,
        );
        let qconv_core = [qc1, qc2];
        let qconv_env = [qe1, qe2];

        let mut dt_cap = self.controls.max_dt_s;
        if self.state.max_timestep_sec > 0.0 {
            dt_cap = dt_cap.min(self.state.max_timestep_sec);
        }
        if let Some(ext) = external_dt_cap {
            if !(ext.is_finite() && ext > 0.0) {
                return Err(BinaryDriverError::Kernel(
                    BinaryKernelError::InvalidInput("external_dt_cap"),
                ));
            }
            dt_cap = dt_cap.min(ext);
        }

        let do_rlof = self.controls.do_rlof && !self.controls.ignore_rlof_flag;
        if do_rlof && self.point_mass_i == 0 {
            let mut mtr = self.state.mtransfer_rate;
            let _ = set_donor_star_with(
                &mut self.controls,
                None,
                &mut mtr,
                self.state.rl_relative_gap,
            );
            self.state.mtransfer_rate = mtr;
        }
        // Take full engine snapshots before `prepare_step_at_most` (which can
        // remesh!) so repeating a step with a different trial `mdot` restores
        // the exact pre-remesh mesh, `accepted_*` face caches, and held state
        // bit for bit.
        let step_snaps = if do_rlof {
            Some((self.star1.snapshot(), self.star2.snapshot()))
        } else {
            None
        };

        let mut plan1 =
            match self.star1.prepare_step_at_most(dt_cap).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            })? {
                Prepared::Ready(p) => p,
                Prepared::Terminated { reason } => {
                    return Ok(BinaryOutcome::Terminated {
                        reason,
                        record: None,
                    });
                }
            };
        let mut plan2 =
            match self.star2.prepare_step_at_most(plan1.dt()).map_err(
                |source| BinaryDriverError::Engine { star: 2, source },
            )? {
                Prepared::Ready(p) => p,
                Prepared::Terminated { reason } => {
                    return Ok(BinaryOutcome::Terminated {
                        reason,
                        record: None,
                    });
                }
            };
        if plan2.dt() < plan1.dt() {
            self.star1.lower_plan_dt(&mut plan1, plan2.dt()).map_err(
                |source| BinaryDriverError::Engine { star: 1, source },
            )?;
        }
        let wind_rates = [self.eval_wind_rate(0)?, self.eval_wind_rate(1)?];
        let has_wind = wind_rates[0] != 0.0 || wind_rates[1] != 0.0;
        let max_redos = self
            .controls
            .max_tries
            .saturating_mul(
                self.controls.rlof.max_tries_to_achieve.saturating_add(1),
            )
            .saturating_add(2);

        let mut retries = 0_u32;
        let mut redos = 0_u32;
        let mut star2_untried = true;
        let start_donor_index = self.controls.donor_index;
        let mut mdot_try = if do_rlof {
            self.state.mtransfer_rate
        } else {
            0.0
        };
        let mut rlo_solver = ImplicitRitterSolver::new(
            self.controls.rlof.clone(),
            self.state.change_factor,
        );
        loop {
            let dt_try = plan1.dt();
            if dt_try < self.controls.min_dt_s {
                return Err(BinaryDriverError::TimeStepTooSmall {
                    dt: dt_try,
                    min_dt: self.controls.min_dt_s,
                });
            }
            let applied_mstar_dot = if do_rlof || has_wind {
                self.apply_mass_rates(mdot_try, wind_rates, dt_try)?
            } else {
                [0.0, 0.0]
            };

            // Try and assess star 1 first.
            self.update_tidal_orbit(0)?;
            let s1_verdict =
                match self.star1.try_step(&mut plan1).map_err(|source| {
                    BinaryDriverError::Engine { star: 1, source }
                })? {
                    TryResult::Finished(terms1) => self
                        .star1
                        .assess_try(&mut plan1, &terms1)
                        .map_err(|source| BinaryDriverError::Engine {
                            star: 1,
                            source,
                        })?,
                    TryResult::Retry { dt, cause } => {
                        TryVerdict::Retry { dt, cause }
                    }
                };

            if let TryVerdict::Retry { dt, cause } = s1_verdict {
                retries += 1;
                if retries >= self.controls.max_tries {
                    return Err(BinaryDriverError::TooManyTries {
                        tries: self.controls.max_tries,
                        dt,
                        last_cause: Some(format!("star 1: {cause:?}")),
                    });
                }
                if star2_untried {
                    self.star2.lower_plan_dt(&mut plan2, dt).map_err(
                        |source| BinaryDriverError::Engine { star: 2, source },
                    )?;
                } else {
                    self.star2
                        .roll_back(
                            &mut plan2,
                            dt,
                            RetryCause::Limit {
                                control: "binary_companion",
                                dt_factor: (dt / dt_try).clamp(1.0e-12, 0.9999),
                            },
                        )
                        .map_err(|source| BinaryDriverError::Engine {
                            star: 2,
                            source,
                        })?;
                }
                self.star1.roll_back(&mut plan1, dt, cause).map_err(
                    |source| BinaryDriverError::Engine { star: 1, source },
                )?;
                self.reset_j_ledgers();
                if do_rlof {
                    self.controls.donor_index = start_donor_index;
                    mdot_try = self.state.mtransfer_rate;
                    rlo_solver = ImplicitRitterSolver::new(
                        self.controls.rlof.clone(),
                        self.state.change_factor,
                    );
                }
                continue;
            }
            let TryVerdict::Accept(mut acc1) = s1_verdict else {
                unreachable!()
            };

            // Star 1 passed; try and assess star 2 at the same dt.
            star2_untried = false;
            self.update_tidal_orbit(1)?;
            let s2_verdict =
                match self.star2.try_step(&mut plan2).map_err(|source| {
                    BinaryDriverError::Engine { star: 2, source }
                })? {
                    TryResult::Finished(terms2) => self
                        .star2
                        .assess_try(&mut plan2, &terms2)
                        .map_err(|source| BinaryDriverError::Engine {
                            star: 2,
                            source,
                        })?,
                    TryResult::Retry { dt, cause } => {
                        TryVerdict::Retry { dt, cause }
                    }
                };

            if let TryVerdict::Retry { dt, cause } = s2_verdict {
                retries += 1;
                if retries >= self.controls.max_tries {
                    return Err(BinaryDriverError::TooManyTries {
                        tries: self.controls.max_tries,
                        dt,
                        last_cause: Some(format!("star 2: {cause:?}")),
                    });
                }
                let retry_dt = dt.min(dt_try);
                let factor = (retry_dt / dt_try).clamp(1.0e-12, 0.9999);
                self.star1
                    .roll_back(
                        &mut plan1,
                        retry_dt,
                        RetryCause::Limit {
                            control: "binary_companion",
                            dt_factor: factor,
                        },
                    )
                    .map_err(|source| BinaryDriverError::Engine {
                        star: 1,
                        source,
                    })?;
                self.star2.roll_back(&mut plan2, retry_dt, cause).map_err(
                    |source| BinaryDriverError::Engine { star: 2, source },
                )?;
                self.reset_j_ledgers();
                if do_rlof {
                    self.controls.donor_index = start_donor_index;
                    mdot_try = self.state.mtransfer_rate;
                    rlo_solver = ImplicitRitterSolver::new(
                        self.controls.rlof.clone(),
                        self.state.change_factor,
                    );
                }
                continue;
            }
            let TryVerdict::Accept(mut acc2) = s2_verdict else {
                unreachable!()
            };

            // Both stars passed: read end-of-step (m, r) from trial states and
            // advance the orbit with start-of-step torques.
            let m_new = [
                star_mass_g(self.star1.trial_state()),
                star_mass_g(self.star2.trial_state()),
            ];
            let r_new = [
                star_radius_cm(self.star1.trial_state()),
                star_radius_cm(self.star2.trial_state()),
            ];
            let env_mass_msun = [
                star_env_mass_msun(
                    1,
                    m_new[0],
                    self.star1.trial_state(),
                    &self.species[0],
                    self.controls.report_controls[0],
                )?,
                star_env_mass_msun(
                    2,
                    m_new[1],
                    self.star2.trial_state(),
                    &self.species[1],
                    self.controls.report_controls[1],
                )?,
            ];
            let orbit_in = DetachedOrbitInputs {
                m_new,
                r_new,
                qconv_core,
                qconv_env,
                env_mass_msun,
                dt: dt_try,
            };
            let d_i = self.controls.donor_index;
            let a_i = 1 - d_i;
            let step_rates = if has_wind {
                let alpha = self.controls.mass_transfer_alpha;
                let beta = self.controls.mass_transfer_beta;
                let delta = self.controls.mass_transfer_delta;
                let gamma = self.controls.mass_transfer_gamma;
                let tr_neg = mdot_try.min(0.0);
                Some(MassLossRates {
                    mdot_sys_tr_donor: tr_neg * alpha,
                    mdot_sys_wind_donor: wind_rates[d_i].min(0.0),
                    mdot_sys_tr_accretor: tr_neg * beta,
                    mdot_sys_wind_accretor: wind_rates[a_i].min(0.0),
                    mdot_sys_cct: tr_neg * delta,
                    gamma_mt: gamma,
                })
            } else {
                None
            };
            let missing_wind = if self.controls.do_jdot_missing_wind
                && (do_rlof || has_wind)
            {
                let acc_state = if a_i == 0 {
                    self.star1.trial_state()
                } else {
                    self.star2.trial_state()
                };
                acc_state
                    .j_rot
                    .as_deref()
                    .and_then(|j| j.first())
                    .copied()
                    .map(|j_surf_accretor| {
                        let eps = 1.0
                            - self.controls.mass_transfer_alpha
                            - self.controls.mass_transfer_beta
                            - self.controls.mass_transfer_delta;
                        MissingWindParams {
                            is_point_mass: false,
                            mstar_dot_accretor: applied_mstar_dot[a_i],
                            mtransfer_rate: mdot_try,
                            fixed_xfer_fraction: eps,
                            mdot_system_wind_accretor: wind_rates[a_i].min(0.0),
                            j_surf_accretor,
                        }
                    })
            } else {
                None
            };
            let spin_orbit = if self.controls.do_jdot_ls {
                let s_old = [
                    total_spin_j(self.star1.state())?,
                    total_spin_j(self.star2.state())?,
                ];
                let s_new = [
                    total_spin_j(self.star1.trial_state())?,
                    total_spin_j(self.star2.trial_state())?,
                ];
                match (s_old[0], s_new[0], s_old[1], s_new[1]) {
                    (Some(so0), Some(sn0), Some(so1), Some(sn1)) => {
                        let s_old = [so0, so1];
                        let s_new = [sn0, sn1];
                        let mut am_removed = [0.0_f64; 2];
                        for i in 0..2 {
                            if applied_mstar_dot[i] < 0.0 {
                                let Some(ledger) = self.j_ledgers[i].as_ref()
                                else {
                                    return Err(BinaryDriverError::Config(
                                        format!(
                                            "do_jdot_ls with rotation and mass \
                                             loss on star {} \
                                             (mstar_dot={:.3e} g/s < 0) \
                                             requires with_j_ledgers",
                                            i + 1,
                                            applied_mstar_dot[i]
                                        ),
                                    ));
                                };
                                am_removed[i] = ledger.current_try();
                            }
                        }
                        Some(SpinOrbitState {
                            doing_first_model_of_run: self.state.model_number
                                == 0,
                            point_mass_i: 0,
                            model_twins_flag: false,
                            donor: SpinOrbitComponent {
                                s_old: s_old[d_i],
                                s_new: s_new[d_i],
                                mstar_dot: applied_mstar_dot[d_i],
                                am_removed: am_removed[d_i],
                                mdot_system_wind: wind_rates[d_i].min(0.0),
                            },
                            accretor: SpinOrbitComponent {
                                s_old: s_old[a_i],
                                s_new: s_new[a_i],
                                mstar_dot: applied_mstar_dot[a_i],
                                am_removed: am_removed[a_i],
                                mdot_system_wind: wind_rates[a_i].min(0.0),
                            },
                            dt: dt_try,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };
            let wind_am_loss =
                spin_orbit.as_ref().map_or(0.0, spin_orbit_wind_am_loss);
            let mut adv = match advance_orbit_impl(
                &self.state,
                &orbit_in,
                &self.controls,
                mdot_try,
                step_rates,
                spin_orbit,
                missing_wind,
                do_rlof,
            )? {
                DetachedOrbitStep::NegativeJ {
                    j_orb, dt_factor, ..
                } => {
                    retries += 1;
                    let retry_dt = dt_try * dt_factor;
                    if retries >= self.controls.max_tries {
                        return Err(BinaryDriverError::TooManyTries {
                            tries: self.controls.max_tries,
                            dt: retry_dt,
                            last_cause: Some(format!(
                                "negative J_orb={j_orb:e}"
                            )),
                        });
                    }
                    let cause = RetryCause::Limit {
                        control: "binary_negative_j_orb",
                        dt_factor,
                    };
                    self.star1
                        .roll_back(&mut plan1, retry_dt, cause.clone())
                        .map_err(|source| BinaryDriverError::Engine {
                        star: 1,
                        source,
                    })?;
                    self.star2.roll_back(&mut plan2, retry_dt, cause).map_err(
                        |source| BinaryDriverError::Engine { star: 2, source },
                    )?;
                    if do_rlof {
                        self.controls.donor_index = start_donor_index;
                        mdot_try = self.state.mtransfer_rate;
                        rlo_solver = ImplicitRitterSolver::new(
                            self.controls.rlof.clone(),
                            self.state.change_factor,
                        );
                    }
                    continue;
                }
                DetachedOrbitStep::Advanced(a) => a,
            };

            if do_rlof {
                let d_i = self.controls.donor_index;
                let a_i = 1 - d_i;
                let mb_turned_off = (self.state.using_jdot_mb[d_i]
                    && !adv.next.using_jdot_mb[d_i])
                    || (self.controls.include_accretor_mb
                        && self.state.using_jdot_mb[a_i]
                        && !adv.next.using_jdot_mb[a_i]);
                if mb_turned_off {
                    rlo_solver.change_factor =
                        self.controls.rlof.max_change_factor;
                }
                let action = match self.controls.rlof.mdot_scheme {
                    MdotScheme::Ritter => {
                        let explicit_mdot = self.eval_explicit_ritter_mdot(
                            m_new,
                            r_new,
                            adv.next.rl,
                        )?;
                        rlo_solver.evaluate_try(mdot_try, explicit_mdot)
                    }
                    MdotScheme::Kolb => {
                        let (st, drv) = if d_i == 0 {
                            (
                                self.star1.trial_state(),
                                self.star1.trial_derived(),
                            )
                        } else {
                            (
                                self.star2.trial_state(),
                                self.star2.trial_derived(),
                            )
                        };
                        let explicit_mdot = eval_kolb_mdot_from_state(
                            st,
                            drv,
                            m_new[d_i],
                            m_new[a_i],
                            r_new[d_i],
                            adv.next.rl[d_i],
                        )?;
                        rlo_solver.evaluate_try(mdot_try, explicit_mdot)
                    }
                    MdotScheme::RocheLobe => rlo_solver
                        .evaluate_roche_lobe_try(
                            mdot_try,
                            adv.next.rl_relative_gap[d_i],
                        ),
                    MdotScheme::Contact => rlo_solver.evaluate_contact_try(
                        mdot_try,
                        adv.next.rl_relative_gap[d_i],
                        adv.next.rl_relative_gap[a_i],
                        m_new[d_i],
                        m_new[a_i],
                    ),
                };
                match action {
                    ImplicitAction::Accept(accepted_mdot) => {
                        adv.next.mtransfer_rate = accepted_mdot;
                        adv.next.change_factor = update_change_factor(
                            rlo_solver.change_factor,
                            self.state.mtransfer_rate,
                            accepted_mdot,
                            &self.controls.rlof,
                        );
                    }
                    ImplicitAction::Redo(next_mdot) => {
                        redos += 1;
                        if redos > max_redos {
                            return Err(BinaryDriverError::TooManyTries {
                                tries: max_redos,
                                dt: dt_try,
                                last_cause: Some(
                                    "implicit RLO exceeded max_redos"
                                        .to_owned(),
                                ),
                            });
                        }
                        let (snap1, snap2) = step_snaps
                            .as_ref()
                            .expect("do_rlof snapshots initialized");
                        self.star1.restore(snap1).map_err(|source| {
                            BinaryDriverError::Engine { star: 1, source }
                        })?;
                        self.star2.restore(snap2).map_err(|source| {
                            BinaryDriverError::Engine { star: 2, source }
                        })?;
                        self.reset_j_ledgers();
                        plan1 = match self
                            .star1
                            .prepare_step_at_most(dt_try)
                            .map_err(|source| BinaryDriverError::Engine {
                                star: 1,
                                source,
                            })? {
                            Prepared::Ready(p) => p,
                            Prepared::Terminated { reason } => {
                                return Ok(BinaryOutcome::Terminated {
                                    reason,
                                    record: None,
                                });
                            }
                        };
                        plan2 = match self
                            .star2
                            .prepare_step_at_most(dt_try)
                            .map_err(|source| BinaryDriverError::Engine {
                                star: 2,
                                source,
                            })? {
                            Prepared::Ready(p) => p,
                            Prepared::Terminated { reason } => {
                                return Ok(BinaryOutcome::Terminated {
                                    reason,
                                    record: None,
                                });
                            }
                        };
                        if plan2.dt() < plan1.dt() {
                            self.star1
                                .lower_plan_dt(&mut plan1, plan2.dt())
                                .map_err(|source| {
                                    BinaryDriverError::Engine {
                                        star: 1,
                                        source,
                                    }
                                })?;
                        } else if plan1.dt() < plan2.dt() {
                            self.star2
                                .lower_plan_dt(&mut plan2, plan1.dt())
                                .map_err(|source| {
                                    BinaryDriverError::Engine {
                                        star: 2,
                                        source,
                                    }
                                })?;
                        }
                        star2_untried = true;
                        mdot_try = next_mdot;
                        if self.point_mass_i == 0 {
                            let _ = set_donor_star_with(
                                &mut self.controls,
                                Some(&mut rlo_solver),
                                &mut mdot_try,
                                self.state.rl_relative_gap,
                            );
                        }
                        continue;
                    }
                    ImplicitAction::Retry => {
                        retries += 1;
                        let dt_factor =
                            self.controls.dt_reduction_factor_for_implicit_rlo;
                        let retry_dt = dt_try * dt_factor;
                        if retries >= self.controls.max_tries {
                            return Err(BinaryDriverError::TooManyTries {
                                tries: self.controls.max_tries,
                                dt: retry_dt,
                                last_cause: Some(
                                    "implicit RLO exceeded max_tries_to_achieve"
                                        .to_owned(),
                                ),
                            });
                        }
                        let cause = RetryCause::Limit {
                            control: "binary_implicit_rlo",
                            dt_factor,
                        };
                        self.star1
                            .roll_back(&mut plan1, retry_dt, cause.clone())
                            .map_err(|source| BinaryDriverError::Engine {
                                star: 1,
                                source,
                            })?;
                        self.star2
                            .roll_back(&mut plan2, retry_dt, cause)
                            .map_err(|source| BinaryDriverError::Engine {
                                star: 2,
                                source,
                            })?;
                        self.reset_j_ledgers();
                        self.controls.donor_index = start_donor_index;
                        mdot_try = self.state.mtransfer_rate;
                        rlo_solver = ImplicitRitterSolver::new(
                            self.controls.rlof.clone(),
                            self.state.change_factor,
                        );
                        continue;
                    }
                }
            }

            if let Some(violation) = adv.hard_limit {
                retries += 1;
                let dt_factor = if violation.reduces_timestep_due_to_j() {
                    self.controls.dt_reduction_factor_for_j
                } else {
                    self.controls.dt_reduction_factor_for_hard_limit
                };
                let retry_dt = dt_try * dt_factor;
                if retries >= self.controls.max_tries {
                    return Err(BinaryDriverError::TooManyTries {
                        tries: self.controls.max_tries,
                        dt: retry_dt,
                        last_cause: Some(format!("hard limit: {violation:?}")),
                    });
                }
                let cause = RetryCause::Limit {
                    control: "binary_hard_limit",
                    dt_factor,
                };
                self.star1
                    .roll_back(&mut plan1, retry_dt, cause.clone())
                    .map_err(|source| BinaryDriverError::Engine {
                        star: 1,
                        source,
                    })?;
                self.star2.roll_back(&mut plan2, retry_dt, cause).map_err(
                    |source| BinaryDriverError::Engine { star: 2, source },
                )?;
                self.reset_j_ledgers();
                if do_rlof {
                    self.controls.donor_index = start_donor_index;
                    mdot_try = self.state.mtransfer_rate;
                    rlo_solver = ImplicitRitterSolver::new(
                        self.controls.rlof.clone(),
                        self.state.change_factor,
                    );
                }
                continue;
            }

            let mut next_dt = acc1
                .next_dt()
                .min(acc2.next_dt())
                .min(self.controls.max_dt_s);
            if adv.next_max_timestep_s > 0.0 {
                next_dt = next_dt.min(adv.next_max_timestep_s);
            }
            acc1.cap_next_dt(next_dt).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            })?;
            acc2.cap_next_dt(next_dt).map_err(|source| {
                BinaryDriverError::Engine { star: 2, source }
            })?;

            let out1 = self.star1.commit(plan1, acc1).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            })?;
            acc2.cap_next_dt(self.star1.state().dt).map_err(|source| {
                BinaryDriverError::Engine { star: 2, source }
            })?;
            let out2 = self.star2.commit(plan2, acc2).map_err(|source| {
                BinaryDriverError::Engine { star: 2, source }
            })?;

            let record = BinaryStepRecord {
                model_number: adv.next.model_number,
                dt: dt_try,
                next_dt: self.star1.state().dt.min(self.star2.state().dt),
                age: adv.next.age,
                retries,
                redos,
                step_wall_s: t0.elapsed().as_secs_f64(),
                dt_reason: adv.reason,
                j_orb: adv.next.angular_momentum_j,
                separation: adv.next.separation,
                period: adv.next.period,
                rl_relative_gap: adv.next.rl_relative_gap,
                jdot_gr: adv.next.jdot_gr,
                jdot_mb: adv.next.jdot_mb,
                using_jdot_mb: adv.next.using_jdot_mb,
                mtransfer_rate: adv.next.mtransfer_rate,
                step_mtransfer_rate: mdot_try,
                wind_edd: None,
                donor_index: self.controls.donor_index,
                wind_am_loss,
            };
            let doing_first_model = self.state.model_number == 0;
            self.state = adv.next;
            self.last_mstar_dot = applied_mstar_dot;

            if let Some(reason) = adv.terminate {
                return Ok(BinaryOutcome::Terminated {
                    reason,
                    record: Some(record),
                });
            }
            if let Some(reason) = check_initial_overflow_termination(
                doing_first_model,
                self.controls.terminate_if_initial_overflow,
                self.controls.ignore_rlof_flag,
                false,
                self.controls.donor_index,
                self.point_mass_i,
                self.state.rl_relative_gap,
            ) {
                return Ok(BinaryOutcome::Terminated {
                    reason,
                    record: Some(record),
                });
            }
            if let StepOutcome::Terminated { reason } = out1 {
                return Ok(BinaryOutcome::Terminated {
                    reason: format!("star 1 terminated: {reason}"),
                    record: Some(record),
                });
            }
            if let StepOutcome::Terminated { reason } = out2 {
                return Ok(BinaryOutcome::Terminated {
                    reason: format!("star 2 terminated: {reason}"),
                    record: Some(record),
                });
            }
            return Ok(BinaryOutcome::Accepted(record));
        }
    }

    #[allow(clippy::too_many_lines)]
    fn step_with_one_point_mass(
        &mut self,
        pm: usize,
        external_dt_cap: Option<f64>,
    ) -> Result<BinaryOutcome, BinaryDriverError> {
        let t0 = Instant::now();
        let live = 1 - pm;
        let star_num = live + 1;
        self.update_tidal_slots()?;
        let limits = &self.controls.jdot_mb_limits;
        let (qc_live, qe_live) = if live == 0 {
            conv_core_and_env_q(
                self.star1.state(),
                self.star1.derived(),
                self.conv[0],
                None,
                limits.qlim_for_check_rad_core,
                limits.qlim_for_check_conv_env,
            )
        } else {
            conv_core_and_env_q(
                self.star2.state(),
                self.star2.derived(),
                self.conv[1],
                None,
                limits.qlim_for_check_rad_core,
                limits.qlim_for_check_conv_env,
            )
        };
        let mut qconv_core = [0.0; 2];
        let mut qconv_env = [0.0; 2];
        qconv_core[live] = qc_live;
        qconv_env[live] = qe_live;

        let mut dt_cap = self.controls.max_dt_s;
        if self.state.max_timestep_sec > 0.0 {
            dt_cap = dt_cap.min(self.state.max_timestep_sec);
        }
        if let Some(ext) = external_dt_cap {
            if !(ext.is_finite() && ext > 0.0) {
                return Err(BinaryDriverError::Kernel(
                    BinaryKernelError::InvalidInput("external_dt_cap"),
                ));
            }
            dt_cap = dt_cap.min(ext);
        }

        let mut plan = {
            let prep = if live == 0 {
                self.star1.prepare_step_at_most(dt_cap)
            } else {
                self.star2.prepare_step_at_most(dt_cap)
            };
            match prep.map_err(|source| BinaryDriverError::Engine {
                star: star_num,
                source,
            })? {
                Prepared::Ready(p) => p,
                Prepared::Terminated { reason } => {
                    return Ok(BinaryOutcome::Terminated {
                        reason,
                        record: None,
                    });
                }
            }
        };

        let live_wind = self.eval_wind_rate(live)?;
        let mut retries = 0_u32;
        loop {
            let dt_try = plan.dt();
            if dt_try < self.controls.min_dt_s {
                return Err(BinaryDriverError::TimeStepTooSmall {
                    dt: dt_try,
                    min_dt: self.controls.min_dt_s,
                });
            }
            if live_wind != 0.0 {
                let st = if live == 0 {
                    self.star1.state()
                } else {
                    self.star2.state()
                };
                let xa = removed_surface_x(st, (-live_wind).max(0.0) * dt_try);
                let mr = Some(MassRate {
                    mdot: live_wind,
                    accreted_x: xa,
                    accreted_j: 0.0,
                });
                let set = if live == 0 {
                    self.star1.set_mass_rate(mr)
                } else {
                    self.star2.set_mass_rate(mr)
                };
                set.map_err(|source| BinaryDriverError::Engine {
                    star: star_num,
                    source,
                })?;
            } else {
                let set = if live == 0 {
                    self.star1.set_mass_rate(None)
                } else {
                    self.star2.set_mass_rate(None)
                };
                set.map_err(|source| BinaryDriverError::Engine {
                    star: star_num,
                    source,
                })?;
            }
            self.update_tidal_orbit(live)?;
            let verdict = if live == 0 {
                match self.star1.try_step(&mut plan).map_err(|source| {
                    BinaryDriverError::Engine { star: 1, source }
                })? {
                    TryResult::Finished(terms) => self
                        .star1
                        .assess_try(&mut plan, &terms)
                        .map_err(|source| BinaryDriverError::Engine {
                            star: 1,
                            source,
                        })?,
                    TryResult::Retry { dt, cause } => {
                        TryVerdict::Retry { dt, cause }
                    }
                }
            } else {
                match self.star2.try_step(&mut plan).map_err(|source| {
                    BinaryDriverError::Engine { star: 2, source }
                })? {
                    TryResult::Finished(terms) => self
                        .star2
                        .assess_try(&mut plan, &terms)
                        .map_err(|source| BinaryDriverError::Engine {
                            star: 2,
                            source,
                        })?,
                    TryResult::Retry { dt, cause } => {
                        TryVerdict::Retry { dt, cause }
                    }
                }
            };
            if let TryVerdict::Retry { dt, cause } = verdict {
                retries += 1;
                if retries >= self.controls.max_tries {
                    return Err(BinaryDriverError::TooManyTries {
                        tries: self.controls.max_tries,
                        dt,
                        last_cause: Some(format!("star {star_num}: {cause:?}")),
                    });
                }
                let rb = if live == 0 {
                    self.star1.roll_back(&mut plan, dt, cause)
                } else {
                    self.star2.roll_back(&mut plan, dt, cause)
                };
                rb.map_err(|source| BinaryDriverError::Engine {
                    star: star_num,
                    source,
                })?;
                self.reset_j_ledgers();
                continue;
            }
            let TryVerdict::Accept(mut acc) = verdict else {
                unreachable!()
            };

            let (m_live, r_live, env_live) = if live == 0 {
                let m = star_mass_g(self.star1.trial_state());
                let r = star_radius_cm(self.star1.trial_state());
                let env = star_env_mass_msun(
                    1,
                    m,
                    self.star1.trial_state(),
                    &self.species[0],
                    self.controls.report_controls[0],
                )?;
                (m, r, env)
            } else {
                let m = star_mass_g(self.star2.trial_state());
                let r = star_radius_cm(self.star2.trial_state());
                let env = star_env_mass_msun(
                    2,
                    m,
                    self.star2.trial_state(),
                    &self.species[1],
                    self.controls.report_controls[1],
                )?;
                (m, r, env)
            };
            let mut m_new = self.state.m;
            m_new[live] = m_live;
            let mut r_new = [0.0; 2];
            r_new[live] = r_live;
            let mut env_mass_msun =
                [self.state.m[0] / MSUN, self.state.m[1] / MSUN];
            env_mass_msun[live] = env_live;

            let orbit_in = DetachedOrbitInputs {
                m_new,
                r_new,
                qconv_core,
                qconv_env,
                env_mass_msun,
                dt: dt_try,
            };
            let mut orb_ctrl = self.controls.clone();
            orb_ctrl.donor_index = live;
            let live_rates = (live_wind != 0.0).then_some(MassLossRates {
                mdot_sys_tr_donor: 0.0,
                mdot_sys_wind_donor: live_wind.min(0.0),
                mdot_sys_tr_accretor: 0.0,
                mdot_sys_wind_accretor: 0.0,
                mdot_sys_cct: 0.0,
                gamma_mt: self.controls.mass_transfer_gamma,
            });
            let spin_orbit = if self.controls.do_jdot_ls {
                let (s_old_opt, s_new_opt) = if live == 0 {
                    (
                        total_spin_j(self.star1.state())?,
                        total_spin_j(self.star1.trial_state())?,
                    )
                } else {
                    (
                        total_spin_j(self.star2.state())?,
                        total_spin_j(self.star2.trial_state())?,
                    )
                };
                match (s_old_opt, s_new_opt) {
                    (Some(s_old), Some(s_new)) => {
                        let am_removed = if live_wind < 0.0 {
                            let Some(ledger) = self.j_ledgers[live].as_ref()
                            else {
                                return Err(BinaryDriverError::Config(
                                    format!(
                                    "do_jdot_ls with rotation and mass loss \
                                     on star {star_num} \
                                     (mstar_dot={live_wind:.3e} g/s < 0) \
                                     requires with_j_ledgers"
                                ),
                                ));
                            };
                            ledger.current_try()
                        } else {
                            0.0
                        };
                        Some(SpinOrbitState {
                            doing_first_model_of_run: self.state.model_number
                                == 0,
                            point_mass_i: pm + 1,
                            model_twins_flag: false,
                            donor: SpinOrbitComponent {
                                s_old,
                                s_new,
                                mstar_dot: live_wind,
                                am_removed,
                                mdot_system_wind: live_wind.min(0.0),
                            },
                            accretor: SpinOrbitComponent {
                                s_old: 0.0,
                                s_new: 0.0,
                                mstar_dot: 0.0,
                                am_removed: 0.0,
                                mdot_system_wind: 0.0,
                            },
                            dt: dt_try,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };
            let wind_am_loss =
                spin_orbit.as_ref().map_or(0.0, spin_orbit_wind_am_loss);
            let mut adv = match advance_orbit_impl(
                &self.state,
                &orbit_in,
                &orb_ctrl,
                0.0,
                live_rates,
                spin_orbit,
                None,
                false,
            )? {
                DetachedOrbitStep::NegativeJ {
                    j_orb, dt_factor, ..
                } => {
                    retries += 1;
                    let retry_dt = dt_try * dt_factor;
                    if retries >= self.controls.max_tries {
                        return Err(BinaryDriverError::TooManyTries {
                            tries: self.controls.max_tries,
                            dt: retry_dt,
                            last_cause: Some(format!(
                                "negative J_orb={j_orb:e}"
                            )),
                        });
                    }
                    let cause = RetryCause::Limit {
                        control: "binary_negative_j_orb",
                        dt_factor,
                    };
                    let rb = if live == 0 {
                        self.star1.roll_back(&mut plan, retry_dt, cause)
                    } else {
                        self.star2.roll_back(&mut plan, retry_dt, cause)
                    };
                    rb.map_err(|source| BinaryDriverError::Engine {
                        star: star_num,
                        source,
                    })?;
                    self.reset_j_ledgers();
                    continue;
                }
                DetachedOrbitStep::Advanced(a) => {
                    if let Some(violation) = a.hard_limit {
                        retries += 1;
                        let dt_factor =
                            self.controls.dt_reduction_factor_for_hard_limit;
                        let retry_dt = dt_try * dt_factor;
                        if retries >= self.controls.max_tries {
                            return Err(BinaryDriverError::TooManyTries {
                                tries: self.controls.max_tries,
                                dt: retry_dt,
                                last_cause: Some(format!(
                                    "hard limit {violation:?}"
                                )),
                            });
                        }
                        let cause = RetryCause::Limit {
                            control: "binary_hard_limit",
                            dt_factor,
                        };
                        let rb = if live == 0 {
                            self.star1.roll_back(&mut plan, retry_dt, cause)
                        } else {
                            self.star2.roll_back(&mut plan, retry_dt, cause)
                        };
                        rb.map_err(|source| BinaryDriverError::Engine {
                            star: star_num,
                            source,
                        })?;
                        self.reset_j_ledgers();
                        continue;
                    }
                    a
                }
            };
            let mut next_dt = self.controls.max_dt_s;
            if adv.next_max_timestep_s > 0.0 {
                next_dt = next_dt.min(adv.next_max_timestep_s);
            }
            acc.cap_next_dt(next_dt).map_err(|source| {
                BinaryDriverError::Engine {
                    star: star_num,
                    source,
                }
            })?;
            let (out, live_next_dt) = if live == 0 {
                let o = self.star1.commit(plan, acc).map_err(|source| {
                    BinaryDriverError::Engine { star: 1, source }
                })?;
                (o, self.star1.state().dt)
            } else {
                let o = self.star2.commit(plan, acc).map_err(|source| {
                    BinaryDriverError::Engine { star: 2, source }
                })?;
                (o, self.star2.state().dt)
            };
            adv.next.r[pm] = 0.0;
            let record = BinaryStepRecord {
                model_number: adv.next.model_number,
                dt: dt_try,
                next_dt: live_next_dt,
                age: adv.next.age,
                retries,
                redos: 0,
                step_wall_s: t0.elapsed().as_secs_f64(),
                dt_reason: adv.reason,
                j_orb: adv.next.angular_momentum_j,
                separation: adv.next.separation,
                period: adv.next.period,
                rl_relative_gap: adv.next.rl_relative_gap,
                jdot_gr: adv.next.jdot_gr,
                jdot_mb: adv.next.jdot_mb,
                using_jdot_mb: adv.next.using_jdot_mb,
                mtransfer_rate: 0.0,
                step_mtransfer_rate: 0.0,
                wind_edd: None,
                donor_index: live,
                wind_am_loss,
            };
            let doing_first_model = self.state.model_number == 0;
            self.state = adv.next;
            self.last_mstar_dot[live] = live_wind;
            self.last_mstar_dot[pm] = 0.0;
            if let Some(reason) = adv.terminate {
                return Ok(BinaryOutcome::Terminated {
                    reason,
                    record: Some(record),
                });
            }
            if let Some(reason) = check_initial_overflow_termination(
                doing_first_model,
                self.controls.terminate_if_initial_overflow,
                self.controls.ignore_rlof_flag,
                false,
                self.controls.donor_index,
                self.point_mass_i,
                self.state.rl_relative_gap,
            ) {
                return Ok(BinaryOutcome::Terminated {
                    reason,
                    record: Some(record),
                });
            }
            if let StepOutcome::Terminated { reason } = out {
                return Ok(BinaryOutcome::Terminated {
                    reason: format!("star {star_num} terminated: {reason}"),
                    record: Some(record),
                });
            }
            return Ok(BinaryOutcome::Accepted(record));
        }
    }
}

/// Evaluates MESA `26.4.1` `set_donor_star`
/// (`binary/private/binary_evolve.f90:208-255`), switching
/// `controls.donor_index` (`0 <-> 1`) and flipping `mtransfer_rate` / solver
/// bracket when triggered.
///
/// Honors `keep_donor_fixed` before any positive-rate flip outside
/// `"contact"`, matching upstream precedence (`roche_lobe` ->
/// `mtransfer_rate > 0` -> `contact`).
pub fn set_donor_star_with(
    controls: &mut BinaryControls,
    solver: Option<&mut ImplicitRitterSolver>,
    mtransfer_rate: &mut f64,
    rl_gap_old: [f64; 2],
) -> bool {
    let is_contact = controls.rlof.mdot_scheme == MdotScheme::Contact;
    if controls.keep_donor_fixed && !is_contact {
        return false;
    }
    let d_i = controls.donor_index;
    let a_i = 1 - d_i;
    let small_mdot = (*mtransfer_rate / (MSUN / SECYER)).abs()
        < controls.mdot_limit_donor_switch;
    let tol = controls.rlof.implicit_scheme_tolerance;
    let mut switch_donor = false;
    if controls.rlof.mdot_scheme == MdotScheme::RocheLobe
        && small_mdot
        && rl_gap_old[a_i] > rl_gap_old[d_i]
    {
        switch_donor = true;
    } else if *mtransfer_rate > 0.0 {
        switch_donor = true;
        *mtransfer_rate = -*mtransfer_rate;
        if let Some(s) = solver {
            s.flip_for_contact_donor_switch(
                controls.report_rlo_solver_progress,
            );
        }
    } else if is_contact
        && rl_gap_old[a_i] > rl_gap_old[d_i]
        && rl_gap_old[a_i] < -tol
        && rl_gap_old[d_i] < -tol
        && small_mdot
    {
        switch_donor = true;
    }
    if switch_donor {
        controls.donor_index = a_i;
        if controls.report_rlo_solver_progress {
            eprintln!(
                "set_donor_star: donor switched {} -> {}",
                d_i + 1,
                a_i + 1
            );
        }
    }
    switch_donor
}

/// Shared orbital and envelope snapshot read by a binary tidal `other_torque`
/// hook attached to `star1` on a [`PointMassDriver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TidalOrbitSnapshot {
    /// Orbital period (`s`).
    pub period_s: f64,
    /// Orbital separation (`cm`).
    pub separation_cm: f64,
    /// Point-mass companion mass (`g`).
    pub m_companion_g: f64,
    /// Orbital eccentricity (`[0, 1)`).
    pub eccentricity: f64,
    /// Whether this is the first evolutionary model of the run.
    pub doing_first_model_of_run: bool,
    /// Convective envelope info for `SyncType::HutConv` (required after model 0).
    pub conv_env: Option<ConvectiveEnvelopeInfo>,
}

/// Wind angular-momentum loss (`g cm^2 s^-1`) excluded from `default_jdot_ls`
/// (`binary_jdot.f90:155-166`). Returns `0.0` on `doing_first_model_of_run`.
#[must_use]
fn spin_orbit_wind_am_loss(ls: &SpinOrbitState) -> f64 {
    if ls.doing_first_model_of_run {
        return 0.0;
    }
    let mut loss = 0.0_f64;
    if ls.donor.mstar_dot < 0.0 {
        loss += ls.donor.am_removed
            * (ls.donor.mdot_system_wind / ls.donor.mstar_dot).abs();
    }
    if ls.point_mass_i == 0 && ls.accretor.mstar_dot < 0.0 {
        loss += ls.accretor.am_removed;
    }
    loss
}

/// Computes total spin angular momentum `sum_k j_rot[k] * dm_bar[k]`
/// (`g cm^2 s^-1`) matching MESA's `set_dm_bar` (`star_utils.f90:651-665`).
///
/// Returns `Ok(None)` only when rotation is off (`state.j_rot.is_none()`).
///
/// # Errors
///
/// Returns [`BinaryDriverError::Config`] if `state.j_rot` length disagrees
/// with `state.dm.len()` or if the state has zero zones.
pub fn total_spin_j(state: &State) -> Result<Option<f64>, BinaryDriverError> {
    let Some(j) = state.j_rot.as_ref() else {
        return Ok(None);
    };
    let dm = &state.dm;
    let nz = dm.len();
    if j.len() != nz || nz == 0 {
        return Err(BinaryDriverError::Config(format!(
            "total_spin_j: j_rot length {} does not match dm length {nz}",
            j.len()
        )));
    }
    let mut total = 0.0_f64;
    for k in 0..nz {
        let dm_bar = if k == 0 {
            0.5 * dm[0]
        } else if k + 1 == nz {
            0.5 * dm[k - 1] + dm[k]
        } else {
            0.5 * (dm[k - 1] + dm[k])
        };
        total += j[k] * dm_bar;
    }
    Ok(Some(total))
}

/// Returns per-zone convective mixing flags matching `conv_core_and_env_q`:
/// prefers `MLT_VC` under [`MltOption::Tdc`] when present with length `nz`,
/// otherwise evaluates [`face_profile_with`] on `(state, derived, conv)`.
fn convective_mix_types(
    state: &State,
    derived: &Derived,
    conv: Convection,
) -> Vec<MixingType> {
    let nz = state.n_zones();
    let is_conv = |c: bool| {
        if c {
            MixingType::Convection
        } else {
            MixingType::None
        }
    };
    if matches!(conv.option, MltOption::Tdc(_)) {
        if let Some(f) = state.field(MLT_VC).filter(|f| f.values.len() == nz) {
            return f.values.iter().map(|&v| is_conv(v > 0.0)).collect();
        }
    }
    face_profile_with::<Exact>(state, derived, conv, &[])
        .into_iter()
        .map(|(_, _, class)| is_conv(class == MixClass::Convective))
        .collect()
}

/// Scans outward-in for the convective envelope base matching MESA's
/// `has_convective_envelope` block (`binary/private/binary_tides.f90:403-437`).
///
/// Finds the first cell from the surface that is NOT convective and has
/// `rho(k) > 1e5 * rho(1)`; `m_env` and `r_env` are the mass and depth outside
/// that cell. If no such cell exists, the star is treated as fully convective
/// (`m_env = m(1) / Msun`, `r_env = r(1) / Rsun`).
///
/// # Errors
///
/// Returns [`BinaryDriverError::Config`] if the state has zero zones, if
/// `mix_type` length does not match `state.n_zones()`, or if `r_env <= 0` or
/// `l_phot <= 0`.
pub fn conv_env_info_scan(
    state: &State,
    mix_type: &[MixingType],
) -> Result<ConvectiveEnvelopeInfo, BinaryDriverError> {
    let nz = state.n_zones();
    if nz == 0 {
        return Err(BinaryDriverError::Config(
            "conv_env_info_scan: state has zero zones".to_owned(),
        ));
    }
    if mix_type.len() != nz {
        return Err(BinaryDriverError::Config(format!(
            "conv_env_info_scan: mix_type length {} does not match nz {nz}",
            mix_type.len()
        )));
    }
    let rho0 = exp(state.ln_rho[0]);
    let m_surf = state.inner.m + state.dm.iter().sum::<f64>();
    let r_phot = exp(state.ln_r[0]);
    let mut m_env_g = m_surf;
    let mut r_env_cm = r_phot;
    let mut m_face = m_surf;
    for k in 0..nz {
        if k > 0 {
            m_face -= state.dm[k - 1];
        }
        let rho_k = exp(state.ln_rho[k]);
        if mix_type[k] != MixingType::Convection && rho_k > 1.0e5 * rho0 {
            r_env_cm = (r_phot - exp(state.ln_r[k])).max(0.0);
            m_env_g = (m_surf - m_face).max(0.0);
            break;
        }
    }
    let r_env_rsun = r_env_cm / RSUN;
    let l_phot_lsun = state.lum[0] / LSUN;
    if !(r_env_rsun > 0.0 && l_phot_lsun > 0.0) {
        return Err(BinaryDriverError::Config(format!(
            "conv_env_info_scan: non-positive envelope extent/luminosity \
             (r_env_rsun={r_env_rsun:.3e}, l_phot_lsun={l_phot_lsun:.3e})"
        )));
    }
    let omega_avg_surf = state.omega(0, r_phot).unwrap_or(0.0);
    Ok(ConvectiveEnvelopeInfo {
        m_env_msun: m_env_g / MSUN,
        r_env_rsun,
        l_phot_lsun,
        omega_avg_surf,
    })
}

/// Lockstep driver evolving one [`StarRecipe`] donor (`star1`) against a
/// point-mass companion (`m2`, `point_mass_i = 2`,
/// `evolve_both_stars = .false.`).
///
/// Uses full [`Engine::snapshot`] / [`Engine::restore`] on every implicit RLOF
/// redo (`mdot_scheme = "Ritter"` or `"roche_lobe"`), applies fixed
/// non-conservative transfer fractions `(alpha, beta, delta, gamma)`, and
/// optionally caps point-mass accretion at the Eddington limit.
pub struct PointMassDriver<E: Extras> {
    /// Donor star engine (`star1`).
    pub star1: Engine<Exact, StarRecipe, E>,
    /// Current binary orbital state (`m[1]` holds the point mass).
    pub state: BinaryState,
    /// Binary evolution controls.
    pub controls: BinaryControls,
    conv: Convection,
    species: Species,
    eq_initial_bh_mass_g: f64,
    donor_wind_cfg: Option<StarConfig>,
    donor_other_wind: Option<OtherWindRule>,
    tidal_orbit: Option<Arc<Mutex<TidalOrbitSnapshot>>>,
    j_ledger: Option<spyres_next_star::rotation::JLedger>,
}

impl<E: Extras> PointMassDriver<E> {
    /// Optional angular-momentum ledger attached to `star1`.
    #[must_use]
    pub const fn j_ledger(
        &self,
    ) -> Option<&spyres_next_star::rotation::JLedger> {
        self.j_ledger.as_ref()
    }

    /// Species table for `star1`.
    #[must_use]
    pub const fn species(&self) -> &Species {
        &self.species
    }

    /// Optional donor wind config for `star1`.
    #[must_use]
    pub const fn donor_wind_cfg(&self) -> Option<&StarConfig> {
        self.donor_wind_cfg.as_ref()
    }

    /// Atomically replaces `star1`'s engine and all net-dependent handles
    /// (`species`, `donor_wind_cfg`, `tidal_orbit`, `j_ledger`), e.g. after
    /// `auto_extend_net`.
    pub fn replace_star1(
        &mut self,
        star: Engine<Exact, StarRecipe, E>,
        species: Species,
        wind_cfg: Option<StarConfig>,
        tidal_orbit: Option<Arc<Mutex<TidalOrbitSnapshot>>>,
        j_ledger: Option<spyres_next_star::rotation::JLedger>,
    ) {
        self.star1 = star;
        self.species = species;
        self.donor_wind_cfg = wind_cfg;
        self.tidal_orbit = tidal_orbit;
        self.j_ledger = j_ledger;
    }

    /// Constructs a 1-star + point-mass driver from an initialized donor
    /// engine and either an initial period (`period_s`) or initial separation
    /// (`separation_cm`, preferred when `Some`).
    ///
    /// # Errors
    /// Returns [`BinaryDriverError::Kernel`] if the initial orbit is invalid,
    /// [`BinaryDriverError::Config`] if `m2_g <= 0` or neither period nor
    /// separation is provided, or [`BinaryDriverError::Report`] if the initial
    /// helium core mass fails.
    pub fn new(
        star1: Engine<Exact, StarRecipe, E>,
        conv: Convection,
        species: Species,
        m2_g: f64,
        period_s: Option<f64>,
        separation_cm: Option<f64>,
        eccentricity: f64,
        mut controls: BinaryControls,
    ) -> Result<Self, BinaryDriverError> {
        if !(m2_g.is_finite() && m2_g > 0.0) {
            return Err(BinaryDriverError::Config(
                "point-mass m2 must be finite and positive".to_owned(),
            ));
        }
        check_point_mass_step_controls(&controls)?;
        controls.is_point_mass_companion = true;
        controls.donor_index = 0;
        let m1_g = star_mass_g(star1.state());
        let r1_cm = star_radius_cm(star1.state());
        let m = [m1_g, m2_g];
        let r = [r1_cm, 0.0];
        let mut state = if let Some(sep_cm) = separation_cm {
            BinaryState::from_separation(m, r, sep_cm, eccentricity)?
        } else if let Some(p_s) = period_s {
            BinaryState::from_period(m, r, p_s, eccentricity)?
        } else {
            return Err(BinaryDriverError::Config(
                "either period_s or separation_cm is required".to_owned(),
            ));
        };
        state.age = star1.state().age;
        state.model_number = star1.state().model_number;
        state.change_factor = controls.rlof.initial_change_factor;
        state.env_mass_msun = [
            star_env_mass_msun(
                1,
                m1_g,
                star1.state(),
                &species,
                controls.report_controls[0],
            )?,
            m2_g / MSUN,
        ];
        let eq_initial_bh_mass_g = if controls.eq_initial_bh_mass_msun > 0.0 {
            controls.eq_initial_bh_mass_msun * MSUN
        } else {
            let (_, eq_m) =
                eval_kerr_r_isco_and_eq_mass(m2_g, controls.initial_bh_spin)?;
            eq_m
        };
        Ok(Self {
            star1,
            state,
            controls,
            conv,
            species,
            eq_initial_bh_mass_g,
            donor_wind_cfg: None,
            donor_other_wind: None,
            tidal_orbit: None,
            j_ledger: None,
        })
    }

    /// Installs the donor star's angular-momentum loss ledger used by
    /// `do_jdot_ls` when the donor loses mass.
    #[must_use]
    pub fn with_j_ledger(
        mut self,
        ledger: Option<spyres_next_star::rotation::JLedger>,
    ) -> Self {
        self.j_ledger = ledger;
        self
    }

    fn reset_j_ledger(&self) {
        if let Some(l) = &self.j_ledger {
            l.reset_try();
        }
    }

    /// Attaches a shared orbital snapshot updated before each `star1` step
    /// for a binary tidal `other_torque` hook.
    #[must_use]
    pub fn with_tidal_orbit(
        mut self,
        orbit: Arc<Mutex<TidalOrbitSnapshot>>,
    ) -> Self {
        self.tidal_orbit = Some(orbit);
        self
    }

    /// Enables evaluation of the donor star's own stellar wind at the start
    /// of each step (combined additively with any RLOF `mtransfer_rate` so
    /// mass transfer does not overwrite the star's wind).
    #[must_use]
    pub fn with_donor_wind_config(mut self, cfg: StarConfig) -> Self {
        self.donor_wind_cfg = cfg.has_active_winds().then_some(cfg);
        self
    }

    /// Installs an optional `other_wind` hook for the donor star (`star1`).
    #[must_use]
    pub fn with_donor_other_wind(mut self, rule: OtherWindRule) -> Self {
        self.donor_other_wind = Some(rule);
        self
    }

    fn eval_donor_wind_rate(&self) -> Result<f64, BinaryDriverError> {
        let Some(wcfg) = &self.donor_wind_cfg else {
            return Ok(0.0);
        };
        let rate = if let Some(rule) = self.donor_other_wind.as_ref() {
            wind_mass_rate_with_hook::<Exact>(
                wcfg,
                self.star1.state(),
                &self.species,
                None,
                None,
                Some(rule),
            )
        } else {
            wind_mass_rate(wcfg, self.star1.state(), &self.species)
        }
        .map_err(|source| BinaryDriverError::Report { star: 1, source })?;
        Ok(rate.map_or(0.0, |r| r.mdot))
    }

    fn apply_donor_mass_rate(
        &mut self,
        mdot_rlof: f64,
        mdot_wind: f64,
        dt_try: f64,
    ) -> Result<(), BinaryDriverError> {
        if (!self.controls.do_rlof || self.controls.ignore_rlof_flag)
            && mdot_wind == 0.0
        {
            return Ok(());
        }
        let total_mdot = combine_donor_mass_rate(mdot_rlof, mdot_wind);
        if total_mdot == 0.0 {
            return self.star1.set_mass_rate(None).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            });
        }
        let xa = removed_surface_x(self.star1.state(), (-total_mdot) * dt_try);
        self.star1
            .set_mass_rate(Some(MassRate {
                mdot: total_mdot,
                accreted_x: xa,
                accreted_j: 0.0,
            }))
            .map_err(|source| BinaryDriverError::Engine { star: 1, source })
    }

    fn eval_explicit_ritter_mdot(
        &self,
        m_new: [f64; 2],
        r_new: [f64; 2],
        roche_new: [f64; 2],
    ) -> Result<f64, BinaryDriverError> {
        let ds = donor_surface_state(
            self.star1.trial_state(),
            self.star1.trial_derived(),
            m_new[0],
            m_new[1],
            r_new[0],
            roche_new[0],
        )?;
        Ok(eval_ritter_mdot_thin(&ds, false)?)
    }

    fn eval_explicit_kolb_mdot(
        &self,
        m_new: [f64; 2],
        r_new: [f64; 2],
        roche_new: [f64; 2],
    ) -> Result<f64, BinaryDriverError> {
        eval_kolb_mdot_from_state(
            self.star1.trial_state(),
            self.star1.trial_derived(),
            m_new[0],
            m_new[1],
            r_new[0],
            roche_new[0],
        )
    }

    fn compute_mdot_edd_and_rates(
        &self,
        mdot_try: f64,
        donor_wind_mdot: f64,
    ) -> Result<
        (f64, MassLossRates, Option<WindEddingtonDiag>),
        BinaryDriverError,
    > {
        let (mdot_edd, eta) =
            if self.controls.limit_retention_by_mdot_edd
                || self.controls.use_radiation_corrected_transfer_rate
            {
                let st = self.star1.trial_state();
                let drv = self.star1.trial_derived();
                let kappa_surf =
                    if self.controls.use_es_opacity_for_mdot_edd {
                        drv.kap.kap.val.first().copied().unwrap_or(0.0)
                    } else {
                        drv.kap.kap.val.first().copied().ok_or(
                            BinaryKernelError::InvalidInput("kappa_surf"),
                        )?
                    };
                let surface_h1 = if st.n_zones() > 0 && st.x.n_species() > 0 {
                    st.x.get(self.species.h1, 0)
                } else {
                    0.0
                };
                let lim = eval_mdot_edd(&EddingtonParams {
                    m_accretor: self.state.m[1],
                    eq_initial_bh_mass: self.eq_initial_bh_mass_g,
                    kappa_surf,
                    surface_h1,
                    use_es_opacity_for_mdot_edd: self
                        .controls
                        .use_es_opacity_for_mdot_edd,
                    use_this_for_mdot_edd_eta: self
                        .controls
                        .use_this_for_mdot_edd_eta,
                    use_this_for_mdot_edd_msun_yr: self
                        .controls
                        .use_this_for_mdot_edd_msun_yr,
                })?;
                (lim.mdot_edd, lim.eta)
            } else {
                (f64::INFINITY, 0.0)
            };

        let wind_frac = if self.controls.do_wind_mass_transfer_1 {
            eval_bondi_hoyle_wind_fraction(
                self.state.m[0],
                self.state.m[1],
                self.state.r[0].max(1.0),
                self.state.separation,
                self.state.eccentricity,
                self.controls.wind_bh_alpha_1,
                self.controls.wind_bh_beta_1,
                self.controls.max_wind_transfer_fraction_1,
            )?
        } else {
            0.0
        };
        Ok(wind_fed_transfer_rates(
            &self.controls,
            mdot_try,
            donor_wind_mdot,
            wind_frac,
            mdot_edd,
            eta,
        ))
    }

    /// Takes one binary step evolving `star1` and the point-mass companion.
    ///
    /// # Errors
    /// See [`PointMassDriver::step_with_cap`].
    pub fn step(&mut self) -> Result<BinaryOutcome, BinaryDriverError> {
        self.step_with_cap(None)
    }

    /// Takes one binary step evolving `star1` and the point-mass companion,
    /// capped to at most `external_dt_cap` (`s`) when given.
    ///
    /// # Errors
    /// Returns [`BinaryDriverError`] if the star engine fails, retries exceed
    /// `controls.max_tries`, the timestep falls below `controls.min_dt_s`, or
    /// an orbital kernel rejects its inputs.
    #[allow(clippy::too_many_lines)]
    pub fn step_with_cap(
        &mut self,
        external_dt_cap: Option<f64>,
    ) -> Result<BinaryOutcome, BinaryDriverError> {
        let t0 = Instant::now();
        check_point_mass_step_controls(&self.controls)?;
        let limits = &self.controls.jdot_mb_limits;
        let (qc1, qe1) = conv_core_and_env_q(
            self.star1.state(),
            self.star1.derived(),
            self.conv,
            None,
            limits.qlim_for_check_rad_core,
            limits.qlim_for_check_conv_env,
        );
        let qconv_core = [qc1, 0.0];
        let qconv_env = [qe1, 0.0];

        let mut dt_cap = self.controls.max_dt_s;
        if self.state.max_timestep_sec > 0.0 {
            dt_cap = dt_cap.min(self.state.max_timestep_sec);
        }
        if let Some(ext) = external_dt_cap {
            if !(ext.is_finite() && ext > 0.0) {
                return Err(BinaryDriverError::Kernel(
                    BinaryKernelError::InvalidInput("external_dt_cap"),
                ));
            }
            dt_cap = dt_cap.min(ext);
        }

        let do_rlof = self.controls.do_rlof && !self.controls.ignore_rlof_flag;
        let explicit_mdot_mode =
            do_rlof && self.controls.rlof.max_tries_to_achieve == 0;
        // Take full engine snapshot before `prepare_step_at_most` (which can
        // remesh!) so `ImplicitAction::Redo` restores the exact pre-remesh
        // mesh and `accepted_*` face caches bit for bit.
        let step_snap = if do_rlof && !explicit_mdot_mode {
            Some(self.star1.snapshot())
        } else {
            None
        };

        let mut plan1 =
            match self.star1.prepare_step_at_most(dt_cap).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            })? {
                Prepared::Ready(p) => p,
                Prepared::Terminated { reason } => {
                    return Ok(BinaryOutcome::Terminated {
                        reason,
                        record: None,
                    });
                }
            };

        let donor_wind_rate = self.eval_donor_wind_rate()?;
        let max_redos = self
            .controls
            .max_tries
            .saturating_mul(
                self.controls.rlof.max_tries_to_achieve.saturating_add(1),
            )
            .saturating_add(2);

        let mut retries = 0_u32;
        let mut redos = 0_u32;
        let mut mdot_try = if !do_rlof {
            0.0
        } else if explicit_mdot_mode {
            let ds = donor_surface_state(
                self.star1.state(),
                self.star1.derived(),
                self.state.m[0],
                self.state.m[1],
                self.state.r[0],
                self.state.rl[0],
            )?;
            let mdot = eval_ritter_mdot_thin(&ds, false)?;
            smooth_and_cap_explicit_mdot(
                self.state.mtransfer_rate,
                mdot,
                &self.controls.rlof,
            )?
        } else {
            self.state.mtransfer_rate
        };
        let mut rlo_solver = ImplicitRitterSolver::new(
            self.controls.rlof.clone(),
            self.state.change_factor,
        );

        loop {
            let dt_try = plan1.dt();
            if dt_try < self.controls.min_dt_s {
                return Err(BinaryDriverError::TimeStepTooSmall {
                    dt: dt_try,
                    min_dt: self.controls.min_dt_s,
                });
            }
            if do_rlof || donor_wind_rate != 0.0 {
                self.apply_donor_mass_rate(
                    if do_rlof { mdot_try } else { 0.0 },
                    donor_wind_rate,
                    dt_try,
                )?;
            }

            if let Some(slot) = &self.tidal_orbit {
                let first_model = self.state.model_number == 0;
                let conv_env = if first_model {
                    None
                } else {
                    let nz = self.star1.state().n_zones();
                    if self.star1.products().mix_type.len() == nz {
                        Some(conv_env_info_scan(
                            self.star1.state(),
                            &self.star1.products().mix_type,
                        )?)
                    } else {
                        let mix_types = convective_mix_types(
                            self.star1.state(),
                            self.star1.derived(),
                            self.conv,
                        );
                        Some(conv_env_info_scan(
                            self.star1.state(),
                            &mix_types,
                        )?)
                    }
                };
                let mut snap = slot.lock().map_err(|_| {
                    BinaryDriverError::Config(
                        "poisoned tidal orbit state".to_owned(),
                    )
                })?;
                *snap = TidalOrbitSnapshot {
                    period_s: self.state.period,
                    separation_cm: self.state.separation,
                    m_companion_g: self.state.m[1],
                    eccentricity: self.state.eccentricity,
                    doing_first_model_of_run: first_model,
                    conv_env,
                };
            }
            let s1_verdict =
                match self.star1.try_step(&mut plan1).map_err(|source| {
                    BinaryDriverError::Engine { star: 1, source }
                })? {
                    TryResult::Finished(terms1) => self
                        .star1
                        .assess_try(&mut plan1, &terms1)
                        .map_err(|source| BinaryDriverError::Engine {
                            star: 1,
                            source,
                        })?,
                    TryResult::Retry { dt, cause } => {
                        TryVerdict::Retry { dt, cause }
                    }
                };
            if let TryVerdict::Retry { dt, cause } = s1_verdict {
                retries += 1;
                if retries >= self.controls.max_tries {
                    return Err(BinaryDriverError::TooManyTries {
                        tries: self.controls.max_tries,
                        dt,
                        last_cause: Some(format!("star 1: {cause:?}")),
                    });
                }
                self.star1.roll_back(&mut plan1, dt, cause).map_err(
                    |source| BinaryDriverError::Engine { star: 1, source },
                )?;
                self.reset_j_ledger();
                if do_rlof && !explicit_mdot_mode {
                    mdot_try = self.state.mtransfer_rate;
                    rlo_solver = ImplicitRitterSolver::new(
                        self.controls.rlof.clone(),
                        self.state.change_factor,
                    );
                }
                continue;
            }
            let TryVerdict::Accept(mut acc1) = s1_verdict else {
                unreachable!()
            };

            let m_new_1 = star_mass_g(self.star1.trial_state());
            let donor_wind_mdot = if self.donor_wind_cfg.is_some() {
                donor_wind_rate.min(0.0)
            } else if self.controls.do_wind_mass_transfer_1 {
                ((m_new_1 - self.state.m[0]) / dt_try - mdot_try).min(0.0)
            } else {
                0.0
            };
            let (comp_mdot_a, rates, wind_edd) =
                self.compute_mdot_edd_and_rates(mdot_try, donor_wind_mdot)?;
            let m_new = [m_new_1, self.state.m[1] + comp_mdot_a * dt_try];
            let r_new = [star_radius_cm(self.star1.trial_state()), 0.0];
            let env_mass_msun = [
                star_env_mass_msun(
                    1,
                    m_new[0],
                    self.star1.trial_state(),
                    &self.species,
                    self.controls.report_controls[0],
                )?,
                m_new[1] / MSUN,
            ];
            let orbit_in = DetachedOrbitInputs {
                m_new,
                r_new,
                qconv_core,
                qconv_env,
                env_mass_msun,
                dt: dt_try,
            };
            let spin_orbit = if self.controls.do_jdot_ls {
                let s_old_opt = total_spin_j(self.star1.state())?;
                let s_new_opt = total_spin_j(self.star1.trial_state())?;
                match (s_old_opt, s_new_opt) {
                    (Some(s_old), Some(s_new)) => {
                        let mstar_dot_donor = mdot_try + donor_wind_mdot;
                        let am_removed = if mstar_dot_donor < 0.0 {
                            let Some(ledger) = self.j_ledger.as_ref() else {
                                return Err(BinaryDriverError::Config(
                                    format!(
                                    "do_jdot_ls with rotation and mass loss \
                                     (mstar_dot={mstar_dot_donor:.3e} g/s < 0) \
                                     requires with_j_ledger"
                                ),
                                ));
                            };
                            ledger.current_try()
                        } else {
                            0.0
                        };
                        Some(SpinOrbitState {
                            doing_first_model_of_run: self.state.model_number
                                == 0,
                            point_mass_i: 2,
                            model_twins_flag: false,
                            donor: SpinOrbitComponent {
                                s_old,
                                s_new,
                                mstar_dot: mstar_dot_donor,
                                am_removed,
                                mdot_system_wind: donor_wind_mdot,
                            },
                            accretor: SpinOrbitComponent {
                                s_old: 0.0,
                                s_new: 0.0,
                                mstar_dot: 0.0,
                                am_removed: 0.0,
                                mdot_system_wind: 0.0,
                            },
                            dt: dt_try,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };
            let wind_am_loss =
                spin_orbit.as_ref().map_or(0.0, spin_orbit_wind_am_loss);
            let mut adv = match advance_orbit_impl(
                &self.state,
                &orbit_in,
                &self.controls,
                mdot_try,
                Some(rates),
                spin_orbit,
                // Single-star driver always runs with `point_mass_i = 2`,
                // where MESA's `default_jdot_missing_wind` returns 0
                // (`binary_jdot.f90:183`).
                None,
                do_rlof,
            )? {
                DetachedOrbitStep::NegativeJ {
                    j_orb, dt_factor, ..
                } => {
                    retries += 1;
                    let retry_dt = dt_try * dt_factor;
                    if retries >= self.controls.max_tries {
                        return Err(BinaryDriverError::TooManyTries {
                            tries: self.controls.max_tries,
                            dt: retry_dt,
                            last_cause: Some(format!(
                                "negative J_orb={j_orb:e}"
                            )),
                        });
                    }
                    let cause = RetryCause::Limit {
                        control: "binary_negative_j_orb",
                        dt_factor,
                    };
                    self.star1.roll_back(&mut plan1, retry_dt, cause).map_err(
                        |source| BinaryDriverError::Engine { star: 1, source },
                    )?;
                    self.reset_j_ledger();
                    if do_rlof && !explicit_mdot_mode {
                        mdot_try = self.state.mtransfer_rate;
                        rlo_solver = ImplicitRitterSolver::new(
                            self.controls.rlof.clone(),
                            self.state.change_factor,
                        );
                    }
                    continue;
                }
                DetachedOrbitStep::Advanced(a) => a,
            };

            if do_rlof && explicit_mdot_mode {
                adv.next.mtransfer_rate = mdot_try;
            } else if do_rlof {
                if self.state.using_jdot_mb[0] && !adv.next.using_jdot_mb[0] {
                    rlo_solver.change_factor =
                        self.controls.rlof.max_change_factor;
                }
                let action = match self.controls.rlof.mdot_scheme {
                    MdotScheme::Ritter => {
                        let explicit_mdot = self.eval_explicit_ritter_mdot(
                            m_new,
                            r_new,
                            adv.next.rl,
                        )?;
                        rlo_solver.evaluate_try(mdot_try, explicit_mdot)
                    }
                    MdotScheme::Kolb => {
                        let explicit_mdot = self.eval_explicit_kolb_mdot(
                            m_new,
                            r_new,
                            adv.next.rl,
                        )?;
                        rlo_solver.evaluate_try(mdot_try, explicit_mdot)
                    }
                    MdotScheme::RocheLobe => rlo_solver
                        .evaluate_roche_lobe_try(
                            mdot_try,
                            adv.next.rl_relative_gap[0],
                        ),
                    MdotScheme::Contact => rlo_solver.evaluate_contact_try(
                        mdot_try,
                        adv.next.rl_relative_gap[0],
                        adv.next.rl_relative_gap[1],
                        m_new[0],
                        m_new[1],
                    ),
                };
                match action {
                    ImplicitAction::Accept(accepted_mdot) => {
                        adv.next.mtransfer_rate = accepted_mdot;
                        adv.next.change_factor = update_change_factor(
                            rlo_solver.change_factor,
                            self.state.mtransfer_rate,
                            accepted_mdot,
                            &self.controls.rlof,
                        );
                    }
                    ImplicitAction::Redo(next_mdot) => {
                        redos += 1;
                        if redos > max_redos {
                            return Err(BinaryDriverError::TooManyTries {
                                tries: max_redos,
                                dt: dt_try,
                                last_cause: Some(
                                    "implicit RLO exceeded max_redos"
                                        .to_owned(),
                                ),
                            });
                        }
                        let snap = step_snap
                            .as_ref()
                            .expect("do_rlof snapshot initialized");
                        self.star1.restore(snap).map_err(|source| {
                            BinaryDriverError::Engine { star: 1, source }
                        })?;
                        self.reset_j_ledger();
                        plan1 = match self
                            .star1
                            .prepare_step_at_most(dt_try)
                            .map_err(|source| BinaryDriverError::Engine {
                                star: 1,
                                source,
                            })? {
                            Prepared::Ready(p) => p,
                            Prepared::Terminated { reason } => {
                                return Ok(BinaryOutcome::Terminated {
                                    reason,
                                    record: None,
                                });
                            }
                        };
                        mdot_try = next_mdot;
                        continue;
                    }
                    ImplicitAction::Retry => {
                        retries += 1;
                        let dt_factor =
                            self.controls.dt_reduction_factor_for_implicit_rlo;
                        let retry_dt = dt_try * dt_factor;
                        if retries >= self.controls.max_tries {
                            return Err(BinaryDriverError::TooManyTries {
                                tries: self.controls.max_tries,
                                dt: retry_dt,
                                last_cause: Some(
                                    "implicit RLO exceeded max_tries_to_achieve"
                                        .to_owned(),
                                ),
                            });
                        }
                        let cause = RetryCause::Limit {
                            control: "binary_implicit_rlo",
                            dt_factor,
                        };
                        self.star1
                            .roll_back(&mut plan1, retry_dt, cause)
                            .map_err(|source| BinaryDriverError::Engine {
                                star: 1,
                                source,
                            })?;
                        self.reset_j_ledger();
                        mdot_try = self.state.mtransfer_rate;
                        rlo_solver = ImplicitRitterSolver::new(
                            self.controls.rlof.clone(),
                            self.state.change_factor,
                        );
                        continue;
                    }
                }
            }

            if let Some(violation) = adv.hard_limit {
                retries += 1;
                let dt_factor = if violation.reduces_timestep_due_to_j() {
                    self.controls.dt_reduction_factor_for_j
                } else {
                    self.controls.dt_reduction_factor_for_hard_limit
                };
                let retry_dt = dt_try * dt_factor;
                if retries >= self.controls.max_tries {
                    return Err(BinaryDriverError::TooManyTries {
                        tries: self.controls.max_tries,
                        dt: retry_dt,
                        last_cause: Some(format!("hard limit: {violation:?}")),
                    });
                }
                let cause = RetryCause::Limit {
                    control: "binary_hard_limit",
                    dt_factor,
                };
                self.star1.roll_back(&mut plan1, retry_dt, cause).map_err(
                    |source| BinaryDriverError::Engine { star: 1, source },
                )?;
                self.reset_j_ledger();
                if do_rlof && !explicit_mdot_mode {
                    mdot_try = self.state.mtransfer_rate;
                    rlo_solver = ImplicitRitterSolver::new(
                        self.controls.rlof.clone(),
                        self.state.change_factor,
                    );
                }
                continue;
            }

            let mut next_dt = acc1.next_dt().min(self.controls.max_dt_s);
            if adv.next_max_timestep_s > 0.0 {
                next_dt = next_dt.min(adv.next_max_timestep_s);
            }
            acc1.cap_next_dt(next_dt).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            })?;
            let out1 = self.star1.commit(plan1, acc1).map_err(|source| {
                BinaryDriverError::Engine { star: 1, source }
            })?;

            let record = BinaryStepRecord {
                model_number: adv.next.model_number,
                dt: dt_try,
                next_dt: self.star1.state().dt,
                age: adv.next.age,
                retries,
                redos,
                step_wall_s: t0.elapsed().as_secs_f64(),
                dt_reason: adv.reason,
                j_orb: adv.next.angular_momentum_j,
                separation: adv.next.separation,
                period: adv.next.period,
                rl_relative_gap: adv.next.rl_relative_gap,
                jdot_gr: adv.next.jdot_gr,
                jdot_mb: adv.next.jdot_mb,
                using_jdot_mb: adv.next.using_jdot_mb,
                mtransfer_rate: adv.next.mtransfer_rate,
                step_mtransfer_rate: mdot_try,
                wind_edd,
                donor_index: 0,
                wind_am_loss,
            };
            let doing_first_model = self.state.model_number == 0;
            self.state = adv.next;

            if let Some(reason) = adv.terminate {
                return Ok(BinaryOutcome::Terminated {
                    reason,
                    record: Some(record),
                });
            }
            if let Some(reason) = check_initial_overflow_termination(
                doing_first_model,
                self.controls.terminate_if_initial_overflow,
                self.controls.ignore_rlof_flag,
                false,
                0,
                1,
                self.state.rl_relative_gap,
            ) {
                return Ok(BinaryOutcome::Terminated {
                    reason,
                    record: Some(record),
                });
            }
            if let StepOutcome::Terminated { reason } = out1 {
                return Ok(BinaryOutcome::Terminated {
                    reason: format!("star 1 terminated: {reason}"),
                    record: Some(record),
                });
            }
            return Ok(BinaryOutcome::Accepted(record));
        }
    }
}

/// Specific angular momentum of accreted material (`binary_mdot.f90:950-986`,
/// A.3.3 of de Mink et al. 2013), in CGS units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccretedMaterialJ {
    /// `1` = direct impact (`r_accretor >= min_r`), `2` = disk
    /// (`r_accretor < min_r`).
    pub accretion_mode: u8,
    /// Specific angular momentum `accreted_material_j` (`cm^2 s^-1`).
    pub accreted_j: f64,
    /// Ratio `accreted_j / sqrt(G * m_accretor * r_accretor)`.
    pub acc_am_div_kep_am: f64,
    /// Stream minimum-approach radius `r_min` (`cm`).
    pub min_r: f64,
}

/// Evaluates MESA's `eval_accreted_material_j` (`binary_mdot.f90:950-986`,
/// CGS units: `g`, `cm`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any input is non-finite or
/// non-positive.
pub fn eval_accreted_material_j(
    m_donor: f64,
    m_accretor: f64,
    r_accretor: f64,
    separation: f64,
) -> Result<AccretedMaterialJ, BinaryKernelError> {
    if !(m_donor.is_finite() && m_donor > 0.0) {
        return Err(BinaryKernelError::InvalidInput("m_donor"));
    }
    if !(m_accretor.is_finite() && m_accretor > 0.0) {
        return Err(BinaryKernelError::InvalidInput("m_accretor"));
    }
    if !(r_accretor.is_finite() && r_accretor > 0.0) {
        return Err(BinaryKernelError::InvalidInput("r_accretor"));
    }
    if !(separation.is_finite() && separation > 0.0) {
        return Err(BinaryKernelError::InvalidInput("separation"));
    }
    let qratio = (m_accretor / m_donor).clamp(0.0667, 15.0);
    let min_r = 0.0425 * separation * (qratio + qratio * qratio).powf(0.25);
    let j_kep = (STANDARD_CGRAV * m_accretor * r_accretor).sqrt();
    let (accretion_mode, accreted_j) = if r_accretor < min_r {
        (2, j_kep)
    } else {
        (1, (STANDARD_CGRAV * m_accretor * 1.7 * min_r).sqrt())
    };
    Ok(AccretedMaterialJ {
        accretion_mode,
        accreted_j,
        acc_am_div_kep_am: accreted_j / j_kep,
        min_r,
    })
}

fn eval_kolb_mdot_from_state(
    st: &State,
    drv: &Derived,
    m_donor: f64,
    m_accretor: f64,
    r_donor: f64,
    rl_donor: f64,
) -> Result<f64, BinaryDriverError> {
    let ds =
        donor_surface_state(st, drv, m_donor, m_accretor, r_donor, rl_donor)?;
    let nz = st.n_zones();
    let mut r_prof = Vec::with_capacity(nz);
    let mut p_prof = Vec::with_capacity(nz);
    let mut t_prof = Vec::with_capacity(nz);
    let mut mu_prof = Vec::with_capacity(nz);
    let mut g1_prof = Vec::with_capacity(nz);
    for k in 0..nz {
        let rk = exp(st.ln_r[k]);
        let rho = exp(st.ln_rho[k]);
        let tk = exp(st.ln_t[k]);
        let pk = exp(drv.eos.ln_p.val[k]);
        let t2 = tk * tk;
        let p_gas = (pk - (CRAD / 3.0) * t2 * t2).max(1.0e-99);
        let mu = (rho * KERG * tk) / (AMU * p_gas);
        r_prof.push(rk);
        p_prof.push(pk);
        t_prof.push(tk);
        mu_prof.push(mu);
        g1_prof.push(drv.eos.gamma1.val[k]);
    }
    Ok(eval_kolb_mdot(
        &ds, &r_prof, &p_prof, &t_prof, &mu_prof, &g1_prof,
    )?)
}

/// Combines donor RLOF mass-transfer rate and donor stellar wind rate
/// (`g s^-1`) so setting a non-zero (even tiny) RLOF rate never overwrites
/// the star's own wind.
#[must_use]
pub fn combine_donor_mass_rate(mdot_rlof: f64, mdot_wind: f64) -> f64 {
    mdot_rlof + mdot_wind
}

/// Computes point-mass accretion, system mass-loss rates, and optional
/// wind-fed diagnostics. When `controls.do_wind_mass_transfer_1` is `false`,
/// wind transfer is zero (`wind_frac = 0`, `wind_edd = None`), while any
/// donor wind still leaves the system directly as `mdot_sys_wind_donor`
/// (`binary_mdot.f90:539-550`, `binary_evolve.f90:305-306`).
#[must_use]
pub fn wind_fed_transfer_rates(
    controls: &BinaryControls,
    mdot_try: f64,
    donor_wind_mdot: f64,
    wind_frac: f64,
    mdot_edd: f64,
    eta: f64,
) -> (f64, MassLossRates, Option<WindEddingtonDiag>) {
    let alpha = controls.mass_transfer_alpha;
    let beta = controls.mass_transfer_beta;
    let delta = controls.mass_transfer_delta;
    let gamma = controls.mass_transfer_gamma;
    let eps = 1.0 - alpha - beta - delta;

    let donor_wind = donor_wind_mdot.min(0.0);
    if !controls.do_wind_mass_transfer_1 {
        let (comp_mdot_a, excess_a, _l_acc) = cap_accretion_rate_with_radiation(
            mdot_try,
            eps,
            0.0,
            controls.limit_retention_by_mdot_edd,
            controls.use_radiation_corrected_transfer_rate,
            mdot_edd,
            eta,
        );
        let rates = if mdot_try >= 0.0 {
            MassLossRates {
                mdot_sys_tr_donor: 0.0,
                mdot_sys_wind_donor: donor_wind,
                mdot_sys_tr_accretor: 0.0,
                mdot_sys_wind_accretor: 0.0,
                mdot_sys_cct: 0.0,
                gamma_mt: gamma,
            }
        } else {
            MassLossRates {
                mdot_sys_tr_donor: mdot_try * alpha,
                mdot_sys_wind_donor: donor_wind,
                mdot_sys_tr_accretor: excess_a + mdot_try * beta,
                mdot_sys_wind_accretor: 0.0,
                mdot_sys_cct: mdot_try * delta,
                gamma_mt: gamma,
            }
        };
        return (comp_mdot_a, rates, None);
    }

    let mdot_wind_transfer = donor_wind * wind_frac;
    let mdot_sys_wind_donor = donor_wind * (1.0 - wind_frac);
    let (comp_mdot_a, excess_a, l_acc) = cap_accretion_rate_with_radiation(
        mdot_try,
        eps,
        mdot_wind_transfer,
        controls.limit_retention_by_mdot_edd,
        controls.use_radiation_corrected_transfer_rate,
        mdot_edd,
        eta,
    );
    let (tr_d, tr_b, tr_cct) = if mdot_try < 0.0 {
        (mdot_try * alpha, mdot_try * beta, mdot_try * delta)
    } else {
        (0.0, 0.0, 0.0)
    };
    let rates = MassLossRates {
        mdot_sys_tr_donor: tr_d,
        mdot_sys_wind_donor,
        mdot_sys_tr_accretor: excess_a + tr_b,
        mdot_sys_wind_accretor: 0.0,
        mdot_sys_cct: tr_cct,
        gamma_mt: gamma,
    };
    let diag = WindEddingtonDiag {
        component_mdot_accretor: comp_mdot_a,
        mdot_edd,
        mdot_edd_eta: eta,
        mdot_system_transfer_accretor: rates.mdot_sys_tr_accretor,
        mdot_wind_transfer,
        mdot_system_wind_donor: mdot_sys_wind_donor,
        wind_xfer_fraction: wind_frac,
        donor_wind_mdot: donor_wind,
        accretion_luminosity: l_acc,
    };
    (comp_mdot_a, rates, Some(diag))
}

#[cfg(test)]
mod wind_fed_tests {
    use super::{
        combine_donor_mass_rate, wind_fed_transfer_rates, BinaryControls,
    };
    use spyres_const::CLIGHT;

    fn wind_controls() -> BinaryControls {
        BinaryControls {
            do_wind_mass_transfer_1: true,
            limit_retention_by_mdot_edd: true,
            use_radiation_corrected_transfer_rate: true,
            ..BinaryControls::default()
        }
    }

    #[test]
    fn wind_fed_sub_eddington_balances_mass_and_radiation() {
        let ctl = wind_controls();
        let donor_wind = -1.0e18;
        let wind_frac = 0.25;
        let mdot_edd = 1.0e19;
        let eta = 0.1;
        let (acc, rates, diag) = wind_fed_transfer_rates(
            &ctl, 0.0, donor_wind, wind_frac, mdot_edd, eta,
        );
        let d = diag.expect("wind_edd diagnostics present");
        let expected_sys = -d.accretion_luminosity / (CLIGHT * CLIGHT);
        assert!((d.mdot_wind_transfer - (-2.5e17)).abs() < 1.0e2);
        assert!((rates.mdot_sys_wind_donor - (-7.5e17)).abs() < 1.0e2);
        assert!((acc - 2.25e17).abs() < 1.0e2);
        assert!(
            (d.mdot_system_transfer_accretor - expected_sys).abs()
                / expected_sys.abs()
                < 1.0e-15
        );
        assert!(
            (acc - rates.mdot_sys_tr_accretor - rates.mdot_sys_wind_donor
                + donor_wind)
                .abs()
                < 1.0e2
        );
    }

    #[test]
    fn wind_fed_super_eddington_caps_at_edd_and_tracks_excess() {
        let ctl = wind_controls();
        let donor_wind = -2.0e19;
        let wind_frac = 0.5;
        let mdot_edd = 3.0e18;
        let eta = 0.2;
        let (acc, rates, diag) = wind_fed_transfer_rates(
            &ctl, 0.0, donor_wind, wind_frac, mdot_edd, eta,
        );
        let d = diag.expect("wind_edd diagnostics present");
        let cap = mdot_edd * (1.0 - eta);
        assert!(acc <= cap * (1.0 + 1.0e-10));
        assert!((acc - cap).abs() < 1.0e3);
        let expected_sys = d.mdot_wind_transfer + mdot_edd
            - d.accretion_luminosity / (CLIGHT * CLIGHT);
        assert!(
            (d.mdot_system_transfer_accretor - expected_sys).abs()
                / expected_sys.abs()
                < 1.0e-15
        );
        assert!(
            (acc - rates.mdot_sys_tr_accretor - rates.mdot_sys_wind_donor
                + donor_wind)
                .abs()
                < 1.0e4
        );
    }

    #[test]
    fn combine_donor_mass_rate_preserves_wind_with_tiny_rlof() {
        let mdot_wind = -3.4e19; // ~5.4e-7 Msun/yr Dutch wind
        let tiny_rlof = -1.0e-86; // ~-1e-112 Msun/yr
        let combined = combine_donor_mass_rate(tiny_rlof, mdot_wind);
        assert_eq!(combined, mdot_wind);

        let rlof = -5.0e18;
        assert_eq!(combine_donor_mass_rate(rlof, mdot_wind), rlof + mdot_wind);
        assert_eq!(combine_donor_mass_rate(rlof, 0.0), rlof);
        assert_eq!(combine_donor_mass_rate(0.0, 0.0), 0.0);

        // Verify non-zero wind reaches wind_fed_transfer_rates alongside tiny RLOF.
        let ctl = wind_controls();
        let (acc, rates, diag) = wind_fed_transfer_rates(
            &ctl, tiny_rlof, mdot_wind, 0.25, 1.0e20, 0.1,
        );
        let d = diag.expect("wind_edd diagnostics present");
        assert!(d.mdot_wind_transfer < 0.0);
        assert!(rates.mdot_sys_wind_donor < 0.0);
        assert!(acc > 0.0);
    }

    #[test]
    fn wind_on_without_transfer_loses_mass_and_drives_jdot_ml() {
        use crate::jdot::eval_jdot_ml;
        use crate::orbit::BinaryOrbit;
        use spyres_const::{MSUN, RSUN};
        const DAY_S: f64 = 86_400.0;

        let ctl = BinaryControls {
            do_wind_mass_transfer_1: false,
            do_jdot_ml: true,
            ..BinaryControls::default()
        };
        let donor_wind = -2.0e19;
        let dt = 1.0e11;
        let m1_start = 15.0 * MSUN;
        let m2_start = 10.0 * MSUN;
        let (acc, rates, diag) = wind_fed_transfer_rates(
            &ctl,
            0.0,
            donor_wind,
            0.0,
            f64::INFINITY,
            0.0,
        );
        assert!(diag.is_none());
        assert_eq!(acc, 0.0);
        assert_eq!(rates.mdot_sys_wind_donor, donor_wind);

        // Exact mass budget: donor + companion + lost == start.
        let m1_end = m1_start + donor_wind * dt;
        let m2_end = m2_start + acc * dt;
        let lost = -(rates.mdot_sys_wind_donor
            + rates.mdot_sys_tr_donor
            + rates.mdot_sys_tr_accretor
            + rates.mdot_sys_wind_accretor
            + rates.mdot_sys_cct)
            * dt;
        let m_start = m1_start + m2_start;
        assert!((m1_end + m2_end + lost - m_start).abs() / m_start < 1.0e-15);

        // Lost donor wind carries away orbital angular momentum (jdot_ml < 0).
        let orbit = BinaryOrbit {
            m_donor: m1_start,
            m_accretor: m2_start,
            separation: 30.0 * RSUN,
            eccentricity: 0.0,
        };
        let jdot_ml =
            eval_jdot_ml(orbit, 3.0 * DAY_S, &rates).expect("eval_jdot_ml ok");
        assert!(jdot_ml < 0.0, "expected jdot_ml < 0, got {jdot_ml}");
        assert!(jdot_ml.abs() > 0.0);
    }
}

#[cfg(test)]
mod ignore_rlof_tests {
    use super::{
        advance_detached_orbit_step, BinaryControls, BinaryState,
        DetachedOrbitInputs, DetachedOrbitStep,
    };
    use crate::orbit::{
        eval_j_orb, eval_rl_relative_gap, eval_rlobe, BinaryOrbit,
    };
    use spyres_const::{MSUN, RSUN, SECYER};

    fn overflowing_state_and_inputs() -> (BinaryState, DetachedOrbitInputs) {
        let m = [20.0 * MSUN, 10.0 * MSUN];
        let sep = 15.0 * RSUN;
        let r = [10.0 * RSUN, 0.0]; // overflows Roche lobe
        let rl = [eval_rlobe(m[0], m[1], sep).expect("rl1"), 1.0];
        let gap = [eval_rl_relative_gap(r[0], rl[0], 0.0).expect("gap1"), -1.0];
        assert!(gap[0] > 0.0, "test setup must overflow");
        let j = eval_j_orb(BinaryOrbit {
            m_donor: m[0],
            m_accretor: m[1],
            separation: sep,
            eccentricity: 0.0,
        })
        .expect("j_orb");
        let prev = BinaryState {
            m,
            r,
            rl,
            rl_relative_gap: gap,
            separation: sep,
            period: 2.0 * 86_400.0,
            angular_momentum_j: j,
            eccentricity: 0.0,
            age: 0.0,
            model_number: 1,
            max_timestep_sec: -1.0,
            jdot_gr: 0.0,
            jdot_mb: 0.0,
            jdot_ml: 0.0,
            jdot_ls: 0.0,
            jdot_missing_wind: 0.0,
            jdot: 0.0,
            using_jdot_mb: [false, false],
            qconv_core: [0.3, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [14.0, 10.0],
            mtransfer_rate: 0.0,
            change_factor: 1.0,
            dt_reason: None,
        };
        let inputs = DetachedOrbitInputs {
            m_new: m,
            r_new: r,
            qconv_core: [0.3, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [14.0, 10.0],
            dt: 1.0e2 * SECYER,
        };
        (prev, inputs)
    }

    #[test]
    fn ignore_rlof_flag_suppresses_overflow_termination_and_false_terminates() {
        let (prev, inputs) = overflowing_state_and_inputs();
        let ctrl_ignore = BinaryControls {
            do_rlof: true,
            ignore_rlof_flag: true,
            terminate_if_l2_overflow: true,
            is_point_mass_companion: true,
            ..BinaryControls::default()
        };
        let DetachedOrbitStep::Advanced(adv_ign) =
            advance_detached_orbit_step(&prev, &inputs, &ctrl_ignore)
                .expect("ignore step")
        else {
            panic!("expected Advanced");
        };
        assert_eq!(adv_ign.terminate, None);
        assert_eq!(adv_ign.next.mtransfer_rate, 0.0);

        let ctrl_active = BinaryControls {
            do_rlof: false,
            ignore_rlof_flag: false,
            do_j_accretion: false,
            terminate_if_l2_overflow: true,
            is_point_mass_companion: true,
            ..BinaryControls::default()
        };
        let DetachedOrbitStep::Advanced(adv_act) =
            advance_detached_orbit_step(&prev, &inputs, &ctrl_active)
                .expect("active step")
        else {
            panic!("expected Advanced");
        };
        assert!(
            adv_act
                .terminate
                .as_deref()
                .is_some_and(|s| s.contains("filled Roche lobe")),
            "got {:?}",
            adv_act.terminate
        );
    }
}

#[cfg(test)]
mod do_j_accretion_tests {
    use spyres_const::{LSUN, MSUN, RSUN, STANDARD_CGRAV};
    use spyres_next_engine::products::MixingType;
    use spyres_next_engine::state::State;

    use super::{
        conv_env_info_scan, eval_accreted_material_j, total_spin_j,
        BinaryControls,
    };

    #[test]
    fn default_do_j_accretion_is_false() {
        assert!(!BinaryControls::default().do_j_accretion);
    }

    #[test]
    fn disk_and_direct_impact_match_de_mink_2013() {
        let m_d = 10.0 * MSUN;
        let m_a = 10.0 * MSUN;
        let sep = 100.0 * RSUN;
        let min_r_expected = 0.0425 * sep * 2.0_f64.powf(0.25);

        // Disk mode: r_a < min_r -> Keplerian at r_a.
        let r_disk = 0.5 * min_r_expected;
        let disk = eval_accreted_material_j(m_d, m_a, r_disk, sep).unwrap();
        assert_eq!(disk.accretion_mode, 2);
        let j_kep = (STANDARD_CGRAV * m_a * r_disk).sqrt();
        assert!((disk.accreted_j - j_kep).abs() / j_kep < 1e-14);
        assert!((disk.acc_am_div_kep_am - 1.0).abs() < 1e-14);
        assert!((disk.min_r - min_r_expected).abs() / min_r_expected < 1e-14);

        // Direct-impact mode: r_a >= min_r -> sqrt(G M_a 1.7 min_r).
        let r_imp = 2.0 * min_r_expected;
        let imp = eval_accreted_material_j(m_d, m_a, r_imp, sep).unwrap();
        assert_eq!(imp.accretion_mode, 1);
        let j_imp = (STANDARD_CGRAV * m_a * 1.7 * min_r_expected).sqrt();
        assert!((imp.accreted_j - j_imp).abs() / j_imp < 1e-14);
        let ratio_exp = (1.7 * min_r_expected / r_imp).sqrt();
        assert!((imp.acc_am_div_kep_am - ratio_exp).abs() / ratio_exp < 1e-14);
    }

    #[test]
    fn qratio_clamps_and_invalid_inputs_error() {
        let sep = 100.0 * RSUN;
        let lo_raw =
            eval_accreted_material_j(1000.0 * MSUN, 1.0 * MSUN, RSUN, sep)
                .unwrap();
        let lo_edge =
            eval_accreted_material_j(1.0 * MSUN, 0.0667 * MSUN, RSUN, sep)
                .unwrap();
        assert!((lo_raw.min_r - lo_edge.min_r).abs() / lo_edge.min_r < 1e-14);

        let hi_raw =
            eval_accreted_material_j(1.0 * MSUN, 1000.0 * MSUN, RSUN, sep)
                .unwrap();
        let hi_edge =
            eval_accreted_material_j(1.0 * MSUN, 15.0 * MSUN, RSUN, sep)
                .unwrap();
        assert!((hi_raw.min_r - hi_edge.min_r).abs() / hi_edge.min_r < 1e-14);

        assert!(eval_accreted_material_j(0.0, MSUN, RSUN, sep).is_err());
        assert!(eval_accreted_material_j(MSUN, -MSUN, RSUN, sep).is_err());
        assert!(eval_accreted_material_j(MSUN, MSUN, f64::NAN, sep).is_err());
        assert!(eval_accreted_material_j(MSUN, MSUN, RSUN, 0.0).is_err());
    }

    #[test]
    fn spin_orbit_transfer_conserves_j_orb_plus_spin() {
        use super::{
            advance_orbit_step_with_rates, BinaryState, DetachedOrbitInputs,
            DetachedOrbitStep, SpinOrbitComponent, SpinOrbitState,
        };
        let m = [1.0 * MSUN, 0.8 * MSUN];
        let r = [RSUN, 0.0];
        let state =
            BinaryState::from_period(m, r, 86_400.0, 0.0).expect("orbit");
        let mut ctrl = BinaryControls::default();
        ctrl.do_jdot_gr = false;
        ctrl.do_jdot_mb = false;
        ctrl.do_jdot_ml = false;
        ctrl.do_jdot_ls = true;
        ctrl.is_point_mass_companion = true;
        let dt = 1.0e10;
        let s_old = 1.0e50;
        let s_new = 1.2e50;
        let spin_orbit = SpinOrbitState {
            doing_first_model_of_run: false,
            point_mass_i: 2,
            model_twins_flag: false,
            donor: SpinOrbitComponent {
                s_old,
                s_new,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            accretor: SpinOrbitComponent {
                s_old: 0.0,
                s_new: 0.0,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            dt,
        };
        let inp = DetachedOrbitInputs {
            m_new: m,
            r_new: r,
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [1.0, 0.8],
            dt,
        };
        let DetachedOrbitStep::Advanced(adv) = advance_orbit_step_with_rates(
            &state,
            &inp,
            &ctrl,
            0.0,
            None,
            Some(spin_orbit),
            false,
        )
        .expect("advance") else {
            panic!("expected Advanced");
        };
        let j_tot_0 = state.angular_momentum_j + s_old;
        let j_tot_1 = adv.next.angular_momentum_j + s_new;
        let rel = (j_tot_1 - j_tot_0).abs() / j_tot_0;
        assert!(rel < 1.0e-12, "J_orb + S_1 drift rel={rel:e}");
    }

    #[test]
    fn do_jdot_missing_wind_matches_kernel_and_respects_default_off() {
        use super::{
            advance_orbit_step_with_missing_wind, BinaryState,
            DetachedOrbitInputs, DetachedOrbitStep, MissingWindParams,
        };
        let m = [70.0 * MSUN, 65.0 * MSUN];
        let r = [10.0 * RSUN, 9.5 * RSUN];
        let state =
            BinaryState::from_period(m, r, 1.2 * 86_400.0, 0.0).expect("orbit");
        let inp = DetachedOrbitInputs {
            m_new: m,
            r_new: r,
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [70.0, 65.0],
            dt: 1.0e6,
        };
        let mw = MissingWindParams {
            is_point_mass: false,
            mstar_dot_accretor: -1.0e20,
            mtransfer_rate: -2.0e20,
            fixed_xfer_fraction: 0.5,
            mdot_system_wind_accretor: -3.0e19,
            j_surf_accretor: 4.0e18,
        };
        let mut ctrl = BinaryControls::default();
        assert!(!ctrl.do_jdot_missing_wind);
        ctrl.do_jdot_gr = false;
        ctrl.do_jdot_mb = false;
        ctrl.do_jdot_ml = false;
        ctrl.do_jdot_ls = false;
        ctrl.is_point_mass_companion = false;

        let DetachedOrbitStep::Advanced(off) =
            advance_orbit_step_with_missing_wind(
                &state,
                &inp,
                &ctrl,
                0.0,
                None,
                None,
                Some(mw),
                false,
            )
            .expect("off")
        else {
            panic!("expected Advanced");
        };
        assert_eq!(off.next.jdot_missing_wind, 0.0);
        assert_eq!(off.next.jdot, 0.0);

        ctrl.do_jdot_missing_wind = true;
        let DetachedOrbitStep::Advanced(on) =
            advance_orbit_step_with_missing_wind(
                &state,
                &inp,
                &ctrl,
                0.0,
                None,
                None,
                Some(mw),
                false,
            )
            .expect("on")
        else {
            panic!("expected Advanced");
        };
        let want: f64 = (-2.0e20 * 0.5) * 4.0e18;
        assert_eq!(on.next.jdot_missing_wind.to_bits(), want.to_bits());
        assert_eq!(on.next.jdot.to_bits(), want.to_bits());

        let mut mw_wind = mw;
        mw_wind.mstar_dot_accretor = 0.0;
        let DetachedOrbitStep::Advanced(wind) =
            advance_orbit_step_with_missing_wind(
                &state,
                &inp,
                &ctrl,
                0.0,
                None,
                None,
                Some(mw_wind),
                false,
            )
            .expect("wind")
        else {
            panic!("expected Advanced");
        };
        let want_wind: f64 = -3.0e19 * 4.0e18;
        assert_eq!(wind.next.jdot_missing_wind.to_bits(), want_wind.to_bits());

        ctrl.is_point_mass_companion = true;
        let DetachedOrbitStep::Advanced(pm) =
            advance_orbit_step_with_missing_wind(
                &state,
                &inp,
                &ctrl,
                0.0,
                None,
                None,
                Some(mw),
                false,
            )
            .expect("pm")
        else {
            panic!("expected Advanced");
        };
        assert_eq!(pm.next.jdot_missing_wind, 0.0);
    }

    fn make_env_state(rho: &[f64], r: &[f64], dm: &[f64]) -> State {
        State {
            dm: dm.to_vec(),
            ln_rho: rho.iter().map(|v| v.ln()).collect(),
            ln_t: vec![10.0; dm.len()],
            ln_r: r.iter().map(|v| v.ln()).collect(),
            lum: vec![LSUN; dm.len()],
            u: None,
            vel: None,
            j_rot: None,
            x: spyres_next_engine::state::SpeciesMajor::zeros(1, dm.len()),
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: spyres_next_engine::state::InnerBoundary::default(),
            fields: Vec::new(),
        }
    }

    #[test]
    fn conv_env_scan_normal_envelope() {
        let rho = [1.0e-7, 1.0e-4, 2.0e-2, 5.0e-1];
        let r = [10.0 * RSUN, 9.0 * RSUN, 7.0 * RSUN, 4.0 * RSUN];
        let dm = [0.1 * MSUN, 0.2 * MSUN, 0.3 * MSUN, 0.4 * MSUN];
        let st = make_env_state(&rho, &r, &dm);
        let mix = [
            MixingType::Convection,
            MixingType::Convection,
            MixingType::None,
            MixingType::None,
        ];
        let info = conv_env_info_scan(&st, &mix).expect("scan");
        assert!((info.m_env_msun - 0.3).abs() < 1.0e-12);
        assert!((info.r_env_rsun - 3.0).abs() < 1.0e-12);
    }

    #[test]
    fn conv_env_scan_skips_thin_quiet_layer_above_rho_limit() {
        let rho = [1.0e-7, 5.0e-3, 1.0e-2, 2.0e-2, 5.0e-1];
        let r = [10.0 * RSUN, 9.5 * RSUN, 8.5 * RSUN, 6.0 * RSUN, 3.0 * RSUN];
        let dm = [0.05 * MSUN, 0.05 * MSUN, 0.2 * MSUN, 0.3 * MSUN, 0.4 * MSUN];
        let st = make_env_state(&rho, &r, &dm);
        // Cell 1 is non-convective but `rho = 5e-3 <= 1e5 * 1e-7 = 1e-2`, so
        // it must be passed over; cell 3 is the first with `rho > 1e-2`.
        let mix = [
            MixingType::Convection,
            MixingType::None,
            MixingType::Convection,
            MixingType::None,
            MixingType::None,
        ];
        let info = conv_env_info_scan(&st, &mix).expect("scan");
        assert!((info.m_env_msun - 0.3).abs() < 1.0e-12);
        assert!((info.r_env_rsun - 4.0).abs() < 1.0e-12);
    }

    #[test]
    fn conv_env_scan_fully_convective_returns_whole_star() {
        let rho = [1.0e-7, 1.0e-3, 1.0e-1];
        let r = [10.0 * RSUN, 8.0 * RSUN, 4.0 * RSUN];
        let dm = [0.2 * MSUN, 0.3 * MSUN, 0.5 * MSUN];
        let st = make_env_state(&rho, &r, &dm);
        let mix = [MixingType::Convection; 3];
        let info = conv_env_info_scan(&st, &mix).expect("scan");
        assert!((info.m_env_msun - 1.0).abs() < 1.0e-12);
        assert!((info.r_env_rsun - 10.0).abs() < 1.0e-12);
    }

    #[test]
    fn total_spin_j_errors_on_length_mismatch_and_none_when_off() {
        let mut st = make_env_state(&[1.0, 2.0], &[2.0, 1.0], &[1.0, 1.0]);
        assert_eq!(total_spin_j(&st).expect("off"), None);
        st.j_rot = Some(vec![1.0]);
        assert!(total_spin_j(&st).is_err());
    }

    #[test]
    fn two_star_jdot_ls_tide_only_conserves_total_j() {
        use super::{
            advance_orbit_step_with_rates, BinaryState, DetachedOrbitInputs,
            DetachedOrbitStep, SpinOrbitComponent, SpinOrbitState,
        };
        let m = [70.0 * MSUN, 65.0 * MSUN];
        let r = [12.0 * RSUN, 11.0 * RSUN];
        let mut state =
            BinaryState::from_period(m, r, 1.2 * 86_400.0, 0.0).expect("orbit");
        state.model_number = 1;
        let mut ctrl = BinaryControls::default();
        ctrl.do_jdot_gr = false;
        ctrl.do_jdot_mb = false;
        ctrl.do_jdot_ml = false;
        ctrl.do_jdot_missing_wind = false;
        ctrl.do_jdot_ls = true;
        let dt = 1.0e11;
        let mut s = [3.0e52, 2.5e52];
        let j_tot_0 = state.angular_momentum_j + s[0] + s[1];
        let ds = [1.5e51, 1.1e51];
        for _ in 0..5 {
            let s_new = [s[0] + ds[0], s[1] + ds[1]];
            let ls = SpinOrbitState {
                doing_first_model_of_run: false,
                point_mass_i: 0,
                model_twins_flag: false,
                donor: SpinOrbitComponent {
                    s_old: s[0],
                    s_new: s_new[0],
                    mstar_dot: 0.0,
                    am_removed: 0.0,
                    mdot_system_wind: 0.0,
                },
                accretor: SpinOrbitComponent {
                    s_old: s[1],
                    s_new: s_new[1],
                    mstar_dot: 0.0,
                    am_removed: 0.0,
                    mdot_system_wind: 0.0,
                },
                dt,
            };
            let inp = DetachedOrbitInputs {
                m_new: m,
                r_new: r,
                qconv_core: [0.0, 0.0],
                qconv_env: [0.0, 0.0],
                env_mass_msun: [70.0, 65.0],
                dt,
            };
            let DetachedOrbitStep::Advanced(adv) =
                advance_orbit_step_with_rates(
                    &state,
                    &inp,
                    &ctrl,
                    0.0,
                    None,
                    Some(ls),
                    false,
                )
                .expect("advance")
            else {
                panic!("expected Advanced");
            };
            assert!(adv.next.jdot_ls < 0.0);
            assert!(adv.next.period < state.period);
            s = s_new;
            state = adv.next;
        }
        let j_tot_1 = state.angular_momentum_j + s[0] + s[1];
        let rel = (j_tot_1 - j_tot_0).abs() / j_tot_0;
        assert!(rel <= 1.0e-10, "tide-only drift rel={rel:e}");
    }

    #[test]
    fn two_star_jdot_ls_winds_and_rlof_conserves_total_j() {
        use super::{
            advance_orbit_step_with_rates, spin_orbit_wind_am_loss,
            BinaryState, DetachedOrbitInputs, DetachedOrbitStep,
            SpinOrbitComponent, SpinOrbitState,
        };
        let m = [70.0 * MSUN, 65.0 * MSUN];
        let r = [15.0 * RSUN, 12.0 * RSUN];
        let mut state =
            BinaryState::from_period(m, r, 1.2 * 86_400.0, 0.0).expect("orbit");
        state.model_number = 1;
        let mut ctrl = BinaryControls::default();
        ctrl.do_jdot_gr = false;
        ctrl.do_jdot_mb = false;
        ctrl.do_jdot_ml = false;
        ctrl.do_jdot_missing_wind = false;
        ctrl.do_jdot_ls = true;
        let dt = 1.0e11;
        let wind_d = -2.0e20;
        let mdot_d = -5.0e20;
        let mdot_a = -1.5e20;
        let am_d = 4.0e50;
        let am_a = 1.8e50;
        let s0 = [3.0e52, 2.5e52];
        let s1 = [s0[0] - am_d + 8.0e50, s0[1] - am_a + 3.0e50];
        let ls = SpinOrbitState {
            doing_first_model_of_run: false,
            point_mass_i: 0,
            model_twins_flag: false,
            donor: SpinOrbitComponent {
                s_old: s0[0],
                s_new: s1[0],
                mstar_dot: mdot_d,
                am_removed: am_d,
                mdot_system_wind: wind_d,
            },
            accretor: SpinOrbitComponent {
                s_old: s0[1],
                s_new: s1[1],
                mstar_dot: mdot_a,
                am_removed: am_a,
                mdot_system_wind: mdot_a,
            },
            dt,
        };
        let wind_loss = spin_orbit_wind_am_loss(&ls);
        let expected_loss = am_d * (wind_d / mdot_d).abs() + am_a;
        assert!((wind_loss - expected_loss).abs() <= 1.0e-12 * expected_loss);
        let inp = DetachedOrbitInputs {
            m_new: m,
            r_new: r,
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [70.0, 65.0],
            dt,
        };
        let DetachedOrbitStep::Advanced(adv) = advance_orbit_step_with_rates(
            &state,
            &inp,
            &ctrl,
            0.0,
            None,
            Some(ls),
            false,
        )
        .expect("advance") else {
            panic!("expected Advanced");
        };
        let j_tot_0 = state.angular_momentum_j + s0[0] + s0[1];
        let j_tot_1 = adv.next.angular_momentum_j + s1[0] + s1[1] + wind_loss;
        let rel = (j_tot_1 - j_tot_0).abs() / j_tot_0;
        assert!(rel <= 1.0e-10, "winds+RLOF drift rel={rel:e}");
    }

    #[test]
    fn jdot_ls_is_not_scaled_by_jdot_multiplier() {
        use super::{
            advance_orbit_step_with_rates, BinaryState, DetachedOrbitInputs,
            DetachedOrbitStep, SpinOrbitComponent, SpinOrbitState,
        };
        let m = [10.0 * MSUN, 8.0 * MSUN];
        let r = [5.0 * RSUN, 4.0 * RSUN];
        let mut state =
            BinaryState::from_period(m, r, 2.0 * 86_400.0, 0.0).expect("orbit");
        state.model_number = 1;
        let mut ctrl = BinaryControls::default();
        ctrl.do_jdot_gr = false;
        ctrl.do_jdot_mb = false;
        ctrl.do_jdot_ml = false;
        ctrl.do_jdot_missing_wind = false;
        ctrl.do_jdot_ls = true;
        ctrl.jdot_multiplier = 3.5;
        let dt = 1.0e10;
        let ls = SpinOrbitState {
            doing_first_model_of_run: false,
            point_mass_i: 0,
            model_twins_flag: false,
            donor: SpinOrbitComponent {
                s_old: 1.0e52,
                s_new: 1.2e52,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            accretor: SpinOrbitComponent {
                s_old: 1.0e52,
                s_new: 1.1e52,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            dt,
        };
        let inp = DetachedOrbitInputs {
            m_new: m,
            r_new: r,
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [10.0, 8.0],
            dt,
        };
        let DetachedOrbitStep::Advanced(adv) = advance_orbit_step_with_rates(
            &state,
            &inp,
            &ctrl,
            0.0,
            None,
            Some(ls),
            false,
        )
        .expect("advance") else {
            panic!("expected Advanced");
        };
        let dj = adv.next.angular_momentum_j - state.angular_momentum_j;
        let expected_dj = -3.0e51;
        let rel = (dj - expected_dj).abs() / expected_dj.abs();
        assert!(
            rel <= 1.0e-12,
            "jdot_multiplier scaled jdot_ls: rel={rel:e}"
        );
    }

    #[test]
    fn jdot_ls_is_zero_on_first_model_of_run() {
        use super::{
            advance_orbit_step_with_rates, BinaryState, DetachedOrbitInputs,
            DetachedOrbitStep, SpinOrbitComponent, SpinOrbitState,
        };
        let m = [10.0 * MSUN, 8.0 * MSUN];
        let r = [5.0 * RSUN, 4.0 * RSUN];
        let state =
            BinaryState::from_period(m, r, 2.0 * 86_400.0, 0.0).expect("orbit");
        assert_eq!(state.model_number, 0);
        let mut ctrl = BinaryControls::default();
        ctrl.do_jdot_gr = false;
        ctrl.do_jdot_mb = false;
        ctrl.do_jdot_ml = false;
        ctrl.do_jdot_missing_wind = false;
        ctrl.do_jdot_ls = true;
        let ls = SpinOrbitState {
            doing_first_model_of_run: true,
            point_mass_i: 0,
            model_twins_flag: false,
            donor: SpinOrbitComponent {
                s_old: 1.0e52,
                s_new: 1.5e52,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            accretor: SpinOrbitComponent {
                s_old: 1.0e52,
                s_new: 1.4e52,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            dt: 1.0e10,
        };
        let inp = DetachedOrbitInputs {
            m_new: m,
            r_new: r,
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [10.0, 8.0],
            dt: 1.0e10,
        };
        let DetachedOrbitStep::Advanced(adv) = advance_orbit_step_with_rates(
            &state,
            &inp,
            &ctrl,
            0.0,
            None,
            Some(ls),
            false,
        )
        .expect("advance") else {
            panic!("expected Advanced");
        };
        assert_eq!(adv.next.jdot_ls, 0.0);
        assert_eq!(adv.next.angular_momentum_j, state.angular_momentum_j);
    }

    #[test]
    fn set_donor_star_covers_all_three_branches_and_keep_donor_fixed() {
        use super::{
            set_donor_star_with, ImplicitRitterSolver, MdotScheme, SECYER,
        };
        // 1. keep_donor_fixed = true blocks roche_lobe AND positive-rate flip.
        let mut c = BinaryControls {
            keep_donor_fixed: true,
            mdot_limit_donor_switch: 1.0e-10,
            ..BinaryControls::default()
        };
        c.rlof.mdot_scheme = MdotScheme::RocheLobe;
        let mut mtr = 1.0e-6 * MSUN / SECYER;
        assert!(!set_donor_star_with(&mut c, None, &mut mtr, [-0.05, -0.01]));
        assert_eq!(c.donor_index, 0);
        assert!(mtr > 0.0);

        // 2. roche_lobe branch switches when keep_donor_fixed = false.
        c.keep_donor_fixed = false;
        let mut mtr_rl = -1.0e-15 * MSUN / SECYER;
        assert!(set_donor_star_with(
            &mut c,
            None,
            &mut mtr_rl,
            [-0.05, -0.01]
        ));
        assert_eq!(c.donor_index, 1);

        // 3. contact bypasses keep_donor_fixed; positive rate flips donor, rate,
        //    bracket, and halves fixed_delta_mdot.
        let mut cc = BinaryControls {
            keep_donor_fixed: true,
            mdot_limit_donor_switch: 1.0e-20,
            ..BinaryControls::default()
        };
        cc.rlof.mdot_scheme = MdotScheme::Contact;
        cc.rlof.implicit_scheme_tolerance = 2.0e-4;
        let mut solver = ImplicitRitterSolver::new(cc.rlof.clone(), 1.2);
        let m0 = -1.0e-6 * MSUN / SECYER;
        let _ = solver.evaluate_contact_try(m0, 0.01, 0.03, 69.0, 65.0);
        let d0 = solver.fixed_delta_mdot;
        let mut mtr_pos = 2.0e-7 * MSUN / SECYER;
        assert!(set_donor_star_with(
            &mut cc,
            Some(&mut solver),
            &mut mtr_pos,
            [0.01, 0.03]
        ));
        assert_eq!(cc.donor_index, 1);
        assert_eq!(mtr_pos, -2.0e-7 * MSUN / SECYER);
        let (h_lo, h_hi, m_lo, m_hi) = solver.bracket();
        assert!(h_lo && !h_hi && m_lo == -m0 && m_hi == 0.0);
        assert!((solver.fixed_delta_mdot - 0.5 * d0).abs() <= 1.0e-30);

        // 4. contact detached branch requires both gaps < -tol and small_mdot.
        let mut cd = BinaryControls {
            keep_donor_fixed: true,
            mdot_limit_donor_switch: 1.0e-20,
            ..BinaryControls::default()
        };
        cd.rlof.mdot_scheme = MdotScheme::Contact;
        cd.rlof.implicit_scheme_tolerance = 2.0e-4;
        let mut mtr_zero = 0.0;
        assert!(!set_donor_star_with(
            &mut cd,
            None,
            &mut mtr_zero,
            [-0.05, -0.0001]
        ));
        assert!(set_donor_star_with(
            &mut cd,
            None,
            &mut mtr_zero,
            [-0.05, -0.01]
        ));
        assert_eq!(cd.donor_index, 1);

        // 5. Ritter non-contact path with default keep_donor_fixed stays fixed.
        let mut cr = BinaryControls::default();
        let mut mtr_r = 0.0;
        assert!(!set_donor_star_with(
            &mut cr,
            None,
            &mut mtr_r,
            [-0.05, -0.01]
        ));
        assert_eq!(cr.donor_index, 0);
    }

    #[test]
    fn rlof_accreted_rate_applies_one_minus_alpha_beta_delta() {
        let mdot = -1.0e-6 * super::MSUN / super::SECYER;
        let acc = super::rlof_accreted_rate(mdot, 0.0, 0.2, 0.1, 0.05).unwrap();
        let want = -mdot * 0.65;
        assert!((acc - want).abs() <= 1.0e-30 * want.abs());
        assert!(super::rlof_accreted_rate(mdot, 0.0, 0.6, 0.3, 0.2).is_err());
    }

    #[test]
    fn initial_overflow_and_two_star_edd_guards_fire_loudly() {
        // (a) Start with gap < 0 overflowing in step 1 (new gap >= 0) MUST stop.
        assert!(super::check_initial_overflow_termination(
            true,
            true,
            false,
            false,
            0,
            0,
            [0.01, -0.1]
        )
        .is_some());
        // (b) Start with gap > 0 shrinking in step 1 (new gap < 0) must NOT stop.
        assert!(super::check_initial_overflow_termination(
            true,
            true,
            false,
            false,
            0,
            0,
            [-0.01, -0.1]
        )
        .is_none());
        // model_twins_flag overrides ignore_rlof_flag (`binary_evolve.f90:465`).
        assert!(super::check_initial_overflow_termination(
            true,
            true,
            true,
            true,
            0,
            0,
            [0.01, -0.1]
        )
        .is_some());
        assert!(super::check_initial_overflow_termination(
            true,
            true,
            true,
            false,
            0,
            0,
            [0.01, -0.1]
        )
        .is_none());
        // Point-mass companion overflow ignored; after step 1 ignored.
        assert!(super::check_initial_overflow_termination(
            true,
            true,
            false,
            false,
            0,
            1,
            [-0.1, 0.01]
        )
        .is_none());
        assert!(super::check_initial_overflow_termination(
            false,
            true,
            false,
            false,
            0,
            0,
            [0.01, -0.1]
        )
        .is_none());
        let mut c = BinaryControls::default();
        c.limit_retention_by_mdot_edd = true;
        assert!(super::check_binary_step_controls(&c, 0).is_err());
        assert!(super::check_binary_step_controls(&c, 1).is_ok());
    }

    #[test]
    fn binary_driver_refuses_silently_ignored_point_mass_and_explicit_controls()
    {
        // Default and two-star controls pass.
        let base = BinaryControls::default();
        assert!(super::check_binary_step_controls(&base, 0).is_ok());
        assert!(super::check_binary_step_controls(&base, 1).is_ok());

        // do_wind_mass_transfer_1 is wired only in PointMassDriver.
        let mut c_wind = BinaryControls {
            do_wind_mass_transfer_1: true,
            ..BinaryControls::default()
        };
        let err = super::check_binary_step_controls(&c_wind, 0)
            .expect_err("BinaryDriver must refuse do_wind_mass_transfer_1");
        assert!(err.to_string().contains("do_wind_mass_transfer_1"), "{err}");
        assert!(super::check_binary_step_controls(&c_wind, 1).is_err());
        c_wind.do_wind_mass_transfer_1 = false;
        assert!(super::check_binary_step_controls(&c_wind, 0).is_ok());

        // Other point-mass-only controls must fail loudly on BinaryDriver.
        let c_rad = BinaryControls {
            use_radiation_corrected_transfer_rate: true,
            ..BinaryControls::default()
        };
        assert!(super::check_binary_step_controls(&c_rad, 0)
            .expect_err("radiation corrected")
            .to_string()
            .contains("use_radiation_corrected_transfer_rate"));

        let c_eta = BinaryControls {
            use_this_for_mdot_edd_eta: 0.1,
            ..BinaryControls::default()
        };
        assert!(super::check_binary_step_controls(&c_eta, 0)
            .expect_err("edd eta")
            .to_string()
            .contains("use_this_for_mdot_edd_eta"));

        let c_edd = BinaryControls {
            use_this_for_mdot_edd_msun_yr: 1.0e-8,
            ..BinaryControls::default()
        };
        assert!(super::check_binary_step_controls(&c_edd, 0)
            .expect_err("edd mdot")
            .to_string()
            .contains("use_this_for_mdot_edd"));

        let c_bh = BinaryControls {
            initial_bh_spin: 0.5,
            ..BinaryControls::default()
        };
        assert!(super::check_binary_step_controls(&c_bh, 0)
            .expect_err("bh spin")
            .to_string()
            .contains("initial_bh_spin"));

        // Explicit RLOF mode (max_tries_to_achieve == 0) is PointMassDriver-only.
        let mut c_exp = BinaryControls {
            do_rlof: true,
            ..BinaryControls::default()
        };
        c_exp.rlof.max_tries_to_achieve = 0;
        assert!(super::check_binary_step_controls(&c_exp, 0)
            .expect_err("explicit rlof")
            .to_string()
            .contains("max_tries_to_achieve"));
        c_exp.ignore_rlof_flag = true;
        assert!(super::check_binary_step_controls(&c_exp, 0).is_ok());

        // varcontrol_{case_a,case_b,ms,post_ms} equal to the stars' own 1e-3
        // target (as in double_bh) pass, while any differing positive value
        // fails loudly.
        let c_dbh = BinaryControls {
            varcontrol_case_a: 1.0e-3,
            varcontrol_case_b: 1.0e-3,
            varcontrol_ms: 1.0e-3,
            varcontrol_post_ms: 1.0e-3,
            ..BinaryControls::default()
        };
        assert!(super::check_binary_step_controls(&c_dbh, 0).is_ok());
        for (label, mutate) in [
            (
                "varcontrol_case_a",
                (|c: &mut BinaryControls| c.varcontrol_case_a = 4.0e-4)
                    as fn(&mut BinaryControls),
            ),
            (
                "varcontrol_case_b",
                (|c: &mut BinaryControls| c.varcontrol_case_b = 5.0e-4)
                    as fn(&mut BinaryControls),
            ),
            (
                "varcontrol_ms",
                (|c: &mut BinaryControls| c.varcontrol_ms = 4.0e-4)
                    as fn(&mut BinaryControls),
            ),
            (
                "varcontrol_post_ms",
                (|c: &mut BinaryControls| c.varcontrol_post_ms = 5.0e-4)
                    as fn(&mut BinaryControls),
            ),
        ] {
            let mut c = BinaryControls::default();
            mutate(&mut c);
            let msg = super::check_binary_step_controls(&c, 0)
                .expect_err(label)
                .to_string();
            assert!(msg.contains(label), "{msg}");
        }
        // Star-specific mismatch: star 1 target differs, star 2 matches ->
        // refused when both live, allowed once star 1 is a point mass.
        let c_mismatch = BinaryControls {
            varcontrol_ms: 1.0e-3,
            star_varcontrol_targets: [5.0e-4, 1.0e-3],
            ..BinaryControls::default()
        };
        assert!(super::check_binary_step_controls(&c_mismatch, 0).is_err());
        assert!(super::check_binary_step_controls(&c_mismatch, 1).is_ok());
    }

    #[test]
    fn point_mass_driver_refuses_unsupported_two_star_and_explicit_controls() {
        // wind_fed_bhhmxb-like and explicit-Ritter point-mass controls pass.
        let mut pm_wind = BinaryControls {
            do_wind_mass_transfer_1: true,
            limit_retention_by_mdot_edd: true,
            use_radiation_corrected_transfer_rate: true,
            initial_bh_spin: 2.0,
            do_rlof: true,
            ..BinaryControls::default()
        };
        assert!(super::check_point_mass_step_controls(&pm_wind).is_ok());
        pm_wind.rlof.max_tries_to_achieve = 0;
        pm_wind.rlof.mdot_scheme = crate::rlof::MdotScheme::Ritter;
        assert!(super::check_point_mass_step_controls(&pm_wind).is_ok());

        // use_tidal_deformation and do_initial_orbit_sync_2 must fail loudly.
        let c_td = BinaryControls {
            use_tidal_deformation: true,
            ..BinaryControls::default()
        };
        assert!(super::check_point_mass_step_controls(&c_td)
            .expect_err("tidal def")
            .to_string()
            .contains("use_tidal_deformation"));

        let c_sync2 = BinaryControls {
            do_initial_orbit_sync_2: true,
            ..BinaryControls::default()
        };
        assert!(super::check_point_mass_step_controls(&c_sync2)
            .expect_err("sync2")
            .to_string()
            .contains("do_initial_orbit_sync_2"));

        // Explicit non-Ritter scheme must fail loudly on PointMassDriver.
        for scheme in [
            crate::rlof::MdotScheme::Kolb,
            crate::rlof::MdotScheme::RocheLobe,
            crate::rlof::MdotScheme::Contact,
        ] {
            let mut c = BinaryControls {
                do_rlof: true,
                ..BinaryControls::default()
            };
            c.rlof.max_tries_to_achieve = 0;
            c.rlof.mdot_scheme = scheme;
            assert!(super::check_point_mass_step_controls(&c)
                .expect_err("explicit non-ritter")
                .to_string()
                .contains("Ritter"));
        }

        // varcontrol_* > 0 differing from star 1's target fails loudly.
        let c_vc = BinaryControls {
            varcontrol_case_a: 4.0e-4,
            ..BinaryControls::default()
        };
        assert!(super::check_point_mass_step_controls(&c_vc)
            .expect_err("pm varcontrol_case_a")
            .to_string()
            .contains("varcontrol_case_a"));
        let c_vc_same = BinaryControls {
            varcontrol_case_a: 1.0e-3,
            varcontrol_case_b: 1.0e-3,
            varcontrol_ms: 1.0e-3,
            varcontrol_post_ms: 1.0e-3,
            ..BinaryControls::default()
        };
        assert!(super::check_point_mass_step_controls(&c_vc_same).is_ok());
    }
}

/// Computes the accretor's net mass-change rate (`g s^-1`) using MESA's
/// retained fraction `eps = 1 - alpha - beta - delta`
/// (`binary_mdot.f90:512-513, 551-552`, `#2472`).
fn rlof_accreted_rate(
    rlof_mdot: f64,
    acc_wind_mdot: f64,
    alpha: f64,
    beta: f64,
    delta: f64,
) -> Result<f64, BinaryDriverError> {
    let eps = 1.0 - alpha - beta - delta;
    if !eps.is_finite() || eps < 0.0 {
        return Err(BinaryDriverError::Config(format!(
            "mass transfer retention eps = 1 - alpha - beta - delta = {eps} \
             must be finite and >= 0"
        )));
    }
    Ok((-rlof_mdot * eps) + acc_wind_mdot)
}

/// Checks `terminate_if_initial_overflow` after the first accepted step
/// using the new model's `rl_relative_gap` (`binary_evolve.f90:464-474`).
fn check_initial_overflow_termination(
    doing_first_model_of_run: bool,
    terminate_if_initial_overflow: bool,
    ignore_rlof_flag: bool,
    model_twins_flag: bool,
    donor_index: usize,
    point_mass_i: usize,
    new_rl_relative_gap: [f64; 2],
) -> Option<String> {
    if doing_first_model_of_run
        && terminate_if_initial_overflow
        && (!ignore_rlof_flag || model_twins_flag)
    {
        let a_i = 1 - donor_index;
        let d_ov = new_rl_relative_gap[donor_index] >= 0.0;
        let a_ov = point_mass_i == 0 && new_rl_relative_gap[a_i] >= 0.0;
        if d_ov || a_ov {
            return Some(
                "Terminate because of overflowing initial model (binary_evolve.f90:464-474)"
                    .to_owned(),
            );
        }
    }
    None
}

/// Refuses `varcontrol_{case_a,case_b,ms,post_ms} > 0` (or non-finite)
/// whenever a value differs from a live star's own `varcontrol_target`.
///
/// Dynamic per-phase `varcontrol_target` switching
/// (`binary_timestep.f90:291-318`) is not yet wired into `Engine`, while
/// cases whose phase targets equal the star's own target (e.g. `double_bh`
/// at `1e-3`) continue cleanly without silently diverging from MESA.
fn check_binary_varcontrol_overrides(
    controls: &BinaryControls,
    live_stars: &[usize],
) -> Result<(), BinaryDriverError> {
    for (name, val) in [
        ("varcontrol_case_a", controls.varcontrol_case_a),
        ("varcontrol_case_b", controls.varcontrol_case_b),
        ("varcontrol_ms", controls.varcontrol_ms),
        ("varcontrol_post_ms", controls.varcontrol_post_ms),
    ] {
        if !val.is_finite() {
            return Err(BinaryDriverError::Config(format!(
                "{name} = {val} must be finite"
            )));
        }
        if val > 0.0 {
            for &star_idx in live_stars {
                let target = controls.star_varcontrol_targets[star_idx];
                if !target.is_finite()
                    || (val - target).abs()
                        > 1.0e-12 * target.abs().max(1.0e-30)
                {
                    return Err(BinaryDriverError::Config(format!(
                        "{name} = {val:e} differs from star {}                          varcontrol_target = {target:e}; dynamic per-phase                          varcontrol switching (binary_timestep.f90:291-318)                          is not yet wired",
                        star_idx + 1
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Validates binary controls unsupported in [`BinaryDriver`].
fn check_binary_step_controls(
    controls: &BinaryControls,
    point_mass_i: usize,
) -> Result<(), BinaryDriverError> {
    if controls.limit_retention_by_mdot_edd && point_mass_i == 0 {
        return Err(BinaryDriverError::Config(
            "limit_retention_by_mdot_edd is not supported for two evolved \
             stars (point_mass_i == 0; binary_mdot.f90:442-450)"
                .to_owned(),
        ));
    }
    if controls.do_wind_mass_transfer_1 {
        return Err(BinaryDriverError::Config(
            "do_wind_mass_transfer_1 is not yet wired into BinaryDriver \
             (supported on PointMassDriver only)"
                .to_owned(),
        ));
    }
    if controls.use_radiation_corrected_transfer_rate {
        return Err(BinaryDriverError::Config(
            "use_radiation_corrected_transfer_rate is not yet wired into \
             BinaryDriver (supported on PointMassDriver only)"
                .to_owned(),
        ));
    }
    if !controls.use_this_for_mdot_edd_eta.is_finite()
        || controls.use_this_for_mdot_edd_eta > 0.0
    {
        return Err(BinaryDriverError::Config(
            "use_this_for_mdot_edd_eta is not yet wired into BinaryDriver \
             (supported on PointMassDriver only)"
                .to_owned(),
        ));
    }
    if !controls.use_this_for_mdot_edd_msun_yr.is_finite()
        || controls.use_this_for_mdot_edd_msun_yr > 0.0
    {
        return Err(BinaryDriverError::Config(
            "use_this_for_mdot_edd is not yet wired into BinaryDriver \
             (supported on PointMassDriver only)"
                .to_owned(),
        ));
    }
    if controls.initial_bh_spin != 0.0 {
        return Err(BinaryDriverError::Config(
            "initial_bh_spin is not yet wired into BinaryDriver (supported \
             on PointMassDriver only)"
                .to_owned(),
        ));
    }
    if controls.do_rlof
        && !controls.ignore_rlof_flag
        && controls.rlof.max_tries_to_achieve == 0
    {
        return Err(BinaryDriverError::Config(
            "explicit RLOF mode (max_tries_to_achieve == 0, cur_mdot_frac, \
             max_explicit_abs_mdot) is not yet wired into BinaryDriver \
             (supported on PointMassDriver only)"
                .to_owned(),
        ));
    }
    let live_stars: &[usize] = match point_mass_i {
        1 => &[1],
        2 => &[0],
        _ => &[0, 1],
    };
    check_binary_varcontrol_overrides(controls, live_stars)?;
    Ok(())
}

/// Validates binary controls unsupported in [`PointMassDriver`].
fn check_point_mass_step_controls(
    controls: &BinaryControls,
) -> Result<(), BinaryDriverError> {
    if controls.use_tidal_deformation {
        return Err(BinaryDriverError::Config(
            "use_tidal_deformation is not yet wired into PointMassDriver"
                .to_owned(),
        ));
    }
    if controls.do_initial_orbit_sync_2 {
        return Err(BinaryDriverError::Config(
            "do_initial_orbit_sync_2 is not supported on PointMassDriver \
             (star 2 is a point mass)"
                .to_owned(),
        ));
    }
    if controls.do_rlof
        && !controls.ignore_rlof_flag
        && controls.rlof.max_tries_to_achieve == 0
        && controls.rlof.mdot_scheme != MdotScheme::Ritter
    {
        return Err(BinaryDriverError::Config(
            "explicit RLOF mode (max_tries_to_achieve == 0) on \
             PointMassDriver only supports mdot_scheme = 'Ritter'"
                .to_owned(),
        ));
    }
    check_binary_varcontrol_overrides(controls, &[0])?;
    Ok(())
}
