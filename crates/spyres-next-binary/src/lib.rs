// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure binary evolution kernels for the clean-slate `spyres` engine
//! (`v0.3.0`, `#2205`, G8).
//!
//! No engine coupling yet: all routines operate on typed CGS structs (unless
//! explicitly noted), use plain IEEE-754 `+`, `-`, `*`, `/`, `.sqrt()`,
//! `.min()`, and `.max()` with explicit `Result<_, BinaryKernelError>` domain
//! guards, route transcendentals and powers through `spyres_math`, and take
//! physical constants from `spyres_const`. On finite in-domain inputs, each
//! kernel produces the same bits as the frozen `spyres-binary` kernel.
//!
//! Modules:
//! - [`orbit`]: Eggleton (1983) Roche-lobe radius, relative gap, Kepler
//!   period/separation conversions, orbital angular momentum, `L_2` overflow
//!   limit, and eccentric anomaly time grid.
//! - [`ritter`]: Ritter (1988) pressure scale height, circular and eccentric
//!   optically thin mass-transfer rates, and Kolb & Ritter (1990) `F_3`.
//! - [`jdot`]: gravitational radiation (`jdot_gr`), mass loss (`jdot_ml`),
//!   magnetic braking (`jdot_mb`), spin-orbit coupling (`jdot_ls`), and
//!   missing accretor wind torque (`jdot_missing_wind`).
//! - [`timestep`]: binary soft-limit timestep selection and hard-limit checks.

#![forbid(unsafe_code)]

use std::fmt;

pub mod driver;
pub mod jdot;
pub mod orbit;
pub mod ritter;
pub mod rlof;
pub mod roche_deformation;
pub mod tides;
pub mod timestep;

pub use driver::{
    advance_detached_orbit_step, advance_orbit_step_with_rates,
    conv_env_info_scan, mass_loss_rates_from_transfer, total_spin_j,
    BinaryControls, BinaryDriver, BinaryDriverError, BinaryOutcome,
    BinaryState, BinaryStepRecord, DetachedOrbitAdvance, DetachedOrbitInputs,
    DetachedOrbitStep, PointMassDriver, TidalOrbitSnapshot,
};
pub use jdot::{
    cap_accretion_rate_by_edd, cap_accretion_rate_with_radiation,
    check_jdot_mb_conditions, eval_bondi_hoyle_wind_fraction, eval_jdot_gr,
    eval_jdot_ls, eval_jdot_mb, eval_jdot_missing_wind, eval_jdot_ml,
    eval_kerr_r_isco_and_eq_mass, eval_mdot_edd, peters_1964_separation_cm,
    tauris_vanden_heuvel_2003_separation, EddingtonLimit, EddingtonParams,
    MagneticBrakingLimits, MagneticBrakingParams, MassLossRates,
    MissingWindParams, SpinOrbitComponent, SpinOrbitState,
};
pub use orbit::{
    build_anomaly_grid, eval_j_orb, eval_l2_overflow_limit,
    eval_rl_relative_gap, eval_rlobe, period_from_separation,
    separation_from_j_orb, separation_from_period, BinaryOrbit,
};
pub use ritter::{
    eval_kolb_mdot, eval_kolb_mdot_thick, eval_ritter_h,
    eval_ritter_mdot_eccentric, eval_ritter_mdot_thin, kolb_f3,
    DonorSurfaceState,
};
pub use rlof::{
    donor_surface_state, explicit_mdot_positive_clamps, find0, find0_quadratic,
    removed_surface_x, smooth_and_cap_explicit_mdot, update_change_factor,
    ImplicitAction, ImplicitRitterSolver, ImplicitSolverType, MdotScheme,
    RlofControls,
};
pub use roche_deformation::{
    eval_synchronicity_switch, resolve_roche_data_dir, BinaryTidalDeformation,
    RocheDeformationTables, RocheTable2D, DEFAULT_F_SYNC_SWITCH_FROM_ROT_DEFOR,
    DEFAULT_F_SYNC_SWITCH_LIM, DEFAULT_F_SYNC_SWITCH_WIDTH, ROCHE_NUDGE,
};
pub use tides::{
    apply_initial_orbit_sync, compute_tidal_sync_step, eval_k_div_t_conv,
    eval_k_div_t_rad, eval_tsync_sec, hut_f2, hut_f3, hut_f4, hut_f5,
    initial_orbit_sync_omega, ConvectiveEnvelopeInfo, SyncMode, SyncType,
    TidalSyncParams, TidalSyncResult,
};
pub use timestep::{
    binary_pick_next_timestep, check_binary_hard_limits,
    BinaryHardLimitViolation, BinaryStepState, BinaryTimestepControls,
    BinaryTimestepReason,
};

/// Error returned by `spyres-next-binary` kernels on non-finite or
/// out-of-domain inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryKernelError {
    /// A required input was non-finite or violated a positivity/domain guard.
    InvalidInput(&'static str),
    /// Timestep selection failed because no limit equaled the minimum.
    InvalidTimestepLimit(String),
}

impl fmt::Display for BinaryKernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(name) => {
                write!(f, "invalid non-finite or out-of-domain input: {name}")
            }
            Self::InvalidTimestepLimit(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for BinaryKernelError {}

#[inline]
pub(crate) fn require_finite(
    x: f64,
    name: &'static str,
) -> Result<(), BinaryKernelError> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(BinaryKernelError::InvalidInput(name))
    }
}

#[inline]
pub(crate) fn require_positive(
    x: f64,
    name: &'static str,
) -> Result<(), BinaryKernelError> {
    if x.is_finite() && x > 0.0 {
        Ok(())
    } else {
        Err(BinaryKernelError::InvalidInput(name))
    }
}

#[inline]
pub(crate) fn require_non_negative(
    x: f64,
    name: &'static str,
) -> Result<(), BinaryKernelError> {
    if x.is_finite() && x >= 0.0 {
        Ok(())
    } else {
        Err(BinaryKernelError::InvalidInput(name))
    }
}

#[inline]
pub(crate) fn require_eccentricity(
    e: f64,
    name: &'static str,
) -> Result<(), BinaryKernelError> {
    if e.is_finite() && (0.0..1.0).contains(&e) {
        Ok(())
    } else {
        Err(BinaryKernelError::InvalidInput(name))
    }
}
