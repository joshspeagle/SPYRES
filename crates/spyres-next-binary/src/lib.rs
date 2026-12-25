// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure binary evolution kernels for the clean-slate `spyres` engine
//! (`v0.3.0`, `#2205`, G8).
//!
//! No engine coupling yet: all routines operate on plain `f64` scalars and
//! slices in CGS units unless explicitly noted, routing every elementary
//! function and MESA SSE NaN/min/max helper through `spyres_math` and every
//! constant through `spyres_const` for exact bit-for-bit parity with the
//! frozen `spyres-binary` crate.
//!
//! Modules:
//! - [`orbit`]: Eggleton (1983) Roche-lobe radius, relative gap, Kepler
//!   period/separation conversions, orbital angular momentum, L2 overflow
//!   limit, and eccentric anomaly time grid.
//! - [`ritter`]: Ritter (1988) pressure scale height, circular and eccentric
//!   optically thin mass-transfer rates, and Kolb & Ritter (1990) `F3`.
//! - [`jdot`]: gravitational radiation (`jdot_gr`), mass loss (`jdot_ml`),
//!   magnetic braking (`jdot_mb`), spin-orbit coupling (`jdot_ls`), and
//!   missing accretor wind torque (`jdot_missing_wind`).
//! - [`timestep`]: binary soft-limit timestep selection and hard-limit checks.

#![forbid(unsafe_code)]

pub mod jdot;
pub mod orbit;
pub mod ritter;
pub mod timestep;

pub use jdot::{
    eval_jdot_gr, eval_jdot_ls, eval_jdot_ls_with_am_removed,
    eval_jdot_ls_with_winds, eval_jdot_mb, eval_jdot_mb_magnitude,
    eval_jdot_mb_with_scale_mass, eval_jdot_missing_wind, eval_jdot_ml,
    eval_jdot_ml_with_star_masses,
};
pub use orbit::{
    build_anomaly_grid, eval_j_orb, eval_l2_overflow_limit,
    eval_rl_relative_gap, eval_rlobe, period_from_separation,
    separation_from_j_orb, separation_from_period,
};
pub use ritter::{
    eval_ritter_h, eval_ritter_mdot_eccentric, eval_ritter_mdot_thin, kolb_f3,
};
pub use timestep::{
    binary_dt_why_str, binary_pick_next_timestep, check_binary_hard_limits,
    BinaryHardLimitViolation, BinaryTimestepControls, BinaryTimestepError,
    B_NUM_TLIM, B_TLIM_COMP, B_TLIM_DM, B_TLIM_ECC, B_TLIM_ENV, B_TLIM_JORB,
    B_TLIM_ROCHE, B_TLIM_SEP,
};
