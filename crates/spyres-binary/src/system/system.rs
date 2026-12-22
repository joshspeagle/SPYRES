// SPDX-License-Identifier: GPL-3.0-or-later
//! Core coupled [`BinarySystem`] state container, companion types, and
//! torque scratchpad (`binary_def.f90`, `binary_data.inc`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use spyres_schema::provenance::FrozenControls;
use spyres_star::StarModel;

use crate::inlist::controls::BinaryInlistControls;
use crate::physics::orbit::{eval_rl_relative_gap, eval_rlobe};
use crate::system::edot::EdotBreakdown;
use crate::system::jdot::JdotBreakdown;
use crate::system::rlof::CoupledMdotAccounting;

#[inline]
pub(crate) fn compute_rl_and_gaps(
    m_d: f64,
    m_a: f64,
    r_d: f64,
    r_a: f64,
    separation: f64,
    eccentricity: f64,
) -> ([f64; 2], [f64; 2]) {
    let rl_d = eval_rlobe(m_d, m_a, separation);
    let rl_a = eval_rlobe(m_a, m_d, separation);
    (
        [rl_d, rl_a],
        [
            eval_rl_relative_gap(r_d, rl_d, eccentricity),
            eval_rl_relative_gap(r_a, rl_a, eccentricity),
        ],
    )
}

/// Photo-loaded `b% *_old` orbital fields needed by `binary_pick_next_timestep`
/// on the first step after resuming a photo written on a terminating step
/// (where `binary_finish_step` was skipped before `do_saves_for_binary`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BinaryPhotoOldTimestep {
    /// `b% angular_momentum_j_old` loaded from the photo (`o[3]`).
    pub angular_momentum_j_old: f64,
    /// `b% separation_old` loaded from the photo (`o[5]`).
    pub separation_old: f64,
    /// `b% eccentricity_old` loaded from the photo (`o[7]`).
    pub eccentricity_old: f64,
    /// `[rl_relative_gap_old(1), rl_relative_gap_old(2)]` (`[o[9], o[11]]`).
    pub rl_relative_gap_old_by_star: [f64; 2],
    /// `[m_old(1), m_old(2)]` (`[o[21], o[23]]`).
    pub m_old_by_star: [f64; 2],
}

/// Companion representation in a coupled [`BinarySystem`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum BinaryCompanion {
    /// Point-mass compact object (white dwarf, neutron star, or Kerr black hole).
    PointMass {
        /// Current mass $M_{\mathrm{pm}}$ (g).
        mass_g: f64,
        /// Initial equivalent non-rotating BH mass $M_{\mathrm{BH},0}^{\mathrm{eq}}$ (g).
        m_bh_zero_eq_g: f64,
        /// Whether Eddington accretion uses relativistic Kerr BH radiative efficiency.
        is_black_hole: bool,
    },
    /// Actively evolved secondary [`StarModel`].
    Star(Box<StarModel>),
}

/// Cumulative binary retry, implicit trial, timestep cut, and hard-limit
/// rollback counters preserved across snapshot rollbacks on [`BinarySystem`].
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct BinaryStepCounters {
    /// Cumulative outer step retries (`outer_retry > 0`).
    pub num_retries: usize,
    /// Cumulative coupled binary trials executed in implicit mode.
    pub num_implicit_trials: usize,
    /// Cumulative solver `CutDt` restarts.
    pub num_dt_cuts: usize,
    /// Cumulative retries triggered by binary hard limits or `delta_mdot_hard_limit`.
    pub num_hard_limit_retries: usize,
}

#[derive(Debug)]
pub(crate) struct BinaryTorqueScratch(pub(crate) Arc<[AtomicU64; 2]>);

impl Default for BinaryTorqueScratch {
    fn default() -> Self {
        Self(Arc::new([AtomicU64::new(0), AtomicU64::new(0)]))
    }
}

impl Clone for BinaryTorqueScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl BinaryTorqueScratch {
    pub(crate) fn reset(&self) {
        self.0[0].store(0, Ordering::Relaxed);
        self.0[1].store(0, Ordering::Relaxed);
    }

    pub(crate) fn load(&self) -> [f64; 2] {
        [
            f64::from_bits(self.0[0].load(Ordering::Relaxed)),
            f64::from_bits(self.0[1].load(Ordering::Relaxed)),
        ]
    }
}

/// Coupled binary star evolution state and step driver (`binary_info`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BinarySystem {
    /// Active donor star model (`s_donor`).
    pub donor: StarModel,
    /// Companion (point mass or secondary `StarModel`).
    pub companion: BinaryCompanion,
    /// Orbital separation $a$ (cm).
    pub separation: f64,
    /// Orbital period $P$ (s).
    pub period: f64,
    /// Orbital eccentricity $e \in [0, 1)$.
    pub eccentricity: f64,
    /// Orbital angular momentum $J_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub angular_momentum_j: f64,
    /// Roche-lobe radii `[rl_donor, rl_accretor]` (cm).
    pub rl: [f64; 2],
    /// Periastron relative Roche-lobe gaps `[gap_donor, gap_accretor]`.
    pub rl_relative_gap: [f64; 2],
    /// `rl_relative_gap` as `binarydata_init` stored it in
    /// `rl_relative_gap_old` (its closing `binary_finish_step`,
    /// `binary/private/binary_evolve.f90:185, 533-534`), from the photosphere
    /// radii before the initial orbit sync (`run_binary_support.f90:299-339`),
    /// in `[donor, accretor]` order. Two readers see it on the first step:
    /// `set_donor_star` at the start of the step (`binary_evolve.f90:218-237`,
    /// called at `run_binary_support.f90:409`), and the accretor's `fr` limit
    /// in `binary_pick_next_timestep`, which is not gated on
    /// `doing_first_model_of_run` (`binary_timestep.f90:203-204`; the donor's
    /// reads at `:128-157` are). From the second step on, `rl_relative_gap_old`
    /// equals the `rl_relative_gap` that `binary_finish_step` stored
    /// (`binary_evolve.f90:533-534`).
    pub init_rl_relative_gap_old: [f64; 2],
    /// Current mass transfer rate $\dot{M}_{\mathrm{tr}} \le 0$ ($\mathrm{g\,s^{-1}}$).
    pub mtransfer_rate: f64,
    /// Mass transfer rate actually applied during the most recent accepted step
    /// (`b% step_mtransfer_rate` in `run_binary_support.f90:415`, $\mathrm{g\,s^{-1}}$).
    pub step_mtransfer_rate: f64,
    /// Initial component masses `[initial_mass(1), initial_mass(2)]` in $M_\odot$
    /// (`binary_def.f90:32` and `binary_evolve.f90:75-87`).
    pub initial_mass_msun: [f64; 2],
    /// Initial orbital period in seconds (`initial_binary_period` in
    /// `binary_def.f90:29` and `binary_evolve.f90:173`).
    pub initial_binary_period_sec: f64,
    /// Total orbital angular momentum derivative $\dot{J}_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-2}}$).
    pub jdot: f64,
    /// Binary age (yr).
    pub binary_age_yr: f64,
    /// Completed binary step count.
    pub model_number: usize,
    /// Number of stored binary generations (`b% generations` in
    /// `binary/public/binary_data.inc:47` and
    /// `binary/private/run_binary_support.f90:584, 995-1002`).
    #[serde(default)]
    pub generations: u8,
    /// Whether the current binary step is the first evolutionary step of the
    /// run (`b% doing_first_model_of_run` in `binary/private/binary_evolve.f90:63`,
    /// cleared at the end of the first accepted step at
    /// `binary/private/run_binary_support.f90:781`).
    pub doing_first_model_of_run: bool,
    /// Next maximum timestep (s).
    pub max_timestep_sec: f64,
    /// Reason code (`B_TLIM_*`) of the binary timestep limit (`b% dt_why_reason`).
    pub dt_why_reason: i32,
    /// Formatted binary timestep reason string (`dt_why_str(Tlim_binary)` in
    /// `binary/private/binary_timestep.f90:64-68`).
    #[serde(default)]
    pub dt_why_str_binary: String,
    /// Common-envelope evolution flag (`CE_flag`).
    #[serde(default)]
    pub ce_flag: bool,
    /// Non-conservative mass transfer fraction lost from donor ($\alpha_{\mathrm{mt}}$).
    pub mass_transfer_alpha: f64,
    /// Fraction lost from vicinity of accretor ($\beta_{\mathrm{mt}}$).
    pub mass_transfer_beta: f64,
    /// Fraction lost from circumbinary toroid ($\delta_{\mathrm{mt}}$).
    pub mass_transfer_delta: f64,
    /// Dimensionless radius of circumbinary toroid ($\gamma_{\mathrm{mt}}$).
    pub mass_transfer_gamma: f64,
    /// Whether to use the implicit Roche-lobe overflow solver.
    pub use_implicit_rlof: bool,
    /// Full `&binary_job` and `&binary_controls` settings, frozen after load.
    pub controls: FrozenControls<BinaryInlistControls>,
    /// Point-mass component index (`0` for two stars, `1` or `2` when one star is a point mass).
    pub point_mass_i: usize,
    /// Active donor star index (`1` or `2`).
    pub donor_i: usize,
    /// Suppress RLOF mass transfer when `true` (`ignore_rlof_flag`).
    pub ignore_rlof_flag: bool,
    /// Model companion as twin of star 1 (`model_twins_flag`).
    #[serde(default)]
    pub model_twins_flag: bool,
    /// Stored fixed mass-transfer fraction `1 - alpha - beta - delta` (`b% fixed_xfer_fraction`).
    #[serde(default)]
    pub fixed_xfer_fraction: f64,
    /// Equivalent non-rotating BH mass $M_{\mathrm{BH},0}^{\mathrm{eq}}$ in grams (`b% eq_initial_bh_mass`).
    pub eq_initial_bh_mass: f64,
    /// Suppress binary hard limits on the active step (`b% ignore_hard_limits_this_step`).
    pub ignore_hard_limits_this_step: bool,
    /// Pending extra retry reduction factor `dt_reduction_factor_for_j` (`b% have_to_reduce_timestep_due_to_j`).
    pub have_to_reduce_timestep_due_to_j: bool,
    /// Whether the donor hit the rotational implicit wind limit during an implicit RLOF trial (`b% donor_started_implicit_wind`).
    pub donor_started_implicit_wind: bool,
    /// Tidal synchronization timescales `[t_sync_1, t_sync_2]` in seconds (`b% t_sync_1`, `b% t_sync_2`).
    pub t_sync: [f64; 2],
    /// Adaptive implicit RLOF step multiplier (`change_factor`).
    pub change_factor: f64,
    /// Envelope masses `[env(1), env(2)]` in $M_\odot$ by star index, set by
    /// `binary_pick_next_timestep` as `star_mass - he_core_mass` for the
    /// donor and, with a star companion, the accretor
    /// (`binary/private/binary_timestep.f90:123-126`).
    #[serde(default)]
    pub env_by_star: [f64; 2],
    /// `[env_old(1), env_old(2)]`: `env` of the last accepted step, stored by
    /// `binary_finish_step` (`binary/private/binary_evolve.f90:530-531`); zero
    /// before the first step (`binarydata_init`).
    #[serde(default)]
    pub env_old_by_star: [f64; 2],
    /// Snapshot of `b% *_old` orbital values loaded from a MESA binary photo
    /// for the first resumed step's `binary_pick_next_timestep` call
    /// (`binary/private/binary_timestep.f90:129-158, 240-265`). Cleared by
    /// `binary_finish_step` on the first non-terminating accepted step.
    #[serde(skip, default)]
    pub(crate) photo_restart_old_ts: Option<BinaryPhotoOldTimestep>,
    /// `b% ixtra_old`, `b% xtra_old`, and `b% lxtra_old`, stored by
    /// `binary_finish_step` (`binary/private/binary_evolve.f90:566-568`) and
    /// restored into `ixtra`/`xtra`/`lxtra` by `binary_set_current_to_old` on
    /// every redo and retry (`binary/private/binary_evolve.f90:638-640`).
    #[serde(skip, default)]
    pub xtra_old: crate::system::photo_mesa_build::BinaryXtra,
    /// `[implicit_function_lo, implicit_function_hi]` of the implicit mass
    /// transfer solver (`binary/public/binary_data.inc:160`). Upstream sets
    /// them only in `pick_mdot_for_implicit_rlo`
    /// (`binary/private/binary_mdot.f90:324-425`) and never resets or
    /// restores them, so they carry over between tries, retries and steps;
    /// the try-1 reset (`binary_mdot.f90:214-220`) clears only the bounds and
    /// flags. Not part of the step snapshot for that reason. `None` until
    /// first assigned: upstream gives them no initial value. Not saved in
    /// photos either (`binary/private/binary_photos.f90` writes neither), so
    /// a restart starts again from `None`.
    #[serde(skip, default)]
    pub implicit_function_lo_hi: [Option<f64>; 2],
    /// Latched magnetic-braking flags `[star_1, star_2]`.
    pub using_jdot_mb: [bool; 2],
    /// Cumulative non-spin-orbit angular momentum removed/added ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub cumulative_j_ext: f64,
    /// Last accepted step wind/RLOF/Eddington accounting.
    pub last_mdot: CoupledMdotAccounting,
    /// Last accepted step orbital torque breakdown.
    pub last_jdot: JdotBreakdown,
    /// Eccentricity-rate terms applied by the most recent orbital update
    /// (`b% edot`, `b% edot_tidal`, `b% edot_enhance`).
    pub last_edot: EdotBreakdown,
    /// Binary or stellar termination reason triggered at the end of the latest step.
    pub last_termination_reason: Option<String>,
    /// Retry, implicit trial, dt-cut, and hard-limit counters preserved across rollbacks.
    pub counters: BinaryStepCounters,
    /// Frozen stellar structure retained after `set_point_mass_i` converts an
    /// evolved star into a compact point mass (`b% s1` / `b% s2` in `binary_utils.f90:67-82`).
    pub(crate) collapsed_star: Option<Box<StarModel>>,
    /// Start-of-step component masses `[m_1, m_2]` (`b% m`, g).
    pub(crate) star_b_m_g: [f64; 2],
    /// Start-of-step photospheric radii `[r_1, r_2]` (`b% r`, cm).
    pub(crate) star_b_r_cm: [f64; 2],
    /// Prior end-of-step/relax surface-averaged $\Omega$ `[omega_avg_surf_1, omega_avg_surf_2]`.
    pub(crate) star_b_omega_avg_surf: [f64; 2],
    /// Smallest separation of any step tried, rejected ones included
    /// (`b% min_binary_separation`, cm): set at startup
    /// (`binary/private/binary_evolve.f90:172`) and lowered by each
    /// `binary_evolve_step` (`:356-357`), never restored on a retry.
    #[serde(default)]
    pub(crate) min_binary_separation: f64,
    /// Non-serialized atomic scratchpad populated by [`BinarySpinOrbitTorqueHook`].
    #[serde(skip, default)]
    pub(crate) tide_sync_scratch: BinaryTorqueScratch,
    /// `other_tsync` / `other_sync_spin_to_orbit` hooks
    /// (`use_other_tsync`, `use_other_sync_spin_to_orbit`); empty means the
    /// upstream null routines.
    #[serde(skip, default)]
    pub other_tides: crate::system::tides::BinaryTidesOtherHandle,
    /// Common-envelope state (`CE_init`, `CE_num1`, ..., `binary_data.inc`).
    #[serde(default)]
    pub ce: crate::physics::ce::BinaryCeState,
    /// `b% binary_history_column_spec`
    /// (`binary/private/binary_history_specs.f90:37-211`), which a star's
    /// `get1_hist_value` reads through `data_for_binary_history_columns`
    /// (`star/private/history.f90:3315-3333`). The run driver resolves it
    /// when a star's terminal summary traces a name that is not a star
    /// history column; `None` otherwise.
    #[serde(skip, default)]
    pub history_column_specs:
        Option<Vec<crate::history::columns::BinaryHistoryColumnSpec>>,
}

impl BinarySystem {
    /// Reads the latest `[t_sync_1, t_sync_2]` values written by [`BinarySpinOrbitTorqueHook`].
    #[doc(hidden)]
    #[must_use]
    pub fn read_tide_sync_scratch(&self) -> [f64; 2] {
        self.tide_sync_scratch.load()
    }
}
