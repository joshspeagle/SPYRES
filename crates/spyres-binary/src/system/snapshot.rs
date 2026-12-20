// SPDX-License-Identifier: GPL-3.0-or-later
//! In-memory stellar and binary step snapshots for redo/retry rollbacks
//! (infrastructure, no upstream counterpart).

use spyres_star::evolve::evolve::StepCounters;
use spyres_star::{PrimaryStateBuffer, StarError, StarModel};

use crate::system::edot::EdotBreakdown;
use crate::system::jdot::JdotBreakdown;
use crate::system::rlof::CoupledMdotAccounting;

/// Complete binary + compact in-memory stellar snapshot for implicit RLOF redo
/// iterations and timestep-cut retries (`binary_evolve.f90`).
#[derive(Debug, Clone)]
pub struct BinaryStepSnapshot {
    /// Compact primary-state snapshot of `donor`.
    pub donor_state: PrimaryStateBuffer,
    /// Compact primary-state snapshot of `Star` companion (`None` when point mass).
    pub companion_state: Option<PrimaryStateBuffer>,
    /// Point-mass state `(mass_g, m_bh_zero_eq_g, is_black_hole)` when companion is a point mass.
    pub point_mass_state: Option<(f64, f64, bool)>,
    /// Point-mass index `point_mass_i` in `{0, 1, 2}`.
    pub point_mass_i: usize,
    /// Active donor index `donor_i` in `{1, 2}`.
    pub donor_i: usize,
    /// Suppress RLOF mass transfer flag (`ignore_rlof_flag`).
    pub ignore_rlof_flag: bool,
    /// Model companion as twin of star 1 (`model_twins_flag`).
    pub model_twins_flag: bool,
    /// Stored fixed mass-transfer fraction (`fixed_xfer_fraction`).
    pub fixed_xfer_fraction: f64,
    /// Equivalent non-rotating BH mass (`eq_initial_bh_mass`, g).
    pub eq_initial_bh_mass: f64,
    /// Saved donor irradiation flux (`irradiation_flux`, $\mathrm{erg\,cm^{-2}\,s^{-1}}$).
    pub donor_irradiation_flux: f64,
    /// Saved donor irradiation column depth (`column_depth_for_irradiation`, $\mathrm{g\,cm^{-2}}$).
    pub donor_column_depth_for_irradiation: f64,
    /// Tidal synchronization timescales `[t_sync_1, t_sync_2]` (s).
    pub t_sync: [f64; 2],
    /// Start-of-step binary component masses `[m1, m2]` (g).
    pub star_b_m_g: [f64; 2],
    /// Start-of-step binary photospheric radii `[r1, r2]` (cm).
    pub star_b_r_cm: [f64; 2],
    /// Start-of-step surface-averaged $\Omega$ `[omega_avg_surf_1, omega_avg_surf_2]` ($\mathrm{rad\,s^{-1}}$).
    pub star_b_omega_avg_surf: [f64; 2],
    /// Orbital separation $a$ (cm).
    pub separation: f64,
    /// Orbital period $P$ (s).
    pub period: f64,
    /// Orbital eccentricity $e$.
    pub eccentricity: f64,
    /// Orbital angular momentum $J_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub angular_momentum_j: f64,
    /// Roche-lobe radii `[rl_donor, rl_accretor]` (cm).
    pub rl: [f64; 2],
    /// Periastron relative Roche-lobe gaps `[gap_donor, gap_accretor]`.
    pub rl_relative_gap: [f64; 2],
    /// Mass-transfer rate $\dot{M}_{\mathrm{tr}}$ ($\mathrm{g\,s^{-1}}$).
    pub mtransfer_rate: f64,
    /// Applied step mass-transfer rate `step_mtransfer_rate` ($\mathrm{g\,s^{-1}}$).
    pub step_mtransfer_rate: f64,
    /// Orbital torque $\dot{J}_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-2}}$).
    pub jdot: f64,
    /// Binary age (yr).
    pub binary_age_yr: f64,
    /// Binary model number.
    pub model_number: usize,
    /// First-step binary state flag (`b% doing_first_model_of_run`).
    pub doing_first_model_of_run: bool,
    /// Maximum binary timestep (s).
    pub max_timestep_sec: f64,
    /// Binary timestep reason code (`dt_why_reason`).
    pub dt_why_reason: i32,
    /// Common-envelope evolution flag (`CE_flag`).
    pub ce_flag: bool,
    /// Common-envelope initialised flag (`CE_init`, restored with
    /// `CE_init_old`, `binary/private/binary_evolve.f90:553, 624`).
    pub ce_init: bool,
    /// Implicit solver adaptive `change_factor`.
    pub change_factor: f64,
    /// Magnetic-braking active flags `[mb_1, mb_2]`.
    pub using_jdot_mb: [bool; 2],
    /// Cumulative external angular momentum change ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub cumulative_j_ext: f64,
    /// Previous mass-transfer accounting.
    pub last_mdot: CoupledMdotAccounting,
    /// Previous torque breakdown.
    pub last_jdot: JdotBreakdown,
    /// Previous eccentricity-rate breakdown.
    pub last_edot: EdotBreakdown,
}

/// Orbital and step-accounting scalar snapshot passed into [`BinaryStepSnapshot`].
#[derive(Debug, Clone, Copy)]
pub struct BinaryStepScalars {
    /// Point-mass state `(mass_g, m_bh_zero_eq_g, is_black_hole)` when companion is a point mass.
    pub point_mass_state: Option<(f64, f64, bool)>,
    /// Point-mass index `point_mass_i` in `{0, 1, 2}`.
    pub point_mass_i: usize,
    /// Active donor index `donor_i` in `{1, 2}`.
    pub donor_i: usize,
    /// Suppress RLOF mass transfer flag (`ignore_rlof_flag`).
    pub ignore_rlof_flag: bool,
    /// Model companion as twin of star 1 (`model_twins_flag`).
    pub model_twins_flag: bool,
    /// Stored fixed mass-transfer fraction (`fixed_xfer_fraction`).
    pub fixed_xfer_fraction: f64,
    /// Equivalent non-rotating BH mass (`eq_initial_bh_mass`, g).
    pub eq_initial_bh_mass: f64,
    /// Saved donor irradiation flux (`irradiation_flux`, $\mathrm{erg\,cm^{-2}\,s^{-1}}$).
    pub donor_irradiation_flux: f64,
    /// Saved donor irradiation column depth (`column_depth_for_irradiation`, $\mathrm{g\,cm^{-2}}$).
    pub donor_column_depth_for_irradiation: f64,
    /// Tidal synchronization timescales `[t_sync_1, t_sync_2]` (s).
    pub t_sync: [f64; 2],
    /// Start-of-step binary component masses `[m1, m2]` (g).
    pub star_b_m_g: [f64; 2],
    /// Start-of-step binary photospheric radii `[r1, r2]` (cm).
    pub star_b_r_cm: [f64; 2],
    /// Start-of-step surface-averaged $\Omega$ `[omega_avg_surf_1, omega_avg_surf_2]` ($\mathrm{rad\,s^{-1}}$).
    pub star_b_omega_avg_surf: [f64; 2],
    /// Orbital separation $a$ (cm).
    pub separation: f64,
    /// Orbital period $P$ (s).
    pub period: f64,
    /// Orbital eccentricity $e$.
    pub eccentricity: f64,
    /// Orbital angular momentum $J_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub angular_momentum_j: f64,
    /// Roche-lobe radii `[rl_donor, rl_accretor]` (cm).
    pub rl: [f64; 2],
    /// Periastron relative Roche-lobe gaps `[gap_donor, gap_accretor]`.
    pub rl_relative_gap: [f64; 2],
    /// Mass-transfer rate $\dot{M}_{\mathrm{tr}}$ ($\mathrm{g\,s^{-1}}$).
    pub mtransfer_rate: f64,
    /// Applied step mass-transfer rate `step_mtransfer_rate` ($\mathrm{g\,s^{-1}}$).
    pub step_mtransfer_rate: f64,
    /// Orbital torque $\dot{J}_{\mathrm{orb}}$ ($\mathrm{g\,cm^2\,s^{-2}}$).
    pub jdot: f64,
    /// Binary age (yr).
    pub binary_age_yr: f64,
    /// Binary model number.
    pub model_number: usize,
    /// First-step binary state flag (`b% doing_first_model_of_run`).
    pub doing_first_model_of_run: bool,
    /// Maximum binary timestep (s).
    pub max_timestep_sec: f64,
    /// Binary timestep reason code (`dt_why_reason`).
    pub dt_why_reason: i32,
    /// Common-envelope evolution flag (`CE_flag`).
    pub ce_flag: bool,
    /// Common-envelope initialised flag (`CE_init`, restored with
    /// `CE_init_old`, `binary/private/binary_evolve.f90:553, 624`).
    pub ce_init: bool,
    /// Implicit solver adaptive `change_factor`.
    pub change_factor: f64,
    /// Magnetic-braking active flags `[mb_1, mb_2]`.
    pub using_jdot_mb: [bool; 2],
    /// Cumulative external angular momentum change ($\mathrm{g\,cm^2\,s^{-1}}$).
    pub cumulative_j_ext: f64,
    /// Previous mass-transfer accounting.
    pub last_mdot: CoupledMdotAccounting,
    /// Previous torque breakdown.
    pub last_jdot: JdotBreakdown,
    /// Previous eccentricity-rate breakdown.
    pub last_edot: EdotBreakdown,
}

impl BinaryStepSnapshot {
    /// Captures a full binary + in-memory stellar snapshot before advancing a step.
    #[must_use]
    pub fn capture(
        donor: &StarModel,
        companion_star: Option<&StarModel>,
        s: BinaryStepScalars,
    ) -> Self {
        Self {
            donor_state: PrimaryStateBuffer::from_model(donor),
            companion_state: companion_star.map(PrimaryStateBuffer::from_model),
            point_mass_state: s.point_mass_state,
            point_mass_i: s.point_mass_i,
            donor_i: s.donor_i,
            ignore_rlof_flag: s.ignore_rlof_flag,
            model_twins_flag: s.model_twins_flag,
            fixed_xfer_fraction: s.fixed_xfer_fraction,
            eq_initial_bh_mass: s.eq_initial_bh_mass,
            donor_irradiation_flux: s.donor_irradiation_flux,
            donor_column_depth_for_irradiation: s
                .donor_column_depth_for_irradiation,
            t_sync: s.t_sync,
            star_b_m_g: s.star_b_m_g,
            star_b_r_cm: s.star_b_r_cm,
            star_b_omega_avg_surf: s.star_b_omega_avg_surf,
            separation: s.separation,
            period: s.period,
            eccentricity: s.eccentricity,
            angular_momentum_j: s.angular_momentum_j,
            rl: s.rl,
            rl_relative_gap: s.rl_relative_gap,
            mtransfer_rate: s.mtransfer_rate,
            step_mtransfer_rate: s.step_mtransfer_rate,
            jdot: s.jdot,
            binary_age_yr: s.binary_age_yr,
            model_number: s.model_number,
            doing_first_model_of_run: s.doing_first_model_of_run,
            max_timestep_sec: s.max_timestep_sec,
            dt_why_reason: s.dt_why_reason,
            ce_flag: s.ce_flag,
            ce_init: s.ce_init,
            change_factor: s.change_factor,
            using_jdot_mb: s.using_jdot_mb,
            cumulative_j_ext: s.cumulative_j_ext,
            last_mdot: s.last_mdot,
            last_jdot: s.last_jdot,
            last_edot: s.last_edot,
        }
    }

    /// Overwrites this snapshot in place from current binary and stellar state,
    /// reusing existing heap capacities across trials.
    pub fn capture_into(
        &mut self,
        donor: &StarModel,
        companion_star: Option<&StarModel>,
        s: BinaryStepScalars,
    ) {
        self.donor_state.capture_from(donor);
        match (self.companion_state.as_mut(), companion_star) {
            (Some(dst), Some(src)) => dst.capture_from(src),
            (None, Some(src)) => {
                self.companion_state =
                    Some(PrimaryStateBuffer::from_model(src));
            }
            (_, None) => self.companion_state = None,
        }
        self.point_mass_state = s.point_mass_state;
        self.point_mass_i = s.point_mass_i;
        self.donor_i = s.donor_i;
        self.ignore_rlof_flag = s.ignore_rlof_flag;
        self.model_twins_flag = s.model_twins_flag;
        self.fixed_xfer_fraction = s.fixed_xfer_fraction;
        self.eq_initial_bh_mass = s.eq_initial_bh_mass;
        self.donor_irradiation_flux = s.donor_irradiation_flux;
        self.donor_column_depth_for_irradiation =
            s.donor_column_depth_for_irradiation;
        self.t_sync = s.t_sync;
        self.star_b_m_g = s.star_b_m_g;
        self.star_b_r_cm = s.star_b_r_cm;
        self.star_b_omega_avg_surf = s.star_b_omega_avg_surf;
        self.separation = s.separation;
        self.period = s.period;
        self.eccentricity = s.eccentricity;
        self.angular_momentum_j = s.angular_momentum_j;
        self.rl = s.rl;
        self.rl_relative_gap = s.rl_relative_gap;
        self.mtransfer_rate = s.mtransfer_rate;
        self.step_mtransfer_rate = s.step_mtransfer_rate;
        self.jdot = s.jdot;
        self.binary_age_yr = s.binary_age_yr;
        self.model_number = s.model_number;
        self.doing_first_model_of_run = s.doing_first_model_of_run;
        self.max_timestep_sec = s.max_timestep_sec;
        self.dt_why_reason = s.dt_why_reason;
        self.ce_flag = s.ce_flag;
        self.ce_init = s.ce_init;
        self.change_factor = s.change_factor;
        self.using_jdot_mb = s.using_jdot_mb;
        self.cumulative_j_ext = s.cumulative_j_ext;
        self.last_mdot = s.last_mdot;
        self.last_jdot = s.last_jdot;
        self.last_edot = s.last_edot;
    }

    /// Restores the saved in-memory donor and optional companion star models in
    /// place while preserving `controls`, `job`, and cumulative counters.
    ///
    /// The run-wide step counters (`total_step_attempts`, ...) and the
    /// `dt_why_count` / `dt_why_retry_count` tallies are kept as they are:
    /// `binary_set_current_to_old` and the stars' `set_current_to_old` never
    /// roll them back, so every implicit mass-transfer iteration and retry
    /// counts (`star/private/evolve.f90:72-91, 480-492`,
    /// `star/private/timestep.f90:378`), as in the star's own retry restore.
    pub fn restore_stars(
        &self,
        donor: &mut StarModel,
        companion_star: Option<&mut StarModel>,
    ) -> Result<(), StarError> {
        restore_keeping_run_tallies(&self.donor_state, donor)?;
        if let (Some(acc), Some(comp)) =
            (companion_star, self.companion_state.as_ref())
        {
            restore_keeping_run_tallies(comp, acc)?;
        }
        Ok(())
    }

    /// Syncs Step `N`'s `new_generation` (`*_old` state, `generations`, and
    /// `time_old_sec`) into this snapshot after `first_try` part-1 runs.
    pub(crate) fn sync_step_generation_from(
        &mut self,
        donor: &StarModel,
        companion_star: Option<&StarModel>,
        copy_mesh_old: bool,
    ) {
        spyres_star::evolve::evolve::sync_snapshot_step_generation(
            &mut self.donor_state,
            donor,
            copy_mesh_old,
        );
        if let (Some(comp_buf), Some(s2)) =
            (self.companion_state.as_mut(), companion_star)
        {
            spyres_star::evolve::evolve::sync_snapshot_step_generation(
                comp_buf,
                s2,
                copy_mesh_old,
            );
        }
    }
}

/// Restores `buf` into `star`, keeping the run-wide tallies and `why_Tlim`
/// MESA never rolls back (`star/private/evolve_support.f90:147-240`,
/// `star/private/evolve.f90:2171, 2257, 2275`; see
/// [`BinaryStepSnapshot::restore_stars`]).
///
/// `have_mlt_vc` is kept as well (#342). Upstream sets it after the first
/// converged `do_step_part2` (`star/private/evolve.f90:697-698`), and no
/// redo or retry clears it: `set_current_to_old`
/// (`evolve_support.f90:147-240`) and `prepare_to_retry`
/// (`evolve.f90:2176-2277`) leave it alone, and MESA resets it only when a
/// model is initialised (`init.f90:542`) and around the ZAMS reload of
/// `remove_shells` (`remove_shells.f90:1244-1245, 1314`). Restoring the
/// pre-step value would turn TDC back into its MLT fallback for the rest of
/// the step (`turb_support.f90:232`).
pub(crate) fn restore_keeping_run_tallies(
    buf: &PrimaryStateBuffer,
    star: &mut StarModel,
) -> Result<(), StarError> {
    let counters = StepCounters::take(star);
    let why = std::mem::take(&mut star.aux.step_hist.dt_why_count);
    let why_retry = std::mem::take(&mut star.aux.step_hist.dt_why_retry_count);
    let why_tlim = star.why_tlim;
    let why_tlim_neg_x = star.why_tlim_neg_x;
    let have_mlt_vc = star.aux.have_mlt_vc;
    buf.restore_into(star)?;
    counters.put(star);
    star.aux.have_mlt_vc = have_mlt_vc;
    star.aux.step_hist.dt_why_count = why;
    star.aux.step_hist.dt_why_retry_count = why_retry;
    star.why_tlim = why_tlim;
    star.why_tlim_neg_x = why_tlim_neg_x;
    Ok(())
}
