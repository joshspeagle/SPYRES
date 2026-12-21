// SPDX-License-Identifier: GPL-3.0-or-later
//! Component accessors, orbital mutators, job-control re-overrides, and
//! donor/accretor switching (`binary_utils.f90`, `binary_evolve.f90`).

use std::collections::BTreeMap;

use spyres_const::{MSUN, RSUN, SECDAY, SECYER};
use spyres_schema::provenance::{
    ProvenanceValue, SourceLocation, WriteKind, WriteRecord,
};
use spyres_star::{StarError, StarModel};

use crate::physics::edd_wind::bh_initial_equatorial_mass;
use crate::physics::mdot_implicit::ImplicitMdotSolver;
use crate::physics::orbit::{
    eval_j_orb, period_from_separation, separation_from_period,
};
use crate::system::jdot::{eval_star_spin_j, star_photosphere_radius_cm};
use crate::system::system::{
    compute_rl_and_gaps, BinaryCompanion, BinarySystem,
};

/// Safe handle table reproducing MESA's `(binary_id, ierr)` / `binary_ptr`
/// lookup semantics (`binary/public/binary_def.f90`) so unknown or invalid
/// handle IDs fail explicitly (`ierr = -1`) instead of indexing invalid state.
#[derive(Debug, Default)]
pub struct BinaryRegistry {
    next_id: usize,
    entries: BTreeMap<usize, BinarySystem>,
}

impl BinaryRegistry {
    /// Creates an empty binary-system registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_id: 1,
            entries: BTreeMap::new(),
        }
    }

    /// Registers `sys` and returns its positive 1-based `binary_id`.
    pub fn insert(&mut self, sys: BinarySystem) -> usize {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.entries.insert(id, sys);
        id
    }

    /// Looks up immutable `BinarySystem` by `binary_id` (`binary_ptr`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] with `ierr = -1` if `binary_id` is invalid.
    pub fn binary_ptr(
        &self,
        binary_id: usize,
    ) -> Result<&BinarySystem, StarError> {
        self.entries.get(&binary_id).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "failed in binary_ptr (ierr = -1): invalid binary_id={binary_id}"
            ))
        })
    }

    /// Looks up mutable `BinarySystem` by `binary_id` (`binary_ptr`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] with `ierr = -1` if `binary_id` is invalid.
    pub fn binary_ptr_mut(
        &mut self,
        binary_id: usize,
    ) -> Result<&mut BinarySystem, StarError> {
        self.entries.get_mut(&binary_id).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "failed in binary_ptr (ierr = -1): invalid binary_id={binary_id}"
            ))
        })
    }

    /// Removes `binary_id` from the registry (`free_binary`).
    pub fn remove(&mut self, binary_id: usize) -> Option<BinarySystem> {
        self.entries.remove(&binary_id)
    }

    /// Handle-checked [`BinarySystem::set_ignore_rlof_flag`] (`binary_utils.f90:33-45`).
    pub fn set_ignore_rlof_flag_by_id(
        &mut self,
        binary_id: usize,
        flag: bool,
    ) -> Result<(), StarError> {
        self.binary_ptr_mut(binary_id)?.set_ignore_rlof_flag(flag);
        Ok(())
    }

    /// Handle-checked [`BinarySystem::set_point_mass_i`] (`binary_utils.f90:47-82`).
    pub fn set_point_mass_i_by_id(
        &mut self,
        binary_id: usize,
        new_point_mass_i: usize,
    ) -> Result<(), StarError> {
        self.binary_ptr_mut(binary_id)?
            .set_point_mass_i(new_point_mass_i)
    }

    /// Handle-checked [`BinarySystem::set_model_twins_flag`] (`binary_utils.f90:84-103`).
    pub fn set_model_twins_flag_by_id(
        &mut self,
        binary_id: usize,
        model_twins_flag: bool,
    ) -> Result<(), StarError> {
        self.binary_ptr_mut(binary_id)?
            .set_model_twins_flag(model_twins_flag)
    }

    /// Handle-checked [`BinarySystem::set_m1`] (`binary_utils.f90:105-124`).
    pub fn set_m1_by_id(
        &mut self,
        binary_id: usize,
        m1_msun: f64,
    ) -> Result<(), StarError> {
        self.binary_ptr_mut(binary_id)?.set_m1(m1_msun)
    }

    /// Handle-checked [`BinarySystem::set_m2`] (`binary_utils.f90:126-144`).
    pub fn set_m2_by_id(
        &mut self,
        binary_id: usize,
        m2_msun: f64,
    ) -> Result<(), StarError> {
        self.binary_ptr_mut(binary_id)?.set_m2(m2_msun)
    }

    /// Handle-checked [`BinarySystem::set_period_eccentricity`] (`binary_utils.f90:146-161`).
    pub fn set_period_eccentricity_by_id(
        &mut self,
        binary_id: usize,
        period_sec: f64,
        eccentricity: f64,
    ) -> Result<(), StarError> {
        self.binary_ptr_mut(binary_id)?
            .set_period_eccentricity(period_sec, eccentricity)
    }

    /// Handle-checked [`BinarySystem::set_separation_eccentricity`] (`binary_utils.f90:163-179`).
    pub fn set_separation_eccentricity_by_id(
        &mut self,
        binary_id: usize,
        separation_cm: f64,
        eccentricity: f64,
    ) -> Result<(), StarError> {
        self.binary_ptr_mut(binary_id)?
            .set_separation_eccentricity(separation_cm, eccentricity)
    }
}

impl BinarySystem {
    /// Returns the current accretor mass $M_a$ (g).
    #[must_use]
    pub fn accretor_mass_g(&self) -> f64 {
        match &self.companion {
            BinaryCompanion::PointMass { mass_g, .. } => *mass_g,
            BinaryCompanion::Star(s2) => s2.mstar,
        }
    }

    /// Returns the current accretor photospheric radius $R_a$ (cm).
    ///
    /// # Errors
    /// Returns [`StarError`] if a stellar accretor's `photosphere` cache is empty.
    pub fn accretor_radius_cm(&self) -> Result<f64, StarError> {
        match &self.companion {
            BinaryCompanion::PointMass { .. } => Ok(0.0),
            BinaryCompanion::Star(s2) => star_photosphere_radius_cm(s2),
        }
    }

    /// Returns `[m(1), m(2)]` in grams ordered by star index (`1` and `2`).
    #[must_use]
    pub fn star_masses_g(&self) -> [f64; 2] {
        if self.donor_i == 1 {
            [self.donor.mstar, self.accretor_mass_g()]
        } else {
            [self.accretor_mass_g(), self.donor.mstar]
        }
    }

    /// Returns `[rl(1), rl(2)]` in cm ordered by star index (`1` and `2`).
    #[must_use]
    pub fn rl_by_star(&self) -> [f64; 2] {
        if self.donor_i == 1 {
            self.rl
        } else {
            [self.rl[1], self.rl[0]]
        }
    }

    /// Returns `[rl_relative_gap(1), rl_relative_gap(2)]` ordered by star index.
    #[must_use]
    pub fn rl_relative_gap_by_star(&self) -> [f64; 2] {
        if self.donor_i == 1 {
            self.rl_relative_gap
        } else {
            [self.rl_relative_gap[1], self.rl_relative_gap[0]]
        }
    }

    /// Returns a reference to star `idx` (`1` or `2`) when that component is an evolved star.
    #[must_use]
    pub fn star_ref(&self, idx: usize) -> Option<&StarModel> {
        if self.point_mass_i == idx {
            return None;
        }
        if self.donor_i == idx {
            Some(&self.donor)
        } else if let BinaryCompanion::Star(ref s2) = self.companion {
            Some(s2)
        } else {
            None
        }
    }

    /// Returns a mutable reference to star `idx` (`1` or `2`) when that component is an evolved star.
    pub fn star_mut(&mut self, idx: usize) -> Option<&mut StarModel> {
        if self.point_mass_i == idx {
            return None;
        }
        if self.donor_i == idx {
            Some(&mut self.donor)
        } else if let BinaryCompanion::Star(ref mut s2) = self.companion {
            Some(s2)
        } else {
            None
        }
    }

    /// Returns a reference to star slot `idx` (`1` or `2`), including a star
    /// converted into a compact point mass via [`Self::set_point_mass_i`]
    /// (`b% s1` / `b% s2` in `binary_utils.f90:67-82`).
    #[must_use]
    pub fn star_slot_ref(&self, idx: usize) -> Option<&StarModel> {
        if self.point_mass_i == idx {
            self.collapsed_star.as_deref()
        } else {
            self.star_ref(idx)
        }
    }

    /// Returns conserved spin-orbit quantity $J_{\mathrm{orb}} + S_1 + S_2 - J_{\mathrm{ext}}$.
    #[must_use]
    pub fn total_angular_momentum_conserved(&self) -> f64 {
        let s_d = eval_star_spin_j(&self.donor);
        let s_a = match &self.companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => eval_star_spin_j(s2),
        };
        self.angular_momentum_j + s_d + s_a - self.cumulative_j_ext
    }

    /// Updates `ignore_rlof_flag` (`binary_set_ignore_rlof_flag` in
    /// `binary_utils.f90:33-45`).
    pub fn set_ignore_rlof_flag(&mut self, flag: bool) {
        self.ignore_rlof_flag = flag;
    }

    /// Updates `eq_initial_bh_mass` in grams (`b% eq_initial_bh_mass`), keeping
    /// any active `PointMass` companion's `m_bh_zero_eq_g` synchronized.
    pub fn set_eq_initial_bh_mass(&mut self, eq_mass_g: f64) {
        self.eq_initial_bh_mass = eq_mass_g;
        if let BinaryCompanion::PointMass {
            ref mut m_bh_zero_eq_g,
            ..
        } = self.companion
        {
            *m_bh_zero_eq_g = eq_mass_g;
        }
    }

    /// Recomputes `angular_momentum_j`, `rl`, and `rl_relative_gap` from
    /// component masses, separation, and eccentricity, setting
    /// `ignore_hard_limits_this_step = true` (`set_angular_momentum_j` in
    /// `binary/private/binary_utils.f90:181-202`).
    pub fn set_angular_momentum_j(&mut self) -> Result<(), StarError> {
        let (m_d, m_a) = (self.donor.mstar, self.accretor_mass_g());
        let [m1, m2] = self.star_masses_g();
        self.angular_momentum_j =
            eval_j_orb(m1, m2, self.separation, self.eccentricity);
        let r_d = star_photosphere_radius_cm(&self.donor)?;
        let r_a = if self.point_mass_i == 2 && self.model_twins_flag {
            r_d
        } else {
            self.accretor_radius_cm()?
        };
        let (rl, gaps) = compute_rl_and_gaps(
            m_d,
            m_a,
            r_d,
            r_a,
            self.separation,
            self.eccentricity,
        );
        self.rl = rl;
        self.rl_relative_gap = gaps;
        self.ignore_hard_limits_this_step = true;
        self.refresh_binary_star_baselines()?;
        self.refresh_tidal_deformation_hooks(false)
    }

    /// Updates orbital period `period_sec` (s) and `eccentricity`, recomputing
    /// $a$ and delegating to [`Self::set_angular_momentum_j`]
    /// (`set_period_eccentricity` in `binary/private/binary_utils.f90:146-161`).
    pub fn set_period_eccentricity(
        &mut self,
        period_sec: f64,
        eccentricity: f64,
    ) -> Result<(), StarError> {
        let [m1, m2] = self.star_masses_g();
        self.eccentricity = eccentricity;
        self.period = period_sec;
        self.separation = separation_from_period(m1, m2, self.period);
        self.set_angular_momentum_j()
    }

    /// Updates orbital separation `separation_cm` (cm) and `eccentricity`,
    /// recomputing $P$ and delegating to [`Self::set_angular_momentum_j`]
    /// (`set_separation_eccentricity` in `binary/private/binary_utils.f90:163-179`).
    pub fn set_separation_eccentricity(
        &mut self,
        separation_cm: f64,
        eccentricity: f64,
    ) -> Result<(), StarError> {
        let [m1, m2] = self.star_masses_g();
        self.eccentricity = eccentricity;
        self.separation = separation_cm;
        self.period = period_from_separation(m1, m2, self.separation);
        self.set_angular_momentum_j()
    }

    /// Updates point-mass primary mass `m1_msun` ($M_\odot$) when `point_mass_i == 1`
    /// (`set_m1` in `binary/private/binary_utils.f90:105-124`).
    pub fn set_m1(&mut self, m1_msun: f64) -> Result<(), StarError> {
        if self.point_mass_i != 1 {
            return Err(StarError::InvalidInput(String::from(
                "set_m1 requires point_mass_i == 1",
            )));
        }
        if let BinaryCompanion::PointMass { ref mut mass_g, .. } =
            self.companion
        {
            *mass_g = m1_msun * MSUN;
        }
        // `binary_utils.f90:122`: `if (b% model_twins_flag) b% m(2) = m1`.
        if self.model_twins_flag && self.donor_i == 2 {
            self.donor.mstar = m1_msun;
        }
        self.set_separation_eccentricity(self.separation, self.eccentricity)
    }

    /// Updates point-mass secondary mass `m2_msun` ($M_\odot$) when `point_mass_i == 2`
    /// (`set_m2` in `binary/private/binary_utils.f90:126-144`).
    pub fn set_m2(&mut self, m2_msun: f64) -> Result<(), StarError> {
        if self.point_mass_i != 2 {
            return Err(StarError::InvalidInput(String::from(
                "set_m2 requires point_mass_i == 2",
            )));
        }
        if let BinaryCompanion::PointMass { ref mut mass_g, .. } =
            self.companion
        {
            *mass_g = m2_msun * MSUN;
        }
        self.set_separation_eccentricity(self.separation, self.eccentricity)
    }

    /// `b% have_star_2` (`binary/private/run_binary_support.f90:152-160`):
    /// `evolve_both_stars`, unless the job switches twin modelling on.
    /// `b% have_star_1` is always `.true.`.
    #[must_use]
    pub fn have_star_2(&self) -> bool {
        let c = &self.controls;
        c.evolve_both_stars
            && !((c.change_initial_model_twins_flag
                || c.change_model_twins_flag)
                && c.new_model_twins_flag)
    }

    /// Applies `&binary_job` `change_*` / `change_initial_*` overrides
    /// (`do_binary_job_controls_after` in `binary/private/run_binary_support.f90:894-1014`).
    pub fn apply_binary_job_controls_after(
        &mut self,
        restart: bool,
    ) -> Result<(), StarError> {
        let c = self.controls.get().clone();
        let mut changed = false;
        if (c.change_ignore_rlof_flag
            || (c.change_initial_ignore_rlof_flag && !restart))
            && c.new_ignore_rlof_flag != self.ignore_rlof_flag
        {
            self.set_ignore_rlof_flag(c.new_ignore_rlof_flag);
            changed = true;
        }
        if (c.change_model_twins_flag
            || (c.change_initial_model_twins_flag && !restart))
            && c.new_model_twins_flag != self.model_twins_flag
        {
            self.set_model_twins_flag(c.new_model_twins_flag)?;
            changed = true;
        }
        if (c.change_point_mass_i
            || (c.change_initial_point_mass_i && !restart))
            && usize::try_from(c.new_point_mass_i).unwrap_or(self.point_mass_i)
                != self.point_mass_i
        {
            let new_pm = usize::try_from(c.new_point_mass_i).map_err(|_| {
                StarError::InvalidInput(format!(
                    "invalid new_point_mass_i {}",
                    c.new_point_mass_i
                ))
            })?;
            self.set_point_mass_i(new_pm)?;
            changed = true;
        }
        if (c.change_m1 || (c.change_initial_m1 && !restart))
            // Reproduces `binary/private/run_binary_support.f90:945` verbatim
            // (`b% m(1) /= b% job% new_m1`, comparing grams with `Msun`; `#565`
            // under `#169`).
            && self.star_masses_g()[0] != c.new_m1
        {
            self.set_m1(c.new_m1)?;
            changed = true;
        }
        if (c.change_m2 || (c.change_initial_m2 && !restart))
            // Reproduces `binary/private/run_binary_support.f90:957` verbatim
            // (`b% m(2) /= b% job% new_m2`, comparing grams with `Msun`; `#565`
            // under `#169`).
            && self.star_masses_g()[1] != c.new_m2
        {
            self.set_m2(c.new_m2)?;
            changed = true;
        }
        if (c.change_period_eccentricity
            || (c.change_initial_period_eccentricity && !restart))
            && (self.period != c.new_period * SECDAY
                || self.eccentricity != c.new_eccentricity)
        {
            self.set_period_eccentricity(
                c.new_period * SECDAY,
                c.new_eccentricity,
            )?;
            changed = true;
        }
        if (c.change_separation_eccentricity
            || (c.change_initial_separation_eccentricity && !restart))
            && (self.separation != c.new_separation * RSUN
                || self.eccentricity != c.new_eccentricity)
        {
            self.set_separation_eccentricity(
                c.new_separation * RSUN,
                c.new_eccentricity,
            )?;
            changed = true;
        }
        if changed {
            // `binary/private/run_binary_support.f90:995-1012` and
            // `binary/private/binary_evolve.f90:501-570` (`binary_finish_step`):
            // reset `generations = 0` on active stars and the binary so a
            // step-1 retry preserves job overrides without mutating stellar
            // `*_start`/`*_old` arrays or baselines. `BinarySystem` captures
            // its `"old"` snapshot at step entry (`system_step.rs`), and
            // `doing_first_model_of_run` / unchanged `mtransfer_rate` leaves
            // `change_factor` unchanged here.
            if self.point_mass_i != self.donor_i {
                self.donor.generations = 0;
            }
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.generations = 0;
            }
            self.generations = 0;
            self.env_old_by_star = self.env_by_star;
            self.refresh_binary_star_baselines()?;
        }
        Ok(())
    }

    /// Dynamically converts star `new_point_mass_i` (`1` or `2`) into a compact
    /// point mass (`set_point_mass_i` in `binary_utils.f90:47-82`).
    pub fn set_point_mass_i(
        &mut self,
        new_point_mass_i: usize,
    ) -> Result<(), StarError> {
        if new_point_mass_i == self.point_mass_i {
            return Ok(());
        }
        if new_point_mass_i == 0 || new_point_mass_i > 2 {
            return Err(StarError::InvalidInput(format!(
                "set_point_mass_i requires 1 or 2, got {new_point_mass_i}"
            )));
        }
        if self.point_mass_i != 0 {
            return Err(StarError::InvalidInput(format!(
                "cannot set point_mass_i={new_point_mass_i} when star {} is already a point mass",
                self.point_mass_i
            )));
        }
        // `binary/private/binary_evolve.f90:142-150`: once `point_mass_i /= 0`
        // is active, clamp `initial_bh_spin` in place to `[0, 1]` before
        // computing `eq_initial_bh_mass`.
        let old_spin = self.controls.initial_bh_spin;
        if let Some((site_id, mesa_ref, clamped)) = if old_spin < 0.0 {
            Some((
                "binary_evolve:initial_bh_spin:l145",
                "binary/private/binary_evolve.f90:145",
                0.0,
            ))
        } else if old_spin > 1.0 {
            Some((
                "binary_evolve:initial_bh_spin:l148",
                "binary/private/binary_evolve.f90:148",
                1.0,
            ))
        } else {
            None
        } {
            let mn = i64::try_from(self.model_number).ok();
            self.controls.apply_internal_write(
                WriteRecord {
                    kind: WriteKind::MesaInternalWrite,
                    namelist: "binary_controls",
                    key: "initial_bh_spin",
                    subscript: None,
                    old_value: Some(ProvenanceValue::float(old_spin)),
                    value: ProvenanceValue::float(clamped),
                    model_number: mn,
                    source: SourceLocation::new(
                        mesa_ref,
                        None,
                        "binary_controls",
                    ),
                    reason: None,
                    actor: None,
                    site_id: Some(site_id),
                },
                |ctrl| {
                    let _ = ctrl.clamp_initial_bh_spin();
                },
            );
        }
        let pm_mass = self.star_masses_g()[new_point_mass_i - 1];
        let m_bh_eq =
            bh_initial_equatorial_mass(pm_mass, self.controls.initial_bh_spin);
        let is_bh = self.controls.use_radiation_corrected_transfer_rate;
        let pm = BinaryCompanion::PointMass {
            mass_g: pm_mass,
            m_bh_zero_eq_g: m_bh_eq,
            is_black_hole: is_bh,
        };
        if self.donor_i == new_point_mass_i {
            if let BinaryCompanion::Star(other_star) =
                std::mem::replace(&mut self.companion, pm)
            {
                let old_donor = std::mem::replace(&mut self.donor, *other_star);
                self.collapsed_star = Some(Box::new(old_donor));
            }
            self.donor_i = 3 - new_point_mass_i;
            // Upstream's `rl`, `rl_relative_gap` and their `_old` copies are
            // indexed by star; these are kept in donor/accretor order, so they
            // follow the change of donor.
            self.rl.swap(0, 1);
            self.rl_relative_gap.swap(0, 1);
            self.init_rl_relative_gap_old.swap(0, 1);
            self.mtransfer_rate = 0.0;
            self.change_factor = self.controls.max_change_factor;
        } else if let BinaryCompanion::Star(old_comp) =
            std::mem::replace(&mut self.companion, pm)
        {
            self.collapsed_star = Some(old_comp);
        }
        self.point_mass_i = new_point_mass_i;
        self.eq_initial_bh_mass = m_bh_eq;
        self.last_termination_reason = None;
        // `set_point_mass_i` (`binary_utils.f90:47-82`) leaves `b% rl` and
        // `b% rl_relative_gap` as they are; the next step's update recomputes
        // them, so the history of the conversion step still shows the stored
        // values (`binary_history.f90:555-558`).
        self.refresh_binary_star_baselines()?;
        self.refresh_tidal_deformation_hooks(false)?;
        Ok(())
    }

    /// Checks whether the companion star overfills its Roche lobe more deeply
    /// than the current donor and swaps donor/accretor roles (`binary_evolve.f90:210-255`).
    pub fn check_donor_switch(
        &mut self,
        keep_donor_fixed: bool,
    ) -> Result<bool, StarError> {
        if keep_donor_fixed
            || self.point_mass_i != 0
            || self.rl_relative_gap[1] <= self.rl_relative_gap[0]
        {
            return Ok(false);
        }
        self.swap_donor_and_accretor()
    }

    pub(crate) fn swap_donor_and_accretor(
        &mut self,
    ) -> Result<bool, StarError> {
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            if self.controls.report_rlo_solver_progress {
                println!(" switching donor");
            }
            std::mem::swap(&mut self.donor, s2);
            self.donor_i = 3 - self.donor_i;
            self.rl.swap(0, 1);
            self.rl_relative_gap.swap(0, 1);
            self.init_rl_relative_gap_old.swap(0, 1);
            self.refresh_tidal_deformation_hooks(false)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Upstream's `rl_relative_gap_old` at the start of a step, in
    /// `[donor, accretor]` order (see [`BinarySystem::init_rl_relative_gap_old`]).
    pub(crate) fn rl_relative_gap_old_at_step_start(&self) -> [f64; 2] {
        if self.doing_first_model_of_run {
            self.init_rl_relative_gap_old
        } else {
            self.rl_relative_gap
        }
    }

    /// Evaluates `set_donor_star` (`binary/private/binary_evolve.f90:208-255`),
    /// honoring `keep_donor_fixed` before any positive-rate flip and matching
    /// `"roche_lobe"` -> `mtransfer_rate > 0` -> `"contact"` precedence (`#839`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if a donor switch is triggered while
    /// `point_mass_i != 0` (preventing null-companion dereference, `#169`), or
    /// propagates [`StarError`] from refreshing tidal hooks after swapping.
    #[doc(hidden)]
    pub fn set_donor_star(
        &mut self,
        solver: Option<&mut ImplicitMdotSolver>,
    ) -> Result<bool, StarError> {
        let is_contact =
            self.controls.mdot_scheme.eq_ignore_ascii_case("contact");
        if self.controls.keep_donor_fixed && !is_contact {
            return Ok(false);
        }
        let gap_old = self.rl_relative_gap_old_at_step_start();
        let small_mdot = (self.mtransfer_rate / (MSUN / SECYER)).abs()
            < self.controls.mdot_limit_donor_switch;
        let tol = self.controls.implicit_scheme_tolerance;
        let mut switch_donor = false;
        if self.controls.mdot_scheme.eq_ignore_ascii_case("roche_lobe")
            && small_mdot
            && gap_old[1] > gap_old[0]
        {
            switch_donor = true;
        } else if self.mtransfer_rate > 0.0 {
            switch_donor = true;
            self.mtransfer_rate = -self.mtransfer_rate;
            if let Some(s) = solver {
                s.flip_for_contact_donor_switch();
            }
        } else if is_contact
            && gap_old[1] > gap_old[0]
            && gap_old[1] < -tol
            && gap_old[0] < -tol
            && small_mdot
        {
            switch_donor = true;
        }
        if !switch_donor {
            return Ok(false);
        }
        if self.point_mass_i != 0 {
            return Err(StarError::InvalidInput(format!(
                "set_donor_star attempted to switch donor onto a point-mass \
                 component (point_mass_i={}; binary/private/binary_evolve.f90:241-253)",
                self.point_mass_i
            )));
        }
        self.swap_donor_and_accretor()
    }

    pub(crate) fn maybe_switch_donor_at_step_start(
        &mut self,
    ) -> Result<(), StarError> {
        let _ = self.set_donor_star(None)?;
        Ok(())
    }
}
