// SPDX-License-Identifier: GPL-3.0-or-later
//! Constructors, startup baseline synchronization, tidal hook refresh, and
//! evolutionary stage `varcontrol` selector for [`BinarySystem`]
//! (`run_binary_support.f90`, `binary_evolve.f90`, `binary_timestep.f90`).

use spyres_const::{MSUN, RSUN, SECDAY, SECYER};
use spyres_star::{
    center_avg_x_by_name, eval_total_energy_integrals, set_hydro_vars,
    snapshot_step_history_old, BinaryOtherTorqueHandle, StarError, StarModel,
};

use crate::inlist::controls::BinaryInlistControls;
use crate::physics::ce::BinaryCeState;
use crate::physics::edd_wind::bh_initial_equatorial_mass;
use crate::physics::orbit::{
    eval_j_orb, period_from_separation, separation_from_period,
};
use crate::physics::roche_deformation::BinaryTidalDeformationHook;
use crate::step::e2e::apply_binary_controls_to_star;
use crate::system::edot::EdotBreakdown;
use crate::system::jdot::{star_photosphere_radius_cm, JdotBreakdown};
use crate::system::rlof::CoupledMdotAccounting;
use crate::system::system::{
    compute_rl_and_gaps, BinaryCompanion, BinaryStepCounters, BinarySystem,
    BinaryTorqueScratch,
};
use crate::system::tides::{
    apply_initial_orbit_sync, BinarySpinOrbitTorqueHook, BinaryTidesOtherHandle,
};

pub(crate) fn prep_and_settle_binary_star(
    star: &mut StarModel,
) -> Result<(), StarError> {
    // No rotation update here: upstream's only one at this point is
    // `star_relax_uniform_omega(.., 2*pi/period, ..)` under
    // `do_initial_orbit_sync_N .and. .not. doing_restart`
    // (`binary/private/run_binary_support.f90:319-339`), which SPYRES
    // performs in `apply_initial_orbit_sync` (`system_jdot.rs`).

    star.mstar_start = star.mstar;
    star.mstar_old = star.mstar;
    // So the variables are refreshed without `set_rotation_info`: with a
    // tidal deformation hook it would move `i_rot` and `omega`.
    spyres_star::hydro::vars::set_hydro_vars_keep_rotation_info(star)?;

    let etot = eval_total_energy_integrals(star).5;
    star.aux.total_energy = etot;
    star.aux.cumulative_energy_error = 0.0;
    snapshot_step_history_old(star);
    star.aux.step_hist.total_energy_old = etot;
    star.aux.step_hist.total_energy_end = etot;
    star.aux.step_hist.error_in_energy_conservation = 0.0;
    star.aux.step_hist.cumulative_energy_error_old = 0.0;
    star.save_start_values()?;
    star.save_old_values();
    Ok(())
}

impl BinarySystem {
    /// Sets the stars' `varcontrol_target` for the current evolutionary phase,
    /// the last block of `binary_pick_next_timestep`
    /// (`binary/private/binary_timestep.f90:287-317`). `center_h1` is
    /// `s% center_h1`, the central average set by `do_report`
    /// (`star/private/report.f90:259`, `center_avg_x`).
    pub(crate) fn update_stage_varcontrol(&mut self) -> Result<(), StarError> {
        let c = &self.controls;
        let two_stars = self.point_mass_i == 0;
        let donor_h1 = center_avg_x_by_name(&self.donor, "h1")?;
        if self.mtransfer_rate.abs() / MSUN * SECYER > 1.0e-20 {
            let vc = if donor_h1 > 1.0e-12 && c.varcontrol_case_a > 0.0 {
                Some(c.varcontrol_case_a)
            } else if donor_h1 < 1.0e-12 && c.varcontrol_case_b > 0.0 {
                Some(c.varcontrol_case_b)
            } else {
                None
            };
            if let Some(vc) = vc {
                self.donor.controls.varcontrol_target = vc;
                if two_stars {
                    if let BinaryCompanion::Star(ref mut s2) = self.companion {
                        s2.controls.varcontrol_target = vc;
                    }
                }
            }
        } else {
            let (vc_ms, vc_post_ms) = (c.varcontrol_ms, c.varcontrol_post_ms);
            if donor_h1 > 1.0e-12 {
                if vc_ms > 0.0 {
                    self.donor.controls.varcontrol_target = vc_ms;
                }
            } else if vc_post_ms > 0.0 {
                self.donor.controls.varcontrol_target = vc_post_ms;
            }
            if two_stars {
                if let BinaryCompanion::Star(ref mut s2) = self.companion {
                    if center_avg_x_by_name(s2, "h1")? > 1.0e-12 {
                        if vc_ms > 0.0 {
                            s2.controls.varcontrol_target = vc_ms;
                        }
                    } else if vc_post_ms > 0.0 {
                        s2.controls.varcontrol_target = vc_post_ms;
                    }
                }
            }
        }
        Ok(())
    }
}

impl BinarySystem {
    /// Constructs a new `BinarySystem` with a donor `StarModel` and a point-mass companion.
    #[must_use]
    pub fn new_point_mass(
        donor: StarModel,
        companion_mass_msun: f64,
        initial_period_days: f64,
        eccentricity: f64,
        is_black_hole: bool,
        initial_bh_spin: f64,
    ) -> Self {
        // Explicit Fortran two-branch clip (`binary/private/binary_evolve.f90:144-150`)
        // preserves IEEE NaN without `.clamp()`.
        #[allow(clippy::manual_clamp)]
        let clamped_bh_spin = if initial_bh_spin < 0.0 {
            0.0
        } else if initial_bh_spin > 1.0 {
            1.0
        } else {
            initial_bh_spin
        };
        let ctrl = BinaryInlistControls {
            m1_msun: donor.mstar / MSUN,
            m2_msun: companion_mass_msun,
            initial_period_in_days: initial_period_days,
            initial_eccentricity: eccentricity,
            initial_bh_spin: clamped_bh_spin,
            use_radiation_corrected_transfer_rate: is_black_hole,
            limit_retention_by_mdot_edd: is_black_hole,
            mdot_scheme: String::from("roche_lobe"),
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        Self::from_controls_point_mass(donor, ctrl)
            .expect("valid BinarySystem::new_point_mass")
    }

    /// Constructs a new `BinarySystem` with two evolved `StarModel` instances.
    #[must_use]
    pub fn new_two_stars(
        donor: StarModel,
        accretor: StarModel,
        initial_period_days: f64,
        eccentricity: f64,
    ) -> Self {
        let ctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: donor.mstar / MSUN,
            m2_msun: accretor.mstar / MSUN,
            initial_period_in_days: initial_period_days,
            initial_eccentricity: eccentricity,
            mdot_scheme: String::from("roche_lobe"),
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        Self::from_controls_two_stars(donor, accretor, ctrl)
            .expect("valid BinarySystem::new_two_stars")
    }

    /// Constructs a `Donor + PointMass` [`BinarySystem`] from [`BinaryInlistControls`],
    /// honoring `initial_separation_in_rsuns` whenever `initial_period_in_days <= 0`.
    pub fn from_controls_point_mass(
        donor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_point_mass_with_job(donor, controls, true)
    }

    pub(crate) fn from_controls_point_mass_before_startup(
        donor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_point_mass_with_job(donor, controls, false)
    }

    fn from_controls_point_mass_with_job(
        donor: StarModel,
        controls: BinaryInlistControls,
        apply_job_controls: bool,
    ) -> Result<Self, StarError> {
        let m2 = controls.m2_msun * MSUN;
        let m_bh_eq = bh_initial_equatorial_mass(m2, controls.initial_bh_spin);
        let companion = BinaryCompanion::PointMass {
            mass_g: m2,
            m_bh_zero_eq_g: m_bh_eq,
            is_black_hole: controls.use_radiation_corrected_transfer_rate,
        };
        Self::from_controls_inner(
            donor,
            companion,
            2,
            1,
            controls,
            apply_job_controls,
        )
    }

    /// Constructs a two-star [`BinarySystem`] from [`BinaryInlistControls`].
    pub fn from_controls_two_stars(
        donor: StarModel,
        accretor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_inner(
            donor,
            BinaryCompanion::Star(Box::new(accretor)),
            0,
            1,
            controls,
            true,
        )
    }

    pub(crate) fn from_controls_two_stars_before_startup(
        donor: StarModel,
        accretor: StarModel,
        controls: BinaryInlistControls,
    ) -> Result<Self, StarError> {
        Self::from_controls_inner(
            donor,
            BinaryCompanion::Star(Box::new(accretor)),
            0,
            1,
            controls,
            false,
        )
    }

    fn from_controls_inner(
        mut donor: StarModel,
        mut companion: BinaryCompanion,
        point_mass_i: usize,
        donor_i: usize,
        controls: BinaryInlistControls,
        apply_job_controls: bool,
    ) -> Result<Self, StarError> {
        spyres_math::math_init();
        let m_d = donor.mstar;
        let m_a = match &companion {
            BinaryCompanion::PointMass { mass_g, .. } => *mass_g,
            BinaryCompanion::Star(s2) => s2.mstar,
        };
        // `binary/private/binary_evolve.f90:106-118, 331-335`: initial orbit
        // uses `initial_eccentricity` directly; `[min_eccentricity,
        // max_eccentricity]` clamping runs inside `binary_evolve_step` after
        // `edot`.
        let eccentricity = controls.initial_eccentricity;
        let (separation, period) = if controls.initial_period_in_days > 0.0 {
            let p = controls.initial_period_in_days * SECDAY;
            (separation_from_period(m_d, m_a, p), p)
        } else {
            let a = controls.initial_separation_in_rsuns * RSUN;
            (a, period_from_separation(m_d, m_a, a))
        };

        let r_a_init = match &companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => s2.r[0],
        };
        let (rl_init, _) = compute_rl_and_gaps(
            m_d,
            m_a,
            donor.r[0],
            r_a_init,
            separation,
            eccentricity,
        );
        // `run_binary_support.f90:269-275, 319-339`: attach `use_tidal_deformation`
        // before `do_initial_orbit_sync_{1,2}` (`star_relax_uniform_omega`) so
        // Roche `FP_rot`, `FT_rot`, and `i_rot` are active during initial sync.
        if controls.use_tidal_deformation {
            let (m1_fb, m2_fb) = if donor_i == 1 {
                (controls.m1_msun, controls.m2_msun)
            } else {
                (controls.m2_msun, controls.m1_msun)
            };
            donor.aux.tidal_deformation =
                Some(BinaryTidalDeformationHook::new_handle_with_fallbacks(
                    m_d,
                    m_a,
                    separation,
                    rl_init[0],
                    period,
                    m1_fb,
                    m2_fb,
                    controls.initial_period_in_days,
                    controls.f_sync_switch_from_rot_defor,
                    controls.f_sync_switch_width,
                    controls.f_sync_switch_lim,
                )?);
            if let BinaryCompanion::Star(ref mut s2) = companion {
                s2.aux.tidal_deformation = Some(
                    BinaryTidalDeformationHook::new_handle_with_fallbacks(
                        m_a,
                        m_d,
                        separation,
                        rl_init[1],
                        period,
                        m2_fb,
                        m1_fb,
                        controls.initial_period_in_days,
                        controls.f_sync_switch_from_rot_defor,
                        controls.f_sync_switch_width,
                        controls.f_sync_switch_lim,
                    )?,
                );
            }
        }
        // `binarydata_init` (`binary/private/binary_evolve.f90:58-68, 185`)
        // runs before the initial orbit sync and ends with
        // `binary_finish_step`, so the first step's `rl_relative_gap_old` uses
        // the photosphere radii at this point.
        let init_rl_relative_gap_old = {
            let r_a0 = match &companion {
                BinaryCompanion::PointMass { .. } => 0.0,
                BinaryCompanion::Star(s2) => star_photosphere_radius_cm(s2)?,
            };
            compute_rl_and_gaps(
                m_d,
                m_a,
                star_photosphere_radius_cm(&donor)?,
                r_a0,
                separation,
                eccentricity,
            )
            .1
        };
        if controls.do_initial_orbit_sync_1 && point_mass_i != 1 {
            apply_initial_orbit_sync(&mut donor, period)?;
        }
        if controls.do_initial_orbit_sync_2 && point_mass_i != 2 {
            if let BinaryCompanion::Star(ref mut s2) = companion {
                // `star_relax_uniform_omega(b% s2% id, ..)`
                // (`run_binary_support.f90:330-334`): the relax runs as star
                // 2, whose step-dump records carry id 2.
                spyres_star::io::stepdump::with_star_id(2, || {
                    apply_initial_orbit_sync(s2, period)
                })?;
            }
        }
        prep_and_settle_binary_star(&mut donor)?;
        if let BinaryCompanion::Star(ref mut s2) = companion {
            prep_and_settle_binary_star(s2)?;
        }

        let j_orb = eval_j_orb(m_d, m_a, separation, eccentricity);
        let r_a = match &companion {
            BinaryCompanion::PointMass { .. } => 0.0,
            BinaryCompanion::Star(s2) => star_photosphere_radius_cm(s2)?,
        };
        let (rl, rl_relative_gap) = compute_rl_and_gaps(
            m_d,
            m_a,
            star_photosphere_radius_cm(&donor)?,
            r_a,
            separation,
            eccentricity,
        );
        // `binary/private/binary_evolve.f90:137-138`: abort if
        // `is_bad(b% rl_relative_gap(1))` or `is_bad(b% rl_relative_gap(2))`.
        if !rl_relative_gap[0].is_finite() || !rl_relative_gap[1].is_finite() {
            return Err(StarError::InvalidInput(format!(
                "binarydata_init: invalid rl_relative_gap {rl_relative_gap:?}"
            )));
        }

        let eq_bh_init = match &companion {
            BinaryCompanion::PointMass { m_bh_zero_eq_g, .. } => {
                *m_bh_zero_eq_g
            }
            BinaryCompanion::Star(_) => 0.0,
        };
        // `binary/private/binary_evolve.f90:74-87`: evolved stars record
        // `s% mstar / Msun`, whereas a point mass reads `b% m1` / `b% m2`
        // directly in solar masses without multiplying and dividing by `Msun`
        // (which shifts values like `1.4` by 1 ULP to `1.3999999999999997`).
        let init_mass_1 = if point_mass_i == 1 {
            controls.m1_msun
        } else if donor_i == 1 {
            donor.mstar / MSUN
        } else {
            m_a / MSUN
        };
        let init_mass_2 = if point_mass_i == 2 {
            // `binary_evolve.f90:81-86` reads `b% model_twins_flag`, which is
            // still `.false.` here: `binary_info` is static storage and
            // `set_model_twins_flag` runs later, in
            // `do_binary_job_controls_after`
            // (`binary/private/run_binary_support.f90:349, 919-922`).
            controls.m2_msun
        } else if donor_i == 2 {
            donor.mstar / MSUN
        } else {
            m_a / MSUN
        };
        let init_masses_msun = [init_mass_1, init_mass_2];
        let mut sys = Self {
            donor,
            companion,
            separation,
            period,
            eccentricity,
            angular_momentum_j: j_orb,
            rl,
            rl_relative_gap,
            init_rl_relative_gap_old,
            mtransfer_rate: 0.0,
            step_mtransfer_rate: 0.0,
            initial_mass_msun: init_masses_msun,
            initial_binary_period_sec: period,
            jdot: 0.0,
            binary_age_yr: 0.0,
            model_number: 0,
            generations: 0,
            doing_first_model_of_run: true,
            max_timestep_sec: 1.0e99,
            dt_why_reason: 0,
            dt_why_str_binary: String::new(),
            ce_flag: false,
            mass_transfer_alpha: controls.mass_transfer_alpha,
            mass_transfer_beta: controls.mass_transfer_beta,
            mass_transfer_delta: controls.mass_transfer_delta,
            mass_transfer_gamma: controls.mass_transfer_gamma,
            use_implicit_rlof: controls.max_tries_to_achieve > 0
                && controls.implicit_scheme_tolerance > 0.0,
            change_factor: controls.initial_change_factor,
            env_by_star: [0.0; 2],
            env_old_by_star: [0.0; 2],
            xtra_old: crate::system::photo_mesa_build::BinaryXtra::default(),
            implicit_function_lo_hi: [None; 2],
            controls,
            point_mass_i,
            donor_i,
            ignore_rlof_flag: false,
            model_twins_flag: false,
            fixed_xfer_fraction: 0.0,
            eq_initial_bh_mass: eq_bh_init,
            // `binarydata_init` calls `set_{period,separation}_eccentricity` ->
            // `set_angular_momentum_j` (`binary_utils.f90:200`), which sets
            // `ignore_hard_limits_this_step = .true.` for the first step.
            ignore_hard_limits_this_step: true,
            have_to_reduce_timestep_due_to_j: false,
            donor_started_implicit_wind: false,
            t_sync: [0.0; 2],
            using_jdot_mb: [false; 2],
            cumulative_j_ext: 0.0,
            last_mdot: CoupledMdotAccounting::default(),
            last_jdot: JdotBreakdown::default(),
            last_edot: EdotBreakdown::default(),
            last_termination_reason: None,
            counters: BinaryStepCounters::default(),
            collapsed_star: None,
            star_b_m_g: [0.0; 2],
            star_b_r_cm: [0.0; 2],
            star_b_omega_avg_surf: [0.0; 2],
            min_binary_separation: 0.0,
            tide_sync_scratch: BinaryTorqueScratch::default(),
            other_tides: BinaryTidesOtherHandle::default(),
            ce: BinaryCeState::default(),
            history_column_specs: None,
        };
        if apply_job_controls {
            sys.apply_binary_job_controls_after(false)?;
        }
        apply_binary_controls_to_star(
            &mut sys.donor,
            sys.controls.photo_digits,
        );
        if let BinaryCompanion::Star(ref mut s2) = sys.companion {
            apply_binary_controls_to_star(s2, sys.controls.photo_digits);
        }
        sys.refresh_binary_star_baselines()?;
        sys.refresh_tidal_deformation_hooks(false)?;
        // `binary/private/binary_evolve.f90:172`.
        sys.min_binary_separation = sys.separation;
        Ok(sys)
    }

    /// Captures the start-of-step `b% m`, `b% r`, and prior `s% omega_avg_surf`
    /// snapshots (`binary_evolve.f90:92-97, 275-296`, `report.f90:211`).
    #[doc(hidden)]
    pub fn refresh_binary_star_baselines(&mut self) -> Result<(), StarError> {
        let masses = self.star_masses_g();
        for idx in 1..=2 {
            let slot = idx - 1;
            let (r_cm, om_surf) = if let Some(star) = self.star_ref(idx) {
                (
                    star_photosphere_radius_cm(star)?,
                    star.aux.surf_avg_rot.omega,
                )
            } else if idx == 2 && self.model_twins_flag {
                // `binary_evolve.f90:101-103, 294-296`: twin star 2 mirrors star 1 radius.
                (self.star_b_r_cm[0], 0.0)
            } else {
                (0.0, 0.0)
            };
            self.star_b_m_g[slot] = masses[slot];
            self.star_b_r_cm[slot] = r_cm;
            self.star_b_omega_avg_surf[slot] = om_surf;
        }
        Ok(())
    }

    /// Returns stored component photospheric radii `[b% r(1), b% r(2)]` (cm).
    #[must_use]
    pub(crate) const fn star_b_r_cm(&self) -> [f64; 2] {
        self.star_b_r_cm
    }

    /// Attaches or updates the `use_tidal_deformation` Roche-potential hooks and
    /// `binary_other_torque` spin-orbit tidal hooks on active stellar components
    /// (`run_binary_support.f90:266-277`).
    pub fn refresh_tidal_deformation_hooks(
        &mut self,
        recompute_hydro: bool,
    ) -> Result<(), StarError> {
        if self.controls.use_tidal_deformation {
            let m_d = self.donor.mstar;
            let m_a = self.accretor_mass_g();
            let (m_d_fb, m_a_fb) = if self.donor_i == 1 {
                (self.controls.m1_msun, self.controls.m2_msun)
            } else {
                (self.controls.m2_msun, self.controls.m1_msun)
            };
            self.donor.aux.tidal_deformation =
                Some(BinaryTidalDeformationHook::new_handle_with_fallbacks(
                    m_d,
                    m_a,
                    self.separation,
                    self.rl[0],
                    self.period,
                    m_d_fb,
                    m_a_fb,
                    self.controls.initial_period_in_days,
                    self.controls.f_sync_switch_from_rot_defor,
                    self.controls.f_sync_switch_width,
                    self.controls.f_sync_switch_lim,
                )?);
            if recompute_hydro {
                set_hydro_vars(&mut self.donor, false, false)?;
                self.donor.save_start_values()?;
                self.donor.save_old_values();
            }
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.aux.tidal_deformation = Some(
                    BinaryTidalDeformationHook::new_handle_with_fallbacks(
                        m_a,
                        m_d,
                        self.separation,
                        self.rl[1],
                        self.period,
                        m_a_fb,
                        m_d_fb,
                        self.controls.initial_period_in_days,
                        self.controls.f_sync_switch_from_rot_defor,
                        self.controls.f_sync_switch_width,
                        self.controls.f_sync_switch_lim,
                    )?,
                );
                if recompute_hydro {
                    set_hydro_vars(s2, false, false)?;
                    s2.save_start_values()?;
                    s2.save_old_values();
                }
            }
        } else {
            self.donor.aux.tidal_deformation = None;
            if let BinaryCompanion::Star(ref mut s2) = self.companion {
                s2.aux.tidal_deformation = None;
            }
        }

        let (st_1, sm_1, ft_1) = (
            self.controls.sync_type_1.clone(),
            self.controls.sync_mode_1.clone(),
            self.controls.ftid_1,
        );
        let (st_2, sm_2, ft_2) = (
            self.controls.sync_type_2.clone(),
            self.controls.sync_mode_2.clone(),
            self.controls.ftid_2,
        );
        let make_torque_hook = |star_idx: usize, rl_cm: f64| {
            let slot = star_idx - 1;
            let other_slot = 1 - slot;
            let is_star_1 = self.point_mass_i != 1 && star_idx == 1;
            let (sync_type, sync_mode, f_tid) = if is_star_1 {
                (st_1.clone(), sm_1.clone(), ft_1)
            } else {
                (st_2.clone(), sm_2.clone(), ft_2)
            };
            BinaryOtherTorqueHandle::new(BinarySpinOrbitTorqueHook {
                do_tidal_sync: self.controls.do_tidal_sync,
                doing_first_model_of_run: self.doing_first_model_of_run,
                is_star_1,
                is_donor: star_idx == self.donor_i,
                model_twins_flag: self.model_twins_flag,
                separation: self.separation,
                period: self.period,
                eccentricity: self.eccentricity,
                rlr: rl_cm,
                m_star: self.star_b_m_g[slot],
                m_companion: self.star_b_m_g[other_slot],
                r_phot: self.star_b_r_cm[slot],
                omega_avg_surf: self.star_b_omega_avg_surf[slot],
                f_tid,
                sync_type,
                sync_mode,
                tidal_reduction: self.controls.tidal_reduction,
                t_sync_cells: self.tide_sync_scratch.0.clone(),
                use_other_tsync: self.controls.use_other_tsync,
                use_other_sync_spin_to_orbit: self
                    .controls
                    .use_other_sync_spin_to_orbit,
                other: self.other_tides.clone(),
            })
        };
        self.donor.aux.binary_other_torque =
            Some(make_torque_hook(self.donor_i, self.rl[0]));
        if let BinaryCompanion::Star(ref mut s2) = self.companion {
            s2.aux.binary_other_torque =
                Some(make_torque_hook(3 - self.donor_i, self.rl[1]));
        }
        Ok(())
    }
}
