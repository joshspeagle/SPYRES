// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the five custom `binary/test_suite/*` extras handlers
//! (`#1834`), ported from `tests/case_extras/binary_extras.py`:
//! - `binary/double_bh`
//! - `binary/jdot_gr_check`
//! - `binary/jdot_ls_check`
//! - `binary/jdot_ml_check`
//! - `binary/wind_fed_bhhmxb`

use std::cell::Cell;

use spyres_binary::{
    BinaryExtras, BinaryExtrasAction, BinarySystem, BinaryXtra,
};
use spyres_const::{
    CLIGHT, L_SUN, M_SUN, PI, RSUN, SECDAY, SECYER, STANDARD_CGRAV,
};
use spyres_math::{exp10, log10, pow};
use spyres_schema::provenance::ProvenanceValue;
use spyres_star::{
    center_avg_x_by_name, compute_power_categories, surface_avg_x_by_name,
    StarError, StarModel,
};

// Exact IEEE-754 single-precision literals (`1 + 1e-10`, `1e-10`, `1e-15`)
// promoted to `f64` at lines 183, 201, 214, and 221 of
// `binary/test_suite/wind_fed_bhhmxb/src/run_binary_extras.f90`.
const REAL4_1E_MINUS_10: f64 = 1.0e-10_f32 as f64;
const REAL4_1E_MINUS_15: f64 = 1.0e-15_f32 as f64;
const REAL4_1_PLUS_1E_MINUS_10: f64 = (1.0_f32 + 1.0e-10_f32) as f64;

#[inline]
fn fdiv(num: f64, den: f64) -> f64 {
    num / den
}

fn map_by_star(donor_i: usize, pair: [f64; 2]) -> [f64; 2] {
    if donor_i == 1 {
        pair
    } else {
        [pair[1], pair[0]]
    }
}

fn surface_cell_iso_frac(
    star: &StarModel,
    iso_name: &str,
) -> Result<f64, StarError> {
    if star.nz == 0 {
        return Err(StarError::InvalidInput(format!(
            "double_bh other_wind: nz == 0 while reading '{iso_name}' \
             from surface cell"
        )));
    }
    let idx = star
        .iso_names
        .iter()
        .position(|name| name.eq_ignore_ascii_case(iso_name))
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "double_bh other_wind: isotope '{iso_name}' missing from net"
            ))
        })?;
    star.xa
        .get(..star.species)
        .and_then(|row| row.get(idx))
        .copied()
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "double_bh other_wind: surface cell xa shorter than slot {idx} \
                 for '{iso_name}'"
            ))
        })
}

/// Evaluates `brott_wind` from
/// `binary/test_suite/double_bh/src/run_star_extras.f90:55-206`, returning the
/// signed wind rate in $M_\odot\,\mathrm{yr^{-1}}$ (negative for mass loss).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `star.nz == 0`, `h1` or `he4` is
/// absent from the network, or the surface cell abundance vector is too short.
pub fn double_bh_brott_wind_msun_yr(
    star: &StarModel,
    ignore_rlof_flag: bool,
    l_surf: f64,
    m_surf: f64,
    r_surf: f64,
    t_surf: f64,
) -> Result<f64, StarError> {
    // `run_star_extras.f90:83-86` reads `s% xa(h1, 1)` and `s% xa(he4, 1)`
    // (outermost cell only) before checking `ignore_rlof_flag`.
    let xs = surface_cell_iso_frac(star, "h1")?;
    let _ys = surface_cell_iso_frac(star, "he4")?;
    if ignore_rlof_flag {
        return Ok(0.0);
    }
    let z_div_z_solar = star.controls.zbase / 0.017;
    let log_z = log10(z_div_z_solar);
    let teff_jump = 1.0e3 * (61.2 + 2.59 * (-13.636 + 0.889 * log_z));

    let alfa = if t_surf > 27_500.0 {
        1.0
    } else if t_surf < 22_500.0 {
        0.0
    } else {
        let dt = 100.0;
        if t_surf > teff_jump + dt {
            1.0
        } else if t_surf < teff_jump - dt {
            0.0
        } else {
            (t_surf - (teff_jump - dt)) / (2.0 * dt)
        }
    };

    let w1 = if alfa > 0.0 {
        let vinf_div_vesc = 2.6 * pow(z_div_z_solar, 0.13);
        let log_t = log10(t_surf / 4.0e4);
        let log_mdot = -6.697 + 2.194 * log10(l_surf / L_SUN / 1.0e5)
            - 1.313 * log10(m_surf / M_SUN / 30.0)
            - 1.226 * log10(vinf_div_vesc / 2.0)
            + 0.933 * log_t
            - 10.92 * (log_t * log_t)
            + 0.85 * log_z;
        exp10(log_mdot)
    } else {
        0.0
    };

    let w2 = if alfa < 1.0 {
        let vinf_div_vesc = 1.3 * pow(z_div_z_solar, 0.13);
        let log_mdot = -6.688 + 2.210 * log10(l_surf / L_SUN / 1.0e5)
            - 1.339 * log10(m_surf / M_SUN / 30.0)
            - 1.601 * log10(vinf_div_vesc / 2.0)
            + 1.07 * log10(t_surf / 2.0e4)
            + 0.85 * log_z;
        exp10(log_mdot)
    } else {
        0.0
    };

    let vink_wind = alfa * w1 + (1.0 - alfa) * w2;
    let nieu_wind = exp10(
        -14.02
            + 1.24 * log10(l_surf / L_SUN)
            + 0.16 * log10(m_surf / M_SUN)
            + 0.81 * log10(r_surf / RSUN)
            + 0.85 * log_z,
    );
    let hamann_wind =
        exp10(-11.95 + 1.5 * log10(l_surf / L_SUN) - 2.85 * xs + 0.85 * log_z)
            / 10.0;

    let w = if t_surf < teff_jump {
        vink_wind.max(nieu_wind)
    } else {
        let alfa_hi = if xs > 0.7 {
            1.0
        } else if xs > 0.4 && xs < 0.7 {
            (xs - 0.4) / 0.3
        } else {
            0.0
        };
        alfa_hi * vink_wind + (1.0 - alfa_hi) * hamann_wind
    };
    Ok(-w)
}

/// Brott et al. (2011) massive-star wind and evolutionary phase-transition
/// logic from `binary/test_suite/double_bh/src/run_binary_extras.f90:161-259`
/// and `run_star_extras.f90:55-206`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DoubleBhBinaryExtras;

impl DoubleBhBinaryExtras {
    /// Constructs a new [`DoubleBhBinaryExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BinaryExtras for DoubleBhBinaryExtras {
    fn other_wind_msun_yr(
        &mut self,
        star: &StarModel,
        _star_idx: usize,
        ignore_rlof_flag: bool,
    ) -> Result<Option<f64>, StarError> {
        if star.nz == 0 {
            return Err(StarError::InvalidInput(String::from(
                "double_bh other_wind requires nz > 0",
            )));
        }
        Ok(Some(double_bh_brott_wind_msun_yr(
            star,
            ignore_rlof_flag,
            star.lum[0],
            star.m[0],
            star.r[0],
            star.teff,
        )?))
    }

    fn other_wind_msun_yr_with_surface(
        &mut self,
        star: &StarModel,
        _star_idx: usize,
        ignore_rlof_flag: bool,
        l1_erg_s: f64,
        m1_g: f64,
        r1_cm: f64,
        t1_k: f64,
    ) -> Result<Option<f64>, StarError> {
        Ok(Some(double_bh_brott_wind_msun_yr(
            star,
            ignore_rlof_flag,
            l1_erg_s,
            m1_g,
            r1_cm,
            t1_k,
        )?))
    }

    #[allow(clippy::too_many_lines)]
    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        if bin.ignore_rlof_flag {
            let Some(s1) = bin.star_slot_ref(1) else {
                return BinaryExtrasAction::Error(String::from(
                    "double_bh finish_step: star 1 missing",
                ));
            };
            let Ok(powers) = compute_power_categories(s1) else {
                return BinaryExtrasAction::Error(String::from(
                    "double_bh finish_step: compute_power_categories(s1) failed",
                ));
            };
            let Some(&l_surf) = s1.lum.first() else {
                return BinaryExtrasAction::Error(String::from(
                    "double_bh finish_step: s1.lum is empty",
                ));
            };
            let thermal =
                log10(fdiv(powers.power_nuc_burn * L_SUN, l_surf).abs()).abs();
            let s1_age = s1.star_age;
            if thermal < 0.005 && s1_age > 1.0e2 {
                let gap1 = bin.rl_relative_gap_by_star()[0];
                if gap1 > 0.320_819_224 {
                    // `binary/test_suite/double_bh/src/run_binary_extras.f90:177-180`.
                    eprintln!(
                        "extras_binary_finish_step: Terminate due to overflow \
                         of L2 at ZAMS"
                    );
                    return BinaryExtrasAction::Terminate(String::from(
                        "extras_binary_finish_step",
                    ));
                }
                if gap1 > 0.0 {
                    if let Err(err) = bin.apply_extras_control_write(
                        "binary_controls",
                        "max_implicit_abs_mdot",
                        &ProvenanceValue::float(1.0e-3),
                        "extras:double_bh",
                    ) {
                        return BinaryExtrasAction::Error(err.to_string());
                    }
                    for star_idx in [1, 2] {
                        if let Some(star_mut) = bin.star_mut(star_idx) {
                            star_mut.apply_extras_controls_diff(
                                "extras:double_bh",
                                |c| {
                                    c.mix_wind.delta_mdot_hard_limit = -1.0;
                                },
                            );
                        }
                    }
                }
                bin.set_ignore_rlof_flag(false);
                if let Err(err) = bin.apply_extras_control_write(
                    "binary_controls",
                    "terminate_if_l2_overflow",
                    &ProvenanceValue::Bool(true),
                    "extras:double_bh",
                ) {
                    return BinaryExtrasAction::Error(err.to_string());
                }
            } else if thermal > 0.005 || s1_age < 1.0e2 {
                let p0 = bin.controls.initial_period_in_days * SECDAY;
                if let Err(err) = bin.set_period_eccentricity(p0, 0.0) {
                    return BinaryExtrasAction::Error(err.to_string());
                }
            }
        }

        let (s1_h1, s1_he4, s1_surf_he4) = {
            let Some(s1) = bin.star_slot_ref(1) else {
                return BinaryExtrasAction::Error(String::from(
                    "double_bh finish_step: star 1 missing",
                ));
            };
            let (Ok(h1), Ok(he4)) = (
                center_avg_x_by_name(s1, "h1"),
                center_avg_x_by_name(s1, "he4"),
            ) else {
                return BinaryExtrasAction::Error(String::from(
                    "double_bh finish_step: s1 core abundance lookup failed",
                ));
            };
            (h1, he4, surface_avg_x_by_name(s1, "he4"))
        };
        if s1_h1 > 1.0e-3 && (s1_he4 - s1_surf_he4) > 0.2 {
            // `binary/test_suite/double_bh/src/run_binary_extras.f90:210-214`.
            eprintln!(
                "extras_binary_finish_step: Terminate due to primary not \
                 evolving homogeneously"
            );
            return BinaryExtrasAction::Terminate(String::from(
                "extras_binary_finish_step",
            ));
        }

        let (s2_h1, s2_he4, s2_surf_he4) = {
            let Some(s2) = bin.star_slot_ref(2) else {
                return BinaryExtrasAction::Error(String::from(
                    "double_bh finish_step: star 2 missing",
                ));
            };
            let (Ok(h1), Ok(he4)) = (
                center_avg_x_by_name(s2, "h1"),
                center_avg_x_by_name(s2, "he4"),
            ) else {
                return BinaryExtrasAction::Error(String::from(
                    "double_bh finish_step: s2 core abundance lookup failed",
                ));
            };
            (h1, he4, surface_avg_x_by_name(s2, "he4"))
        };
        if s2_h1 > 1.0e-3 && (s2_he4 - s2_surf_he4) > 0.2 {
            // `binary/test_suite/double_bh/src/run_binary_extras.f90:217-221`.
            eprintln!(
                "extras_binary_finish_step: Terminate due to secondary not \
                 evolving homogeneously"
            );
            return BinaryExtrasAction::Terminate(String::from(
                "extras_binary_finish_step",
            ));
        }

        let masses = bin.star_masses_g();
        let mut pm_i = bin.point_mass_i;
        if pm_i == 0 {
            if s1_he4 < 1.0e-5 {
                if let Err(err) = bin.set_point_mass_i(1) {
                    return BinaryExtrasAction::Error(err.to_string());
                }
                bin.set_eq_initial_bh_mass(masses[0]);
                pm_i = 1;
            } else if s2_he4 < 1.0e-5 {
                if let Err(err) = bin.set_point_mass_i(2) {
                    return BinaryExtrasAction::Error(err.to_string());
                }
                bin.set_eq_initial_bh_mass(masses[1]);
                pm_i = 2;
            }
        }
        if (pm_i == 1 && s2_he4 < 1.0e-5) || (pm_i == 2 && s1_he4 < 1.0e-5) {
            // `binary/test_suite/double_bh/src/run_binary_extras.f90:243-255`.
            eprintln!(
                "extras_binary_finish_step: Terminate due to helium depletion"
            );
            return BinaryExtrasAction::Terminate(String::from(
                "extras_binary_finish_step",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

/// Peters (1964) gravitational-wave inspiral check from
/// `binary/test_suite/jdot_gr_check/src/run_binary_extras.f90:99-169`.
#[derive(Debug, Clone)]
pub struct JdotGrCheckBinaryExtras {
    separation_error: Cell<f64>,
}

impl Default for JdotGrCheckBinaryExtras {
    fn default() -> Self {
        Self::new()
    }
}

fn eval_jdot_gr_expected_separation(bin: &BinarySystem) -> f64 {
    let g = STANDARD_CGRAV;
    let c = CLIGHT;
    let m1 = bin.controls.m1_msun;
    let m2 = bin.controls.m2_msun;
    let beta = 64.0 / 5.0
        * (g * g * g)
        * m1
        * m2
        * (m1 + m2)
        * (M_SUN * M_SUN * M_SUN)
        / (c * c * c * c * c);
    let a0 = bin.controls.initial_separation_in_rsuns * RSUN;
    let age = bin.star_slot_ref(1).map_or(0.0, |s| s.star_age);
    pow(a0 * a0 * a0 * a0 - 4.0 * beta * age * SECYER, 0.25) / RSUN
}

impl JdotGrCheckBinaryExtras {
    /// Constructs a new [`JdotGrCheckBinaryExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            separation_error: Cell::new(0.0),
        }
    }

    /// Evaluates `expected_separation` ($R_\odot$) and updates the stored
    /// fractional separation error (`b% xtra(1)`).
    pub fn update_expected_separation(&mut self, bin: &BinarySystem) -> f64 {
        let expected = eval_jdot_gr_expected_separation(bin);
        self.separation_error
            .set(fdiv(expected - bin.separation / RSUN, expected));
        expected
    }
}

impl BinaryExtras for JdotGrCheckBinaryExtras {
    fn extra_binary_history_columns(
        &self,
        bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        let expected = eval_jdot_gr_expected_separation(bin);
        // `run_binary_extras.f90:119`: update `b% xtra(1)` on history write.
        self.separation_error
            .set(fdiv(expected - bin.separation / RSUN, expected));
        vec![(String::from("expected_separation"), expected)]
    }

    fn binary_xtra(&self) -> BinaryXtra {
        let mut xtra = BinaryXtra::default();
        xtra.xtra[0] = self.separation_error.get();
        xtra
    }

    fn set_binary_xtra(&mut self, xtra: &BinaryXtra) {
        if let Some(&val) = xtra.xtra.first() {
            self.separation_error.set(val);
        }
    }

    fn supports_set_binary_xtra(&self) -> bool {
        true
    }

    fn check_model(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        let s1_mdot = bin.star_slot_ref(1).map_or(0.0, |s| s.mstar_dot);
        if s1_mdot != 0.0 {
            // `binary/test_suite/jdot_gr_check/src/run_binary_extras.f90:161-163`.
            eprintln!(
                "extras_binary_check_model: terminate due to beginning of RLO"
            );
            return BinaryExtrasAction::Terminate(String::from(
                "extras_binary_check_model",
            ));
        }
        // `run_binary_extras.f90:164`: test the stored `b% xtra(1)` value.
        if self.separation_error.get().abs() > 1.0e-2 {
            // `binary/test_suite/jdot_gr_check/src/run_binary_extras.f90:164-167`.
            eprintln!(
                "extras_binary_check_model: Terminate because of large error \
                 in orbital separation"
            );
            return BinaryExtrasAction::Terminate(String::from(
                "extras_binary_check_model",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

/// Tauris & van den Heuvel orbital separation check from
/// `binary/test_suite/jdot_ml_check/src/run_binary_extras.f90:99-178`.
#[derive(Debug, Clone)]
pub struct JdotMlCheckBinaryExtras {
    separation_error: Cell<f64>,
}

impl Default for JdotMlCheckBinaryExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl JdotMlCheckBinaryExtras {
    /// Constructs a new [`JdotMlCheckBinaryExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            separation_error: Cell::new(0.0),
        }
    }

    /// Evaluates `expected_separation` ($R_\odot$) and updates the stored
    /// fractional separation error (`b% xtra(1)`).
    pub fn update_expected_separation(&mut self, bin: &BinarySystem) -> f64 {
        let expected = eval_jdot_ml_expected_separation(bin);
        self.separation_error
            .set(fdiv(expected - bin.separation / RSUN, expected));
        expected
    }
}

fn eval_jdot_ml_expected_separation(bin: &BinarySystem) -> f64 {
    let a0 = bin.controls.initial_separation_in_rsuns;
    let masses = bin.star_masses_g();
    let q = fdiv(masses[0], masses[1]);
    let q0 = fdiv(bin.controls.m1_msun, bin.controls.m2_msun);
    let alpha = bin.mass_transfer_alpha;
    let beta = bin.mass_transfer_beta;
    let delta = bin.mass_transfer_delta;
    let gamma = bin.mass_transfer_gamma;
    let epsilon = 1.0 - alpha - beta - delta;
    a0 * pow(fdiv(q, q0), 2.0 * (alpha + gamma * delta - 1.0))
        * pow(
            fdiv(q + 1.0, q0 + 1.0),
            fdiv(-alpha - beta + delta, 1.0 - epsilon),
        )
        * pow(
            fdiv(epsilon * q + 1.0, epsilon * q0 + 1.0),
            3.0 + fdiv(
                2.0 * (alpha * (epsilon * epsilon)
                    + beta
                    + gamma * delta * ((1.0 - epsilon) * (1.0 - epsilon))),
                epsilon * (1.0 - epsilon),
            ),
        )
}

impl BinaryExtras for JdotMlCheckBinaryExtras {
    fn extra_binary_history_columns(
        &self,
        bin: &BinarySystem,
    ) -> Vec<(String, f64)> {
        let expected = eval_jdot_ml_expected_separation(bin);
        // `run_binary_extras.f90:130`: update `b% xtra(1)` on history write.
        self.separation_error
            .set(fdiv(expected - bin.separation / RSUN, expected));
        vec![(String::from("expected_separation"), expected)]
    }

    fn binary_xtra(&self) -> BinaryXtra {
        let mut xtra = BinaryXtra::default();
        xtra.xtra[0] = self.separation_error.get();
        xtra
    }

    fn set_binary_xtra(&mut self, xtra: &BinaryXtra) {
        if let Some(&val) = xtra.xtra.first() {
            self.separation_error.set(val);
        }
    }

    fn supports_set_binary_xtra(&self) -> bool {
        true
    }

    fn check_model(&mut self, _bin: &mut BinarySystem) -> BinaryExtrasAction {
        // `run_binary_extras.f90:173`: test the stored `b% xtra(1)` value.
        if self.separation_error.get().abs() > 1.0e-4 {
            // `binary/test_suite/jdot_ml_check/src/run_binary_extras.f90:173-176`.
            eprintln!(
                "extras_binary_check_model: Terminate because of large error \
                 in orbital separation"
            );
            return BinaryExtrasAction::Terminate(String::from(
                "extras_binary_check_model",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

/// Tidal spin-orbit synchronization star history columns from
/// `binary/test_suite/jdot_ls_check/src/run_star_extras.f90:82-117`.
#[derive(Debug, Default, Clone, Copy)]
pub struct JdotLsCheckBinaryExtras;

impl JdotLsCheckBinaryExtras {
    /// Constructs a new [`JdotLsCheckBinaryExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl BinaryExtras for JdotLsCheckBinaryExtras {
    fn extra_star_history_columns(
        &self,
        bin: &BinarySystem,
        star_idx: usize,
    ) -> Vec<(String, f64)> {
        let omega_surf = bin
            .star_slot_ref(star_idx)
            .map_or(0.0, |s| s.aux.surf_avg_rot.omega);
        let spin_period = fdiv(2.0 * PI, omega_surf);
        vec![
            (String::from("spin_period_days"), spin_period / SECDAY),
            (String::from("spin_period_hr"), spin_period / (60.0 * 60.0)),
            (String::from("spin_period_minutes"), spin_period / 60.0),
            // Matches upstream spelling (`spin_orital_period_ratio`).
            (
                String::from("spin_orital_period_ratio"),
                fdiv(spin_period, bin.period),
            ),
        ]
    }
}

/// Eddington wind-accretion and system mass-budget checks from
/// `binary/test_suite/wind_fed_bhhmxb/src/run_binary_extras.f90:30-248`.
#[derive(Debug, Default, Clone)]
pub struct WindFedBhHmxbBinaryExtras {
    /// Whether super-Eddington transfer has been observed (`b% lxtra(1)`).
    pub lx_tested_super_edd: bool,
    /// Whether sub-Eddington transfer has been observed (`b% lxtra(2)`).
    pub lx_tested_sub_edd: bool,
    /// Set by `after_evolve` to indicate whether both regimes ran.
    pub both_phases_tested: Option<bool>,
}

impl WindFedBhHmxbBinaryExtras {
    /// Constructs a new [`WindFedBhHmxbBinaryExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lx_tested_super_edd: false,
            lx_tested_sub_edd: false,
            both_phases_tested: None,
        }
    }
}

impl BinaryExtras for WindFedBhHmxbBinaryExtras {
    fn binary_xtra(&self) -> BinaryXtra {
        let mut xtra = BinaryXtra::default();
        xtra.lxtra[0] = self.lx_tested_super_edd;
        xtra.lxtra[1] = self.lx_tested_sub_edd;
        xtra
    }

    fn set_binary_xtra(&mut self, xtra: &BinaryXtra) {
        if let Some(&v0) = xtra.lxtra.first() {
            self.lx_tested_super_edd = v0;
        }
        if let Some(&v1) = xtra.lxtra.get(1) {
            self.lx_tested_sub_edd = v1;
        }
    }

    fn supports_set_binary_xtra(&self) -> bool {
        true
    }

    fn startup(
        &mut self,
        _bin: &mut BinarySystem,
        restart: bool,
    ) -> BinaryExtrasAction {
        if !restart {
            self.lx_tested_super_edd = false;
            self.lx_tested_sub_edd = false;
        }
        BinaryExtrasAction::KeepGoing
    }

    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        let mdot = &bin.last_mdot;
        let comp_mdot = map_by_star(bin.donor_i, mdot.component_mdot);
        let wind_xfer = map_by_star(bin.donor_i, mdot.wind_xfer_fraction);
        let mdot_wind_xfer = map_by_star(bin.donor_i, mdot.mdot_wind_transfer);
        let mdot_sys_tr = map_by_star(bin.donor_i, mdot.mdot_system_transfer);
        let mdot_sys_wind = map_by_star(bin.donor_i, mdot.mdot_system_wind);

        let mdot_edd = mdot.mdot_edd;
        let mdot_edd_eta = mdot.mdot_edd_eta;
        if comp_mdot[1]
            > mdot_edd * (1.0 - mdot_edd_eta) * REAL4_1_PLUS_1E_MINUS_10
        {
            return BinaryExtrasAction::Error(String::from(
                "ERROR: BH is accreting above Eddington",
            ));
        }

        let d_i = bin.donor_i;
        let d_idx = d_i.saturating_sub(1).min(1);
        let mdot_wind_xfer_d = mdot_wind_xfer[d_idx];
        let actual_mtransfer = mdot_wind_xfer_d + bin.step_mtransfer_rate;
        let c2 = CLIGHT * CLIGHT;
        let acc_lum = mdot.accretion_luminosity;
        let expected_mdot_system = if -actual_mtransfer > mdot_edd {
            self.lx_tested_super_edd = true;
            actual_mtransfer + mdot_edd - acc_lum / c2
        } else {
            self.lx_tested_sub_edd = true;
            -acc_lum / c2
        };

        let frac_err_bh =
            fdiv(mdot_sys_tr[1] - expected_mdot_system, expected_mdot_system)
                .abs();
        if frac_err_bh > REAL4_1E_MINUS_15 && bin.model_number > 1 {
            return BinaryExtrasAction::Error(String::from(
                "ERROR: mass lost from the vicinity of the BH is incorrect",
            ));
        }

        let donor_mstar_dot =
            bin.star_slot_ref(d_i).map_or(0.0, |s| s.mstar_dot);
        let donor_wind_mdot = donor_mstar_dot - bin.mtransfer_rate;
        let wind_xfer_frac = wind_xfer[d_idx];
        let frac_err_xfer = fdiv(
            mdot_wind_xfer_d - donor_wind_mdot * wind_xfer_frac,
            mdot_wind_xfer_d,
        )
        .abs();
        if frac_err_xfer > REAL4_1E_MINUS_10 {
            return BinaryExtrasAction::Error(String::from(
                "ERROR: unexpected difference in expected wind mdot",
            ));
        }

        let expected_mdot_wind = donor_wind_mdot * (1.0 - wind_xfer_frac);
        let frac_err_wind =
            fdiv(mdot_sys_wind[0] - expected_mdot_wind, expected_mdot_wind)
                .abs();
        if frac_err_wind > REAL4_1E_MINUS_10 {
            return BinaryExtrasAction::Error(String::from(
                "ERROR: calculation of mass leaving system from vicinity of \
                 donor failed",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }

    fn after_evolve(
        &mut self,
        _bin: &mut BinarySystem,
    ) -> Result<(), StarError> {
        self.both_phases_tested =
            Some(self.lx_tested_super_edd && self.lx_tested_sub_edd);
        Ok(())
    }
}
