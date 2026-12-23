// SPDX-License-Identifier: GPL-3.0-or-later
//! Stage `E2E-5` (`#114`) coupled `binary/test_suite` integration tests and
//! unit checks for decoupled Eddington retention vs. radiation-corrected
//! accretion, recursive 3-level binary inlist chaining,
//! `initial_separation_in_rsuns` orbital initialization, Brott et al. (2011)
//! winds, and dynamic `set_point_mass_i` conversion.

#![forbid(unsafe_code)]

use spyres_runner::{run_binary_test_suite_case, run_binary_test_suite_case_with_extras};
use std::fs;
use std::path::PathBuf;

use spyres_binary::{bh_initial_equatorial_mass, copy_cleaned_binary_case, eval_edot_enhancement_isotropic, eval_point_mass_edd_and_retention, eval_synchronicity_switch, separation_from_period, BinaryCompanion, BinaryExtras, BinaryExtrasAction, BinaryInlistControls, BinaryLogsOptions, BinarySystem, ImplicitMdotSolver, ImplicitStepAction, RocheDeformationTables};
use spyres_const::{
    CLIGHT, CRAD, LSUN, MSUN, PI, RSUN, SECDAY, SECYER, STANDARD_CGRAV,
};
use spyres_math::{exp10, log10, pow};
use spyres_star::{check_termination_limits, init_or_update_model_from_bundle, load_zams_model, DefaultStarExtras, InlistBundle, InlistLoadOptions, MdotRedoState, SelectMdotAction, StarControls, StarError, StarJobControls, StarModel};

const BINARY_CASES: [&str; 8] = [
    "double_bh",
    "evolve_both_stars",
    "jdot_gr_check",
    "jdot_ls_check",
    "jdot_ml_check",
    "star_plus_point_mass",
    "star_plus_point_mass_explicit_mdot",
    "wind_fed_bhhmxb",
];

/// Exact Peters (1964) GW separation solution
/// (`binary/test_suite/jdot_gr_check/src/run_binary_extras.f90:99-120`).
fn eval_gr_expected_separation_rsun(
    a0_rsun: f64,
    m1_msun: f64,
    m2_msun: f64,
    age_sec: f64,
) -> f64 {
    let a0_cm = a0_rsun * RSUN;
    let m1 = m1_msun * MSUN;
    let m2 = m2_msun * MSUN;
    let g3 = STANDARD_CGRAV * STANDARD_CGRAV * STANDARD_CGRAV;
    let c5 = CLIGHT * CLIGHT * CLIGHT * CLIGHT * CLIGHT;
    let beta = (64.0 * g3 / (5.0 * c5)) * m1 * m2 * (m1 + m2);
    let a4 = (spyres_math::pow4(a0_cm) - 4.0 * beta * age_sec).max(0.0);
    pow(a4, 0.25) / RSUN
}

/// Exact Tauris & van den Heuvel (2006) non-conservative separation solution
/// (`binary/test_suite/jdot_ml_check/src/run_binary_extras.f90:99-132`).
fn eval_tauris_vdh_expected_separation_rsun(
    a0_rsun: f64,
    q0: f64,
    q: f64,
    alpha: f64,
    beta: f64,
    delta: f64,
    gamma: f64,
) -> f64 {
    let eps = 1.0 - alpha - beta - delta;
    let one_m_eps = (1.0 - eps).max(1.0e-15);
    let term1 = pow(q / q0, 2.0 * (alpha + gamma * delta - 1.0));
    let term2 =
        pow((q + 1.0) / (q0 + 1.0), (-alpha - beta + delta) / one_m_eps);
    let term3 = if eps.abs() > 1.0e-12 {
        let exp3 = 3.0
            + 2.0
                * (alpha * eps * eps
                    + beta
                    + gamma * delta * spyres_math::pow2(one_m_eps))
                / (eps * one_m_eps);
        pow((eps * q + 1.0) / (eps * q0 + 1.0), exp3)
    } else {
        let coeff = 2.0 * (beta + gamma * delta);
        spyres_math::exp(coeff * (q - q0))
    };
    a0_rsun * term1 * term2 * term3
}

/// Brott et al. (2011) massive-star wind law
/// (`binary/test_suite/double_bh/src/run_star_extras.f90:55-206`).
fn eval_brott_wind_msun_yr(
    l_surf_lsun: f64,
    m_surf_msun: f64,
    r_surf_rsun: f64,
    t_surf_k: f64,
    x_surf: f64,
    z_div_z_solar: f64,
) -> f64 {
    if l_surf_lsun <= 0.0
        || m_surf_msun <= 0.0
        || r_surf_rsun <= 0.0
        || t_surf_k <= 0.0
        || z_div_z_solar <= 0.0
    {
        return 0.0;
    }
    let log_z_ratio = log10(z_div_z_solar);
    let teff_jump = 1.0e3 * (61.2 + 2.59 * (-13.636 + 0.889 * log_z_ratio));
    let vink_wind = eval_brott_vink_wind(
        l_surf_lsun,
        m_surf_msun,
        t_surf_k,
        z_div_z_solar,
        log_z_ratio,
        teff_jump,
    );
    let nieu_wind = exp10(
        -14.02
            + 1.24 * log10(l_surf_lsun)
            + 0.16 * log10(m_surf_msun)
            + 0.81 * log10(r_surf_rsun)
            + 0.85 * log_z_ratio,
    );
    let hamann_wind = exp10(
        -11.95 + 1.5 * log10(l_surf_lsun) - 2.85 * x_surf + 0.85 * log_z_ratio,
    ) / 10.0;
    if t_surf_k < teff_jump {
        vink_wind.max(nieu_wind)
    } else {
        let alfa = if x_surf > 0.7 {
            1.0
        } else if x_surf > 0.4 {
            (x_surf - 0.4) / 0.3
        } else {
            0.0
        };
        alfa * vink_wind + (1.0 - alfa) * hamann_wind
    }
}

fn eval_brott_vink_wind(
    l_lsun: f64,
    m_msun: f64,
    t_k: f64,
    z_div_z_solar: f64,
    log_z_ratio: f64,
    teff_jump: f64,
) -> f64 {
    let alfa = if t_k > 27_500.0 {
        1.0
    } else if t_k < 22_500.0 {
        0.0
    } else {
        let dt = 100.0;
        if t_k > teff_jump + dt {
            1.0
        } else if t_k < teff_jump - dt {
            0.0
        } else {
            (t_k - (teff_jump - dt)) / (2.0 * dt)
        }
    };
    let w1 = if alfa > 0.0 {
        let vinf = 2.6 * pow(z_div_z_solar, 0.13);
        let lt = log10(t_k / 4.0e4);
        exp10(
            -6.697 + 2.194 * log10(l_lsun / 1.0e5)
                - 1.313 * log10(m_msun / 30.0)
                - 1.226 * log10(vinf / 2.0)
                + 0.933 * lt
                - 10.92 * lt * lt
                + 0.85 * log_z_ratio,
        )
    } else {
        0.0
    };
    let w2 = if alfa < 1.0 {
        let vinf = 1.3 * pow(z_div_z_solar, 0.13);
        exp10(
            -6.688 + 2.210 * log10(l_lsun / 1.0e5)
                - 1.339 * log10(m_msun / 30.0)
                - 1.601 * log10(vinf / 2.0)
                + 1.07 * log10(t_k / 2.0e4)
                + 0.85 * log_z_ratio,
        )
    } else {
        0.0
    };
    alfa * w1 + (1.0 - alfa) * w2
}

fn species_frac(
    star: &StarModel,
    zone: usize,
    iso: &str,
    fallback: f64,
) -> f64 {
    if star.nz == 0 || star.species == 0 {
        return fallback;
    }
    let k = zone.min(star.nz - 1);
    star.iso_names
        .iter()
        .position(|n| n.eq_ignore_ascii_case(iso))
        .map_or(fallback, |j| star.cell_xa(k)[j])
}

trait TestCaseExtras: BinaryExtras {
    fn max_rel_err(&self) -> f64 {
        0.0
    }
    fn failed(&self) -> bool {
        false
    }
}

struct JdotGrCheckExtras {
    a0_rsun: f64,
    m1_msun: f64,
    m2_msun: f64,
    max_rel_err: f64,
    failed_mid_run: bool,
}

impl BinaryExtras for JdotGrCheckExtras {
    // Upstream makes this test in `extras_binary_check_model`
    // (`binary/test_suite/jdot_gr_check/src/run_binary_extras.f90:151-169`); the code is the
    // hook's upstream name, as the Python adapter reports it.
    fn check_model(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        if bin.donor.mstar_dot != 0.0 {
            return BinaryExtrasAction::Terminate(String::from(
                "extras_binary_check_model",
            ));
        }
        let a_exp = eval_gr_expected_separation_rsun(
            self.a0_rsun,
            self.m1_msun,
            self.m2_msun,
            bin.donor.star_age * SECYER,
        );
        let rel = ((bin.separation / RSUN) - a_exp).abs() / a_exp.max(1.0e-30);
        self.max_rel_err = self.max_rel_err.max(rel);
        if rel > 1.0e-2 {
            self.failed_mid_run = true;
            return BinaryExtrasAction::Terminate(String::from(
                "GrErrorExceeded",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

impl TestCaseExtras for JdotGrCheckExtras {
    fn max_rel_err(&self) -> f64 {
        self.max_rel_err
    }
    fn failed(&self) -> bool {
        self.failed_mid_run
    }
}

struct JdotMlCheckExtras {
    a0_rsun: f64,
    q0: f64,
    max_rel_err: f64,
    failed_mid_run: bool,
}

impl BinaryExtras for JdotMlCheckExtras {
    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        let [m1_g, m2_g] = bin.star_masses_g();
        let q = m1_g / m2_g.max(1.0);
        let a_exp = eval_tauris_vdh_expected_separation_rsun(
            self.a0_rsun,
            self.q0,
            q,
            bin.controls.mass_transfer_alpha,
            bin.controls.mass_transfer_beta,
            bin.controls.mass_transfer_delta,
            bin.controls.mass_transfer_gamma,
        );
        let rel = ((bin.separation / RSUN) - a_exp).abs() / a_exp.max(1.0e-30);
        self.max_rel_err = self.max_rel_err.max(rel);
        if rel > 1.0e-4 {
            self.failed_mid_run = true;
            return BinaryExtrasAction::Terminate(String::from(
                "MlErrorExceeded",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

impl TestCaseExtras for JdotMlCheckExtras {
    fn max_rel_err(&self) -> f64 {
        self.max_rel_err
    }
    fn failed(&self) -> bool {
        self.failed_mid_run
    }
}

#[derive(Default)]
struct JdotLsCheckExtras {
    j_conserved_0: Option<f64>,
    max_rel_err: f64,
    failed_mid_run: bool,
}

impl BinaryExtras for JdotLsCheckExtras {
    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        let j_cur = bin.total_angular_momentum_conserved();
        let j0 = *self.j_conserved_0.get_or_insert(j_cur);
        let rel = (j_cur - j0).abs() / j0.abs().max(1.0e-30);
        self.max_rel_err = self.max_rel_err.max(rel);
        if rel >= 1.0e-12 {
            self.failed_mid_run = true;
            return BinaryExtrasAction::Terminate(String::from(
                "LsConservationExceeded",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

impl TestCaseExtras for JdotLsCheckExtras {
    fn max_rel_err(&self) -> f64 {
        self.max_rel_err
    }
    fn failed(&self) -> bool {
        self.failed_mid_run
    }
}

#[derive(Default)]
struct WindFedBhHmxbExtras {
    max_rel_err: f64,
    failed_mid_run: bool,
}

impl BinaryExtras for WindFedBhHmxbExtras {
    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        let acct = &bin.last_mdot;
        let max_allowed =
            acct.mdot_edd * (1.0 - acct.mdot_edd_eta) * (1.0 + 1.0e-10);
        if acct.component_mdot[1] > max_allowed {
            self.failed_mid_run = true;
            return BinaryExtrasAction::Terminate(String::from(
                "ExceededEddington",
            ));
        }
        let expected_sys = if -acct.actual_mtransfer_rate > acct.mdot_edd {
            acct.actual_mtransfer_rate + acct.mdot_edd
                - acct.accretion_luminosity / (CLIGHT * CLIGHT)
        } else {
            -acct.accretion_luminosity / (CLIGHT * CLIGHT)
        };
        let frac_bh = (acct.mdot_system_transfer[1] - expected_sys).abs()
            / expected_sys.abs();
        let donor_wind_mdot = bin.donor.mstar_dot - bin.mtransfer_rate;
        let exp_wtr = donor_wind_mdot * acct.wind_xfer_fraction[0];
        let err_wtr = (acct.mdot_wind_transfer[0] - exp_wtr).abs()
            / acct.mdot_wind_transfer[0].abs();
        let exp_wsys = donor_wind_mdot * (1.0 - acct.wind_xfer_fraction[0]);
        let err_wsys =
            (acct.mdot_system_wind[0] - exp_wsys).abs() / exp_wsys.abs();
        if bin.model_number > 1 {
            self.max_rel_err = self.max_rel_err.max(frac_bh);
        }
        if (bin.model_number > 1 && (!frac_bh.is_finite() || frac_bh > 1.0e-15))
            || !err_wtr.is_finite()
            || err_wtr > 1.0e-10
            || !err_wsys.is_finite()
            || err_wsys > 1.0e-10
        {
            self.failed_mid_run = true;
            return BinaryExtrasAction::Terminate(String::from(
                "WindFedAccountingExceeded",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

impl TestCaseExtras for WindFedBhHmxbExtras {
    fn max_rel_err(&self) -> f64 {
        self.max_rel_err
    }
    fn failed(&self) -> bool {
        self.failed_mid_run
    }
}

#[derive(Default)]
struct PointMassEddExtras {
    failed_mid_run: bool,
}

impl BinaryExtras for PointMassEddExtras {
    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        let acct = &bin.last_mdot;
        if acct.mdot_edd > 0.0
            && acct.component_mdot[1] > acct.mdot_edd * (1.0 + 1.0e-12)
        {
            self.failed_mid_run = true;
            return BinaryExtrasAction::Terminate(String::from(
                "PointMassExceededEddington",
            ));
        }
        BinaryExtrasAction::KeepGoing
    }
}

impl TestCaseExtras for PointMassEddExtras {
    fn failed(&self) -> bool {
        self.failed_mid_run
    }
}

/// Brott et al. (2011) wind and QHE/collapse hooks (`binary/test_suite/double_bh`).
struct DoubleBhExtras {
    initial_period_in_days: f64,
    max_qhe_diff: f64,
    failed_mid_run: bool,
}

impl BinaryExtras for DoubleBhExtras {
    fn other_wind_msun_yr(
        &mut self,
        star: &StarModel,
        _star_idx: usize,
        ignore_rlof_flag: bool,
    ) -> Result<Option<f64>, StarError> {
        if ignore_rlof_flag {
            return Ok(Some(0.0));
        }
        let x_surf = species_frac(star, 0, "h1", 0.7);
        let y_surf = species_frac(star, 0, "he4", 0.28);
        let z_base = if star.kap_config.zbase >= 0.0 {
            star.kap_config.zbase
        } else {
            (1.0 - x_surf - y_surf).clamp(1.0e-6, 0.1)
        };
        let l1 = star.lum.first().copied().unwrap_or(1.0).max(1.0);
        let t1 = if star.teff > 0.0 {
            star.teff
        } else {
            let r0 = star.r.first().copied().unwrap_or(1.0).max(1.0);
            pow(l1 / (PI * r0 * r0 * CRAD * CLIGHT), 0.25)
        }
        .max(100.0);
        let r1 = (l1 / (PI * CRAD * CLIGHT * spyres_math::pow4(t1)))
            .sqrt()
            .max(1.0);
        let w_msun_yr = eval_brott_wind_msun_yr(
            (l1 / LSUN).max(1.0e-10),
            (star.mstar / MSUN).max(1.0e-5),
            (r1 / RSUN).max(1.0e-5),
            t1,
            x_surf,
            z_base / 0.017,
        );
        Ok(Some(-w_msun_yr.max(0.0)))
    }

    fn finish_step(&mut self, bin: &mut BinarySystem) -> BinaryExtrasAction {
        if bin.ignore_rlof_flag {
            let zams_settled = bin.star_ref(1).map(|s1| {
                let lnuc = spyres_star::compute_power_categories(s1)
                    .expect("compute_power_categories")
                    .power_nuc_burn
                    .abs()
                    * LSUN;
                let lsurf = s1.lum[0].abs().max(1.0);
                s1.star_age > 100.0 && log10(lnuc / lsurf).abs() < 0.005
            });
            if let Some(true) = zams_settled {
                let gap1 = bin.rl_relative_gap_by_star()[0];
                if gap1 > 0.320_819_224 {
                    self.failed_mid_run = true;
                    return BinaryExtrasAction::Terminate(String::from(
                        "L2OverflowAtZams",
                    ));
                }
                if gap1 > 0.0 {
                    bin.apply_extras_control_write("binary_controls", "max_implicit_abs_mdot", &spyres_schema::provenance::ProvenanceValue::float(1.0e-3), "extras:tier5_coupled_suite").expect("extras write");
                    bin.donor.override_controls_with("test", "test setup", |ctl_mut| {
                        ctl_mut.mix_wind.delta_mdot_hard_limit = -1.0;
                    }).unwrap();
                    if let BinaryCompanion::Star(ref mut s2) = bin.companion {
                        s2.override_controls_with("test", "test setup", |ctl_mut| {
                            ctl_mut.mix_wind.delta_mdot_hard_limit = -1.0;
                        }).unwrap();
                    }
                }
                bin.set_ignore_rlof_flag(false);
                bin.apply_extras_control_write("binary_controls", "terminate_if_l2_overflow", &spyres_schema::provenance::ProvenanceValue::Bool(true), "extras:tier5_coupled_suite").expect("extras write");
            } else if zams_settled == Some(false) {
                if let Err(e) = bin.set_period_eccentricity(
                    self.initial_period_in_days * SECDAY,
                    0.0,
                ) {
                    self.failed_mid_run = true;
                    return BinaryExtrasAction::Terminate(format!(
                        "set_period_eccentricity failed: {e}"
                    ));
                }
            }
        }
        for s_idx in [1_usize, 2_usize] {
            if let Some(st) = bin.star_ref(s_idx) {
                if species_frac(st, st.nz.saturating_sub(1), "h1", 0.7) > 1.0e-3
                {
                    let he_c =
                        species_frac(st, st.nz.saturating_sub(1), "he4", 0.28);
                    let he_s = species_frac(st, 0, "he4", 0.28);
                    let diff = he_c - he_s;
                    self.max_qhe_diff = self.max_qhe_diff.max(diff);
                    if diff > 0.2 {
                        self.failed_mid_run = true;
                        return BinaryExtrasAction::Terminate(String::from(
                            "InhomogeneousEvolution",
                        ));
                    }
                }
            }
        }
        if bin.point_mass_i == 0 {
            let s1_he = bin.star_ref(1).map_or(1.0, |s| {
                species_frac(s, s.nz.saturating_sub(1), "he4", 0.28)
            });
            let s2_he = bin.star_ref(2).map_or(1.0, |s| {
                species_frac(s, s.nz.saturating_sub(1), "he4", 0.28)
            });
            if s1_he < 1.0e-5 {
                if let Err(e) = bin.set_point_mass_i(1) {
                    self.failed_mid_run = true;
                    return BinaryExtrasAction::Terminate(format!(
                        "set_point_mass_i(1) failed: {e}"
                    ));
                }
            } else if s2_he < 1.0e-5 {
                if let Err(e) = bin.set_point_mass_i(2) {
                    self.failed_mid_run = true;
                    return BinaryExtrasAction::Terminate(format!(
                        "set_point_mass_i(2) failed: {e}"
                    ));
                }
            }
        }
        if bin.point_mass_i != 0 {
            let rem_idx = 3 - bin.point_mass_i;
            if bin.star_ref(rem_idx).is_some_and(|s| {
                species_frac(s, s.nz.saturating_sub(1), "he4", 0.28) < 1.0e-5
            }) {
                return BinaryExtrasAction::Terminate(String::from(
                    "DoubleBhPass",
                ));
            }
        }
        BinaryExtrasAction::KeepGoing
    }
}

impl TestCaseExtras for DoubleBhExtras {
    fn failed(&self) -> bool {
        self.failed_mid_run || self.max_qhe_diff > 0.2
    }
}

struct DefaultCaseExtras;
impl BinaryExtras for DefaultCaseExtras {}
impl TestCaseExtras for DefaultCaseExtras {}

fn a0_rsun_from_ctrl(bctrl: &BinaryInlistControls) -> f64 {
    if bctrl.initial_separation_in_rsuns > 0.0 {
        bctrl.initial_separation_in_rsuns
    } else {
        separation_from_period(
            bctrl.m1_msun * MSUN,
            bctrl.m2_msun * MSUN,
            bctrl.initial_period_in_days * SECDAY,
        ) / RSUN
    }
}

fn build_test_case_extras(
    case_name: &str,
    bctrl: &BinaryInlistControls,
) -> Box<dyn TestCaseExtras> {
    let a0_rsun = a0_rsun_from_ctrl(bctrl);
    let q0 = bctrl.m1_msun / bctrl.m2_msun.max(1.0e-12);
    match case_name {
        "jdot_gr_check" => Box::new(JdotGrCheckExtras {
            a0_rsun,
            m1_msun: bctrl.m1_msun,
            m2_msun: bctrl.m2_msun,
            max_rel_err: 0.0,
            failed_mid_run: false,
        }),
        "jdot_ml_check" => Box::new(JdotMlCheckExtras {
            a0_rsun,
            q0,
            max_rel_err: 0.0,
            failed_mid_run: false,
        }),
        "jdot_ls_check" => Box::new(JdotLsCheckExtras::default()),
        "wind_fed_bhhmxb" => Box::new(WindFedBhHmxbExtras::default()),
        "star_plus_point_mass" | "star_plus_point_mass_explicit_mdot" => {
            Box::new(PointMassEddExtras::default())
        }
        "double_bh" => Box::new(DoubleBhExtras {
            initial_period_in_days: bctrl.initial_period_in_days,
            max_qhe_diff: 0.0,
            failed_mid_run: false,
        }),
        _ => Box::new(DefaultCaseExtras),
    }
}

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir()
            .join(format!("spyres_bin_t5_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create cleaned binary temp root");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn resolve_suite_dir() -> Option<PathBuf> {
    spyres_utils::require_mesa_test_input_path("binary/test_suite")
}

#[test]
fn test_decoupled_edd_retention_limit_vs_radiation_correction() {
    let m_ns = 1.4 * MSUN;
    let m_eq = bh_initial_equatorial_mass(m_ns, 0.0);
    let mdot_tr = -1.0e-3 * MSUN / SECYER;

    let capped_no_rad = eval_point_mass_edd_and_retention(
        m_ns, m_eq, 0.70, 0.34, true, -1.0, -1.0, true, false, mdot_tr, 0.0,
        0.0, 0.0, 0.0,
    );
    assert!(capped_no_rad.mdot_edd > 0.0);
    assert!(
        (capped_no_rad.component_mdot_accretor - capped_no_rad.mdot_edd).abs()
            / capped_no_rad.mdot_edd
            < 1.0e-14
    );
    let expected_eject = mdot_tr + capped_no_rad.mdot_edd;
    assert!(
        (capped_no_rad.mdot_system_transfer_accretor - expected_eject).abs()
            / expected_eject.abs()
            < 1.0e-14
    );

    let capped_with_rad = eval_point_mass_edd_and_retention(
        m_ns, m_eq, 0.70, 0.34, true, -1.0, -1.0, true, true, mdot_tr, 0.0,
        0.0, 0.0, 0.0,
    );
    let expected_rad_acc =
        capped_with_rad.mdot_edd * (1.0 - capped_with_rad.mdot_edd_eta);
    assert!(
        (capped_with_rad.component_mdot_accretor - expected_rad_acc).abs()
            / expected_rad_acc
            < 1.0e-14
    );
    let rad_mass_loss =
        -capped_with_rad.accretion_luminosity / (CLIGHT * CLIGHT);
    assert!(
        (capped_with_rad.mdot_system_transfer_accretor
            - (expected_eject + rad_mass_loss))
            .abs()
            / expected_eject.abs()
            < 1.0e-14
    );

    let uncapped_no_rad = eval_point_mass_edd_and_retention(
        m_ns, m_eq, 0.70, 0.34, true, -1.0, -1.0, false, false, mdot_tr, 0.0,
        0.0, 0.0, 0.0,
    );
    assert!(
        (uncapped_no_rad.component_mdot_accretor - (-mdot_tr)).abs()
            / (-mdot_tr)
            < 1.0e-14
    );
}

#[test]
fn test_initial_separation_and_dynamic_point_mass_conversion() {
    let c1 = StarControls {
        initial_mass: 1.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut s1 =
        load_zams_model(c1, StarJobControls::default()).expect("1 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    let c2 = StarControls {
        initial_mass: 0.8,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut s2 =
        load_zams_model(c2, StarJobControls::default()).expect("0.8 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s2);

    let ctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: -1.0,
        initial_separation_in_rsuns: 5.5,
        terminate_if_initial_overflow: false,
        ..BinaryInlistControls::default()
    };
    let mut bin = BinarySystem::from_controls_two_stars(s1, s2, ctrl)
        .expect("two-star system");
    assert!(((bin.separation / RSUN) - 5.5).abs() < 1.0e-12);
    assert!(bin.period > 0.0);
    assert_eq!(bin.point_mass_i, 0);

    bin.set_point_mass_i(1).expect("set_point_mass_i");
    assert_eq!(bin.point_mass_i, 1);
    assert_eq!(bin.donor_i, 2);
    assert!((bin.donor.mstar / MSUN - 0.8).abs() < 1.0e-6);
    assert!(matches!(bin.companion, BinaryCompanion::PointMass { .. }));
    assert!((bin.accretor_mass_g() / MSUN - 1.0).abs() < 1.0e-6);
}

#[test]
fn test_brott_2011_wind_regimes_are_positive_and_continuous() {
    let w_hot =
        eval_brott_wind_msun_yr(5.0e5, 60.0, 12.0, 42_000.0, 0.70, 0.02);
    let w_bistab =
        eval_brott_wind_msun_yr(5.0e5, 60.0, 35.0, 23_000.0, 0.70, 0.02);
    let w_wr = eval_brott_wind_msun_yr(6.0e5, 35.0, 3.0, 80_000.0, 0.05, 0.02);
    let w_blend =
        eval_brott_wind_msun_yr(5.5e5, 45.0, 8.0, 50_000.0, 0.55, 0.02);
    for w in [w_hot, w_bistab, w_wr, w_blend] {
        assert!(w > 0.0 && w.is_finite(), "invalid Brott wind rate {w}");
    }
    assert!(w_wr > w_hot);
}

fn copy_dir_verbatim(src: &std::path::Path, dst: &std::path::Path) {
    fs::create_dir_all(dst).expect("create verbatim copy dir");
    for entry in fs::read_dir(src).expect("read src case dir") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file type");
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_verbatim(&entry.path(), &dst_path);
        } else if ty.is_file() {
            fs::copy(entry.path(), &dst_path).expect("copy case file");
        }
    }
}

fn assert_all_raw_cases_pass_strict(suite_dir: &std::path::Path) {
    // All 8 raw binary cases (including `double_bh` after
    // `set_cumulative_energy_error_at_step` support) pass strict validation
    // without cleaning.
    for &case_name in &BINARY_CASES {
        let raw_dir = suite_dir.join(case_name);
        let bctrl = BinaryInlistControls::from_case_dir(&raw_dir)
            .expect("raw binary controls");
        let active_inlists: &[String] = if bctrl.evolve_both_stars {
            &bctrl.inlist_names
        } else {
            &bctrl.inlist_names[..1]
        };
        for name in active_inlists {
            if name.trim().is_empty() {
                continue;
            }
            let bundle = InlistBundle::from_file_in_case_dir(&raw_dir, name)
                .unwrap_or_else(|e| {
                    panic!(
                        "raw {case_name}/{name} must pass strict validation: {e}"
                    )
                });
            assert_eq!(
                bundle.validation_report.unsupported_controls.len(),
                0,
                "raw {case_name}/{name} has unsupported controls: {:?}",
                bundle.validation_report.unsupported_controls
            );
        }
    }
}

fn run_binary_pinned(
    cache_dir: &std::path::Path,
    case_dir: &std::path::Path,
    max_steps_cap: Option<usize>,
) -> Result<spyres_binary::BinaryCaseRunReport, StarError> {
    spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir,
        || run_binary_test_suite_case(case_dir, max_steps_cap),
    )
}

fn run_binary_pinned_with_extras(
    cache_dir: &std::path::Path,
    case_dir: &std::path::Path,
    max_steps_cap: Option<usize>,
    logs_opts: BinaryLogsOptions<'_>,
    inlist_opts: InlistLoadOptions,
    extras: &mut dyn BinaryExtras,
) -> Result<spyres_binary::BinaryCaseRunReport, StarError> {
    spyres_star::micro::rates_run::with_pinned_rates_cache_dir(
        cache_dir,
        || {
            run_binary_test_suite_case_with_extras(
                case_dir,
                max_steps_cap,
                logs_opts,
                inlist_opts,
                extras,
            )
        },
    )
}

#[test]
fn test_recursive_binary_inlists_and_all_8_cases_capped_4_steps() {
    let Some(suite_dir) = resolve_suite_dir() else {
        return;
    };

    for &case_name in &BINARY_CASES {
        BinaryInlistControls::from_case_dir(&suite_dir.join(case_name))
            .unwrap_or_else(|e| {
                panic!(
                    "raw $MESA_DIR {case_name} binary inlist must parse without unsupported binary controls: {e}"
                )
            });
    }
    let bad_tmp = TempDirGuard::new("raw_unsup_star");
    fs::write(
        bad_tmp.root.join("inlist"),
        "&binary_job\n  evolve_both_stars = .false.\n/\n\
         &binary_controls\n  m1 = 10.0\n  m2 = 8.0\n  initial_period_in_days = 5.0\n/\n",
    )
    .expect("write synthetic binary inlist");
    fs::write(
        bad_tmp.root.join("inlist1"),
        "&star_job\n  zero_inner_v_by_mass_msun = 1.0\n/\n\
         &controls\n  initial_mass = 10.0\n/\n",
    )
    .expect("write synthetic unsupported inlist1");
    let cache_dir = bad_tmp.root.join("rates_cache");
    let raw_unsup_err = run_binary_pinned(&cache_dir, &bad_tmp.root, Some(4))
        .expect_err("synthetic case must fail on unsupported star controls");
    assert!(
        matches!(raw_unsup_err, StarError::InvalidInput(_))
            && raw_unsup_err.to_string().contains("unsupported control"),
        "unexpected synthetic unsupported error: {raw_unsup_err}"
    );
    assert_all_raw_cases_pass_strict(&suite_dir);
    let raw_gr_tmp = TempDirGuard::new("raw_gr_strict");
    let raw_gr_dir = raw_gr_tmp.root.join("jdot_gr_check");
    copy_dir_verbatim(&suite_dir.join("jdot_gr_check"), &raw_gr_dir);
    let raw_gr_rep = run_binary_pinned(
        &raw_gr_tmp.root.join("rates_cache"),
        &raw_gr_dir,
        Some(4),
    )
    .expect("unmodified jdot_gr_check copy must pass strict validation (#299)");
    assert_eq!(raw_gr_rep.total_steps, 4);
    assert_eq!(raw_gr_rep.termination_code, "MaxStepsCap");

    let tmp = TempDirGuard::new("all8");
    let cleaned_suite = tmp.root.join("binary").join("test_suite");
    for &case_name in &BINARY_CASES {
        copy_cleaned_binary_case(
            &suite_dir.join(case_name),
            &cleaned_suite.join(case_name),
        )
        .expect("copy cleaned binary suite case");
    }

    let dbh_ctrl =
        BinaryInlistControls::from_case_dir(&cleaned_suite.join("double_bh"))
            .expect("cleaned double_bh recursive inlists");
    assert!(dbh_ctrl.evolve_both_stars);
    assert!(dbh_ctrl.new_ignore_rlof_flag);
    assert_eq!(dbh_ctrl.mdot_scheme, "contact");
    assert!((dbh_ctrl.m1_msun - 70.0).abs() < 1.0e-12);
    assert!((dbh_ctrl.m2_msun - 65.0).abs() < 1.0e-12);
    assert!((dbh_ctrl.initial_period_in_days - 1.20).abs() < 1.0e-12);

    let gr_ctrl = BinaryInlistControls::from_case_dir(
        &cleaned_suite.join("jdot_gr_check"),
    )
    .expect("cleaned jdot_gr_check inlists");
    assert!(gr_ctrl.initial_period_in_days <= 0.0);
    assert!((gr_ctrl.initial_separation_in_rsuns - 2.0).abs() < 1.0e-12);
    assert!(gr_ctrl.do_jdot_gr && !gr_ctrl.do_jdot_mb && gr_ctrl.do_jdot_ml);

    let all8_cache = tmp.root.join("rates_cache");
    for &case_name in &BINARY_CASES {
        let case_dir = cleaned_suite.join(case_name);
        let bctrl =
            BinaryInlistControls::from_case_dir(&case_dir).expect("bctrl");
        let mut extras = build_test_case_extras(case_name, &bctrl);
        let rep = run_binary_pinned_with_extras(
            &all8_cache,
            &case_dir,
            Some(4),
            BinaryLogsOptions::default(),
            InlistLoadOptions::default(),
            &mut *extras,
        )
        .unwrap_or_else(|e| panic!("capped {case_name} errored: {e}"));
        assert!(
            !rep.passed && rep.termination_code == "MaxStepsCap",
            "capped case {} must stop at MaxStepsCap without passing: {rep:?}",
            rep.case_name
        );
        assert!(!extras.failed(), "extras check failed in {case_name}");
        assert_eq!(rep.total_steps, 4);
        match rep.case_name.as_str() {
            "jdot_gr_check" => assert!(extras.max_rel_err() < 1.0e-2),
            "jdot_ml_check" => assert!(extras.max_rel_err() < 1.0e-4),
            "jdot_ls_check" => assert!(extras.max_rel_err() < 1.0e-12),
            "wind_fed_bhhmxb" => assert!(extras.max_rel_err() <= 1.0e-15),
            _ => {}
        }
    }
}

#[test]
fn test_coupled_double_bh_35_steps_preserves_star_controls() {
    let Some(suite_dir) = resolve_suite_dir() else {
        return;
    };
    let raw_cdir = suite_dir.join("double_bh");
    for inlist_name in ["inlist1", "inlist2"] {
        let raw_b = InlistBundle::from_file_in_case_dir(&raw_cdir, inlist_name)
            .unwrap_or_else(|e| {
                panic!("raw double_bh/{inlist_name} must pass strict: {e}")
            });
        assert_eq!(
            raw_b.validation_report.unsupported_controls.len(),
            0,
            "unexpected unsupported controls in raw double_bh/{inlist_name}: {:?}",
            raw_b.validation_report.unsupported_controls
        );
    }
    let tmp = TempDirGuard::new("dbh35");
    let cdir = tmp.root.join("double_bh");
    copy_cleaned_binary_case(&raw_cdir, &cdir).expect("clean double_bh");
    let b1 =
        InlistBundle::from_file_in_case_dir(&cdir, "inlist1").expect("inlist1");
    // `change_rotation_flag` is applied to the model at load
    // (`star/job/run_star_support.f90:2127-2132`).
    assert!(b1.job.change_rotation_flag && b1.job.new_rotation_flag);
    assert!(b1.controls.use_gravity_rotation_correction);
    assert!(b1.controls.use_gold2_tolerances);
    assert!(b1.controls.use_ledoux_criterion);
    assert!(b1.controls.use_other_wind);

    let dbh_cache = tmp.root.join("rates_cache");
    // Without an installed hook upstream runs its default `null_other_wind`,
    // which returns `w = 0` (`star/other/other_wind.f90:35-48`, installed at
    // `star/private/init.f90:599`), so the run proceeds.
    run_binary_pinned(&dbh_cache, &cdir, Some(2))
        .expect("use_other_wind without a hook runs null_other_wind (w = 0)");

    let mut b_probe = b1;
    b_probe.controls.initial_mass = 10.0;
    // Keep upstream's `relax_initial_Z`/`relax_initial_Y` (`inlist1:20-22`):
    // each star's first remesh then happens in the relax, before the binary
    // attaches the tidal deformation hook (`binary/private/
    // run_binary_support.f90:269-275`), the path MESA defines
    // (`#169`, `#796`).
    let seed = load_zams_model(b_probe.controls.clone(), b_probe.job.clone())
        .expect("probe ZAMS");
    let mut star_extras = DefaultStarExtras;
    let s_probe = init_or_update_model_from_bundle(
        &b_probe,
        Some(seed),
        &mut star_extras,
    )
    .expect("init probe");
    let bctrl = BinaryInlistControls::from_case_dir(&cdir).expect("bctrl");
    let mut extras = DoubleBhExtras {
        initial_period_in_days: bctrl.initial_period_in_days,
        max_qhe_diff: 0.0,
        failed_mid_run: false,
    };
    let bin_probe =
        BinarySystem::from_controls_two_stars(s_probe.clone(), s_probe, bctrl)
            .expect("two-star probe");
    assert!(bin_probe.donor.controls.use_gravity_rotation_correction);
    assert!(bin_probe.donor.controls.use_gold2_tolerances);
    assert!(bin_probe.donor.controls.use_ledoux_criterion);
    assert!(bin_probe.donor.controls.use_other_wind);

    let rep = run_binary_pinned_with_extras(
        &dbh_cache,
        &cdir,
        Some(35),
        BinaryLogsOptions::default(),
        InlistLoadOptions::default(),
        &mut extras,
    )
    .expect("double_bh 35 steps");
    assert!(
        !rep.passed && rep.termination_code == "MaxStepsCap",
        "double_bh 35-step run should stop at MaxStepsCap without passing: {rep:?}"
    );
    assert!(!extras.failed_mid_run);
    assert_eq!(rep.total_steps, 35);
    assert!(rep.final_m1_msun > 69.0 && rep.final_m2_msun > 64.0);
}

#[test]
fn test_uncapped_jdot_ls_check_campaign() {
    let Some(suite_dir) = resolve_suite_dir() else {
        return;
    };
    let raw_cdir = suite_dir.join("jdot_ls_check");
    let raw_b1 = InlistBundle::from_file_in_case_dir(&raw_cdir, "inlist1")
        .expect("raw jdot_ls_check/inlist1 must pass strict validation (#299)");
    assert_eq!(
        raw_b1.validation_report.unsupported_controls.len(),
        0,
        "unexpected unsupported controls: {:?}",
        raw_b1.validation_report.unsupported_controls
    );
    // `extra_terminal_output_file` is a supported control: each star
    // copies its terminal header and summary to it
    // (`star/private/do_one_utils.f90:116-501`).
    assert!(
        !raw_b1.controls.output.extra_terminal_output_file.is_empty(),
        "jdot_ls_check/inlist1 must set extra_terminal_output_file"
    );
    let tmp = TempDirGuard::new("jdot_ls_raw");
    let staged_raw = tmp.root.join("jdot_ls_check");
    copy_dir_verbatim(&raw_cdir, &staged_raw);
    let mut extras = JdotLsCheckExtras::default();
    let out_root = tmp.root.join("out");
    fs::create_dir_all(&out_root).expect("create jdot_ls_check output root");
    let cache_dir = tmp.root.join("rates_cache");
    let rep = run_binary_pinned_with_extras(
        &cache_dir,
        &staged_raw,
        None,
        // Star logs on, so the profiles and their save lines are written.
        BinaryLogsOptions {
            output_root: Some(&out_root),
            write_star_logs: true,
            ..BinaryLogsOptions::default()
        },
        InlistLoadOptions::default(),
        &mut extras,
    )
    .expect("uncapped unmodified jdot_ls_check");
    assert!(rep.passed, "uncapped jdot_ls_check failed: {rep:?}");
    assert_eq!(rep.termination_code, "max_age");
    assert!(rep.total_steps >= 100);
    assert!(!extras.failed_mid_run);
    assert!(extras.max_rel_err < 1.0e-12);
    // Star 1's `extra_terminal_output_file = 'log1'` equals the file MESA
    // 26.4.1 wrote for this case byte for byte: the headers and summaries of
    // the initial orbit synchronisation relax and of the run, the profile
    // save lines and the end-of-run header and summary
    // (`star/private/do_one_utils.f90:58-536`,
    // `star/private/profile.f90:671-716`;
    // recipe `benchmarks/fortran_mesa/recipes/terminal_log_oracles.toml`).
    let reference = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/terminal_log/mesa_26_4_1_jdot_ls_check_log1.txt",
    );
    let expected = fs::read(&reference).expect("read MESA 26.4.1 log1");
    let actual = fs::read(out_root.join("log1")).expect("read SPYRES log1");
    assert!(
        actual == expected,
        "log1 differs from MESA 26.4.1 at byte {:?}",
        actual.iter().zip(&expected).position(|(a, b)| a != b)
    );
}

#[test]
fn test_roche_deformation_tables_and_synchronicity_switch() {
    let Some(_) = resolve_suite_dir() else {
        return;
    };
    let tables = RocheDeformationTables::global()
        .expect("roche_data tables should load from SPYRES_DATA_DIR");
    let fp = tables.eval_fp(-0.5, 1.35);
    let ft = tables.eval_ft(-0.5, 1.35);
    let irot = tables.eval_irot(-0.5, 1.35);
    assert!(fp > 0.3 && fp < 1.0, "unexpected fp={fp}");
    assert!(ft > 0.3 && ft < 1.0, "unexpected ft={ft}");
    assert!((1.0..5.0).contains(&irot), "unexpected irot={irot}");
    assert_eq!(tables.eval_psi(-0.5, 0.0), -9.0e99);

    let period_unit_omega = 2.0 * std::f64::consts::PI;
    let f_sync =
        eval_synchronicity_switch(1.0, period_unit_omega, 0.8, 20.0, 0.05);
    assert!((f_sync - 1.0).abs() < 1.0e-3);
    let f_far =
        eval_synchronicity_switch(0.1, period_unit_omega, 0.8, 20.0, 0.05);
    assert!(f_far < 0.05);
}

#[test]
fn test_contact_solver_fixed_delta_mdot_crosses_zero_for_donor_switch() {
    let ctrl = BinaryInlistControls {
        mdot_scheme: String::from("contact"),
        implicit_scheme_tolerance: 1.0e-3,
        initial_change_factor: 1.5,
        ..BinaryInlistControls::default()
    };
    let mut solver =
        ImplicitMdotSolver::from_controls(&ctrl, 1.5).expect("solver");
    let m0 = -1.0e-5 * MSUN / SECYER;
    // Try 1: accretor overflows more than donor (f < 0) -> steps toward 0 using fixed_delta_mdot.
    let p1 = solver
        .evaluate_trial("contact", 1, 20, m0, m0, 0.02, 0.08, 0.9)
        .expect("p1");
    let ImplicitStepAction::TryNextMdot(m1) = p1 else {
        panic!("expected TryNextMdot on try 1, got {p1:?}");
    };
    assert!(m1 > m0 && m1 < 0.0);
    let mut m_cur = m1;
    let mut crossed_zero = false;
    for try_idx in 2..=10 {
        let prop = solver
            .evaluate_trial(
                "contact", try_idx, 20, m_cur, m_cur, 0.02, 0.08, 0.9,
            )
            .expect("prop");
        if let ImplicitStepAction::TryNextMdot(m_next) = prop {
            m_cur = m_next;
            if m_cur > 0.0 {
                crossed_zero = true;
                break;
            }
        }
    }
    assert!(
        crossed_zero,
        "contact solver must cross zero when f < 0 persists"
    );
    solver.flip_for_contact_donor_switch();
    let q_new = 1.0_f64 / 0.9;
    let gap_a_eq = 0.05 * spyres_math::pow(q_new, -0.52);
    let p_conv = solver
        .evaluate_trial("contact", 5, 20, -m_cur, -m_cur, 0.05, gap_a_eq, q_new)
        .expect("p_conv");
    assert_eq!(p_conv, ImplicitStepAction::Converged(-m_cur));
}

#[test]
fn test_edot_isotropic_eccentricity_enhancement_and_mdot_redo_boost() {
    let r_prof = [10.0 * RSUN, 9.5 * RSUN];
    let p_prof = [1.0e5, 2.0e5];
    let t_prof = [3.0e4, 3.5e4];
    let mu_prof = [0.62, 0.62];
    let gam_prof = [1.66, 1.66];
    let edot_enh = eval_edot_enhancement_isotropic(
        20.0 * MSUN,
        15.0 * MSUN,
        10.0 * RSUN,
        9.8 * RSUN,
        0.3,
        1.0e-8,
        1.0e5,
        3.0e4,
        0.62,
        &r_prof,
        &p_prof,
        &t_prof,
        &mu_prof,
        &gam_prof,
        false,
        200,
    )
    .expect("Kolb zone search in bounds");
    assert!(edot_enh.is_finite());

    let mut c1 = StarControls {
        initial_mass: 20.0,
        zbase: 0.02,
        rotation_flag: true,
        surf_omega_div_omega_crit_limit: 0.98,
        ..StarControls::default()
    };
    c1.mix_wind.surf_omega_div_omega_crit_tol = 0.02;
    c1.mix_wind.max_mdot_redo_cnt = 10;
    c1.mix_wind.mdot_revise_factor = 1.2;
    c1.mix_wind.implicit_mdot_boost = 0.1;
    let mut star =
        load_zams_model(c1, StarJobControls::default()).expect("20 Msun ZAMS");
    spyres_star::do_report_summaries(&mut star).expect("do_report_summaries");
    for k in 0..star.nz {
        star.omega[k] = 1.0e-3;
    }
    // Verify check_termination_limits does NOT terminate on surf_omega_div_omega_crit_limit.
    let term = check_termination_limits(&star)
        .expect("check_termination_limits must not error on high omega");
    assert!(
        !matches!(
            term,
            spyres_star::LimitCheckOutcome::Terminate { ref code, .. }
                if code == "surf_omega_div_omega_crit_limit"
        ),
        "surf_omega_div_omega_crit_limit must be handled by mdot_redo, not termination"
    );
    let mut redo = MdotRedoState::setup(&mut star);
    let act = redo
        .select_action(&mut star, 1.0e2 * SECYER)
        .expect("select_mdot_action");
    assert!(matches!(
        act,
        SelectMdotAction::Accept | SelectMdotAction::RedoWithMdot(_)
    ));
}

#[test]
fn test_double_bh_che_diffusivity_stiffness_and_bh_collapse_invariants() {
    let Some(suite_dir) = resolve_suite_dir() else {
        return;
    };
    let raw_cdir = suite_dir.join("double_bh");
    let tmp = TempDirGuard::new("dbh_che");
    let cdir = tmp.root.join("double_bh");
    copy_cleaned_binary_case(&raw_cdir, &cdir).expect("clean double_bh");
    let b1 =
        InlistBundle::from_file_in_case_dir(&cdir, "inlist1").expect("inlist1");
    let mw = &b1.controls.mix_wind;
    assert!(mw.premix_omega);
    assert!((mw.am_nu_st_factor - 1.0).abs() < 1.0e-12);
    assert!(mw.am_nu_sh_factor.abs() < 1.0e-12);
    assert!((mw.am_d_mix_factor - 1.0 / 30.0).abs() < 1.0e-5);
    assert_eq!(mw.num_cells_for_smooth_gradl_composition_term, 2);

    let mut probe = b1.clone();
    probe.controls.initial_mass = 20.0;
    // Keep upstream's `relax_initial_Z`/`relax_initial_Y` (`inlist1:20-22`):
    // each star's first remesh then happens in the relax, before the binary
    // attaches the tidal deformation hook (`binary/private/
    // run_binary_support.f90:269-275`), the path MESA defines
    // (`#169`, `#796`).
    let seed = load_zams_model(probe.controls.clone(), probe.job.clone())
        .expect("zams");
    let mut extras = DefaultStarExtras;
    let mut star =
        init_or_update_model_from_bundle(&probe, Some(seed), &mut extras)
            .expect("init rotating star");
    let bctrl = BinaryInlistControls::from_case_dir(&cdir).expect("bctrl");
    let mut bin = BinarySystem::from_controls_two_stars(
        star.clone(),
        star.clone(),
        bctrl,
    )
    .expect("two-star system");
    assert!((bin.donor.controls.varcontrol_target - 1.0e-3).abs() < 1.0e-12);

    // Stress low-shear Spruit-Tayler + extreme boundary stiffness (> 2^53 raw).
    let om_sync = 2.0 * std::f64::consts::PI / bin.period;
    let nz_f = f64::from(u32::try_from(star.nz).unwrap_or(1));
    for k in 0..star.nz {
        let k_f = f64::from(u32::try_from(k).unwrap_or(0));
        star.omega[k] = om_sync * (1.0 + 1.0e-6 * k_f / nz_f);
    }
    star.dt = 1.0e4 * SECYER;
    spyres_star::use_xh_to_update_i_rot_and_j_rot(&mut star);
    spyres_star::set_rotation_info(&mut star, false);
    spyres_star::set_hydro_vars(&mut star, false, false)
        .expect("set_hydro_vars with CHE");
    assert!(
        star.mixing_type
            .contains(&spyres_const::MixingType::RotationMixing),
        "CHE radiative envelope must activate RotationMixing (D_ES > 0)"
    );
    for mlt_k in &mut star.mlt_d {
        if *mlt_k > 0.0 {
            *mlt_k = 1.0e22;
        }
    }
    let j_before: f64 = star
        .dm_bar
        .iter()
        .zip(&star.j_rot)
        .map(|(m, j)| m * j)
        .sum();
    spyres_star::set_rotation_mixing_info(&mut star)
        .expect("set_rotation_mixing_info");
    // `am_nu_ST_factor = 1 > 0`, so upstream runs `set_ST`
    // (`star/private/rotation_mix_info.f90:178-181`): `nu_ST` is a finite,
    // non-negative viscosity that is positive on some faces of this rotating
    // model. The removed stand-in returned `nu_ST = 0` everywhere.
    let nu_st = &star.aux.rotmix.nu_st[..star.nz];
    assert!(nu_st.iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!(
        nu_st.iter().any(|&v| v > 0.0),
        "set_ST gives nu_ST = 0 on every face"
    );
    let dt_star = star.dt;
    run_post_henyey_omega_mix_check(&mut star, dt_star);
    assert!(star.omega.iter().all(|w| w.is_finite() && *w > 0.0));
    assert!(star.j_rot.iter().all(|j| j.is_finite() && *j > 0.0));
    let j_after: f64 = star
        .dm_bar
        .iter()
        .zip(&star.j_rot)
        .map(|(m, j)| m * j)
        .sum();
    assert!(
        (j_after - j_before).abs() / j_before.abs().max(1.0) < 1.0e-12,
        "solve_omega_transport must conserve J_tot: before={j_before}, after={j_after}"
    );

    // Verify dynamic BH1 collapse clears stale termination reason & preserves [m1, m2].
    bin.donor.mstar = 35.0 * MSUN;
    if let BinaryCompanion::Star(ref mut s2) = bin.companion {
        s2.mstar = 32.0 * MSUN;
    }
    bin.last_termination_reason = Some(String::from("max_model_number"));
    bin.change_factor = 3.2;
    bin.set_point_mass_i(1).expect("set_point_mass_i");
    assert!(bin.last_termination_reason.is_none());
    assert!(
        (bin.change_factor - bin.controls.max_change_factor).abs() < 1.0e-12
    );
    let [m1_g, m2_g] = bin.star_masses_g();
    assert!((m1_g / MSUN - 35.0).abs() < 1.0e-12);
    assert!((m2_g / MSUN - 32.0).abs() < 1.0e-12);
}

fn run_post_henyey_omega_mix_check(star: &mut StarModel, dt_star: f64) {
    let dt_omega = if star.controls.mix_wind.premix_omega {
        0.5 * dt_star
    } else {
        dt_star
    };
    star.aux.mixing.d_mix_non_rotation.resize(star.nz, 0.0);
    star.aux
        .mixing
        .d_mix_non_rotation
        .copy_from_slice(&star.d_mix[..star.nz]);
    spyres_star::update_rotation_mixing_info(star)
        .expect("update_rotation_mixing_info");
    assert_eq!(
        spyres_star::do_solve_omega_mix(star, dt_omega)
            .expect("do_solve_omega_mix"),
        spyres_star::OmegaMixOutcome::KeepGoing,
    );
    spyres_star::set_rotation_info(star, false);
}
