// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#345` (`COV4a-1`) branch-coverage tests for `evolve/termination.rs`
//! and `evolve/timestep_checks.rs` using invariant, limit-trigger, and
//! physical/unit-relation oracles (zero hardcoded output snapshots).

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use spyres_const::{AMU, CLIGHT, KERG, LN10, L_SUN, M_SUN, R_SUN, SECYER};
use spyres_math::{exp, safe_log10};
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::evolve::termination::{
    check_termination_limits, do_check_limits, LimitCheckOutcome,
};
use spyres_star::evolve::timestep::{TimestepAction, TimestepLimitReason};
use spyres_star::evolve::timestep_limits::timestep_controller;
use spyres_star::io::report::{eval_astero_report_scalars, StepReportContext};
use spyres_star::{
    change_model_network, load_zams_model, set_hydro_vars, StarModel,
};

fn hydrated_zams(mass_msun: f64) -> StarModel {
    let controls = StarControls {
        initial_mass: mass_msun,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    model.dt = model.dt_next;
    model.model_number = 5;
    model.doing_first_model_of_run = false;
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut model);
    model.save_start_values().expect("save_start_values");
    model.save_old_values();
    let kc = model.nz - 1;
    let ctx = StepReportContext::compute_checked(&model).expect("ctx");
    model.aux.center_degeneracy = Some(model.eta[kc]);
    model.aux.step_hist.l_phot = ctx.phot.l_lsun;
    model.aux.step_hist.l_phot_old = ctx.phot.l_lsun;
    model.aux.step_hist.teff_old = model.teff;
    model.aux.step_hist.l_surf_old = model.surface_l_lsun();
    model.aux.step_hist.total_energy_end = -1.0e48;
    model
}

fn make_layered_core_model() -> StarModel {
    let mut model = hydrated_zams(4.0);
    change_model_network(&mut model, "approx21.net", None)
        .expect("switch to approx21");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    spyres_star::io::report::set_phot_info(&mut model);
    model.save_start_values().expect("save_start_values");
    model.save_old_values();

    let nz = model.nz;
    let sp = model.species;
    let slot_hydrogen = iso_slot(&model, "h1").expect("h1");
    let slot_helium = iso_slot(&model, "he4").expect("he4");
    let slot_carbon = iso_slot(&model, "c12").expect("c12");
    let slot_oxygen = iso_slot(&model, "o16").expect("o16");
    let slot_silicon = iso_slot(&model, "si28").expect("si28");
    let slot_neon = iso_slot(&model, "ne20").expect("ne20");
    let slot_iron = iso_slot(&model, "fe56").expect("fe56");
    for k in 0..nz {
        for j in 0..sp {
            model.xa[k * sp + j] = 0.0;
        }
        let q = model.q[k];
        if q > 0.70 {
            model.xa[k * sp + slot_hydrogen] = 0.70;
            model.xa[k * sp + slot_helium] = 0.30;
        } else if q > 0.50 {
            model.xa[k * sp + slot_helium] = 0.98;
            model.xa[k * sp + slot_carbon] = 0.02;
        } else if q > 0.30 {
            model.xa[k * sp + slot_carbon] = 0.40;
            model.xa[k * sp + slot_oxygen] = 0.55;
            model.xa[k * sp + slot_neon] = 0.05;
        } else if q > 0.15 {
            model.xa[k * sp + slot_oxygen] = 0.70;
            model.xa[k * sp + slot_neon] = 0.25;
            model.xa[k * sp + slot_silicon] = 0.05;
        } else {
            model.xa[k * sp + slot_iron] = 0.90;
            model.xa[k * sp + slot_silicon] = 0.10;
            model.ye[k] = 0.44;
        }
    }
    model.xa_old.copy_from_slice(&model.xa);
    model.ye_start.copy_from_slice(&model.ye);
    let kc = nz - 1;
    model.aux.center_degeneracy = Some(model.eta[kc]);
    model
}

fn base_zams_1m() -> StarModel {
    static Z1: OnceLock<StarModel> = OnceLock::new();
    Z1.get_or_init(|| hydrated_zams(1.0)).clone()
}

fn base_layered_core_4m() -> StarModel {
    static LC4: OnceLock<StarModel> = OnceLock::new();
    LC4.get_or_init(make_layered_core_model).clone()
}

fn assert_terminates_with(model: &StarModel, expected_code: &str, label: &str) {
    let out = check_termination_limits(model).unwrap_or_else(|e| {
        panic!("{label}: unexpected check_termination_limits error: {e}")
    });
    match out {
        LimitCheckOutcome::Terminate { code, .. } => {
            assert_eq!(code, expected_code, "{label}: code mismatch");
        }
        other => panic!(
            "{label}: expected Terminate({expected_code}), got {other:?}"
        ),
    }
}

fn check_zams_limit(
    configure: impl FnOnce(&mut StarModel),
    expected_code: &str,
) {
    let mut m = base_zams_1m();
    configure(&mut m);
    assert_terminates_with(&m, expected_code, expected_code);
}

fn check_layered_core_limit(
    configure: impl FnOnce(&mut StarModel),
    expected_code: &str,
) {
    let mut m = base_layered_core_4m();
    configure(&mut m);
    assert_terminates_with(&m, expected_code, expected_code);
}

fn set_species_everywhere(model: &mut StarModel, iso: &str, val: f64) {
    let Some(idx) = model
        .iso_names
        .iter()
        .position(|n| n.eq_ignore_ascii_case(iso))
    else {
        return;
    };
    let sp = model.species;
    for k in 0..model.nz {
        model.xa[k * sp + idx] = val;
    }
}

fn iso_slot(model: &StarModel, iso: &str) -> Option<usize> {
    model
        .iso_names
        .iter()
        .position(|n| n.eq_ignore_ascii_case(iso))
}

fn max_entropy_per_baryon(model: &StarModel) -> f64 {
    model.ln_s[..model.nz]
        .iter()
        .copied()
        .map(|ls| exp(ls) * AMU / KERG)
        .fold(0.0_f64, f64::max)
}

fn max_log_temp(model: &StarModel) -> f64 {
    model.ln_t[..model.nz]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        / LN10
}

fn trigger_retry(m: &mut StarModel, substr: &str) {
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.output.report_dt_hard_limit_retries = true;
        __cfg.ts_stop.never_skip_hard_limits = true;
    }).unwrap();
    m.aux.step_hist.timestep_hold = -111;
    let (act, _) = timestep_controller(m);
    assert!(
        matches!(act, TimestepAction::Retry(ref msg) if msg.contains(substr)),
        "expected Retry containing `{substr}`, got {act:?}"
    );
}

fn check_lg_x_cntr_retry(iso: &str, msg: &str) {
    let mut m = base_layered_core_4m();
    let sp = m.species;
    let kc = m.nz - 1;
    let slot = iso_slot(&m, iso).expect(iso);
    m.xa[kc * sp + slot] = 0.50;
    m.xa_old[kc * sp + slot] = 0.01;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lg_xc_cntr_hard_limit = 0.05;
        __cfg.ts_stop.delta_lg_xne_cntr_hard_limit = 0.05;
        __cfg.ts_stop.delta_lg_xo_cntr_hard_limit = 0.05;
        __cfg.ts_stop.delta_lg_xsi_cntr_hard_limit = 0.05;
        __cfg.ts_stop.delta_lg_xc_drop_only = false;
        __cfg.ts_stop.delta_lg_xne_drop_only = false;
        __cfg.ts_stop.delta_lg_xo_drop_only = false;
        __cfg.ts_stop.delta_lg_xsi_drop_only = false;
    }).unwrap();
    trigger_retry(&mut m, msg);
}

fn run_delta_lge_hard_limit(report_retries: bool) -> TimestepAction {
    let mut m = base_layered_core_4m();
    let kc = m.nz / 2;
    m.energy[kc] = 1.0e15;
    m.energy_start[kc] = 1.0e12;
    m.ln_e[kc] = 15.0 * LN10;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lge_limit_min_lge = 10.0;
        __cfg.ts_stop.delta_lge_hard_limit = 0.05;
        __cfg.output.report_dt_hard_limit_retries = report_retries;
    }).unwrap();
    timestep_controller(&mut m).0
}

#[test]
fn termination_rel_run_e_err_above_limit_terminates_with_exceeded_code() {
    check_zams_limit(
        |m| {
            m.aux.doing_relax = false;
            m.aux.total_energy = -1.0e48;
            m.aux.cumulative_energy_error = 2.0e46;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.max_abs_rel_run_e_err = 0.01;
            }).unwrap();
        },
        "exceeded max abs rel_run_E_err",
    );
}

#[test]
fn termination_u_above_clight_with_retry_enabled_returns_retry() {
    let mut m = base_zams_1m();
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.u_flag = true;
    }).unwrap();
    m.u[0] = 1.5 * CLIGHT;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.retry_for_v_above_clight = true;
    }).unwrap();
    let out = check_termination_limits(&m).expect("v_above_c retry");
    assert!(matches!(out, LimitCheckOutcome::Retry { .. }));
}

#[test]
fn termination_peak_burn_vconv_div_cs_above_limit_returns_error() {
    let mut m = base_zams_1m();
    let kc = m.nz - 1;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.dxdt_nuc_factor = 1.0;
    }).unwrap();
    m.eps_nuc[kc] = 1.0e12;
    m.conv_vel[kc] = 0.9 * m.csound[kc];
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.peak_burn_vconv_div_cs_limit = 1.0;
    }).unwrap();
    assert!(check_termination_limits(&m).is_err());
}

#[test]
fn termination_max_model_number_reached_terminates_with_max_model_number() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.max_model_number = Some(5);
        }).unwrap(); },
        "max_model_number",
    );
}

#[test]
fn termination_eta_center_above_limit_terminates_with_eta_center_limit() {
    check_zams_limit(
        |m| {
            m.aux.center_degeneracy = Some(10.0);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.eta_center_limit = Some(5.0);
            }).unwrap();
        },
        "eta_center_limit",
    );
}

#[test]
fn termination_log_center_temp_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            let t_cntr = m.ln_t[m.nz - 1] / LN10;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_center_temp_upper_limit = t_cntr - 0.1;
            }).unwrap();
        },
        "log_center_temp_upper_limit",
    );
}

#[test]
fn termination_log_center_temp_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            let t_cntr = m.ln_t[m.nz - 1] / LN10;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_center_temp_lower_limit = Some(t_cntr + 0.1);
            }).unwrap();
        },
        "log_center_temp_lower_limit",
    );
}

#[test]
fn termination_max_entropy_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            let s_max = max_entropy_per_baryon(m);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.max_entropy_upper_limit = s_max * 0.5;
            }).unwrap();
        },
        "max_entropy_upper_limit",
    );
}

#[test]
fn termination_max_entropy_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            let s_max = max_entropy_per_baryon(m);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.max_entropy_lower_limit = s_max * 2.0;
            }).unwrap();
        },
        "max_entropy_lower_limit",
    );
}

#[test]
fn termination_center_entropy_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.center_entropy_upper_limit = 1.0e-5;
        }).unwrap(); },
        "center_entropy_upper_limit",
    );
}

#[test]
fn termination_center_entropy_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.center_entropy_lower_limit = 1.0e10;
        }).unwrap(); },
        "center_entropy_lower_limit",
    );
}

#[test]
fn termination_log_center_density_below_lower_limit_terminates_with_lower_limit(
) {
    check_zams_limit(
        |m| {
            let rho_cntr = m.lnd[m.nz - 1] / LN10;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_center_density_lower_limit = Some(rho_cntr + 0.2);
            }).unwrap();
        },
        "log_center_density_lower_limit",
    );
}

#[test]
fn termination_log_center_density_above_upper_limit_terminates_with_upper_limit(
) {
    check_zams_limit(
        |m| {
            let rho_cntr = m.lnd[m.nz - 1] / LN10;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_center_density_upper_limit = rho_cntr - 0.2;
            }).unwrap();
        },
        "log_center_density_upper_limit",
    );
}

#[test]
fn termination_gamma_center_above_limit_terminates_with_gamma_center_limit() {
    check_zams_limit(
        |m| {
            let kc = m.nz - 1;
            m.gam[kc] = 10.0;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.gamma_center_limit = Some(5.0);
            }).unwrap();
        },
        "gamma_center_limit",
    );
}

#[test]
fn termination_log_max_temp_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            let t_max = max_log_temp(m);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_max_temp_upper_limit = t_max - 0.1;
            }).unwrap();
        },
        "log_max_temp_upper_limit",
    );
}

#[test]
fn termination_log_max_temp_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            let t_max = max_log_temp(m);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.log_max_temp_lower_limit = t_max + 0.1;
            }).unwrap();
        },
        "log_max_temp_lower_limit",
    );
}

#[test]
fn termination_hb_limit_exceeded_terminates_with_hb_limit() {
    check_layered_core_limit(
        |m| {
            set_species_everywhere(m, "h1", 0.0);
            set_species_everywhere(m, "he4", 0.01);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.hb_limit = 0.05;
            }).unwrap();
        },
        "HB_limit",
    );
}

#[test]
fn termination_star_mass_min_limit_terminates_with_star_mass_min_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.star_mass_min_limit = 10.0;
        }).unwrap(); },
        "star_mass_min_limit",
    );
}

#[test]
fn termination_star_mass_above_max_limit_terminates_with_star_mass_max_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.star_mass_max_limit = 1.0;
        }).unwrap(); },
        "star_mass_max_limit",
    );
}

#[test]
fn termination_remnant_mass_below_min_limit_terminates_with_min_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.remnant_mass_min_limit = 100.0;
        }).unwrap(); },
        "remnant_mass_min_limit",
    );
}

#[test]
fn termination_ejecta_mass_max_limit_terminates_with_ejecta_mass_max_limit() {
    check_layered_core_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.v_flag = true;
            }).unwrap();
            for k in 0..(m.nz / 2) {
                m.v[k] = 2.0 * (2.0 * m.cgrav[k] * m.m[k] / m.r[k]).sqrt();
            }
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.ejecta_mass_max_limit = 0.01;
            }).unwrap();
        },
        "ejecta_mass_max_limit",
    );
}

#[test]
fn termination_star_species_mass_below_min_limit_terminates_with_min_limit() {
    check_layered_core_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.star_species_mass_min_limit_iso = String::from("h1");
                __cfg.star_species_mass_min_limit = 10.0;
            }).unwrap();
        },
        "star_species_mass_min_limit",
    );
}

#[test]
fn termination_star_species_mass_above_max_limit_terminates_with_max_limit() {
    check_layered_core_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.star_species_mass_max_limit_iso = String::from("h1");
                __cfg.star_species_mass_max_limit = 0.01;
            }).unwrap();
        },
        "star_species_mass_max_limit",
    );
}

#[test]
fn termination_xmstar_below_min_limit_terminates_with_xmstar_min_limit() {
    check_layered_core_limit(
        |m| { let __val = m.xmstar * 2.0; m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.xmstar_min_limit = __val;
        }).unwrap(); },
        "xmstar_min_limit",
    );
}

#[test]
fn termination_xmstar_above_max_limit_terminates_with_xmstar_max_limit() {
    check_layered_core_limit(
        |m| { let __val = m.xmstar * 0.5; m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.xmstar_max_limit = __val;
        }).unwrap(); },
        "xmstar_max_limit",
    );
}

#[test]
fn termination_envelope_mass_below_limit_terminates_with_envelope_mass_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.envelope_mass_limit = 10.0;
        }).unwrap(); },
        "envelope_mass_limit",
    );
}

#[test]
fn termination_envelope_fraction_left_below_limit_terminates_with_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.envelope_fraction_left_limit = 1.5;
        }).unwrap(); },
        "envelope_fraction_left_limit",
    );
}

#[test]
fn termination_he_core_mass_above_limit_terminates_with_he_core_mass_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.he_core_mass_limit = Some(0.1);
        }).unwrap(); },
        "he_core_mass_limit",
    );
}

#[test]
fn termination_co_core_mass_above_limit_terminates_with_co_core_mass_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.co_core_mass_limit = Some(0.1);
        }).unwrap(); },
        "co_core_mass_limit",
    );
}

#[test]
fn termination_one_core_mass_above_limit_terminates_with_one_core_mass_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.one_core_mass_limit = Some(0.1);
        }).unwrap(); },
        "one_core_mass_limit",
    );
}

#[test]
fn termination_fe_core_mass_above_limit_terminates_with_fe_core_mass_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.fe_core_mass_limit = 0.1;
        }).unwrap(); },
        "fe_core_mass_limit",
    );
}

#[test]
fn termination_neutron_rich_core_mass_above_limit_terminates_with_limit() {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.neutron_rich_core_mass_limit = 0.1;
        }).unwrap(); },
        "neutron_rich_core_mass_limit",
    );
}

#[test]
fn termination_he_layer_mass_lower_limit_terminates_with_he_layer_mass_lower_limit(
) {
    check_layered_core_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.he_layer_mass_lower_limit = 10.0;
        }).unwrap(); },
        "he_layer_mass_lower_limit",
    );
}

#[test]
fn termination_rsp_max_num_periods_reached_terminates_with_periods_code() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.rsp_flag = true;
            }).unwrap();
            m.aux.rsp.num_periods = 5;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.rsp_max_num_periods = 4;
            }).unwrap();
        },
        "reached max number of periods",
    );
}

#[test]
fn termination_rsp_grekm_avg_abs_below_limit_terminates_with_empty_code() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.rsp_flag = true;
            }).unwrap();
            m.aux.rsp.num_periods = 12;
            m.aux.rsp.grekm_avg_abs = 1.0e-5;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.rsp.grekm_avg_abs_limit = 1.0e-3;
                __cfg.rsp_max_num_periods = -1;
            }).unwrap();
        },
        "",
    );
}

#[test]
fn termination_delta_nu_scaled_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            let ctx = StepReportContext::compute_checked(m).expect("ctx");
            let o = &m.controls.output;
            let scaled_dnu = o.delta_nu_sun
                * (m.mstar / M_SUN).sqrt()
                * spyres_math::pow3(m.teff / o.astero_teff_sun)
                / spyres_math::pow(ctx.phot.l_lsun, 0.75);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.output.get_delta_nu_from_scaled_solar = true;
                __cfg.ts_stop.delta_nu_lower_limit = scaled_dnu * 2.0;
            }).unwrap();
        },
        "delta_nu_lower_limit",
    );
}

#[test]
fn termination_delta_nu_acoustic_above_upper_limit_terminates_with_upper_limit()
{
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.output.get_delta_nu_from_scaled_solar = false;
                __cfg.ts_stop.delta_nu_upper_limit = 1.0e-6;
            }).unwrap();
        },
        "delta_nu_upper_limit",
    );
}

#[test]
fn termination_delta_pg_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.calculate_brunt_n2 = true;
            }).unwrap();
            m.brunt_n2.fill(1.0);
            let ctx = StepReportContext::compute_checked(m).expect("ctx");
            let (_, _, _, delta_pg) = eval_astero_report_scalars(m, &ctx.phot);
            assert!(delta_pg > 0.0 && delta_pg.is_finite());
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.delta_pg_lower_limit = delta_pg * 2.0;
            }).unwrap();
        },
        "delta_Pg_lower_limit",
    );
}

#[test]
fn termination_delta_pg_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.calculate_brunt_n2 = true;
            }).unwrap();
            m.brunt_n2.fill(1.0);
            let ctx = StepReportContext::compute_checked(m).expect("ctx");
            let (_, _, _, delta_pg) = eval_astero_report_scalars(m, &ctx.phot);
            assert!(delta_pg > 0.0 && delta_pg.is_finite());
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.delta_pg_upper_limit = delta_pg * 0.5;
            }).unwrap();
        },
        "delta_Pg_upper_limit",
    );
}

#[test]
fn termination_abs_diff_lg_lh_lg_ls_below_limit_terminates_with_limit_code() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.abs_diff_lg_lh_lg_ls_limit = 100.0;
        }).unwrap(); },
        "abs_diff_lg_LH_lg_Ls_limit",
    );
}

#[test]
fn termination_teff_below_lower_limit_terminates_with_teff_lower_limit() {
    check_zams_limit(
        |m| { let __val = Some(m.teff * 2.0); m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.teff_lower_limit = __val;
        }).unwrap(); },
        "Teff_lower_limit",
    );
}

#[test]
fn termination_teff_above_upper_limit_terminates_with_teff_upper_limit() {
    check_zams_limit(
        |m| { let __val = Some(m.teff * 0.5); m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.teff_upper_limit = __val;
        }).unwrap(); },
        "Teff_upper_limit",
    );
}

#[test]
fn termination_photosphere_m_sub_m_center_below_limit_terminates_with_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.photosphere_m_sub_m_center_limit = 10.0;
        }).unwrap(); },
        "photosphere_m_sub_M_center_limit",
    );
}

#[test]
fn termination_photosphere_m_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.photosphere_m_lower_limit = 10.0;
        }).unwrap(); },
        "photosphere_m_lower_limit",
    );
}

#[test]
fn termination_photosphere_m_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.photosphere_m_upper_limit = 0.01;
        }).unwrap(); },
        "photosphere_m_upper_limit",
    );
}

#[test]
fn termination_photosphere_r_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            let ctx = StepReportContext::compute_checked(m).expect("ctx");
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.photosphere_r_lower_limit = ctx.phot.r_rsun * 2.0;
            }).unwrap();
        },
        "photosphere_r_lower_limit",
    );
}

#[test]
fn termination_photosphere_r_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            let ctx = StepReportContext::compute_checked(m).expect("ctx");
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.photosphere_r_upper_limit = ctx.phot.r_rsun * 0.5;
            }).unwrap();
        },
        "photosphere_r_upper_limit",
    );
}

#[test]
fn termination_log_teff_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { let __val = Some(safe_log10(m.teff) + 1.0); m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.log_teff_lower_limit = __val;
        }).unwrap(); },
        "log_Teff_lower_limit",
    );
}

#[test]
fn termination_log_teff_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { let __val = Some(safe_log10(m.teff) - 1.0); m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.log_teff_upper_limit = __val;
        }).unwrap(); },
        "log_Teff_upper_limit",
    );
}

#[test]
fn termination_log_tsurf_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { let __val = m.ln_t[0] / LN10 + 1.0; m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.log_tsurf_lower_limit = __val;
        }).unwrap(); },
        "log_Tsurf_lower_limit",
    );
}

#[test]
fn termination_log_tsurf_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { let __val = m.ln_t[0] / LN10 - 1.0; m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.log_tsurf_upper_limit = __val;
        }).unwrap(); },
        "log_Tsurf_upper_limit",
    );
}

#[test]
fn termination_log_rsurf_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            let surf_log_r = spyres_math::log10(m.r[0] / R_SUN);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.log_rsurf_lower_limit = surf_log_r + 1.0;
            }).unwrap();
        },
        "log_Rsurf_lower_limit",
    );
}

#[test]
fn termination_log_rsurf_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            let surf_log_r = spyres_math::log10(m.r[0] / R_SUN);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_rsurf_upper_limit = Some(surf_log_r - 1.0);
            }).unwrap();
        },
        "log_Rsurf_upper_limit",
    );
}

#[test]
fn termination_log_psurf_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            let lim = m.ln_peos[0] / LN10 + 1.0;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.log_psurf_lower_limit = lim;
            }).unwrap();
        },
        "log_Psurf_lower_limit",
    );
}

#[test]
fn termination_log_psurf_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            let lim = m.ln_peos[0] / LN10 - 1.0;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_psurf_upper_limit = Some(lim);
            }).unwrap();
        },
        "log_Psurf_upper_limit",
    );
}

#[test]
fn termination_log_dsurf_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { let __val = m.lnd[0] / LN10 + 1.0; m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.log_dsurf_lower_limit = __val;
        }).unwrap(); },
        "log_Dsurf_lower_limit",
    );
}

#[test]
fn termination_log_dsurf_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { let __val = m.lnd[0] / LN10 - 1.0; m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.log_dsurf_upper_limit = __val;
        }).unwrap(); },
        "log_Dsurf_upper_limit",
    );
}

#[test]
fn termination_log_l_below_lower_limit_terminates_with_log_l_lower_limit() {
    check_zams_limit(
        |m| {
            let surf_log_lum = safe_log10(m.surface_l_lsun());
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_l_lower_limit = Some(surf_log_lum + 1.0);
            }).unwrap();
        },
        "log_L_lower_limit",
    );
}

#[test]
fn termination_log_l_above_upper_limit_terminates_with_log_l_upper_limit() {
    check_zams_limit(
        |m| {
            let surf_log_lum = safe_log10(m.surface_l_lsun());
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.log_l_upper_limit = Some(surf_log_lum - 1.0);
            }).unwrap();
        },
        "log_L_upper_limit",
    );
}

#[test]
fn termination_log_g_below_lower_limit_terminates_with_log_g_lower_limit() {
    check_zams_limit(
        |m| { let __val = Some(safe_log10(m.grav[0]) + 1.0); m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.log_g_lower_limit = __val;
        }).unwrap(); },
        "log_g_lower_limit",
    );
}

#[test]
fn termination_log_g_above_upper_limit_terminates_with_log_g_upper_limit() {
    check_zams_limit(
        |m| { let __val = Some(safe_log10(m.grav[0]) - 1.0); m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.log_g_upper_limit = __val;
        }).unwrap(); },
        "log_g_upper_limit",
    );
}

#[test]
fn termination_power_nuc_burn_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.power_nuc_burn_upper_limit = Some(0.0);
        }).unwrap(); },
        "power_nuc_burn_upper_limit",
    );
}

#[test]
fn termination_power_h_burn_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.power_h_burn_upper_limit = Some(0.0);
        }).unwrap(); },
        "power_h_burn_upper_limit",
    );
}

#[test]
fn termination_power_he_burn_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.power_he_burn_upper_limit = Some(-1.0);
        }).unwrap(); },
        "power_he_burn_upper_limit",
    );
}

#[test]
fn termination_power_z_burn_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.power_z_burn_upper_limit = Some(-1.0);
        }).unwrap(); },
        "power_z_burn_upper_limit",
    );
}

#[test]
fn termination_power_nuc_burn_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.power_nuc_burn_lower_limit = Some(1.0e20);
        }).unwrap(); },
        "power_nuc_burn_lower_limit",
    );
}

#[test]
fn termination_power_h_burn_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.power_h_burn_lower_limit = Some(1.0e20);
        }).unwrap(); },
        "power_h_burn_lower_limit",
    );
}

#[test]
fn termination_power_he_burn_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.power_he_burn_lower_limit = Some(1.0e20);
        }).unwrap(); },
        "power_he_burn_lower_limit",
    );
}

#[test]
fn termination_power_z_burn_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.power_z_burn_lower_limit = Some(1.0e20);
        }).unwrap(); },
        "power_z_burn_lower_limit",
    );
}

#[test]
fn termination_center_ye_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.center_ye_lower_limit = 1.0;
        }).unwrap(); },
        "center_Ye_lower_limit",
    );
}

#[test]
fn termination_center_r_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.center_r_lower_limit = Some(1.0e10);
        }).unwrap(); },
        "center_R_lower_limit",
    );
}

#[test]
fn termination_fe_core_infall_above_limit_terminates_with_limit() {
    check_zams_limit(
        |m| {
            m.aux.step_hist.core_infall_rebound_cms = (2.0e8, 0.0, 0.0);
            m.aux.step_hist.total_energy_end = -1.0e48;
            m.aux.step_hist.error_in_energy_conservation = 0.0;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.fe_core_infall_limit = 1.0e8;
            }).unwrap();
        },
        "fe_core_infall_limit",
    );
}

#[test]
fn termination_non_fe_core_infall_above_limit_terminates_with_limit() {
    check_zams_limit(
        |m| {
            m.aux.step_hist.core_infall_rebound_cms = (0.0, 2.0e8, 0.0);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.non_fe_core_infall_limit = Some(1.0e8);
            }).unwrap();
        },
        "non_fe_core_infall_limit",
    );
}

#[test]
fn termination_non_fe_core_rebound_above_limit_terminates_with_limit() {
    check_zams_limit(
        |m| {
            m.aux.step_hist.core_infall_rebound_cms = (0.0, 0.0, 2.0e8);
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.non_fe_core_rebound_limit = 1.0e8;
            }).unwrap();
        },
        "non_fe_core_rebound_limit",
    );
}

#[test]
fn termination_v_div_csound_surf_above_limit_terminates_with_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.v_flag = true;
            }).unwrap();
            m.v[0] = 5.0 * m.csound[0];
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.v_div_csound_surf_limit = 1.0;
            }).unwrap();
        },
        "v_div_csound_surf_limit",
    );
}

#[test]
fn termination_v_div_csound_max_above_limit_terminates_with_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.u_flag = true;
            }).unwrap();
            m.u[2] = 5.0 * m.csound[2];
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.v_div_csound_max_limit = 1.0;
            }).unwrap();
        },
        "v_div_csound_max_limit",
    );
}

#[test]
fn termination_gamma1_below_limit_terminates_with_gamma1_limit() {
    check_zams_limit(|m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.gamma1_limit = 5.0;
    }).unwrap(); }, "gamma1_limit");
}

#[test]
fn termination_pgas_div_p_below_limit_terminates_with_pgas_div_p_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.pgas_div_p_limit = 2.0;
                __cfg.ts_stop.pgas_div_p_limit_max_q = 1.0;
            }).unwrap();
        },
        "Pgas_div_P_limit",
    );
}

#[test]
fn termination_lnuc_div_l_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.lnuc_div_l_lower_limit = 1.0e10;
        }).unwrap(); },
        "Lnuc_div_L_lower_limit",
    );
}

#[test]
fn termination_lnuc_div_l_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| { m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
            __cfg.ts_stop.lnuc_div_l_upper_limit = -1.0;
        }).unwrap(); },
        "Lnuc_div_L_upper_limit",
    );
}

#[test]
fn termination_v_surf_div_v_kh_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.u_flag = true;
            }).unwrap();
            m.u[0] = 0.0;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.v_surf_div_v_kh_lower_limit = 1.0;
            }).unwrap();
        },
        "v_surf_div_v_kh_lower_limit",
    );
}

#[test]
fn termination_v_surf_div_v_kh_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.u_flag = true;
            }).unwrap();
            m.u[0] = 1.0e9;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.v_surf_div_v_kh_upper_limit = Some(1.0);
            }).unwrap();
        },
        "v_surf_div_v_kh_upper_limit",
    );
}

#[test]
fn termination_v_surf_div_v_esc_above_limit_terminates_with_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.u_flag = true;
            }).unwrap();
            m.u[0] = 1.0e10;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.v_surf_div_v_esc_limit = Some(1.0);
            }).unwrap();
        },
        "v_surf_div_v_esc_limit",
    );
}

#[test]
fn termination_v_surf_kms_above_limit_terminates_with_v_surf_kms_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.u_flag = true;
            }).unwrap();
            m.u[0] = 5.0e7;
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.v_surf_kms_limit = 100.0;
            }).unwrap();
        },
        "v_surf_kms_limit",
    );
}

#[test]
fn termination_cumulative_extra_heating_above_limit_terminates_with_limit() {
    check_zams_limit(
        |m| {
            m.aux.step_hist.cumulative_extra_heating = 10.0;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.stop_when_reach_this_cumulative_extra_heating = 5.0;
    }).unwrap();
        },
        "cumulative extra heating",
    );
}

#[test]
fn termination_lnuc_div_l_zams_below_limit_terminates_with_zams_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.stop_near_zams = true;
                __cfg.lnuc_div_l_zams_limit = -1.0;
            }).unwrap();
        },
        "Lnuc_div_L_zams_limit",
    );
}

#[test]
fn termination_shock_mass_upper_limit_terminates_with_shock_mass_upper_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.u_flag = true;
            }).unwrap();
            for k in (m.nz / 2)..m.nz {
                m.u[k] = 3.0 * m.csound[k];
            }
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.ts_stop.shock_mass_upper_limit = 0.01;
            }).unwrap();
        },
        "shock_mass_upper_limit",
    );
}

#[test]
fn termination_xa_central_below_lower_limit_terminates_with_lower_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.xa_central_lower_limit_species = vec![String::from(" "), String::from("h1")];
                __cfg.xa_central_lower_limit = vec![0.9, 0.99];
            }).unwrap();
        },
        "xa_central_lower_limit",
    );
}

#[test]
fn termination_xa_central_above_upper_limit_terminates_with_upper_limit() {
    check_zams_limit(
        |m| {
            m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
                __cfg.xa_central_upper_limit_species = vec![String::from("h1")];
                __cfg.xa_central_upper_limit = vec![0.05];
            }).unwrap();
        },
        "xa_central_upper_limit",
    );
}

#[test]
fn termination_stop_at_phase_zams_on_zams_model_completes_without_error() {
    let mut m_ctx = base_zams_1m();
    m_ctx.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.stop_at_phase_zams = true;
    }).unwrap();
    m_ctx.aux.step_hist.phase_of_evolution = 2;
    let out =
        do_check_limits(&mut m_ctx, None, false).expect("do_check_limits");
    assert!(matches!(
        out,
        LimitCheckOutcome::Terminate { .. } | LimitCheckOutcome::KeepGoing
    ));
}

#[test]
fn timestep_diffusion_steps_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.do_element_diffusion = true;
    }).unwrap();
    m.aux.step_hist.num_diffusion_solver_steps = 999;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.diffusion_steps_hard_limit = 500;
    }).unwrap();
    trigger_retry(&mut m, "num_diffusion_solver_steps");
}

#[test]
fn timestep_diffusion_steps_above_soft_limit_shrinks_dt_next() {
    let mut m = base_zams_1m();
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.do_element_diffusion = true;
        __cfg.ts_stop.diffusion_steps_limit = 100;
    }).unwrap();
    m.aux.step_hist.num_diffusion_solver_steps = 250;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.output.report_dt_hard_limit_retries = true;
    }).unwrap();
    let (act, rep) = timestep_controller(&mut m);
    assert_eq!(act, TimestepAction::KeepGoing);
    assert!(rep.dt_next < m.dt);
}

#[test]
fn timestep_dx_limit_species_decrease_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let sp = m.species;
    let kc = m.nz - 2;
    for k in 0..m.nz {
        m.d_mix[k] = 0.0;
    }
    m.aux.mixing.mix_bdy_q.clear();
    m.aux.mixing.mix_bdy_loc.clear();
    m.xa[kc * sp] = 0.2;
    m.xa_old[kc * sp] = 0.8;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.dx_limit_species[0] = String::from("h1");
        __cfg.ts_stop.dx_limit_min_x[0] = 0.05;
        __cfg.ts_stop.dx_hard_limit[0] = 0.1;
        __cfg.ts_stop.dx_decreases_only[0] = true;
    }).unwrap();
    trigger_retry(&mut m, "dX");
}

#[test]
fn timestep_dx_div_x_at_high_t_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let sp = m.species;
    let kc = m.nz - 2;
    for k in 0..m.nz {
        m.d_mix[k] = 0.0;
    }
    m.aux.mixing.mix_bdy_q.clear();
    m.aux.mixing.mix_bdy_loc.clear();
    m.xa[kc * sp] = 0.2;
    m.xa_old[kc * sp] = 0.8;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.dx_limit_species[0] = String::from("X");
        __cfg.ts_stop.dx_limit_species[1] = String::from("h1");
        __cfg.ts_stop.dx_div_x_limit_min_x[1] = 0.05;
        __cfg.ts_stop.dx_div_x_at_high_t_limit_lgt_min[1] = 2.0;
        __cfg.ts_stop.dx_div_x_at_high_t_hard_limit[1] = 0.5;
    }).unwrap();
    trigger_retry(&mut m, "dX_div_X");
}

#[test]
fn timestep_dx_nuc_drop_above_hard_limit_triggers_retry() {
    let mut m = base_layered_core_4m();
    let sp = m.species;
    let ic12 = iso_slot(&m, "c12").expect("c12");
    let kc = m.nz / 2;
    m.dt = 1.0e5 * SECYER;
    m.xa[kc * sp + ic12] = 0.20;
    m.xa_old[kc * sp + ic12] = 0.90;
    m.dxdt_nuc[kc * sp + ic12] = -1.0e-5 / SECYER;
    m.sig[kc] = 1.0e20;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.dx_nuc_drop_min_x_limit = 1.0e-4;
        __cfg.ts_stop.dx_nuc_drop_hard_limit = 0.01;
    }).unwrap();
    trigger_retry(&mut m, "dX_nuc_drop_hard_limit");
}

#[test]
fn timestep_dx_nuc_drop_at_high_t_keeps_going_with_finite_dt_next() {
    let mut m = base_layered_core_4m();
    let sp = m.species;
    let ic12 = iso_slot(&m, "c12").expect("c12");
    let kc = m.nz / 2;
    m.dt = 1.0e5 * SECYER;
    m.xa[kc * sp + ic12] = 0.20;
    m.xa_old[kc * sp + ic12] = 0.50;
    m.dxdt_nuc[kc * sp + ic12] = -1.0e-6 / SECYER;
    m.ln_t[0] = 9.5 * LN10;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.dx_nuc_drop_limit_at_high_t = 0.01;
    }).unwrap();
    let (act, rep) = timestep_controller(&mut m);
    assert_eq!(act, TimestepAction::KeepGoing);
    assert!(rep.dt_next > 0.0 && rep.dt_next.is_finite());
}

#[test]
fn timestep_delta_lge_hard_limit_retry_without_report_triggers_retry() {
    assert!(matches!(
        run_delta_lge_hard_limit(false),
        TimestepAction::Retry(_)
    ));
}

#[test]
fn timestep_delta_lge_hard_limit_with_report_returns_terminate() {
    assert!(matches!(
        run_delta_lge_hard_limit(true),
        TimestepAction::Terminate(_)
    ));
}

#[test]
fn timestep_lgl_nuc_cat_above_hard_limit_triggers_retry() {
    let mut m = base_layered_core_4m();
    let kc = m.nz / 2;
    m.aux.mixing.mix_bdy_q.clear();
    m.aux.mixing.mix_bdy_loc.clear();
    m.aux.eps_nuc_categories[kc][0] = 1.0e8;
    m.lum_by_category_start[kc][0] = 1.0;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.lgl_nuc_cat_burn_min = 0.0;
        __cfg.ts_stop.delta_lgl_nuc_cat_hard_limit = 0.1;
    }).unwrap();
    trigger_retry(&mut m, "lgL_nuc_cat");
}

#[test]
fn timestep_delta_lgt_max_above_hard_limit_triggers_retry() {
    let mut m = base_layered_core_4m();
    let kc = m.nz - 1;
    m.ln_t[kc] = 9.6 * LN10;
    m.ln_t_start[kc] = 7.0 * LN10;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lgt_max_limit_only_after_near_zams = false;
        __cfg.ts_stop.delta_lgt_max_limit_lgt_min = 6.0;
        __cfg.ts_stop.delta_lgt_max_hard_limit = 0.5;
    }).unwrap();
    trigger_retry(&mut m, "delta_lgT_max");
}

#[test]
fn timestep_delta_lgt_max_at_high_t_above_hard_limit_triggers_retry() {
    let mut m = base_layered_core_4m();
    let kc = m.nz - 1;
    m.ln_t[kc] = 9.6 * LN10;
    m.ln_t_start[kc] = 8.0 * LN10;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lgt_max_at_high_t_limit_lgt_min = 9.0;
        __cfg.ts_stop.delta_lgt_max_at_high_t_hard_limit = 0.2;
    }).unwrap();
    trigger_retry(&mut m, "delta_lgT_max_at_high_T");
}

#[test]
fn timestep_delta_ye_hight_above_hard_limit_triggers_retry() {
    let mut m = base_layered_core_4m();
    let kc = m.nz - 1;
    m.t[kc] = 5.0e9;
    m.ye[kc] = 0.40;
    m.ye_start[kc] = 0.50;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.mint_for_hight_ye_limit = 1.0e8;
        __cfg.ts_stop.delta_ye_hight_hard_limit = 0.01;
    }).unwrap();
    trigger_retry(&mut m, "delta_Ye_highT");
}

#[test]
fn timestep_delta_log_eps_nuc_above_hard_limit_triggers_retry() {
    let mut m = base_layered_core_4m();
    let kc = m.nz / 2;
    m.aux.mixing.conv_bdy_loc.clear();
    m.mixing_type.fill(spyres_const::MixingType::NoMixing);
    m.eps_nuc_start[kc] = 10.0;
    m.eps_nuc[kc] = 1.0e6;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_log_eps_nuc_limit = 0.5;
        __cfg.ts_stop.delta_log_eps_nuc_hard_limit = 1.0;
    }).unwrap();
    trigger_retry(&mut m, "delta_log_eps_nuc");
}

#[test]
fn timestep_delta_lg_xc_cntr_above_hard_limit_triggers_retry() {
    check_lg_x_cntr_retry("c12", "delta_lg_XC_cntr");
}

#[test]
fn timestep_delta_lg_xne_cntr_above_hard_limit_triggers_retry() {
    check_lg_x_cntr_retry("ne20", "delta_lg_XNe_cntr");
}

#[test]
fn timestep_delta_lg_xo_cntr_above_hard_limit_triggers_retry() {
    check_lg_x_cntr_retry("o16", "delta_lg_XO_cntr");
}

#[test]
fn timestep_delta_lg_xsi_cntr_above_hard_limit_triggers_retry() {
    check_lg_x_cntr_retry("si28", "delta_lg_XSi_cntr");
}

#[test]
fn timestep_delta_lg_star_mass_above_hard_limit_triggers_retry() {
    let mut m = base_layered_core_4m();
    m.mstar_old = m.mstar * 0.5;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lg_star_mass_hard_limit = 0.05;
    }).unwrap();
    trigger_retry(&mut m, "delta_lg_star_mass_hard_limit");
}

#[test]
fn timestep_delta_lgl_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    m.lum[0] = 100.0 * L_SUN;
    m.aux.step_hist.l_surf_old = 1.0;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lgl_limit_l_min = -10.0;
        __cfg.ts_stop.delta_lgl_hard_limit = 0.1;
    }).unwrap();
    trigger_retry(&mut m, "delta_lgL");
}

#[test]
fn timestep_delta_hr_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    m.aux.step_hist.l_phot = 100.0;
    m.aux.step_hist.l_phot_old = 1.0;
    m.teff = 1.0e4;
    m.aux.step_hist.teff_old = 5.0e3;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_hr_ds_l = 1.0;
        __cfg.ts_stop.delta_hr_ds_teff = 1.0;
        __cfg.ts_stop.delta_hr_hard_limit = 0.1;
    }).unwrap();
    trigger_retry(&mut m, "delta_HR");
}

#[test]
fn timestep_dt_div_min_dr_div_cs_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let kc = m.nz / 2;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.v_flag = true;
    }).unwrap();
    m.v_start[kc] = 5.0 * m.csound[kc];
    m.aux.abs_du_div_cs[kc] = 5.0;
    m.dt = 1.0e12;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.dt_div_min_dr_div_cs_limit = 0.5;
        __cfg.ts_stop.dt_div_min_dr_div_cs_hard_limit = 1.0;
        __cfg.output.report_min_dr_div_cs = true;
    }).unwrap();
    trigger_retry(&mut m, "dt_div_min_dr_div_cs");
}

#[test]
fn timestep_dt_div_dt_cell_collapse_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.v_flag = true;
    }).unwrap();
    m.dt = 1.0e12;
    m.v[2] = -1.0e8;
    m.v[3] = 1.0e8;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.dt_div_dt_cell_collapse_hard_limit = 0.1;
        __cfg.output.report_dt_hard_limit_retries = true;
    }).unwrap();
    trigger_retry(&mut m, "dt_div_dt_cell_collapse");
}

#[test]
fn timestep_rel_error_in_energy_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    m.aux.doing_relax = false;
    m.aux.step_hist.total_energy_end = -1.0e48;
    m.aux.step_hist.error_in_energy_conservation = 1.0e46;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.hard_limit_for_rel_error_in_energy_conservation = 1.0e-4;
    }).unwrap();
    trigger_retry(&mut m, "hard_limit_for_rel_error_in_energy_conservation");
}

#[test]
fn timestep_dx_nuc_drop_mismatched_dxdt_nuc_len_terminates_with_error() {
    let mut m = base_zams_1m();
    m.dxdt_nuc.clear();
    let (act, _) = timestep_controller(&mut m);
    assert!(
        matches!(
            act,
            TimestepAction::Terminate(ref msg)
                if msg.contains("check_dX_nuc_drop")
        ),
        "expected Terminate for mismatched dxdt_nuc, got {act:?}"
    );
}

#[test]
fn timestep_lgl_h_burn_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let kc = m.nz / 2;
    for row in &mut m.aux.eps_nuc_categories {
        row.fill(0.0);
    }
    m.aux.eps_nuc_categories[kc][0] = L_SUN * 1.0e4 / m.dm[kc];
    m.aux.step_hist.power_h_burn_old = 1.0;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.lgl_h_burn_min = 0.0;
        __cfg.ts_stop.delta_lgl_h_hard_limit = 0.1;
    }).unwrap();
    trigger_retry(&mut m, "check_lgL_H_change");
}

#[test]
fn timestep_lgl_h_burn_dominated_by_he_burn_skips_hard_limit() {
    let mut m = base_zams_1m();
    let kc = m.nz / 2;
    for row in &mut m.aux.eps_nuc_categories {
        row.fill(0.0);
    }
    m.aux.eps_nuc_categories[kc][0] = L_SUN * 100.0 / m.dm[kc];
    m.aux.eps_nuc_categories[kc][2] = L_SUN * 1.0e8 / m.dm[kc];
    m.aux.step_hist.power_h_burn_old = 1.0;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.lgl_h_burn_min = 0.0;
        __cfg.ts_stop.lgl_h_burn_relative_limit = 3.0;
        __cfg.ts_stop.delta_lgl_h_hard_limit = 0.1;
        __cfg.ts_stop.delta_lgl_he_limit = -1.0;
        __cfg.ts_stop.delta_lgl_he_hard_limit = -1.0;
        __cfg.ts_stop.never_skip_hard_limits = true;
    }).unwrap();
    m.aux.step_hist.timestep_hold = -111;
    let (act, _) = timestep_controller(&mut m);
    assert_eq!(act, TimestepAction::KeepGoing);
}

#[test]
fn timestep_lgl_nuc_drop_above_soft_limit_shrinks_dt_next() {
    let mut m = base_zams_1m();
    let kc = m.nz / 2;
    m.eps_nuc.fill(0.0);
    m.eps_nuc[kc] = L_SUN * 10.0 / m.dm[kc];
    m.aux.step_hist.power_nuc_burn_old = 1.0e4;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.lgl_nuc_burn_min = 0.5;
        __cfg.ts_stop.lgl_nuc_drop_factor = 0.5;
        __cfg.ts_stop.delta_lgl_nuc_limit = 0.2;
    }).unwrap();
    let (act, rep) = timestep_controller(&mut m);
    assert_eq!(act, TimestepAction::KeepGoing);
    assert_eq!(rep.reason, TimestepLimitReason::LuminosityChange);
    assert!(rep.dt_next < m.dt);
}

#[test]
fn timestep_delta_lgrho_cntr_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let kc = m.nz - 1;
    m.lnd[kc] = m.lnd_start[kc] + 2.0 * LN10;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lgrho_cntr_hard_limit = 0.5;
    }).unwrap();
    trigger_retry(&mut m, "delta_lgRho_cntr");
}

#[test]
fn timestep_delta_lgp_cntr_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let kc = m.nz - 1;
    m.ln_peos[kc] = m.ln_peos_start[kc] + 2.0 * LN10;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_lgp_cntr_hard_limit = 0.5;
    }).unwrap();
    trigger_retry(&mut m, "delta_lgP_cntr");
}

#[test]
fn timestep_delta_dx_div_x_cntr_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let kc = m.nz - 1;
    let sp = m.species;
    let ih1 = iso_slot(&m, "h1").expect("h1");
    m.xa[kc * sp + ih1] = 0.10;
    m.xa_old[kc * sp + ih1] = 0.70;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_dx_div_x_cntr_min = 1.0e-4;
        __cfg.ts_stop.delta_dx_div_x_cntr_max = 1.0;
        __cfg.ts_stop.delta_dx_div_x_cntr_hard_limit = 0.5;
    }).unwrap();
    trigger_retry(&mut m, "delta_dX_div_X_cntr");
}

#[test]
fn timestep_delta_xh_cntr_above_hard_limit_triggers_retry() {
    let mut m = base_zams_1m();
    let kc = m.nz - 1;
    let sp = m.species;
    let ih1 = iso_slot(&m, "h1").expect("h1");
    m.xa[kc * sp + ih1] = 0.20;
    m.xa_old[kc * sp + ih1] = 0.70;
    m.override_controls_with("test:cov4a1_termination_and_dt_limits", "test setup", |__cfg| {
        __cfg.ts_stop.delta_xh_cntr_hard_limit = 0.1;
    }).unwrap();
    trigger_retry(&mut m, "delta_XH_cntr");
}
