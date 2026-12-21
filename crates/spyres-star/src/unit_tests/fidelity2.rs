// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for Stage `Fidelity-2` (`#113`):
//! - Brassard et al. (1991) finite-difference EOS `do_brunt_b` vs. ideal
//!   $\nabla_\mu$ estimate and `brunt_n2_composition_term` (`brunt.f90`).
//! - `set_mlt_vars` dispatch to `set_semiconvection`, `set_thermohaline`, and
//!   `set_tdc`, plus `mlt_vc = 3 * D / Lambda` for semiconvective and
//!   thermohaline faces (`turb/private/semiconvection.f90:82, 120`,
//!   `turb/public/turb.f90:74`, `star/private/turb_info.f90:263`).
//! - Rotational distortion $(f_P, f_T, i_{\mathrm{rot}})$ coupling into
//!   `set_mlt_vars`, `do_brunt_n2`, `set_rotation_mixing_info`, and
//!   `do_solve_omega_mix` (`hydro_rotation.f90`, `solve_omega_mix.f90`).
//! - Multi-isotope C/N/O/Ne summation in `do_kap` (`micro.f90:694-702`),
//!   `eval_nugis_lamers_wind` (`winds.f90:459-462`), and spectator-normalized
//!   `do_phase_separation` (`phase_separation.f90:253`).

use spyres_const::{MixingType, L_SUN, M_SUN};
use spyres_turb::{MltOption, SemiconvectionOption, ThermohalineOption};

use crate::controls::{AtmOption, StarControls, StarJobControls};
use crate::hydro::rotation::{
    set_rotation_info, use_xh_to_update_i_rot_and_j_rot,
};
use crate::hydro::vars::{
    do_brunt_b, do_brunt_n2, eval_surf_bc, set_hydro_vars, set_mlt_vars,
};
use crate::init::zams::load_zams_model;
use crate::micro::micro::{change_model_network, do_kap, set_basic_vars};
use crate::mix::premix::do_phase_separation;
use crate::rotation::mix_info::set_rotation_mixing_info;
use crate::rotation::omega_mix::{do_solve_omega_mix, OmegaMixOutcome};
use crate::state::star_ad::{I_LND_00, I_LNR_00, I_LNT_00, I_L_00};
use crate::winds::winds::{
    eval_dutch_wind, eval_nugis_lamers_wind, DutchLowTScheme,
};

fn solar_zams_controls() -> StarControls {
    StarControls {
        zbase: 0.02,
        ..StarControls::default()
    }
}

// Internal `#146` regression snapshot locking SPYRES's Brassard et al. (1991)
// finite-difference EOS Brunt $B$ calculation and qualitative $\nabla_\mu$
// regime behavior; this is NOT an external MESA oracle.
#[test]
fn regression_snapshot_brunt_b_brassard_eos_finite_difference() {
    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    set_hydro_vars(&mut model, true, true).expect("set_hydro_vars");

    let k_test = model.nz / 2;
    let nc = model.species;
    // Create a stabilizing composition jump at face `k_test` (higher He4 in cell `k_test` than `k_test - 1`)
    // while adjusting `lnd[k_test]` to preserve hydrostatic pressure `P[k_test]`.
    let p_orig = model.peos[k_test];
    model.xa[(k_test - 1) * nc] = 0.70;
    model.xa[(k_test - 1) * nc + 2] = 0.28;
    model.xa[k_test * nc] = 0.66;
    model.xa[k_test * nc + 2] = 0.32;
    set_basic_vars(&mut model).expect("set_basic_vars");
    crate::micro::micro::do_eos(&mut model).expect("do_eos");
    let dln_rho_hse = spyres_math::log(p_orig / model.peos[k_test])
        / model.chi_rho[k_test].max(0.5);
    model.lnd[k_test] += dln_rho_hse;
    set_basic_vars(&mut model).expect("set_basic_vars HSE");
    crate::micro::micro::do_eos(&mut model).expect("do_eos HSE");

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = true;
        ctl_mut.use_ledoux_criterion = true;
    }).unwrap();

    let expected_brunt_b_mhm = |m: &crate::StarModel, k: usize| {
        let eos_ctx = crate::micro::micro::EosZoneContext::new(&m.chem_id)
            .expect("EosZoneContext");
        let rho_f = m.get_face_value(&m.rho, k);
        let t_f = m.get_face_value(&m.t, k);
        let chi_t_f = m.get_face_value(&m.chi_t, k);
        let chi_rho_f = m.get_face_value(&m.chi_rho, k);
        let log_t_face = spyres_math::log10(t_f);
        let log_rho_face = spyres_math::log10(rho_f);
        let prad_f = spyres_const::CRAD * t_f * t_f * t_f * t_f / 3.0;
        let xa_00 = &m.xa[k * nc..(k + 1) * nc];
        let xa_m1 = &m.xa[(k - 1) * nc..k * nc];
        let out_00 = eos_ctx
            .eval_cell(
                0,
                xa_00,
                rho_f,
                log_rho_face,
                t_f,
                log_t_face,
                &m.eos_config,
            )
            .expect("eos_00");
        let ln_p1 = spyres_math::log(
            prad_f + spyres_math::exp(out_00.res[spyres_eos::I_LN_PGAS]),
        );
        let out_m1 = eos_ctx
            .eval_cell(
                0,
                xa_m1,
                rho_f,
                log_rho_face,
                t_f,
                log_t_face,
                &m.eos_config,
            )
            .expect("eos_m1");
        let ln_p2 = spyres_math::log(
            prad_f + spyres_math::exp(out_m1.res[spyres_eos::I_LN_PGAS]),
        );
        let delta_lnp = m.ln_peos[k - 1] - m.ln_peos[k];
        assert!(delta_lnp <= -1.0e-50);
        let mut b = (ln_p1 - ln_p2) / delta_lnp / chi_t_f;
        if m.controls.use_mass_corrections {
            let delta_ln_mbar = spyres_math::log(m.aux.mass_correction[k - 1])
                - spyres_math::log(m.aux.mass_correction[k]);
            b -= chi_rho_f * delta_ln_mbar / delta_lnp / chi_t_f;
        }
        b
    };

    // #146 qualitative sanity estimate for fully ionized / radiation-significant
    // grad_mu regimes (internal regression snapshot, not an external oracle).
    let gradmux_approx = |m: &crate::StarModel, k: usize| {
        let chi_t_f = m.get_face_value(&m.chi_t, k);
        let chi_rho_f = m.get_face_value(&m.chi_rho, k);
        let dlnp = m.ln_peos[k - 1] - m.ln_peos[k];
        let dln_mu = spyres_math::log1p((m.mu[k - 1] - m.mu[k]) / m.mu[k]);
        (chi_rho_f / chi_t_f) * (dln_mu / dlnp)
    };

    // Internal `#146` snapshot check (not an external MESA oracle).
    let sentinel = 1.23456789;
    model.aux.brunt_n2_composition_term[k_test] = sentinel;
    do_brunt_b(&mut model).expect("do_brunt_b Brassard");
    let b_brassard = model.aux.mixing.unsmoothed_brunt_b[k_test];
    let b_snapshot = expected_brunt_b_mhm(&model, k_test);
    assert_eq!(
        b_brassard.to_bits(),
        b_snapshot.to_bits(),
        "unsmoothed_brunt_b must match internal #146 finite-difference snapshot"
    );
    assert!(
        b_brassard > 0.0 && model.brunt_b[k_test] > 0.0,
        "stabilizing He gradient must give B > 0 in Brassard form, got unsmoothed={b_brassard}, smoothed={}",
        model.brunt_b[k_test]
    );
    assert_eq!(
        model.aux.brunt_n2_composition_term[k_test], sentinel,
        "do_brunt_b must not overwrite brunt_n2_composition_term (#685)"
    );
    let b_gradmux = gradmux_approx(&model, k_test);
    let rel_diff =
        (b_brassard - b_gradmux).abs() / b_gradmux.abs().max(1.0e-12);
    assert!(
        rel_diff < 0.15,
        "Brassard ({b_brassard}) and #146 grad_mu sanity estimate ({b_gradmux}) should stay in the same regime (rel_diff={rel_diff})"
    );

    // 2. Verify `do_brunt_n2` populates `model.aux.brunt_n2_composition_term`
    set_mlt_vars(&mut model).expect("set_mlt_vars");
    do_brunt_n2(&mut model).expect("do_brunt_n2");
    assert!(
        model.aux.brunt_n2_composition_term[k_test] > 0.0,
        "brunt_n2_composition_term must be positive at stabilizing composition jump"
    );

    // 3. Verify radiation-significant regime (high T where P_rad is comparable to P_gas)
    model.ln_t[k_test - 1] += 1.2;
    model.ln_t[k_test] += 1.2;
    set_basic_vars(&mut model).expect("set_basic_vars high-T");
    crate::micro::micro::do_eos(&mut model).expect("do_eos high-T");
    do_brunt_b(&mut model).expect("do_brunt_b Brassard high-T");
    let b_mhm_rad = model.aux.mixing.unsmoothed_brunt_b[k_test];
    let b_snapshot_rad = expected_brunt_b_mhm(&model, k_test);
    assert_eq!(
        b_mhm_rad.to_bits(),
        b_snapshot_rad.to_bits(),
        "high-T unsmoothed_brunt_b must match internal #146 finite-difference snapshot"
    );
    let b_gradmu_rad = gradmux_approx(&model, k_test);
    let rel_diff_rad =
        (b_mhm_rad - b_gradmu_rad).abs() / b_gradmu_rad.abs().max(1.0e-12);
    assert!(
        rel_diff_rad < 0.15,
        "MHM ({b_mhm_rad}) and #146 grad_mu sanity estimate ({b_gradmu_rad}) must stay in the same regime (rel_diff={rel_diff_rad})"
    );
}

#[test]
fn test_eval_face_mlt_semiconvection_thermohaline_and_tdc_dispatch() {
    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    // A new star has `okay_to_set_mlt_vc = .false.` until
    // `finish_load_model` sets it (`star/private/init.f90:541`,
    // `star/private/read_model.f90:157-159`); this test calls the MLT
    // routines directly, so it sets the flag as `finish_load_model` would.
    model.aux.okay_to_set_mlt_vc = true;
    set_hydro_vars(&mut model, true, true).expect("set_hydro_vars");

    // Pick a radiative interior face `k_rad`
    let k_rad = (1..model.nz)
        .find(|&k| model.mixing_type[k] == MixingType::NoMixing)
        .expect("radiative face in 1 Msun ZAMS");

    // 1. Semiconvection: grad_ad < grad_r < grad_L (B > 0)
    let grada_k = model.grada[k_rad];
    let gradr_k = model.gradr[k_rad];
    // Boost luminosity at `k_rad` so `gradr > grada`, and set `brunt_b[k_rad]` so `gradl > gradr`
    if gradr_k <= grada_k {
        let boost = (grada_k * 1.25) / gradr_k.max(1.0e-6);
        model.lum[k_rad] *= boost;
    }
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_ledoux_criterion = true;
        ctl_mut.alpha_semiconvection = 0.1;
        ctl_mut.semiconvection_option = SemiconvectionOption::Langer85;
    }).unwrap();
    model.aux.mixing.gradl_composition_term[k_rad] = 0.50;
    set_mlt_vars(&mut model).expect("set_mlt_vars with semiconvection");
    assert_eq!(
        model.aux.mixing.mlt_mixing_type[k_rad],
        MixingType::SemiconvectiveMixing,
        "face with grada < gradr < gradL and alpha_semiconvection > 0 must be SemiconvectiveMixing"
    );
    assert!(model.mlt_d[k_rad] > 0.0);
    // Literal provenance (#155): pre-#262 asserted `mlt_vc == 0.0`, which
    // departed from upstream MESA 26.4.1. Upstream sets `conv_vel = 3*D/Lambda`
    // (`turb/private/semiconvection.f90:82, 120`) and stores it in `mlt_vc`
    // (`star/private/turb_info.f90:263`).
    let expected_sc_vc =
        3.0 * model.mlt_d[k_rad] / model.aux.mixing.mlt_mixing_length[k_rad];
    assert!(
        (model.mlt_vc[k_rad] - expected_sc_vc).abs()
            <= 1.0e-12 * expected_sc_vc.abs().max(1.0),
        "semiconvection mlt_vc must equal 3*D/Lambda: got {}, want {expected_sc_vc}",
        model.mlt_vc[k_rad]
    );

    // 2. Thermohaline mixing: grad_r < grad_ad and B < 0
    model.lum[k_rad] *= 0.2;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.alpha_semiconvection = 0.0;
        ctl_mut.thermohaline_coeff = 2.0;
        ctl_mut.thermohaline_option = ThermohalineOption::Kippenhahn;
    }).unwrap();
    model.aux.mixing.gradl_composition_term[k_rad] = -0.05;
    set_mlt_vars(&mut model).expect("set_mlt_vars with thermohaline");
    assert_eq!(
        model.aux.mixing.mlt_mixing_type[k_rad],
        MixingType::ThermohalineMixing,
        "face with gradr < grada, B < 0, and thermohaline_coeff > 0 must be ThermohalineMixing"
    );
    assert!(model.mlt_d[k_rad] > 0.0);
    // Literal provenance (#155): pre-#262 asserted `mlt_vc == 0.0` and #262
    // dropped the check. Upstream `set_thermohaline` sets `conv_vel = 3*D/Lambda`
    // (`turb/public/turb.f90:74`, stored at `star/private/turb_info.f90:263`).
    let expected_th_vc =
        3.0 * model.mlt_d[k_rad] / model.aux.mixing.mlt_mixing_length[k_rad];
    assert!(
        (model.mlt_vc[k_rad] - expected_th_vc).abs()
            <= 1.0e-12 * expected_th_vc.abs().max(1.0),
        "thermohaline mlt_vc must equal 3*D/Lambda: got {}, want {expected_th_vc}",
        model.mlt_vc[k_rad]
    );

    // 3. Time-Dependent Convection (`MltOption::Tdc`)
    let k_conv = (1..model.nz)
        .find(|&k| {
            model.aux.mixing.mlt_mixing_type[k] == MixingType::ConvectiveMixing
        })
        .expect("convective face in 1 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mlt_option = MltOption::Tdc;
    }).unwrap();
    model.dt = 1.0e4;
    model.aux.have_mlt_vc = true;
    model.aux.mlt_vc_old[k_conv] = model.mlt_vc[k_conv].max(1.0e3);
    set_mlt_vars(&mut model).expect("set_mlt_vars with TDC");
    assert_eq!(
        model.aux.mixing.mlt_mixing_type[k_conv],
        MixingType::ConvectiveMixing
    );
    assert!(model.mlt_vc[k_conv] > 0.0);
}

#[test]
fn test_eval_face_mlt_and_brunt_n2_rotational_fp_ft_coupling() {
    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = true;
    }).unwrap();
    set_hydro_vars(&mut model, true, true)
        .expect("set_hydro_vars non-rotating");

    let k = model.nz / 3;
    let hp_nonrot = model.scale_height[k];
    let gradr_nonrot = model.gradr[k];
    let n2_nonrot = model.brunt_n2[k];

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
        ctl_mut.use_gravity_rotation_correction = true;
    }).unwrap();
    model.omega.fill(5.0e-5);
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_rotation_info(&mut model, false);
    let fp_k = model.aux.fp_rot[k];
    let ft_k = model.aux.ft_rot[k];
    assert!((0.75..1.0).contains(&fp_k));
    assert!((0.95..1.0).contains(&ft_k));
    assert!(model.aux.i_rot[k] > (2.0 / 3.0) * model.r[k] * model.r[k]);

    set_mlt_vars(&mut model).expect("set_mlt_vars rotating");
    do_brunt_n2(&mut model).expect("do_brunt_n2");

    // Literal provenance (#155): pre-#262 asserted `hp_ratio == 1.0 / fp_k`,
    // which departed from upstream MESA 26.4.1. Upstream `get_scale_height_face`
    // (`star/private/star_utils.f90:4001`) and `do_brunt_N2`
    // (`star/private/brunt.f90:160`) use spherical `grav = G*m_grav/r^2`;
    // only `gradr` scales by `ft_rot/fp_rot` (`star/private/turb_info.f90:125-126`).
    let hp_ratio = model.scale_height[k] / hp_nonrot;
    assert!(
        (hp_ratio - 1.0).abs() < 1.0e-12,
        "scale_height must match upstream spherical gravity (star_utils.f90:4001): got {hp_ratio}"
    );
    let gradr_ratio = model.gradr[k] / gradr_nonrot;
    assert!(
        (gradr_ratio - ft_k / fp_k).abs() < 1.0e-10,
        "gradr must scale by ft_rot/fp_rot: got {gradr_ratio}, expected {}",
        ft_k / fp_k
    );
    let _ = n2_nonrot;
    set_rotation_mixing_info(&mut model).expect("set_rotation_mixing_info");
    assert_eq!(model.aux.rotmix.d_st.len(), model.nz);
    let gradr_ratio_after = model.gradr[k] / gradr_nonrot;
    assert!(
        (gradr_ratio_after - ft_k / fp_k).abs() < 1.0e-10,
        "set_rotation_mixing_info must not double-scale gradr: got {gradr_ratio_after}, expected {}",
        ft_k / fp_k
    );
}

#[test]
fn test_do_kap_multi_isotope_cno_and_nugis_lamers_and_omega_mix() {
    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    change_model_network(&mut model, "cno_extras_o18_and_ne22.net", None)
        .expect("change network to cno_extras_o18_and_ne22.net");
    set_basic_vars(&mut model).expect("set_basic_vars");
    crate::micro::micro::do_eos(&mut model).expect("do_eos");

    model.override_kap_config_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_type2_opacities = true;
    }).unwrap();
    let j_c12 = model
        .iso_names
        .iter()
        .position(|s| s == "c12")
        .expect("c12");
    let j_c13 = model
        .iso_names
        .iter()
        .position(|s| s == "c13")
        .expect("c13");
    model.xa[j_c12] = 0.05;
    model.xa[j_c13] = 0.0;
    do_kap(&mut model).expect("do_kap all c12");
    let kap_c12 = model.opacity[0];

    model.xa[j_c12] = 0.02;
    model.xa[j_c13] = 0.03;
    do_kap(&mut model).expect("do_kap split c12+c13");
    let kap_split = model.opacity[0];
    assert!(
        (kap_c12 - kap_split).abs() <= 1.0e-12 * kap_c12,
        "do_kap must sum all C isotopes (c12 + c13) identically for Type 2 opacities"
    );

    // Nugis & Lamers (2000) WR wind matches Dutch wind for x_surf < 0.2 at high T
    let w_nl = eval_nugis_lamers_wind(1.0e5 * L_SUN, 0.98, 0.02, 1.0);
    let w_dutch = eval_dutch_wind(
        1.0e5 * L_SUN,
        15.0 * M_SUN,
        5.0 * spyres_const::R_SUN,
        5.0e4,
        0.0,
        0.98,
        0.02,
        DutchLowTScheme::DeJager,
        1.0,
    );
    assert!((w_nl - w_dutch).abs() <= 1.0e-12 * w_nl);

    // `do_solve_omega_mix` total angular momentum conservation with Roche-distorted `i_rot`
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    for k in 0..model.nz {
        model.omega[k] = 1.0e-4 * (1.0 + 0.5 * (k as f64) / (model.nz as f64));
    }
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_rotation_info(&mut model, false);
    let j_before: f64 = (0..model.nz)
        .map(|k| model.dm_bar[k] * model.j_rot[k])
        .sum();
    let nz = model.nz;
    model.aux.am_nu_omega.resize(nz, 0.0);
    model.aux.am_nu_omega[..nz].fill(1.0e12);
    model.aux.am_nu_j.resize(nz, 0.0);
    model.aux.am_nu_j[..nz].fill(0.0);
    assert_eq!(
        do_solve_omega_mix(&mut model, 1.0e5).expect("do_solve_omega_mix"),
        OmegaMixOutcome::KeepGoing,
    );
    let j_after: f64 = (0..model.nz)
        .map(|k| model.dm_bar[k] * model.j_rot[k])
        .sum();
    assert!(
        (j_before - j_after).abs() <= 1.0e-11 * j_before.abs(),
        "do_solve_omega_mix must conserve total angular momentum with model.aux.i_rot"
    );

    // Phase separation with spectator species
    let k_cryst = model.nz / 2;
    for k in 0..model.nz {
        model.gam[k] = if k >= k_cryst { 185.0 } else { 140.0 };
    }
    let eps_ps = do_phase_separation(&mut model, 1.0e9, 175.0, false)
        .expect("do_phase_separation");
    assert_eq!(eps_ps.len(), model.nz);
}

#[test]
fn test_eval_surf_bc_t_tau_opacity_fixed_iterated_varying_and_inlist() {
    use crate::controls::{AtmTTauOpacity, StarError};
    use crate::inlist::parser::InlistBundle;

    // 1. Inlist parsing accepts fixed/iterated/varying + tuning controls with 0
    //    unsupported controls, and rejects invalid `atm_T_tau_opacity` loudly.
    let tmp_dir = std::env::temp_dir().join(format!(
        "spyres_atm_t_tau_opacity_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    for (raw, expected) in [
        ("fixed", AtmTTauOpacity::Fixed),
        ("iterated", AtmTTauOpacity::Iterated),
        ("varying", AtmTTauOpacity::Varying),
    ] {
        let p = tmp_dir.join(format!("inlist_{raw}"));
        std::fs::write(
            &p,
            format!(
                "&controls\n\
                   atm_option = 'T_tau'\n\
                   atm_T_tau_relation = 'Eddington'\n\
                   atm_T_tau_opacity = '{raw}'\n\
                   atm_T_tau_errtol = 1.0d-8\n\
                   atm_T_tau_max_iters = 60\n\
                   atm_T_tau_max_steps = 400\n\
                 /\n"
            ),
        )
        .expect("write inlist");
        let bundle = InlistBundle::from_file(&p)
            .expect("atm_T_tau_opacity inlist must pass strict validation");
        assert_eq!(bundle.validation_report.unsupported_controls.len(), 0);
        assert_eq!(bundle.controls.atm_t_tau_opacity, expected);
        assert!((bundle.controls.atm_t_tau_errtol - 1.0e-8).abs() <= 1.0e-20);
        assert_eq!(bundle.controls.atm_t_tau_max_iters, 60);
        assert_eq!(bundle.controls.atm_t_tau_max_steps, 400);
    }

    let bad = tmp_dir.join("inlist_bad");
    std::fs::write(&bad, "&controls\n  atm_T_tau_opacity = 'bogus'\n/\n")
        .expect("write bad inlist");
    let err = InlistBundle::from_file(&bad)
        .expect_err("invalid atm_T_tau_opacity must fail loudly");
    assert!(matches!(err, StarError::InvalidInput(_)));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 2. Dispatch across Fixed, Iterated, and Varying on a 1 Msun ZAMS model.
    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_option = AtmOption::TTau;
    }).unwrap();
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    // Fixed mode: respects `pextra_factor` and exposes explicit opacity partials.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Fixed;
        ctl_mut.pextra_factor = 1.0;
    }).unwrap();
    eval_surf_bc(&mut model).expect("eval_surf_bc fixed pextra=1");
    let lnp_fixed_p1 = model.ln_peos_surf_ad.val;
    let lnt_fixed = model.ln_t_surf_ad.val;
    assert!(model.ln_peos_surf_ad.d1[I_LND_00].abs() > 0.0);
    assert!(model.ln_peos_surf_ad.d1[I_LNT_00].abs() > 0.0);

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.pextra_factor = 200.0;
    }).unwrap();
    eval_surf_bc(&mut model).expect("eval_surf_bc fixed pextra=200");
    assert!(
        model.ln_peos_surf_ad.val > lnp_fixed_p1,
        "larger pextra_factor must increase fixed T(tau) surface pressure"
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.pextra_factor = 1.0;
    }).unwrap();

    // Perturb `opacity[0]` so Fixed and Iterated diverge sharply.
    let kap_orig = model.opacity[0];
    model.opacity[0] = kap_orig * 3.0;
    eval_surf_bc(&mut model).expect("eval_surf_bc fixed perturbed kap");
    let lnp_fixed_perturbed = model.ln_peos_surf_ad.val;

    // Iterated mode: solves kap self-consistently, zeroing direct (lnd, lnT)
    // cell-0 opacity partials, and matches `ln_r`/`L` central finite differences.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
    }).unwrap();
    model.aux.opacity_start_surf = kap_orig;
    model.aux.doing_struct_burn_mix = true;
    model.aux.solver_iter = 1;
    eval_surf_bc(&mut model).expect("eval_surf_bc iterated in solver iter");
    let lnp_iter_ad = model.ln_peos_surf_ad;
    let lnt_iter_ad = model.ln_t_surf_ad;
    assert_eq!(lnp_iter_ad.d1[I_LND_00], 0.0);
    assert_eq!(lnp_iter_ad.d1[I_LNT_00], 0.0);
    assert!((lnt_iter_ad.val - lnt_fixed).abs() <= 1.0e-12);
    assert!(
        (lnp_iter_ad.val - lnp_fixed_perturbed).abs() > 0.5,
        "iterated T(tau) must converge to self-consistent kap instead of perturbed opacity[0]"
    );

    let eps = 1.0e-5;
    let lnr0 = model.ln_r[0];
    model.ln_r[0] = lnr0 + eps;
    model.r[0] = spyres_math::exp(model.ln_r[0]);
    eval_surf_bc(&mut model).expect("iterated +lnr");
    let lnp_rp = model.ln_peos_surf_ad.val;
    model.ln_r[0] = lnr0 - eps;
    model.r[0] = spyres_math::exp(model.ln_r[0]);
    eval_surf_bc(&mut model).expect("iterated -lnr");
    let lnp_rm = model.ln_peos_surf_ad.val;
    model.ln_r[0] = lnr0;
    model.r[0] = spyres_math::exp(lnr0);
    let fd_iter_lnr = (lnp_rp - lnp_rm) / (2.0 * eps);
    assert!(
        (lnp_iter_ad.d1[I_LNR_00] - fd_iter_lnr).abs()
            <= 1.0e-4 * fd_iter_lnr.abs().max(1.0),
        "iterated dlnP/dlnR analytic={} vs fd={}",
        lnp_iter_ad.d1[I_LNR_00],
        fd_iter_lnr
    );

    // Varying mode: integrates dP/dtau = g/kap(P, T) via `eval_t_tau_varying`.
    // Upstream `atm_t_tau_varying.f90:173-186` finite-differences in `lnTeff`
    // at fixed `g`, so `dlnP/dL`, `dlnT/dL`, and `dlnT/dlnR` match central
    // finite differences while `dlnP/dlnR == -2 * L * dlnP/dL`.
    model.aux.doing_struct_burn_mix = false;
    model.aux.solver_iter = 0;
    model.opacity[0] = kap_orig;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.atm_t_tau_opacity = AtmTTauOpacity::Varying;
    }).unwrap();
    eval_surf_bc(&mut model).expect("eval_surf_bc varying");
    let lnp_var_ad = model.ln_peos_surf_ad;
    let lnt_var_ad = model.ln_t_surf_ad;
    assert_eq!(lnp_var_ad.d1[I_LND_00], 0.0);
    assert_eq!(lnp_var_ad.d1[I_LNT_00], 0.0);
    assert!(lnp_var_ad.val.is_finite());
    assert!(
        (lnp_var_ad.val - lnp_iter_ad.val).abs() > 1.0e-3,
        "varying opacity integration must differ from uniform iterated opacity"
    );

    let l0 = model.lum[0];
    let dl = l0 * eps;
    model.lum[0] = l0 + dl;
    eval_surf_bc(&mut model).expect("varying +L");
    let lnp_lp = model.ln_peos_surf_ad.val;
    let lnt_lp = model.ln_t_surf_ad.val;
    model.lum[0] = l0 - dl;
    eval_surf_bc(&mut model).expect("varying -L");
    let lnp_lm = model.ln_peos_surf_ad.val;
    let lnt_lm = model.ln_t_surf_ad.val;
    model.lum[0] = l0;
    let fd_var_lnp_l = (lnp_lp - lnp_lm) / (2.0 * dl);
    let fd_var_lnt_l = (lnt_lp - lnt_lm) / (2.0 * dl);
    assert!(
        (lnp_var_ad.d1[I_L_00] - fd_var_lnp_l).abs()
            <= 1.0e-3 * fd_var_lnp_l.abs().max(1.0e-30),
        "varying dlnP/dL analytic={} vs fd={}",
        lnp_var_ad.d1[I_L_00],
        fd_var_lnp_l
    );
    assert!(
        (lnt_var_ad.d1[I_L_00] - fd_var_lnt_l).abs()
            <= 1.0e-4 * fd_var_lnt_l.abs().max(1.0e-30),
        "varying dlnT/dL analytic={} vs fd={}",
        lnt_var_ad.d1[I_L_00],
        fd_var_lnt_l
    );
    let exp_dlnp_dlnr = -2.0 * l0 * lnp_var_ad.d1[I_L_00];
    assert!(
        (lnp_var_ad.d1[I_LNR_00] - exp_dlnp_dlnr).abs()
            <= 1.0e-12 * exp_dlnp_dlnr.abs().max(1.0),
        "varying dlnP/dlnR={} must equal -2*L*dlnP/dL={}",
        lnp_var_ad.d1[I_LNR_00],
        exp_dlnp_dlnr
    );
}

#[test]
fn test_627_630_719_688_micro_face_values_tau_checks_and_basic_vars() {
    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("init set_hydro_vars");

    // 1. `#627` (`star/private/micro.f90:90-102`): `set_micro_face_values`
    //    uses `alfa * v[k] + (1 - alfa) * v[k-1]` (`face_value_alfa_beta`) when
    //    `!u_flag` and leaves `p_face_ad` untouched when `u_flag`.
    model.aux.p_face_ad.iter_mut().for_each(|v| v.val = -1.0);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = false;
    }).unwrap();
    crate::micro::micro::set_micro_face_values(&mut model);
    assert_eq!(
        model.aux.p_face_ad[0].val.to_bits(),
        model.peos[0].to_bits()
    );
    let k_asym = (1..model.nz)
        .find(|&k| {
            (model.dq[k - 1] - model.dq[k]).abs() > 1.0e-12 * model.dq[k]
        })
        .expect("asymmetric face in 1 Msun ZAMS");
    let alfa = model.dq[k_asym - 1] / (model.dq[k_asym - 1] + model.dq[k_asym]);
    let expected_p_face =
        alfa * model.peos[k_asym] + (1.0 - alfa) * model.peos[k_asym - 1];
    assert_eq!(
        model.aux.p_face_ad[k_asym].val.to_bits(),
        expected_p_face.to_bits(),
        "set_micro_face_values must match alfa * Peos(k) + (1 - alfa) * Peos(k-1) to 0 ULP"
    );

    model.aux.p_face_ad[1].val = -9.0;
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = true;
    }).unwrap();
    crate::micro::micro::set_micro_face_values(&mut model);
    assert_eq!(model.aux.p_face_ad[1].val, -9.0);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.u_flag = false;
    }).unwrap();

    // 2. `#627` (`star/private/hydro_vars.f90:527`): `do_get_tau` runs even
    //    when `skip_micro_vars` is true (`SetHydroVarsSkips::micro = true`).
    let mut m_skip = model.clone();
    m_skip.tau.fill(-5.0);
    m_skip.aux.p_face_ad.iter_mut().for_each(|v| v.val = -1.0);
    crate::hydro::vars::set_hydro_vars_with_skips(
        &mut m_skip,
        true,
        true,
        crate::hydro::vars::SetHydroVarsSkips {
            micro: true,
            ..crate::hydro::vars::SetHydroVarsSkips::default()
        },
    )
    .expect("set_hydro_vars_with_skips skip_micro=true still computes tau");
    assert_eq!(m_skip.aux.p_face_ad[1].val, -1.0);
    assert!(m_skip.tau[0] > 0.0 && m_skip.tau[m_skip.nz - 1] > m_skip.tau[0]);

    // 2b. `#627` (`star/private/micro.f90:104-105, 221-236`): `do1_neu_kap`
    //     only skips `do_neu` when `skip_kap && skip_neu` are both true.
    let k_hot = model
        .t
        .iter()
        .position(|&t| t >= 1.0e7)
        .expect("1 Msun ZAMS has T >= Tmin_neu zone");
    let mut m_kap_active = model.clone();
    m_kap_active.non_nuc_neu[k_hot] = -99.0;
    crate::micro::cache::eval_raw_microphysics(
        &mut m_kap_active,
        true,
        true,
        true,
        false,
        true,
    )
    .expect("skip_kap=false, skip_neu=true runs do_neu");
    assert!(
        m_kap_active.non_nuc_neu[k_hot] > 0.0,
        "do1_neu_kap must ignore skip_neu when skip_kap=false"
    );

    let mut m_skip_both = model.clone();
    m_skip_both.non_nuc_neu[k_hot] = -99.0;
    crate::micro::cache::eval_raw_microphysics(
        &mut m_skip_both,
        true,
        true,
        true,
        true,
        true,
    )
    .expect("skip_kap=true, skip_neu=true skips do1_neu_kap");
    assert_eq!(
        m_skip_both.non_nuc_neu[k_hot].to_bits(),
        (-99.0_f64).to_bits()
    );

    // 3. `#630` / `#719` (`star/private/star_utils.f90:871-902`): `get_tau` and
    //    `get_tau_checked_inner` return `Ok(())` on valid models, stop at first
    //    non-finite `dtau` without mutating subsequent `tau[k_bad + 1..]` cells,
    //    and return fatal non-retriable `InvalidInput` when `report_ierr` is true
    //    (`star/private/star_utils.f90:866, 895`).
    let mut m_ok_tau = model.clone();
    m_ok_tau.tau.fill(-5.0);
    crate::micro::micro::get_tau(&mut m_ok_tau)
        .expect("public get_tau returns Ok on valid model");
    assert!(m_ok_tau.tau[0] > 0.0);

    let mut m_bad_tau = model.clone();
    let k_bad = m_bad_tau.nz / 2;
    let tau0_orig = m_bad_tau.tau[0];
    m_bad_tau.opacity[k_bad] = f64::NAN;
    m_bad_tau.tau[k_bad + 1] = -77.0;
    let tau_err = crate::micro::micro::get_tau(&mut m_bad_tau)
        .expect_err("NaN opacity must fail get_tau");
    assert!(
        tau_err.is_retriable()
            && (tau_err.to_string().contains("tau")
                || tau_err.to_string().contains("dtau")),
        "expected retriable tau error with report_ierr=false: {tau_err}"
    );
    assert_eq!(m_bad_tau.tau[k_bad + 1], -77.0);
    assert_eq!(m_bad_tau.tau[0].to_bits(), tau0_orig.to_bits());

    let mut m_bad_tau_report = model.clone();
    m_bad_tau_report.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.report_ierr = true;
    }).unwrap();
    m_bad_tau_report.opacity[k_bad] = f64::NAN;
    let tau_fatal = crate::micro::micro::do_get_tau(&mut m_bad_tau_report)
        .expect_err("report_ierr=true must abort fatally on non-finite dtau");
    assert!(
        !tau_fatal.is_retriable()
            && matches!(tau_fatal, crate::controls::StarError::InvalidInput(_))
            && tau_fatal.to_string().contains("mesa_error (report_ierr)"),
        "expected non-retriable mesa_error for report_ierr=true, got: {tau_fatal}"
    );

    // Error on `get_dtau1` rejects bad surface cell without modifying model,
    // and respects `report_ierr` fatal vs retriable split (`star_utils.f90:866`).
    let mut m_bad_surf = model.clone();
    m_bad_surf.opacity[0] = f64::NAN;
    let dtau1_err = crate::micro::micro::get_dtau1(&m_bad_surf)
        .expect_err("get_dtau1 fails on NaN surface opacity");
    assert!(dtau1_err.is_retriable());

    m_bad_surf.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.output.report_ierr = true;
    }).unwrap();
    let dtau1_fatal = crate::micro::micro::get_tau(&mut m_bad_surf).expect_err(
        "get_tau aborts fatally on bad dtau1 when report_ierr=true",
    );
    assert!(
        !dtau1_fatal.is_retriable()
            && matches!(dtau1_fatal, crate::controls::StarError::InvalidInput(_))
            && dtau1_fatal.to_string().contains("mesa_error (report_ierr)"),
        "expected non-retriable mesa_error for dtau1 report_ierr=true, got: {dtau1_fatal}"
    );

    // 4. `#688` (`star/private/hydro_vars.f90:696-760`): `set_basic_vars` lets non-finite
    //    `lnd`/`ln_t` pass through `exp` cleanly; `do_eos` rejects non-finite rho.
    let mut m_inf = model.clone();
    m_inf.lnd[0] = f64::INFINITY;
    m_inf.ln_t[1] = f64::from_bits(0x7FF8_0000_0000_0000);
    set_basic_vars(&mut m_inf)
        .expect("set_basic_vars propagates non-finite state like upstream");
    assert!(m_inf.rho[0].is_infinite());
    assert_eq!(m_inf.t[1].to_bits(), 0x7FF8_0000_0000_0000);
    assert!(
        crate::micro::micro::do_eos(&mut m_inf).is_err(),
        "do_eos must reject infinite density produced by set_basic_vars"
    );
}

// Internal `#146` regression snapshot verifying SPYRES's `eval_superad_reduction`
// uses `beta_ad.powf(0.5)` (distinct by 1 ULP from `sqrt` at `beta = 0.0274`)
// and preserves `I_LND_00` derivatives; this is NOT an external MESA oracle.
#[test]
fn regression_snapshot_888_eval_superad_reduction_uses_powf_half() {
    use crate::state::star_ad::StarAdOrder1;

    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.mix_wind.superad_reduction_gamma_limit = 1.0e-3;
        ctl_mut.mix_wind.superad_reduction_gamma_limit_scale = 1.0;
        ctl_mut.mix_wind.superad_reduction_gamma_inv_scale = 0.0;
        ctl_mut.mix_wind.superad_reduction_limit = -1.0;
        ctl_mut.mix_wind.superad_reduction_diff_grads_limit = 1.0e-3;
    }).unwrap();

    let mut t_f = StarAdOrder1::constant(1.0e6);
    t_f.d1[I_LNT_00] = 1.0e6;
    let p_f = StarAdOrder1::constant(1.0e12);
    // At beta = 0.0274, IEEE-754 pow(beta, -0.5) and 1/sqrt(beta) differ by
    // 1 ULP in `d1[I_LND_00]`, catching any drift away from `beta_ad.powf(0.5)`.
    let mut beta_ad = StarAdOrder1::constant(0.0274);
    beta_ad.d1[I_LND_00] = 0.19;
    let grad_t_f = StarAdOrder1::constant(0.45);
    let gradr_ad = StarAdOrder1::constant(0.55);
    let gradl_f = StarAdOrder1::constant(0.40);

    let (gamma_factor, gradr_scaled) =
        crate::hydro::vars::eval_superad_reduction(
            &model.controls.mix_wind,
            t_f,
            p_f,
            beta_ad,
            grad_t_f,
            gradr_ad,
            gradl_f,
        );

    let expected_from = |beta_half: StarAdOrder1| {
        let lrad_div_ledd =
            (4.0 * spyres_const::CRAD / 3.0) * t_f.pow4() / p_f * grad_t_f;
        let gamma_inv_threshold = (StarAdOrder1::constant(1.0) - beta_ad) * 4.0
            / (StarAdOrder1::constant(4.0) - beta_ad * 3.0);
        assert!(grad_t_f.val > gradl_f.val);
        assert!(lrad_div_ledd.val > 1.0e-3);
        assert!(lrad_div_ledd.val <= gamma_inv_threshold.val);
        let a = lrad_div_ledd / 1.0e-3 - 1.0;
        assert!(a.val >= 1.0);
        let gamma_term = (a - 0.5) * 1.0;
        // alfa0 = (0.45 - 0.40) / 1e-3 = 50 >= 1 => diff_grads_factor = 1.
        let exp_gf = gamma_term / beta_half + 1.0;
        let exp_gs = ((gradr_ad - gradl_f) / (exp_gf * gradr_ad)
            + gradl_f / gradr_ad)
            * gradr_ad;
        (exp_gf, exp_gs)
    };

    let (exp_gf_powf, exp_gs_powf) = expected_from(beta_ad.powf(0.5));
    let (exp_gf_sqrt, _) = expected_from(beta_ad.sqrt());
    assert_eq!(gamma_factor.val.to_bits(), exp_gf_powf.val.to_bits());
    assert_eq!(
        gamma_factor.d1[I_LND_00].to_bits(),
        exp_gf_powf.d1[I_LND_00].to_bits(),
        "gamma_factor d1[I_LND_00] must match turb_support.f90:494 beta^0.5 formula to 0 ULP"
    );
    assert_eq!(gradr_scaled.val.to_bits(), exp_gs_powf.val.to_bits());
    assert_eq!(
        gradr_scaled.d1[I_LND_00].to_bits(),
        exp_gs_powf.d1[I_LND_00].to_bits(),
        "gradr_scaled d1[I_LND_00] must match turb_support.f90:501-505 formula to 0 ULP"
    );
    assert_ne!(
        gamma_factor.d1[I_LND_00].to_bits(),
        exp_gf_sqrt.d1[I_LND_00].to_bits(),
        "beta = 0.0274 must separate beta_ad.powf(0.5) from beta_ad.sqrt() at 1 ULP"
    );
}

#[test]
fn test_634_rsp2_set_hydro_vars_runs_set_mixing_info_before_set_rsp2_vars() {
    let mut model =
        load_zams_model(solar_zams_controls(), StarJobControls::default())
            .expect("load 1 Msun ZAMS");
    let nz = model.nz;
    set_hydro_vars(&mut model, false, false).expect("init set_hydro_vars");
    let k_mlt = model
        .aux
        .mixing
        .mlt_mixing_type
        .iter()
        .position(|&mt| mt == MixingType::ConvectiveMixing)
        .expect("1 Msun ZAMS has a convective MLT face");
    let want_mlt_gradt = model.gradt[k_mlt].to_bits();

    model.save_start_values().expect("save_start_values");
    model.layout = crate::VarLayout::with_rsp2(1, true, false, true);
    model.xh = vec![0.0; nz * model.layout.nvar_hydro];
    model.xh_start = vec![0.0; nz * model.layout.nvar_hydro];
    model.pack_xh();
    model.xh_start.copy_from_slice(&model.xh);
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rsp2_flag = true;
    }).unwrap();
    // Zero turbulent velocity (`w = 0.0`) so `conv_vel` and `d_mix` are zero:
    // `set_mixing_info` still classifies `mixing_type` from `Lc`/`Lt`
    // (`mix_info.f90:131-147`), and `set_RSP2_vars` (`hydro_rsp2.f90:53-111`)
    // must not clobber `mixing_type`, `mlt_mixing_type`, `gradt`, or `gradt_sub_grada`.
    model.aux.rsp.w = vec![0.0; nz];
    model.aux.rsp.hp_face = vec![1.0e9; nz];
    model.aux.rsp.lc_rsp = vec![0.0; nz];
    model.aux.rsp.lt_rsp = vec![0.0; nz];
    let k_conv = nz / 2;
    model.aux.rsp.lc_rsp[k_conv] = model.lum[k_conv].abs().max(1.0);
    model.mixing_type.fill(MixingType::NoMixing);

    set_hydro_vars(&mut model, true, true)
        .expect("rsp2 set_hydro_vars succeeds");
    assert_eq!(
        model.mixing_type[k_conv],
        MixingType::ConvectiveMixing,
        "set_mixing_info must keep ConvectiveMixing from Lc even with w=0 (#634)"
    );
    assert_eq!(model.conv_vel[k_conv].to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.d_mix[k_conv].to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        model.aux.mixing.mlt_mixing_type[k_mlt],
        MixingType::ConvectiveMixing,
        "set_RSP2_vars must not overwrite mlt_mixing_type when w=0 (#634)"
    );
    assert_eq!(
        model.gradt[k_mlt].to_bits(),
        want_mlt_gradt,
        "set_RSP2_vars must not overwrite MLT gradt with gradr (#634)"
    );

    // When `skips.mlt = true`, `set_RSP2_vars` must leave `mlt_mixing_type`,
    // `gradt`, and `gradt_sub_grada` sentinels untouched (`hydro_rsp2.f90:53-111`).
    model.aux.rsp.lc_rsp[k_conv] = model.lum[k_conv].abs().max(1.0);
    model.mixing_type.fill(MixingType::NoMixing);
    model.aux.mixing.mlt_mixing_type[k_conv] = MixingType::ThermohalineMixing;
    model.gradt[k_conv] = 0.314159;
    model.aux.mixing.gradt_sub_grada[k_conv] = 0.271828;
    crate::hydro::vars::set_hydro_vars_with_skips(
        &mut model,
        true,
        true,
        crate::hydro::vars::SetHydroVarsSkips {
            mlt: true,
            ..crate::hydro::vars::SetHydroVarsSkips::default()
        },
    )
    .expect("rsp2 set_hydro_vars_with_skips(mlt=true) succeeds");
    assert_eq!(model.mixing_type[k_conv], MixingType::ConvectiveMixing);
    assert_eq!(
        model.aux.mixing.mlt_mixing_type[k_conv],
        MixingType::ThermohalineMixing
    );
    assert_eq!(model.gradt[k_conv].to_bits(), 0.314159_f64.to_bits());
    assert_eq!(
        model.aux.mixing.gradt_sub_grada[k_conv].to_bits(),
        0.271828_f64.to_bits()
    );
}

#[test]
fn test_get_face_weights_zero_denom_produces_ieee_nan_without_fallback() {
    let mut model = crate::StarModel::new(
        2,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    model.dq = vec![0.0, 0.0];
    let (alfa, beta) = model.get_face_weights(1).expect("face weights");
    assert_eq!(
        alfa.to_bits(),
        0xFFF8_0000_0000_0000,
        "expected 0xFFF8 NaN alfa for dq_m1 + dq_00 == 0.0"
    );
    assert_eq!(
        beta.to_bits(),
        0xFFF8_0000_0000_0000,
        "expected 0xFFF8 NaN beta for dq_m1 + dq_00 == 0.0"
    );

    let face_val = model.face_value_alfa_beta(&[10.0, 20.0], 1);
    assert_eq!(
        face_val.to_bits(),
        0xFFF8_0000_0000_0000,
        "face_value_alfa_beta must propagate IEEE NaN rather than falling back to 0.5"
    );
}

#[test]
fn mesh_get_face_weights_returns_invalid_input_on_surface_face_zero() {
    let model = crate::StarModel::new(
        2,
        vec![2, 7],
        StarJobControls::default(),
        StarControls::default(),
    );
    let err = model
        .get_face_weights(0)
        .expect_err("surface face k == 0 must return InvalidInput");
    assert!(
        matches!(err, crate::controls::StarError::InvalidInput(_)),
        "expected StarError::InvalidInput, got {err:?}"
    );
    assert!(!err.is_retriable());
    assert!(
        err.to_string().contains(
            "bad k==1 for get_face_weights (star/private/star_utils.f90:4068)"
        ),
        "unexpected error message: {err}"
    );
}
