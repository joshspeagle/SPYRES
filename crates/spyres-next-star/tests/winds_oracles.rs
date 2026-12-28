// SPDX-License-Identifier: GPL-3.0-or-later
//! Frozen-engine oracle tests for pure wind, fixed `mass_change`,
//! super-Eddington wind, and mass-flux kernels (`#2205`, G12 Step 1).

use spyres_chem::NuclideCatalog;
use spyres_const::{
    CLIGHT, CRAD, L_SUN, M_SUN, PI, R_SUN, SECYER, STANDARD_CGRAV,
};
use spyres_math::{exp10, log10, pow4, Quad};
use spyres_next_star::winds::{
    eval_bjorklund_wind, eval_blocker_wind, eval_de_jager_wind,
    eval_dutch_wind, eval_mdot, eval_nieuwenhuijzen_wind,
    eval_nugis_lamers_wind, eval_reimers_wind, eval_super_eddington_wind,
    eval_van_loon_wind, eval_vink_wind, find_mass_flux_f64, relax_max_abs_mdot,
    rotation_enhancement_with, DutchLowTScheme, RotationalWindInputs,
    WindControls, WindScheme, WindStarInputs,
};
use spyres_star::mesh::eps_mdot::find_mass_flux as ref_find_mass_flux;
use spyres_star::winds::winds as ref_winds;
use spyres_star::{StarControls, StarJobControls, StarModel};

const REL_TOL: f64 = 1.0e-13;

fn assert_rel(label: &str, got: f64, expected: f64, tol: f64) {
    if expected == 0.0 {
        assert!(
            got.abs() <= tol,
            "{label}: got={got:.17e}, expected=0.0, tol={tol:.3e}"
        );
        return;
    }
    let rel = (got - expected).abs() / expected.abs();
    assert!(
        rel <= tol,
        "{label}: got={got:.17e}, expected={expected:.17e}, rel={rel:.3e} > {tol:.3e}"
    );
}

fn synthetic_star_model(
    star: &WindStarInputs,
    ctrl: &WindControls,
) -> StarModel {
    let nz = 3;
    let mut sc = StarControls::default();
    scheme_to_mesa(ctrl.hot_wind_scheme)
        .clone_into(&mut sc.mix_wind.hot_wind_scheme);
    scheme_to_mesa(ctrl.cool_wind_rgb_scheme)
        .clone_into(&mut sc.cool_wind_rgb_scheme);
    scheme_to_mesa(ctrl.cool_wind_agb_scheme)
        .clone_into(&mut sc.cool_wind_agb_scheme);
    low_t_to_mesa(ctrl.dutch_wind_lowt_scheme)
        .clone_into(&mut sc.mix_wind.dutch_wind_lowt_scheme);
    sc.cool_wind_full_on_t = ctrl.cool_wind_full_on_t;
    sc.hot_wind_full_on_t = ctrl.hot_wind_full_on_t;
    sc.mix_wind.rgb_to_agb_wind_switch = ctrl.rgb_to_agb_wind_switch;
    sc.reimers_scaling_factor = ctrl.reimers_scaling_factor;
    sc.blocker_scaling_factor = ctrl.blocker_scaling_factor;
    sc.vink_scaling_factor = ctrl.vink_scaling_factor;
    sc.mix_wind.nieuwenhuijzen_scaling_factor =
        ctrl.nieuwenhuijzen_scaling_factor;
    sc.mix_wind.de_jager_scaling_factor = ctrl.de_jager_scaling_factor;
    sc.mix_wind.van_loon_scaling_factor = ctrl.van_loon_scaling_factor;
    sc.mix_wind.bjorklund_scaling_factor = ctrl.bjorklund_scaling_factor;
    sc.dutch_scaling_factor = ctrl.dutch_scaling_factor;
    sc.mass_change = ctrl.mass_change;
    sc.mix_wind.mass_change_full_on_dt = ctrl.mass_change_full_on_dt;
    sc.mix_wind.mass_change_full_off_dt = ctrl.mass_change_full_off_dt;
    sc.mix_wind.min_wind = ctrl.min_wind;
    sc.mix_wind.max_wind = ctrl.max_wind;
    sc.super_eddington_scaling_factor = ctrl.super_eddington_scaling_factor;
    sc.mix_wind.super_eddington_wind_ledd_factor =
        ctrl.super_eddington_wind_ledd_factor;
    sc.mix_wind.wind_boost_full_off_l_div_ledd =
        ctrl.wind_boost_full_off_l_div_ledd;
    sc.mix_wind.wind_boost_full_on_l_div_ledd =
        ctrl.wind_boost_full_on_l_div_ledd;
    sc.mix_wind.super_eddington_wind_max_boost =
        ctrl.super_eddington_wind_max_boost;
    sc.mix_wind.max_t_center_for_any_mass_loss =
        ctrl.max_t_center_for_any_mass_loss;
    sc.mix_wind.max_t_center_for_full_mass_loss =
        ctrl.max_t_center_for_full_mass_loss;
    sc.mix_wind.wind_h_envelope_limit = ctrl.wind_h_envelope_limit;
    sc.mix_wind.wind_h_he_envelope_limit = ctrl.wind_h_he_envelope_limit;
    sc.mix_wind.wind_he_layer_limit = ctrl.wind_he_layer_limit;
    sc.rotation_flag = false;

    let cat = NuclideCatalog::builtin_ref();
    let chem_id = vec![
        cat.get_nuclide_index("h1").expect("h1"),
        cat.get_nuclide_index("he4").expect("he4"),
    ];
    let mut m = StarModel::new(nz, chem_id, StarJobControls::default(), sc);
    m.mstar = star.m_surf;
    m.teff = star.t_surf;
    m.cgrav.fill(star.cgrav_surf);
    m.dt = star.dt;
    m.override_kap_config_with("test", "wind oracle", |k| {
        k.zbase = star.z_surf;
    })
    .expect("zbase");
    m.photosphere = Some(spyres_star::io::report::PhotosphereInfo {
        r_cm: star.r_surf,
        l_erg: star.l_surf,
        r_rsun: star.r_surf / R_SUN,
        m_msun: star.m_surf / M_SUN,
        v_cm_s: 0.0,
        l_lsun: star.l_surf / L_SUN,
        t_phot: star.t_surf,
        black_body_t: star.t_surf,
        csound: 0.0,
        opacity: 0.0,
        logg: 0.0,
        column_density: None,
        cell_k_1based: 1,
    });
    m.aux.step_hist.prev_ledd = Some(star.prev_ledd);
    m.aux.step_hist.starting_t_center = Some(star.starting_t_center);
    m.aux.step_hist.report_star_mass = star.star_mass_msun;
    m.aux.step_hist.he_core_mass = star.he_core_mass_msun;
    m.aux.step_hist.co_core_mass = star.co_core_mass_msun;
    m.aux.surf_avg_rot.v_div_v_crit = 0.0;
    m.cell_xa_mut(0)[0] = star.surface_h1;
    m.cell_xa_mut(0)[1] = star.surface_he4;
    m.cell_xa_mut(nz - 1)[0] = star.center_h1;
    m.cell_xa_mut(nz - 1)[1] = star.center_he4;
    m
}

fn scheme_to_mesa(s: WindScheme) -> &'static str {
    match s {
        WindScheme::None => "",
        WindScheme::Reimers => "Reimers",
        WindScheme::Blocker => "Blocker",
        WindScheme::Vink => "Vink",
        WindScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
        WindScheme::DeJager => "de Jager",
        WindScheme::VanLoon => "van Loon",
        WindScheme::Bjorklund => "Bjorklund",
        WindScheme::Dutch => "Dutch",
        WindScheme::Other => "other",
    }
}

fn low_t_to_mesa(s: DutchLowTScheme) -> &'static str {
    match s {
        DutchLowTScheme::DeJager => "de Jager",
        DutchLowTScheme::VanLoon => "van Loon",
        DutchLowTScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
        DutchLowTScheme::Unknown => "bogus",
    }
}

fn base_star_inputs(l_lsun: f64, m_msun: f64, t_k: f64) -> WindStarInputs {
    let l_surf = l_lsun * L_SUN;
    let r_surf = (l_surf / (PI * CRAD * CLIGHT * pow4(t_k))).sqrt();
    WindStarInputs {
        l_surf,
        m_surf: m_msun * M_SUN,
        r_surf,
        t_surf: t_k,
        cgrav_surf: STANDARD_CGRAV,
        surface_h1: 0.70,
        surface_he4: 0.28,
        z_surf: 0.02,
        center_h1: 0.50,
        center_he4: 0.48,
        prev_ledd: 1.0e5 * L_SUN,
        starting_t_center: 5.0e7,
        dt: 1.0e4 * SECYER,
        star_mass_msun: m_msun,
        he_core_mass_msun: 0.5,
        co_core_mass_msun: 0.2,
    }
}

#[test]
fn wind_scheme_and_low_t_parsers_match_frozen_fortran_equality() {
    for name in [
        "",
        "   ",
        "other",
        "Reimers",
        "Reimers  ",
        "Blocker",
        "Vink",
        "Nieuwenhuijzen",
        "de Jager",
        "van Loon",
        "Bjorklund",
        "Dutch",
        "reimers",
        "dutch",
        "unknown",
    ] {
        let got = WindScheme::parse_name(name).map(scheme_to_mesa);
        let expected =
            ref_winds::WindScheme::parse_name(name).map(|s| match s {
                ref_winds::WindScheme::None => "",
                ref_winds::WindScheme::Other => "other",
                ref_winds::WindScheme::Reimers => "Reimers",
                ref_winds::WindScheme::Blocker => "Blocker",
                ref_winds::WindScheme::Vink => "Vink",
                ref_winds::WindScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
                ref_winds::WindScheme::DeJager => "de Jager",
                ref_winds::WindScheme::VanLoon => "van Loon",
                ref_winds::WindScheme::Bjorklund => "Bjorklund",
                ref_winds::WindScheme::Dutch => "Dutch",
            });
        assert_eq!(got, expected, "WindScheme::parse_name({name:?})");
    }

    for name in [
        "de Jager",
        "de Jager ",
        "van Loon",
        "Nieuwenhuijzen",
        "DE JAGER",
        "",
    ] {
        let got = DutchLowTScheme::parse_name(name).map(low_t_to_mesa);
        let expected =
            ref_winds::DutchLowTScheme::parse_name(name).map(|s| match s {
                ref_winds::DutchLowTScheme::DeJager => "de Jager",
                ref_winds::DutchLowTScheme::VanLoon => "van Loon",
                ref_winds::DutchLowTScheme::Nieuwenhuijzen => "Nieuwenhuijzen",
                ref_winds::DutchLowTScheme::Unknown => "bogus",
            });
        assert_eq!(got, expected, "DutchLowTScheme::parse_name({name:?})");
    }
}

#[test]
fn individual_wind_prescriptions_match_frozen_across_regimes() {
    let l = 1.5e5 * L_SUN;
    let m = 25.0 * M_SUN;
    let r = 12.0 * R_SUN;
    let eta = 0.8;

    assert_rel(
        "reimers",
        eval_reimers_wind(l, m, r, eta),
        ref_winds::eval_reimers_wind(l, m, r, eta),
        REL_TOL,
    );
    assert_rel(
        "blocker",
        eval_blocker_wind(l, m, r, eta),
        ref_winds::eval_blocker_wind(l, m, r, eta),
        REL_TOL,
    );
    assert_rel(
        "de_jager",
        eval_de_jager_wind(l, 5.0e3, eta),
        ref_winds::eval_de_jager_wind(l, 5.0e3, eta),
        REL_TOL,
    );
    assert_rel(
        "van_loon",
        eval_van_loon_wind(l, 3.2e3, eta),
        ref_winds::eval_van_loon_wind(l, 3.2e3, eta),
        REL_TOL,
    );
    assert_rel(
        "nieuwenhuijzen",
        eval_nieuwenhuijzen_wind(l, m, r, eta),
        ref_winds::eval_nieuwenhuijzen_wind(l, m, r, eta),
        REL_TOL,
    );
    assert_rel(
        "nugis_lamers",
        eval_nugis_lamers_wind(l, 0.98, 0.02, eta),
        ref_winds::eval_nugis_lamers_wind(l, 0.98, 0.02, eta),
        REL_TOL,
    );
    assert_rel(
        "bjorklund",
        eval_bjorklund_wind(l, m, 3.8e4, 0.014, STANDARD_CGRAV, eta),
        ref_winds::eval_bjorklund_wind(l, m, 3.8e4, 0.014, STANDARD_CGRAV, eta),
        REL_TOL,
    );
}

#[test]
fn vink_bistability_and_dutch_blend_match_frozen() {
    let l = 1.5e5 * L_SUN;
    let m = 25.0 * M_SUN;
    let r = 12.0 * R_SUN;
    let eta = 0.8;

    // Vink bistability jump sweep across metallicities.
    for z in [0.002_f64, 0.019, 0.04] {
        let teff_jump =
            1.0e3 * (61.2 + 2.59 * (-13.636 + 0.889 * log10(z / 0.019)));
        for t in [
            18_000.0,
            22_500.0,
            teff_jump - 200.0,
            teff_jump - 50.0,
            teff_jump,
            teff_jump + 50.0,
            teff_jump + 200.0,
            27_500.0,
            40_000.0,
        ] {
            let got = eval_vink_wind(l, m, t, z, eta);
            let expected = ref_winds::eval_vink_wind(l, m, t, z, eta);
            assert_rel(&format!("vink Z={z} T={t}"), got, expected, REL_TOL);
        }
    }

    // Dutch wind across T <= 10 kK, 10..11 kK blend, T >= 11 kK, X < 0.4 / >= 0.4,
    // all low-T branches, and eta == 0.
    for (low_t, ref_low_t) in [
        (
            DutchLowTScheme::DeJager,
            ref_winds::DutchLowTScheme::DeJager,
        ),
        (
            DutchLowTScheme::VanLoon,
            ref_winds::DutchLowTScheme::VanLoon,
        ),
        (
            DutchLowTScheme::Nieuwenhuijzen,
            ref_winds::DutchLowTScheme::Nieuwenhuijzen,
        ),
        (
            DutchLowTScheme::Unknown,
            ref_winds::DutchLowTScheme::Unknown,
        ),
    ] {
        for x in [0.2_f64, 0.7] {
            let y = 0.98 - x;
            for t in [
                5_000.0, 10_000.0, 10_250.0, 10_500.0, 10_750.0, 11_000.0,
                25_000.0,
            ] {
                let got = eval_dutch_wind(l, m, r, t, x, y, 0.02, low_t, eta);
                let expected = ref_winds::eval_dutch_wind(
                    l, m, r, t, x, y, 0.02, ref_low_t, eta,
                );
                assert_rel(
                    &format!("dutch {low_t:?} X={x} T={t}"),
                    got,
                    expected,
                    REL_TOL,
                );
            }
        }
    }
    assert_eq!(
        eval_dutch_wind(
            l,
            m,
            r,
            10_500.0,
            0.7,
            0.28,
            0.02,
            DutchLowTScheme::DeJager,
            0.0
        ),
        0.0
    );
}

#[test]
fn eval_mdot_blends_switches_ramps_and_limits_match_frozen() {
    // Hot/cool T_eff blend sweep.
    let mut ctrl = WindControls {
        cool_wind_rgb_scheme: WindScheme::Reimers,
        cool_wind_agb_scheme: WindScheme::Blocker,
        hot_wind_scheme: WindScheme::Vink,
        reimers_scaling_factor: 0.5,
        blocker_scaling_factor: 0.1,
        vink_scaling_factor: 1.0,
        cool_wind_full_on_t: 8_000.0,
        hot_wind_full_on_t: 12_000.0,
        ..WindControls::default()
    };
    for t in [
        5_000.0, 8_000.0, 9_500.0, 10_000.0, 11_500.0, 12_000.0, 25_000.0,
    ] {
        let star = base_star_inputs(1.0e4, 5.0, t);
        let got = eval_mdot(&ctrl, &star).expect("eval_mdot");
        let mut fm = synthetic_star_model(&star, &ctrl);
        let expected =
            ref_winds::do_set_mdot(&mut fm).expect("ref do_set_mdot");
        assert_rel(&format!("blend T={t}"), got.mstar_dot, expected, REL_TOL);
        assert!(got.using_wind_scheme);
    }

    // Equal hot/cool transition temperatures and inverted error.
    ctrl.cool_wind_full_on_t = 10_000.0;
    ctrl.hot_wind_full_on_t = 10_000.0;
    let s_eq = base_star_inputs(1.0e4, 5.0, 10_000.0);
    let got_eq = eval_mdot(&ctrl, &s_eq).expect("equal T");
    let mut fm_eq = synthetic_star_model(&s_eq, &ctrl);
    let exp_eq = ref_winds::do_set_mdot(&mut fm_eq).expect("ref equal T");
    assert_rel("equal hot/cool T", got_eq.mstar_dot, exp_eq, REL_TOL);

    ctrl.cool_wind_full_on_t = 12_000.0;
    ctrl.hot_wind_full_on_t = 8_000.0;
    assert!(eval_mdot(&ctrl, &s_eq).is_err());

    // RGB vs AGB cool-wind switch.
    ctrl.cool_wind_full_on_t = 8_000.0;
    ctrl.hot_wind_full_on_t = 12_000.0;
    for (ch1, che4, tag) in [
        (0.50, 0.48, "ms"),
        (0.005, 0.50, "rgb"),
        (0.005, 1.0e-5, "agb"),
    ] {
        let mut s = base_star_inputs(5.0e3, 3.0, 4_000.0);
        s.center_h1 = ch1;
        s.center_he4 = che4;
        let got = eval_mdot(&ctrl, &s).expect("rgb/agb");
        let mut fm = synthetic_star_model(&s, &ctrl);
        let expected = ref_winds::do_set_mdot(&mut fm).expect("ref rgb/agb");
        assert_rel(tag, got.mstar_dot, expected, REL_TOL);
    }

    // Fixed mass_change (positive accretion and negative mass loss).
    let mc_star = base_star_inputs(100.0, 1.0, 10_000.0);
    for mc in [1.0e-9_f64, -1.0e-8] {
        let mc_ctrl = WindControls {
            mass_change: mc,
            ..WindControls::default()
        };
        let got = eval_mdot(&mc_ctrl, &mc_star).expect("mass_change");
        let mut fm = synthetic_star_model(&mc_star, &mc_ctrl);
        let expected = ref_winds::do_set_mdot(&mut fm).expect("ref mc");
        assert_rel(&format!("mc={mc:e}"), got.mstar_dot, expected, REL_TOL);
        assert!(!got.using_wind_scheme);
        assert_eq!(got.mstar_dot > 0.0, mc > 0.0);
    }

    // dt ramp (below off, midpoint, above on).
    let mut ramp_ctrl = ctrl;
    ramp_ctrl.mass_change_full_off_dt = 1.0e3 * SECYER;
    ramp_ctrl.mass_change_full_on_dt = 3.0e3 * SECYER;
    for dt_yr in [500.0_f64, 2_000.0, 5_000.0] {
        let mut s = base_star_inputs(1.0e4, 5.0, 5_000.0);
        s.dt = dt_yr * SECYER;
        let got = eval_mdot(&ramp_ctrl, &s).expect("ramp");
        let mut fm = synthetic_star_model(&s, &ramp_ctrl);
        let expected = ref_winds::do_set_mdot(&mut fm).expect("ref ramp");
        assert_rel(
            &format!("dt_ramp {dt_yr}"),
            got.mstar_dot,
            expected,
            REL_TOL,
        );
    }
}

#[test]
fn eval_mdot_limits_super_eddington_and_relax_cap_match_frozen() {
    // min_wind, max_wind, super-Eddington boost, super-Eddington wind, T_c taper, env limits.
    let mut lim_ctrl = WindControls {
        cool_wind_rgb_scheme: WindScheme::Reimers,
        reimers_scaling_factor: 1.0,
        min_wind: 1.0e-12,
        max_wind: 1.0e-6,
        super_eddington_wind_max_boost: 5.0,
        max_t_center_for_full_mass_loss: 1.0e9,
        max_t_center_for_any_mass_loss: 2.0e9,
        ..WindControls::default()
    };
    for (l_lsun, tc, tag) in [
        (1.0, 5.0e7, "min_wind"),
        (1.0e6, 5.0e7, "max_wind"),
        (3.0e5, 5.0e7, "edd_boost_mid"),
        (1.0e4, 1.5e9, "tc_taper_mid"),
        (1.0e4, 2.5e9, "tc_taper_zero"),
    ] {
        let mut s = base_star_inputs(l_lsun, 5.0, 5_000.0);
        s.starting_t_center = tc;
        let got = eval_mdot(&lim_ctrl, &s).expect(tag);
        let mut fm = synthetic_star_model(&s, &lim_ctrl);
        let expected = ref_winds::do_set_mdot(&mut fm).expect("ref limit");
        assert_rel(tag, got.mstar_dot, expected, REL_TOL);
    }

    // Explicit super-Eddington wind kernel and driver path.
    lim_ctrl.super_eddington_scaling_factor = 1.0;
    lim_ctrl.super_eddington_wind_ledd_factor = 2.0;
    lim_ctrl.max_wind = 0.0;
    let s_sedd = base_star_inputs(5.0e5, 1.0, 30_000.0);
    let mut fm_sedd = synthetic_star_model(&s_sedd, &lim_ctrl);
    let got_sedd = eval_super_eddington_wind(
        s_sedd.l_surf,
        s_sedd.m_surf,
        s_sedd.r_surf,
        s_sedd.prev_ledd,
        s_sedd.cgrav_surf,
        lim_ctrl.super_eddington_scaling_factor,
        lim_ctrl.super_eddington_wind_ledd_factor,
    );
    let exp_sedd = ref_winds::eval_super_eddington_wind(
        &fm_sedd,
        s_sedd.l_surf,
        s_sedd.m_surf,
        s_sedd.r_surf,
        s_sedd.prev_ledd,
    );
    assert_rel("super_eddington kernel", got_sedd, exp_sedd, REL_TOL);
    let got_sedd_drv = eval_mdot(&lim_ctrl, &s_sedd).expect("sedd driver");
    let exp_sedd_drv = ref_winds::do_set_mdot(&mut fm_sedd).expect("ref sedd");
    assert_rel(
        "super_eddington driver",
        got_sedd_drv.mstar_dot,
        exp_sedd_drv,
        REL_TOL,
    );

    // Envelope-mass wind limits.
    let mut env_ctrl = WindControls {
        cool_wind_rgb_scheme: WindScheme::Reimers,
        reimers_scaling_factor: 1.0,
        wind_h_envelope_limit: 1.0,
        ..WindControls::default()
    };
    let mut s_env = base_star_inputs(1.0e4, 1.2, 5_000.0);
    s_env.he_core_mass_msun = 0.8;
    let got_env = eval_mdot(&env_ctrl, &s_env).expect("env limit");
    let mut fm_env = synthetic_star_model(&s_env, &env_ctrl);
    let exp_env = ref_winds::do_set_mdot(&mut fm_env).expect("ref env");
    assert_rel("wind_h_envelope_limit", got_env.mstar_dot, exp_env, REL_TOL);
    assert_eq!(got_env.mstar_dot, 0.0);

    // Other wind hook explicitly errors (deferred).
    env_ctrl.cool_wind_rgb_scheme = WindScheme::Other;
    assert!(eval_mdot(&env_ctrl, &s_env).is_err());

    // relax_max_abs_mdot bins.
    for (m_msun, lg_in, lg_exp) in [
        (0.002, -1000.0, -7.0),
        (0.004, -1000.0, -6.3),
        (0.008, -1000.0, -6.0),
        (0.05, -1000.0, -4.0),
        (1.0, -1000.0, -3.0),
        (1.0, -1.0, -1.0),
    ] {
        assert_rel(
            &format!("relax_max_abs_mdot m={m_msun} lg={lg_in}"),
            relax_max_abs_mdot(m_msun, lg_in),
            exp10(lg_exp) * (M_SUN / SECYER),
            REL_TOL,
        );
    }
}

#[test]
fn find_mass_flux_f64_matches_frozen_quad_flux() {
    for (tag, changes) in [
        ("mass_loss", vec![-1.0e25_f64, -2.5e24, -5.0e23, 0.0, 0.0]),
        ("accretion", vec![3.0e24_f64, 1.5e24, 5.0e23, 1.0e23]),
        ("mixed", vec![-1.0e24_f64, 2.0e24, -5.0e23, -5.0e23]),
    ] {
        let q_in: Vec<Quad> = changes.iter().copied().map(Quad::from).collect();
        let ref_flux: Vec<f64> = ref_find_mass_flux(&q_in)
            .into_iter()
            .map(Quad::to_f64)
            .collect();
        let got_flux = find_mass_flux_f64(&changes);
        assert_eq!(got_flux.len(), ref_flux.len(), "{tag}");
        for (i, (&g, &e)) in got_flux.iter().zip(&ref_flux).enumerate() {
            assert_rel(&format!("{tag}[{i}]"), g, e, REL_TOL);
        }
        assert_eq!(got_flux[changes.len()], 0.0);
    }
}

/// The rotational wind boost (`winds.f90:287-302, 412-476`) against the
/// frozen engine's `do_set_mdot` with `rotation_flag` on: every branch
/// (no boost below the gate, the plain boost, the `max_rotational_mdot_boost`
/// cap, the `M / t_KH` and `boost_fac` caps, the jump limit on the previous
/// rate, `max_wind`, the gate at `v/v_crit > 0.8` with `mass_change` and
/// with `min_wind`, accretion, and `mdot_omega_power <= 0`), to
/// `REL_TOL` as the file's other rate oracles: the engine's `pow` is
/// correctly rounded (`MathPolicy::pow`, `crlibm` `pow_rn`), MESA's
/// `pow_r_` is `exp_rd(log_rz(x) * y)` (`math_lib_crmath.f90:220-255`,
/// `spyres_math::pow_strict`), and the two differ by about an ulp in the
/// boost `(1 - v/v_crit)^-power`.
#[test]
fn rotational_wind_boost_matches_frozen_on_every_branch() {
    let wind = WindControls {
        hot_wind_scheme: WindScheme::Vink,
        cool_wind_rgb_scheme: WindScheme::Reimers,
        cool_wind_agb_scheme: WindScheme::Reimers,
        vink_scaling_factor: 1.0,
        reimers_scaling_factor: 0.5,
        ..WindControls::default()
    };
    let star = base_star_inputs(5.0e4, 15.0, 25_000.0);
    let cases: Vec<(&str, WindControls, f64, f64)> = vec![
        ("slow, scheme gate", wind.clone(), 0.05, 0.0),
        ("v/vc 0.5", wind.clone(), 0.5, 0.0),
        ("v/vc 0.999 capped by max boost", wind.clone(), 0.999, 0.0),
        ("v/vc 1.2 floored", wind.clone(), 1.2, 0.0),
        (
            "no max boost cap, boost_fac cap",
            WindControls {
                max_rotational_mdot_boost: 0.0,
                rotational_mdot_boost_fac: 3.0,
                ..wind.clone()
            },
            0.9999,
            0.0,
        ),
        (
            "kh cap",
            WindControls {
                rotational_mdot_kh_fac: 1e-12,
                ..wind.clone()
            },
            0.6,
            0.0,
        ),
        ("jump limit", wind.clone(), 0.9, -1.0e-9 * M_SUN / SECYER),
        (
            "jump not binding",
            wind.clone(),
            0.3,
            -1.0e-3 * M_SUN / SECYER,
        ),
        ("previous gain", wind.clone(), 0.9, 1.0e-9 * M_SUN / SECYER),
        (
            "max_wind",
            WindControls {
                max_wind: 1.0e-7,
                ..wind.clone()
            },
            0.95,
            0.0,
        ),
        (
            "power 0",
            WindControls {
                mdot_omega_power: 0.0,
                ..wind.clone()
            },
            0.9,
            0.0,
        ),
        (
            "mass_change, below the 0.8 gate",
            WindControls {
                mass_change: -1.0e-8,
                ..WindControls::default()
            },
            0.7,
            0.0,
        ),
        (
            "mass_change, above the 0.8 gate",
            WindControls {
                mass_change: -1.0e-8,
                ..WindControls::default()
            },
            0.85,
            0.0,
        ),
        (
            "min_wind gate",
            WindControls {
                mass_change: -1.0e-12,
                min_wind: 1.0e-10,
                ..WindControls::default()
            },
            0.3,
            0.0,
        ),
        (
            "accretion",
            WindControls {
                mass_change: 1.0e-8,
                ..WindControls::default()
            },
            0.9,
            0.0,
        ),
    ];
    let mut boosted = 0;
    for (tag, ctrl, v, prev) in cases {
        // The boost starts from the frozen engine's own unboosted rate
        // (rotation off), so that the comparison is of the boost alone;
        // the unboosted rates agree to REL_TOL as well
        // (`eval_mdot_blends_switches_ramps_and_limits_match_frozen`).
        let mut res = eval_mdot(&ctrl, &star).expect("eval_mdot");
        let mut base = synthetic_star_model(&star, &ctrl);
        let base_mdot = ref_winds::do_set_mdot(&mut base).expect("ref base");
        assert_rel(
            &format!("{tag}: unboosted"),
            res.mstar_dot,
            base_mdot,
            REL_TOL,
        );
        res.mstar_dot = base_mdot;
        let (got, boost) = rotation_enhancement_with::<spyres_next_num::Exact>(
            &ctrl,
            &star,
            &res,
            RotationalWindInputs {
                v_div_v_crit: v,
                mstar_dot_old: prev,
            },
        );
        let mut fm = synthetic_star_model(&star, &ctrl);
        fm.override_controls_with("test", "rotational boost oracle", |c| {
            c.rotation_flag = true;
            c.mix_wind.mdot_omega_power = ctrl.mdot_omega_power;
            c.mix_wind.max_rotational_mdot_boost =
                ctrl.max_rotational_mdot_boost;
            c.mix_wind.max_mdot_jump_for_rotation =
                ctrl.max_mdot_jump_for_rotation;
            c.mix_wind.rotational_mdot_kh_fac = ctrl.rotational_mdot_kh_fac;
            c.mix_wind.rotational_mdot_boost_fac =
                ctrl.rotational_mdot_boost_fac;
        })
        .expect("rotation controls");
        fm.aux.surf_avg_rot.v_div_v_crit = v;
        fm.aux.step_hist.mstar_dot_old = prev;
        let expected = ref_winds::do_set_mdot(&mut fm).expect("ref");
        assert_rel(tag, got, expected, REL_TOL);
        if let Some(b) = boost {
            assert_rel(
                &format!("{tag}: boost"),
                b,
                fm.aux.step_hist.rotational_mdot_boost_old,
                REL_TOL,
            );
            boosted += 1;
        }
    }
    // The boost acted on all but the power-0, below-gate and accretion
    // cases.
    assert_eq!(boosted, 12);
}
