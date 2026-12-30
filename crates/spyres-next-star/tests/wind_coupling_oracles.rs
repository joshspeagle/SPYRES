// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests for `spyres_next_star::run::wind_mass_rate` (G12 Step 2b:
//! Reimers RGB, Blöcker AGB, `rgb_to_agb_wind_switch`, and
//! `cool_wind_full_on_t..hot_wind_full_on_t` blend) against frozen
//! `spyres_star::winds::winds::do_set_mdot`.

use spyres_chem::NuclideCatalog;
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_micro::consts::{
    BOLTZ_SIGMA, FOUR_PI, LSUN, MSUN, RSUN, SECYER, STANDARD_CGRAV,
};
use spyres_next_star::recipe::StarConfig;
use spyres_next_star::run::wind_mass_rate;
use spyres_next_star::species::Species;
use spyres_next_star::winds::WindScheme;
use spyres_star::winds::winds as ref_winds;
use spyres_star::{StarControls, StarJobControls, StarModel};

fn make_state(
    m_msun: f64,
    l_lsun: f64,
    teff: f64,
    center_h1: f64,
    center_he4: f64,
    z: f64,
) -> (State, Species) {
    let species = Species::of_net_name("basic.net").unwrap();
    let n_sp = species.n();
    let h1_i = species.index("h1").unwrap();
    let he4_i = species.index("he4").unwrap();
    let c12_i = species.index("c12").unwrap();
    let nz = 2;
    let m_tot = m_msun * MSUN;
    let l_tot = l_lsun * LSUN;
    let r_tot = (l_tot / (FOUR_PI * BOLTZ_SIGMA * teff.powi(4))).sqrt();
    let mut x = SpeciesMajor::zeros(n_sp, nz);
    // Surface cell (k=0) and central cell (k=1).
    let surf_h1 = 0.70_f64;
    let surf_he4 = (1.0 - surf_h1 - z).max(0.0);
    x.set(h1_i, 0, surf_h1);
    x.set(he4_i, 0, surf_he4);
    x.set(c12_i, 0, z);
    let cen_z = (1.0 - center_h1 - center_he4).max(0.0);
    x.set(h1_i, 1, center_h1);
    x.set(he4_i, 1, center_he4);
    x.set(c12_i, 1, cen_z);
    let state = State {
        ln_rho: vec![-12.0, 2.0],
        ln_t: vec![teff.ln(), (1.0e8_f64).ln()],
        ln_r: vec![r_tot.ln(), (0.1 * r_tot).ln()],
        lum: vec![l_tot, 0.5 * l_tot],
        x,
        dm: vec![0.5 * m_tot, 0.5 * m_tot],
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        dt: 1.0e10,
        age: 1.0e14,
        model_number: 1,
        vel: None,
        u: None,
        j_rot: None,
        fields: Vec::new(),
    };
    (state, species)
}

#[allow(clippy::too_many_arguments)]
fn frozen_mdot_with_dt(
    m_msun: f64,
    l_lsun: f64,
    teff: f64,
    center_h1: f64,
    center_he4: f64,
    z: f64,
    cool_on: f64,
    hot_on: f64,
    dt: f64,
    full_off_dt: f64,
    full_on_dt: f64,
) -> f64 {
    let l_tot = l_lsun * LSUN;
    let r_tot = (l_tot / (FOUR_PI * BOLTZ_SIGMA * teff.powi(4))).sqrt();
    let m_tot = m_msun * MSUN;
    let mut sc = StarControls::default();
    "Reimers".clone_into(&mut sc.cool_wind_rgb_scheme);
    "Blocker".clone_into(&mut sc.cool_wind_agb_scheme);
    sc.mix_wind.hot_wind_scheme.clear();
    sc.reimers_scaling_factor = 0.5;
    sc.blocker_scaling_factor = 0.05;
    sc.mix_wind.rgb_to_agb_wind_switch = 1.0e-4;
    sc.cool_wind_full_on_t = cool_on;
    sc.hot_wind_full_on_t = hot_on;
    sc.mix_wind.mass_change_full_off_dt = full_off_dt;
    sc.mix_wind.mass_change_full_on_dt = full_on_dt;
    sc.rotation_flag = false;
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = vec![
        cat.get_nuclide_index("h1").expect("h1"),
        cat.get_nuclide_index("he4").expect("he4"),
    ];
    let mut fm = StarModel::new(2, chem_id, StarJobControls::default(), sc);
    fm.mstar = m_tot;
    fm.teff = teff;
    fm.cgrav.fill(STANDARD_CGRAV);
    fm.dt = dt;
    fm.override_kap_config_with("test", "wind coupling oracle", |k| {
        k.zbase = z;
    })
    .expect("zbase");
    fm.photosphere = Some(spyres_star::io::report::PhotosphereInfo {
        r_cm: r_tot,
        l_erg: l_tot,
        r_rsun: r_tot / RSUN,
        m_msun,
        v_cm_s: 0.0,
        l_lsun,
        t_phot: teff,
        black_body_t: teff,
        csound: 0.0,
        opacity: 0.0,
        logg: 0.0,
        column_density: None,
        cell_k_1based: 1,
    });
    fm.aux.step_hist.prev_ledd = Some(f64::INFINITY);
    fm.aux.step_hist.starting_t_center = Some(1.0e8);
    fm.aux.step_hist.report_star_mass = m_msun;
    fm.aux.step_hist.he_core_mass = 0.0;
    fm.aux.step_hist.co_core_mass = 0.0;
    fm.aux.surf_avg_rot.v_div_v_crit = 0.0;
    fm.cell_xa_mut(0)[0] = 0.70;
    fm.cell_xa_mut(0)[1] = (1.0 - 0.70 - z).max(0.0);
    fm.cell_xa_mut(1)[0] = center_h1;
    fm.cell_xa_mut(1)[1] = center_he4;
    ref_winds::do_set_mdot(&mut fm).expect("ref do_set_mdot")
}

#[allow(clippy::too_many_arguments)]
fn frozen_mdot(
    m_msun: f64,
    l_lsun: f64,
    teff: f64,
    center_h1: f64,
    center_he4: f64,
    z: f64,
    cool_on: f64,
    hot_on: f64,
) -> f64 {
    frozen_mdot_with_dt(
        m_msun, l_lsun, teff, center_h1, center_he4, z, cool_on, hot_on, 0.0,
        1.0e-99, 1.0e-99,
    )
}

fn rel_err(got: f64, want: f64) -> f64 {
    if want == 0.0 {
        got.abs()
    } else {
        (got - want).abs() / want.abs()
    }
}

#[test]
fn wind_mass_rate_matches_frozen_set_mdot_across_rgb_agb_and_blend() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.winds.cool_wind_rgb_scheme = WindScheme::Reimers;
    cfg.winds.cool_wind_agb_scheme = WindScheme::Blocker;
    cfg.winds.reimers_scaling_factor = 0.5;
    cfg.winds.blocker_scaling_factor = 0.05;
    cfg.winds.rgb_to_agb_wind_switch = 1.0e-4;
    cfg.winds.cool_wind_full_on_t = 8.0e3;
    cfg.winds.hot_wind_full_on_t = 1.2e4;

    let cases = [
        ("rgb_cool", 2.0, 1.0e3, 4.0e3, 0.5, 0.48),
        ("agb_cool", 2.0, 5.0e3, 3.2e3, 0.0, 1.0e-5),
        ("agb_mid_blend", 2.0, 5.0e3, 1.0e4, 0.0, 1.0e-5),
        ("rgb_mid_blend", 1.5, 2.0e2, 9.5e3, 0.3, 0.68),
        ("hot_cutoff", 2.0, 5.0e3, 1.3e4, 0.0, 1.0e-5),
    ];
    for (label, m, l, teff, h1, he4) in cases {
        let (state, species) = make_state(m, l, teff, h1, he4, 0.02);
        let got = wind_mass_rate(&cfg, &state, &species)
            .unwrap()
            .map_or(0.0, |r| r.mdot);
        let want = frozen_mdot(m, l, teff, h1, he4, 0.02, 8.0e3, 1.2e4);
        let err = rel_err(got, want);
        eprintln!("{label}: got={got:.6e} want={want:.6e} rel_err={err:.3e}");
        assert!(
            err <= 1.0e-13,
            "{label}: got={got:e} want={want:e} rel_err={err:e}"
        );
        if label == "hot_cutoff" {
            assert_eq!(got, 0.0);
        } else {
            assert!(got < 0.0, "{label}: expected negative mass loss");
        }
    }
}

#[test]
fn zero_wind_config_stays_inactive_and_legacy_reimers_eta_works() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    assert!(!cfg.has_active_winds());
    let (state, species) = make_state(2.0, 5.0e3, 3.2e3, 0.0, 1.0e-5, 0.02);
    assert!(wind_mass_rate(&cfg, &state, &species).unwrap().is_none());

    let mut legacy = StarConfig::new("basic.net", 0.02, 1.89);
    legacy.reimers_eta = 0.5;
    assert!(legacy.has_active_winds());
    let got = wind_mass_rate(&legacy, &state, &species)
        .unwrap()
        .unwrap()
        .mdot;
    let r =
        (5.0e3 * LSUN / (FOUR_PI * BOLTZ_SIGMA * (3.2e3_f64).powi(4))).sqrt();
    let want = -4.0e-13 * 0.5 * 5.0e3 * (r / RSUN) / 2.0 * (MSUN / SECYER);
    assert!(rel_err(got, want) <= 1.0e-13, "got={got:e} want={want:e}");
}

#[test]
fn wind_mass_rate_refuses_every_unsupplied_input_control() {
    let (state, species) = make_state(2.0, 1.0e3, 4.0e3, 0.5, 0.48, 0.02);
    let cases: [(&str, fn(&mut StarConfig)); 7] = [
        ("super_eddington_scaling_factor", |c| {
            c.winds.super_eddington_scaling_factor = 0.5;
        }),
        ("wind_boost_full_off_l_div_ledd", |c| {
            c.winds.wind_boost_full_off_l_div_ledd = 1.2;
        }),
        ("wind_boost_full_on_l_div_ledd", |c| {
            c.winds.wind_boost_full_on_l_div_ledd = 4.0;
        }),
        ("super_eddington_wind_max_boost", |c| {
            c.winds.super_eddington_wind_max_boost = 10.0;
        }),
        ("wind_h_envelope_limit", |c| {
            c.winds.wind_h_envelope_limit = 0.05;
        }),
        ("wind_h_he_envelope_limit", |c| {
            c.winds.wind_h_he_envelope_limit = 0.05;
        }),
        ("wind_he_layer_limit", |c| {
            c.winds.wind_he_layer_limit = 0.05;
        }),
    ];
    for (name, mutate) in cases {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.winds.cool_wind_rgb_scheme = WindScheme::Reimers;
        cfg.winds.reimers_scaling_factor = 0.5;
        mutate(&mut cfg);
        let err = wind_mass_rate(&cfg, &state, &species)
            .expect_err("expected refusal for unsupplied input")
            .to_string();
        assert!(err.contains(name), "expected `{name}` in error: {err}");
    }

    // The threshold of the super-Eddington wind is read only when that
    // wind is on (`winds.f90:646-649`): alone it changes nothing.
    let mut plain = StarConfig::new("basic.net", 0.02, 1.89);
    plain.winds.cool_wind_rgb_scheme = WindScheme::Reimers;
    plain.winds.reimers_scaling_factor = 0.5;
    let mut inert = plain.clone();
    inert.winds.super_eddington_wind_ledd_factor = 2.0;
    let rate = |c: &StarConfig| {
        wind_mass_rate(c, &state, &species)
            .expect("rate")
            .expect("a wind")
            .mdot
    };
    assert!(rate(&plain) < 0.0);
    assert_eq!(rate(&inert).to_bits(), rate(&plain).to_bits());

    // A NaN is refused by name, with or without a wind scheme.
    let mut with_nan = plain.clone();
    with_nan.winds.super_eddington_wind_ledd_factor = f64::NAN;
    let err = wind_mass_rate(&with_nan, &state, &species)
        .expect_err("NaN must be refused")
        .to_string();
    assert!(err.contains("super_eddington_wind_ledd_factor"), "{err}");
    let mut cfg_nan = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_nan.winds.super_eddington_scaling_factor = f64::NAN;
    let err = wind_mass_rate(&cfg_nan, &state, &species)
        .expect_err("NaN must be refused")
        .to_string();
    assert!(
        err.contains("super_eddington_scaling_factor"),
        "unexpected error: {err}"
    );

    // -0.0 equals the default 0.0.
    let mut cfg_neg_zero = StarConfig::new("basic.net", 0.02, 1.89);
    cfg_neg_zero.winds.super_eddington_scaling_factor = -0.0;
    assert!(wind_mass_rate(&cfg_neg_zero, &state, &species)
        .unwrap()
        .is_none());
}

#[test]
fn wind_mass_rate_mass_change_dt_ramp_matches_frozen_and_refuses_bad_dt() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.winds.cool_wind_rgb_scheme = WindScheme::Reimers;
    cfg.winds.cool_wind_agb_scheme = WindScheme::Blocker;
    cfg.winds.reimers_scaling_factor = 0.5;
    cfg.winds.blocker_scaling_factor = 0.05;
    cfg.winds.rgb_to_agb_wind_switch = 1.0e-4;
    cfg.winds.cool_wind_full_on_t = 8.0e3;
    cfg.winds.hot_wind_full_on_t = 1.2e4;
    let full_off_dt = 1.0e8;
    let full_on_dt = 5.0e8;
    cfg.winds.mass_change_full_off_dt = full_off_dt;
    cfg.winds.mass_change_full_on_dt = full_on_dt;

    // Positive finite dt inside (full_off, full_on) matches frozen do_set_mdot.
    let (mut state, species) = make_state(2.0, 1.0e3, 4.0e3, 0.5, 0.48, 0.02);
    state.dt = 2.5e8;
    let got = wind_mass_rate(&cfg, &state, &species)
        .unwrap()
        .unwrap()
        .mdot;
    let want = frozen_mdot_with_dt(
        2.0,
        1.0e3,
        4.0e3,
        0.5,
        0.48,
        0.02,
        8.0e3,
        1.2e4,
        state.dt,
        full_off_dt,
        full_on_dt,
    );
    let err = rel_err(got, want);
    assert!(
        err <= 1.0e-14,
        "dt ramp: got={got:e} want={want:e} rel_err={err:e}"
    );
    assert!(got < 0.0);

    // 0 < dt <= full_off shuts the wind scheme off cleanly.
    state.dt = full_off_dt;
    assert!(wind_mass_rate(&cfg, &state, &species).unwrap().is_none());
    state.dt = 0.5 * full_off_dt;
    assert!(wind_mass_rate(&cfg, &state, &species).unwrap().is_none());

    // Zero, negative, NaN, and infinite dt return Err naming each changed control.
    for bad_dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        state.dt = bad_dt;
        for (name, only_on) in [
            ("mass_change_full_on_dt", true),
            ("mass_change_full_off_dt", false),
        ] {
            let mut single = StarConfig::new("basic.net", 0.02, 1.89);
            if only_on {
                single.winds.mass_change_full_on_dt = full_on_dt;
            } else {
                single.winds.mass_change_full_off_dt = full_off_dt;
            }
            let e = wind_mass_rate(&single, &state, &species)
                .expect_err("expected bad dt refusal")
                .to_string();
            assert!(
                e.contains(name),
                "bad_dt={bad_dt}: expected `{name}` in error: {e}"
            );
        }
    }
}
