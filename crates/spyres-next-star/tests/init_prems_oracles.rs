// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact oracle tests for [`spyres_next_star::init_prems`] comparing
//! every pre-relax zone array against frozen
//! `spyres_star::init::pre_ms::build_pre_ms_model_with_configs`.

use spyres_eos::EosConfig;
use spyres_kap::KapConfig;
use spyres_next_star::init_prems::{build_pre_ms_model, PreMsSpec};
use spyres_next_star::species::Species;
use spyres_star::controls::{StarControls, StarJobControls};
use spyres_star::init::pre_ms::build_pre_ms_model_with_configs;

fn assert_bits_eq(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (k, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}[{k}]: got={g:.17e} (0x{:016x}) want={w:.17e} (0x{:016x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn check_case(
    name: &str,
    initial_mass: f64,
    initial_z: f64,
    relax_steps: i64,
    relax_rad_core: bool,
) {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let spec = PreMsSpec {
        pre_ms_relax_num_steps: relax_steps,
        pre_ms_relax_to_start_radiative_core: relax_rad_core,
        ..PreMsSpec::new(initial_mass, initial_z)
    };
    let got = build_pre_ms_model(&sp, &spec).expect("next init_prems");

    let mut controls = StarControls::default();
    controls.initial_mass = initial_mass;
    controls.initial_z = initial_z;
    controls.zbase = initial_z;
    let mut job = StarJobControls::default();
    job.net_name = String::from("basic.net");
    job.pre_ms_relax_num_steps = relax_steps as isize;
    job.pre_ms_relax_to_start_radiative_core = relax_rad_core;
    let kap_cfg = KapConfig {
        zbase: initial_z,
        ..KapConfig::default()
    };
    let want = build_pre_ms_model_with_configs(
        controls,
        job,
        EosConfig::default(),
        kap_cfg,
        None,
    )
    .expect("frozen build_pre_ms_model");

    let nz = want.nz;
    assert_eq!(got.state.dm.len(), nz, "{name}: nz mismatch");
    assert_eq!(got.header.n_shells, nz, "{name}: header n_shells");
    assert_eq!(got.header.species_count, want.species, "{name}: species");
    assert_eq!(got.state.model_number, 0, "{name}: model_number");
    assert_eq!(got.state.age.to_bits(), 0.0_f64.to_bits(), "{name}: age");
    assert_eq!(
        got.state.inner.m.to_bits(),
        want.m_center.to_bits(),
        "{name}: m_center"
    );
    assert_eq!(
        got.state.inner.r.to_bits(),
        want.r_center.to_bits(),
        "{name}: r_center"
    );
    assert_eq!(
        got.state.inner.l.to_bits(),
        want.l_center.to_bits(),
        "{name}: l_center"
    );
    assert_eq!(
        got.dt_next.map(f64::to_bits),
        Some(want.dt_next.to_bits()),
        "{name}: dt_next"
    );
    assert!(!got.has_mlt_vc, "{name}: has_mlt_vc must be false");
    assert!(got.state.vel.is_none(), "{name}: vel must be None");
    assert!(got.state.j_rot.is_none(), "{name}: j_rot must be None");
    assert!(got.state.fields.is_empty(), "{name}: fields must be empty");

    let want_dm: Vec<f64> =
        want.dq[..nz].iter().map(|&d| d * want.mstar).collect();
    assert_bits_eq(
        &format!("{name}.ln_rho"),
        &got.state.ln_rho,
        &want.lnd[..nz],
    );
    assert_bits_eq(&format!("{name}.ln_t"), &got.state.ln_t, &want.ln_t[..nz]);
    assert_bits_eq(&format!("{name}.ln_r"), &got.state.ln_r, &want.ln_r[..nz]);
    assert_bits_eq(&format!("{name}.lum"), &got.state.lum, &want.lum[..nz]);
    assert_bits_eq(&format!("{name}.dm"), &got.state.dm, &want_dm);
    for s in 0..want.species {
        let got_col: Vec<f64> =
            (0..nz).map(|k| got.state.x.get(s, k)).collect();
        let want_col: Vec<f64> = (0..nz).map(|k| want.cell_xa(k)[s]).collect();
        assert_bits_eq(&format!("{name}.x[{s}]"), &got_col, &want_col);
    }
    println!(
        "PREMS_ORACLE {name}: M={initial_mass} Z={initial_z} nz={nz} \
         sp={} dt_next={:.6e} BIT_EQ=true",
        want.species, want.dt_next
    );
}

#[test]
fn three_target_cases_match_frozen_build_pre_ms_model_bit_for_bit() {
    check_case("custom_colors", 7.0, 0.02, 10, false);
    check_case("make_zams", 4.0, 0.01, 300, true);
    check_case("make_zams_low_mass", 0.085, 0.014, 300, true);
}

#[test]
fn refusals_and_zero_sentinel_defaults() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");

    let too_light = PreMsSpec::new(0.02, 0.02);
    assert!(build_pre_ms_model(&sp, &too_light).is_err());

    let mut too_hot = PreMsSpec::new(1.0, 0.02);
    too_hot.pre_ms_t_c = 1.0e6;
    assert!(build_pre_ms_model(&sp, &too_hot).is_err());

    let mut bad_he3 = PreMsSpec::new(1.0, 0.02);
    bad_he3.initial_y = 0.28;
    bad_he3.initial_he3 = 0.28;
    assert!(build_pre_ms_model(&sp, &bad_he3).is_err());

    let mut bad_zfrac = PreMsSpec::new(1.0, 0.02);
    bad_zfrac.pre_ms_initial_zfracs = 0;
    assert!(build_pre_ms_model(&sp, &bad_zfrac).is_err());

    // Zero sentinels (`pre_ms_T_c = 0 -> 9e5`, `pre_ms_d_log10_P = 0 -> 0.004`).
    let mut zero_tc = PreMsSpec::new(4.0, 0.01);
    zero_tc.pre_ms_t_c = 0.0;
    zero_tc.pre_ms_d_log10_p = 0.0;
    let got = build_pre_ms_model(&sp, &zero_tc).expect("zero tc");
    let mut controls = StarControls::default();
    controls.initial_mass = 4.0;
    controls.initial_z = 0.01;
    controls.zbase = 0.01;
    let mut job = StarJobControls::default();
    job.net_name = String::from("basic.net");
    job.pre_ms_t_c = 0.0;
    let want = build_pre_ms_model_with_configs(
        controls,
        job,
        EosConfig::default(),
        KapConfig {
            zbase: 0.01,
            ..KapConfig::default()
        },
        None,
    )
    .expect("frozen zero tc");
    assert_bits_eq("zero_tc.ln_rho", &got.state.ln_rho, &want.lnd[..want.nz]);
    assert_bits_eq("zero_tc.ln_t", &got.state.ln_t, &want.ln_t[..want.nz]);
    let want_dm: Vec<f64> =
        want.dq[..want.nz].iter().map(|&d| d * want.mstar).collect();
    assert_bits_eq("zero_tc.dm", &got.state.dm, &want_dm);
}

#[allow(clippy::too_many_arguments)]
fn check_uniform_comp_case(
    name: &str,
    net_name: &str,
    initial_mass: f64,
    initial_z: f64,
    pre_ms_t_c: f64,
    h1: f64,
    h2: f64,
    he3: f64,
    he4: f64,
    initial_zfracs: i32,
    dump_missing: bool,
) {
    use spyres_next_star::init_mod::{
        set_uniform_initial_composition, UniformCompOverride,
    };
    let sp = Species::of_net_name(net_name).expect(net_name);
    let mut spec = PreMsSpec::new(initial_mass, initial_z);
    spec.net_name = String::from(net_name);
    spec.pre_ms_t_c = pre_ms_t_c;
    spec.pre_ms_initial_zfracs = initial_zfracs;
    spec.pre_ms_dump_missing_heaviest = dump_missing;
    let mut got = build_pre_ms_model(&sp, &spec).expect("next init_prems");
    let comp = UniformCompOverride {
        h1,
        h2,
        he3,
        he4,
        initial_zfracs,
        dump_missing_metals_into_heaviest: dump_missing,
    };
    set_uniform_initial_composition(&mut got.state, &sp, &comp)
        .expect("next set_uniform_initial_composition");

    let mut controls = StarControls::default();
    controls.initial_mass = initial_mass;
    controls.initial_z = initial_z;
    controls.zbase = initial_z;
    let mut job = StarJobControls::default();
    job.net_name = String::from(net_name);
    job.change_initial_net = net_name != "basic.net";
    job.pre_ms_t_c = pre_ms_t_c;
    job.initial_zfracs = initial_zfracs;
    job.dump_missing_metals_into_heaviest = dump_missing;
    job.initial_h1 = h1;
    job.initial_h2 = h2;
    job.initial_he3 = he3;
    job.initial_he4 = he4;
    let kap_cfg = KapConfig {
        zbase: initial_z,
        ..KapConfig::default()
    };
    let mut want = build_pre_ms_model_with_configs(
        controls,
        job.clone(),
        EosConfig::default(),
        kap_cfg,
        None,
    )
    .expect("frozen build_pre_ms_model");
    spyres_star::init::relax::set_uniform_initial_composition(&mut want, &job)
        .expect("frozen set_uniform_initial_composition");

    let nz = want.nz;
    assert_eq!(got.state.dm.len(), nz, "{name}: nz mismatch");
    assert_eq!(got.header.species_count, want.species, "{name}: species");
    let want_dm: Vec<f64> =
        want.dq[..nz].iter().map(|&d| d * want.mstar).collect();
    assert_bits_eq(
        &format!("{name}.ln_rho"),
        &got.state.ln_rho,
        &want.lnd[..nz],
    );
    assert_bits_eq(&format!("{name}.ln_t"), &got.state.ln_t, &want.ln_t[..nz]);
    assert_bits_eq(&format!("{name}.ln_r"), &got.state.ln_r, &want.ln_r[..nz]);
    assert_bits_eq(&format!("{name}.lum"), &got.state.lum, &want.lum[..nz]);
    assert_bits_eq(&format!("{name}.dm"), &got.state.dm, &want_dm);
    for s in 0..want.species {
        let got_col: Vec<f64> =
            (0..nz).map(|k| got.state.x.get(s, k)).collect();
        let want_col: Vec<f64> = (0..nz).map(|k| want.cell_xa(k)[s]).collect();
        assert_bits_eq(&format!("{name}.x[{s}]"), &got_col, &want_col);
    }
    println!(
        "UNIFORM_COMP_ORACLE {name}: net={net_name} M={initial_mass} \
         Z={initial_z} zf={initial_zfracs} dump={dump_missing} nz={nz} \
         sp={} BIT_EQ=true",
        want.species
    );
}

#[test]
fn uniform_initial_composition_matches_frozen_engine_bit_for_bit() {
    check_uniform_comp_case(
        "make_metals",
        "basic.net",
        3.0,
        0.0,
        5.0e5,
        0.75,
        0.0,
        0.0,
        0.25,
        3,
        true,
    );
    check_uniform_comp_case(
        "make_he_wd",
        "o18_and_ne22.net",
        1.5,
        0.01,
        3.0e5,
        0.72,
        0.0,
        0.0,
        0.27,
        3,
        true,
    );
    check_uniform_comp_case(
        "1.4M_ms_op_mono",
        "basic_plus_fe56_ni58.net",
        1.4,
        0.014_285_7,
        3.0e5,
        0.715_399_992,
        1.430_799_984e-5,
        4.486_235_284_94e-5,
        0.270_255_137_647,
        6,
        true,
    );
    check_uniform_comp_case(
        "starspots",
        "pp_extras.net",
        1.0,
        0.02,
        3.0e5,
        0.7349,
        2.75e-5,
        8.5e-5,
        0.24,
        6,
        true,
    );
    check_uniform_comp_case(
        "1.4M_ms_op_mono_no_dump",
        "basic_plus_fe56_ni58.net",
        1.4,
        0.014_285_7,
        3.0e5,
        0.715_399_992,
        1.430_799_984e-5,
        4.486_235_284_94e-5,
        0.270_255_137_647,
        6,
        false,
    );
}
