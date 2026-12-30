// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests for [`spyres_next_star::init_mod`] (`.mod` parser, `file_type`
//! bitmask gates, species-name mapping, Level 1 bit-exact parity vs frozen
//! `do_read_saved_model` / `finish_load_model_standalone_for`, and Level 2
//! start + post-step-1 comparison vs local start captures; `#2205`, G13 PR 1).

use std::path::PathBuf;

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_star::consts::{FOUR_PI, M_SUN, YEAR};
use spyres_next_star::conv_speed::{self, MLT_VC};
use spyres_next_star::init_mod::{
    decode_file_type, load_mod_file, load_mod_str, parse_fortran_f64,
    read_mod_net_name, remove_initial_center_by_temperature,
    yrs_for_init_timestep, StartOverrides,
};
use spyres_next_star::mlt::MltOption;
use spyres_next_star::run::{evolve, load_speeds, load_start_for};
use spyres_next_star::species::Species;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::StarConfig;
use spyres_star::io::model_io::do_read_saved_model;
use spyres_star::{StarControls, StarJobControls};

fn mesa_suite_dir() -> Option<PathBuf> {
    std::env::var_os("MESA_DIR")
        .map(|d| PathBuf::from(d).join("star/test_suite"))
        .filter(|p| p.is_dir())
}

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn diff_slice(label: &str, a: &[f64], b: &[f64]) -> (bool, f64, f64) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut eq = true;
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            eq = false;
        }
        let ad = (x - y).abs();
        let rd = if y != 0.0 { ad / y.abs() } else { ad };
        max_abs = max_abs.max(ad);
        max_rel = max_rel.max(rd);
    }
    (eq, max_abs, max_rel)
}

#[test]
fn d_exponent_and_fortran_float_match_frozen_bits() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let mod_text = "\
! synthetic D-exponent and 3-digit exponent test
44 -- model with v and mlt_vc
M/Msun      1.5000000000000000D+00
model_number                   10
star_age      1.2345678901234567D+06
initial_z     2.0000000000000000D-02
n_shells                        2
net_name   'basic.net'
species                         8
xmstar      2.9826112500000000D+33
R_center    0.0000000000000000D+00
L_center    0.0000000000000000D+00
v_center    0.0000000000000000D+00
total_energy -1.2345678901234567D+48
cumulative_energy_error  3.2100000000000000D+41
num_retries                     2

lnd lnT lnR L dq v mlt_vc h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.2345678901234567D+01 8.1234567890123456D+00 2.5123456789012345D+01 3.8461234567890123D+33 4.0000000000000000D-01 -1.2345678901234567d+02 5.4321098765432109D+04 7.0000000000000000D-01 1.2345678901234567-100 2.8000000000000000D-01 4.0000000000000000D-03 1.0000000000000000D-03 1.0000000000000000D-02 2.0000000000000000D-03 3.0000000000000000D-03
2 -9.8765432109876543D+00 1.6123456789012345D+01 2.4123456789012345D+01 1.9230617283945061D+33 6.0000000000000000D-01 9.8765432109876543D+01 0.0000000000000000D+00 5.0000000000000000D-01 2.3456789012345678-105 4.8000000000000000D-01 4.0000000000000000D-03 1.0000000000000000D-03 1.0000000000000000D-02 2.0000000000000000D-03 3.0000000000000000D-03

        previous model
               previous n_shells                             2
           previous mass (grams)     2.9826112500000000D+33
              timestep (seconds)     1.5314010772113567D+13
               dt_next (seconds)     1.5218121980779482D+13
";
    let loaded =
        load_mod_str(mod_text, &sp, &StartOverrides::default()).expect("new");
    let mut job = StarJobControls::default();
    "basic.net".clone_into(&mut job.net_name);
    let fm = do_read_saved_model(mod_text, StarControls::default(), job, None)
        .expect("frozen");

    assert_eq!(
        parse_fortran_f64("1.2345678901234567-100").unwrap(),
        1.2345678901234567e-100
    );
    assert!(loaded.has_mlt_vc);
    assert_eq!(loaded.state.model_number, fm.model_number as u64);
    assert_eq!(loaded.state.age.to_bits(), fm.time_sec.to_bits());
    assert_eq!(loaded.num_retries, 2);
    assert_eq!(
        loaded.cumulative_energy_error.to_bits(),
        fm.aux.cumulative_energy_error.to_bits()
    );
    assert!(diff_slice("ln_rho", &loaded.state.ln_rho, &fm.lnd[..2]).0);
    assert!(diff_slice("ln_t", &loaded.state.ln_t, &fm.ln_t[..2]).0);
    assert!(diff_slice("ln_r", &loaded.state.ln_r, &fm.ln_r[..2]).0);
    assert!(diff_slice("lum", &loaded.state.lum, &fm.lum[..2]).0);
    assert!(diff_slice("dm", &loaded.state.dm, &fm.dm[..2]).0);
    assert!(
        diff_slice("vel", loaded.state.vel.as_deref().unwrap(), &fm.v[..2]).0
    );
    let vc = &loaded.state.field(MLT_VC).unwrap().values;
    assert!(diff_slice("mlt_vc", vc, &fm.mlt_vc[..2]).0);
    for k in 0..2 {
        let frow = fm.cell_xa(k);
        for s in 0..sp.n() {
            assert_eq!(
                loaded.state.x.get(s, k).to_bits(),
                frow[s].to_bits(),
                "species {s} zone {k}"
            );
        }
    }
}

#[test]
fn bitmask_refusals_conv_vel_alias_overrides_and_species_rules() {
    for (bit, needle) in [
        (1, "lnPgas"),
        (4, "rotation"),
        (6, "RSP2"),
        (8, "reserved_bit_8"),
        (10, "D_omega"),
        (11, "am_nu_rot"),
        (12, "j_rot"),
        (13, "reserved_bit_13"),
        (14, "reserved_bit_14"),
        (15, "RSP"),
        (16, "no_L_basic_variable"),
    ] {
        let err = decode_file_type(1_u32 << bit)
            .expect_err("bit must be refused")
            .to_string();
        assert!(
            err.contains(needle),
            "bit {bit}: expected '{needle}' in '{err}'"
        );
    }
    let rti = decode_file_type(1_u32 << 7).expect("bit 7 (RTI) accepted");
    assert!(rti.has_rti(), "expected has_rti() for bit 7");
    let unk = decode_file_type(1_u32 << 20)
        .expect_err("unknown bit must fail")
        .to_string();
    assert!(unk.contains("20"), "unexpected error: {unk}");

    let basic = Species::of_net_name("basic.net").expect("basic.net");
    let a21 = Species::of_net_name("approx21_cr60_plus_co56.net").expect("a21");
    let basic_mod = "\
36 -- model with conv_vel
M/Msun 2.0D+01
model_number 205
star_age 1.0D+03
initial_z 2.0D-02
n_shells 1
net_name 'basic.net'
species 8
lnd lnT lnR L dq conv_vel h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+38 1.0D+00 2.5D+05 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03

        previous model
               previous n_shells                             1
           previous mass (grams)     3.9768150000000000D+34
              timestep (seconds)     1.0D+08
               dt_next (seconds)     1.0D+08
";
    // conv_vel aliases mlt_vc identically.
    let ov = StartOverrides {
        set_initial_age_yr: Some(0.0),
        set_initial_model_number: Some(0),
        set_initial_dt_yr: Some(50.0),
        limit_initial_dt_yr: Some(10.0),
        set_initial_cumulative_energy_error: Some(0.0),
        set_initial_number_retries: Some(0),
        net_change: false,
        ..StartOverrides::default()
    };
    let loaded = load_mod_str(basic_mod, &basic, &ov).expect("conv_vel ok");
    assert!(loaded.has_mlt_vc);
    assert_eq!(loaded.state.field(MLT_VC).unwrap().values, vec![2.5e5]);
    assert_eq!(loaded.state.age, 0.0);
    assert_eq!(loaded.state.model_number, 0);
    assert_eq!(loaded.dt_next, Some(10.0 * YEAR));
    assert_eq!(loaded.cumulative_energy_error, 0.0);
    assert_eq!(loaded.num_retries, 0);

    // Without bit 5, MLT_VC is omitted (no second Cox switch).
    let no_vc_mod = basic_mod
        .replace("36 -- model with conv_vel", "0 -- minimal model")
        .replace(" conv_vel", "")
        .replace(" 2.5D+05", "");
    let l0 = load_mod_str(&no_vc_mod, &basic, &StartOverrides::default())
        .expect("no vc ok");
    assert!(!l0.has_mlt_vc);
    assert!(l0.state.fields.is_empty());
    assert_eq!(l0.dt_next, Some(yrs_for_init_timestep(20.0) * YEAR));

    // Missing species fails without net_change; succeeds with net_change.
    assert!(load_mod_str(basic_mod, &a21, &StartOverrides::default()).is_err());
    let ov_net = StartOverrides {
        net_change: true,
        ..StartOverrides::default()
    };
    let remapped = load_mod_str(basic_mod, &a21, &ov_net).expect("net_change");
    let sum_x: f64 = (0..a21.n()).map(|s| remapped.state.x.get(s, 0)).sum();
    assert!((sum_x - 1.0).abs() <= 1.0e-15, "sum_x={sum_x}");
    assert_eq!(remapped.state.x.get(a21.index("h1").unwrap(), 0), 0.70);
    assert_eq!(remapped.state.x.get(a21.index("ni56").unwrap(), 0), 1.0e-99);
}

#[test]
fn level1_load_mod_matches_frozen_bit_for_bit() {
    let Some(suite) = mesa_suite_dir() else {
        assert!(!require_zero_skips(), "MESA_DIR unset for level1 oracle");
        eprintln!("SKIPPED level1_load_mod_matches_frozen_bit_for_bit: MESA_DIR unset");
        return;
    };
    let cases = [
        ("timing", "standard_zams.mod", "basic.net", 0.02),
        (
            "1.3M_ms_high_Z",
            "standard_zams_0.040_1.30.mod",
            "basic.net",
            0.04,
        ),
        (
            "1.5M_with_diffusion",
            "standard_1.5_zams.mod",
            "basic.net",
            0.02,
        ),
        (
            "16M_predictive_mix",
            "standard_start.mod",
            "basic.net",
            0.02,
        ),
        ("c13_pocket", "standard_lgL_3.79.mod", "agb.net", 0.01),
        (
            "12M_pre_ms_to_core_collapse",
            "standard_after_core_he_burn.mod",
            "approx21_cr60_plus_co56.net",
            0.0142,
        ),
        (
            "12M_pre_ms_to_core_collapse",
            "standard_after_core_c_burn.mod",
            "approx21_cr60_plus_co56.net",
            0.0142,
        ),
        (
            "12M_pre_ms_to_core_collapse",
            "standard_lgTmax.mod",
            "approx21_cr60_plus_co56.net",
            0.0142,
        ),
        (
            "20M_pre_ms_to_core_collapse",
            "standard_lgTmax.mod",
            "approx21_cr60_plus_co56.net",
            0.0142,
        ),
    ];
    for (case, file, net_name, zbase) in cases {
        let dir = suite.join(case);
        let path = dir.join(file);
        let text = std::fs::read_to_string(&path).expect("read .mod");
        let sp = Species::of_net_name(net_name).expect("species");
        let loaded =
            load_mod_file(&path, &sp, &StartOverrides::default()).expect("new");

        let mut sc = StarControls::default();
        sc.zbase = zbase;
        let mut job = StarJobControls::default();
        net_name.clone_into(&mut job.net_name);
        let fm = do_read_saved_model(&text, sc, job, Some(&dir))
            .expect("frozen do_read_saved_model");
        let nz = fm.nz;
        assert_eq!(loaded.state.n_zones(), nz, "{case}/{file}");
        assert_eq!(loaded.state.model_number, fm.model_number as u64);
        assert_eq!(loaded.state.age.to_bits(), fm.time_sec.to_bits());
        assert_eq!(loaded.state.inner.m.to_bits(), fm.m_center.to_bits());
        assert_eq!(loaded.state.inner.r.to_bits(), fm.r_center.to_bits());
        assert_eq!(loaded.state.inner.l.to_bits(), fm.l_center.to_bits());
        assert_eq!(
            loaded.dt_next.unwrap().to_bits(),
            fm.dt_next.to_bits(),
            "{case}/{file} dt_next"
        );
        assert!(
            diff_slice("dm", &loaded.state.dm, &fm.dm[..nz]).0,
            "{case}/{file} dm"
        );
        assert!(
            diff_slice("ln_rho", &loaded.state.ln_rho, &fm.lnd[..nz]).0,
            "{case}/{file} ln_rho"
        );
        assert!(
            diff_slice("ln_t", &loaded.state.ln_t, &fm.ln_t[..nz]).0,
            "{case}/{file} ln_t"
        );
        assert!(
            diff_slice("ln_r", &loaded.state.ln_r, &fm.ln_r[..nz]).0,
            "{case}/{file} ln_r"
        );
        assert!(
            diff_slice("lum", &loaded.state.lum, &fm.lum[..nz]).0,
            "{case}/{file} lum"
        );
        if let Some(vel) = loaded.state.vel.as_deref() {
            assert!(diff_slice("vel", vel, &fm.v[..nz]).0, "{case}/{file} vel");
        }
        if loaded.has_mlt_vc {
            let vc = &loaded.state.field(MLT_VC).unwrap().values;
            assert!(
                diff_slice("mlt_vc", vc, &fm.mlt_vc[..nz]).0,
                "{case}/{file} mlt_vc"
            );
        }
        for k in 0..nz {
            let frow = fm.cell_xa(k);
            for s in 0..sp.n() {
                assert_eq!(
                    loaded.state.x.get(s, k).to_bits(),
                    frow[s].to_bits(),
                    "{case}/{file} x[{s},{k}]"
                );
            }
        }
        eprintln!(
            "LEVEL1 {case}/{file}: nz={nz} sp={} vel={} mlt_vc={} BIT_EQ (vs do_read_saved_model)",
            sp.n(),
            loaded.state.vel.is_some(),
            loaded.has_mlt_vc
        );
    }
    let _ = M_SUN;
}

#[test]
fn level2_mod_vs_capture_start_and_step1_diff_report() {
    let Some(suite) = mesa_suite_dir() else {
        assert!(!require_zero_skips(), "MESA_DIR unset");
        return;
    };
    let Some(cap_root) = std::env::var_os("SPYRES_LAB_CAPTURES")
        .or_else(|| std::env::var_os("SPYRES_CAPTURES_ROOT"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
    else {
        assert!(
            !require_zero_skips(),
            "SPYRES_LAB_CAPTURES and SPYRES_CAPTURES_ROOT unset"
        );
        eprintln!(
            "SKIPPED level2: SPYRES_LAB_CAPTURES and SPYRES_CAPTURES_ROOT unset"
        );
        return;
    };

    let targets = [
        (
            "timing",
            "standard_zams.mod",
            "p1_steps",
            1_u64,
            "basic.net",
            0.02,
            1.89,
            true,
        ),
        (
            "1.3M_ms_high_Z",
            "standard_zams_0.040_1.30.mod",
            "p1_start",
            1,
            "basic.net",
            0.04,
            2.0,
            true,
        ),
        (
            "1.5M_with_diffusion",
            "standard_1.5_zams.mod",
            "p1_start",
            1,
            "basic.net",
            0.02,
            1.8,
            false,
        ),
        (
            "16M_predictive_mix",
            "standard_start.mod",
            "p1_start",
            11,
            "basic.net",
            0.02,
            1.8,
            false,
        ),
        (
            "c13_pocket",
            "standard_lgL_3.79.mod",
            "p1_start",
            1,
            "agb.net",
            0.01,
            1.73,
            false,
        ),
        (
            "12M_pre_ms_to_core_collapse",
            "standard_after_core_he_burn.mod",
            "p4_start",
            1217,
            "approx21_cr60_plus_co56.net",
            0.0142,
            1.5,
            false,
        ),
        (
            "12M_pre_ms_to_core_collapse",
            "standard_after_core_c_burn.mod",
            "p5_start",
            1521,
            "approx21_cr60_plus_co56.net",
            0.0142,
            1.5,
            false,
        ),
        (
            "12M_pre_ms_to_core_collapse",
            "standard_lgTmax.mod",
            "p1_start",
            2592,
            "approx21_cr60_plus_co56.net",
            0.0142,
            1.5,
            false,
        ),
        (
            "20M_pre_ms_to_core_collapse",
            "standard_lgTmax.mod",
            "p1_start",
            2099,
            "approx21_cr60_plus_co56.net",
            0.0142,
            1.5,
            false,
        ),
    ];

    for (case, mod_file, cap_sub, model, net_name, zbase, alpha, run_step1) in
        targets
    {
        let cap_dir = cap_root.join("star").join(case).join(cap_sub);
        if !cap_dir.is_dir() {
            eprintln!("LEVEL2 {case}/{cap_sub}: capture dir absent, skipped");
            continue;
        }
        let sp = Species::of_net_name(net_name).expect("species");
        let ov = if matches!(
            case,
            "timing" | "1.3M_ms_high_Z" | "1.5M_with_diffusion" | "c13_pocket"
        ) {
            StartOverrides {
                set_initial_age_yr: Some(0.0),
                set_initial_model_number: Some(0),
                set_initial_cumulative_energy_error: Some(0.0),
                ..StartOverrides::default()
            }
        } else {
            StartOverrides::default()
        };
        let mut from_mod =
            load_mod_file(&suite.join(case).join(mod_file), &sp, &ov)
                .expect("load_mod_file")
                .state;
        let mut from_cap =
            load_start_for(&cap_dir, model, &sp).expect("load_start_for");
        let cap_vc = load_speeds(&cap_dir, model).ok();

        eprintln!("=== LEVEL2 START {case}/{cap_sub} m={model} (mod_nz={} cap_nz={}) ===", from_mod.n_zones(), from_cap.n_zones());
        if from_mod.n_zones() != from_cap.n_zones() {
            eprintln!("  nz DIFFERS: mod={} cap={} (capture likely post-wind/remesh/pre-solve)", from_mod.n_zones(), from_cap.n_zones());
            continue;
        }
        for (name, a, b) in [
            ("dm", &from_mod.dm[..], &from_cap.dm[..]),
            ("ln_rho", &from_mod.ln_rho[..], &from_cap.ln_rho[..]),
            ("ln_t", &from_mod.ln_t[..], &from_cap.ln_t[..]),
            ("ln_r", &from_mod.ln_r[..], &from_cap.ln_r[..]),
            ("lum", &from_mod.lum[..], &from_cap.lum[..]),
        ] {
            let (eq, ad, rd) = diff_slice(name, a, b);
            eprintln!("  start.{name:8}: bit_eq={eq} max_abs={ad:.3e} max_rel={rd:.3e}");
        }
        let (mut x_eq, mut x_ad, mut x_rd) = (true, 0.0_f64, 0.0_f64);
        for s in 0..sp.n() {
            let (e, a, r) =
                diff_slice("x", from_mod.x.species(s), from_cap.x.species(s));
            x_eq &= e;
            x_ad = x_ad.max(a);
            x_rd = x_rd.max(r);
        }
        eprintln!("  start.x       : bit_eq={x_eq} max_abs={x_ad:.3e} max_rel={x_rd:.3e}");
        let v_status = match (from_mod.vel.as_deref(), from_cap.vel.as_deref())
        {
            (Some(a), Some(b)) => {
                let (e, ad, rd) = diff_slice("vel", a, b);
                format!("bit_eq={e} max_abs={ad:.3e} max_rel={rd:.3e}")
            }
            (None, None) => "both None".to_owned(),
            (a, b) => {
                format!("PRESENCE DIFF mod={} cap={}", a.is_some(), b.is_some())
            }
        };
        eprintln!("  start.vel     : {v_status}");
        let vc_status = match (
            from_mod.field(MLT_VC).map(|f| &f.values[..]),
            cap_vc.as_deref(),
        ) {
            (Some(a), Some(b)) => {
                let (e, ad, rd) = diff_slice("mlt_vc", a, b);
                format!("bit_eq={e} max_abs={ad:.3e} max_rel={rd:.3e}")
            }
            (None, None) => "both None".to_owned(),
            (a, b) => {
                format!("PRESENCE DIFF mod={} cap={}", a.is_some(), b.is_some())
            }
        };
        eprintln!("  start.mlt_vc  : {vc_status}");
        let nz = from_cap.n_zones();
        let dm_div_dv_lnd: Vec<f64> = (0..nz)
            .map(|k| {
                let r_out = from_cap.ln_r[k].exp();
                let r_in = if k + 1 < nz {
                    from_cap.ln_r[k + 1].exp()
                } else {
                    from_cap.inner.r
                };
                let dv = (FOUR_PI / 3.0)
                    * (r_out * r_out * r_out - r_in * r_in * r_in);
                (from_cap.dm[k] / dv).ln()
            })
            .collect();
        let (dv_eq, dv_ad, dv_rd) =
            diff_slice("lnd_vs_dm_div_dv", &from_cap.ln_rho, &dm_div_dv_lnd);
        eprintln!(
            "  start.lnd_vs_dm_div_dv: bit_eq={dv_eq} max_abs={dv_ad:.3e} max_rel={dv_rd:.3e}"
        );
        eprintln!(
            "  start.age     : mod={:.6e} cap={:.6e} bit_eq={}",
            from_mod.age,
            from_cap.age,
            from_mod.age.to_bits() == from_cap.age.to_bits()
        );
        eprintln!(
            "  start.model   : mod={} cap={}",
            from_mod.model_number, from_cap.model_number
        );

        if run_step1 {
            if let Some(vc) = cap_vc {
                conv_speed::store(&mut from_cap, vc);
            }
            from_mod.dt = from_cap.dt;
            from_mod.age = from_cap.age;
            let mut cfg = StarConfig::new(net_name, zbase, alpha);
            cfg.schedule = vec![from_cap.dt];
            cfg.remesh = true;
            let mut sm_opt: Option<State> = None;
            let _ = evolve::<spyres_next_num::Exact>(
                &cfg,
                from_mod,
                0.0,
                1,
                |_, _, st| sm_opt = Some(st.clone()),
            )
            .expect("step1 from_mod");
            let mut sc_opt: Option<State> = None;
            let _ = evolve::<spyres_next_num::Exact>(
                &cfg,
                from_cap,
                0.0,
                1,
                |_, _, st| sc_opt = Some(st.clone()),
            )
            .expect("step1 from_cap");
            let sm = sm_opt.expect("mod end state");
            let sc = sc_opt.expect("cap end state");
            eprintln!(
                "  --- POST STEP 1 {case} (mod_nz={} cap_nz={}) ---",
                sm.n_zones(),
                sc.n_zones()
            );
            if sm.n_zones() == sc.n_zones() {
                for (name, a, b) in [
                    ("dm", &sm.dm[..], &sc.dm[..]),
                    ("ln_rho", &sm.ln_rho[..], &sc.ln_rho[..]),
                    ("ln_t", &sm.ln_t[..], &sc.ln_t[..]),
                    ("ln_r", &sm.ln_r[..], &sc.ln_r[..]),
                    ("lum", &sm.lum[..], &sc.lum[..]),
                ] {
                    let (eq, ad, rd) = diff_slice(name, a, b);
                    eprintln!("  step1.{name:8}: bit_eq={eq} max_abs={ad:.3e} max_rel={rd:.3e}");
                }
                let (mut sx_eq, mut sx_ad, mut sx_rd) =
                    (true, 0.0_f64, 0.0_f64);
                for s in 0..sp.n() {
                    let (e, a, r) =
                        diff_slice("x", sm.x.species(s), sc.x.species(s));
                    sx_eq &= e;
                    sx_ad = sx_ad.max(a);
                    sx_rd = sx_rd.max(r);
                }
                eprintln!("  step1.x       : bit_eq={sx_eq} max_abs={sx_ad:.3e} max_rel={sx_rd:.3e}");
            }
        }
    }
}

#[test]
fn bit5_mlt_vc_controls_tdc_cox_fallback_on_step1() {
    let Some(suite) = mesa_suite_dir() else {
        assert!(!require_zero_skips(), "MESA_DIR unset");
        return;
    };
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let path = suite.join("timing/standard_zams.mod");
    let text_with = std::fs::read_to_string(&path).expect("read timing .mod");
    let ov = StartOverrides {
        set_initial_age_yr: Some(0.0),
        set_initial_model_number: Some(0),
        set_initial_cumulative_energy_error: Some(0.0),
        ..StartOverrides::default()
    };
    let with_vc = load_mod_str(&text_with, &sp, &ov).expect("with bit 5");
    assert!(with_vc.has_mlt_vc);
    assert!(with_vc.state.field(MLT_VC).is_some());

    // Build equivalent .mod with bit 5 cleared and the conv_vel column dropped.
    let mut lines_no = Vec::new();
    let mut vc_col: Option<usize> = None;
    for line in text_with.lines() {
        let t = line.trim();
        if t.starts_with("36 --") {
            lines_no.push("0 -- model without mlt_vc".to_owned());
        } else if t.starts_with("lnd ") {
            let cols: Vec<&str> = t.split_whitespace().collect();
            vc_col =
                cols.iter().position(|&c| c == "conv_vel" || c == "mlt_vc");
            let kept: Vec<&str> = cols
                .into_iter()
                .filter(|&c| c != "conv_vel" && c != "mlt_vc")
                .collect();
            lines_no.push(kept.join(" "));
        } else if let Some(ci) = vc_col {
            if t.starts_with("previous ")
                || t.starts_with("timestep ")
                || t.starts_with("dt_next ")
            {
                vc_col = None;
                lines_no.push(line.to_owned());
                continue;
            }
            let toks: Vec<&str> = t.split_whitespace().collect();
            if toks.len() > 1 + ci {
                let mut out = Vec::with_capacity(toks.len() - 1);
                for (i, tok) in toks.into_iter().enumerate() {
                    if i != 1 + ci {
                        out.push(tok);
                    }
                }
                lines_no.push(out.join(" "));
            } else {
                lines_no.push(line.to_owned());
            }
        } else {
            lines_no.push(line.to_owned());
        }
    }
    let text_no = lines_no.join("\n");
    let no_vc = load_mod_str(&text_no, &sp, &ov).expect("without bit 5");
    assert!(!no_vc.has_mlt_vc);
    assert!(no_vc.state.field(MLT_VC).is_none());

    // Run step 1 under TDC: without bit 5 starts with no MLT_VC (Cox) and
    // gains MLT_VC after step 1; with bit 5 keeps its saved speeds into step 1.
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv.option = MltOption::Tdc(TdcControls::mesa(1.89));
    let dt = 1.0e5 * YEAR;
    let mut s_with = with_vc.state;
    let mut s_no = no_vc.state;
    s_with.dt = dt;
    s_no.dt = dt;
    cfg.schedule = vec![dt];
    let mut end_with: Option<State> = None;
    let _ =
        evolve::<spyres_next_num::Exact>(&cfg, s_with, 0.0, 1, |_, _, st| {
            end_with = Some(st.clone())
        })
        .expect("step 1 with bit 5");
    let mut end_no: Option<State> = None;
    let _ = evolve::<spyres_next_num::Exact>(&cfg, s_no, 0.0, 1, |_, _, st| {
        end_no = Some(st.clone())
    })
    .expect("step 1 without bit 5");
    let end_with = end_with.expect("with end");
    let end_no = end_no.expect("no end");
    let vc_after_with =
        &end_with.field(MLT_VC).expect("with has MLT_VC").values;
    let vc_after_no = &end_no.field(MLT_VC).expect("no gains MLT_VC").values;
    assert_eq!(vc_after_with.len(), end_with.n_zones());
    assert_eq!(vc_after_no.len(), end_no.n_zones());
    let (_, ad, rd) =
        diff_slice("tdc_step1_mlt_vc", vc_after_with, vc_after_no);
    eprintln!("BIT5 TDC step1: no_vc gained MLT_VC; diff vs with_vc max_abs={ad:.3e} max_rel={rd:.3e}");
    assert!(
        ad > 0.0,
        "expected step 1 TDC output to differ between saved mlt_vc (bit 5) and Cox fallback (no bit 5)"
    );
}

#[test]
fn nonfinite_zone_values_and_stray_columns_are_refused() {
    let basic = Species::of_net_name("basic.net").expect("basic.net");
    let base_mod = "\
4 -- model with 2models only
M/Msun 2.0D+01
model_number 1
star_age 1.0D+03
initial_z 1.0D-02
n_shells 2
net_name 'basic.net'
species 8
lnd lnT lnR L dq h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 1.0D+01 2.5D+01 1.0D+38 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03
2 -9.0D+00 1.1D+01 2.4D+01 5.0D+37 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03

        previous model
               previous n_shells                             2
           previous mass (grams)     3.9768150000000000D+34
              timestep (seconds)     1.0D+08
               dt_next (seconds)     1.0D+08
";
    // Sanity: clean input loads.
    load_mod_str(base_mod, &basic, &StartOverrides::default())
        .expect("clean mod");

    // Non-finite values in structure and species columns name zone AND column.
    for (needle, bad_tok, zone_str, col_name) in [
        ("1.0D+01 2.5D+01", "NaN", "zone 1", "lnT"),
        ("5.0D+37 5.0D-01", "Inf", "zone 2", "L"),
        ("7.0D-01 0.0D+00", "-Inf", "zone 1", "h1"),
        ("3.0D-03\n", "NaN\n", "zone 2", "mg24"),
    ] {
        let mutated = if zone_str == "zone 2" && col_name == "mg24" {
            base_mod.replacen(
                "2 -9.0D+00 1.1D+01 2.4D+01 5.0D+37 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 3.0D-03",
                "2 -9.0D+00 1.1D+01 2.4D+01 5.0D+37 5.0D-01 7.0D-01 0.0D+00 2.8D-01 4.0D-03 1.0D-03 1.0D-02 2.0D-03 NaN",
                1,
            )
        } else {
            let rep = needle.replacen(
                needle.split_whitespace().next().unwrap(),
                bad_tok,
                1,
            );
            base_mod.replacen(needle, &rep, 1)
        };
        let err = load_mod_str(&mutated, &basic, &StartOverrides::default())
            .expect_err("non-finite must fail")
            .to_string();
        assert!(
            err.contains(zone_str) && err.contains(col_name),
            "expected {zone_str} and '{col_name}' in '{err}'"
        );
    }

    // Stray v / mlt_vc / conv_vel columns when their file_type bits are clear.
    for (col, bit_needle) in
        [("v", "bit 3"), ("mlt_vc", "bit 5"), ("conv_vel", "bit 5")]
    {
        let stray = base_mod
            .replace("dq h1", &format!("dq {col} h1"))
            .replace("5.0D-01 7.0D-01", "5.0D-01 1.0D+03 7.0D-01");
        let err = load_mod_str(&stray, &basic, &StartOverrides::default())
            .expect_err("stray column must fail")
            .to_string();
        assert!(
            err.contains(col) && err.contains(bit_needle),
            "expected '{col}' and '{bit_needle}' in '{err}'"
        );
    }

    // Solar-abundance injection into a non-empty bucket (basic.net -> agb.net,
    // adding h2 into Z=1) now follows set_x_new / set_new_abundances bit for
    // bit against the frozen engine, across both adjust=true and adjust=false.
    let agb = Species::of_net_name("agb.net").expect("agb.net");
    for adjust in [true, false] {
        let ov_net = StartOverrides {
            net_change: true,
            adjust_abundances_for_new_isos: Some(adjust),
            ..StartOverrides::default()
        };
        let loaded = load_mod_str(base_mod, &agb, &ov_net)
            .expect("net_change set_new_abundances must succeed");
        let mut sc = StarControls::default();
        sc.initial_z = loaded.header.initial_z;
        let mut job = StarJobControls::default();
        "basic.net".clone_into(&mut job.net_name);
        let mut fm = do_read_saved_model(base_mod, sc, job, None)
            .expect("frozen do_read_saved_model");
        spyres_star::micro::micro::change_model_network_with_adjust(
            &mut fm, "agb.net", None, adjust,
        )
        .expect("frozen change_model_network_with_adjust");
        for k in 0..fm.nz {
            let frow = fm.cell_xa(k);
            for s in 0..agb.n() {
                assert_eq!(
                    loaded.state.x.get(s, k).to_bits(),
                    frow[s].to_bits(),
                    "basic->agb adjust={adjust} zone={k} species={}",
                    agb.names()[s]
                );
            }
        }
    }
}

#[test]
fn level1_20m_net_change_matches_frozen_change_model_network() {
    let Some(suite) = mesa_suite_dir() else {
        assert!(!require_zero_skips(), "MESA_DIR unset for 20M net_change");
        eprintln!(
            "SKIPPED level1_20m_net_change_matches_frozen_change_model_network: MESA_DIR unset"
        );
        return;
    };
    let dir = suite.join("20M_z2m2_high_rotation");
    let path = dir.join("20M.mod");
    let text = std::fs::read_to_string(&path).expect("read 20M.mod");
    let a21 =
        Species::of_net_name("approx21_cr60_plus_co56.net").expect("approx21");
    let ov = StartOverrides {
        net_change: true,
        ..StartOverrides::default()
    };
    let loaded = load_mod_file(&path, &a21, &ov).expect("new net_change");

    let mut sc = StarControls::default();
    sc.zbase = 0.01;
    let mut job = StarJobControls::default();
    "basic.net".clone_into(&mut job.net_name);
    let mut fm = do_read_saved_model(&text, sc, job, Some(&dir))
        .expect("frozen do_read_saved_model");
    spyres_star::micro::micro::change_model_network_with_adjust(
        &mut fm,
        "approx21_cr60_plus_co56.net",
        Some(&dir),
        true,
    )
    .expect("frozen change_model_network_with_adjust");

    let nz = fm.nz;
    let ns = a21.n();
    assert_eq!(loaded.state.n_zones(), nz);
    assert_eq!(fm.species, ns);
    let mut eq = true;
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut first_diff: Option<(usize, usize, f64, f64)> = None;
    for k in 0..nz {
        let frow = fm.cell_xa(k);
        for s in 0..ns {
            let a = loaded.state.x.get(s, k);
            let b = frow[s];
            if a.to_bits() != b.to_bits() {
                eq = false;
                if first_diff.is_none() {
                    first_diff = Some((k, s, a, b));
                }
            }
            let ad = (a - b).abs();
            let rd = if b != 0.0 { ad / b.abs() } else { ad };
            max_abs = max_abs.max(ad);
            max_rel = max_rel.max(rd);
        }
    }
    eprintln!(
        "LEVEL1 20M_z2m2_high_rotation/20M.mod net_change ({nz}x{ns}): \
         bit_eq={eq} max_abs={max_abs:.3e} max_rel={max_rel:.3e} \
         first_diff={first_diff:?}"
    );
    assert!(
        eq,
        "20M net_change mismatch vs frozen: max_abs={max_abs:.3e} \
         max_rel={max_rel:.3e} first_diff={first_diff:?}"
    );
}

#[test]
fn lgt_ramp_cospi_injection_matches_frozen_bits() {
    let basic = Species::of_net_name("basic.net").expect("basic.net");
    let agb = Species::of_net_name("agb.net").expect("agb.net");
    assert!(basic.n() < agb.n());
    // Three zones straddling lgT_lo = 5.2 and lgT_hi = 5.5:
    // 5.0 (full xsol), 5.35 (cospi midpoint), 5.8 (zero).
    let ln10 = spyres_next_star::consts::LN10;
    let mod_text = format!(
        "\
32 -- three-zone lgT ramp test
M/Msun      1.0000000000000000D+00
model_number                   1
star_age      1.0000000000000000D+00
initial_z     2.0000000000000000D-02
n_shells                       3
net_name   'basic.net'
species                        8
lnd lnT lnR L dq mlt_vc h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 {:.16e} 2.4D+01 1.0D+33 3.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
2 -9.0D+00 {:.16e} 2.3D+01 1.0D+33 3.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
3 -8.0D+00 {:.16e} 2.2D+01 1.0D+33 4.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
",
        5.0 * ln10,
        5.35 * ln10,
        5.8 * ln10
    );
    let ov = StartOverrides {
        net_change: true,
        ..StartOverrides::default()
    };
    let loaded = load_mod_str(&mod_text, &agb, &ov).expect("load ramp");
    let mut sc = StarControls::default();
    sc.initial_z = 0.02;
    let mut job = StarJobControls::default();
    "basic.net".clone_into(&mut job.net_name);
    let mut fm = do_read_saved_model(&mod_text, sc, job, None).expect("frozen");
    spyres_star::micro::micro::change_model_network_with_adjust(
        &mut fm, "agb.net", None, true,
    )
    .expect("frozen ramp");
    let ih2 = agb.index("h2").expect("h2");
    assert!(loaded.state.x.get(ih2, 0) > loaded.state.x.get(ih2, 1));
    assert!(loaded.state.x.get(ih2, 1) > loaded.state.x.get(ih2, 2));
    for k in 0..3 {
        let frow = fm.cell_xa(k);
        for s in 0..agb.n() {
            assert_eq!(
                loaded.state.x.get(s, k).to_bits(),
                frow[s].to_bits(),
                "ramp zone={k} species={}",
                agb.names()[s]
            );
        }
    }
}

#[test]
fn get_test_lgt_mlt_d_walk_matches_frozen_bits() {
    use spyres_next_star::init_mod::load_mod_str_with_mlt_d;

    let agb = Species::of_net_name("agb.net").expect("agb.net");
    let ln10 = spyres_next_star::consts::LN10;
    // Five zones crossing lgT = 5.2..5.5 with mlt_d >= 100 connecting
    // zones 0->1->2 (stopping before zone 3 where mlt_d = 50 < 100).
    let mod_text = format!(
        "\
32 -- five-zone get_test_lgT mlt_D walk test
M/Msun      1.0000000000000000D+00
model_number                   1
star_age      1.0000000000000000D+00
initial_z     2.0000000000000000D-02
n_shells                       5
net_name   'basic.net'
species                        8
lnd lnT lnR L dq mlt_vc h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 {:.16e} 2.4D+01 1.0D+33 2.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
2 -9.5D+00 {:.16e} 2.35D+01 1.0D+33 2.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
3 -9.0D+00 {:.16e} 2.3D+01 1.0D+33 2.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
4 -8.5D+00 {:.16e} 2.25D+01 1.0D+33 2.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
5 -8.0D+00 {:.16e} 2.2D+01 1.0D+33 2.0D-01 0.0D+00 0.70D+00 1.0D-05 0.28D+00 4.0D-03 1.0D-03 1.0D-02 2.0D-03 2.99D-03
",
        5.00 * ln10,
        5.25 * ln10,
        5.40 * ln10,
        5.60 * ln10,
        5.80 * ln10,
    );
    let mlt_d = [0.0, 1.0e3, 1.0e3, 50.0, 1.0e3];
    let ov = StartOverrides {
        net_change: true,
        ..StartOverrides::default()
    };
    let loaded = load_mod_str_with_mlt_d(&mod_text, &agb, &ov, &mlt_d)
        .expect("load with mlt_d");
    let loaded_no_d =
        load_mod_str(&mod_text, &agb, &ov).expect("load without mlt_d");
    let mut sc = StarControls::default();
    sc.initial_z = 0.02;
    let mut job = StarJobControls::default();
    "basic.net".clone_into(&mut job.net_name);
    let mut fm = do_read_saved_model(&mod_text, sc, job, None).expect("frozen");
    fm.mlt_d.copy_from_slice(&mlt_d);
    spyres_star::micro::micro::change_model_network_with_adjust(
        &mut fm, "agb.net", None, true,
    )
    .expect("frozen mlt_d ramp");
    let ih2 = agb.index("h2").expect("h2");
    // Zones 0, 1, 2 all share lgT=5.40 via mlt_d walk, strictly lower h2 than
    // zone 0 without mlt_d (lgT=5.00).
    assert!(loaded.state.x.get(ih2, 0) < loaded_no_d.state.x.get(ih2, 0));
    assert_eq!(
        loaded.state.x.get(ih2, 0).to_bits(),
        loaded.state.x.get(ih2, 2).to_bits()
    );
    assert!(loaded.state.x.get(ih2, 2) > loaded.state.x.get(ih2, 3));
    for k in 0..5 {
        let frow = fm.cell_xa(k);
        for s in 0..agb.n() {
            assert_eq!(
                loaded.state.x.get(s, k).to_bits(),
                frow[s].to_bits(),
                "mlt_d walk zone={k} species={}",
                agb.names()[s]
            );
        }
    }
}

#[test]
fn level1_six_cases_net_change_and_drop_match_frozen_bits() {
    let Some(suite) = mesa_suite_dir() else {
        assert!(
            !require_zero_skips(),
            "MESA_DIR unset for 6-case net_change"
        );
        eprintln!(
            "SKIPPED level1_six_cases_net_change_and_drop_match_frozen_bits: \
             MESA_DIR unset"
        );
        return;
    };
    let cases = [
        (
            "high_z",
            "standard_zams.mod",
            "basic.net",
            "o18_and_ne22.net",
        ),
        ("hot_cool_wind", "zams.mod", "basic.net", "o18_and_ne22.net"),
        (
            "semiconvection",
            "1.5_zams_a09.mod",
            "basic.net",
            "pp_and_cno_extras.net",
        ),
        (
            "5M_cepheid_blue_loop",
            "standard_start.mod",
            "pp_cno_extras_o18_ne22.net",
            "basic.net",
        ),
        (
            "7M_prems_to_AGB",
            "standard_start.mod",
            "o18_and_ne22.net",
            "basic.net",
        ),
        (
            "cburn_inward",
            "standard_end_core_he_burn.mod",
            "sagb_NeNa_MgAl.net",
            "basic.net",
        ),
    ];
    let ov = StartOverrides {
        net_change: true,
        ..StartOverrides::default()
    };
    for (case, mod_file, src_net, dst_net) in cases {
        let dir = suite.join(case);
        let path = dir.join(mod_file);
        assert_eq!(read_mod_net_name(&path).expect("net_name"), src_net);
        let target = Species::of_net_name(dst_net).expect("target net");
        let loaded = load_mod_file(&path, &target, &ov).expect("new load");

        let text = std::fs::read_to_string(&path).expect("read mod");
        let mut sc = StarControls::default();
        sc.initial_z = loaded.header.initial_z;
        let mut job = StarJobControls::default();
        src_net.clone_into(&mut job.net_name);
        let mut fm = do_read_saved_model(&text, sc, job, Some(&dir))
            .expect("frozen read");
        spyres_star::micro::micro::change_model_network_with_adjust(
            &mut fm,
            dst_net,
            Some(&dir),
            true,
        )
        .expect("frozen change_net");

        let nz = fm.nz;
        let ns = target.n();
        assert_eq!(loaded.state.n_zones(), nz, "{case}: nz mismatch");
        assert_eq!(fm.species, ns, "{case}: ns mismatch");
        let mut eq = true;
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut first_diff: Option<(usize, usize, f64, f64)> = None;
        for k in 0..nz {
            let frow = fm.cell_xa(k);
            for s in 0..ns {
                let a = loaded.state.x.get(s, k);
                let b = frow[s];
                if a.to_bits() != b.to_bits() {
                    eq = false;
                    if first_diff.is_none() {
                        first_diff = Some((k, s, a, b));
                    }
                }
                let ad = (a - b).abs();
                let rd = if b != 0.0 { ad / b.abs() } else { ad };
                max_abs = max_abs.max(ad);
                max_rel = max_rel.max(rd);
            }
        }
        eprintln!(
            "NET_CHANGE {case}/{mod_file} ({src_net} -> {dst_net}, \
             {nz}x{ns}): bit_eq={eq} max_abs={max_abs:.3e} \
             max_rel={max_rel:.3e} first_diff={first_diff:?}"
        );
        assert!(
            eq,
            "{case} ({src_net}->{dst_net}) mismatch: max_abs={max_abs:.3e} \
             max_rel={max_rel:.3e} first_diff={first_diff:?}"
        );
    }
}

#[test]
fn remove_initial_center_by_temperature_matches_mesa_geometry() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let xmstar = 1.0_f64 * M_SUN;
    let m_center0 = 0.2_f64 * M_SUN;
    let m_tot_msun = 1.2_f64;
    let l_center0 = 1.5e33_f64;
    let t_vals = [5.0e5_f64, 1.5e6, 2.1e6, 5.0e6];
    let lnt: Vec<f64> = t_vals.iter().map(|t| t.ln()).collect();
    let mod_text = format!(
        "\
! synthetic 4-zone model for remove_initial_center_by_temperature
44 -- v and mlt_vc
M/Msun      {m_tot_msun:.16e}
model_number                   10
star_age      1.0000000000000000D+06
initial_z     2.0000000000000000D-02
n_shells                        4
net_name   'basic.net'
species                         8
xmstar      {xmstar:.16e}
R_center    1.0000000000000000D+09
L_center    {l_center0:.16e}
v_center    0.0000000000000000D+00
total_energy -1.0000000000000000D+48
cumulative_energy_error  0.0000000000000000D+00
num_retries                     0

lnd lnT lnR L dq v mlt_vc h1 he3 he4 c12 n14 o16 ne20 mg24
1 -1.0D+01 {:.16e} 2.50D+01 4.0D+33 1.0D-01 -1.0D+02 1.0D+04 0.70 0.0 0.28 0.004 0.001 0.01 0.002 0.003
2 -8.0D+00 {:.16e} 2.40D+01 3.0D+33 2.0D-01 -2.0D+02 2.0D+04 0.65 0.0 0.33 0.004 0.001 0.01 0.002 0.003
3 -6.0D+00 {:.16e} 2.30D+01 2.0D+33 3.0D-01 3.5D+02 3.0D+04 0.50 0.0 0.48 0.004 0.001 0.01 0.002 0.003
4 -4.0D+00 {:.16e} 2.20D+01 1.0D+33 4.0D-01 4.5D+02 4.0D+04 0.30 0.0 0.68 0.004 0.001 0.01 0.002 0.003

        previous model
               previous n_shells                             4
           previous mass (grams)     {:.16e}
              timestep (seconds)     1.0000000000000000D+12
               dt_next (seconds)     1.0000000000000000D+12
",
        lnt[0],
        lnt[1],
        lnt[2],
        lnt[3],
        m_tot_msun * M_SUN,
    );

    let base =
        load_mod_str(&mod_text, &sp, &StartOverrides::default()).expect("base");
    let orig_dm = base.state.dm.clone();
    let orig_x0: Vec<f64> = base.state.x.species(0).to_vec();
    let orig_vc = base.state.field(MLT_VC).expect("mlt_vc").values.clone();

    // Default flags: adjust_L_center=true, set_zero_v_center=false.
    let ov = StartOverrides {
        remove_initial_center_by_temperature: Some(2.0e6),
        ..StartOverrides::default()
    };
    let trimmed = load_mod_str(&mod_text, &sp, &ov).expect("trimmed");
    assert_eq!(trimmed.state.n_zones(), 2);
    assert_eq!(trimmed.header.n_shells, 2);
    let expected_m_center = m_center0 + (orig_dm[3] + orig_dm[2]);
    let expected_xmstar = orig_dm[1] + orig_dm[0];
    assert!(
        (trimmed.state.inner.m - expected_m_center).abs()
            <= 1.0e-15 * expected_m_center
    );
    assert!(
        (trimmed.header.xmstar.expect("xmstar") - expected_xmstar).abs()
            <= 1.0e-15 * expected_xmstar
    );
    assert_eq!(trimmed.state.inner.r, base.state.ln_r[2].exp());
    assert_eq!(trimmed.header.r_center, base.state.ln_r[2].exp());
    assert_eq!(trimmed.state.inner.l, base.state.lum[2]);
    assert_eq!(trimmed.header.l_center, base.state.lum[2]);
    assert_eq!(trimmed.header.v_center, 3.5e2);
    assert_eq!(trimmed.state.dm, &orig_dm[..2]);
    assert_eq!(trimmed.state.x.species(0), &orig_x0[..2]);
    assert_eq!(trimmed.state.vel.as_deref(), Some(&[-1.0e2, -2.0e2][..]));
    assert_eq!(
        trimmed.state.field(MLT_VC).expect("mlt_vc").values,
        &orig_vc[..2]
    );

    // adjust_L_center=false, set_zero_v_center=true.
    let mut keep_l = base.clone();
    let removed =
        remove_initial_center_by_temperature(&mut keep_l, 2.0e6, false, true)
            .expect("keep_l");
    assert_eq!(removed, 2);
    assert_eq!(keep_l.state.inner.l, l_center0);
    assert_eq!(keep_l.header.l_center, l_center0);
    assert_eq!(keep_l.header.v_center, 0.0);

    // temperature == 0.0 and k == 0 (T[0] >= T_cut) are no-ops.
    let mut noop = base.clone();
    assert_eq!(
        remove_initial_center_by_temperature(&mut noop, 0.0, true, false)
            .expect("zero"),
        0
    );
    assert_eq!(
        remove_initial_center_by_temperature(&mut noop, 4.0e5, true, false)
            .expect("k0"),
        0
    );
    assert_eq!(noop, base);

    // No zone reaches T_cut -> error (MESA ierr = -1).
    let mut too_hot = base;
    assert!(remove_initial_center_by_temperature(
        &mut too_hot,
        1.0e7,
        true,
        false
    )
    .is_err());
}

#[test]
fn set_uniform_initial_composition_folds_h2_and_validates_bounds() {
    use spyres_next_star::init_mod::{
        set_uniform_initial_composition, UniformCompOverride,
    };
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let nz = 3;
    let mut state = State {
        dm: vec![1.0; nz],
        ln_rho: vec![0.0; nz],
        ln_t: vec![13.0; nz],
        ln_r: vec![20.0; nz],
        lum: vec![1.0; nz],
        vel: None,
        u: None,
        j_rot: None,
        x: SpeciesMajor::zeros(sp.n(), nz),
        age: 0.0,
        dt: 0.0,
        model_number: 0,
        inner: InnerBoundary::default(),
        fields: Vec::new(),
    };

    // basic.net has no h2, so h2 folds into h1; zero metals with zfracs = 3.
    let comp = UniformCompOverride {
        h1: 0.74,
        h2: 0.01,
        he3: 0.0,
        he4: 0.25,
        initial_zfracs: 3,
        dump_missing_metals_into_heaviest: true,
    };
    set_uniform_initial_composition(&mut state, &sp, &comp).expect("fold h2");
    for k in 0..nz {
        assert!((state.x.get(sp.h1, k) - 0.75).abs() < 1e-15);
        assert!((state.x.get(sp.he4, k) - 0.25).abs() < 1e-15);
    }

    // Small negative within -1e-15 is tolerated (adjust_xyz.f90:1108-1112),
    // below -1e-15 is rejected.
    let tiny_neg = UniformCompOverride {
        h2: -5e-16,
        h1: 0.75,
        ..comp
    };
    set_uniform_initial_composition(&mut state, &sp, &tiny_neg)
        .expect("tiny neg allowed");
    let bad_neg = UniformCompOverride { h2: -1e-6, ..comp };
    assert!(set_uniform_initial_composition(&mut state, &sp, &bad_neg).is_err());

    // Sum > 1 + 1e-15 is rejected (adjust_xyz.f90:1121).
    let bad_sum = UniformCompOverride { h1: 0.80, ..comp };
    assert!(set_uniform_initial_composition(&mut state, &sp, &bad_sum).is_err());

    // Explicit h2 in pp_extras.net stays in h2 instead of folding into h1.
    let sp_pp = Species::of_net_name("pp_extras.net").expect("pp_extras.net");
    let idx_h2 = sp_pp
        .names()
        .iter()
        .position(|n| n == "h2")
        .expect("h2 in pp_extras.net");
    let mut state_pp = State {
        x: SpeciesMajor::zeros(sp_pp.n(), nz),
        ..state
    };
    let comp_pp = UniformCompOverride {
        h1: 0.7349,
        h2: 2.75e-5,
        he3: 8.5e-5,
        he4: 0.24,
        initial_zfracs: 6,
        dump_missing_metals_into_heaviest: true,
    };
    set_uniform_initial_composition(&mut state_pp, &sp_pp, &comp_pp)
        .expect("pp_extras");
    for k in 0..nz {
        assert!((state_pp.x.get(sp_pp.h1, k) - 0.7349).abs() < 1e-15);
        assert!((state_pp.x.get(idx_h2, k) - 2.75e-5).abs() < 1e-15);
    }

    // Custom initial_zfracs = 0 is rejected.
    let bad_zf = UniformCompOverride {
        initial_zfracs: 0,
        ..comp_pp
    };
    assert!(
        set_uniform_initial_composition(&mut state_pp, &sp_pp, &bad_zf)
            .is_err()
    );
}
