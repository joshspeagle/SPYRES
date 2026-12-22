// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `io/profile/eval.rs`.

use crate::io::history::MesaCellValue;
use crate::io::report::{csound_face_at, safe_log10, StepReportContext};
use crate::state::model::StarModel;
use spyres_const::{L_SUN, M_SUN, R_SUN, SECDAY, TWO_PI};
use spyres_eos::I_DE_DRHO;

use crate::io::profile::columns::parse_star_profile_columns;
use crate::io::profile::eval::*;
use crate::io::profile::writer::format_star_profile_text;
use spyres_const::STANDARD_CGRAV;

fn eval_float(
    name: &'static str,
    model: &StarModel,
    ctx: &StepReportContext,
    prefixes: &ProfilePrefixCache,
    k: usize,
) -> f64 {
    match eval_profile_scalar(name, model, ctx, prefixes, k).expect(name) {
        MesaCellValue::Float(v) => v,
        MesaCellValue::Int(v) => v as f64,
    }
}

#[test]
fn test_eval_profile_scalar_supports_train9_astero_and_solar_columns() {
    let col_text = "\
dE_dRho
ergs_mdot
ergs_error
ergs_eps_grav_plus_eps_mdot
brunt_A
brunt_N2_dimensionless
brunt_N_dimensionless
brunt_frequency
log_brunt_nu
log_lamb_Sl1
log_lamb_Sl2
log_lamb_Sl3
log_lamb_Sl10
acoustic_r_div_R_phot
";
    let specs = parse_star_profile_columns(col_text, None)
        .expect("all 14 newly wired profile columns must parse");
    assert_eq!(specs.len(), 14);

    let mut model = StarModel::new(
        2,
        vec![1],
        crate::StarJobControls::default(),
        crate::StarControls::default(),
    );
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = true;
    }).unwrap();
    model.mstar = M_SUN;
    model.dt = 1.0e5;
    model.m = vec![M_SUN, 0.5 * M_SUN];
    model.m_grav = vec![M_SUN, 0.5 * M_SUN];
    model.dm = vec![0.5 * M_SUN, 0.5 * M_SUN];
    model.dq = vec![0.5, 0.5];
    model.r = vec![R_SUN, 0.5 * R_SUN];
    model.r_center = 0.0;
    model.t = vec![5777.0, 1.0e6];
    model.rho = vec![1.0e-7, 1.0];
    model.lum = vec![L_SUN, 0.8 * L_SUN];
    model.teff = 5777.0;
    model.opacity = vec![0.5, 1.0];
    model.tau = vec![1.0, 2.0];
    model.csound = vec![1.0e6, 2.0e6];
    model.cgrav = vec![STANDARD_CGRAV, STANDARD_CGRAV];
    model.grav = vec![2.74e4, 5.48e4];
    model.eos_res[0][I_DE_DRHO] = -1.25e12;
    model.eos_res[1][I_DE_DRHO] = 3.5e13;
    model.eps_mdot = vec![2.5, -1.5];
    model.eps_grav_ad[0].val = 7.5;
    model.eps_grav_ad[1].val = 4.5;
    model.aux.ergs_error = vec![1.25e32, -2.5e31];
    model.brunt_n2 = vec![4.0e-6, -9.0e-6];
    crate::io::report::do_report_summaries(&mut model)
        .expect("do_report_summaries");

    let ctx =
        StepReportContext::compute(&model).expect("StepReportContext::compute");
    let prefixes =
        ProfilePrefixCache::build(&model, &ctx, &specs).expect("prefixes");
    let omega_dyn2 =
        3.0 * model.cgrav[0] * model.m_grav[0] / spyres_math::pow3(model.r[0]);

    // Zone 0 (positive N^2, surface photosphere at r[0] since tau[0] >= 2/3).
    assert!(
        (eval_float("dE_dRho", &model, &ctx, &prefixes, 0) + 1.25e12).abs()
            <= 1e-12
    );
    assert!(
        (eval_float("ergs_mdot", &model, &ctx, &prefixes, 0)
            - 2.5 * 0.5 * M_SUN * 1.0e5)
            .abs()
            <= 1e-12 * (2.5 * 0.5 * M_SUN * 1.0e5)
    );
    assert!(
        (eval_float("ergs_error", &model, &ctx, &prefixes, 0) - 1.25e32).abs()
            <= 1e-12
    );
    assert!(
        (eval_float("ergs_eps_grav_plus_eps_mdot", &model, &ctx, &prefixes, 0)
            - 10.0 * 0.5 * M_SUN * 1.0e5)
            .abs()
            <= 1e-12 * (10.0 * 0.5 * M_SUN * 1.0e5)
    );
    let expected_a0 = 4.0e-6 * R_SUN / 2.74e4;
    assert!(
        (eval_float("brunt_A", &model, &ctx, &prefixes, 0) - expected_a0).abs()
            <= 1e-12
    );
    let expected_n2_dim0 = 4.0e-6 / omega_dyn2;
    assert!(
        (eval_float("brunt_N2_dimensionless", &model, &ctx, &prefixes, 0)
            - expected_n2_dim0)
            .abs()
            <= 1e-12
    );
    assert!(
        (eval_float("brunt_N_dimensionless", &model, &ctx, &prefixes, 0)
            - expected_n2_dim0.sqrt())
        .abs()
            <= 1e-12
    );
    let expected_freq0 = (SECDAY / TWO_PI) * 4.0e-6_f64.sqrt();
    assert!(
        (eval_float("brunt_frequency", &model, &ctx, &prefixes, 0)
            - expected_freq0)
            .abs()
            <= 1e-12
    );
    let expected_log_nu0 = safe_log10((1.0e6 / TWO_PI) * 4.0e-6_f64.sqrt());
    assert!(
        (eval_float("log_brunt_nu", &model, &ctx, &prefixes, 0)
            - expected_log_nu0)
            .abs()
            <= 1e-12
    );

    let cs_f1 = csound_face_at(&model, 1);
    for (col, l_fac) in [
        ("log_lamb_Sl1", 2.0_f64),
        ("log_lamb_Sl2", 6.0_f64),
        ("log_lamb_Sl3", 12.0_f64),
        ("log_lamb_Sl10", 110.0_f64),
    ] {
        let expected =
            safe_log10((1.0e6 / TWO_PI) * l_fac.sqrt() * cs_f1 / model.r[1]);
        assert!(
            (eval_float(col, &model, &ctx, &prefixes, 1) - expected).abs()
                <= 1e-12
        );
    }

    // Zone 1 (negative N^2: dimensionless N^2 and A keep sign; frequency clamps at 0).
    let expected_a1 = -9.0e-6 * (0.5 * R_SUN) / 5.48e4;
    assert!(
        (eval_float("brunt_A", &model, &ctx, &prefixes, 1) - expected_a1).abs()
            <= 1e-12
    );
    assert!(
        (eval_float("brunt_N2_dimensionless", &model, &ctx, &prefixes, 1)
            - (-9.0e-6 / omega_dyn2))
            .abs()
            <= 1e-12
    );
    assert_eq!(
        eval_float("brunt_N_dimensionless", &model, &ctx, &prefixes, 1),
        0.0
    );
    assert_eq!(
        eval_float("brunt_frequency", &model, &ctx, &prefixes, 1),
        0.0
    );
    assert_eq!(
        eval_float("log_brunt_nu", &model, &ctx, &prefixes, 1),
        safe_log10(0.0)
    );

    // Acoustic radius fraction: 1.0 at r_phot = r[0], dr1/cs1 / (dr0/cs0 + dr1/cs1) at zone 1.
    assert!(
        (eval_float("acoustic_r_div_R_phot", &model, &ctx, &prefixes, 0) - 1.0)
            .abs()
            <= 1e-12
    );
    let t0 = (0.5 * R_SUN) / 1.0e6;
    let t1 = (0.5 * R_SUN) / 2.0e6;
    assert!(
        (eval_float("acoustic_r_div_R_phot", &model, &ctx, &prefixes, 1)
            - (t1 / (t0 + t1)))
            .abs()
            <= 1e-12
    );

    let rendered = format_star_profile_text(&model, &specs);
    assert!(rendered.contains("acoustic_r_div_R_phot"));
    assert!(rendered.contains("ergs_eps_grav_plus_eps_mdot"));

    // Gated on calculate_Brunt_N2 = false.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = false;
    }).unwrap();
    for col in [
        "brunt_A",
        "brunt_N2_dimensionless",
        "brunt_N_dimensionless",
        "brunt_frequency",
        "log_brunt_nu",
    ] {
        assert_eq!(eval_float(col, &model, &ctx, &prefixes, 0), 0.0);
    }
}

/// Every canonical scalar column in `star_profile_def` evaluates without
/// unimplemented stubs (#1781, #1782, #1783).
const NOT_PORTED_PROFILE_COLUMNS: &[&str] = &[];

#[test]
fn test_log_j_rot_signed_parity_690_and_all_582_scalars_evaluate() {
    use crate::io::profile_getval_extra::do_get_data_for_profile_columns_with_extras;
    use crate::io::star_profile_def::PROFILE_COLUMNS;

    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let h1 = catalog.get_nuclide_index("h1").expect("h1");
    let he4 = catalog.get_nuclide_index("he4").expect("he4");
    let c12 = catalog.get_nuclide_index("c12").expect("c12");
    let n14 = catalog.get_nuclide_index("n14").expect("n14");
    let o16 = catalog.get_nuclide_index("o16").expect("o16");
    let fe56 = catalog.get_nuclide_index("fe56").expect("fe56");
    let mut model = StarModel::new(
        3,
        vec![h1, he4, c12, n14, o16, fe56],
        crate::StarJobControls::default(),
        crate::StarControls::default(),
    );
    model.mstar = M_SUN;
    model.teff = 5800.0;
    model.dt = 1.0e5;
    model.time_sec = 1.0e9;
    model.mstar_dot = -1.0e14;
    model.m = vec![M_SUN, 0.7 * M_SUN, 0.3 * M_SUN];
    model.m_grav = model.m.clone();
    model.dm = vec![0.3 * M_SUN, 0.4 * M_SUN, 0.3 * M_SUN];
    model.dm_bar = vec![0.3 * M_SUN, 0.35 * M_SUN, 0.35 * M_SUN];
    model.q = vec![1.0, 0.7, 0.3];
    model.dq = vec![0.3, 0.4, 0.3];
    model.r = vec![R_SUN, 0.7 * R_SUN, 0.3 * R_SUN];
    model.rmid = vec![0.85 * R_SUN, 0.5 * R_SUN, 0.15 * R_SUN];
    model.ln_r = model.r.iter().map(|r| spyres_math::log(*r)).collect();
    model.t = vec![6000.0, 1.0e5, 1.0e7];
    model.ln_t = model.t.iter().map(|t| spyres_math::log(*t)).collect();
    model.ln_t_start = model.ln_t.clone();
    model.rho = vec![1.0e-7, 1.0e-3, 10.0];
    model.lnd = model.rho.iter().map(|d| spyres_math::log(*d)).collect();
    model.lnd_start = model.lnd.clone();
    model.pgas = vec![1.0e5, 1.0e9, 1.0e15];
    model.prad = vec![1.0e2, 1.0e6, 1.0e12];
    model.peos = vec![1.001e5, 1.001e9, 1.001e15];
    model.ln_pgas = model.pgas.iter().map(|p| spyres_math::log(*p)).collect();
    model.ln_peos = model.peos.iter().map(|p| spyres_math::log(*p)).collect();
    model.energy = vec![1.0e12, 1.0e13, 1.0e14];
    model.energy_start = model.energy.clone();
    model.ln_e = model.energy.iter().map(|e| spyres_math::log(*e)).collect();
    model.ln_s = vec![20.0; 3];
    model.ln_s_start = model.ln_s.clone();
    model.entropy = vec![1.0, 2.0, 3.0];
    model.cp = vec![1.0e8; 3];
    model.cv = vec![0.8e8; 3];
    model.chi_rho = vec![1.0; 3];
    model.chi_t = vec![1.0; 3];
    model.gamma1 = vec![5.0 / 3.0; 3];
    model.gamma3 = vec![5.0 / 3.0; 3];
    model.grada = vec![0.4; 3];
    model.gradr = vec![0.3, 0.5, 0.8];
    model.gradt = vec![0.3, 0.42, 0.42];
    model.gradl = vec![0.41; 3];
    model.grav = vec![2.7e4, 4.0e4, 6.0e4];
    model.cgrav = vec![STANDARD_CGRAV; 3];
    model.csound = vec![1.0e6, 5.0e6, 2.0e7];
    model.lum = vec![L_SUN; 3];
    model.lum_start = model.lum.clone();
    model.opacity = vec![0.3; 3];
    model.tau = vec![0.67, 1.0e3, 1.0e6];
    model.scale_height = vec![1.0e8; 3];
    model.conv_vel = vec![0.0, 1.0e4, 2.0e4];
    model.mlt_vc = model.conv_vel.clone();
    model.mlt_d = vec![0.0, 1.0e12, 2.0e12];
    model.d_mix = vec![1.0e3, 1.0e12, 2.0e12];
    model.mlt_gamma = vec![1.0; 3];
    model.sig = vec![1.0e5; 3];
    model.eps_nuc = vec![0.0, 10.0, 1.0e3];
    model.eps_nuc_start = model.eps_nuc.clone();
    model.brunt_b = vec![1.0e-5; 3];
    model.brunt_n2 = vec![1.0e-6, 2.0e-6, 3.0e-6];
    model.aux.brunt_n2_composition_term = vec![1.0e-7; 3];
    model.aux.r_start = model.r.clone();
    model.aux.rmid_start = model.rmid.clone();
    model.aux.rho_start = model.rho.clone();
    model.aux.kap_frac = vec![[0.1, 0.7, 0.1, 0.1]; 3];
    model.aux.step_hist.total_internal_energy_end = 1.0e48;
    model.aux.step_hist.total_energy_end = -1.0e48;
    model.aux.step_hist.total_energy_old = -1.0e48;
    model.aux.total_internal_energy_start = Some(1.0e48);
    // Phase-2 integrals from `save_start_values`
    // (`star/private/struct_burn_mix.f90:348-354`): internal and total energy.
    model.aux.total_energy_integrals_start =
        Some([1.0e48, 0.0, 0.0, 0.0, 0.0, -1.0e48]);
    model.xa = vec![
        0.70, 0.28, 0.004, 0.002, 0.008, 0.006, // cell 0
        0.50, 0.48, 0.004, 0.002, 0.008, 0.006, // cell 1
        0.10, 0.88, 0.004, 0.002, 0.008, 0.006, // cell 2
    ];
    model.xa_start = model.xa.clone();
    model.xh_mass = vec![0.70, 0.50, 0.10];
    model.yhe_mass = vec![0.28, 0.48, 0.88];
    model.z_mass = vec![0.02, 0.02, 0.02];
    model.aux.mixing.grada_face = vec![0.4; 3];
    model.aux.mixing.l_conv = vec![0.0, 0.3 * L_SUN, 0.5 * L_SUN];
    model.aux.mixing.dominant_iso_for_thermohaline = vec![c12; 3];

    // `#690`: `log_j_rot` uses signed `if_rot(j_rot, k)` rather than `j_rot.abs()`.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = true;
    }).unwrap();
    model.j_rot = vec![1.0e15, -1.0e15, 0.0];
    let rot_specs =
        parse_star_profile_columns("zone\nlog_j_rot\nlogT_bb\n", None)
            .expect("parse rot columns");
    let ctx = StepReportContext::compute_checked(&model).expect("ctx");
    let pfx =
        ProfilePrefixCache::build(&model, &ctx, &rot_specs).expect("prefixes");
    assert!(
        (eval_float("log_j_rot", &model, &ctx, &pfx, 0) - 15.0).abs()
            <= 1.0e-13
    );
    let floor_log10 = crate::io::report::safe_log10(0.0);
    assert!((floor_log10 + 99.0).abs() <= 1.0e-13);
    assert_eq!(
        eval_float("log_j_rot", &model, &ctx, &pfx, 1).to_bits(),
        floor_log10.to_bits()
    );
    assert_eq!(
        eval_float("log_j_rot", &model, &ctx, &pfx, 2).to_bits(),
        floor_log10.to_bits()
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.rotation_flag = false;
    }).unwrap();
    assert_eq!(
        eval_float("log_j_rot", &model, &ctx, &pfx, 0).to_bits(),
        floor_log10.to_bits()
    );

    // Every canonical scalar column in `star_profile_def` parses, and every
    // one evaluates except those whose upstream quantity SPYRES does not
    // compute yet, which fail with an explicit error (#1616). `mu_start` is
    // copied at the start of a step (`star/private/struct_burn_mix.f90:323`)
    // and `set_grads` fills `grad_density` and `grad_temperature`
    // (`star/private/hydro_vars.f90:550, 1050-1076`).
    // `grav_eff` fails closed when `v_flag = false` and `zero_when_allocate`
    // is false (`star/private/alloc.f90:600,1754`, #2061); enable
    // `zero_when_allocate` only for the 582-column sweep below and restore it.
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.zero_when_allocate = true;
        })
        .unwrap();
    model.mu_start.clone_from(&model.mu);
    crate::rotation::mix_info::set_grad_density_and_temperature(&mut model);
    crate::io::report::do_report_summaries(&mut model)
        .expect("do_report_summaries");
    let mut all_text = String::new();
    let mut failed: Vec<&str> = Vec::new();
    for &(_, name) in PROFILE_COLUMNS {
        all_text.push_str(name);
        all_text.push('\n');
        let spec = parse_star_profile_columns(name, None).expect(name);
        if do_get_data_for_profile_columns_with_extras(
            &model,
            &spec,
            &[],
            &ProfileEvalExtras::default(),
        )
        .is_err()
        {
            failed.push(name);
        }
    }
    assert_eq!(failed, NOT_PORTED_PROFILE_COLUMNS);
    let all_specs =
        parse_star_profile_columns(&all_text, None).expect("parse all 582");
    assert_eq!(all_specs.len(), 582);
    let ported: String = PROFILE_COLUMNS
        .iter()
        .filter(|&&(_, name)| !NOT_PORTED_PROFILE_COLUMNS.contains(&name))
        .map(|&(_, name)| name)
        .collect::<Vec<_>>()
        .join("\n");
    let ported_specs =
        parse_star_profile_columns(&ported, None).expect("parse ported");
    let data = do_get_data_for_profile_columns_with_extras(
        &model,
        &ported_specs,
        &[],
        &ProfileEvalExtras::default(),
    )
    .expect("evaluate ported columns");
    assert_eq!(data.names.len(), 582 - NOT_PORTED_PROFILE_COLUMNS.len());
    assert_eq!(data.n_rows, 3);
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.zero_when_allocate = false;
        })
        .unwrap();

    // Negative `N^2`, zero `N^2` with negative zero, and direct division fields
    // preserve exact `maxsd` / IEEE semantics without synthetic `1e-99` masking.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.calculate_brunt_n2 = true;
    }).unwrap();
    model.brunt_n2[0] = -1.0e-6;
    assert_eq!(
        eval_float("brunt_N", &model, &ctx, &pfx, 0).to_bits(),
        0.0_f64.to_bits()
    );
    model.brunt_n2[0] = -0.0;
    assert_eq!(
        eval_float("brunt_N", &model, &ctx, &pfx, 0).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        eval_float("brunt_nu", &model, &ctx, &pfx, 0).to_bits(),
        0.0_f64.to_bits()
    );
    model.lum[0] = -1.0e10;
    assert_eq!(
        eval_float("signed_log_power", &model, &ctx, &pfx, 0).to_bits(),
        (-10.0_f64).to_bits()
    );
    model.lum[0] = 0.5;
    assert_eq!(
        eval_float("signed_log_power", &model, &ctx, &pfx, 0).to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn test_flux_limit_profile_columns_read_stored_aux_values() {
    let mut model = StarModel::new(
        3,
        vec![1],
        crate::StarJobControls::default(),
        crate::StarControls::default(),
    );
    model.mstar = M_SUN;
    model.dt = 1.0e5;
    model.m = vec![M_SUN, 0.7 * M_SUN, 0.3 * M_SUN];
    model.m_grav = model.m.clone();
    model.dm = vec![0.3 * M_SUN, 0.4 * M_SUN, 0.3 * M_SUN];
    model.dm_bar = model.dm.clone();
    model.q = vec![1.0, 0.7, 0.3];
    model.dq = vec![0.3, 0.4, 0.3];
    model.r = vec![R_SUN, 0.8 * R_SUN, 0.5 * R_SUN];
    model.ln_r = model.r.iter().map(|v| spyres_math::log(*v)).collect();
    model.rmid = vec![0.9 * R_SUN, 0.65 * R_SUN, 0.25 * R_SUN];
    model.rho = vec![1.0, 10.0, 50.0];
    model.lnd = model.rho.iter().map(|v| spyres_math::log(*v)).collect();
    model.t = vec![1.0e5, 1.0e6, 1.0e7];
    model.ln_t = model.t.iter().map(|v| spyres_math::log(*v)).collect();
    model.lum = vec![L_SUN, 0.8 * L_SUN, 0.4 * L_SUN];
    model.peos = vec![1.0e6, 1.0e10, 1.0e14];
    model.opacity = vec![0.3; 3];
    model.tau = vec![0.67, 10.0, 1.0e3];
    model.gradr = vec![0.2; 3];
    model.grada = vec![0.4; 3];
    model.gradl = vec![0.4; 3];
    model.gradt = vec![0.2; 3];
    model.aux.flux_limit_r = vec![0.11, 0.22, 0.33];
    model.aux.flux_limit_lambda = vec![0.44, 0.55, 0.66];

    let specs =
        parse_star_profile_columns("flux_limit_R\nflux_limit_lambda\n", None)
            .expect("parse flux_limit columns");
    let ctx = StepReportContext::compute_checked(&model).expect("ctx");
    let pfx =
        ProfilePrefixCache::build(&model, &ctx, &specs).expect("prefixes");

    assert_eq!(
        eval_float("flux_limit_R", &model, &ctx, &pfx, 1).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        eval_float("flux_limit_lambda", &model, &ctx, &pfx, 1).to_bits(),
        1.0_f64.to_bits()
    );

    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.use_dprad_dm_form_of_t_gradient_eqn = true;
    }).unwrap();
    assert_eq!(
        eval_float("flux_limit_R", &model, &ctx, &pfx, 0).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        eval_float("flux_limit_lambda", &model, &ctx, &pfx, 0).to_bits(),
        1.0_f64.to_bits()
    );
    assert_eq!(
        eval_float("flux_limit_R", &model, &ctx, &pfx, 1).to_bits(),
        0.22_f64.to_bits()
    );
    assert_eq!(
        eval_float("flux_limit_lambda", &model, &ctx, &pfx, 2).to_bits(),
        0.66_f64.to_bits()
    );
}

fn s3_profile_eval_test_model() -> StarModel {
    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let h1 = catalog.get_nuclide_index("h1").expect("h1");
    let he4 = catalog.get_nuclide_index("he4").expect("he4");
    let mut model = StarModel::new(
        2,
        vec![h1, he4],
        crate::StarJobControls::default(),
        crate::StarControls::default(),
    );
    model.mstar = M_SUN;
    model.dt = 1.0e5;
    model.m = vec![M_SUN, 0.5 * M_SUN];
    model.m_grav = model.m.clone();
    model.dm = vec![0.5 * M_SUN, 0.5 * M_SUN];
    model.dm_bar = model.dm.clone();
    model.q = vec![1.0, 0.5];
    model.dq = vec![0.5, 0.5];
    model.r = vec![R_SUN, 0.5 * R_SUN];
    model.ln_r = model.r.iter().map(|v| spyres_math::log(*v)).collect();
    model.rmid = vec![0.75 * R_SUN, 0.25 * R_SUN];
    model.rho = vec![1.0, 10.0];
    model.lnd = model.rho.iter().map(|v| spyres_math::log(*v)).collect();
    model.t = vec![1.0e5, 1.0e6];
    model.ln_t = model.t.iter().map(|v| spyres_math::log(*v)).collect();
    model.lum = vec![L_SUN, 0.5 * L_SUN];
    model.peos = vec![1.0e6, 1.0e10];
    model.opacity = vec![0.3; 2];
    model.tau = vec![0.67, 10.0];
    model.gradr = vec![0.2; 2];
    model.grada = vec![0.4; 2];
    model.gradl = vec![0.4; 2];
    model.gradt = vec![0.2; 2];
    model
}

fn s3_eval_ctx_and_prefix(
    model: &StarModel,
) -> (StepReportContext, ProfilePrefixCache) {
    let specs =
        parse_star_profile_columns("psi_roche\nmax_abs_xa_corr\n", None)
            .expect("parse specs");
    let ctx = StepReportContext::compute_checked(model).expect("ctx");
    let pfx = ProfilePrefixCache::build(model, &ctx, &specs).expect("pfx");
    (ctx, pfx)
}

#[test]
fn test_psi_roche_without_tidal_deformation_returns_minus_99() {
    let model = s3_profile_eval_test_model();
    let (ctx, pfx) = s3_eval_ctx_and_prefix(&model);
    assert_eq!(eval_float("psi_roche", &model, &ctx, &pfx, 0), -99.0);
}

#[test]
fn test_psi_roche_with_tidal_deformation_errors_citing_1583() {
    struct DummyTidal;
    impl crate::state::aux_hooks::TidalDeformationHook for DummyTidal {
        fn eval_shell(
            &self,
            _k: usize,
            _r_cm: f64,
            _omega: f64,
        ) -> crate::state::aux_hooks::TidalShellDeformation {
            crate::state::aux_hooks::TidalShellDeformation::default()
        }
    }

    let mut model = s3_profile_eval_test_model();
    model.aux.tidal_deformation = Some(
        crate::state::aux_hooks::TidalDeformationHandle(std::sync::Arc::new(
            DummyTidal,
        )),
    );
    let (ctx, pfx) = s3_eval_ctx_and_prefix(&model);
    let psi_err = eval_profile_scalar("psi_roche", &model, &ctx, &pfx, 0)
        .expect_err("psi_roche with tidal_deformation must error");
    assert!(
        psi_err.to_string().contains("1583"),
        "expected #1583 reference, got {psi_err}"
    );
}

#[test]
fn test_max_abs_xa_corr_returns_stored_aux_values() {
    let mut model = s3_profile_eval_test_model();
    model.aux.max_abs_xa_corr = vec![0.125, 0.375];
    let (ctx, pfx) = s3_eval_ctx_and_prefix(&model);
    assert_eq!(
        eval_float("max_abs_xa_corr", &model, &ctx, &pfx, 0).to_bits(),
        0.125_f64.to_bits()
    );
    assert_eq!(
        eval_float("max_abs_xa_corr", &model, &ctx, &pfx, 1).to_bits(),
        0.375_f64.to_bits()
    );
}

#[test]
fn test_max_abs_xa_corr_errors_when_aux_array_unset() {
    let mut model = s3_profile_eval_test_model();
    model.aux.max_abs_xa_corr.clear();
    let (ctx, pfx) = s3_eval_ctx_and_prefix(&model);
    assert!(eval_profile_scalar("max_abs_xa_corr", &model, &ctx, &pfx, 0).is_err());
}

#[test]
fn test_extra_diffusion_factor_returns_zero_when_diffusion_disabled() {
    use crate::io::profile::columns::NuclideProfileProp;
    use crate::io::profile_getval_extra::eval_nuclide_prop;

    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let h1 = catalog.get_nuclide_index("h1").expect("h1");
    let model = s3_profile_eval_test_model();
    assert_eq!(
        eval_nuclide_prop(
            &model,
            NuclideProfileProp::ExtraDiffusionFactor,
            h1,
            Some(0),
            0,
        )
        .expect("diffusion off -> 0"),
        0.0
    );
}

#[test]
fn test_extra_diffusion_factor_returns_zero_when_isotope_absent() {
    use crate::io::profile::columns::NuclideProfileProp;
    use crate::io::profile_getval_extra::eval_nuclide_prop;

    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let he4 = catalog.get_nuclide_index("he4").expect("he4");
    let mut model = s3_profile_eval_test_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_element_diffusion = true;
    }).unwrap();
    assert_eq!(
        eval_nuclide_prop(
            &model,
            NuclideProfileProp::ExtraDiffusionFactor,
            he4,
            None,
            0,
        )
        .expect("absent isotope -> 0"),
        0.0
    );
}

#[test]
fn test_extra_diffusion_factor_returns_stored_aux_value_when_diffusion_enabled() {
    use crate::io::profile::columns::NuclideProfileProp;
    use crate::io::profile_getval_extra::eval_nuclide_prop;

    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let he4 = catalog.get_nuclide_index("he4").expect("he4");
    let mut model = s3_profile_eval_test_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_element_diffusion = true;
    }).unwrap();
    model.aux.extra_diffusion_factor = vec![1.25, 2.5, 3.75, 4.5];
    assert_eq!(
        eval_nuclide_prop(
            &model,
            NuclideProfileProp::ExtraDiffusionFactor,
            he4,
            Some(1),
            1,
        )
        .expect("stored cell 1 species 1")
        .to_bits(),
        4.5_f64.to_bits()
    );
}

#[test]
fn test_extra_diffusion_factor_errors_when_aux_array_unset() {
    use crate::io::profile::columns::NuclideProfileProp;
    use crate::io::profile_getval_extra::eval_nuclide_prop;

    let catalog = spyres_chem::NuclideCatalog::builtin_ref();
    let h1 = catalog.get_nuclide_index("h1").expect("h1");
    let mut model = s3_profile_eval_test_model();
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.do_element_diffusion = true;
    }).unwrap();
    model.aux.extra_diffusion_factor.clear();
    assert!(eval_nuclide_prop(
        &model,
        NuclideProfileProp::ExtraDiffusionFactor,
        h1,
        Some(0),
        0,
    )
    .is_err());
}

#[test]
fn test_grav_eff_zero_when_allocate_with_fp_rot_below_one_returns_nan() {
    let mut model = s3_profile_eval_test_model();
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.v_flag = false;
            ctl_mut.mix_wind.zero_when_allocate = true;
            ctl_mut.rotation_flag = true;
        })
        .unwrap();
    model.dt = 10.0;
    model.aux.fp_rot = vec![0.9; model.nz];
    let (ctx, pfx) = s3_eval_ctx_and_prefix(&model);
    let val = eval_float("grav_eff", &model, &ctx, &pfx, 0);
    assert!(
        val.is_nan(),
        "expected NaN for truncated fp_rot < 1, got {val}"
    );
}

#[test]
fn test_grav_eff_zero_when_allocate_with_fp_rot_one_returns_pos_zero() {
    let mut model = s3_profile_eval_test_model();
    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.v_flag = false;
            ctl_mut.mix_wind.zero_when_allocate = true;
            ctl_mut.rotation_flag = true;
        })
        .unwrap();
    model.dt = 10.0;
    model.aux.fp_rot = vec![1.0; model.nz];
    let (ctx, pfx) = s3_eval_ctx_and_prefix(&model);
    let val = eval_float("grav_eff", &model, &ctx, &pfx, 0);
    assert_eq!(
        val.to_bits(),
        0.0_f64.to_bits(),
        "expected +0.0, got {val}"
    );
}
