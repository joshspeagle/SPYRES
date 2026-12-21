// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and transcription tests for `io::history` scalars, `f_max_mesa`/`f_min_mesa`
//! edge cases, and newly added `HISTORY_COLUMNS` entries.

use spyres_chem::NuclideCatalog;
use spyres_const::{
    CLIGHT, FOUR_PI, L_SUN, M_SUN, R_SUN, SECYER, STANDARD_CGRAV,
};
use spyres_eos::I_LN_PGAS;
use spyres_turb::MixingType;

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::evolve::core_masses::{
    eval_core_infall_and_rebound_cms, get_ejecta_mass, get_remnant_mass,
};
use crate::io::history::eval::eval_photosphere_xz;
use crate::io::history::integrals::{apsidal_constant, get_int_k_r_dr};
use crate::io::history::{
    evaluate_star_history_row, evaluate_star_history_row_with_ctx,
    parse_star_history_columns, HistoryColumnSpec, MesaCellValue,
};
use crate::io::report::{
    eval_astero_report_scalars, eval_ledd_erg_s, eval_shock_info,
    eval_upstream_omega_crit, get_lrad_div_ledd, safe_log10, StepReportContext,
};
use crate::state::model::StarModel;

fn sample_star_model() -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let h1 = cat.get_nuclide_index("h1").expect("h1");
    let he4 = cat.get_nuclide_index("he4").expect("he4");
    let c12 = cat.get_nuclide_index("c12").expect("c12");
    let o16 = cat.get_nuclide_index("o16").expect("o16");
    let si28 = cat.get_nuclide_index("si28").expect("si28");
    let fe56 = cat.get_nuclide_index("fe56").expect("fe56");
    let species = vec![h1, he4, c12, o16, si28, fe56];
    let nz = 5;
    let mut m = StarModel::new(
        nz,
        species,
        StarJobControls::default(),
        StarControls::default(),
    );
    m.mstar = 2.0 * M_SUN;
    m.mstar_old = 1.98 * M_SUN;
    m.xmstar = 2.0 * M_SUN;
    m.mstar_dot = -1.0e-6 * (M_SUN / SECYER);
    m.dt = 1.0e4;
    m.teff = 6000.0;
    m.tau_base = 2.0 / 3.0;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 0.5;
        ctl_mut.v_flag = true;
        ctl_mut.rotation_flag = true;
        ctl_mut.calculate_brunt_n2 = true;
    }).unwrap();
    m.k_below_just_added = 2;
    m.total_num_solver_iterations = 45;
    m.total_num_solver_calls = 9;
    m.run_counters.total_num_solver_calls_converged = 7;
    m.run_counters.total_num_solver_relax_iterations = 6;
    m.run_counters.total_num_solver_relax_calls_made = 3;
    m.run_counters.total_num_solver_relax_calls_converged = 2;
    m.aux.num_hydro_merges = 3;
    m.aux.num_hydro_splits = 4;
    m.aux.mesh_adjust_ie_conservation = 1.0e-12;
    m.aux.mesh_adjust_pe_conservation = 2.0e-12;
    m.aux.mesh_adjust_ke_conservation = 3.0e-12;
    m.aux.step_hist.total_internal_energy_end = 4.0e48;
    m.aux.step_hist.total_radial_kinetic_energy_end = 1.0e48;
    m.aux.step_hist.total_gravitational_energy_end = -8.0e48;
    m.aux.step_hist.total_energy_end = -3.0e48;

    let q = [1.0, 0.8, 0.5, 0.25, 0.08];
    let dq = [0.2, 0.3, 0.25, 0.17, 0.08];
    let r = [
        2.0 * R_SUN,
        1.4 * R_SUN,
        0.9 * R_SUN,
        0.4 * R_SUN,
        0.15 * R_SUN,
    ];
    let t = [6.0e3, 8.0e4, 2.0e6, 2.0e7, 8.0e7];
    let rho = [1.0e-7, 1.0e-4, 1.0e-2, 1.0, 50.0];
    let cs = [1.0e6, 3.0e6, 1.0e7, 3.0e7, 6.0e7];
    for k in 0..nz {
        m.q[k] = q[k];
        m.dq[k] = dq[k];
        m.m[k] = q[k] * m.mstar;
        m.m_grav[k] = m.m[k];
        m.dm[k] = dq[k] * m.mstar;
        m.dm_bar[k] = m.dm[k];
        m.r[k] = r[k];
        m.rmid[k] = 0.85 * r[k];
        m.ln_r[k] = spyres_math::log(r[k]);
        m.ln_r_start[k] = m.ln_r[k] - 0.01;
        m.t[k] = t[k];
        m.ln_t[k] = spyres_math::log(t[k]);
        m.rho[k] = rho[k];
        m.lnd[k] = spyres_math::log(rho[k]);
        m.csound[k] = cs[k];
        m.grav[k] = STANDARD_CGRAV * m.m[k] / (r[k] * r[k]);
        m.cgrav[k] = STANDARD_CGRAV;
        m.pgas[k] = 1.0e8 * ((k + 1) as f64);
        m.prad[k] = 1.0e5 * ((k + 1) as f64);
        m.peos[k] = m.pgas[k] + m.prad[k];
        m.ln_pgas[k] = spyres_math::log(m.pgas[k]);
        m.ln_peos[k] = spyres_math::log(m.peos[k]);
        m.ln_s[k] = 20.0;
        m.entropy[k] = 2.0 + (k as f64);
        m.cp[k] = 1.0e8;
        m.gamma1[k] = 5.0 / 3.0;
        m.lum[k] = L_SUN;
        m.opacity[k] = 0.4;
        m.tau[k] = [0.2, 5.0, 50.0, 500.0, 5000.0][k];
        m.scale_height[k] = 1.0e9 + (k as f64) * 1.0e8;
        m.eta[k] = 0.1 * (k as f64);
        m.eps_nuc[k] = if k == 4 { 100.0 } else { 0.0 };
        m.v[k] = [2.0e6, 4.0e6, 5.0e6, -1.0e6, 5.0e5][k];
        m.v_start[k] = m.v[k];
        m.omega[k] = 1.0e-5 * ((k + 1) as f64);
        m.aux.w_div_wc[k] = 0.2;
        m.brunt_n2[k] = if k >= 2 { 1.0e-5 } else { -1.0e-6 };
        m.aux.brunt_n2_composition_term[k] = 1.0e-7;
        m.eos_d_dlnt[k][I_LN_PGAS] = 1.0;
    }
    m.mixing_type = vec![
        MixingType::NoMixing,
        MixingType::ConvectiveMixing,
        MixingType::ConvectiveMixing,
        MixingType::NoMixing,
        MixingType::NoMixing,
    ];
    // Envelope (0): H-rich, middle (1..3): He-rich, center (3..4): Fe-rich.
    let xa_rows = [
        [0.70, 0.28, 0.01, 0.01, 0.0, 0.0],
        [0.01, 0.97, 0.01, 0.01, 0.0, 0.0],
        [0.0, 0.90, 0.05, 0.05, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.10, 0.05, 0.85],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.00],
    ];
    for (k, row) in xa_rows.iter().enumerate() {
        m.xa[k * 6..(k + 1) * 6].copy_from_slice(row);
        m.xh_mass[k] = row[0];
        m.yhe_mass[k] = row[1];
        m.z_mass[k] = 1.0 - row[0] - row[1];
    }
    m
}

fn eval_map(model: &StarModel, names: &[&str]) -> Vec<(String, MesaCellValue)> {
    let text = names.join("\n") + "\n";
    let specs = parse_star_history_columns(&text, None, model).expect("parse");
    evaluate_star_history_row(model, &specs).expect("evaluate")
}

fn as_f64(cell: &MesaCellValue) -> f64 {
    match *cell {
        MesaCellValue::Float(v) => v,
        MesaCellValue::Int(i) => i as f64,
    }
}

#[test]
fn test_newly_added_scalar_history_columns_match_oracles() {
    let mut model = sample_star_model();
    // `do_report` stores the core values the history columns read
    // (`star/private/report.f90:350, 376-436`).
    crate::state::core_boundaries::store_report_core_info(&mut model);
    let cols = [
        "dlnR_dlnM",
        "total_num_solver_calls_made",
        "total_num_solver_calls_converged",
        "total_num_solver_calls_failed",
        "total_num_solver_relax_iterations",
        "total_num_solver_relax_calls_made",
        "total_num_solver_relax_calls_converged",
        "total_num_solver_relax_calls_failed",
        "avg_num_solver_iters",
        "num_hydro_merges",
        "num_hydro_splits",
        "one_div_yphot",
        "log_one_div_yphot",
        "log_mesh_adjust_IE_conservation",
        "log_mesh_adjust_PE_conservation",
        "log_mesh_adjust_KE_conservation",
        "total_IE_div_IE_plus_KE",
        "tot_IE_div_IE_plus_KE",
        "remnant_M",
        "ejecta_M",
        "max_L_rad_div_Ledd_div_phi_Joss",
        "kh_mdot_limit",
        "non_fe_core_rebound",
        "he_core_omega",
        "he_core_omega_div_omega_crit",
        "co_core_omega",
        "co_core_omega_div_omega_crit",
        "one_core_omega",
        "one_core_omega_div_omega_crit",
        "fe_core_omega",
        "fe_core_omega_div_omega_crit",
        "neutron_rich_core_omega",
        "neutron_rich_core_omega_div_omega_crit",
        "diffusion_time_H_He_bdy",
        "temperature_H_He_bdy",
        "shock_v_div_cs",
        "shock_mass_gm",
        "shock_radius_cm",
        "min_dr_div_cs_k",
        "min_dr_div_cs_yr",
        "log_min_dr_div_cs_yr",
        "nu_max_3_4th_div_delta_nu",
        "gs_per_delta_nu",
        "ng_for_nu_max",
        "int_k_r_dr_nu_max_Sl1",
        "int_k_r_dr_2pt0_nu_max_Sl1",
        "int_k_r_dr_0pt5_nu_max_Sl1",
        "int_k_r_dr_nu_max_Sl2",
        "int_k_r_dr_2pt0_nu_max_Sl2",
        "int_k_r_dr_0pt5_nu_max_Sl2",
        "int_k_r_dr_nu_max_Sl3",
        "int_k_r_dr_2pt0_nu_max_Sl3",
        "int_k_r_dr_0pt5_nu_max_Sl3",
        "k_below_just_added",
        "q_below_just_added",
        "apsidal_constant_k2",
    ];
    let row = eval_map(&model, &cols);
    let by_name = |key: &str| -> MesaCellValue {
        row.iter()
            .find(|(n, _)| n == key)
            .unwrap_or_else(|| panic!("missing column {key}"))
            .1
    };

    let ctx = StepReportContext::compute_checked(&model).expect("ctx");
    let dlnm = (model.mstar - model.mstar_old)
        / (0.5 * (model.mstar + model.mstar_old));
    assert_eq!(
        as_f64(&by_name("dlnR_dlnM")).to_bits(),
        ((model.ln_r[0] - model.ln_r_start[0]) / dlnm).to_bits()
    );
    assert_eq!(
        by_name("total_num_solver_calls_made"),
        MesaCellValue::Int(9)
    );
    // `star/private/history.f90:1526-1545`.
    for (name, val) in [
        ("total_num_solver_calls_converged", 7),
        ("total_num_solver_calls_failed", 2),
        ("total_num_solver_relax_iterations", 6),
        ("total_num_solver_relax_calls_made", 3),
        ("total_num_solver_relax_calls_converged", 2),
        ("total_num_solver_relax_calls_failed", 1),
    ] {
        assert_eq!(by_name(name), MesaCellValue::Int(val), "{name}");
    }
    assert_eq!(
        as_f64(&by_name("avg_num_solver_iters")).to_bits(),
        5.0_f64.to_bits()
    );
    assert_eq!(by_name("num_hydro_merges"), MesaCellValue::Int(3));
    assert_eq!(by_name("num_hydro_splits"), MesaCellValue::Int(4));
    assert_eq!(by_name("k_below_just_added"), MesaCellValue::Int(2));
    assert_eq!(
        as_f64(&by_name("q_below_just_added")).to_bits(),
        model.q[1].to_bits()
    );

    let yphot = ctx.phot.column_density.expect("tau_factor < 1");
    assert_eq!(
        as_f64(&by_name("one_div_yphot")).to_bits(),
        (1.0 / yphot).to_bits()
    );
    assert_eq!(
        as_f64(&by_name("log_one_div_yphot")).to_bits(),
        safe_log10(1.0 / yphot).to_bits()
    );
    let exp_ie_frac = 4.0e48_f64 / (4.0e48_f64 + 1.0e48_f64);
    assert_eq!(
        as_f64(&by_name("total_IE_div_IE_plus_KE")).to_bits(),
        exp_ie_frac.to_bits()
    );
    assert_eq!(
        as_f64(&by_name("tot_IE_div_IE_plus_KE")).to_bits(),
        exp_ie_frac.to_bits()
    );
    assert_eq!(
        as_f64(&by_name("remnant_M")).to_bits(),
        (get_remnant_mass(&model) / M_SUN).to_bits()
    );
    assert_eq!(
        as_f64(&by_name("ejecta_M")).to_bits(),
        (get_ejecta_mass(&model) / M_SUN).to_bits()
    );
    assert_eq!(
        as_f64(&by_name("apsidal_constant_k2")).to_bits(),
        apsidal_constant(&model, 2).expect("k2").to_bits()
    );

    let (_, _, rebound) = eval_core_infall_and_rebound_cms(&model, &ctx.cores);
    assert_eq!(
        as_f64(&by_name("non_fe_core_rebound")).to_bits(),
        (rebound * 1.0e-5).to_bits()
    );
    assert_eq!(
        as_f64(&by_name("he_core_omega")).to_bits(),
        ctx.cores.he_bdy.omega.to_bits()
    );
    assert_eq!(
        as_f64(&by_name("fe_core_omega_div_omega_crit")).to_bits(),
        ctx.cores.fe_bdy.omega_div_omega_crit.to_bits()
    );

    let k_he = ctx.cores.he_core_k.expect("he core");
    let exp_diff_t = (model.tau[k_he]
        - model.controls.tau_factor * model.tau_base)
        * model.r[k_he]
        / CLIGHT;
    assert_eq!(
        as_f64(&by_name("diffusion_time_H_He_bdy")).to_bits(),
        exp_diff_t.to_bits()
    );
    assert_eq!(
        as_f64(&by_name("temperature_H_He_bdy")).to_bits(),
        model.t[k_he].to_bits()
    );

    let shock = eval_shock_info(&model);
    if shock.csound_cms > 0.0 {
        assert_eq!(
            as_f64(&by_name("shock_v_div_cs")).to_bits(),
            (shock.velocity_cms / shock.csound_cms).to_bits()
        );
    }

    let (ac_r, _, nmax, _dpg) = eval_astero_report_scalars(&model, &ctx.phot);
    assert_eq!(
        as_f64(&by_name("nu_max_3_4th_div_delta_nu")).to_bits(),
        (spyres_math::pow(nmax, 0.75) / (1.0e6 / (2.0 * ac_r))).to_bits()
    );
    assert_eq!(
        as_f64(&by_name("int_k_r_dr_2pt0_nu_max_Sl1")).to_bits(),
        get_int_k_r_dr(&model, 1, nmax, 2.0).expect("kr").to_bits()
    );

    let mut expected_joss = 0.0_f64;
    for k in 0..model.nz {
        let tmp = get_lrad_div_ledd(&model, k).expect("in-range face");
        let phi = 1.0
            / (1.0
                + (model.pgas[k] / (4.0 * model.prad[k]))
                    * model.eos_d_dlnt[k][I_LN_PGAS]);
        if tmp / phi > expected_joss {
            expected_joss = tmp / phi;
        }
    }
    assert_eq!(
        as_f64(&by_name("max_L_rad_div_Ledd_div_phi_Joss")).to_bits(),
        expected_joss.to_bits()
    );

    // `#467` guard applies to `one_div_yphot` and `log_one_div_yphot`.
    model.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.tau_factor = 1.0;
    }).unwrap();
    for col in ["one_div_yphot", "log_one_div_yphot"] {
        let err = evaluate_star_history_row_with_ctx(
            &model,
            &[HistoryColumnSpec::Scalar(col)],
            &StepReportContext::compute_checked(&model).expect("ctx tau=1"),
        )
        .expect_err("must reject yphot when tau_factor >= 1");
        assert!(matches!(err, StarError::InvalidInput(_)));
    }
}

#[test]
fn test_all_cz_and_cz_top_history_columns_radiative_and_convective() {
    let mut model = sample_star_model();
    let cz_cols = [
        "cz_log_xmass",
        "cz_xm",
        "cz_logT",
        "cz_logRho",
        "cz_logP",
        "cz_log_column_depth",
        "cz_log_radial_depth",
        "cz_luminosity",
        "cz_log_tau",
        "cz_opacity",
        "cz_log_eps_nuc",
        "cz_t_heat",
        "cz_eta",
        "cz_csound",
        "cz_grav",
        "cz_omega",
        "cz_omega_div_omega_crit",
        "cz_top_log_xmass",
        "cz_top_log_xmsun",
        "cz_top_xm",
        "cz_top_logT",
        "cz_top_logRho",
        "cz_top_logP",
        "cz_top_log_column_depth",
        "cz_top_log_radial_depth",
        "cz_top_luminosity",
        "cz_top_log_tau",
        "cz_top_opacity",
        "cz_top_log_eps_nuc",
        "cz_top_t_heat",
        "cz_top_eta",
        "cz_top_csound",
        "cz_top_grav",
        "cz_top_zone_logdq",
        "cz_top_omega",
        "cz_top_omega_div_omega_crit",
    ];
    let row = eval_map(&model, &cz_cols);
    let get =
        |key: &str| as_f64(&row.iter().find(|(n, _)| n == key).unwrap().1);

    // Largest convective region spans zones 1..=2 (`top = 1`, `bot = 2`).
    let sum_top_dq = model.dq[0];
    let sum_bot_dq = model.dq[0] + model.dq[1];
    assert_eq!(
        get("cz_top_log_xmass").to_bits(),
        safe_log10(model.xmstar * sum_top_dq).to_bits()
    );
    assert_eq!(
        get("cz_top_log_xmsun").to_bits(),
        safe_log10(model.xmstar * sum_top_dq / M_SUN).to_bits()
    );
    assert_eq!(
        get("cz_log_xmass").to_bits(),
        safe_log10(model.xmstar * sum_bot_dq).to_bits()
    );
    assert_eq!(
        get("cz_xm").to_bits(),
        (model.xmstar * sum_bot_dq / M_SUN).to_bits()
    );
    assert_eq!(
        get("cz_log_column_depth").to_bits(),
        safe_log10(
            model.xmstar * sum_bot_dq / (FOUR_PI * model.r[2] * model.r[2])
        )
        .to_bits()
    );
    assert_eq!(get("cz_t_heat").to_bits(), 1.0e99_f64.to_bits());
    assert_eq!(
        get("cz_top_zone_logdq").to_bits(),
        safe_log10(model.dq[1]).to_bits()
    );
    assert_eq!(
        get("cz_top_omega_div_omega_crit").to_bits(),
        (model.omega[1] / eval_upstream_omega_crit(&model, 1)).to_bits()
    );

    // Radiative case: `log_xmass`/`log_xmsun` return `-99.0`, all others `0.0`.
    model.mixing_type.fill(MixingType::NoMixing);
    let row_rad = eval_map(&model, &cz_cols);
    for (name, cell) in &row_rad {
        let exp: f64 = if name == "cz_log_xmass"
            || name == "cz_top_log_xmass"
            || name == "cz_top_log_xmsun"
        {
            -99.0
        } else {
            0.0
        };
        assert_eq!(as_f64(cell).to_bits(), exp.to_bits(), "{name}");
    }
}

#[test]
fn test_photosphere_xz_and_h_rich_preserve_maxsd_minsd_nan_precedence() {
    let mut model = sample_star_model();
    let ctx = StepReportContext::compute_checked(&model).expect("ctx");

    // NaN in `x` triggers `maxsd(x, 0)` -> `0`, then `minsd(0, 1)` -> `0`.
    let spec_pos = model.species;
    for k in 0..model.nz {
        model.xa[k * spec_pos] = f64::NAN;
    }
    let (px, pz) = eval_photosphere_xz(&model, &ctx).expect("xz");
    assert_eq!(px.to_bits(), 0.0_f64.to_bits());
    assert_eq!(pz.to_bits(), (1.0 - (0.0 + model.xa[1])).to_bits());

    // `-0.0` in `x` triggers `f_max_mesa(-0.0, 0.0)` -> `+0.0`.
    for k in 0..model.nz {
        model.xa[k * spec_pos] = -0.0;
    }
    let (px_neg0, _) = eval_photosphere_xz(&model, &ctx).expect("xz neg0");
    assert_eq!(px_neg0.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn history_log_l_div_ledd_negative_ledd_returns_safe_log10_floor() {
    let mut model = sample_star_model();
    model.opacity.fill(-0.4);
    let ledd = eval_ledd_erg_s(&model);
    assert!(ledd < 0.0, "expected negative Ledd, got {ledd}");
    let row = eval_map(&model, &["log_L_div_Ledd"]);
    let log_l_div_ledd = as_f64(&row[0].1);
    let expected = safe_log10(model.surface_l_lsun() * L_SUN / ledd);
    assert_eq!(log_l_div_ledd.to_bits(), 0xc058_bfff_ffff_ffff);
    assert_eq!(log_l_div_ledd.to_bits(), expected.to_bits());
}

#[test]
fn history_log_ledd_negative_ledd_returns_zero() {
    let mut model = sample_star_model();
    model.opacity.fill(-0.4);
    let ledd = eval_ledd_erg_s(&model);
    assert!(ledd < 0.0, "expected negative Ledd, got {ledd}");
    let row = eval_map(&model, &["log_Ledd"]);
    assert_eq!(as_f64(&row[0].1).to_bits(), 0.0_f64.to_bits());
}

#[test]
fn history_ledd_columns_with_nan_ledd_follow_upstream_nan_semantics() {
    let mut model = sample_star_model();
    model.m_grav[0] = f64::from_bits(0x7FF8_0000_0000_0000);
    let ledd = eval_ledd_erg_s(&model);
    assert_eq!(
        ledd.to_bits(),
        0x7FF8_0000_0000_0000,
        "expected NaN Ledd bits, got {ledd}"
    );
    let row = eval_map(&model, &["log_Ledd", "log_L_div_Ledd", "lum_div_Ledd"]);
    assert_eq!(as_f64(&row[0].1).to_bits(), (-99.0_f64).to_bits());
    assert_eq!(as_f64(&row[1].1).to_bits(), (-99.0_f64).to_bits());
    assert_eq!(as_f64(&row[2].1).to_bits(), 0x7FF8_0000_0000_0000);
}

#[test]
fn history_lum_div_ledd_negative_ledd_returns_negative_ratio() {
    let mut model = sample_star_model();
    model.opacity.fill(-0.4);
    let ledd = eval_ledd_erg_s(&model);
    assert!(ledd < 0.0, "expected negative Ledd, got {ledd}");
    let row = eval_map(&model, &["lum_div_Ledd"]);
    let ratio = as_f64(&row[0].1);
    let expected = model.surface_l_lsun() * L_SUN / ledd;
    assert!(ratio < 0.0, "expected negative ratio, got {ratio}");
    assert_eq!(ratio.to_bits(), expected.to_bits());
}

#[test]
fn history_ledd_ratios_return_zero_when_ledd_is_zero() {
    let mut model = sample_star_model();
    model.cgrav[0] = 0.0;
    assert_eq!(eval_ledd_erg_s(&model).to_bits(), 0.0_f64.to_bits());
    let row = eval_map(&model, &["log_L_div_Ledd", "lum_div_Ledd", "log_Ledd"]);
    for (name, cell) in &row {
        assert_eq!(as_f64(cell).to_bits(), 0.0_f64.to_bits(), "{name}");
    }
}
