// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone zero-MESA_DIR upstream-derived checks for Wave 11 (`#162`/`#170`/`#171`)
//! fixes across pulsation exporters (`pulse`, `pulse_utils`, `pulse_exporters`)
//! and coupled `RSP2` (`rsp2_ad`, `rsp2_eqns`, `rsp2_remesh`).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::similar_names)]

use spyres_const::{CGAS, CLIGHT, CRAD, PI4, R_SUN, SQRT_2_DIV_3};
use spyres_star::controls::error_layout::AtmOption;
use spyres_star::hydro::energy::set_energy_eqn_scal;
use spyres_star::init::zams::load_zams_model;
use spyres_star::pulse::cafein::{export_cafein, get_cafein_data};
use spyres_star::pulse::exporters::fortran_e_no_1p;
use spyres_star::pulse::fgong::PulseDataInput;
use spyres_star::pulse::gr1d::{
    export_gr1d_strict, get_gr1d_data_strict, write_gr1d_data_strict,
};
use spyres_star::pulse::gsm::{encode_gsm_hdf5, try_export_gsm_data};
use spyres_star::pulse::gyre_data::{get_gyre_data, GyreDataInput};
use spyres_star::pulse::osc::get_osc_data;
use spyres_star::pulse::pulse::{
    get_pulse_data, write_pulse_data, PulseDataset, PulseSerialized,
};
use spyres_star::pulse::saio::{export_saio_strict, get_saio_data_strict};
use spyres_star::rsp::rsp2::{rsp2_flux_limiter, X_ALFAS};
use spyres_star::rsp::rsp2_ad::{
    eval_rsp2_hp_face_ad, eval_rsp2_ptrb_cell_ad, update_rsp2_vars_ad,
};
use spyres_star::rsp::rsp2_eqns::{
    eval_rsp2_hp_face_zone, eval_rsp2_profile_equations,
};
use spyres_star::rsp::rsp2_remesh::remesh_for_rsp2;
use spyres_star::{
    eval_center_rho, eval_face, eval_henyey_equations, eval_photosphere_info,
    export_gyre, export_pulse_data_text,
    record_start_of_step_energy_integrals, set_hydro_vars, StarControls,
    StarJobControls, StarModel, VarLayout,
};

fn hydrated_solar_zams() -> StarModel {
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            calculate_brunt_n2: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    set_hydro_vars(&mut model, false, false).expect("hydro_vars");
    spyres_star::io::report::set_phot_info(&mut model);
    model
}

fn remeshed_rsp2_zams(customize: impl FnOnce(&mut StarControls)) -> StarModel {
    let mut controls = StarControls {
        v_flag: true,
        rsp2_flag: true,
        mixing_length_alpha: 1.5,
        zbase: 0.02,
        ..StarControls::default()
    };
    // `Hp_face_for_rsp2_eqn` stops with `alt_scale_height_flag`
    // (`star/private/hydro_rsp2.f90:268-269`).
    controls.mix_wind.alt_scale_height_flag = false;
    controls.rsp2.nz = 80;
    controls.rsp2.nz_outer = 24;
    controls.rsp2.t_anchor = 2.5e4;
    controls.rsp2.alfap = 1.0;
    controls.rsp2.alfad = 1.0;
    controls.rsp2.alfam = 0.25;
    controls.rsp2.alfat = 0.01;
    controls.rsp2.alfar = 1.0;
    controls.rsp2.num_outermost_cells_forced_nonturbulent = 2;
    controls.rsp2.nz_div_ibotom = 6.0;
    customize(&mut controls);

    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    spyres_star::rsp::rsp2_remesh::seed_rsp2_w_from_mlt_vc_if_needed(
        &mut model,
    )
    .expect("seed w");
    remesh_for_rsp2(&mut model).expect("remesh_for_rsp2");
    // `set_vars` after `remesh_for_RSP2` (`star/private/set_flags.f90:418`):
    // `reset_starting_vectors` and then the `set_basic_vars` latch, which
    // gives `rho_start` the current `rho` (`star/private/hydro_vars.f90:80,
    // 719-723`).
    spyres_star::hydro::vars::set_vars(&mut model)
        .expect("set_vars after remesh");
    set_hydro_vars(&mut model, false, false).expect("hydro_vars");
    spyres_star::io::report::set_phot_info(&mut model);
    model.dt = 25.0;
    model.save_start_values().expect("save_start_values");
    record_start_of_step_energy_integrals(&mut model);
    model
}

#[test]
fn test_pulse_exporters_gsm_matches_get_gyre_data_and_case_insensitive_text() {
    let model = hydrated_solar_zams();
    let gsm =
        try_export_gsm_data(&model, true, false, false, 110).expect("gsm v110");
    let mut gyre_in = GyreDataInput::from_model(&model).expect("gyre input");
    gyre_in.gyre_data_schema = 110;
    let (global_ref, rows_ref) =
        get_gyre_data(&gyre_in, true, false, false).expect("get_gyre_data");

    assert_eq!(gsm.n, rows_ref.len());
    assert_eq!(gsm.datasets.len(), 18);
    assert_eq!(gsm.m_star.to_bits(), global_ref[0].to_bits());
    assert_eq!(gsm.r_star.to_bits(), global_ref[1].to_bits());
    assert_eq!(gsm.l_star.to_bits(), global_ref[2].to_bits());
    let expected_r_star = R_SUN * eval_photosphere_info(&model).r_rsun;
    assert_eq!(gsm.r_star.to_bits(), expected_r_star.to_bits());

    for (col_idx, (_, col)) in gsm.datasets.iter().enumerate() {
        for (j, (&got, ref_row)) in col.iter().zip(rows_ref.iter()).enumerate()
        {
            assert_eq!(
                got.to_bits(),
                ref_row[col_idx].to_bits(),
                "gsm col {col_idx} row {j} differs from get_gyre_data"
            );
        }
    }

    let gsm_120 =
        try_export_gsm_data(&model, true, false, false, 120).expect("gsm v120");
    assert_eq!(gsm_120.datasets.len(), 19);
    assert_eq!(gsm_120.datasets[17].0, "eps_grav");
    assert_eq!(gsm_120.datasets[18].0, "Omega_rot");

    assert!(try_export_gsm_data(&model, true, false, false, 101).is_err());
    let gsm_atm = try_export_gsm_data(&model, true, false, true, 110)
        .expect("gsm v110 T_tau atm");
    assert!(gsm_atm.n > gsm.n);

    let mut atm_model = model.clone();
    atm_model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.add_atmosphere_to_pulse_data = true;
    }).unwrap();
    let gsm_atm_120 = try_export_gsm_data(&atm_model, true, false, true, 120)
        .expect("gsm v120 with atm");
    assert_eq!(gsm_atm_120.datasets.len(), 19);
    atm_model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
    }).unwrap();
    assert!(try_export_gsm_data(&atm_model, true, false, true, 120).is_err());

    let gyre_upper =
        export_gyre(&model, true, false, false).expect("export_gyre");
    let gyre_lower = export_pulse_data_text(&model, "gyre", true, false, false)
        .expect("lowercase pulse.f90 match");
    assert_eq!(gyre_upper, gyre_lower);
}

#[test]
fn test_pulse_cafein_matches_mesa_formulas_log_deriv_and_formatting() {
    let model = hydrated_solar_zams();
    let (g, rows) =
        get_cafein_data(&model, true, true, false).expect("get_cafein_data");
    let nz = model.nz;
    assert_eq!(rows.len(), nz + 1);

    let phot = eval_photosphere_info(&model);
    let r_star = R_SUN * phot.r_rsun;
    let m_star = model.m_grav[0];
    let cgrav1 = model.cgrav[0];
    let s_units = (spyres_math::pow3(r_star) / (cgrav1 * m_star)).sqrt();
    let erg_units = cgrav1 * spyres_math::pow2(m_star) / r_star;
    let k_units = cgrav1 * spyres_math::pow2(m_star) / (r_star * CGAS);
    assert_eq!(g[1].to_bits(), (r_star / R_SUN).to_bits());
    assert_eq!(g[11].to_bits(), k_units.to_bits());

    // Center row invariants (`store_point_data_ctr` + `log_deriv` defaults).
    assert_eq!(rows[0][4], 0.0);
    assert_eq!(rows[0][7], 3.0);
    assert_eq!(rows[0][10], f64::MAX * s_units * s_units);
    assert_eq!(rows[0][24], 3.0);
    assert_eq!(rows[0][21], rows[0][34]);

    // Interior `dlnLr/dlnr` is centered logarithmic derivative, not constant 3.
    assert!(rows
        .iter()
        .skip(1)
        .any(|row| (row[24] - 3.0).abs() > 1.0e-3));
    assert!(rows.iter().all(
        |row| (row[21] - row[34]).abs() <= 1.0e-15 * row[34].abs().max(1.0)
    ));

    // Entropy uses `exp(lnS)` scaled by `cp_units`.
    let cp_units = erg_units / (k_units * m_star);
    let k_mid = nz / 2;
    let lns_face =
        eval_face(&model.dq, &model.ln_s, k_mid, 0, nz - 1, None, None);
    let expected_s = spyres_math::exp(lns_face) / cp_units;
    let row_idx = nz - k_mid;
    assert!(
        (rows[row_idx][29] - expected_s).abs() / expected_s.abs() <= 1.0e-12
    );

    // Check `E24.14E3` formatter and exact upstream CAFEIN header strings.
    assert_eq!(fortran_e_no_1p(1.0, 24, 14, 3), "   0.10000000000000E+001");
    assert_eq!(
        fortran_e_no_1p(-0.999_999_999_999_999, 24, 14, 3),
        "  -0.10000000000000E+001"
    );
    let text = export_cafein(&model, true, true, false);
    assert!(text.contains("..............Pc(erg/cm3)"));
    assert!(text.contains("...................chiRho"));
    assert!(text.contains("  0."));
    let (_, caf_atm_rows) =
        get_cafein_data(&model, true, true, true).expect("cafein T_tau atm");
    assert!(caf_atm_rows.len() > rows.len());
    let mut bad_caf = model.clone();
    bad_caf.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.atm_option = AtmOption::Table;
    }).unwrap();
    assert!(get_cafein_data(&bad_caf, true, true, true).is_err());
}

#[test]
fn test_pulse_saio_gr1d_decisions43_errors_and_pulse_utils_eval_face() {
    let model = hydrated_solar_zams();
    let saio_err = export_saio_strict(&model, true, false)
        .expect_err("SAIO reads uninitialized kap per #169");
    assert!(saio_err.to_string().contains("#169"));
    assert!(get_saio_data_strict(&model, false, false).is_err());

    let gr1d_err = export_gr1d_strict(&model)
        .expect_err("GR1D missing j increment per #169");
    assert!(gr1d_err.to_string().contains("#169"));
    assert!(get_gr1d_data_strict(&model).is_err());

    // Cubic `eval_face` matches `interp_4_to_1` (`star_utils.f90:792`) exactly.
    let k = model.nz / 2;
    let mut gyre_in = GyreDataInput::from_model(&model).expect("gyre input");
    gyre_in.gyre_data_schema = 110;
    let (_, gyre_rows) =
        get_gyre_data(&gyre_in, false, true, false).expect("gyre_data");
    let got_t = eval_face(&model.dq, &model.t, k, 0, model.nz - 1, None, None);
    let ref_t = gyre_rows[model.nz - 1 - k][4];
    assert_eq!(got_t.to_bits(), ref_t.to_bits());

    // `eval_center_rho` evaluates MESA formula directly without clamp fallbacks.
    let mut synth = StarModel::new(
        2,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    synth.rmid = vec![2.0, 1.0];
    synth.r = vec![3.0, 1.5];
    synth.m = vec![2.0, 1.0];
    synth.dm = vec![1.0, 1.0];
    synth.rho = vec![0.1, 1.0];
    let rho_c = eval_center_rho(&synth, 1);
    let expected =
        3.0 * (5.0 * 0.5 / (spyres_const::PI * 1.0) - 4.0 * 1.0) / 8.0;
    assert_eq!(rho_c.to_bits(), expected.to_bits());
}

#[test]
#[allow(clippy::manual_midpoint)]
fn test_rsp2_remesh_ledoux_pii_and_lr_parity() {
    let mut model = remeshed_rsp2_zams(|c| {
        c.use_ledoux_criterion = true;
        c.calculate_brunt_b = true;
        c.rsp2.use_rsp_eqn_for_y_face = false;
        c.rsp2.use_tdc_enthalpy_flux_limiter = true;
        c.using_velocity_time_centering = true;
        c.include_p_in_velocity_time_centering = true;
        c.include_l_in_velocity_time_centering = true;
        c.p_theta_for_velocity_time_centering = 0.6;
        c.l_theta_for_velocity_time_centering = 0.7;
        c.max_logt_for_include_p_and_l_in_velocity_time_centering = 0.0;
    });
    let nz = model.nz;

    // 0. `remesh_for_rsp2` preserves MESA `set_xm_new` mass coordinates
    //    (within 4 eps after trailing `set_hydro_vars` -> `set_m_and_dm`).
    for k in 1..nz {
        assert!(
            (model.m[k] - (model.m[k - 1] - model.dm[k - 1])).abs()
                <= 4.0 * f64::EPSILON * model.mstar
        );
        assert!(
            (model.dq[k] - model.dm[k] / model.xmstar).abs()
                <= 4.0 * f64::EPSILON
        );
        assert_eq!(
            model.q[k].to_bits(),
            (model.q[k - 1] - model.dq[k - 1]).to_bits()
        );
        assert_eq!(
            model.dm_bar[k].to_bits(),
            (0.5 * (model.dm[k - 1] + model.dm[k])).to_bits()
        );
    }

    // 1. `compute_Y_face` includes `gradL_composition_term` when Ledoux is active.
    let k_ledoux = nz / 3;
    update_rsp2_vars_ad(&mut model).expect("RSP2 routine");
    let y_base = model.aux.rsp.y_face_rsp[k_ledoux];
    model.aux.mixing.gradl_composition_term[k_ledoux] = 0.25;
    update_rsp2_vars_ad(&mut model).expect("RSP2 routine");
    let y_shifted = model.aux.rsp.y_face_rsp[k_ledoux];
    assert!(((y_base - y_shifted) - 0.25).abs() <= 1.0e-13);
    model.aux.mixing.gradl_composition_term[k_ledoux] = 0.0;

    // 2. `compute_PII_face` reproduces upstream `T_face = alfa*Cp_00 + beta*Cp_m1`
    // (`hydro_rsp2.f90:567`, #178) inside the enthalpy flux limiter branch.
    let k_lim = 12;
    let dln_peos = model.ln_peos[k_lim - 1] - model.ln_peos[k_lim];
    model.ln_t[k_lim - 1] =
        model.ln_t[k_lim] + (model.grada[k_lim] + 4.0) * dln_peos;
    set_hydro_vars(&mut model, false, false).expect("hydro_vars steep");
    update_rsp2_vars_ad(&mut model).expect("RSP2 routine");
    let y_face = model.aux.rsp.y_face_rsp[k_lim];
    assert!(y_face > 0.0);
    let (alfa, beta) = if model.controls.rsp2.use_mass_interp_face_values {
        let a = model.dq[k_lim - 1] / (model.dq[k_lim - 1] + model.dq[k_lim]);
        (a, 1.0 - a)
    } else {
        (0.5, 0.5)
    };
    let cp_face = alfa * model.cp[k_lim] + beta * model.cp[k_lim - 1];
    let rho_face = alfa * model.rho[k_lim] + beta * model.rho[k_lim - 1];
    let peos_face = alfa * model.peos[k_lim] + beta * model.peos[k_lim - 1];
    let e_face = alfa * spyres_math::exp(model.ln_e[k_lim])
        + beta * spyres_math::exp(model.ln_e[k_lim - 1]);
    let h_face = e_face + peos_face / rho_face;
    let alfas_alfa = X_ALFAS * model.controls.mixing_length_alpha;
    let t_face_bug = cp_face;
    let x_val = (((cp_face * t_face_bug / h_face) * alfas_alfa) * y_face)
        / SQRT_2_DIV_3;
    assert!(x_val >= 0.95);
    let (fl_v, _) = rsp2_flux_limiter(x_val);
    let expected_pii = ((cp_face * alfas_alfa) * y_face) * (fl_v / x_val);
    assert!(
        (model.aux.rsp.pii_rsp[k_lim] - expected_pii).abs()
            / expected_pii.abs()
            <= 1.0e-12
    );

    // 3. `compute_Lr(0)` matches upstream evaluation order `(area * factor) * c * (a * T^4)`.
    let area0 = PI4 * model.r[0] * model.r[0];
    let t4_0 = spyres_math::pow4(model.t[0]);
    let expected_lr0 =
        ((area0 * model.controls.rsp2.lsurf_factor) * CLIGHT * (CRAD * t4_0))
            / area0;
    assert_eq!(model.aux.rsp.fr_rsp[0].to_bits(), expected_lr0.to_bits());
}

#[test]
fn test_rsp2_time_centering_scal_and_unclamped_hp() {
    let mut model = remeshed_rsp2_zams(|c| {
        c.using_velocity_time_centering = true;
        c.include_p_in_velocity_time_centering = true;
        c.include_l_in_velocity_time_centering = true;
        c.p_theta_for_velocity_time_centering = 0.6;
        c.l_theta_for_velocity_time_centering = 0.7;
        c.max_logt_for_include_p_and_l_in_velocity_time_centering = 0.0;
    });
    let nz = model.nz;

    // 4. `eval_rsp2_ptrb_cell_ad` and `L_theta` omit `max_logt_for_include_p_and_l`.
    let k_turb = nz / 2;
    let ptrb_tw = eval_rsp2_ptrb_cell_ad(&model, k_turb, false)
        .expect("eval_rsp2_ptrb_cell_ad")
        .val;
    // `calc_Ptrb_ad_tw`: `Ptrb = (RSP2_alfap*x_ALFAP*etrb*rho)*etrb` and
    // `Ptrb_start = RSP2_alfap*etrb_start*rho_start`
    // (`star/private/star_utils.f90:3341-3348`).
    let pt_s = model.controls.rsp2.alfap
        * spyres_math::pow2(model.aux.rsp.w_start[k_turb])
        * model.aux.rho_start[k_turb];
    let p_now_expected = model.controls.rsp2.alfap
        * (2.0 / 3.0)
        * spyres_math::pow2(model.aux.rsp.w[k_turb])
        * model.rho[k_turb]
        * spyres_math::pow2(model.aux.rsp.w[k_turb]);
    assert!(
        (ptrb_tw - (0.6 * p_now_expected + 0.4 * pt_s)).abs()
            <= 1.0e-12 * ptrb_tw.abs().max(1.0)
    );

    model.aux.rsp.lt_start[k_turb] += 1.0e34;
    let sys_a = eval_henyey_equations(&mut model, false).expect("henyey a");
    let i_etrb = model.layout.i_turbulent_energy.expect("i_etrb");
    let r_a = sys_a.equ[k_turb * sys_a.nvar + i_etrb];
    model.aux.rsp.lt_start[k_turb] -= 1.0e34;
    let sys_b = eval_henyey_equations(&mut model, false).expect("henyey b");
    let r_b = sys_b.equ[k_turb * sys_b.nvar + i_etrb];
    assert!((r_a - r_b).abs() > 1.0e-10);

    // 5. `set_energy_eqn_scal` applies `dedt_eqn_r_scale` to `do1_turbulent_energy_eqn`.
    model.aux.rsp.w[k_turb] *= 1.1_f64.sqrt();
    model.pack_xh();
    model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.dedt_eqn_r_scale = 1.0e8;
    }).unwrap();
    let res_hi = eval_rsp2_profile_equations(&mut model)
        .expect("RSP2 routine")
        .equ_etrb[k_turb];
    let scal_hi = set_energy_eqn_scal(&model, k_turb).expect("scal hi");
    model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.dedt_eqn_r_scale = 1.0;
    }).unwrap();
    let res_lo = eval_rsp2_profile_equations(&mut model)
        .expect("RSP2 routine")
        .equ_etrb[k_turb];
    let scal_lo = set_energy_eqn_scal(&model, k_turb).expect("scal lo");
    assert!(scal_lo < scal_hi);
    assert!(((res_lo / res_hi) - (scal_lo / scal_hi)).abs() <= 1.0e-12);

    // 6. With `RSP2_flag` off and `w` still a variable, `do1_turbulent_energy_eqn`
    // holds `w - w_start` but `do1_rsp2_Hp_eqn`, dispatched with it, returns
    // `ierr = -1` (`star/private/hydro_rsp2.f90:175-178`, `hydro_eqns.f90:236-248`).
    model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.rsp2_flag = false;
    }).unwrap();
    assert!(eval_rsp2_profile_equations(&mut model).is_err());
}

#[test]
fn test_rsp2_hp_face_unclamped_and_get_scale_height_init() {
    // `Hp_face` is not clamped to 1.0 cm, and `hp_face <= 0` uses `get_scale_height_face_val`.
    let mut tiny = StarModel::new(
        2,
        vec![1],
        StarJobControls::default(),
        StarControls::default(),
    );
    tiny.layout = VarLayout::with_rsp2(1, true, false, true);
    tiny.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.rsp2_flag = true;
        __cfg.mixing_length_alpha = 0.0;
        __cfg.rsp2.assume_hse = false;
        __cfg.mix_wind.alt_scale_height_flag = false;
    }).unwrap();
    tiny.r = vec![1.0, 0.5];
    tiny.ln_r = vec![0.0, spyres_math::log(0.5)];
    tiny.m = vec![1.0, 0.5];
    tiny.m_grav = vec![1.0, 0.5];
    tiny.dm = vec![0.5, 0.5];
    tiny.dm_bar = vec![0.25, 0.5];
    tiny.dq = vec![0.5, 0.5];
    tiny.cgrav = vec![1.0, 1.0];
    tiny.rho = vec![1.0, 1.0];
    tiny.lnd = vec![0.0, 0.0];
    tiny.t = vec![1.0, 1.0];
    tiny.ln_t = vec![0.0, 0.0];
    tiny.peos = vec![0.1, 0.2];
    tiny.ln_peos = vec![spyres_math::log(0.1), spyres_math::log(0.2)];
    tiny.ln_peos_ad = vec![
        spyres_star::StarAdOrder1::constant(tiny.ln_peos[0]),
        spyres_star::StarAdOrder1::constant(tiny.ln_peos[1]),
    ];
    tiny.cp = vec![1.0, 1.0];
    tiny.chi_t = vec![1.0, 1.0];
    tiny.chi_rho = vec![1.0, 1.0];
    tiny.ln_e = vec![0.0, 0.0];
    tiny.opacity = vec![1.0, 1.0];
    tiny.d_opacity_dlnd = vec![0.0, 0.0];
    tiny.d_opacity_dlnt = vec![0.0, 0.0];
    tiny.grada = vec![0.4, 0.4];
    tiny.eos_d_dlnd = vec![[0.0; 26]; 2];
    tiny.eos_d_dlnt = vec![[0.0; 26]; 2];
    tiny.aux.rsp.resize(2);
    tiny.xh = vec![0.0; 2 * tiny.layout.nvar_hydro];
    assert!((eval_rsp2_hp_face_zone(&tiny, 0) - 0.1).abs() <= 1.0e-14);
    assert!(
        (eval_rsp2_hp_face_ad(&tiny, 0).expect("RSP2 routine").val - 0.1).abs()
            <= 1.0e-14
    );
    assert!(eval_rsp2_hp_face_zone(&tiny, 1) < 1.0);
    assert!(eval_rsp2_hp_face_ad(&tiny, 1).expect("RSP2 routine").val < 1.0);
    update_rsp2_vars_ad(&mut tiny).expect("RSP2 routine");
    assert!((tiny.aux.rsp.hp_face[0] - 0.1).abs() <= 1.0e-14);
    assert!((tiny.aux.rsp.hp_face[1] - 0.075).abs() <= 1.0e-14);
    let ihp = tiny.layout.i_hp.expect("i_hp");
    assert!((tiny.xh[ihp] - 0.1).abs() <= 1.0e-14);
    assert!((tiny.xh[tiny.layout.nvar_hydro + ihp] - 0.075).abs() <= 1.0e-14);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_pulse_m5_b1_atm_schema120_qsort_gsm_hdf5_and_dispatch() {
    let model = hydrated_solar_zams();

    // 1. Capped composition double points (`max_number_of_double_points > 0` via qsort_index).
    let mut dp_model = model.clone();
    for (k, peos_k) in dp_model.peos.iter_mut().enumerate().take(dp_model.nz) {
        let kf = f64::from(u32::try_from(k).expect("nz fits u32"));
        *peos_k = 1.0e17 * spyres_math::exp(-kf * 0.1);
        dp_model.mu[k] = if k % 7 == 0 { 1.3 } else { 0.6 };
    }
    dp_model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.add_double_points_to_pulse_data = true;
        __cfg.threshold_grad_mu_for_double_point = 0.01;
    }).unwrap();
    let gyre_uncapped =
        GyreDataInput::from_model(&dp_model).expect("gyre uncapped");
    let (_, rows_uncapped) =
        get_gyre_data(&gyre_uncapped, true, false, false).expect("uncapped");
    dp_model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.max_number_of_double_points = 3;
    }).unwrap();
    let gyre_capped =
        GyreDataInput::from_model(&dp_model).expect("gyre capped");
    let (_, rows_capped) =
        get_gyre_data(&gyre_capped, true, false, false).expect("capped");
    assert_eq!(rows_capped.len(), dp_model.nz + 3);
    assert!(rows_uncapped.len() > rows_capped.len());

    // 2. GYRE schema 120 + add_atmosphere (`T_tau` build_atm).
    let mut g120_model = model.clone();
    g120_model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.gyre_data_schema = 120;
    }).unwrap();
    let g120_in = GyreDataInput::from_model(&g120_model).expect("g120 input");
    let (g120_no_atm, pts120_no_atm) =
        get_gyre_data(&g120_in, true, false, false).expect("g120 no atm");
    let (g120_atm, pts120_atm) =
        get_gyre_data(&g120_in, true, false, true).expect("g120 T_tau atm");
    assert_eq!(g120_no_atm, g120_atm);
    assert!(pts120_atm.len() > pts120_no_atm.len());
    assert_eq!(pts120_atm[0].len(), 19);
    assert_eq!(
        pts120_atm[pts120_atm.len() - 1][17].to_bits(),
        0.0_f64.to_bits()
    );

    // 3. OSC with add_atmosphere (`T_tau` build_atm).
    let osc_in = PulseDataInput::from_model(&model).expect("osc input");
    let (_, osc_no_atm) =
        get_osc_data(&osc_in, true, false, false).expect("osc no atm");
    let (_, osc_atm) =
        get_osc_data(&osc_in, true, false, true).expect("osc T_tau atm");
    assert!(osc_atm.len() > osc_no_atm.len());

    // 4. SAIO add_atmosphere (`store_saio_data_atm` executed on 1-zone `!keep_surface_point`
    // and `#169` preserved on `nz > 1`).
    let mut one_zone = model.clone();
    one_zone.nz = 1;
    let (_, saio_atm_rows) =
        get_saio_data_strict(&one_zone, false, true).expect("saio 1-zone atm");
    assert_ne!(saio_atm_rows.len(), 0);
    assert!(get_saio_data_strict(&model, true, true).is_err());

    // 5. GR1D `write_gr1d_data_strict` (`nn == 0` succeeds, `nn > 0` fails `#169`).
    let empty_gr1d =
        write_gr1d_data_strict(&[], &[]).expect("write_gr1d empty");
    assert_eq!(empty_gr1d, "     0\n");
    let gr1d_err = write_gr1d_data_strict(&[], &[[0.0; 7]])
        .expect_err("write_gr1d non-empty #169");
    assert!(gr1d_err.to_string().contains("#169"));

    // 6. GSM HDF5 writer (`encode_gsm_hdf5`) for schemas 110 & 120 + n == 0.
    let h5_120 = encode_gsm_hdf5(&g120_atm, &pts120_atm, 120)
        .expect("gsm hdf5 schema 120");
    assert_eq!(&h5_120[..8], b"\x89HDF\r\n\x1a\n");
    let h5_0 = encode_gsm_hdf5(&g120_atm, &[], 110).expect("gsm hdf5 n=0");
    assert_eq!(&h5_0[..8], b"\x89HDF\r\n\x1a\n");
    assert!(encode_gsm_hdf5(&g120_atm, &pts120_atm, 101).is_err());

    // 7. Faithful `pulse.f90` `get_pulse_data` / `write_pulse_data` dispatch.
    // Schema 120 first re-evaluates `eval_eps_grav_and_partials` in place,
    // which returns `ierr = -1` for `dt <= 0`
    // (`star/private/pulse_gyre.f90:191-200`, `star/private/eps_grav.f90:43-46`).
    if g120_model.dt <= 0.0 {
        let e = get_pulse_data(&g120_model, "gsm", true, false, true)
            .expect_err("schema 120 with dt <= 0 stops in eval_eps_grav");
        assert!(e.to_string().contains("eval_eps_grav_and_partials"));
    }
    let mut g110_model = model.clone();
    g110_model.override_controls_with("test:pulse_rsp2_162_upstream_derived", "test setup", |__cfg| {
        __cfg.gyre_data_schema = 110;
    }).unwrap();
    let gsm_ds =
        get_pulse_data(&g110_model, "gsm", true, false, true).expect("gsm ds");
    let PulseDataset::Gyre { global, point } = &gsm_ds else {
        panic!("gsm dispatches to get_gyre_data");
    };
    let h5_110 =
        encode_gsm_hdf5(global, point, 110).expect("gsm hdf5 schema 110");
    let gsm_bin =
        write_pulse_data(&g110_model, "gsm", &gsm_ds).expect("gsm bin");
    assert!(matches!(gsm_bin, PulseSerialized::Binary(ref b) if b == &h5_110));

    let fg_ds =
        get_pulse_data(&model, "fgong", true, false, false).expect("fgong ds");
    assert!(matches!(fg_ds, PulseDataset::Fgong { .. }));
    let fg_txt = write_pulse_data(&model, "fgong", &fg_ds).expect("fgong txt");
    assert!(matches!(fg_txt, PulseSerialized::Text(_)));

    let gr1d_single = PulseDataset::Gr1d {
        global: Vec::new(),
        point: vec![[0.0; 7]],
    };
    let gr1d_oob = write_pulse_data(&model, "gr1d", &gr1d_single)
        .expect_err("write_pulse_data gr1d OOB #169");
    assert!(gr1d_oob.to_string().contains("#169"));
    assert!(get_pulse_data(&model, "unknown_fmt", true, false, false).is_err());

    // 8. M5 PR-b9: Fortran character trailing-space dispatch parity and
    //    `store_saio_data_env` `f_min_mesa`/`f_max_mesa` X/Y clamping.
    let fg_trailing = get_pulse_data(&model, "fgong   ", true, false, false)
        .expect("trailing spaces ignored");
    assert!(
        write_pulse_data(&model, "fgong   ", &fg_trailing).is_ok(),
        "write_pulse_data must accept trailing spaces"
    );
    assert!(
        get_pulse_data(&model, " fgong", true, false, false).is_err(),
        "leading whitespace must not match Fortran character equality"
    );
    assert!(
        write_pulse_data(&model, " fgong", &fg_trailing).is_err(),
        "write_pulse_data must reject leading whitespace"
    );
}
