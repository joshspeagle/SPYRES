// SPDX-License-Identifier: GPL-3.0-or-later
//! Issue `#152` invariant tests for `spyres-star` core
//! boundaries, radial profiles, step histories, and surface-averaged report
//! utilities (`star/private/{report,profile_getval,history}.f90`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::similar_names
)]

use spyres_const::{MixingType, L_SUN, M_SUN, R_SUN};
use spyres_star::hydro::rotation::use_xh_to_update_i_rot_and_j_rot;
use spyres_star::io::history::{
    format_star_history_data_line_with_extra, format_star_history_file_header,
};
use spyres_star::io::report::{equatorial_and_polar_r_cm, eval_ledd_erg_s};
use spyres_star::{
    change_model_network, compute_core_masses, eval_photosphere_info,
    eval_surf_avg_rotation_info, eval_upstream_omega_crit,
    evaluate_star_history_row, extract_history_row, format_star_profile_text,
    load_zams_model, parse_star_history_columns, parse_star_profile_columns,
    read_mesa_log_str, set_hydro_vars, set_rotation_info, MesaCellValue,
    MesaHeaderValue, MesaLogTable, OutputControls, StarControls,
    StarJobControls, StarModel,
};

fn load_zams_hydro(mass_msun: f64) -> StarModel {
    let ctrl = StarControls {
        initial_mass: mass_msun,
        initial_z: 0.02,
        zbase: 0.02,
        output: OutputControls {
            max_num_profile_zones: -1,
            ..OutputControls::default()
        },
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(ctrl, StarJobControls::default()).expect("load zams");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    spyres_star::do_report_summaries(&mut model).expect("do_report_summaries");
    model.save_old_values();
    model
}

fn rel_err(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs().max(1.0e-300)
}

fn cell_float(row: &[(String, MesaCellValue)], col: &str) -> f64 {
    row.iter()
        .find_map(|(name, val)| {
            (name == col).then_some(match *val {
                MesaCellValue::Float(v) => v,
                MesaCellValue::Int(i) => i as f64,
            })
        })
        .unwrap_or_else(|| panic!("missing float column {col}"))
}

fn cell_int(row: &[(String, MesaCellValue)], col: &str) -> i64 {
    row.iter()
        .find_map(|(name, val)| match (name == col, *val) {
            (true, MesaCellValue::Int(i)) => Some(i),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing int column {col}"))
}

fn hdr_float(tbl: &MesaLogTable, key: &str) -> f64 {
    match tbl.header_value(key) {
        Some(&MesaHeaderValue::Float(v)) => v,
        other => panic!("expected Float header for {key}, got {other:?}"),
    }
}

fn build_nested_core_model(with_fe_core: bool) -> (StarModel, [usize; 4]) {
    let mut model = load_zams_hydro(1.0);
    change_model_network(&mut model, "approx21.net", None)
        .expect("switch to embedded approx21.net");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");

    let nz = model.nz;
    assert!(nz >= 100);
    let iso_idx = |iso: &str| -> usize {
        model
            .iso_names
            .iter()
            .position(|n| n == iso)
            .unwrap_or_else(|| panic!("missing isotope {iso}"))
    };
    let (i_h1, i_he4, i_c12) = (iso_idx("h1"), iso_idx("he4"), iso_idx("c12"));
    let (i_o16, i_ne20, i_mg24, i_fe56) = (
        iso_idx("o16"),
        iso_idx("ne20"),
        iso_idx("mg24"),
        iso_idx("fe56"),
    );

    let bounds = [nz / 5, (2 * nz) / 5, (3 * nz) / 5, (4 * nz) / 5];
    for k in 0..nz {
        let cell = model.cell_xa_mut(k);
        cell.fill(0.0);
        if k < bounds[0] {
            cell[i_h1] = 0.70;
            cell[i_he4] = 0.28;
            cell[i_c12] = 0.02;
            model.ye[k] = 0.85;
        } else if k < bounds[1] {
            cell[i_he4] = 0.98;
            cell[i_c12] = 0.02;
            model.ye[k] = 0.50;
        } else if k < bounds[2] {
            cell[i_c12] = 0.50;
            cell[i_o16] = 0.50;
            model.ye[k] = 0.50;
        } else if k < bounds[3] || !with_fe_core {
            cell[i_c12] = 0.02;
            cell[i_o16] = 0.48;
            cell[i_ne20] = 0.30;
            cell[i_mg24] = 0.20;
            model.ye[k] = if k >= bounds[3] { 0.46 } else { 0.50 };
        } else {
            cell[i_fe56] = 1.0;
            model.ye[k] = 0.49;
        }
    }
    (model, bounds)
}

#[test]
fn test_core_boundaries_detects_nested_he_co_one_fe_and_neutron_rich_cores() {
    let (model, [k_he, k_co, k_one, k_fe]) = build_nested_core_model(true);

    // MESA `report.f90:1093-1188` keeps walking past `hit_co` and `hit_one`
    // so deeper `one_core` and `fe_core` zones remain reachable.
    let cores = compute_core_masses(&model);
    let hk = cores.he_core_k.expect("he_core_k must be present");
    let ck = cores.co_core_k.expect("co_core_k must be present");
    let ok = cores.one_core_k.expect("one_core_k must be present");
    let fk = cores.fe_core_k.expect("fe_core_k must be present");
    assert!((hk as isize - k_he as isize).abs() <= 1);
    assert!((ck as isize - k_co as isize).abs() <= 1);
    assert!((ok as isize - k_one as isize).abs() <= 1);
    assert!((fk as isize - k_fe as isize).abs() <= 1);
    assert!(hk < ck && ck < ok && ok < fk);
    assert!(cores.he_core_mass > cores.co_core_mass);
    assert!(cores.co_core_mass > cores.one_core_mass);
    assert!(cores.one_core_mass > cores.fe_core_mass);
    assert!(cores.fe_core_mass > 0.0);

    let specs = parse_star_history_columns(
        "he_core_mass\nco_core_mass\none_core_mass\nfe_core_mass\n\
         neutron_rich_core_mass\n",
        None,
        &model,
    )
    .expect("parse core mass history columns");
    let row = evaluate_star_history_row(&model, &specs)
        .expect("evaluate core mass history row");
    assert_eq!(cell_float(&row, "he_core_mass"), cores.he_core_mass);
    assert_eq!(cell_float(&row, "co_core_mass"), cores.co_core_mass);
    assert_eq!(cell_float(&row, "one_core_mass"), cores.one_core_mass);
    assert_eq!(cell_float(&row, "fe_core_mass"), cores.fe_core_mass);

    // Neutron-rich inner ONeMg core (`ye <= 0.48`) is also detected cleanly.
    let (m_nr, _) = build_nested_core_model(false);
    let cores_nr = compute_core_masses(&m_nr);
    assert!(cores_nr.he_core_mass > cores_nr.co_core_mass);
    assert!(cores_nr.co_core_mass > cores_nr.one_core_mass);
    assert!(cores_nr.one_core_mass >= cores_nr.neutron_rich_core_mass);
    assert!(cores_nr.neutron_rich_core_mass > 0.0);
    assert_eq!(cores_nr.fe_core_mass, 0.0);
    let row_nr = evaluate_star_history_row(&m_nr, &specs)
        .expect("evaluate neutron-rich core history row");
    assert_eq!(
        cell_float(&row_nr, "neutron_rich_core_mass"),
        cores_nr.neutron_rich_core_mass
    );
}

#[test]
fn test_profile_dm_eps_grav_and_mlt_arrays_match_profile_getval() {
    let mut model = load_zams_hydro(1.0);
    let nz = model.nz;
    let k = nz / 2;

    model.eps_grav_ad[k].val = 2.5e3;
    model.mixing_type[k] = MixingType::OvershootMixing;
    model.aux.mixing.mlt_mixing_type[k] = MixingType::SemiconvectiveMixing;
    model.aux.mixing.mlt_mixing_length[k] = 7.654_321e9;
    let alpha_hp = model.controls.mixing_length_alpha * model.scale_height[k];
    assert!(
        rel_err(model.aux.mixing.mlt_mixing_length[k], alpha_hp) > 1.0e-3,
        "test fixture requires mlt_mixing_length != alpha * scale_height"
    );

    let specs = parse_star_profile_columns(
        "zone\ndm_eps_grav\nmixing_type\nmlt_mixing_type\nmlt_mixing_length\n",
        None,
    )
    .expect("parse profile columns");
    let tbl = read_mesa_log_str(&format_star_profile_text(&model, &specs))
        .expect("parse profile text");
    assert_eq!(tbl.num_rows, nz);
    assert_eq!(tbl.column("zone").expect("zone")[k], (k + 1) as f64);

    let got_dm_eps = tbl.column("dm_eps_grav").expect("dm_eps_grav")[k];
    let want_dm_eps = model.eps_grav_ad[k].val * model.dm[k];
    assert!(
        rel_err(got_dm_eps, want_dm_eps) <= 1.0e-13,
        "dm_eps_grav mismatch: got {got_dm_eps:.16e}, want {want_dm_eps:.16e}"
    );
    assert_eq!(
        tbl.column("mixing_type").expect("mixing_type")[k],
        f64::from(MixingType::OvershootMixing.code())
    );
    assert_eq!(
        tbl.column("mlt_mixing_type").expect("mlt_mixing_type")[k],
        f64::from(MixingType::SemiconvectiveMixing.code())
    );
    let got_mlt_len =
        tbl.column("mlt_mixing_length").expect("mlt_mixing_length")[k];
    assert!(
        rel_err(got_mlt_len, 7.654_321e9) <= 1.0e-13,
        "mlt_mixing_length mismatch: got {got_mlt_len:.16e}"
    );
}

#[test]
fn test_profile_rotation_gating_fp_ft_and_r_e_div_r_p_match_profile_getval() {
    let mut model = load_zams_hydro(1.0);
    let nz = model.nz;
    let k = nz / 2;

    // Non-rotating with zeroed fp_rot/ft_rot (`relax.rs`): emits 1, 1, 0.
    model.override_controls_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.rotation_flag = false;
    }).unwrap();
    model.aux.fp_rot.fill(0.0);
    model.aux.ft_rot.fill(0.0);

    let specs = parse_star_profile_columns(
        "zone\nfp_rot\nft_rot\nr_equatorial\nr_polar\nr_e_div_r_p\n",
        None,
    )
    .expect("parse rotation profile columns");
    let tbl_nonrot =
        read_mesa_log_str(&format_star_profile_text(&model, &specs))
            .expect("parse nonrot profile text");
    assert_eq!(tbl_nonrot.column("fp_rot").expect("fp_rot")[k], 1.0);
    assert_eq!(tbl_nonrot.column("ft_rot").expect("ft_rot")[k], 1.0);
    assert_eq!(
        tbl_nonrot.column("r_e_div_r_p").expect("r_e_div_r_p")[k],
        0.0
    );

    // Enable rotation with subcritical omega across all zones.
    model.override_controls_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.rotation_flag = true;
    }).unwrap();
    // `omega_crit` reads the `r_equatorial` that `set_rotation_info` stores
    // from `eval_fp_ft` (`star/private/hydro_rotation.f90:556-562`).
    for k in 0..model.nz {
        model.aux.r_equatorial[k] = spyres_star::hydro::rotation::eval_fp_ft(
            model.r[k],
            model.aux.w_div_wc[k],
        )
        .3;
    }
    for i in 0..nz {
        model.omega[i] = 0.5 * eval_upstream_omega_crit(&model, i);
    }
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_rotation_info(&mut model, false);
    assert!(model.aux.fp_rot[k] < 1.0 && model.aux.ft_rot[k] < 1.0);

    let (re_cm, rp_cm) = equatorial_and_polar_r_cm(&model, k);
    assert!(rp_cm > 1.0 && re_cm > rp_cm);

    let tbl_rot = read_mesa_log_str(&format_star_profile_text(&model, &specs))
        .expect("parse rot profile");
    assert!(
        rel_err(
            tbl_rot.column("fp_rot").expect("fp_rot")[k],
            model.aux.fp_rot[k],
        ) <= 1.0e-13
    );
    assert!(
        rel_err(
            tbl_rot.column("ft_rot").expect("ft_rot")[k],
            model.aux.ft_rot[k],
        ) <= 1.0e-13
    );
    assert!(
        rel_err(
            tbl_rot.column("r_equatorial").expect("r_equatorial")[k],
            re_cm / R_SUN,
        ) <= 1.0e-13
    );
    assert!(
        rel_err(
            tbl_rot.column("r_polar").expect("r_polar")[k],
            rp_cm / R_SUN,
        ) <= 1.0e-13
    );
    assert!(
        rel_err(
            tbl_rot.column("r_e_div_r_p").expect("r_e_div_r_p")[k],
            re_cm / rp_cm,
        ) <= 1.0e-13
    );

    // `profile_getval.f90:1512`: `r_polar <= 1.0` yields `0.0` while rotating.
    model.ln_r[nz - 1] = -2.0;
    model.r[nz - 1] = spyres_math::exp(-2.0);
    let (_, rp_tiny) = equatorial_and_polar_r_cm(&model, nz - 1);
    assert!(rp_tiny <= 1.0);
    let tbl_tiny = read_mesa_log_str(&format_star_profile_text(&model, &specs))
        .expect("parse tiny-r profile");
    assert_eq!(
        tbl_tiny.column("r_e_div_r_p").expect("r_e_div_r_p")[nz - 1],
        0.0
    );
}

#[test]
fn test_history_rotation_solver_steps_and_photosphere_roundtrip() {
    let mut model = load_zams_hydro(1.0);
    model.model_number = 5;
    model.aux.step_hist.num_rotation_solver_steps = 17;

    let specs = parse_star_history_columns(
        "model_number\nnum_zones\nstar_mass\nrotation_solver_steps\n",
        None,
        &model,
    )
    .expect("parse rotation_solver_steps history columns");
    let row = evaluate_star_history_row(&model, &specs)
        .expect("evaluate history row");
    assert_eq!(cell_int(&row, "rotation_solver_steps"), 17);

    let mut text = format_star_history_file_header(&model, &specs);
    text.push_str(&format_star_history_data_line_with_extra(&row, &[]));
    let tbl = read_mesa_log_str(&text).expect("parse history text");
    assert_eq!(tbl.num_rows, 1);
    assert_eq!(
        tbl.column("rotation_solver_steps")
            .expect("rotation_solver_steps")[0],
        17.0
    );

    let hrow = extract_history_row(&model).expect("extract_history_row");
    assert_eq!(hrow.num_zones, model.nz);
    assert!(rel_err(hrow.star_mass, model.mstar / M_SUN) <= 1.0e-15);

    let prof_hdr_tbl = read_mesa_log_str(&format_star_profile_text(
        &model,
        &parse_star_profile_columns("zone\n", None).expect("zone spec"),
    ))
    .expect("parse minimal profile for header");
    let phot = eval_photosphere_info(&model);
    assert!(phot.r_rsun > 0.0 && phot.l_lsun > 0.0 && phot.logg.is_finite());
    assert!(rel_err(phot.l_lsun, model.lum[0] / L_SUN) <= 1.0e-13);
    assert!(
        rel_err(hdr_float(&prof_hdr_tbl, "photosphere_L"), phot.l_lsun)
            <= 1.0e-13
    );
    assert!(
        rel_err(hdr_float(&prof_hdr_tbl, "photosphere_r"), phot.r_rsun)
            <= 1.0e-13
    );
}

#[test]
fn test_report_utils_surf_avg_tau_reads_canonical_output_controls() {
    let mut model = load_zams_hydro(1.0);
    model.override_controls_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.rotation_flag = true;
    }).unwrap();
    // `omega_crit` reads the `r_equatorial` that `set_rotation_info` stores
    // from `eval_fp_ft` (`star/private/hydro_rotation.f90:556-562`).
    for k in 0..model.nz {
        model.aux.r_equatorial[k] = spyres_star::hydro::rotation::eval_fp_ft(
            model.r[k],
            model.aux.w_div_wc[k],
        )
        .3;
    }
    model.override_controls_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.output.surf_avg_tau_min = 0.0;
        __cfg.output.surf_avg_tau = 500.0;
        __cfg.mix_wind.surf_avg_tau_min = 0.0;
        __cfg.mix_wind.surf_avg_tau = 500.0;
    }).unwrap();

    let nz = model.nz;
    assert!(model.tau[0] < 5.0);
    assert!(
        (0..nz).any(|i| model.tau[i] > 5.0 && model.tau[i] < 500.0),
        "expected zones spanning 5 < tau < 500"
    );
    for i in 0..nz {
        let wc = eval_upstream_omega_crit(&model, i);
        if model.tau[i] <= 5.0 {
            model.opacity[i] = 0.5;
            model.omega[i] = 0.15 * wc;
        } else {
            model.opacity[i] = 5.0;
            model.omega[i] = 0.65 * wc;
        }
    }
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_rotation_info(&mut model, false);

    let ledd_wide = eval_ledd_erg_s(&model);
    let rot_wide = eval_surf_avg_rotation_info(&model);

    // Changing only duplicate `controls.mix_wind.surf_avg_tau` leaves
    // `report_utils` unchanged.
    model.override_controls_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.mix_wind.surf_avg_tau = 5.0;
    }).unwrap();
    assert_eq!(eval_ledd_erg_s(&model).to_bits(), ledd_wide.to_bits());
    assert_eq!(
        eval_surf_avg_rotation_info(&model).v_div_v_crit.to_bits(),
        rot_wide.v_div_v_crit.to_bits()
    );

    // Changing canonical `controls.output.surf_avg_tau` shifts both averages.
    model.override_controls_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.output.surf_avg_tau = 5.0;
    }).unwrap();
    let ledd_thin = eval_ledd_erg_s(&model);
    let rot_thin = eval_surf_avg_rotation_info(&model);
    assert!(ledd_thin > ledd_wide);
    assert!(rot_thin.v_div_v_crit < rot_wide.v_div_v_crit);
}

#[test]
fn test_profile_ledd_frad_j_inside_and_am_nu_columns_follow_profile_getval() {
    let mut model = load_zams_hydro(1.0);
    let nz = model.nz;
    let k = nz / 2;
    model.override_controls_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.rotation_flag = false;
    }).unwrap();
    let specs = parse_star_profile_columns(
        "zone\nlog_Ledd\nFrad_div_cUrad\nlog_J_inside\nlog_am_nu\n",
        None,
    )
    .expect("parse profile columns");
    let tbl = read_mesa_log_str(&format_star_profile_text(&model, &specs))
        .expect("parse profile text");
    // `p_log_Ledd` (`profile_getval.f90:487-488`).
    let want_ledd = spyres_math::log10(
        spyres_star::io::report::get_ledd(&model, k) / L_SUN,
    );
    let got_ledd = tbl.column("log_Ledd").expect("log_Ledd")[k];
    assert!(
        rel_err(got_ledd, want_ledd) <= 1.0e-13,
        "{got_ledd} {want_ledd}"
    );
    // `p_Frad_div_cUrad` (`:420-422`).
    let r = model.r[k];
    let want_frad = ((model.lum[k] - model.aux.mixing.l_conv[k])
        / (4.0 * std::f64::consts::PI * (r * r)))
        / (spyres_const::CLIGHT * model.prad[k] * 3.0);
    let got_frad = tbl.column("Frad_div_cUrad").expect("Frad_div_cUrad")[k];
    assert!(
        rel_err(got_frad, want_frad) <= 1.0e-13,
        "{got_frad} {want_frad}"
    );
    // Without rotation `log_J_inside` is -99 (`:1437-1442`) and `log_am_nu`
    // is `safe_log10(0) = log10(1d-99)` (`:1500-1501`).
    assert_eq!(tbl.column("log_J_inside").expect("log_J_inside")[k], -99.0);
    assert_eq!(
        tbl.column("log_am_nu").expect("log_am_nu")[k],
        spyres_math::log10(1.0e-99)
    );
}

/// A fresh run directory under the system temp dir.
fn columns_run_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("spyres_columns_list_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    dir
}

/// `add_history_columns` reads with upstream's `token`
/// (`star/private/history_specs.f90:136-394`): items may share a line, an
/// item and its argument may sit on different lines, `!` starts a comment
/// only at a token start, history names ignore case, and nuclide names,
/// directives and `do1` prefixes keep their exact case.
#[test]
fn history_columns_list_is_tokenized_like_upstream() {
    let model = load_zams_hydro(1.0);
    let specs = parse_star_history_columns(
        "model_number STAR_AGE ! comment\n center\n h1\nsurface_he4\n",
        None,
        &model,
    )
    .expect("parse");
    let names: Vec<String> = specs
        .iter()
        .map(spyres_star::HistoryColumnSpec::column_name)
        .collect();
    assert_eq!(
        names,
        ["model_number", "star_age", "center_h1", "surface_he4"]
    );

    // `chem_get_iso_id` and the `do1` prefixes are case-sensitive.
    for bad in ["center H1\n", "Center h1\n", "Add_center_abundances\n"] {
        assert!(
            parse_star_history_columns(bad, None, &model).is_err(),
            "{bad:?} must be rejected as upstream does"
        );
    }
    // The `do1` rewrite works on line positions, so an underscore item
    // that does not start in column 1 is misread, as upstream misreads it
    // (`star/private/history_specs.f90:625-632`).
    assert!(parse_star_history_columns("  center_h1\n", None, &model).is_err());
    // `(`, `)` and `,` are tokens that are not names (`:139-142`).
    assert!(parse_star_history_columns(
        "star_age, model_number\n",
        None,
        &model
    )
    .is_err());
    // An empty list parses; `do_history_info` rejects it when writing.
    assert_eq!(
        parse_star_history_columns("! nothing
", None, &model)
            .expect("empty list")
            .len(),
        0
    );
}

/// Includes resolve against the run directory at every level, and a
/// missing level-1 file falls back to the MESA default list
/// (`star/private/history_specs.f90:105-127`, `star/private/profile.f90:75-96`).
#[test]
fn columns_list_includes_resolve_against_the_run_directory() {
    let run = columns_run_dir("incl");
    let sub = run.join("sub");
    std::fs::create_dir_all(&sub).expect("mkdir sub");
    // `sub/a.list` includes 'b.list', which upstream opens in the run
    // directory, not next to `sub/a.list`.
    std::fs::write(sub.join("a.list"), "include 'b.list'\n").expect("write");
    std::fs::write(run.join("b.list"), "star_age\n").expect("write");
    std::fs::write(sub.join("b.list"), "model_number\n").expect("write");
    let model = load_zams_hydro(1.0);
    let specs = parse_star_history_columns(
        "include 'sub/a.list'\n",
        Some(&run),
        &model,
    )
    .expect("parse");
    let names: Vec<String> = specs
        .iter()
        .map(spyres_star::HistoryColumnSpec::column_name)
        .collect();
    assert_eq!(names, ["star_age"]);

    let prof = parse_star_profile_columns("include 'sub/a.list'\n", Some(&run));
    assert!(prof.is_err(), "star_age is not a profile column");
    std::fs::write(run.join("b.list"), "logT\n").expect("write");
    let prof = parse_star_profile_columns("include 'sub/a.list'\n", Some(&run))
        .expect("profile parse");
    assert_eq!(prof.len(), 1);

    // A level-1 file that does not exist reads the MESA default list.
    let mut model = load_zams_hydro(1.0);
    model.override_job_with("test:hist_prof_152", "test setup", |__cfg| {
        __cfg.profile_columns_file = String::from("missing_profile_columns.list");
    }).unwrap();
    let specs = spyres_star::resolve_star_profile_columns(&model, Some(&run))
        .expect("defaults");
    assert_eq!(specs, spyres_star::default_star_profile_specs());
    std::fs::remove_file(run.join("b.list")).expect("rm");
    std::fs::remove_file(sub.join("a.list")).expect("rm");
    std::fs::remove_file(sub.join("b.list")).expect("rm");
    std::fs::remove_dir(&sub).expect("rmdir");
    std::fs::remove_dir(&run).expect("rmdir");
}

/// `do1_profile_spec` matches its item keywords, nuclides and categories
/// with their exact case and profile names without case
/// (`star/private/profile_getval.f90:86-175`); an empty list is accepted
/// (`star/private/profile.f90:411-414`).
#[test]
fn profile_columns_list_keeps_upstream_case_rules() {
    assert_eq!(
        parse_star_profile_columns("LOGT xadot h1 diffusion_dX he4 pp\n", None)
            .expect("parse")
            .len(),
        4
    );
    for bad in [
        "XADOT h1\n",
        "xadot H1\n",
        "diffusion_dx he4\n",
        "PP\n",
        "extra 0\n",
        "extra 101\n",
    ] {
        assert!(
            parse_star_profile_columns(bad, None).is_err(),
            "{bad:?} must be rejected as upstream does"
        );
    }
    assert_eq!(
        parse_star_profile_columns("", None).expect("empty").len(),
        0
    );
}

/// Every `history_columns.list` and `profile_columns.list` shipped with the
/// MESA `26.4.1` star test suite parses with the token-based readers (lists
/// naming reactions are read with the net of each item checked only when
/// the test model's net has it, so they are counted, not parsed).
#[test]
fn every_star_test_suite_column_list_parses_with_upstream_token() {
    let Some(suite) =
        spyres_utils::require_mesa_test_input_path("star/test_suite")
    else {
        return;
    };
    let model = load_zams_hydro(1.0);
    let mut parsed = 0_usize;
    let mut with_rates = 0_usize;
    let mut dirs: Vec<_> = std::fs::read_dir(&suite)
        .expect("read test_suite")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        for (name, is_hist) in
            [("history_columns.list", true), ("profile_columns.list", false)]
        {
            let path = dir.join(name);
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            if text.lines().any(|l| {
                let code = l.split('!').next().unwrap_or("");
                code.contains("rate")
            }) {
                with_rates += 1;
                continue;
            }
            let res = if is_hist {
                parse_star_history_columns(&text, Some(&dir), &model).map(|v| v.len())
            } else {
                parse_star_profile_columns(&text, Some(&dir)).map(|v| v.len())
            };
            res.unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            parsed += 1;
        }
    }
    assert!(parsed > 50, "parsed only {parsed} lists ({with_rates} with rates)");
}

/// The `star_lib.f90` history and profile query wrappers
/// (`star/public/star_lib.f90:1786-1795, 2934-3061`).
#[test]
fn star_lib_history_and_profile_queries_forward_like_upstream() {
    use spyres_star::state::star_lib_io::{
        star_get_history_output, star_get_profile_output, star_history_specs,
        star_history_values, val_for_profile,
    };
    let model = load_zams_hydro(1.0);
    // `get_history_specs`: a region count item is a special case (-1), as
    // is a name `do1_history_spec` rejects.
    let specs = star_history_specs(
        &model,
        &["mixing_regions 2", "star_mass", "no_such_column", ""],
        false,
    );
    assert!(specs[0].is_none() && specs[1].is_some());
    assert!(specs[2].is_none() && specs[3].is_none());
    let vals = star_history_values(&model, &specs).expect("history values");
    assert!(vals[0].is_none() && vals[2].is_none());
    let star_mass = vals[1].expect("star_mass").as_f64();
    let got = star_get_history_output(&model, "star_mass", &[], &[])
        .expect("star_mass output");
    assert_eq!(got.to_bits(), star_mass.to_bits());
    // Not a column and not in the history names: `ierr = 1`.
    assert!(
        star_get_history_output(&model, "no_such_column", &[], &[]).is_err()
    );

    let extras = spyres_star::io::profile::eval::ProfileEvalExtras::default();
    let log_t = star_get_profile_output(&model, "logT", 1, &extras, &[], &[])
        .expect("logT at k = 1");
    assert_eq!(
        log_t.to_bits(),
        (model.ln_t[0] / spyres_const::LN10).to_bits()
    );
    assert!(star_get_profile_output(
        &model,
        "no_such_col",
        1,
        &extras,
        &[],
        &[]
    )
    .is_err());
    assert!(val_for_profile(&model, usize::MAX, 1, &extras).is_err());
}

/// Issue `#2055`: `profile:QQ` reads `model.aux.qq` (non-RSP) or
/// `model.aux.rsp.qq_rsp` (RSP), `profile:tau_cool` uses `pow3(T)` grouping
/// (`star/private/star_utils.f90:3780`), and `profile:grav_eff` evaluates
/// `dxh_v / dt / (int_val * g)` (`star/private/profile_getval.f90:1196-1198`),
/// matching MESA `26.4.1` (`zero_when_allocate = .true.` for `v_flag = .false.`,
/// where upstream leaves `s% dxh_v` uninitialized at `alloc.f90:600,1754`).
#[test]
fn profile_qq_tau_cool_and_grav_eff_match_mesa_26_4_1() {
    use spyres_star::evolve::evolve::star_evolve_step;
    use spyres_star::init::job_init::init_or_update_model_from_bundle;
    use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
    use spyres_star::inlist::runner::DefaultStarExtras;
    use spyres_star::io::profile::eval::ProfileEvalExtras;
    use spyres_star::state::star_lib_io::star_get_profile_output;

    let Some(case_dir) = spyres_utils::require_mesa_test_input_path(
        "star/test_suite/1.5M_with_diffusion",
    ) else {
        return;
    };
    let mut bundle = InlistBundle::from_file_in_case_dir_with_options(
        &case_dir,
        "inlist_1.5M_with_diffusion_header",
        InlistLoadOptions::default(),
    )
    .expect("load bundle");
    bundle.job.saved_model_name = String::from("standard_1.5_zams.mod");
    bundle.job.save_model_when_terminate = false;
    bundle.job.pgstar_flag = false;
    bundle.controls.output.max_num_profile_zones = -1;
    let mut extras_hooks = DefaultStarExtras;
    let mut model =
        init_or_update_model_from_bundle(&bundle, None, &mut extras_hooks)
            .expect("init model");
    for _ in 0..3 {
        let op_split = model.controls.op_split_burn;
        star_evolve_step(&mut model, true, op_split, true)
            .expect("evolve step");
    }
    assert_eq!((model.model_number, model.nz), (3, 1673));
    let zones: [usize; 5] = [1, 419, 837, 1255, 1673];
    let expected_qq: [f64; 5] = [
        6.897_000_877_392_732e3, 1.290_507_831_956_381_5e1,
        1.154_226_486_684_16e-3, 9.092_515_064_751_142e-8,
        6.561_583_062_265_606e-10,
    ];
    let expected_tau_cool: [f64; 5] = [
        6.400_152_721_103_167_5e7, 3.503_696_625_948_189e10,
        8.438_270_608_130_253e11, 1.666_735_491_913_647_2e12,
        5.901_553_190_875_382e12,
    ];
    let extras = ProfileEvalExtras::default();
    for (idx, &z) in zones.iter().enumerate() {
        let qq = star_get_profile_output(&model, "QQ", z, &extras, &[], &[])
            .expect("QQ");
        let tc = star_get_profile_output(&model, "tau_cool", z, &extras, &[], &[])
            .expect("tau_cool");
        let msg = star_get_profile_output(&model, "grav_eff", z, &extras, &[], &[])
            .expect_err("grav_eff must fail closed under #2061")
            .to_string();
        assert!(msg.contains("grav_eff") && msg.contains("#2061"), "{msg}");
        assert_eq!(qq.to_bits(), expected_qq[idx].to_bits(), "QQ zone {z}");
        assert_eq!(tc.to_bits(), expected_tau_cool[idx].to_bits(), "tau_cool {z}");
    }

    // With `zero_when_allocate = true` and `v_flag = false`, matches MESA 0.0.
    model
        .override_controls_with("test:hist_prof_152", "zero_when_allocate", |c| {
            c.mix_wind.zero_when_allocate = true;
        })
        .expect("override zero_when_allocate");
    for &z in &zones {
        let got_ge =
            star_get_profile_output(&model, "grav_eff", z, &extras, &[], &[])
                .expect("grav_eff with zero_when_allocate");
        assert_eq!(got_ge.to_bits(), 0.0_f64.to_bits(), "grav_eff zone {z}");
    }

    // Verify RSP branch of `QQ` reads `model.aux.rsp.qq_rsp`.
    let mut rsp_model = load_zams_hydro(1.0);
    rsp_model.aux.rsp.qq_rsp = vec![42.5; rsp_model.nz];
    rsp_model.aux.qq = vec![1.25; rsp_model.nz];
    rsp_model
        .override_controls_with("test:hist_prof_152", "test rsp QQ", |c| {
            c.rsp_flag = true;
        })
        .expect("override rsp_flag");
    let got_rsp_qq =
        star_get_profile_output(&rsp_model, "QQ", 1, &extras, &[], &[])
            .expect("RSP QQ");
    assert_eq!(got_rsp_qq.to_bits(), 42.5_f64.to_bits());
}

/// Issue `#2055`: nonzero `profile:grav_eff` under `v_flag = true` matches
/// live MESA `26.4.1` `wd_stable_h_burn` model 3 (`nz = 641`) at 0 ULPs
/// (`star/private/profile_getval.f90:1196-1198`).
#[test]
fn profile_grav_eff_with_v_flag_matches_mesa_26_4_1() {
    use spyres_star::evolve::evolve::star_evolve_step;
    use spyres_star::init::job_init::init_or_update_model_from_bundle;
    use spyres_star::inlist::parser::{InlistBundle, InlistLoadOptions};
    use spyres_star::inlist::runner::DefaultStarExtras;
    use spyres_star::io::profile::eval::ProfileEvalExtras;
    use spyres_star::state::star_lib_io::star_get_profile_output;

    let Some(case_dir) = spyres_utils::require_mesa_test_input_path(
        "star/test_suite/wd_stable_h_burn",
    ) else {
        return;
    };
    let mut bundle = InlistBundle::from_file_in_case_dir_with_options(
        &case_dir,
        "inlist_wd_stable_h_burn_header",
        InlistLoadOptions::default(),
    )
    .expect("load bundle");
    bundle.job.save_model_when_terminate = false;
    bundle.job.pgstar_flag = false;
    bundle.controls.output.max_num_profile_zones = -1;
    let mut extras_hooks = DefaultStarExtras;
    let mut model = init_or_update_model_from_bundle(
        &bundle,
        None,
        &mut extras_hooks,
    )
    .expect("init wd_stable_h_burn");
    assert!(model.controls.v_flag);
    for _ in 0..3 {
        let op_split = model.controls.op_split_burn;
        let _rep = star_evolve_step(&mut model, true, op_split, true)
            .expect("evolve step");
    }
    assert_eq!(model.model_number, 3);
    assert_eq!(model.nz, 641);
    let zones: [usize; 5] = [1, 161, 321, 481, 641];
    let expected: [f64; 5] = [
        -5.299_861_334_870_945e-12,
        1.108_567_428_281_099_8e-14,
        3.488_722_486_293_371e-16,
        -3.850_037_336_834_997_6e-18,
        1.561_143_328_124_018_1e-19,
    ];
    let extras = ProfileEvalExtras::default();
    for (idx, &z) in zones.iter().enumerate() {
        let got =
            star_get_profile_output(&model, "grav_eff", z, &extras, &[], &[])
                .expect("grav_eff");
        let ulp = got.to_bits().abs_diff(expected[idx].to_bits());
        println!(
            "zone={z:>3} grav_eff={got:.16e} exp={:.16e} ulp={ulp}",
            expected[idx]
        );
        assert_eq!(got.to_bits(), expected[idx].to_bits(), "zone {z} ulp={ulp}");
    }
}
