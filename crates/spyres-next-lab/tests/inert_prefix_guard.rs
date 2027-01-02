// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression guards for inert prefix lists across `&controls`, `&star_job`,
//! `&eos`, `&kap`, and `&binary_controls` / `&binary_job` (`#2489`).
//!
//! Ensures no broad prefix (such as the removed `"extra_"`) can silently
//! swallow a MESA `26.04.1` physics control into `Class::Inert`.

use std::collections::BTreeSet;
use std::path::PathBuf;

use spyres_next_lab::binary_inlist::parse_binary_inlist_file;
use spyres_next_lab::intake::{
    read, start, CaseConfig, Class, EOS_KAP_INCLUDE_KEYS, INERT_PREFIXES,
    PRE_MS_MAPPED_KEYS, PRE_MS_RADIATIVE_CORE_THRESHOLDS,
};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

struct TempDir {
    dir: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_inert_guard_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        Self { dir }
    }

    fn write(&self, name: &str, body: &str) -> PathBuf {
        let p = self.dir.join(name);
        std::fs::write(&p, body).expect("write temp inlist");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn find_class<'a>(cfg: &'a CaseConfig, group: &str, name: &str) -> &'a Class {
    &cfg.report
        .lines
        .iter()
        .find(|l| l.group == group && l.name == name)
        .unwrap_or_else(|| panic!("missing line for &{group} {name}"))
        .class
}

fn write_star_case(
    tmp: &TempDir,
    file: &str,
    star_job: &str,
    eos: &str,
    kap: &str,
    controls: &str,
) -> PathBuf {
    tmp.write(
        file,
        &format!(
            "&star_job\n{star_job}/\n\
             &eos\n{eos}/\n\
             &kap\n  Zbase = 0.02\n{kap}/\n\
             &controls\n{controls}/\n"
        ),
    )
}

/// Reviewed explicit set of every MESA `26.04.1` `&controls` key matched by
/// [`INERT_PREFIXES`].
///
/// Every entry is pure output, terminal, warning, or include metadata except
/// `report_max_infall_inside_fe_core`, which `intake::infall::classify`
/// intercepts and honours before `INERT_PREFIXES` runs.
const REVIEWED_CONTROLS_INERT_PREFIX_KEYS: &[&str] = &[
    "do_history_file",
    "extra_controls_inlist_name",
    "extra_terminal_output_file",
    "history_interval",
    "log_directory",
    "max_num_profile_models",
    "num_trace_history_values",
    "photo_digits",
    "photo_directory",
    "photo_interval",
    "profile_data_header_suffix",
    "profile_data_prefix",
    "profile_data_suffix",
    "profile_dbl_format",
    "profile_header_include_sys_details",
    "profile_int_format",
    "profile_interval",
    "profile_model",
    "profile_txt_format",
    "read_extra_controls_inlist",
    "report_bad_negative_xa",
    "report_dt_hard_limit_retries",
    "report_ierr",
    "report_max_infall_inside_fe_core",
    "report_min_dr_div_cs",
    "report_min_rcond_from_dgesxv",
    "report_solver_dt_info",
    "report_solver_progress",
    "save_controls_namelist",
    "show_diffusion_info",
    "show_diffusion_substep_info",
    "show_diffusion_timing",
    "show_mesh_changes",
    "star_history_dbl_format",
    "star_history_header_name",
    "star_history_int_format",
    "star_history_name",
    "star_history_txt_format",
    "terminal_interval",
    "terminal_show_age_units",
    "terminal_show_log_age",
    "terminal_show_log_dt",
    "terminal_show_timestep_units",
    "trace_history_value_name",
    "warn_when_get_a_bad_eos_result",
    "warn_when_large_rel_run_e_err",
    "warn_when_large_virial_thm_rel_err",
    "write_controls_info_with_profile",
    "write_header_frequency",
    "write_model_with_profile",
    "write_profiles_flag",
    "write_pulse_data_with_profile",
];

/// Reviewed explicit set of every MESA `26.04.1` `&star_job` key matched by
/// [`INERT_PREFIXES`].
///
/// Every entry is pure output, terminal, plotting, or include metadata except
/// `save_model_{filename,number,when_terminate}`, which `save_model_controls`
/// intercepts and honours when active before `INERT_PREFIXES` runs.
const REVIEWED_STAR_JOB_INERT_PREFIX_KEYS: &[&str] = &[
    "echo_at_end",
    "echo_at_start",
    "extra_star_job_inlist_name",
    "filename_for_profile_when_terminate",
    "first_model_for_timing",
    "history_columns_file",
    "pause_before_terminate",
    "pgstar_flag",
    "profile_columns_file",
    "profile_model_number",
    "profile_starting_model",
    "read_extra_star_job_inlist",
    "report_cell_for_xm",
    "report_garbage_collection",
    "report_mass_not_fe56",
    "report_retries",
    "save_model_filename",
    "save_model_number",
    "save_model_when_terminate",
    "save_pgstar_files_when_terminate",
    "save_photo_filename",
    "save_photo_number",
    "save_photo_when_terminate",
    "save_pulse_data_filename",
    "save_pulse_data_for_model_number",
    "save_pulse_data_when_terminate",
    "save_star_job_namelist",
    "show_eqns_and_vars_names",
    "show_log_description_at_start",
    "show_net_reactions_info",
    "show_net_species_info",
    "show_retry_counts_when_terminate",
    "show_timestep_limit_counts_when_terminate",
    "write_profile_when_terminate",
];

#[test]
fn inert_prefixes_match_only_reviewed_mesa_26_4_1_names() {
    assert!(
        !INERT_PREFIXES.contains(&"extra_"),
        "broad \"extra_\" prefix must never return to INERT_PREFIXES"
    );

    let types = read::member_types();

    // 1. &controls and &star_job against INERT_PREFIXES.
    let matched_in = |group: &str| -> BTreeSet<String> {
        types
            .keys()
            .filter(|(g, _)| g == group)
            .map(|(_, n)| n.clone())
            .filter(|n| INERT_PREFIXES.iter().any(|p| n.starts_with(p)))
            .collect()
    };

    let controls_got = matched_in("controls");
    let controls_want: BTreeSet<String> = REVIEWED_CONTROLS_INERT_PREFIX_KEYS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(
        controls_got, controls_want,
        "&controls INERT_PREFIXES coverage drifted from reviewed list"
    );
    assert!(
        !controls_got.contains("extra_power_source"),
        "&controls extra_power_source must not match INERT_PREFIXES"
    );

    let star_job_got = matched_in("star_job");
    let star_job_want: BTreeSet<String> = REVIEWED_STAR_JOB_INERT_PREFIX_KEYS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(
        star_job_got, star_job_want,
        "&star_job INERT_PREFIXES coverage drifted from reviewed list"
    );
    assert!(
        !star_job_got.contains("extra_mass_retained_by_remove_h_env"),
        "&star_job extra_mass_retained_by_remove_h_env must not match \
         INERT_PREFIXES"
    );

    // 2. &eos and &kap exact include keys against MESA 26.04.1 inventory.
    let eos_got: BTreeSet<String> = types
        .keys()
        .filter(|(g, n)| {
            g == "eos" && EOS_KAP_INCLUDE_KEYS.contains(&("eos", n.as_str()))
        })
        .map(|(_, n)| n.clone())
        .collect();
    let eos_want: BTreeSet<String> =
        ["extra_eos_inlist_name", "read_extra_eos_inlist"]
            .into_iter()
            .map(str::to_owned)
            .collect();
    assert_eq!(eos_got, eos_want);

    let kap_got: BTreeSet<String> = types
        .keys()
        .filter(|(g, n)| {
            g == "kap" && EOS_KAP_INCLUDE_KEYS.contains(&("kap", n.as_str()))
        })
        .map(|(_, n)| n.clone())
        .collect();
    let kap_want: BTreeSet<String> =
        ["extra_kap_inlist_name", "read_extra_kap_inlist"]
            .into_iter()
            .map(str::to_owned)
            .collect();
    assert_eq!(kap_got, kap_want);

    for &(group, name) in EOS_KAP_INCLUDE_KEYS {
        assert!(
            types.contains_key(&(group.to_owned(), name.to_owned())),
            "EOS_KAP_INCLUDE_KEYS entry &{group} {name} not in MESA 26.04.1"
        );
    }

    // 3. &binary_controls and &binary_job: verify the exact include keys and
    //    that binary_inlist fails closed on all unimplemented extra_* keys.
    let bc_keys = spyres_schema::upstream_section_keys("binary_controls")
        .expect("upstream binary_controls keys");
    let bj_keys = spyres_schema::upstream_section_keys("binary_job")
        .expect("upstream binary_job keys");

    let bc_extra: BTreeSet<&str> = bc_keys
        .iter()
        .copied()
        .filter(|k| k.starts_with("read_extra_") || k.starts_with("extra_"))
        .collect();
    let bc_extra_want: BTreeSet<&str> = [
        "extra_binary_controls_inlist_name",
        "extra_binary_terminal_output_file",
        "read_extra_binary_controls_inlist",
    ]
    .into_iter()
    .collect();
    assert_eq!(bc_extra, bc_extra_want);

    let bj_extra: BTreeSet<&str> = bj_keys
        .iter()
        .copied()
        .filter(|k| k.starts_with("read_extra_") || k.starts_with("extra_"))
        .collect();
    let bj_extra_want: BTreeSet<&str> = [
        "extra_binary_job_inlist_name",
        "read_extra_binary_job_inlist",
    ]
    .into_iter()
    .collect();
    assert_eq!(bj_extra, bj_extra_want);

    // Confirm binary_inlist rejects unimplemented extra/physics keys loudly.
    let tmp = TempDir::new("binary_extra");
    for (label, line) in [
        ("term", "extra_binary_terminal_output_file = 'out.log'"),
        ("edot", "use_other_extra_edot = .true."),
        ("jdot", "use_other_extra_jdot = .true."),
        ("col", "col_depth_for_eps_extra = 1.0d0"),
    ] {
        let p = tmp.write(
            &format!("inlist_{label}"),
            &format!("&binary_job\n/\n&binary_controls\n  {line}\n/\n"),
        );
        let err = parse_binary_inlist_file(&p)
            .expect_err("unimplemented binary key must fail closed");
        assert!(
            err.contains("unsupported or unknown &binary_controls key"),
            "{label}: unexpected error {err}"
        );
    }
}

#[test]
fn extra_power_source_refused_when_nonzero_and_at_default_when_zero() {
    let tmp = TempDir::new("extra_power");
    let mesa = inputs();

    // Positive nonzero extra_power_source must be refused by read + from_inlists.
    let pos = write_star_case(
        &tmp,
        "inlist_pos",
        "",
        "",
        "",
        "  extra_power_source = 1.0d3\n",
    );
    let c_pos = CaseConfig::read(&pos, &mesa).expect("read pos");
    assert!(
        matches!(
            find_class(&c_pos, "controls", "extra_power_source"),
            Class::Refused { key, .. } if key == "extra_power_source"
        ),
        "nonzero extra_power_source must be Refused, got {:?}",
        find_class(&c_pos, "controls", "extra_power_source")
    );
    assert!(c_pos.report.refused_keys().contains("extra_power_source"));
    let err = CaseConfig::from_inlists(&pos, &mesa, &[])
        .expect_err("from_inlists must reject nonzero extra_power_source")
        .to_string();
    assert!(err.contains("extra_power_source"), "{err}");

    // Negative nonzero extra_power_source must also be refused.
    let neg = write_star_case(
        &tmp,
        "inlist_neg",
        "",
        "",
        "",
        "  extra_power_source = -2.5d0\n",
    );
    let c_neg = CaseConfig::read(&neg, &mesa).expect("read neg");
    assert!(
        matches!(
            find_class(&c_neg, "controls", "extra_power_source"),
            Class::Refused { key, .. } if key == "extra_power_source"
        ),
        "negative extra_power_source must be Refused, got {:?}",
        find_class(&c_neg, "controls", "extra_power_source")
    );

    // Explicit zero (MESA default 0) is Class::AtDefault, not Refused or Inert.
    let zero = write_star_case(
        &tmp,
        "inlist_zero",
        "  extra_star_job_inlist_name(1) = 'unused_job'\n",
        "  extra_eos_inlist_name(1) = 'unused_eos'\n",
        "  extra_kap_inlist_name(1) = 'unused_kap'\n",
        "  extra_power_source = 0.0d0\n\
         \x20 extra_terminal_output_file = 'out.log'\n\
         \x20 extra_controls_inlist_name(1) = 'unused_ctrl'\n",
    );
    let c_zero = CaseConfig::read(&zero, &mesa).expect("read zero");
    assert!(
        matches!(
            find_class(&c_zero, "controls", "extra_power_source"),
            Class::AtDefault(_)
        ),
        "extra_power_source = 0.0d0 must be AtDefault, got {:?}",
        find_class(&c_zero, "controls", "extra_power_source")
    );
    assert!(!c_zero.report.refused_keys().contains("extra_power_source"));

    // Exact extra_* output and include directives stay Class::Inert.
    for (group, name) in [
        ("controls", "extra_terminal_output_file"),
        ("controls", "extra_controls_inlist_name(1)"),
        ("star_job", "extra_star_job_inlist_name(1)"),
        ("eos", "extra_eos_inlist_name(1)"),
        ("kap", "extra_kap_inlist_name(1)"),
    ] {
        assert!(
            matches!(find_class(&c_zero, group, name), Class::Inert(_)),
            "&{group} {name} must stay Inert, got {:?}",
            find_class(&c_zero, group, name)
        );
    }
}

#[test]
fn extra_mass_retained_by_remove_h_env_reaches_start_only_and_stays_honoured() {
    let tmp = TempDir::new("remove_h_env");
    let mesa = inputs();
    let header = write_star_case(
        &tmp,
        "inlist_sdb",
        "  load_saved_model = .true.\n\
         \x20 load_model_filename = 'm.mod'\n\
         \x20 relax_initial_mass_to_remove_H_env = .true.\n\
         \x20 extra_mass_retained_by_remove_H_env = 1.2d-2\n\
         \x20 lg_max_abs_mdot = -1.0\n",
        "",
        "",
        "",
    );
    let cfg = CaseConfig::read(&header, &mesa).expect("read sdb");
    let cls =
        find_class(&cfg, "star_job", "extra_mass_retained_by_remove_h_env");
    assert!(
        matches!(cls, Class::Borrowed(_)),
        "extra_mass_retained_by_remove_h_env must reach START_ONLY \
         (Class::Borrowed), got {cls:?}"
    );
    assert!(!cfg
        .report
        .refused_keys()
        .contains("extra_mass_retained_by_remove_h_env"));

    let spec = start::parse_saved_mod(&header, &cfg.report)
        .expect("parse_saved_mod")
        .expect("saved mod spec");
    let rm = spec.relax_mass.expect("relax_mass spec");
    let got = rm.remove_h_env_extra.expect("remove_h_env_extra");
    assert!(
        (got - 1.2e-2).abs() < 1.0e-15,
        "expected extra_mass_retained_by_remove_h_env = 1.2e-2, got {got}"
    );
}

#[test]
fn no_dedt_form_during_relax_refused_when_false_and_inert_at_default() {
    let tmp = TempDir::new("no_dedt_relax");
    let mesa = inputs();

    let def = write_star_case(
        &tmp,
        "inlist_true",
        "",
        "",
        "",
        "  no_dedt_form_during_relax = .true.\n",
    );
    let c_def = CaseConfig::read(&def, &mesa).expect("read true");
    assert!(
        matches!(
            find_class(&c_def, "controls", "no_dedt_form_during_relax"),
            Class::Inert(_)
        ),
        "default .true. must stay Inert, got {:?}",
        find_class(&c_def, "controls", "no_dedt_form_during_relax")
    );
    assert!(!c_def
        .report
        .refused_keys()
        .contains("no_dedt_form_during_relax"));

    let off = write_star_case(
        &tmp,
        "inlist_false",
        "",
        "",
        "",
        "  no_dedt_form_during_relax = .false.\n",
    );
    let c_off = CaseConfig::read(&off, &mesa).expect("read false");
    assert!(
        matches!(
            find_class(&c_off, "controls", "no_dedt_form_during_relax"),
            Class::Refused { key, .. } if key == "no_dedt_form_during_relax"
        ),
        "no_dedt_form_during_relax = .false. must be Refused, got {:?}",
        find_class(&c_off, "controls", "no_dedt_form_during_relax")
    );
    assert!(c_off
        .report
        .refused_keys()
        .contains("no_dedt_form_during_relax"));
    let err = CaseConfig::from_inlists(&off, &mesa, &[])
        .expect_err(
            "from_inlists must reject no_dedt_form_during_relax=.false.",
        )
        .to_string();
    assert!(err.contains("no_dedt_form_during_relax"), "{err}");
}

#[test]
fn pre_ms_radiative_core_thresholds_partition_and_guard() {
    let types = read::member_types();
    let all_pre_ms: BTreeSet<String> = types
        .keys()
        .filter(|(g, n)| g == "star_job" && n.starts_with("pre_ms_"))
        .map(|(_, n)| n.clone())
        .collect();
    let mapped: BTreeSet<String> =
        PRE_MS_MAPPED_KEYS.iter().map(|s| (*s).to_owned()).collect();
    let thresh: BTreeSet<String> = PRE_MS_RADIATIVE_CORE_THRESHOLDS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert!(mapped.is_disjoint(&thresh));
    let union: BTreeSet<String> = mapped.union(&thresh).cloned().collect();
    assert_eq!(
        union, all_pre_ms,
        "PRE_MS_MAPPED_KEYS U PRE_MS_RADIATIVE_CORE_THRESHOLDS must cover \
         every MESA 26.04.1 &star_job pre_ms_* key"
    );

    let tmp = TempDir::new("pre_ms_rad_core");
    let mesa = inputs();

    // 1. Active pre-MS with radiative-core relax on + non-default threshold:
    //    must be Refused (read + from_inlists).
    let active_custom = write_star_case(
        &tmp,
        "inlist_active_custom",
        "  create_pre_main_sequence_model = .true.\n\
         \x20 pre_ms_relax_to_start_radiative_core = .true.\n\
         \x20 pre_ms_check_radiative_core_Lnuc_div_L_limit = 1.0d-6\n\
         \x20 pre_ms_min_steps_before_check_radiative_core = 20\n",
        "",
        "",
        "",
    );
    let c_act = CaseConfig::read(&active_custom, &mesa).expect("read active");
    for k in [
        "pre_ms_check_radiative_core_lnuc_div_l_limit",
        "pre_ms_min_steps_before_check_radiative_core",
    ] {
        assert!(
            matches!(
                find_class(&c_act, "star_job", k),
                Class::Refused { key, .. } if key == k
            ),
            "active non-default {k} must be Refused, got {:?}",
            find_class(&c_act, "star_job", k)
        );
        assert!(c_act.report.refused_keys().contains(k));
    }
    let err = CaseConfig::from_inlists(&active_custom, &mesa, &[])
        .expect_err("from_inlists must reject custom pre_ms rad-core threshold")
        .to_string();
    assert!(
        err.contains("pre_ms_check_radiative_core_lnuc_div_l_limit"),
        "{err}"
    );

    // 2. Active pre-MS with radiative-core relax on + MESA defaults:
    //    remains Class::Borrowed (not refused).
    let active_def = write_star_case(
        &tmp,
        "inlist_active_def",
        "  create_pre_main_sequence_model = .true.\n\
         \x20 pre_ms_relax_to_start_radiative_core = .true.\n\
         \x20 pre_ms_check_radiative_core_Lnuc_div_L_limit = 0.1d0\n\
         \x20 pre_ms_check_radiative_core_min_mass = 0.3d0\n",
        "",
        "",
        "",
    );
    let c_def = CaseConfig::read(&active_def, &mesa).expect("read active def");
    for k in PRE_MS_RADIATIVE_CORE_THRESHOLDS {
        assert!(
            matches!(find_class(&c_def, "star_job", k), Class::Borrowed(_)),
            "default active {k} must stay Borrowed, got {:?}",
            find_class(&c_def, "star_job", k)
        );
        assert!(!c_def.report.refused_keys().contains(*k));
    }

    // 3. Starspots pattern: pre_ms_relax_to_start_radiative_core = .false.
    //    with non-default Lnuc_div_L_limit = 1d-6 -> Class::Inert (not refused).
    let inactive = write_star_case(
        &tmp,
        "inlist_starspots_like",
        "  create_pre_main_sequence_model = .true.\n\
         \x20 pre_ms_relax_to_start_radiative_core = .false.\n\
         \x20 pre_ms_check_radiative_core_min_mass = 0.3d0\n\
         \x20 pre_ms_check_radiative_core_Lnuc_div_L_limit = 1.0d-6\n",
        "",
        "",
        "",
    );
    let c_off = CaseConfig::read(&inactive, &mesa).expect("read inactive");
    for k in PRE_MS_RADIATIVE_CORE_THRESHOLDS {
        assert!(
            matches!(find_class(&c_off, "star_job", k), Class::Inert(_)),
            "inactive {k} (starspots pattern) must be Inert, got {:?}",
            find_class(&c_off, "star_job", k)
        );
        assert!(!c_off.report.refused_keys().contains(*k));
    }
}

#[test]
fn zams_and_pre_ms_starts_reject_relax_z_y_and_mass_scale() {
    let tmp = TempDir::new("relax_non_mod");
    let mesa = inputs();

    for (key, extra) in [
        ("relax_z", "  relax_z = .true.\n  new_Z = 0.01\n"),
        ("relax_y", "  relax_y = .true.\n  new_Y = 0.28\n"),
        (
            "relax_mass_scale",
            "  relax_mass_scale = .true.\n  new_mass = 0.8\n",
        ),
    ] {
        // Default ZAMS start must fail closed on relax_z / relax_y /
        // relax_mass_scale (START_ONLY keys are handled only on STAR_START=mod).
        let zams_h = write_star_case(
            &tmp,
            &format!("inlist_zams_{key}"),
            extra,
            "",
            "",
            "  initial_mass = 1.0\n  initial_z = 0.02\n",
        );
        let zams_cfg = CaseConfig::read(&zams_h, &mesa).expect("read zams");
        let err =
            start::validate_zams_start(&zams_h, &zams_cfg.report, None, &mesa)
                .expect_err("zams start must reject unsupported relax switch");
        assert!(err.contains(key), "zams {key}: {err}");

        // Pre-MS live production path (`CaseConfig::pre_ms_start()` ->
        // `parse_pre_ms_start_request`) and `validate_pre_ms_start` must both
        // fail closed on all three switches.
        let prems_h = write_star_case(
            &tmp,
            &format!("inlist_prems_{key}"),
            &format!("  create_pre_main_sequence_model = .true.\n{extra}"),
            "",
            "",
            "  initial_mass = 1.0\n  initial_z = 0.02\n",
        );
        let prems_cfg = CaseConfig::read(&prems_h, &mesa).expect("read prems");
        let err_live = prems_cfg
            .pre_ms_start()
            .expect_err("live pre_ms_start must reject unsupported relax");
        assert!(err_live.contains(key), "live pre-MS {key}: {err_live}");
        let err =
            start::validate_pre_ms_start(&prems_cfg.report, &prems_cfg.config)
                .expect_err(
                    "pre-MS start must reject unsupported relax switch",
                );
        assert!(err.contains(key), "pre-MS {key}: {err}");
    }

    // Live `pre_ms_start()` must also reject `relax_initial_*` and `change_z`.
    for (key, extra) in [
        (
            "relax_initial_mass",
            "  relax_initial_mass = .true.\n  new_mass = 0.8\n",
        ),
        ("change_z", "  change_z = .true.\n  new_Z = 0.01\n"),
    ] {
        let prems_h = write_star_case(
            &tmp,
            &format!("inlist_prems_live_{key}"),
            &format!("  create_pre_main_sequence_model = .true.\n{extra}"),
            "",
            "",
            "  initial_mass = 1.0\n  initial_z = 0.02\n",
        );
        let prems_cfg = CaseConfig::read(&prems_h, &mesa).expect("read prems");
        let err_live = prems_cfg
            .pre_ms_start()
            .expect_err("live pre_ms_start must reject START_ONLY gate");
        assert!(err_live.contains(key), "live pre-MS {key}: {err_live}");
    }

    // STAR_START=mod continues to parse relax_z / relax_y / relax_mass_scale.
    let mod_h = write_star_case(
        &tmp,
        "inlist_mod_relax",
        "  load_saved_model = .true.\n\
         \x20 load_model_filename = 'm.mod'\n\
         \x20 relax_z = .true.\n\
         \x20 new_Z = 0.01\n\
         \x20 relax_y = .true.\n\
         \x20 new_Y = 0.28\n\
         \x20 relax_mass_scale = .true.\n\
         \x20 new_mass = 0.8\n",
        "",
        "",
        "",
    );
    let mod_cfg = CaseConfig::read(&mod_h, &mesa).expect("read mod");
    let spec = start::parse_saved_mod(&mod_h, &mod_cfg.report)
        .expect("parse_saved_mod")
        .expect("saved mod spec");
    assert!(spec.relax_z.is_some());
    assert!(spec.relax_y.is_some());
    assert!(spec.relax_mass_scale.is_some());
}

#[test]
fn create_initial_model_rejects_unsupported_start_only_relax_switches() {
    let tmp = TempDir::new("init_model_relax");
    let mesa = inputs();

    let base_job = "  create_initial_model = .true.\n\
                    \x20 mass_in_gm_for_create_initial_model = 1.9892d31\n\
                    \x20 radius_in_cm_for_create_initial_model = 3.5d10\n";

    // Clean create_initial_model without relax switches succeeds.
    let ok_h = write_star_case(
        &tmp,
        "inlist_init_ok",
        base_job,
        "",
        "",
        "  initial_z = 0.02\n",
    );
    let ok_cfg = CaseConfig::read(&ok_h, &mesa).expect("read init ok");
    let parsed = ok_cfg
        .initial_model_start()
        .expect("clean create_initial_model must pass");
    assert!(parsed.is_some());

    // Any START_ONLY relax switch set alongside create_initial_model must fail.
    for (key, extra) in [
        (
            "relax_initial_mass",
            "  relax_initial_mass = .true.\n  new_mass = 0.02\n",
        ),
        ("relax_z", "  relax_z = .true.\n  new_Z = 0.01\n"),
        (
            "relax_initial_composition",
            "  relax_initial_composition = .true.\n",
        ),
    ] {
        let bad_h = write_star_case(
            &tmp,
            &format!("inlist_init_{key}"),
            &format!("{base_job}{extra}"),
            "",
            "",
            "  initial_z = 0.02\n",
        );
        let bad_cfg = CaseConfig::read(&bad_h, &mesa).expect("read init bad");
        let err = bad_cfg
            .initial_model_start()
            .expect_err("create_initial_model must reject relax switches");
        assert!(err.contains(key), "create_initial_model {key}: {err}");
    }
}

#[test]
fn rsp_start_rejects_unsupported_start_only_relax_switches() {
    let tmp = TempDir::new("rsp_start_relax");
    let mesa = inputs();

    let base_job = "  create_RSP_model = .true.\n";
    let base_ctrl = "  RSP_mass = 4.165d0\n\
                     \x20 RSP_Teff = 6050d0\n\
                     \x20 RSP_L = 1438.8d0\n\
                     \x20 RSP_X = 0.73d0\n\
                     \x20 RSP_Z = 0.007d0\n";

    // Clean RSP start without relax switches succeeds.
    let ok_h = write_star_case(
        &tmp,
        "inlist_rsp_ok",
        base_job,
        "",
        "  Zbase = 0.007\n",
        base_ctrl,
    );
    let ok_cfg = CaseConfig::read(&ok_h, &mesa).expect("read rsp ok");
    let parsed = start::parse_rsp_start(&ok_cfg.report, None)
        .expect("clean create_RSP_model must pass");
    assert!(parsed.is_some());

    // Any START_ONLY relax or change_z switch alongside RSP must fail closed.
    for (key, extra) in [
        ("relax_z", "  relax_z = .true.\n  new_Z = 0.01\n"),
        (
            "relax_initial_mass",
            "  relax_initial_mass = .true.\n  new_mass = 4.0\n",
        ),
        ("change_z", "  change_z = .true.\n  new_Z = 0.01\n"),
    ] {
        let bad_h = write_star_case(
            &tmp,
            &format!("inlist_rsp_{key}"),
            &format!("{base_job}{extra}"),
            "",
            "  Zbase = 0.007\n",
            base_ctrl,
        );
        let bad_cfg = CaseConfig::read(&bad_h, &mesa).expect("read rsp bad");
        let err = start::parse_rsp_start(&bad_cfg.report, None)
            .expect_err("RSP start must reject START_ONLY relax/change_z");
        assert!(err.contains(key), "RSP {key}: {err}");
    }
}
