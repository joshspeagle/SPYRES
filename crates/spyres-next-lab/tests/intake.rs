// SPDX-License-Identifier: GPL-3.0-or-later
//! Case intake (`#2225`): the classes of the controls of real MESA
//! `26.4.1` cases, read from the test-inputs bundle, and the reader's
//! refusals on small inlists written here.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use spyres_next_lab::intake::{read, table_names, CaseConfig, NAMED};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn header(case: &str, file: &str) -> PathBuf {
    inputs().join("star/test_suite").join(case).join(file)
}

fn keys(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

/// The central limits of a configuration's stop table, as
/// `"<control>(j) <species> <limit>"`, every species placed.
fn central(cfg: &spyres_next_star::StarConfig) -> Vec<String> {
    let mut s = cfg.stops.clone();
    s.resolve(|n| Some(usize::from(n == "h1")));
    s.conditions()
        .iter()
        .filter(|c| c.name.starts_with("xa_central"))
        .map(|c| format!("{} {}", c.name, c.limit))
        .collect()
}

/// What `timing` asks for that the engine does not do today (the
/// allowance names, `#2225`). A change here is a change in what the
/// engine does, and says which.
const TIMING_MISSING: &[&str] = &[];

#[test]
fn c13_pocket_wind_keys_are_honoured_with_blocker_and_blend() {
    let c = CaseConfig::read(
        &header("c13_pocket", "inlist_c13_pocket_header"),
        &inputs(),
    )
    .unwrap();
    let w = &c.config.winds;
    assert_eq!(
        w.cool_wind_rgb_scheme,
        spyres_next_star::winds::WindScheme::Reimers
    );
    assert_eq!(w.reimers_scaling_factor, 0.5);
    assert_eq!(
        w.cool_wind_agb_scheme,
        spyres_next_star::winds::WindScheme::Blocker
    );
    assert_eq!(w.blocker_scaling_factor, 0.05);
    assert_eq!(w.rgb_to_agb_wind_switch, 1e-4);
    assert_eq!(w.cool_wind_full_on_t, 8.0e3);
    assert_eq!(w.hot_wind_full_on_t, 1.2e4);
    let refused = c.report.refused_keys();
    // `c13_pocket` uses `energy_eqn_option = 'eps_grav'` (`LocalWork`), which
    // now carries the same `eps_mdot` term as `dedt`.
    assert!(!refused.contains("eps_mdot_factor"));
    assert_eq!(c.config.eps_mdot_factor, 1.0);
    assert_eq!(
        c.config.energy_form,
        spyres_next_star::physics::EnergyForm::LocalWork
    );
    assert!(!refused.contains("hot_wind_full_on_t"));
    assert!(!refused.contains("cool_wind_agb_scheme"));
    assert!(!c
        .config
        .not_reached
        .iter()
        .any(|g| g.control == "cool_wind_agb_scheme"));
}

#[test]
fn timing_without_allowance_lists_exactly_what_the_engine_lacks() {
    let orig = header("timing", "inlist_timing_header");
    let c = CaseConfig::read(&orig, &inputs()).unwrap();
    assert_eq!(c.report.refused_keys(), keys(TIMING_MISSING));

    // Copy into a temp `.../star/test_suite/timing/` dir with no env vars:
    // must STOP with CFG_REPLACEMENT_SAME_FILE and print the declare command.
    let tmp = std::env::temp_dir()
        .join(format!("spyres-timing-decl-{}", std::process::id()));
    let case_dir = tmp.join("star/test_suite/timing");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&case_dir).unwrap();
    for ent in std::fs::read_dir(orig.parent().unwrap()).unwrap().flatten() {
        let p = ent.path();
        if p.is_file() {
            std::fs::copy(&p, case_dir.join(p.file_name().unwrap())).unwrap();
        }
    }
    let orig_extras = orig.parent().unwrap().join("src/run_star_extras.f90");
    if orig_extras.is_file() {
        let src_dir = case_dir.join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::copy(&orig_extras, src_dir.join("run_star_extras.f90"))
            .unwrap();
    }
    let copied = case_dir.join("inlist_timing_header");
    let err = CaseConfig::from_inlists(&copied, &inputs(), &[])
        .expect_err("undeclared timing copy must stop")
        .to_string();
    assert!(
        err.contains(
            spyres_next_lab::intake::levels::FINDING_REPLACEMENT_SAME_FILE
        ),
        "{err}"
    );
    assert!(err.contains("spyres-lab declare-replacements"), "{err}");

    // Test explicit override without mutating process env, then copy as
    // `spyres_replacements.toml` inside the temp case dir for `from_inlists`.
    let decl_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/history_harness/replacements/star/timing.toml");
    let loaded =
        spyres_next_lab::intake::levels::load_case_replacement_declaration_with_override(
            &copied,
            Some(&decl_path),
            None,
        )
        .unwrap()
        .expect("loaded decl via explicit override");
    let decl_line =
        spyres_next_lab::intake::levels::format_declaration_line(&loaded);
    assert!(
        decl_line.contains("timing.toml")
            && decl_line
                .contains(&format!("({} entries)", loaded.entries.len())),
        "{decl_line}"
    );

    std::fs::copy(&decl_path, case_dir.join("spyres_replacements.toml"))
        .unwrap();
    let c_ok = CaseConfig::from_inlists(&copied, &inputs(), &[])
        .expect("timing passes with spyres_replacements.toml");
    let _ = std::fs::remove_dir_all(&tmp);

    assert!(
        c_ok.report.warnings.iter().any(|w| {
            w.contains("declared in") && w.contains("spyres_replacements.toml")
        }),
        "{:?}",
        c_ok.report.warnings
    );
    assert_eq!(c_ok.config.eps_mdot_factor, 1.0);
    assert_eq!(
        c_ok.config.wind_mass_rule,
        spyres_next_star::wind_mesh::WindMassRule::MesaThreeRegion
    );
}

#[test]
fn timing_with_its_allowance_takes_physics_step_rule_and_stops_from_the_case() {
    let h = header("timing", "inlist_timing_header");
    let policy = spyres_next_lab::intake::levels::Policy {
        accept_ids: [
            spyres_next_lab::intake::levels::FINDING_REPLACEMENT_SAME_FILE
                .to_owned(),
        ]
        .into_iter()
        .collect(),
        live_dangerously: false,
    };
    let c = CaseConfig::read(&h, &inputs())
        .unwrap()
        .judge_with_policy(&[], &policy)
        .unwrap();
    let cfg = &c.config;
    assert_eq!(cfg.conv.alpha, 1.89);
    assert_eq!(cfg.zbase, 0.02);
    assert_eq!(cfg.reimers_eta, 0.5);
    assert_eq!(cfg.eps_mdot_factor, 1.0);
    assert_eq!(
        cfg.wind_mass_rule,
        spyres_next_star::wind_mesh::WindMassRule::MesaThreeRegion
    );
    assert!(cfg.remesh && !cfg.remesh_once);
    // MESA's glitch removal at its defaults, no D floor, and
    // remove_small_D_limit under Schwarzschild (`#2225`, P3a).
    assert!(!cfg.remove_singletons);
    assert_eq!(
        cfg.glitches,
        Some(spyres_next_star::glitches::Glitches::default())
    );
    assert_eq!(cfg.min_d_mix, None);
    assert_eq!(cfg.conv.schwarzschild_small_d_limit, Some(1e-6));
    assert!(cfg.mesa_limits);
    assert_eq!(cfg.mesa_controls.max_years_for_timestep, 1e9);
    assert_eq!(c.stops.max_model_number, Some(500));
    assert_eq!(central(&cfg), ["xa_central_lower_limit(1) h1 0.5"]);
    assert!(!c.report.summary().contains("allowed missing &controls"));
    assert!(matches!(
        cfg.surface,
        spyres_next_star::surface::Surface::TTau(_)
    ));
    // Blocker AGB wind and hot/cool blend are honoured; only the four
    // remaining guards remain.
    assert_eq!(
        cfg.winds.cool_wind_agb_scheme,
        spyres_next_star::winds::WindScheme::Blocker
    );
    assert_eq!(cfg.winds.blocker_scaling_factor, 0.1);
    assert_eq!(cfg.winds.rgb_to_agb_wind_switch, 1e-4);
    assert_eq!(cfg.winds.cool_wind_full_on_t, 8.0e3);
    assert_eq!(cfg.winds.hot_wind_full_on_t, 1.2e4);
    let guards: Vec<&str> =
        cfg.not_reached.iter().map(|n| n.control.as_str()).collect();
    assert_eq!(guards, ["max_logt_for_net"]);
    // MESA's zone limit is held by the planner (its default, 8000).
    assert_eq!(cfg.mesh_max_allowed_nz, 8000);
    // A pattern is not a name.
    let mut allow: Vec<String> = Vec::new();
    let mut pattern: Vec<String> = allow
        .iter()
        .filter(|a| !a.starts_with("mesh_"))
        .cloned()
        .collect();
    pattern.push("mesh_*".to_owned());
    assert!(CaseConfig::from_inlists(&h, &inputs(), &pattern).is_err());
    // A name that nothing refuses is an error.
    allow.push("henyey_mlt_nu_param".to_owned());
    let e = CaseConfig::from_inlists(&h, &inputs(), &allow)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("henyey_mlt_nu_param: nothing in the case is refused"),
        "{e}"
    );
}

#[test]
fn the_mesa_defaults_of_one_point_three_msun_count() {
    // 1.3M sets neither MLT_option nor a wind: MESA's default TDC runs,
    // and with no wind the wind blend and eps_mdot are not refused.
    let c = CaseConfig::read(
        &header("1.3M_ms_high_Z", "inlist_1.3M_ms_high_Z_header"),
        &inputs(),
    )
    .unwrap();
    let want: Vec<&str> = vec![];
    assert_eq!(c.report.refused_keys(), keys(&want));
    // Its energy-error stop turns the energy check on.
    assert!(c.config.energy_check);
    assert!(matches!(
        c.config.conv.option,
        spyres_next_star::mlt::MltOption::Tdc(_)
    ));
    // Its Teff stop is in the stop table; the limits of the network, the
    // high-temperature mesh are not reached on the main sequence, and the
    // zone count is held by the planner.
    let names: Vec<&str> = c
        .config
        .stops
        .conditions()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, ["max_abs_rel_run_e_err", "teff_lower_limit"]);
    let guards: Vec<&str> = c
        .config
        .not_reached
        .iter()
        .map(|n| n.control.as_str())
        .collect();
    assert_eq!(guards, ["max_logt_for_net"]);
    assert_eq!(c.config.mesh_max_allowed_nz, 8000);
    assert_eq!(c.config.conv.alpha, 2.0);
    assert_eq!(c.config.zbase, 0.04);
    assert_eq!(c.config.reimers_eta, 0.0);
    assert_eq!(c.config.log_l_upper_limit, 0.7);
    assert!(central(&c.config).is_empty());
}

#[test]
fn every_name_the_rules_look_up_is_a_member_of_its_group() {
    let types = read::member_types();
    for (g, n) in NAMED {
        assert!(
            types.contains_key(&((*g).to_owned(), (*n).to_owned())),
            "&{g} {n}"
        );
    }
    for n in table_names() {
        assert!(
            types.contains_key(&("controls".to_owned(), n.to_owned())),
            "&controls {n}"
        );
    }
}

/// A scratch case directory with the given files; removed on drop.
struct Scratch(PathBuf, Vec<&'static str>);

impl Scratch {
    fn new(tag: &str, files: &[(&'static str, &str)]) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_intake_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (f, text) in files {
            std::fs::write(dir.join(f), text).unwrap();
        }
        Self(dir, files.iter().map(|f| f.0).collect())
    }
    fn path(&self, f: &str) -> PathBuf {
        self.0.join(f)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for f in &self.1 {
            let _ = std::fs::remove_file(self.0.join(f));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

fn read_controls(dir: &Path) -> Result<Vec<read::Entry>, String> {
    let mut absent = Vec::new();
    let got = read::read_group(
        &dir.join("head"),
        "controls",
        &read::member_types(),
        &mut absent,
    )
    .map_err(|e| e.to_string())?;
    assert!(absent.is_empty(), "&controls is never absent: {absent:?}");
    Ok(got)
}

fn read_kap(dir: &Path) -> (Vec<read::Entry>, Vec<String>) {
    let mut absent = Vec::new();
    let got = read::read_group(
        &dir.join("head"),
        "kap",
        &read::member_types(),
        &mut absent,
    )
    .unwrap();
    let names = absent
        .iter()
        .map(|f| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    (got, names)
}

#[test]
fn a_header_without_kap_sets_no_kap_control_as_in_mesa() {
    let s = Scratch::new(
        "nokap",
        &[("head", "&controls\n  mesh_delta_coeff = 1.0\n/\n")],
    );
    let (got, absent) = read_kap(&s.0);
    assert!(got.is_empty(), "{got:?}");
    assert_eq!(absent, ["head"]);
}

#[test]
fn an_extra_inlist_without_kap_keeps_the_outer_values_and_the_outer_flags() {
    // head sets a value and names extras 1 (no &kap) and 2. MESA returns
    // from the extra file before its own extra loop, so head's value
    // stands and head's slot 2 is still read afterwards.
    let s = Scratch::new(
        "nestkap",
        &[
            (
                "head",
                "&kap\n  kap_file_prefix = 'a09'\n  \
                 read_extra_kap_inlist(1) = .true.\n  \
                 extra_kap_inlist_name(1) = 'a'\n  \
                 read_extra_kap_inlist(2) = .true.\n  \
                 extra_kap_inlist_name(2) = 'b'\n/\n",
            ),
            ("a", "&controls\n  mesh_delta_coeff = 0.5\n/\n"),
            ("b", "&kap\n  zbase = 0.02\n/\n"),
        ],
    );
    let (got, absent) = read_kap(&s.0);
    assert_eq!(absent, ["a"]);
    let set: Vec<(String, String)> = got
        .iter()
        .filter(|e| !e.name.contains("extra_kap_inlist"))
        .map(|e| {
            (
                e.name.clone(),
                e.file.file_name().unwrap().to_string_lossy().into_owned(),
            )
        })
        .collect();
    assert_eq!(
        set,
        [
            ("kap_file_prefix".to_owned(), "head".to_owned()),
            ("zbase".to_owned(), "b".to_owned())
        ]
    );
}

#[test]
fn a_real_case_whose_extra_inlist_lacks_eos_reads_and_records_it() {
    let h = header("high_z", "inlist_zams_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    let eos: Vec<String> = c
        .report
        .absent
        .iter()
        .filter(|(g, _)| *g == "eos")
        .map(|(_, f)| f.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(eos, ["inlist_zams"]);
    assert!(
        c.report.summary().contains("without &eos: "),
        "{}",
        c.report.summary()
    );
}

#[test]
fn extra_inlists_follow_mesa_s_order_with_flags_held_between_files() {
    // head names extras 1 and 2; reading extra 1 (a) clears nothing of
    // slot 2, so a's own loop reads b; b is then not read a second time.
    let s = Scratch::new(
        "order",
        &[
            (
                "head",
                "&controls\n  read_extra_controls_inlist(1) = .true.\n  \
                 extra_controls_inlist_name(1) = 'a'\n  \
                 read_extra_controls_inlist(2) = .true.\n  \
                 extra_controls_inlist_name(2) = 'b'\n  mesh_delta_coeff = 1.0\n/\n",
            ),
            ("a", "&controls\n  mesh_delta_coeff = 0.5\n/\n"),
            ("b", "&controls\n  mesh_delta_coeff = 0.25\n/\n"),
        ],
    );
    let got = read_controls(&s.0).unwrap();
    let files: Vec<String> = got
        .iter()
        .filter(|e| e.name == "mesh_delta_coeff")
        .map(|e| e.file.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(files, ["head", "a", "b"]);
}

#[test]
fn the_reader_refuses_unknown_names_wrong_types_and_subscripted_scalars() {
    for (body, want) in [
        ("  mesh_delta_coeffs = 1.0\n", "not a member of &controls"),
        (
            "  max_model_number = 1.5\n",
            "wrong type, the control is Integer",
        ),
        (
            "  mesh_delta_coeff = .true.\n",
            "wrong type, the control is Real",
        ),
        ("  mesh_delta_coeff(1) = 1.0\n", "not an array"),
        ("  MLT_option = 4\n", "wrong type, the control is Character"),
    ] {
        let s =
            Scratch::new("bad", &[("head", &format!("&controls\n{body}/\n"))]);
        let e = read_controls(&s.0).unwrap_err();
        assert!(e.contains(want), "{body}: {e}");
    }
    // More than one value on a scalar, as a list or a repeat count.
    for body in [
        "  mesh_delta_coeff = 1.0, 2.0\n",
        "  mesh_delta_coeff = 2*1.0\n",
    ] {
        let s =
            Scratch::new("list", &[("head", &format!("&controls\n{body}/\n"))]);
        let e = read_controls(&s.0).unwrap_err();
        assert!(e.contains("more than one value"), "{body}: {e}");
    }
    // An integer is a valid real, as in Fortran.
    let s = Scratch::new(
        "int",
        &[("head", "&controls\n  mesh_delta_coeff = 1\n/\n")],
    );
    read_controls(&s.0).unwrap();
    // A file without the group's namelist is an error, as in MESA.
    let s = Scratch::new("none", &[("head", "&kap\n/\n")]);
    assert!(read_controls(&s.0)
        .unwrap_err()
        .contains("no &controls namelist"));
    let _ = s.path("head");
}

#[test]
fn a_ledoux_case_sets_the_criterion_and_its_smoothing_from_the_inlist() {
    let c = CaseConfig::read(
        &header("16M_predictive_mix", "inlist_16M_predictive_mix_header"),
        &inputs(),
    )
    .unwrap();
    assert!(matches!(
        c.config.conv.criterion,
        spyres_next_star::mlt::Criterion::Ledoux(_)
    ));
    let refused = c.report.refused_keys();
    for k in [
        "use_ledoux_criterion",
        "num_cells_for_smooth_gradl_composition_term",
        "threshold_for_smooth_gradl_composition_term",
        "num_cells_for_smooth_brunt_b",
        "threshold_for_smooth_brunt_b",
        "alpha_semiconvection",
        "thermohaline_coeff",
    ] {
        assert!(!refused.contains(k), "{k}: {refused:?}");
    }
    // 16M refuses nothing: its atmosphere, energy-error stop, burning
    // factors, centre and surface cell limits and predictive mixing set
    // are taken.
    let want: Vec<&str> = vec![];
    assert_eq!(refused, keys(&want));
    assert_eq!(c.config.predictive.sets.len(), 1);
}

#[test]
fn lists_repeat_counts_and_sections_set_every_element_they_name() {
    // `xa_function_weight` is an array of reals (`num_xa_function`).
    let s = Scratch::new(
        "arrays",
        &[(
            "head",
            "&controls\n  xa_function_weight = 1.0, 2.0, 3.0\n  \
             xa_function_param(4:5) = 0.5, 0.25\n  \
             xa_function_species(2:4) = 3*'he4'\n/\n",
        )],
    );
    let got = read_controls(&s.0).unwrap();
    let elems = |n: &str| -> Vec<(Option<usize>, String)> {
        got.iter()
            .filter(|e| e.name == n)
            .map(|e| (e.subscript, format!("{:?}", e.value)))
            .collect()
    };
    assert_eq!(
        elems("xa_function_weight"),
        [
            (Some(1), "Float(1.0)".to_owned()),
            (Some(2), "Float(2.0)".to_owned()),
            (Some(3), "Float(3.0)".to_owned()),
        ]
    );
    assert_eq!(
        elems("xa_function_param"),
        [
            (Some(4), "Float(0.5)".to_owned()),
            (Some(5), "Float(0.25)".to_owned()),
        ]
    );
    assert_eq!(elems("xa_function_species").len(), 3);
    // One value without a subscript sets element 1.
    let s = Scratch::new(
        "one",
        &[("head", "&controls\n  xa_function_weight = 7.0\n/\n")],
    );
    let got = read_controls(&s.0).unwrap();
    assert_eq!(got[0].subscript, None);
    let eff = read::Effective::new(&got);
    let w = &eff.set[&("controls".to_owned(), "xa_function_weight".to_owned())];
    assert_eq!(w.keys().copied().collect::<Vec<_>>(), [1]);
}

/// A scratch case of every group with `controls` in `&controls`.
fn scratch_case(tag: &str, controls: &str) -> Scratch {
    Scratch::new(
        tag,
        &[(
            "head",
            &format!(
                "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n{controls}/\n"
            ),
        )],
    )
}

#[test]
fn glitch_removal_and_the_min_d_mix_floor_come_from_the_inlist() {
    use spyres_next_star::glitches::{Glitches, MinDMix};
    let s = scratch_case(
        "glitch",
        "  min_convective_gap = 0.5\n  remove_embedded_semiconvection = .true.\n  \
         set_min_D_mix = .true.\n  min_D_mix = 1d4\n  \
         mass_upper_limit_for_min_D_mix = 5\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    // set_min_D_mix is also a control of MESA's dX timestep limit, whose
    // D_mix cut-off the limits now read.
    for (_, n) in NAMED.iter().filter(|(_, n)| {
        n.contains("gap")
            || n.contains("min_d_mix")
            || n.contains("glitch")
            || n.contains("dropout")
    }) {
        assert!(!refused.contains(*n), "{n}: {refused:?}");
    }
    assert!(!c.config.remove_singletons);
    assert_eq!(
        c.config.glitches,
        Some(Glitches {
            min_convective_gap: 0.5,
            remove_embedded_semiconvection: true,
            ..Glitches::default()
        })
    );
    assert_eq!(
        c.config.min_d_mix,
        Some(MinDMix {
            min_d_mix: 1e4,
            mass_upper_msun: 5.0,
            ..MinDMix::default()
        })
    );
    // Off by the switch, the stage controls are read and inactive.
    let s = scratch_case(
        "noglitch",
        "  remove_mixing_glitches = .false.\n  min_convective_gap = 0.5\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.glitches, None);
    assert!(!c.config.remove_singletons);
    // MESA's controls of the floor that the engine lacks are refused.
    let s = scratch_case("tmax", "  set_min_D_mix_below_Tmax = .true.\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(c.report.refused_keys().contains("set_min_d_mix_below_tmax"));
}

#[test]
fn wd_diffusion_takes_the_full_net_classes_and_its_min_dq() {
    let h = header("wd_diffusion", "inlist_wd_diff_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    let refused = c.report.refused_keys();
    for k in ["diffusion_use_full_net", "min_dq", "diffusion_use_caplan"] {
        assert!(!refused.contains(k), "{k} refused");
    }
    let d = c.config.diffusion.as_ref().expect("diffusion on");
    assert!(d.full_net);
    assert!(d.face.use_caplan);
    // Room for a class factor per species of any network MESA takes.
    assert_eq!(d.face.class_factor, vec![1.0; 100]);
    assert_eq!(c.config.mesh_min_dq, 1e-20);
    // Off, the classes are the case's and min_dq MESA's default.
    let s = scratch_case("classes", "  do_element_diffusion = .true.\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let d = c.config.diffusion.as_ref().expect("diffusion on");
    assert!(!d.full_net);
    assert_eq!(d.face.class_factor.len(), d.class_rep.len());
    assert_eq!(c.config.mesh_min_dq, 1e-14);
}

#[test]
fn diffusion_steps_hard_limit_sets_max_sub_calls_and_refuses_non_positive() {
    let s = scratch_case(
        "diff_steps_ok",
        "  do_element_diffusion = .true.\n  diffusion_steps_hard_limit = 400\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(!c
        .report
        .refused_keys()
        .contains("diffusion_steps_hard_limit"));
    let d = c.config.diffusion.as_ref().expect("diffusion on");
    assert_eq!(d.step.max_sub_calls, 400);
    let s_bad = scratch_case(
        "diff_steps_zero",
        "  do_element_diffusion = .true.\n  diffusion_steps_hard_limit = 0\n",
    );
    let c_bad = CaseConfig::read(&s_bad.path("head"), &inputs()).unwrap();
    assert!(c_bad
        .report
        .refused_keys()
        .contains("diffusion_steps_hard_limit"));
}

#[test]
fn max_dq_caps_the_remesher_and_one_below_min_dq_is_refused() {
    let h = header("15M_dynamo", "inlist_zams_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    assert!(!c.report.refused_keys().contains("max_dq"));
    assert_eq!(c.config.mesh_max_dq, 4e-3);
    let s = scratch_case("maxdq", "  max_dq = 1d-15\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(c.report.refused_keys().contains("max_dq"));
    assert_eq!(c.config.mesh_max_dq, 1e-2);
}

#[test]
fn stop_conditions_of_the_table_are_read_and_the_rest_refused() {
    let s = scratch_case(
        "stops1",
        "  xa_central_lower_limit_species(1) = 'he4'\n  \
         xa_central_lower_limit(1) = 1d-4\n  \
         xa_central_upper_limit_species(1) = 'c12'\n  \
         xa_central_upper_limit(1) = 0.05\n  \
         when_to_stop_rtol = 1d-3\n  when_to_stop_atol = 1d-5\n  \
         stop_near_zams = .true.\n  Lnuc_div_L_zams_limit = 0.95\n  \
         log_center_temp_lower_limit = 6d0\n  \
         power_he_burn_upper_limit = 10\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    // Every control is accepted; the scratch case has no extras file, which
    // is refused by its own name.
    assert_eq!(
        refused.iter().map(String::as_str).collect::<Vec<_>>(),
        ["run_star_extras"]
    );
    let st = &c.config.stops;
    assert_eq!((st.rtol, st.atol), (1e-3, 1e-5));
    let mut names: Vec<String> = st
        .conditions()
        .iter()
        .map(|c| format!("{} {}", c.name, c.limit))
        .collect();
    // MESA's order: the chain, then the central loops.
    assert_eq!(
        names,
        [
            "log_center_temp_lower_limit 6",
            "power_he_burn_upper_limit 10",
            "stop_near_zams 0.95"
        ]
    );
    names = central(&c.config);
    assert_eq!(
        names,
        [
            "xa_central_lower_limit(1) he4 0.0001",
            "xa_central_upper_limit(1) c12 0.05"
        ]
    );
    // A power limit cannot be measured on a try: with finite tolerances
    // the run refuses it.
    assert_eq!(st.redo_without_state(), ["power_he_burn_upper_limit"]);
    // Stops the engine does not apply stay refused, by name.
    let s = scratch_case(
        "stops2",
        "  xa_surface_lower_limit_species(1) = 'h1'\n  \
         xa_surface_lower_limit(1) = 0.1\n  fe_core_mass_limit = 1.5\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    for k in ["xa_surface_lower_limit", "fe_core_mass_limit"] {
        assert!(refused.contains(k), "{k}: {refused:?}");
    }
    assert!(c.config.stops.conditions().is_empty());
}

#[test]
fn species_mass_stops_and_the_wind_cap_are_taken() {
    // make_o_ne_wd's c_burn and o_ne_wd stages (inlist_c_burn:30-42,
    // inlist_o_ne_wd:29-30), in one scratch case.
    let s = scratch_case(
        "species_mass",
        "  star_species_mass_max_limit = 0.3d0\n  \
         star_species_mass_max_limit_iso = 'ne20'\n  \
         star_species_mass_min_limit = 1d-3\n  \
         star_species_mass_min_limit_iso = 'he4'\n  \
         cool_wind_AGB_scheme = 'Blocker'\n  \
         Blocker_scaling_factor = 0.1d0\n  max_wind = 1d0\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert_eq!(
        refused.iter().map(String::as_str).collect::<Vec<_>>(),
        ["run_star_extras"]
    );
    assert_eq!(c.config.winds.max_wind, 1.0);
    let mut st = c.config.stops.clone();
    st.resolve(|n| match n {
        "he4" => Some(2),
        "ne20" => Some(6),
        _ => None,
    });
    let names: Vec<String> = st
        .conditions()
        .iter()
        .map(|c| format!("{} {} {:?}", c.name, c.limit, c.quantity))
        .collect();
    assert_eq!(
        names,
        [
            "star_species_mass_min_limit he4 0.001 SpeciesMass(Some(2))",
            "star_species_mass_max_limit ne20 0.3 SpeciesMass(Some(6))",
        ]
    );
    // A species set without its limit is tested at the limit 0, as MESA.
    let s = scratch_case(
        "species_mass_iso",
        "  star_species_mass_max_limit_iso = 'c12'\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let mut st = c.config.stops.clone();
    st.resolve(|_| Some(3));
    assert_eq!(st.conditions().len(), 1);
    assert_eq!(st.conditions()[0].limit, 0.0);
}

/// `use_3a_fl87` reaches the run's network, and `gamma_center_limit` is
/// a stop of the table (`do_one_utils.f90:862`), as the white dwarf
/// cases set them.
#[test]
fn use_3a_fl87_and_the_central_gamma_stop_are_taken() {
    let s = Scratch::new(
        "fl87",
        &[(
            "head",
            "&star_job\n  use_3a_fl87 = .true.\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
             &controls\n  gamma_center_limit = 1000\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(!refused.contains("use_3a_fl87"), "{refused:?}");
    assert!(!refused.contains("gamma_center_limit"), "{refused:?}");
    assert!(c.config.use_3a_fl87);
    let names: Vec<&str> = c
        .config
        .stops
        .conditions()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, ["gamma_center_limit"]);
    let off = scratch_case("fl87off", "");
    let c = CaseConfig::read(&off.path("head"), &inputs()).unwrap();
    assert!(!c.config.use_3a_fl87);
}

#[test]
fn the_boundary_origin_says_whether_the_case_named_the_rule() {
    use spyres_next_star::recipe::BoundaryOrigin;
    let s = scratch_case("bdy0", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.boundary_origin, BoundaryOrigin::CaseDefault);
    let s = scratch_case("bdy1", "  predictive_mix(1) = .false.\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.boundary_origin, BoundaryOrigin::CaseRule);
    assert!(!c.config.predictive.is_on());
}

#[test]
fn mlt_option_tdc_by_default_reads_its_controls_and_refuses_what_it_lacks() {
    use spyres_next_star::mlt::MltOption;
    use spyres_next_star::tdc::TdcControls;
    // At MESA's defaults: the kernel's parameters, nothing refused.
    let s = scratch_case("tdc0", "  MLT_option = 'TDC'\n");
    let c = CaseConfig::read_with(&s.path("head"), &inputs(), true).unwrap();
    let alpha = c.config.conv.alpha;
    assert_eq!(
        c.config.conv.option,
        MltOption::Tdc(TdcControls::mesa(alpha))
    );
    let refused = c.report.refused_keys();
    assert!(!refused.iter().any(|k| k.contains("tdc")), "{refused:?}");
    // The case's own parameters are read.
    let s = scratch_case(
        "tdc1",
        "  MLT_option = 'TDC'\n  TDC_alpha_C = 0.5\n  include_mlt_corr_to_TDC = .false.\n",
    );
    let c = CaseConfig::read_with(&s.path("head"), &inputs(), true).unwrap();
    let MltOption::Tdc(k) = c.config.conv.option else {
        panic!("{:?}", c.config.conv.option)
    };
    assert_eq!((k.alpha_c, k.include_mlt_corr), (0.5, false));
    // Turbulent pressure in TDC, and cells forced non-turbulent, are not
    // implemented.
    let s = scratch_case(
        "tdc2",
        "  MLT_option = 'TDC'\n  TDC_alpha_Pt = 1d0\n  TDC_num_outermost_cells_forced_nonturbulent = 3\n",
    );
    let c = CaseConfig::read_with(&s.path("head"), &inputs(), true).unwrap();
    let refused = c.report.refused_keys();
    assert!(refused.contains("tdc_alpha_pt"), "{refused:?}");
    assert!(
        refused.contains("tdc_num_outermost_cells_forced_nonturbulent"),
        "{refused:?}"
    );
    // Cox is read; under Henyey the TDC controls are inert.
    let s = scratch_case("cox", "  MLT_option = 'Cox'\n  TDC_alpha_C = 0.5\n");
    let c = CaseConfig::read_with(&s.path("head"), &inputs(), true).unwrap();
    assert_eq!(c.config.conv.option, MltOption::Cox);
    assert!(!c.report.refused_keys().contains("tdc_alpha_c"));
    let s = scratch_case(
        "henyey",
        "  MLT_option = 'Henyey'\n  TDC_alpha_C = 0.5\n",
    );
    let c = CaseConfig::read_with(&s.path("head"), &inputs(), true).unwrap();
    assert_eq!(c.config.conv.option, MltOption::Henyey);
    assert!(!c.report.refused_keys().contains("tdc_alpha_c"));
    // Left at MESA's default, MLT_option is TDC and its controls are read.
    let s = scratch_case("tdc3", "  TDC_alpha_C = 0.5\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let MltOption::Tdc(k) = c.config.conv.option else {
        panic!("{:?}", c.config.conv.option)
    };
    assert_eq!(k.alpha_c, 0.5);
    assert!(!c.report.refused_keys().contains("mlt_option"));
    // Turned off (`STAR_TDC=0`), MESA's default TDC is refused as before
    // the kernel was the default, and the TDC controls are left unread.
    let c = CaseConfig::read_with(&s.path("head"), &inputs(), false).unwrap();
    assert_eq!(c.config.conv.option, MltOption::Henyey);
    let refused = c.report.refused_keys();
    assert!(refused.contains("mlt_option"), "{refused:?}");
    assert!(refused.contains("tdc_alpha_c"), "{refused:?}");
}

#[test]
fn a_surface_face_without_mixing_is_read_into_the_configuration() {
    // `mlt_make_surface_no_mixing` (`turb_info.f90:138-141`): set, the
    // surface face of the mixing table does not mix; at MESA's default
    // `.false.` it mixes as the mixing-length theory says. Neither is
    // refused.
    let s = scratch_case("surfmix", "  mlt_make_surface_no_mixing = .true.\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(
        !c.report
            .refused_keys()
            .contains("mlt_make_surface_no_mixing"),
        "{:?}",
        c.report.refused_keys()
    );
    assert!(c.config.surface_no_mixing);
    let s =
        scratch_case("surfmix0", "  mlt_make_surface_no_mixing = .false.\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(!c
        .report
        .refused_keys()
        .contains("mlt_make_surface_no_mixing"));
    assert!(!c.config.surface_no_mixing);
}

#[test]
fn timing_from_its_inlists_has_the_settings_of_the_hand_set_lab_run() {
    // The hand-set run the case run reproduced bit for bit (56 rows):
    // `STAR_MESA_LIMITS=1 STAR_REMESH=1 STAR_SINGLETONS=1
    // STAR_REIMERS_ETA=0.5`, `basic.net 0.02 1.89`, stop at center h1 0.5;
    // since then the case takes MESA's glitch removal in place of the
    // singleton probe, MESA's remove_small_D_limit (default 1e-6),
    // MESA's total-energy form of the energy equation ('dedt'), MESA's
    // burning-gradient factors of the mesh and its surface and centre cell
    // limits (defaults 1e-12 and 1e-7), and MESA's smallest step
    // (`min_timestep_limit`, default 1e-6 s, controls.defaults:1764).
    let h = header("timing", "inlist_timing_header");
    let allow: Vec<String> =
        TIMING_MISSING.iter().map(|s| (*s).to_owned()).collect();
    let policy = spyres_next_lab::intake::levels::Policy {
        accept_ids: [
            spyres_next_lab::intake::levels::FINDING_REPLACEMENT_SAME_FILE
                .to_owned(),
        ]
        .into_iter()
        .collect(),
        live_dangerously: false,
    };
    let case = CaseConfig::read(&h, &inputs())
        .unwrap()
        .judge_with_policy(&allow, &policy)
        .unwrap();
    let mut hand = spyres_next_star::StarConfig::new("basic.net", 0.02, 1.89);
    hand.reimers_eta = 0.5;
    hand.eps_mdot_factor = 1.0;
    hand.wind_mass_rule =
        spyres_next_star::wind_mesh::WindMassRule::MesaThreeRegion;
    hand.winds.cool_wind_rgb_scheme =
        spyres_next_star::winds::WindScheme::Reimers;
    hand.winds.reimers_scaling_factor = 0.5;
    hand.winds.cool_wind_agb_scheme =
        spyres_next_star::winds::WindScheme::Blocker;
    hand.winds.blocker_scaling_factor = 0.1;
    hand.winds.rgb_to_agb_wind_switch = 1e-4;
    hand.winds.cool_wind_full_on_t = 8.0e3;
    hand.winds.hot_wind_full_on_t = 1.2e4;
    hand.remesh = true;
    hand.remesh_once = false;
    hand.glitches = Some(spyres_next_star::glitches::Glitches::default());
    hand.conv.schwarzschild_small_d_limit = Some(1e-6);
    // And MESA's burning-gradient factors of the mesh at its defaults.
    hand.mesh_burn = Some(spyres_next_star::remesh::BurnFactors::default());
    hand.mesh_cell_limits = (Some(1e-12), Some(1e-7));
    hand.mesh_min_surface_cell_dq = Some(1e-99);
    hand.corr_coeff_limit = Some(0.01);
    hand.min_dt_s = 1e-6;
    hand.enable_mesa_defaults();
    hand.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
    // The limits are read from the inlists either way.
    hand.mesa_controls = case.config.mesa_controls.clone();
    hand.not_reached = case.config.not_reached.clone();
    // The stop table, h1 0.5, which the hand-set run took as an argument.
    hand.stops = case.config.stops.clone();
    // MESA's default `log_L_upper_limit = 1d99` where the hand-set run
    // has no limit (infinity): never reached by either.
    hand.log_l_upper_limit = 1e99;
    // The hand-set run predates the new-setup boundary default: MESA's
    // rule (no predictive mixing), as the case reader writes it out.
    hand.predictive = spyres_next_star::predictive::Predictive::default();
    // `timing` names no predictive control.
    hand.boundary_origin =
        spyres_next_star::recipe::BoundaryOrigin::CaseDefault;
    // The hand-set run predates MESA's mesh coefficient at high central
    // temperature (`#2225`): `timing` takes MESA's defaults, which change
    // nothing below central log T 9 (adjust_mesh.f90:143-152).
    hand.mesh_high_t = case.config.mesh_high_t;
    assert_eq!(
        hand.mesh_high_t,
        Some(spyres_next_star::remesh::HighTCoeff {
            coeff: 3.0,
            log_t_max_standard: 9.0,
            log_t_min_high: 9.5,
        })
    );
    // The hand-set run predates the case atmosphere (`#2225`): `timing`
    // takes MESA's default `T_tau` Eddington boundary with 'fixed'
    // opacity and `Pextra_factor` 1.
    {
        use spyres_next_star::surface::{
            Surface, TTau, TTauOpacity, TTauRelation,
        };
        hand.surface = Surface::TTau(TTau {
            relation: TTauRelation::Eddington,
            tau_base: TTauRelation::Eddington.tau_base(),
            opacity: TTauOpacity::Fixed,
            pextra_factor: 1.0,
            tau_factor: 1.0,
            surface_no_mixing: false,
        });
    }
    let differ: Vec<String> = case
        .config
        .settings()
        .into_iter()
        .zip(hand.settings())
        .filter(|(a, b)| a != b)
        .map(|(a, b)| format!("{}: case {} hand {}", a.0, a.1, b.1))
        .collect();
    assert!(differ.is_empty(), "{differ:#?}");
    assert_eq!(central(&case.config), ["xa_central_lower_limit(1) h1 0.5"]);
}

#[test]
fn overshoot_sets_and_henyey_parameters_are_taken_from_the_case() {
    let head = |controls: &str| {
        format!("&star_job\n/\n&controls\n{controls}/\n&kap\n  Zbase = 0.02\n/\n&eos\n/\n")
    };
    let s = Scratch::new(
        "overshoot",
        &[(
            "head",
            &head(
                "  overshoot_scheme(1) = 'exponential'\n  \
                 overshoot_zone_type(1) = 'burn_H'\n  \
                 overshoot_zone_loc(1) = 'core'\n  \
                 overshoot_bdy_loc(1) = 'top'\n  \
                 overshoot_f(1) = 0.014\n  overshoot_f0(1) = 0.004\n  \
                 overshoot_scheme(3) = 'step'\n  \
                 overshoot_zone_type(3) = 'any'\n  \
                 overshoot_zone_loc(3) = 'shell'\n  \
                 overshoot_bdy_loc(3) = 'any'\n  \
                 overshoot_f(3) = 0.1\n  overshoot_f0(3) = 0.01\n  \
                 Henyey_MLT_y_param = 0.3\n  Henyey_MLT_nu_param = 7\n",
            ),
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let o = &c.config.overshoot;
    // Set 2 has no scheme and is skipped, as MESA skips it.
    assert_eq!(o.sets.len(), 2);
    assert_eq!((o.sets[0].f, o.sets[0].f0), (0.014, 0.004));
    assert_eq!((o.sets[1].f, o.sets[1].f0), (0.1, 0.01));
    assert_eq!(o.d_min, 1e-2);
    assert!(!c.report.refused_keys().contains("overshoot_scheme"));
    assert_eq!(c.config.conv.henyey_y, 0.3);
    assert_eq!(c.config.conv.henyey_nu, 7.0);
    // An unknown word, or f0 = 0, is refused under overshoot_scheme.
    for bad in [
        "  overshoot_scheme(1) = 'other'\n",
        "  overshoot_scheme(1) = 'step'\n  overshoot_zone_type(1) = 'any'\n  \
         overshoot_zone_loc(1) = 'any'\n  overshoot_bdy_loc(1) = 'any'\n  \
         overshoot_f(1) = 0.1\n",
    ] {
        let s = Scratch::new("overshoot_bad", &[("head", &head(bad))]);
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        assert!(
            c.report.refused_keys().contains("overshoot_scheme"),
            "{bad}"
        );
    }
}

#[test]
fn predictive_mixing_sets_are_taken_from_the_case() {
    use spyres_next_star::overshoot::{BdyLoc, ZoneType};
    use spyres_next_star::predictive::PredZoneLoc;
    let head = |controls: &str| {
        format!("&star_job\n/\n&controls\n{controls}/\n&kap\n  Zbase = 0.02\n/\n&eos\n/\n")
    };
    // The `16M_predictive_mix` set, and a third set with every control.
    let s = Scratch::new(
        "predictive",
        &[(
            "head",
            &head(
                "  predictive_mix(1) = .true.\n  \
                 predictive_zone_type(1) = 'any'\n  \
                 predictive_zone_loc(1) = 'core'\n  \
                 predictive_bdy_loc(1) = 'top'\n  \
                 predictive_mix(3) = .true.\n  \
                 predictive_zone_type(3) = 'burn_He'\n  \
                 predictive_zone_loc(3) = 'shell'\n  \
                 predictive_bdy_loc(3) = 'bottom'\n  \
                 predictive_bdy_q_min(3) = 0.1\n  \
                 predictive_bdy_q_max(3) = 0.9\n  \
                 predictive_superad_thresh(3) = 0.005\n  \
                 predictive_avoid_reversal(3) = 'he4'\n  \
                 predictive_limit_ingestion(3) = 'h1'\n  \
                 predictive_ingestion_factor(3) = 0.4\n",
            ),
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let pred = &c.config.predictive;
    // Set 2 is off and skipped, as MESA skips it.
    assert_eq!(pred.sets.len(), 2);
    let (a, b) = (&pred.sets[0], &pred.sets[1]);
    assert_eq!(
        (a.zone_type, a.zone_loc, a.bdy_loc),
        (ZoneType::Any, PredZoneLoc::Core, BdyLoc::Top)
    );
    assert_eq!(
        (a.bdy_q_min, a.bdy_q_max, a.superad_thresh),
        (0.0, 1.0, 0.0)
    );
    assert_eq!((a.avoid_reversal, a.limit_ingestion), (None, None));
    assert_eq!(
        (b.zone_type, b.zone_loc, b.bdy_loc),
        (ZoneType::BurnHe, PredZoneLoc::Shell, BdyLoc::Bottom)
    );
    assert_eq!(
        (b.bdy_q_min, b.bdy_q_max, b.superad_thresh),
        (0.1, 0.9, 0.005)
    );
    // Species are kept by name until the run's network is known
    // (`#2225`), and looked up in it then.
    use spyres_next_star::predictive::{NamedSpecies, SpeciesRole};
    assert_eq!((b.avoid_reversal, b.limit_ingestion), (None, None));
    assert_eq!(
        pred.by_name,
        vec![
            NamedSpecies {
                set: 1,
                name: "he4".into(),
                role: SpeciesRole::AvoidReversal
            },
            NamedSpecies {
                set: 1,
                name: "h1".into(),
                role: SpeciesRole::LimitIngestion(0.4)
            },
        ]
    );
    assert!(!c.report.refused_keys().contains("predictive_mix"));
    // An unknown word is refused under predictive_mix.
    for bad in [
        "  predictive_mix(1) = .true.\n  predictive_zone_type(1) = 'other'\n  \
         predictive_zone_loc(1) = 'core'\n  predictive_bdy_loc(1) = 'top'\n",
    ] {
        let s = Scratch::new("predictive_bad", &[("head", &head(bad))]);
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        assert!(c.report.refused_keys().contains("predictive_mix"), "{bad}");
    }
}

#[test]
fn the_dedt_form_and_its_time_centring_companions_are_classed_by_what_the_engine_does(
) {
    use spyres_next_lab::intake::Class;
    use spyres_next_star::physics::EnergyForm;
    let class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.name == name)
            .map(|l| l.class.clone())
            .unwrap()
    };
    // MESA's defaults: dedt, no velocity time centring, MLT H_P capped.
    let s = scratch_case("dedt", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.energy_form, EnergyForm::TotalEnergy);
    for name in [
        "energy_eqn_option",
        "steps_before_use_velocity_time_centering",
        "use_pvsc_art_visc",
        "mlt_pturb_factor",
        "alt_scale_height_flag",
    ] {
        assert!(matches!(class(&c, name), Class::Honoured(_)), "{name}");
    }
    for name in [
        "include_p_in_velocity_time_centering",
        "use_time_centered_eps_grav",
        "no_dedt_form_during_relax",
    ] {
        assert!(matches!(class(&c, name), Class::Inert(_)), "{name}");
    }
    // The eps_grav form is taken as local work, with MESA's defaults for the
    // options the case does not name: the pressure time-centred.
    // Velocity time centring on, or no H_P cap: refused.
    let s = scratch_case(
        "centred",
        "  steps_before_use_velocity_time_centering = 0\n  \
         energy_eqn_option = 'eps_grav'\n  alt_scale_height_flag = .false.\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    for name in [
        "steps_before_use_velocity_time_centering",
        "include_p_in_velocity_time_centering",
        "alt_scale_height_flag",
    ] {
        assert!(refused.contains(name), "{name}: {refused:?}");
    }
    assert_eq!(c.config.energy_form, EnergyForm::LocalWork);
    assert!(c.config.time_centered_local_work);
    assert!(!c.config.accrete_total_energy);
    for name in [
        "energy_eqn_option",
        "use_time_centered_eps_grav",
        "include_composition_in_eps_grav",
        "eps_grav_factor",
    ] {
        assert!(matches!(class(&c, name), Class::Honoured(_)), "{name}");
        assert!(!refused.contains(name), "{name}: {refused:?}");
    }
}

#[test]
fn the_temperature_gradient_row_switches_are_honoured_at_mesas_default_and_refused_when_set(
) {
    use spyres_next_lab::intake::Class;
    const SWITCHES: [&str; 2] = [
        "use_dprad_dm_form_of_t_gradient_eqn",
        "use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn",
    ];
    let s = scratch_case("tgrad_default", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for name in SWITCHES {
        let line = c.report.lines.iter().find(|l| l.name == name).unwrap();
        assert!(matches!(line.class, Class::Honoured(_)), "{name}");
    }
    for name in SWITCHES {
        let s = scratch_case(name, &format!("  {name} = .true.\n"));
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        let refused = c.report.refused_keys();
        assert!(refused.contains(name), "{name}: {refused:?}");
    }
}

#[test]
fn the_strong_rate_cut_of_the_network_comes_from_the_inlist_with_mesas_default_off(
) {
    use spyres_next_lab::intake::Class;
    let s = scratch_case("tcut_default", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.net_log_tcut, [-1.0, -1.0]);
    for name in ["net_logtcut_lo", "net_logtcut_lim"] {
        let line = c.report.lines.iter().find(|l| l.name == name).unwrap();
        assert!(matches!(line.class, Class::Honoured(_)), "{name}");
    }
    let s = scratch_case(
        "tcut_set",
        "  net_logTcut_lo = 6.0\n  net_logTcut_lim = 6.1\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.net_log_tcut, [6.0, 6.1]);
}

#[test]
fn the_networks_temperature_and_abar_limits_are_guards_that_stop_the_run_where_mesa_would_act(
) {
    use spyres_next_lab::intake::Class;
    use spyres_next_star::not_reached::Reach;
    let s = scratch_case("netlimits", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let class = |name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.name == name)
            .map(|l| l.class.clone())
            .unwrap()
    };
    // MESA's defaults (controls.defaults): 10.2 and 199.
    assert!(matches!(
        class("max_logt_for_net"),
        Class::NotReached { reach: Reach::MaxLogTAbove(t), .. } if t == 10.2
    ));
    assert!(matches!(class("max_abar_for_burning"), Class::Honoured(_)));
    assert!(matches!(
        class("max_safe_logt_for_rates"),
        Class::Honoured(_)
    ));
    let s = scratch_case(
        "netlimits_set",
        "  max_logT_for_net = -1\n  max_safe_logT_for_rates = 9.5\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let line = |name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.name == name)
            .unwrap()
            .class
            .clone()
    };
    assert!(matches!(line("max_logt_for_net"), Class::Honoured(_)));
    // The cap is a network setting since the 12M keys (patch C): any value
    // is honoured and reaches the run.
    assert!(matches!(
        line("max_safe_logt_for_rates"),
        Class::Honoured(_)
    ));
    assert_eq!(c.config.max_safe_logt_for_rates, 9.5);
}

#[test]
fn the_high_temperature_mesh_coefficient_is_honoured_from_all_three_controls_even_when_equal(
) {
    use spyres_next_lab::intake::Class;
    use spyres_next_star::remesh::HighTCoeff;
    let read = |name: &str, body: &str| {
        let s = scratch_case(name, body);
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let names = [
        "mesh_delta_coeff_for_hight",
        "logt_max_for_standard_mesh_delta_coeff",
        "logt_min_for_hight_mesh_delta_coeff",
    ];
    // MESA's defaults (controls.defaults): 3, 9 and 9.5.
    let c = read("hight_default", "");
    assert_eq!(
        c.config.mesh_high_t,
        Some(HighTCoeff {
            coeff: 3.0,
            log_t_max_standard: 9.0,
            log_t_min_high: 9.5,
        })
    );
    let c = read(
        "hight",
        "  mesh_delta_coeff_for_highT = 2\n  logT_max_for_standard_mesh_delta_coeff = 8.5\n  logT_min_for_highT_mesh_delta_coeff = 9.2\n",
    );
    assert_eq!(
        c.config.mesh_high_t,
        Some(HighTCoeff {
            coeff: 2.0,
            log_t_max_standard: 8.5,
            log_t_min_high: 9.2,
        })
    );
    for n in names {
        assert!(!c.report.refused_keys().contains(n), "{n}");
        assert!(!c.config.not_reached.iter().any(|g| g.control == n), "{n}");
        let line = c.report.lines.iter().find(|l| l.name == n).unwrap();
        assert!(matches!(line.class, Class::Honoured(_)), "{n}");
    }
    assert!(c
        .config
        .settings()
        .iter()
        .any(|(k, v)| *k == "mesh_high_t" && v.contains("8.5")));
    // Equal coefficients still blend, as MESA does.
    let c = read(
        "hight_same",
        "  mesh_delta_coeff = 3\n  mesh_delta_coeff_for_highT = 3\n",
    );
    assert_eq!(c.config.mesh_high_t.map(|h| h.coeff), Some(3.0));
    assert!(!c
        .config
        .not_reached
        .iter()
        .any(|g| names.contains(&g.control.as_str())));
}

#[test]
fn the_remaps_energy_cap_comes_from_the_inlist() {
    use spyres_next_lab::intake::Class;
    let s = scratch_case("iecap", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    // MESA's default (controls.defaults).
    assert_eq!(c.config.mesh_max_rel_delta_ie, 0.05);
    let s = scratch_case(
        "iecap_set",
        "  max_rel_delta_IE_for_mesh_total_energy_balance = 0.02\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.mesh_max_rel_delta_ie, 0.02);
    let line = c
        .report
        .lines
        .iter()
        .find(|l| l.name == "max_rel_delta_ie_for_mesh_total_energy_balance")
        .unwrap();
    assert!(matches!(line.class, Class::Honoured(_)));
}

#[test]
fn the_evolve_and_solver_controls_are_classed_by_what_mesa_and_the_engine_do() {
    use spyres_next_lab::intake::Class;
    let class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.name == name)
            .unwrap_or_else(|| panic!("{name} listed"))
            .class
            .clone()
    };
    let s = scratch_case("evolve_default", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    // Off at MESA's default (evolve.f90, star_solver.f90).
    for name in [
        "max_age_in_days",
        "max_mdot_redo_cnt",
        "iwind_lambda",
        "solver_test_partials_call_number",
        "scale_max_correction",
    ] {
        assert!(
            matches!(class(&c, name), Class::AtDefault(_)),
            "{name}: {:?}",
            class(&c, name)
        );
    }
    assert!(
        matches!(class(&c, "restore_mesh_on_retry"), Class::Honoured(_)),
        "restore_mesh_on_retry: {:?}",
        class(&c, "restore_mesh_on_retry")
    );
    // The engine's own Newton stop and iteration, and its step rules at
    // MESA's default.
    for name in [
        "iter_for_resid_tol2",
        "gold2_iter_for_resid_tol3",
        "max_tries1",
        "corr_param_factor",
        "retry_limit",
        "redo_limit",
    ] {
        assert!(
            matches!(class(&c, name), Class::Shortcut(_)),
            "{name}: {:?}",
            class(&c, name)
        );
    }
    assert!(!c.report.refused_keys().contains("retry_limit"));
    // The hold after a retry for a negative mass fraction is a step limit,
    // at its default and as set below (evolve.f90:2269-2272).
    assert!(matches!(
        class(&c, "neg_mass_fraction_hold"),
        Class::Honoured(_)
    ));
    // MESA's smallest step is the engine's, at its default and as set.
    assert!(matches!(
        class(&c, "min_timestep_limit"),
        Class::Honoured(_)
    ));
    assert_eq!(c.config.min_dt_s.to_bits(), 1e-6_f64.to_bits());
    // A step rule set away from MESA's default is refused.
    let s = scratch_case(
        "evolve_set",
        "  retry_limit = 50\n  max_age_in_days = 10\n  \
         neg_mass_fraction_hold = 3\n  min_timestep_limit = 1d-20\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(refused.contains("retry_limit"), "{refused:?}");
    assert!(!refused.contains("neg_mass_fraction_hold"), "{refused:?}");
    // The age limit is a stop of the table, with MESA's step clip.
    assert!(!refused.contains("max_age_in_days"), "{refused:?}");
    assert_eq!(c.config.stops.conditions().len(), 1);
    assert!(!refused.contains("min_timestep_limit"), "{refused:?}");
    assert_eq!(c.config.min_dt_s.to_bits(), 1e-20_f64.to_bits());
}

#[test]
fn burning_gradient_factors_of_the_mesh_are_taken_by_category() {
    let s = Scratch::new(
        "meshburn",
        &[(
            "head",
            "&star_job\n/\n&controls\n  mesh_dlog_cno_dlogP_extra = 0.4\n  \
             mesh_dlog_other_dlogP_extra = 0.1\n  \
             mesh_dlog_eps_min_for_extra = -1\n  \
             mesh_delta_coeff_factor_smooth_iters = 2\n/\n\
             &kap\n  Zbase = 0.02\n/\n&eos\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let b = c.config.mesh_burn.expect("burning-gradient factors");
    let mut want = spyres_next_star::remesh::BurnFactors::default();
    want.extra[1] = 0.4; // cno
    want.extra[23] = 0.1; // other, MESA's last category
    want.eps_min_log10 = -1.0;
    want.smooth_iters = 2;
    assert_eq!(b, want);
    let refused = c.report.refused_keys();
    assert!(
        !refused.iter().any(|k| k.starts_with("mesh_dlog_")
            || k == "mesh_delta_coeff_factor_smooth_iters"),
        "{refused:?}"
    );
}

#[test]
fn the_case_network_from_change_net_or_change_initial_net_is_honoured_with_its_cache_setting(
) {
    use spyres_next_star::recipe::{
        BASIC_NET_COMPOSITION_SENSITIVITY, SENSITIVITY_NET,
    };
    let net_case = |tag: &str, job: &str| {
        Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n{job}/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n"
                ),
            )],
        )
    };
    for switch in ["change_net", "change_initial_net"] {
        let s = net_case(
            switch,
            &format!(
                "  {switch} = .true.\n  new_net_name = 'approx21_cr60_plus_co56.net'\n"
            ),
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        let refused = c.report.refused_keys();
        assert!(!refused.contains(switch), "{switch}: {refused:?}");
        assert!(!refused.contains("new_net_name"), "{refused:?}");
        assert_eq!(c.config.net_name, "approx21_cr60_plus_co56.net");
        // No composition-cache sensitivity was measured for this network.
        assert_eq!(c.config.cache_composition_sensitivity, 0.0);
    }
    // Back to basic.net, the measured sensitivity returns with it.
    let s = net_case(
        "basicnet",
        "  change_initial_net = .true.\n  new_net_name = 'basic.net'\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.net_name, SENSITIVITY_NET);
    assert_eq!(
        c.config.cache_composition_sensitivity,
        BASIC_NET_COMPOSITION_SENSITIVITY
    );
}

#[test]
fn the_atmosphere_is_taken_for_t_tau_fixed_and_refused_otherwise() {
    use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
    let head = |controls: &str| {
        format!("&star_job\n/\n&controls\n{controls}/\n&kap\n  Zbase = 0.02\n/\n&eos\n/\n")
    };
    let read = |controls: &str| {
        let s = Scratch::new("atm", &[("head", &head(controls))]);
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    // MESA's defaults: T_tau, Eddington, 'fixed', Pextra_factor 1.
    let c = read("");
    assert_eq!(
        c.config.surface,
        Surface::TTau(TTau {
            relation: TTauRelation::Eddington,
            tau_base: TTauRelation::Eddington.tau_base(),
            opacity: TTauOpacity::Fixed,
            pextra_factor: 1.0,
            tau_factor: 1.0,
            surface_no_mixing: false,
        })
    );
    assert!(!c.report.refused_keys().iter().any(|k| k.starts_with("atm")));
    // Any Pextra_factor, the other relations and a radiative surface face.
    let c = read(
        "  Pextra_factor = 120\n  atm_T_tau_relation = 'Trampedach_solar'\n  \
         mlt_make_surface_no_mixing = .true.\n",
    );
    assert_eq!(
        c.config.surface,
        Surface::TTau(TTau {
            relation: TTauRelation::TrampedachSolar,
            tau_base: TTauRelation::TrampedachSolar.tau_base(),
            opacity: TTauOpacity::Fixed,
            pextra_factor: 120.0,
            tau_factor: 1.0,
            surface_no_mixing: true,
        })
    );
    // 'iterated' and 'varying' with MESA's defaults
    // (controls.defaults: errtol 1e-7, max_iters 50, max_steps 500) and
    // as set; 'iterated' takes the tighter of the setting and 1e-10, a
    // departure from MESA (`ITERATED_ERRTOL_MAX`).
    for (controls, want) in [
        (
            "  atm_T_tau_opacity = 'iterated'\n",
            TTauOpacity::Iterated {
                errtol: 1e-10,
                max_iters: 50,
            },
        ),
        (
            "  atm_T_tau_opacity = 'iterated'\n  atm_T_tau_errtol = 1d-9\n  \
             atm_T_tau_max_iters = 7\n  atm_T_tau_max_steps = 3\n",
            TTauOpacity::Iterated {
                errtol: 1e-10,
                max_iters: 7,
            },
        ),
        (
            "  atm_T_tau_opacity = 'iterated'\n  atm_T_tau_errtol = 1d-12\n",
            TTauOpacity::Iterated {
                errtol: 1e-12,
                max_iters: 50,
            },
        ),
        (
            "  atm_T_tau_opacity = 'varying'\n",
            TTauOpacity::Varying {
                errtol: 1e-7,
                max_steps: 500,
            },
        ),
    ] {
        let c = read(controls);
        assert!(
            c.report
                .refused_keys()
                .iter()
                .all(|k| !k.starts_with("atm")),
            "{controls}: {:?}",
            c.report.refused_keys()
        );
        let Surface::TTau(t) = c.config.surface else {
            panic!("{controls}: {:?}", c.config.surface);
        };
        assert_eq!(t.opacity, want, "{controls}");
    }
    // What is not implemented stays refused, under its own name, and the
    // boundary stays grey.
    for (controls, key) in [
        ("  atm_T_tau_opacity = 'bogus'\n", "atm_t_tau_opacity"),
        ("  atm_T_tau_relation = 'Bogus'\n", "atm_t_tau_relation"),
    ] {
        let c = read(controls);
        let refused = c.report.refused_keys();
        assert!(refused.contains(key), "{controls}: {refused:?}");
        assert_eq!(c.config.surface, Surface::Grey, "{controls}");
    }
}

#[test]
fn the_irradiated_grey_atmosphere_is_taken_with_fixed_opacity_and_refused_otherwise(
) {
    use spyres_next_star::surface::Surface;
    let head = |controls: &str| {
        format!("&star_job\n/\n&controls\n{controls}/\n&kap\n  Zbase = 0.02\n/\n&eos\n/\n")
    };
    let read = |controls: &str| {
        let s = Scratch::new("atm_irr", &[("head", &head(controls))]);
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    // MESA's own values for the controls the boundary reads
    // (`atm_support.f90:736-888`); 'fixed' is the default opacity
    // (controls.defaults).
    let c = read(
        "  atm_option = 'irradiated_grey'\n  atm_irradiated_T_eq = 1500\n  \
         atm_irradiated_P_surf = 1d6\n  atm_irradiated_kap_v = 4d-3\n  \
         atm_irradiated_kap_v_div_kap_th = 0\n",
    );
    assert!(
        c.report
            .refused_keys()
            .iter()
            .all(|k| !k.starts_with("atm")),
        "{:?}",
        c.report.refused_keys()
    );
    let Surface::Irradiated(irr) = &c.config.surface else {
        panic!("{:?}", c.config.surface);
    };
    assert_eq!(
        (irr.t_eq, irr.p_surf, irr.kap_v, irr.kap_v_div_kap_th),
        (1500.0, 1e6, 4e-3, 0.0)
    );
    // The iterated opacity and a non-positive surface pressure are not
    // taken, under their own names, and the boundary stays grey.
    for (controls, key) in [
        (
            "  atm_option = 'irradiated_grey'\n  \
             atm_irradiated_opacity = 'iterated'\n",
            "atm_irradiated_opacity",
        ),
        (
            "  atm_option = 'irradiated_grey'\n  atm_irradiated_P_surf = 0\n",
            "atm_irradiated_p_surf",
        ),
    ] {
        let c = read(controls);
        let refused = c.report.refused_keys();
        assert!(refused.contains(key), "{controls}: {refused:?}");
        assert_eq!(c.config.surface, Surface::Grey, "{controls}");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn the_table_atmosphere_is_taken_with_its_table_and_off_table_choice_and_refused_otherwise(
) {
    use spyres_next_star::surface::{Surface, TTau, TTauOpacity, TTauRelation};
    use spyres_next_star::surface_table::{AtmTableName, TableAtm};
    let head = |star_job: &str, controls: &str| {
        format!("&star_job\n{star_job}/\n&controls\n{controls}/\n&kap\n  Zbase = 0.02\n/\n&eos\n/\n")
    };
    let read = |star_job: &str, controls: &str| {
        let s =
            Scratch::new("atm_table", &[("head", &head(star_job, controls))]);
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let t_tau = |relation, opacity| TTau {
        relation,
        tau_base: relation.tau_base(),
        opacity,
        pextra_factor: 1.0,
        tau_factor: 1.0,
        surface_no_mixing: false,
    };
    // MESA's defaults under 'table' (controls.defaults: atm_table
    // 'tau_100', atm_off_table_option 'T_tau'), c13_pocket's settings, and
    // a blank off-table option.
    for (controls, want) in [
        (
            "  atm_option = 'table'\n",
            TableAtm {
                table: AtmTableName::Tau100,
                off_table: t_tau(TTauRelation::Eddington, TTauOpacity::Fixed),
                off_table_t_tau: true,
            },
        ),
        (
            "  atm_option = 'table'\n  atm_table = 'photosphere'\n  \
             atm_off_table_option = 'T_tau'\n  atm_T_tau_relation = 'Eddington'\n  \
             atm_T_tau_opacity = 'iterated'\n",
            TableAtm {
                table: AtmTableName::Photosphere,
                off_table: t_tau(
                    TTauRelation::Eddington,
                    TTauOpacity::Iterated {
                        errtol: 1e-10,
                        max_iters: 50,
                    },
                ),
                off_table_t_tau: true,
            },
        ),
        (
            "  atm_option = 'table'\n  atm_table = 'WD_tau_25'\n  \
             atm_off_table_option = ''\n",
            TableAtm {
                table: AtmTableName::WdTau25,
                off_table: t_tau(TTauRelation::Eddington, TTauOpacity::Fixed),
                off_table_t_tau: false,
            },
        ),
    ] {
        let c = read("", controls);
        let refused = c.report.refused_keys();
        assert!(
            refused.iter().all(|k| !k.starts_with("atm") && !k.contains("tau")),
            "{controls}: {refused:?}"
        );
        assert_eq!(c.config.surface, Surface::Table(want), "{controls}");
    }
    // An unknown table or off-table option, and tau_factor other than 1,
    // which MESA stops (atm_support.f90:487-490), are refused under their
    // own names and leave the boundary grey.
    for (star_job, controls, key) in [
        ("", "  atm_option = 'table'\n  atm_table = 'tau_1000'\n", "atm_table"),
        (
            "",
            "  atm_option = 'table'\n  atm_off_table_option = 'grey'\n",
            "atm_off_table_option",
        ),
        (
            "  set_initial_tau_factor = .true.\n  set_to_this_tau_factor = 100\n",
            "  atm_option = 'table'\n",
            "tau_factor",
        ),
    ] {
        let c = read(star_job, controls);
        let refused = c.report.refused_keys();
        assert!(refused.contains(key), "{controls}: {refused:?}");
        assert_eq!(c.config.surface, Surface::Grey, "{controls}");
    }
    // The table controls are not read under T_tau.
    let c = read(
        "",
        "  atm_table = 'photosphere'\n  atm_off_table_option = ''\n",
    );
    assert!(matches!(c.config.surface, Surface::TTau(_)));
    assert!(!c.report.refused_keys().iter().any(|k| k.starts_with("atm")));
}

#[test]
#[allow(clippy::too_many_lines)]
fn tau_factor_is_taken_at_the_start_state_and_refused_where_it_changes_during_the_run(
) {
    use spyres_next_star::surface::Surface;
    let head = |star_job: &str, controls: &str| {
        format!(
            "&star_job\n{star_job}/\n&controls\n{controls}/\n&kap\n  Zbase = 0.02\n/\n&eos\n/\n"
        )
    };
    let read = |files: &[(&'static str, String)]| {
        let files: Vec<(&'static str, &str)> =
            files.iter().map(|(f, b)| (*f, b.as_str())).collect();
        let s = Scratch::new("tau_factor", &files);
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let tau = |c: &CaseConfig| match c.config.surface {
        Surface::TTau(t) => Some(t.tau_factor),
        _ => None,
    };
    let model = "! note\n!\n            44 -- model for mesa/star\n\n  \
                 version_number   'x'\n  tau_factor      1.5000000000000000D+07\n  \
                 Teff      6.6D+04\n";
    // Set, relaxed (after the set, run_star_support.f90:2542), and read
    // from a shipped saved model.
    for (files, want) in [
        (
            vec![(
                "head",
                head("  set_initial_tau_factor = .true.\n  set_to_this_tau_factor = 100\n", ""),
            )],
            100.0,
        ),
        (
            vec![(
                "head",
                head("  set_tau_factor = .true.\n  set_to_this_tau_factor = 30\n", ""),
            )],
            30.0,
        ),
        (
            vec![(
                "head",
                head(
                    "  set_tau_factor = .true.\n  set_to_this_tau_factor = 100\n  \
                     relax_initial_tau_factor = .true.\n  relax_to_this_tau_factor = 3d2\n  \
                     dlogtau_factor = 0.03d0\n",
                    "",
                ),
            )],
            300.0,
        ),
        (
            vec![
                (
                    "head",
                    head("  load_saved_model = .true.\n  load_model_filename = 'm.mod'\n", ""),
                ),
                ("m.mod", model.to_owned()),
            ],
            1.5e7,
        ),
        (
            vec![
                (
                    "head",
                    head("  load_saved_model = .true.\n  load_model_filename = 'gone.mod'\n", ""),
                ),
                ("inlist_other", "&star_job\n  !set_tau_factor = .true.\n/\n".to_owned()),
            ],
            1.0,
        ),
        (
            vec![(
                "head",
                head("  set_initial_tau_factor = .true.\n  set_to_this_tau_factor = 0.1d0\n", ""),
            )],
            0.1,
        ),
        // Below 1 the photosphere is inside the model, with any T_tau
        // opacity choice.
        (
            vec![(
                "head",
                head(
                    "  set_initial_tau_factor = .true.\n  set_to_this_tau_factor = 0.1d0\n",
                    "  atm_T_tau_opacity = 'varying'\n",
                ),
            )],
            0.1,
        ),
    ] {
        let c = read(&files);
        let refused = c.report.refused_keys();
        assert!(
            !refused.iter().any(|k| k.contains("tau")),
            "{files:?}: {refused:?}"
        );
        assert_eq!(tau(&c), Some(want), "{files:?}");
    }
    // An unknown inherited value, a photosphere inside the model, changes
    // during the run and a boundary that does not read tau_factor.
    for (files, key) in [
        (
            vec![
                (
                    "head",
                    head("  load_saved_model = .true.\n  load_model_filename = 'gone.mod'\n", ""),
                ),
                ("inlist_other", "&star_job\n  set_tau_factor = .true. ! earlier part\n/\n".to_owned()),
            ],
            "tau_factor",
        ),
        (
            vec![(
                "head",
                head(
                    "  relax_tau_factor_after_core_he_burn = 0.01\n  relax_to_this_tau_factor = 100\n",
                    "",
                ),
            )],
            "relax_tau_factor_after_core_he_burn",
        ),
        (
            vec![(
                "head",
                head(
                    "  set_tau_factor = .true.\n  set_to_this_tau_factor = 100\n",
                    "  atm_option = 'table'\n",
                ),
            )],
            "set_tau_factor",
        ),
    ] {
        let c = read(&files);
        let refused = c.report.refused_keys();
        assert!(refused.contains(key), "{files:?}: {refused:?}");
        assert_eq!(c.config.surface, Surface::Grey, "{files:?}");
    }
}

/// The class of `&group name` in a case's report.
fn class_of(c: &CaseConfig, group: &str, name: &str) -> String {
    let l = c
        .report
        .lines
        .iter()
        .find(|l| l.group == group && l.name == name)
        .unwrap_or_else(|| panic!("no line &{group} {name}"));
    format!("{:?}", l.class)
}

/// No `&kap` control of the case is refused.
fn no_kap_refusal(c: &CaseConfig) {
    let kap: Vec<String> = c
        .report
        .lines
        .iter()
        .filter(|l| l.group == "kap" && class_is_refused(&l.class))
        .map(|l| l.name.clone())
        .collect();
    assert!(kap.is_empty(), "refused &kap: {kap:?}");
}

fn class_is_refused(c: &spyres_next_lab::intake::Class) -> bool {
    matches!(c, spyres_next_lab::intake::Class::Refused { .. })
}

#[test]
fn a09_tables_and_initial_zfracs_reach_the_opacity_and_the_run_record() {
    use spyres_next_micro::{KapCoOption, KapLowTOption, KapOption};
    let c = CaseConfig::read(
        &header("12M_pre_ms_to_core_collapse", "inlist_to_cc_header"),
        &inputs(),
    )
    .unwrap();
    no_kap_refusal(&c);
    let k = &c.config.kap;
    assert_eq!(k.kap_option, KapOption::A09);
    assert_eq!(k.kap_co_option, KapCoOption::A09Co);
    assert_eq!(k.kap_low_t_option, KapLowTOption::LowTFa05A09p);
    let z = class_of(&c, "star_job", "initial_zfracs");
    assert!(
        z.starts_with("Shortcut(\"started from a saved state; the case asks for initial_zfracs = Integer(6)"),
        "{z}"
    );
    let rec: Vec<(&str, String)> = c.config.settings();
    let op = &rec.iter().find(|(k, _)| *k == "opacity").unwrap().1;
    assert_eq!(op, "Fast(a09/a09_co/lowT_fa05_a09p)");
}

#[test]
fn op_gs98_with_type2_off_accepts_an_unset_zbase() {
    use spyres_next_micro::KapOption;
    let c = CaseConfig::read(
        &header("simplex_solar_calibration", "inlist_solar_header"),
        &inputs(),
    )
    .unwrap();
    no_kap_refusal(&c);
    assert_eq!(c.config.kap.kap_option, KapOption::OpGs98);
    assert!(!c.config.kap.use_type2_opacities);
    assert!(c.config.zbase < 0.0);
}

#[test]
fn freedman11_aesopus_blend_bounds_and_zbase_for_type1_are_passed() {
    use spyres_next_micro::KapLowTOption;
    let f = CaseConfig::read(
        &header("make_planets", "inlist_evolve_header"),
        &inputs(),
    )
    .unwrap();
    no_kap_refusal(&f);
    assert_eq!(f.config.kap.kap_low_t_option, KapLowTOption::LowTFreedman11);
    let a = CaseConfig::read(
        &header("c13_pocket", "inlist_c13_pocket_header"),
        &inputs(),
    )
    .unwrap();
    no_kap_refusal(&a);
    assert_eq!(a.config.kap.kap_low_t_option, KapLowTOption::Aesopus);
    assert_eq!(a.config.kap.aesopus_filename, "AESOPUS_AGSS09.h5");
    let b =
        CaseConfig::read(&header("ppisn", "inlist_pulses_header"), &inputs())
            .unwrap();
    no_kap_refusal(&b);
    assert_eq!(b.config.kap.kap_blend_log_t_lower_bdy, 4.0);
    assert_eq!(b.config.kap.kap_blend_log_t_upper_bdy, 4.1);
    let w = CaseConfig::read(
        &header("wd_stable_h_burn", "inlist_wd_stable_h_burn_header"),
        &inputs(),
    )
    .unwrap();
    no_kap_refusal(&w);
    assert!(!w.config.kap.use_zbase_for_type1);
}

#[test]
fn a_user_table_set_an_unset_zbase_with_type2_and_initial_zfracs_under_rsp_stay_refused(
) {
    use spyres_next_lab::intake::Class;
    for (star_job, kap, refused) in [
        (
            "",
            "  kap_file_prefix = 'my_tables'\n  Zbase = 0.02\n",
            "kap_file_prefix",
        ),
        (
            "",
            "  kap_CO_prefix = 'A09_CO'\n  Zbase = 0.02\n",
            "kap_co_prefix",
        ),
        (
            "",
            "  kap_lowT_prefix = 'lowT_fa05_a09'\n  Zbase = 0.02\n",
            "kap_lowt_prefix",
        ),
        ("", "  use_Type2_opacities = .true.\n", "zbase"),
        (
            "  create_RSP_model = .true.\n  initial_zfracs = 0\n",
            "  Zbase = 0.02\n",
            "initial_zfracs",
        ),
    ] {
        let s = Scratch::new(
            "kapref",
            &[(
                "head",
                &format!(
                    "&star_job\n{star_job}/\n&eos\n/\n&kap\n{kap}/\n&controls\n/\n"
                ),
            )],
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        assert!(
            c.report.refused_keys().contains(refused),
            "{refused}: {:?}",
            c.report.refused_keys()
        );
    }
    // Under create_RSP_model (M3), valid initial_zfracs is honoured.
    let s_ok = Scratch::new(
        "rsp_zfracs_ok",
        &[(
            "head",
            "&star_job\n  create_RSP_model = .true.\n  initial_zfracs = 6\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n",
        )],
    );
    let c_ok = CaseConfig::read(&s_ok.path("head"), &inputs()).unwrap();
    assert!(
        !c_ok.report.refused_keys().contains("initial_zfracs"),
        "initial_zfracs should be honoured for create_RSP_model: {:?}",
        c_ok.report.refused_keys()
    );
    assert!(
        c_ok.report.lines.iter().any(|l| l.group == "star_job"
            && l.name == "initial_zfracs"
            && matches!(l.class, Class::Honoured(_))),
        "expected initial_zfracs line to be Class::Honoured"
    );
    // Unhonoured RSP controls remain explicitly refused by name.
    for (star_job, controls, refused) in [
        ("  create_RSP2_model = .true.\n", "", "create_rsp2_model"),
        (
            "  create_RSP_model = .true.\n",
            "  use_other_RSP_linear_analysis = .true.\n",
            "use_other_rsp_linear_analysis",
        ),
        (
            "  create_RSP_model = .true.\n",
            "  RSP_use_atm_grey_with_kap_for_psurf = .true.\n",
            "rsp_use_atm_grey_with_kap_for_psurf",
        ),
        (
            "  create_RSP_model = .true.\n",
            "  RSP_Avel = 1.0d0\n",
            "rsp_avel",
        ),
        (
            "  create_RSP_model = .true.\n",
            "  RSP_Arnd = 1.0d0\n",
            "rsp_arnd",
        ),
        (
            "  create_RSP_model = .true.\n",
            "  RSP_default_PERIODLIN = 10000.0d0\n",
            "rsp_default_periodlin",
        ),
        (
            "  create_RSP_model = .true.\n",
            "  RSP_max_dt_times_min_rad_diff_time = 1.0d0\n",
            "rsp_max_dt_times_min_rad_diff_time",
        ),
    ] {
        let s = Scratch::new(
            "rsp_ref",
            &[(
                "head",
                &format!(
                    "&star_job\n{star_job}/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                     &controls\n{controls}/\n"
                ),
            )],
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        assert!(
            c.report.refused_keys().contains(refused),
            "{refused}: {:?}",
            c.report.refused_keys()
        );
    }
    // Default/disabled values of the four unwired RSP controls classify as
    // `Inert` (neither `Honoured` nor `Refused`).
    let s = Scratch::new(
        "rsp_defaults_ok",
        &[(
            "head",
            "&star_job\n  create_RSP_model = .true.\n/\n&eos\n/\n\
             &kap\n  Zbase = 0.02\n/\n\
             &controls\n  RSP_Avel = 0.0d0\n  RSP_Arnd = 0.0d0\n  \
             RSP_default_PERIODLIN = 34560.0d0\n  \
             RSP_max_dt_times_min_rad_diff_time = -1.0d0\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for ok_key in [
        "rsp_avel",
        "rsp_arnd",
        "rsp_default_periodlin",
        "rsp_max_dt_times_min_rad_diff_time",
    ] {
        let entry = c
            .report
            .lines
            .iter()
            .find(|e| e.group == "controls" && e.name == ok_key)
            .unwrap_or_else(|| panic!("missing report line for {ok_key}"));
        assert!(
            matches!(entry.class, spyres_next_lab::intake::Class::Inert(_)),
            "default {ok_key} must be Inert, got {:?}",
            entry.class
        );
    }
    let s_zero = Scratch::new(
        "rsp_rad_diff_zero_ok",
        &[(
            "head",
            "&star_job\n  create_RSP_model = .true.\n/\n&eos\n/\n\
             &kap\n  Zbase = 0.02\n/\n\
             &controls\n  RSP_max_dt_times_min_rad_diff_time = 0.0d0\n/\n",
        )],
    );
    let c_zero = CaseConfig::read(&s_zero.path("head"), &inputs()).unwrap();
    let zero_entry = c_zero
        .report
        .lines
        .iter()
        .find(|e| {
            e.group == "controls"
                && e.name == "rsp_max_dt_times_min_rad_diff_time"
        })
        .expect("missing report entry for rsp_max_dt_times_min_rad_diff_time");
    assert!(
        matches!(zero_entry.class, spyres_next_lab::intake::Class::Inert(_)),
        "0.0 must be Inert as disabled, got {:?}",
        zero_entry.class
    );
}

#[test]
fn rsp_load_mode_classifies_controls_and_detects_rsp_mod_bit() {
    use spyres_next_lab::intake::start::{parse_rsp_start, RspStartMode};
    use spyres_next_lab::intake::Class;

    let s = Scratch::new(
        "rsp_load_mode",
        &[
            ("rsp_stub.mod", "! comment\n!\n         32780 -- RSP stub\n"),
            (
                "star_stub.mod",
                "! comment\n!\n            12 -- star stub\n",
            ),
            (
                "head_rsp",
                "&star_job\n  load_saved_model = .true.\n  \
                 load_model_filename = 'rsp_stub.mod'\n  \
                 save_model_when_terminate = .true.\n  \
                 save_model_number = 50\n  \
                 save_model_filename = 'out.mod'\n  \
                 initial_zfracs = 6\n  \
                 set_initial_age = .true.\n  initial_age = 0\n  \
                 set_initial_model_number = .true.\n  \
                 initial_model_number = 0\n  \
                 set_initial_cumulative_energy_error = .true.\n  \
                 new_cumulative_energy_error = 0d0\n/\n\
                 &eos\n/\n&kap\n  Zbase = 0.007\n/\n\
                 &controls\n  RSP_mass = 4.165d0\n  \
                 set_rho_to_dm_div_dV = .false.\n/\n",
            ),
            (
                "head_star",
                "&star_job\n  load_saved_model = .true.\n  \
                 load_model_filename = 'star_stub.mod'\n/\n\
                 &eos\n/\n&kap\n  Zbase = 0.007\n/\n\
                 &controls\n  RSP_mass = 4.165d0\n/\n",
            ),
            (
                "head_create",
                "&star_job\n  create_RSP_model = .true.\n  \
                 set_initial_age = .true.\n  initial_age = 1.5d0\n  \
                 set_initial_model_number = .true.\n  \
                 initial_model_number = 7\n  \
                 set_initial_cumulative_energy_error = .true.\n  \
                 new_cumulative_energy_error = 2.0d-9\n/\n\
                 &eos\n/\n&kap\n  Zbase = 0.007\n/\n\
                 &controls\n  RSP_mass = 4.165d0\n  \
                 RSP_Teff = 6050d0\n  RSP_L = 1438.8d0\n  \
                 RSP_X = 0.73d0\n  RSP_Z = 0.007d0\n/\n",
            ),
        ],
    );
    let c = CaseConfig::read(&s.path("head_rsp"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(
        refused.iter().all(|k| k == "run_star_extras"),
        "unexpected refusals: {refused:?}"
    );
    for key in [
        "save_model_when_terminate",
        "save_model_filename",
        "initial_zfracs",
        "set_initial_age",
        "set_initial_model_number",
        "set_initial_cumulative_energy_error",
        "load_saved_model",
    ] {
        assert!(
            c.report
                .lines
                .iter()
                .any(|l| l.name == key && matches!(l.class, Class::Honoured(_))),
            "{key} should be Honoured"
        );
    }
    assert!(c.report.lines.iter().any(|l| l.name == "save_model_number"
        && matches!(l.class, Class::OutputMissing(_))));
    assert!(c
        .report
        .lines
        .iter()
        .any(|l| l.name == "set_rho_to_dm_div_dv"
            && matches!(l.class, Class::Inert(_))));

    let dir = s.path("head_rsp").parent().unwrap().to_path_buf();
    let spec = parse_rsp_start(&c.report, Some(&dir))
        .unwrap()
        .expect("RSP load spec");
    assert_eq!(spec.start_mode, RspStartMode::Load(s.path("rsp_stub.mod")));
    assert_eq!(spec.reset_age_yr, Some(0.0));
    assert_eq!(spec.reset_model_number, Some(0));
    assert_eq!(spec.reset_cum_e_err, Some(0.0));

    let c_star = CaseConfig::read(&s.path("head_star"), &inputs()).unwrap();
    assert!(parse_rsp_start(&c_star.report, Some(&dir))
        .unwrap()
        .is_none());

    let c_create = CaseConfig::read(&s.path("head_create"), &inputs()).unwrap();
    let spec_create = parse_rsp_start(&c_create.report, Some(&dir))
        .unwrap()
        .expect("RSP create spec");
    assert_eq!(spec_create.start_mode, RspStartMode::Create);
    assert_eq!(spec_create.reset_age_yr, Some(1.5));
    assert_eq!(spec_create.reset_model_number, Some(7));
    assert_eq!(spec_create.reset_cum_e_err, Some(2.0e-9));
}

#[test]
fn auto_extend_net_at_its_default_names_the_networks_it_extends_or_says_it_never_acts(
) {
    let read = |job: &str, controls: &str| {
        let s = Scratch::new(
            "auto_extend_net",
            &[(
                "head",
                &format!("&star_job\n{job}/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n{controls}/\n"),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    // MESA's default `.true.` on the start model's network.
    let c = read("", "");
    let k = class_of(&c, "star_job", "auto_extend_net");
    assert!(k.starts_with("Honoured("), "{k}");
    assert!(k.contains("basic.net to co_burn.net"), "{k}");
    assert!(k.contains("co_burn.net to approx21.net"), "{k}");
    // A network that is neither h_he_net nor co_net is never extended
    // (`run_star_support.f90:1819-1846`).
    let c = read(
        "  change_initial_net = .true.\n  new_net_name = 'approx21.net'\n",
        "",
    );
    let k = class_of(&c, "star_job", "auto_extend_net");
    assert!(k.starts_with("Honoured("), "{k}");
    assert!(k.contains("never acts"), "{k}");
    // The limits on a Newton iterate: listed at their defaults, refused
    // away from them.
    let k = class_of(&c, "controls", "hydro_mtx_max_allowed_logrho");
    assert!(k.starts_with("Shortcut("), "{k}");
    let c = read("", "  hydro_mtx_max_allowed_logRho = 10\n");
    assert!(c
        .report
        .refused_keys()
        .contains("hydro_mtx_max_allowed_logrho"));
}

#[test]
fn rsp_save_model_when_terminate_without_filename_is_rejected() {
    let s = Scratch::new(
        "rsp_save_missing_name",
        &[(
            "head",
            "&star_job\n  create_RSP_model = .true.\n  \
             save_model_when_terminate = .true.\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.007\n/\n\
             &controls\n  RSP_mass = 4.165d0\n  \
             RSP_Teff = 6050d0\n  RSP_L = 1438.8d0\n  \
             RSP_X = 0.73d0\n  RSP_Z = 0.007d0\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(
        c.report
            .refused_keys()
            .contains("save_model_when_terminate"),
        "expected save_model_when_terminate refusal, got {:?}",
        c.report.refused_keys()
    );
    let dir = s.path("head").parent().unwrap().to_path_buf();
    let err =
        spyres_next_lab::intake::start::parse_rsp_start(&c.report, Some(&dir))
            .unwrap_err();
    assert!(
        err.contains("save_model_filename"),
        "expected save_model_filename in error: {err}"
    );
}

#[test]
fn rsp_parse_tracks_every_param_and_turb_source_exhaustively() {
    use spyres_next_lab::intake::start::{
        assert_rsp_param_sources_exhaustive, RspParamSources, RspTurbSources,
        RspValueSource,
    };
    use spyres_next_rsp::params::{RspParams, TurbParams};

    let s = Scratch::new(
        "rsp_sources",
        &[(
            "head",
            "&star_job\n  create_RSP_model = .true.\n  \
             initial_zfracs = 6\n  \
             change_initial_net = .true.\n  \
             new_net_name = 'basic.net'\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.008\n  \
             kap_file_prefix = 'a09'\n/\n\
             &controls\n  RSP_mass = 5.0d0\n  \
             RSP_Teff = 5900d0\n  RSP_L = 1800d0\n  \
             RSP_X = 0.72d0\n  RSP_Z = 0.008d0\n  \
             RSP_alfam = 0.5d0\n  RSP_nmodes = 4\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let dir = s.path("head").parent().unwrap().to_path_buf();
    let spec =
        spyres_next_lab::intake::start::parse_rsp_start(&c.report, Some(&dir))
            .unwrap()
            .expect("rsp spec");
    assert_rsp_param_sources_exhaustive(&spec.params, &spec.sources);
    let defs = RspParams::mesa_defaults();

    // Destructure every field to ensure compile-time exhaustiveness.
    let RspParamSources {
        net_name,
        mass,
        teff,
        lum,
        x,
        z,
        zbase,
        initial_zfracs,
        initial_he3,
        initial_dump_missing_heaviest,
        nz,
        nz_outer,
        t_anchor,
        t_inner,
        dq_1_factor,
        max_outer_dm_tries,
        max_inner_scale_tries,
        t_anchor_tolerance,
        t_inner_tolerance,
        relax_initial_model,
        relax_alfap_before_alfat,
        relax_max_tries,
        relax_dm_tolerance,
        relax_adjust_inner_mass_distribution,
        kick_vsurf_km_per_sec,
        fraction_1st_overtone,
        fraction_2nd_overtone,
        avel,
        arnd,
        nmodes,
        mode_for_setting_periodlin,
        default_periodlin,
        target_steps_per_cycle,
        grekm_avg_abs_frac_new,
        initial_dt_factor,
        v_div_cs_threshold_for_dt_limit,
        max_dt_times_min_dr_div_cs,
        max_dt_times_min_rad_diff_time,
        max_dt,
        max_timestep_factor,
        use_prad_for_psurf,
        use_atm_grey_with_kap_for_psurf,
        tau_surf_for_atm_grey_with_kap,
        fixed_psurf,
        psurf,
        set_psurf_to_multiple_of_initial_p1,
        surface_tau,
        tol_max_corr,
        max_iters_per_try,
        max_retries_per_step,
        do_check_omega,
        min_deltar_for_periods,
        max_num_periods,
        kap_density_factor,
        opacity_factor,
        min_logt_for_opacity_factor_off,
        min_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_off,
        kap_option,
        kap_co_option,
        kap_low_t_option,
        turb,
    } = spec.sources;
    let RspTurbSources {
        alfa,
        alfac,
        alfas,
        alfad,
        alfap,
        alfat,
        alfam,
        gammar,
        cq,
        zsh,
        efl0,
        theta,
        thetat,
        thetae,
        thetaq,
        thetau,
        wtr,
        wtc,
        wtt,
        gam,
        nz_div_ibotom,
        min_tau_for_turbulent_flux,
    } = turb;

    // Explicitly set in inlist -> `Inlist` + parsed value.
    assert_eq!(net_name, RspValueSource::Inlist);
    assert_eq!(spec.net_name, "basic.net");
    assert_eq!(mass, RspValueSource::Inlist);
    assert_eq!(spec.params.mass, 5.0);
    assert_eq!(teff, RspValueSource::Inlist);
    assert_eq!(spec.params.teff, 5900.0);
    assert_eq!(lum, RspValueSource::Inlist);
    assert_eq!(spec.params.lum, 1800.0);
    assert_eq!(x, RspValueSource::Inlist);
    assert_eq!(spec.params.x, 0.72);
    assert_eq!(z, RspValueSource::Inlist);
    assert_eq!(spec.params.z, 0.008);
    assert_eq!(zbase, RspValueSource::Inlist);
    assert_eq!(spec.params.zbase, 0.008);
    assert_eq!(initial_zfracs, RspValueSource::Inlist);
    assert_eq!(spec.params.initial_zfracs, 6);
    assert_eq!(kap_option, RspValueSource::Inlist);
    assert_eq!(nmodes, RspValueSource::Inlist);
    assert_eq!(spec.params.nmodes, 4);
    assert_eq!(alfam, RspValueSource::Inlist);
    assert_eq!(spec.params.turb.alfam, 0.5);

    // Omitted from inlist -> `MesaDefault` + exact `mesa_defaults()` value.
    for s_val in [
        initial_he3,
        initial_dump_missing_heaviest,
        nz,
        nz_outer,
        t_anchor,
        t_inner,
        dq_1_factor,
        max_outer_dm_tries,
        max_inner_scale_tries,
        t_anchor_tolerance,
        t_inner_tolerance,
        relax_initial_model,
        relax_alfap_before_alfat,
        relax_max_tries,
        relax_dm_tolerance,
        relax_adjust_inner_mass_distribution,
        kick_vsurf_km_per_sec,
        fraction_1st_overtone,
        fraction_2nd_overtone,
        avel,
        arnd,
        mode_for_setting_periodlin,
        default_periodlin,
        target_steps_per_cycle,
        grekm_avg_abs_frac_new,
        initial_dt_factor,
        v_div_cs_threshold_for_dt_limit,
        max_dt_times_min_dr_div_cs,
        max_dt_times_min_rad_diff_time,
        max_dt,
        max_timestep_factor,
        use_prad_for_psurf,
        use_atm_grey_with_kap_for_psurf,
        tau_surf_for_atm_grey_with_kap,
        fixed_psurf,
        psurf,
        set_psurf_to_multiple_of_initial_p1,
        surface_tau,
        tol_max_corr,
        max_iters_per_try,
        max_retries_per_step,
        do_check_omega,
        min_deltar_for_periods,
        max_num_periods,
        kap_density_factor,
        opacity_factor,
        min_logt_for_opacity_factor_off,
        min_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_off,
        kap_co_option,
        kap_low_t_option,
        alfa,
        alfac,
        alfas,
        alfad,
        alfap,
        alfat,
        gammar,
        cq,
        zsh,
        efl0,
        theta,
        thetat,
        thetae,
        thetaq,
        thetau,
        wtr,
        wtc,
        wtt,
        gam,
        nz_div_ibotom,
        min_tau_for_turbulent_flux,
    ] {
        assert_eq!(s_val, RspValueSource::MesaDefault);
    }
    assert_eq!(spec.params.nz, defs.nz);
    assert_eq!(
        spec.params.min_deltar_for_periods,
        defs.min_deltar_for_periods
    );
    assert_eq!(spec.params.kap_co_option, defs.kap_co_option);
    assert_eq!(spec.params.kap_low_t_option, defs.kap_low_t_option);
    assert_eq!(spec.params.turb.alfa, TurbParams::default().alfa);
}

#[test]
fn rsp_create_missing_required_settings_returns_err() {
    let required = [
        ("RSP_mass", "RSP_mass = 4.165d0\n", "controls"),
        ("RSP_Teff", "RSP_Teff = 6050d0\n", "controls"),
        ("RSP_L", "RSP_L = 1438.8d0\n", "controls"),
        ("RSP_X", "RSP_X = 0.73d0\n", "controls"),
        ("RSP_Z", "RSP_Z = 0.007d0\n", "controls"),
        ("Zbase", "Zbase = 0.007d0\n", "kap"),
    ];
    for (missing_name, _, _) in required {
        let mut kap = String::new();
        let mut ctrl = String::new();
        for (name, line, group) in required {
            if name == missing_name {
                continue;
            }
            if group == "kap" {
                kap.push_str(line);
            } else {
                ctrl.push_str(line);
            }
        }
        let text = format!(
            "&star_job\n  create_RSP_model = .true.\n/\n\
             &eos\n/\n&kap\n{kap}/\n&controls\n{ctrl}/\n"
        );
        let s = Scratch::new("rsp_missing_req", &[("head", &text)]);
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        let dir = s.path("head").parent().unwrap().to_path_buf();
        let err = spyres_next_lab::intake::start::parse_rsp_start(
            &c.report,
            Some(&dir),
        )
        .unwrap_err();
        assert!(
            err.contains(missing_name),
            "missing {missing_name}: err={err}"
        );
    }
}

#[test]
fn mix_factor_zero_switches_composition_mixing_off_and_other_factors_are_refused(
) {
    let read = |controls: &str| {
        let s = Scratch::new(
            "mix_factor",
            &[(
                "head",
                &format!("&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n{controls}/\n"),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    // MESA's default 1 leaves mixing on.
    let c = read("");
    assert!(c.config.mix_composition);
    assert!(!c.report.refused_keys().contains("mix_factor"));
    // 0 (`struct_burn_mix.f90:80`): honoured, mixing off, the limits'
    // factor 0 as the relaxes set it.
    let c = read("  mix_factor = 0\n");
    let k = class_of(&c, "controls", "mix_factor");
    assert!(k.starts_with("Honoured("), "{k}");
    assert!(k.contains("mixing of the composition is off"), "{k}");
    assert!(!c.config.mix_composition);
    assert_eq!(c.config.mesa_controls.mix_factor, 0.0);
    // Any other factor would scale sig (`mix_info.f90:1419`): refused.
    let c = read("  mix_factor = 0.5\n");
    assert!(c.report.refused_keys().contains("mix_factor"));
    assert!(c.config.mix_composition);
}

#[test]
fn solver_tuning_and_switched_off_controls_are_classed_and_live_ones_stay_refused(
) {
    let read = |star_job: &str, controls: &str| {
        let s = Scratch::new(
            "small",
            &[(
                "head",
                &format!("&star_job\n{star_job}/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n{controls}/\n"),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let starts = |c: &CaseConfig, g: &str, n: &str, p: &str| {
        let k = class_of(c, g, n);
        assert!(k.starts_with(p), "{n}: {k}");
    };
    let c = read(
        "  new_Z = 0.03\n  dump_missing_metals_into_heaviest = .false.\n",
        "  convergence_ignore_equL_residuals = .true.\n  scale_max_correction = 0.1\n  ignore_species_in_max_correction = .true.\n  warning_limit_for_max_residual = 1d99\n  op_split_burn_min_T = 1d9\n  gradT_excess_f2 = 1d-2\n",
    );
    starts(&c, "star_job", "new_z", "Inert(");
    starts(
        &c,
        "star_job",
        "dump_missing_metals_into_heaviest",
        "Borrowed(",
    );
    starts(
        &c,
        "controls",
        "convergence_ignore_equl_residuals",
        "Shortcut(",
    );
    starts(&c, "controls", "scale_max_correction", "Shortcut(");
    starts(
        &c,
        "controls",
        "ignore_species_in_max_correction",
        "Shortcut(",
    );
    starts(&c, "controls", "warning_limit_for_max_residual", "Inert(");
    starts(&c, "controls", "op_split_burn_min_t", "Inert(");
    starts(&c, "controls", "gradt_excess_f2", "Inert(");
    // The gradr latch is honoured off, as MESA's default (`#2222`).
    starts(
        &c,
        "controls",
        "make_gradr_sticky_in_solver_iters",
        "Honoured(",
    );
    assert_eq!(c.config.gradr_sticky, (false, 1e99));
    // With the switches on, the start-state and shortcut classes apply.
    let c = read(
        "  new_Z = 0.03\n  change_initial_Z = .true.\n",
        "  op_split_burn = .true.\n  op_split_burn_min_T = 1d9\n  op_split_burn_min_T_for_variable_T_solver = 1d10\n  okay_to_reduce_gradT_excess = .true.\n  gradT_excess_f2 = 1d-2\n  make_gradr_sticky_in_solver_iters = .true.\n  min_logT_for_make_gradr_sticky_in_solver_iters = 9.5d0\n",
    );
    // `change_initial_Z` scales a loaded model's metals (`set_z`).
    starts(&c, "star_job", "new_z", "Honoured(");
    // The split burn of the hot cells is ported (`#2205`); its
    // constant-density branch is not, and a threshold that selects it is
    // refused by name.
    starts(&c, "controls", "op_split_burn", "Honoured(");
    starts(&c, "controls", "op_split_burn_min_t", "Honoured(");
    starts(&c, "controls", "fe56ec_fake_factor", "Honoured(");
    // Both keys of the gradr latch reach the configuration (`#2222`).
    starts(
        &c,
        "controls",
        "make_gradr_sticky_in_solver_iters",
        "Honoured(",
    );
    starts(
        &c,
        "controls",
        "min_logt_for_make_gradr_sticky_in_solver_iters",
        "Honoured(",
    );
    assert_eq!(c.config.gradr_sticky, (true, 9.5));
    let refused = c.report.refused_keys();
    // The excess reduction is ported (`#2225`): both keys reach the
    // configuration.
    starts(&c, "controls", "okay_to_reduce_gradt_excess", "Honoured(");
    starts(&c, "controls", "gradt_excess_f2", "Honoured(");
    assert_eq!(
        c.config.gradt_excess.map(|g| (g.f1, g.f2)),
        Some((1e-4, 1e-2))
    );
    // lambda1 = -1 (full boost) is taken as set; an optical-depth limit
    // away from -99 is refused.
    let e = read(
        "",
        "  okay_to_reduce_gradT_excess = .true.\n  gradT_excess_lambda1 = -1\n",
    );
    assert_eq!(e.config.gradt_excess.map(|g| g.lambda1), Some(-1.0));
    let e = read(
        "",
        "  okay_to_reduce_gradT_excess = .true.\n  gradT_excess_max_log_tau_full_off = 1d0\n",
    );
    assert!(e
        .report
        .refused_keys()
        .contains("gradt_excess_max_log_tau_full_off"));
    assert!(
        refused.contains("op_split_burn_min_t_for_variable_t_solver"),
        "{refused:?}"
    );
    assert_eq!(
        c.config.op_split.map(|o| (o.min_t, o.burn.max_steps)),
        Some((1e9, 20000)),
        "MESA's burn_steps_hard_limit default caps the split burn"
    );
}

#[test]
fn c13_pocket_s_mesh_functions_of_composition_reach_the_remesher() {
    use spyres_next_star::remesh::XaFunction;
    let c = CaseConfig::read(
        &header("c13_pocket", "inlist_c13_pocket_header"),
        &inputs(),
    )
    .unwrap();
    for k in [
        "xa_function_species",
        "xa_function_weight",
        "xa_function_param",
    ] {
        assert!(!c.report.refused_keys().contains(k), "{k} refused");
    }
    // inlist_TP_AGB:4-15 over MESA's defaults (slot 1 he4, 30, 1e-2).
    let slot = |s: &str, weight: f64, param: f64| XaFunction {
        species: s.to_owned(),
        weight,
        param,
    };
    let want = [
        slot("h1", 5.0, 3e-4),
        slot("he4", 5.0, 1e-2),
        slot("c13", 4.0, 1e-3),
        slot("n14", 3.0, 1e-2),
    ];
    assert_eq!(c.config.mesh_xa.len(), 9);
    assert_eq!(c.config.mesh_xa[..4], want);
    // Slots 5-9 make no function (MESA's empty name and weight 0).
    assert!(c.config.mesh_xa[4..]
        .iter()
        .all(|f| f.species.is_empty() && f.weight == 0.0 && f.param == 0.0));
    let line = c
        .report
        .lines
        .iter()
        .find(|l| l.name == "xa_function_species(3)")
        .expect("line");
    assert!(
        format!("{:?}", line.class).contains("c13 4e0 1e-3"),
        "{:?}",
        line.class
    );
}

#[test]
fn a_case_at_mesa_s_mesh_functions_keeps_the_remesher_default() {
    let c =
        CaseConfig::read(&header("timing", "inlist_timing_header"), &inputs())
            .unwrap();
    // No slot is set, so the intake leaves the remesher's default.
    assert_eq!(
        c.config.mesh_xa,
        spyres_next_star::remesh::MeshControls::default().xa
    );
}

#[test]
fn a_mesh_function_of_an_unknown_nuclide_is_reported_as_mesa_s_warning() {
    let s = scratch_case(
        "xa_unknown",
        "  xa_function_species(2) = 'he5'\n  xa_function_weight(2) = 10\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let line = c
        .report
        .lines
        .iter()
        .find(|l| l.name.starts_with("xa_function_"))
        .expect("line");
    let text = format!("{:?}", line.class);
    assert!(
        text.contains("'he5' is not a nuclide name")
            && text.contains("unknown species name for mesh function"),
        "{text}"
    );
    // Slot 2 takes MESA's starting param 0 (ctrls_io.f90:740), not slot 1's.
    assert_eq!(c.config.mesh_xa[1].param, 0.0);
}

#[test]
fn xa_mesh_delta_coeff_away_from_its_default_is_refused() {
    let s = scratch_case("xa_coeff", "  xa_mesh_delta_coeff(1) = 0.5\n");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(
        c.report
            .refused_keys()
            .iter()
            .any(|k| k.starts_with("xa_mesh_delta_coeff")),
        "{:?}",
        c.report.refused_keys()
    );
}

#[test]
fn special_rate_tables_cover_every_slot_and_factors_only_the_counted_ones() {
    // MESA reads the table of every slot (rates_lib.f90:142-148) and sets
    // factors for slots 1..=num_special_rate_factors only
    // (run_star_support.f90:1506-1523).
    let read = |star_job: &str| {
        let s = Scratch::new(
            "special",
            &[(
                "head",
                &format!("&star_job\n{star_job}/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n"),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let c = read(
        "  num_special_rate_factors = 1\n  reaction_for_special_factor(1) = 'r_c12_ag_o16'\n  special_rate_factor(1) = 1.5\n  filename_of_special_rate(1) = 'c12ag_deboer_sigma_0p0_2000_Tgrid.dat'\n  reaction_for_special_factor(2) = 'r_he4_he4_he4_to_c12'\n  special_rate_factor(2) = 3\n  filename_of_special_rate(2) = 'r_he4_he4_he4_to_c12_cf88.txt'\n",
    );
    let sr = &c.config.special_rates;
    assert_eq!(
        sr.tables,
        vec![
            (
                "r_c12_ag_o16".to_owned(),
                "c12ag_deboer_sigma_0p0_2000_Tgrid.dat".to_owned()
            ),
            (
                "r_he4_he4_he4_to_c12".to_owned(),
                "r_he4_he4_he4_to_c12_cf88.txt".to_owned()
            ),
        ]
    );
    assert_eq!(sr.factors, vec![("r_c12_ag_o16".to_owned(), 1.5)]);
    for (n, p) in [
        ("reaction_for_special_factor(2)", "Borrowed("),
        ("filename_of_special_rate(1)", "Borrowed("),
        ("special_rate_factor(2)", "Honoured("),
        ("num_special_rate_factors", "Honoured("),
    ] {
        let k = class_of(&c, "star_job", n);
        assert!(k.starts_with(p), "{n}: {k}");
    }
    // A nonexistent local rate_tables_dir is refused on rate_tables_dir.
    let c = read(
        "  rate_tables_dir = 'tables_x'\n  reaction_for_special_factor(1) = 'r_c12_ag_o16'\n  filename_of_special_rate(1) = 'x.dat'\n",
    );
    assert!(
        c.report.refused_keys().contains("rate_tables_dir"),
        "{:?}",
        c.report.refused_keys()
    );
}

#[test]
fn custom_rates_nco_flash_header_has_no_refusals_and_pc_limit_gates_on_use_pc()
{
    let h = header("custom_rates", "inlist_NCO_flash_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    assert_eq!(c.report.refused_keys(), keys(&[]));
    assert!(
        class_of(&c, "eos", "mass_fraction_limit_for_pc").starts_with("Inert(")
    );
    assert!(class_of(&c, "star_job", "rate_cache_suffix").starts_with("Inert("));
    assert!(
        class_of(&c, "star_job", "rate_tables_dir").starts_with("Borrowed(")
    );
    let rdir = c
        .config
        .special_rates
        .rate_tables_dir
        .as_ref()
        .expect("rate_tables_dir set");
    assert!(
        rdir.ends_with("tables_hashimoto") && rdir.is_dir(),
        "{}",
        rdir.display()
    );
    assert!(class_of(&c, "controls", "delta_log_eps_nuc_limit")
        .starts_with("Honoured("));

    // When use_PC = .true., mass_fraction_limit_for_PC must stay refused.
    let s = scratch_case(
        "pc_limit_on",
        "  use_pc = .true.\n  mass_fraction_limit_for_pc = 1d-5\n",
    );
    let pc_on_inlist = s.path("head").with_file_name("pc_on_head");
    let text = "&star_job\n/\n&eos\n  use_pc = .true.\n  mass_fraction_limit_for_pc = 1d-5\n/\n&kap\n/\n&controls\n/\n";
    std::fs::write(&pc_on_inlist, text).unwrap();
    let c_on = CaseConfig::read(&pc_on_inlist, &inputs()).unwrap();
    assert!(
        c_on.report
            .refused_keys()
            .contains("mass_fraction_limit_for_pc"),
        "{:?}",
        c_on.report.refused_keys()
    );
}

#[test]
#[allow(clippy::float_cmp)]
fn diffusion_heating_is_read_with_mesas_default_on_and_adds_a_term_only_where_the_start_energy_lacks_it(
) {
    use spyres_next_star::recipe::StartEnergy;
    // The case takes every setting, do_diffusion_heating (MESA's default
    // .true.) included.
    let h = header("1.5M_with_diffusion", "inlist_1.5M_with_diffusion_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    assert_eq!(c.report.refused_keys(), keys(&[]));
    assert!(c.config.diffusion.as_ref().expect("diffusion").heating);
    // The held start energy (before diffusion) already holds the heat.
    assert_eq!(c.config.diffusion_heat(), 0.0);
    let s = scratch_case(
        "dheat_off",
        "  do_element_diffusion = .true.\n  do_diffusion_heating = .false.\n",
    );
    let off = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    // Refused by name until its effect on a whole run is confirmed.
    assert!(off.report.refused_keys().contains("do_diffusion_heating"));
    assert!(!off.config.diffusion.as_ref().expect("diffusion").heating);
    assert_eq!(off.config.diffusion_heat(), -1.0);
    // A start energy taken with the try's composition (after diffusion)
    // lacks it: heating on adds MESA's eps_diffusion, off adds nothing.
    let mut on = c.config.clone();
    on.start_energy = StartEnergy::TrialComposition;
    assert_eq!(on.diffusion_heat(), 1.0);
    let mut off = off.config.clone();
    off.start_energy = StartEnergy::TrialComposition;
    assert_eq!(off.diffusion_heat(), 0.0);
    // Without element diffusion there is no term.
    let s = scratch_case("dheat_nodiff", "  do_diffusion_heating = .true.\n");
    let none = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(none.config.diffusion_heat(), 0.0);
}

#[test]
#[allow(clippy::float_cmp)]
fn wd_sedimentation_heating_is_taken_with_heating_off_and_refused_with_it_on() {
    use spyres_next_star::element_diffusion::star_step::Sedimentation;
    let s = scratch_case(
        "wdsed_on",
        "  do_element_diffusion = .true.\n  do_diffusion_heating = .false.\n  \
         do_WD_sedimentation_heating = .true.\n  \
         min_xa_for_WD_sedimentation_heating = 2d-5\n  \
         eps_WD_sedimentation_factor = 0.5\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for k in [
        "do_diffusion_heating",
        "do_wd_sedimentation_heating",
        "min_xa_for_wd_sedimentation_heating",
        "eps_wd_sedimentation_factor",
    ] {
        assert!(!c.report.refused_keys().contains(k), "{k} refused");
    }
    let d = c.config.diffusion.as_ref().expect("diffusion");
    assert!(!d.heating);
    assert_eq!(
        d.sedimentation,
        Some(Sedimentation {
            min_xa: 2e-5,
            factor: 0.5
        })
    );
    // The held start energy holds diffusion's change, which is not heat.
    assert_eq!(c.config.diffusion_heat(), -1.0);
    // MESA stops on both together (element_diffusion.f90:375-379).
    let s = scratch_case(
        "wdsed_heat",
        "  do_element_diffusion = .true.\n  do_diffusion_heating = .true.\n  \
         do_WD_sedimentation_heating = .true.\n",
    );
    let both = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(both.report.refused_keys().contains("do_diffusion_heating"));
    // Off by default.
    let h = header("1.5M_with_diffusion", "inlist_1.5M_with_diffusion_header");
    let c = CaseConfig::read(&h, &inputs()).unwrap();
    assert_eq!(c.config.diffusion.expect("diffusion").sedimentation, None);
}

#[test]
fn skye_solid_mixing_rule_takes_mesas_two_rules_and_refuses_others() {
    use spyres_next_star::recipe::SkyeSolidMixingRule;
    let read = |tag: &str, rule: &str| {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n/\n&eos\n  Skye_solid_mixing_rule = '{rule}'\n/\n\
                     &kap\n  Zbase = 0.02\n/\n&controls\n/\n"
                ),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let ogata = read("skye_ogata", "Ogata");
    assert!(!ogata
        .report
        .refused_keys()
        .contains("skye_solid_mixing_rule"));
    assert_eq!(
        ogata.config.skye_solid_mixing_rule,
        SkyeSolidMixingRule::Ogata
    );
    assert_eq!(
        ogata.config.eos_config().skye.skye_solid_mixing_rule,
        SkyeSolidMixingRule::Ogata
    );
    let pc = read("skye_pc", "PC");
    assert!(!pc.report.refused_keys().contains("skye_solid_mixing_rule"));
    assert_eq!(
        pc.config.eos_config().skye.skye_solid_mixing_rule,
        SkyeSolidMixingRule::Pc
    );
    // MESA compares the strings as written.
    let bad = read("skye_lower", "ogata");
    assert!(bad.report.refused_keys().contains("skye_solid_mixing_rule"));
}

#[test]
#[allow(clippy::float_cmp)]
fn eps_mdot_leak_frac_factor_honours_nonnegative_and_refuses_invalid_by_name() {
    for val in ["0.0", "0.5", "1.0"] {
        let s = scratch_case(
            &format!("emlf_ok_{}", val.replace('.', "_")),
            &format!("  eps_mdot_leak_frac_factor = {val}\n"),
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        assert!(
            !c.report
                .refused_keys()
                .contains("eps_mdot_leak_frac_factor"),
            "{val}: {:?}",
            c.report.refused_keys()
        );
        assert_eq!(
            c.config.eps_mdot_leak_frac_factor,
            val.parse::<f64>().unwrap()
        );
    }
    let s_neg =
        scratch_case("emlf_bad_neg", "  eps_mdot_leak_frac_factor = -0.1\n");
    let c = CaseConfig::read(&s_neg.path("head"), &inputs()).unwrap();
    assert!(
        c.report
            .refused_keys()
            .contains("eps_mdot_leak_frac_factor"),
        "-0.1: {:?}",
        c.report.refused_keys()
    );
    assert!(
        c.report.summary().contains("eps_mdot_leak_frac_factor"),
        "{}",
        c.report.summary()
    );
    // `NaN` is rejected earlier by the Fortran literal reader.
    let s_nan =
        scratch_case("emlf_bad_nan", "  eps_mdot_leak_frac_factor = NaN\n");
    let err = CaseConfig::read(&s_nan.path("head"), &inputs())
        .unwrap_err()
        .to_string();
    assert!(err.contains("NaN"), "{err}");
}

#[test]
fn steps_before_use_tdc_is_honoured_when_positive_and_overrides_the_inlists_mlt_option(
) {
    use spyres_next_lab::intake::Class;
    use spyres_next_star::mlt::MltOption;
    let class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.name == name)
            .map(|l| l.class.clone())
            .unwrap()
    };
    // N > 0 makes MESA run 'TDC' (with 'Cox' before the switch) whatever
    // MLT_option says (evolve.f90:390-396, controls.defaults:2339).
    let s = scratch_case(
        "tdc_steps",
        "  MLT_option = 'Henyey'\n  steps_before_use_TDC = 30\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(!refused.contains("steps_before_use_tdc"), "{refused:?}");
    assert!(!refused.contains("mlt_option"), "{refused:?}");
    assert_eq!(c.config.steps_before_use_tdc, 30);
    assert!(matches!(c.config.conv.option, MltOption::Tdc(_)));
    for name in ["steps_before_use_tdc", "mlt_option"] {
        assert!(
            matches!(class(&c, name), Class::Honoured(_)),
            "{name}: {:?}",
            class(&c, name)
        );
    }
    assert!(
        c.config
            .settings()
            .iter()
            .any(|(k, v)| *k == "steps_before_use_tdc" && v == "30"),
        "no settings entry"
    );
    // At 0 (MESA's default) or below it does nothing.
    for (tag, n) in [("tdc_steps0", "0"), ("tdc_steps_neg", "-2")] {
        let s = scratch_case(
            tag,
            &format!("  MLT_option = 'Henyey'\n  steps_before_use_TDC = {n}\n"),
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        assert_eq!(c.config.steps_before_use_tdc, 0, "{n}");
        assert_eq!(c.config.conv.option, MltOption::Henyey, "{n}");
        assert!(
            matches!(
                class(&c, "steps_before_use_tdc"),
                Class::AtDefault(_) | Class::Inert(_)
            ),
            "{n}"
        );
    }
}

#[test]
fn user_kap_grid_controls_are_inert_for_builtin_prefix_and_refused_for_custom()
{
    use spyres_next_lab::intake::Class;
    const USER_KEYS: [&str; 5] = [
        "user_num_kap_xs",
        "user_kap_xs",
        "user_num_kap_zs",
        "user_kap_zs",
        "user_num_kap_xs_for_this_z",
    ];
    let user_block = "\
  user_num_kap_Xs = 8\n\
  user_num_kap_Zs = 4\n\
  user_num_kap_Xs_for_this_Z = 8, 8, 8, 8\n\
  user_kap_Xs = 0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.8, 0.9\n\
  user_kap_Zs = 0.0, 0.0001, 0.0003, 0.001\n";

    // Unset (default 'gs98') and explicit 'gs98' classify all 5 as Inert.
    for (tag, prefix_line) in [
        ("user_kap_default", ""),
        ("user_kap_gs98", "  kap_file_prefix = 'gs98'\n"),
    ] {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.0001\n\
                     {prefix_line}{user_block}/\n&controls\n/\n"
                ),
            )],
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        let refused = c.report.refused_keys();
        for key in USER_KEYS {
            assert!(!refused.contains(key), "{tag}: {key} refused");
            let matches: Vec<_> = c
                .report
                .lines
                .iter()
                .filter(|l| {
                    l.name == key || l.name.starts_with(&format!("{key}("))
                })
                .collect();
            assert!(!matches.is_empty(), "{tag}: missing {key}");
            for line in matches {
                assert!(
                    matches!(line.class, Class::Inert(_)),
                    "{tag}: {} got {:?}",
                    line.name,
                    line.class
                );
            }
        }
    }

    // Custom (non-built-in) prefix keeps all 5 refused.
    let s = Scratch::new(
        "user_kap_custom",
        &[(
            "head",
            &format!(
                "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.0001\n\
                 kap_file_prefix = 'custom_grid'\n{user_block}/\n\
                 &controls\n/\n"
            ),
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(refused.contains("kap_file_prefix"), "{refused:?}");
    for key in USER_KEYS {
        assert!(refused.contains(key), "custom: {key} must stay refused");
    }

    // Real low_z part 2 has zero refused &kap keys.
    let lz =
        CaseConfig::read(&header("low_z", "inlist_low_Z_header"), &inputs())
            .unwrap();
    let lz_kap_refused: Vec<&str> = lz
        .report
        .lines
        .iter()
        .filter(|l| {
            l.group == "kap" && matches!(l.class, Class::Refused { .. })
        })
        .map(|l| l.name.as_str())
        .collect();
    assert!(lz_kap_refused.is_empty(), "{lz_kap_refused:?}");
    let summary = lz.report.summary();
    for key in USER_KEYS {
        assert!(
            summary.contains(&format!("inert &kap {key}"))
                && summary.contains("custom (non-built-in) kap_file_prefix"),
            "missing inert line for {key} in summary:\n{summary}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn nonactive_g18_b2_keys_are_inert_only_when_unused_and_not_paired() {
    use spyres_next_lab::intake::Class;
    let line_class = |c: &CaseConfig, group: &str, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == group && l.name == name)
            .unwrap_or_else(|| panic!("missing &{group} {name}"))
            .class
            .clone()
    };

    // Dead/overwritten controls are inert even when set away from default.
    let s = Scratch::new(
        "nonactive_dead",
        &[(
            "head",
            "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n  \
             gold2_solver_iters_timestep_limit = 20\n  \
             max_q_for_k_below_const_q = 0.995\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for key in [
        "gold2_solver_iters_timestep_limit",
        "max_q_for_k_below_const_q",
    ] {
        assert!(!c.report.refused_keys().contains(key), "{key} refused");
        assert!(matches!(line_class(&c, "controls", key), Class::Inert(_)));
    }

    // mass_change_full_{on,off}_dt are inert with no wind scheme and stay
    // refused when a wind scheme is set.
    let s = Scratch::new(
        "nonactive_wind_off",
        &[(
            "head",
            "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n  \
             mass_change_full_on_dt = 1d7\n  \
             mass_change_full_off_dt = 1d6\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for key in ["mass_change_full_on_dt", "mass_change_full_off_dt"] {
        assert!(!c.report.refused_keys().contains(key), "{key} refused");
        assert!(matches!(line_class(&c, "controls", key), Class::Inert(_)));
    }
    let s = Scratch::new(
        "nonactive_wind_on",
        &[(
            "head",
            "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n  \
             hot_wind_scheme = 'Dutch'\n  \
             mass_change_full_on_dt = 1d7\n  \
             mass_change_full_off_dt = 1d6\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for key in ["mass_change_full_on_dt", "mass_change_full_off_dt"] {
        assert!(
            c.report.refused_keys().contains(key),
            "{key} must stay refused with wind scheme on"
        );
    }

    // new_rotation_flag is inert when both change flags are false even if a
    // near-ZAMS rotation trigger fires, and stays refused when either change
    // flag is true.
    let s = Scratch::new(
        "nonactive_rot_near_zams",
        &[(
            "head",
            "&star_job\n  new_rotation_flag = .true.\n  \
             change_rotation_flag = .false.\n  \
             change_initial_rotation_flag = .false.\n  \
             near_zams_relax_initial_surface_rotation_v = .true.\n  \
             new_surface_rotation_v = 10\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n\
             /\n&controls\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(!refused.contains("new_rotation_flag"), "{refused:?}");
    assert!(matches!(
        line_class(&c, "star_job", "new_rotation_flag"),
        Class::Inert(_)
    ));
    assert!(
        refused.contains("near_zams_relax_initial_surface_rotation_v"),
        "{refused:?}"
    );
    let s = Scratch::new(
        "nonactive_rot_change_on",
        &[(
            "head",
            "&star_job\n  new_rotation_flag = .true.\n  \
             change_rotation_flag = .true.\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n\
             /\n&controls\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(c.report.refused_keys().contains("new_rotation_flag"));

    // set_cumulative_energy_error_at_step is inert when max_abs_rel_run_E_err
    // is off (default <= 0 or >= 1e99) and refused when the stop is active.
    for (tag, ctrl, expect_inert) in [
        ("nonactive_cee_default", "", true),
        (
            "nonactive_cee_1e99",
            "  max_abs_rel_run_E_err = 1d99\n",
            true,
        ),
        (
            "nonactive_cee_active",
            "  max_abs_rel_run_E_err = 1d-2\n",
            false,
        ),
    ] {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n  set_cumulative_energy_error_at_step = 1\n/\n\
                     &eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n{ctrl}/\n"
                ),
            )],
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        let cls =
            line_class(&c, "star_job", "set_cumulative_energy_error_at_step");
        if expect_inert {
            assert!(
                !c.report
                    .refused_keys()
                    .contains("set_cumulative_energy_error_at_step"),
                "{tag}"
            );
            assert!(matches!(cls, Class::Inert(_)), "{tag}: {cls:?}");
        } else {
            assert!(
                c.report
                    .refused_keys()
                    .contains("set_cumulative_energy_error_at_step"),
                "{tag}"
            );
            assert!(matches!(cls, Class::Refused { .. }), "{tag}: {cls:?}");
        }
    }

    // mix_factor and dxdt_nuc_factor are no longer paired-refusal phantoms;
    // dxdt_nuc_factor = 0 is applied by the network (net.f90:374-379), and
    // mix_factor = 0 switches composition mixing off (struct_burn_mix.f90:
    // 80), so neither is refused.
    for (tag, set_key, other_key, set_refused) in [
        ("nonactive_mix_only", "mix_factor", "dxdt_nuc_factor", false),
        (
            "nonactive_dxdt_only",
            "dxdt_nuc_factor",
            "mix_factor",
            false,
        ),
    ] {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                     &controls\n  {set_key} = 0\n/\n"
                ),
            )],
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        let refused = c.report.refused_keys();
        assert_eq!(
            refused.contains(set_key),
            set_refused,
            "{tag}: {refused:?}"
        );
        assert!(!refused.contains(other_key), "{tag}: {refused:?}");
    }
}

#[test]
fn create_initial_model_controls_are_classified_and_validated() {
    use spyres_next_lab::intake::Class;
    let line_class = |c: &CaseConfig, group: &str, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == group && l.name == name)
            .unwrap_or_else(|| panic!("missing &{group} {name}"))
            .class
            .clone()
    };

    let s = Scratch::new(
        "create_init_model_on",
        &[(
            "head",
            "&star_job\n  create_initial_model = .true.\n  \
             mass_in_gm_for_create_initial_model = 1.9892d31\n  \
             radius_in_cm_for_create_initial_model = 3.5d10\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.0001\n/\n\
             &controls\n  initial_z = 0.0001\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for key in [
        "create_initial_model",
        "mass_in_gm_for_create_initial_model",
        "radius_in_cm_for_create_initial_model",
    ] {
        assert!(
            matches!(line_class(&c, "star_job", key), Class::Honoured(_)),
            "{key}: {:?}",
            line_class(&c, "star_job", key)
        );
    }
    let req = c
        .initial_model_start()
        .expect("parse ok")
        .expect("Some(req)");
    assert_eq!(req.spec.mass_g, 1.9892e31);
    assert_eq!(req.spec.radius_cm, 3.5e10);
    assert_eq!(req.spec.initial_z, 0.0001);
    assert_eq!(req.spec.relax_num_steps, 10);

    let s_off = Scratch::new(
        "create_init_model_off",
        &[(
            "head",
            "&star_job\n  create_initial_model = .false.\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.0001\n/\n&controls\n/\n",
        )],
    );
    let c_off = CaseConfig::read(&s_off.path("head"), &inputs()).unwrap();
    assert!(matches!(
        line_class(&c_off, "star_job", "create_initial_model"),
        Class::Inert(_)
    ));
    assert!(c_off.initial_model_start().expect("ok").is_none());

    let s_bad = Scratch::new(
        "create_init_model_bad",
        &[(
            "head",
            "&star_job\n  create_initial_model = .true.\n  \
             mass_in_gm_for_create_initial_model = 0\n  \
             radius_in_cm_for_create_initial_model = 3.5d10\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.0001\n/\n&controls\n/\n",
        )],
    );
    let c_bad = CaseConfig::read(&s_bad.path("head"), &inputs()).unwrap();
    assert!(c_bad.report.refused_keys().contains("create_initial_model"));
    assert!(c_bad.initial_model_start().is_err());

    // Non-default &eos override is refused by name (matching pre-MS intake).
    let s_eos = Scratch::new(
        "create_init_model_eos",
        &[(
            "head",
            "&star_job\n  create_initial_model = .true.\n  \
             mass_in_gm_for_create_initial_model = 1.9892d31\n  \
             radius_in_cm_for_create_initial_model = 3.5d10\n/\n\
             &eos\n  use_Skye = .false.\n/\n&kap\n  Zbase = 0.0001\n/\n\
             &controls\n  initial_z = 0.0001\n/\n",
        )],
    );
    let c_eos = CaseConfig::read(&s_eos.path("head"), &inputs()).unwrap();
    let eos_err = c_eos.initial_model_start().unwrap_err();
    assert!(eos_err.contains("use_skye"), "{eos_err}");

    // initial_model_relax_num_steps <= 0 is valid (skips relax in MESA).
    for (tag, steps, expect) in [
        ("create_init_model_relax_0", "0", 0),
        ("create_init_model_relax_neg", "-5", -5),
    ] {
        let s_r = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n  create_initial_model = .true.\n  \
                     mass_in_gm_for_create_initial_model = 1.9892d31\n  \
                     radius_in_cm_for_create_initial_model = 3.5d10\n  \
                     initial_model_relax_num_steps = {steps}\n/\n\
                     &eos\n/\n&kap\n  Zbase = 0.0001\n/\n\
                     &controls\n  initial_z = 0.0001\n/\n"
                ),
            )],
        );
        let c_r = CaseConfig::read(&s_r.path("head"), &inputs()).unwrap();
        let req_r = c_r
            .initial_model_start()
            .expect("parse ok")
            .expect("Some(req)");
        assert_eq!(req_r.spec.relax_num_steps, expect, "{tag}");
    }
}

#[test]
fn relax_initial_mass_refuses_accrete_same_as_surface_false() {
    let s = Scratch::new(
        "relax_acc_false",
        &[(
            "head",
            "&star_job\n  relax_initial_mass = .true.\n  new_mass = 1.5\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.02\n/\n\
             &controls\n  accrete_same_as_surface = .false.\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(
        refused.contains("accrete_same_as_surface"),
        "expected accrete_same_as_surface refused: {refused:?}"
    );
}

#[test]
fn relax_mass_refuses_accrete_same_as_surface_false() {
    let s = Scratch::new(
        "relax_mass_acc_false",
        &[(
            "head",
            "&star_job\n  relax_mass = .true.\n  new_mass = 1.5\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.02\n/\n\
             &controls\n  accrete_same_as_surface = .false.\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let refused = c.report.refused_keys();
    assert!(
        refused.contains("accrete_same_as_surface"),
        "expected accrete_same_as_surface refused: {refused:?}"
    );
}

#[test]
fn gyre_envelope_steps_and_remove_center_controls_are_classified() {
    use spyres_next_lab::intake::Class;
    let line_class = |c: &CaseConfig, group: &str, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == group && l.name == name)
            .unwrap_or_else(|| panic!("missing &{group} {name}"))
            .class
            .clone()
    };

    for (tag, steps, expect_opt) in [
        ("gyre_steps_0", "0", Some(0)),
        ("gyre_steps_5", "5", Some(5)),
        ("gyre_steps_neg", "-1", None),
    ] {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n  steps_to_take_before_terminate = {steps}\n/\n\
                     &eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n"
                ),
            )],
        );
        let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
        assert_eq!(c.stops.steps_to_take_before_terminate, expect_opt, "{tag}");
        let cls = line_class(&c, "star_job", "steps_to_take_before_terminate");
        if expect_opt.is_some() {
            assert!(matches!(cls, Class::Honoured(_)), "{tag}: {cls:?}");
        } else {
            assert!(matches!(cls, Class::Inert(_)), "{tag}: {cls:?}");
        }
    }

    let s = Scratch::new(
        "gyre_rm_center_on",
        &[(
            "head",
            "&star_job\n  remove_initial_center_by_temperature = 2d6\n  \
             remove_center_adjust_L_center = .false.\n  \
             remove_center_set_zero_v_center = .true.\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for key in [
        "remove_initial_center_by_temperature",
        "remove_center_adjust_l_center",
        "remove_center_set_zero_v_center",
    ] {
        assert!(
            matches!(line_class(&c, "star_job", key), Class::Honoured(_)),
            "{key}: {:?}",
            line_class(&c, "star_job", key)
        );
    }

    let s_zero = Scratch::new(
        "gyre_rm_center_zero",
        &[(
            "head",
            "&star_job\n  remove_initial_center_by_temperature = 0\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n",
        )],
    );
    let c_zero = CaseConfig::read(&s_zero.path("head"), &inputs()).unwrap();
    assert!(matches!(
        line_class(&c_zero, "star_job", "remove_initial_center_by_temperature"),
        Class::Inert(_)
    ));

    let s_neg = Scratch::new(
        "gyre_rm_center_neg",
        &[(
            "head",
            "&star_job\n  remove_initial_center_by_temperature = -1d5\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n",
        )],
    );
    let c_neg = CaseConfig::read(&s_neg.path("head"), &inputs()).unwrap();
    assert!(c_neg
        .report
        .refused_keys()
        .contains("remove_initial_center_by_temperature"));
}

#[test]
fn save_model_controls_are_classified_and_parsed() {
    use spyres_next_lab::intake::Class;
    let line_class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == "star_job" && l.name == name)
            .unwrap_or_else(|| panic!("missing &star_job {name}"))
            .class
            .clone()
    };

    let s = Scratch::new(
        "save_model_term",
        &[(
            "head",
            "&star_job\n  save_model_when_terminate = .true.\n  \
             save_model_number = 50\n  \
             save_model_filename = 'bare_he_core.mod'\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.01\n/\n&controls\n  initial_z = 1.4d-2\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    // The saved model's `initial_z` is the control, not `Zbase`.
    assert_eq!(c.initial_z(), Some(1.4e-2));
    for key in [
        "save_model_when_terminate",
        "save_model_number",
        "save_model_filename",
    ] {
        assert!(
            matches!(line_class(&c, key), Class::Honoured(_)),
            "{key}: {:?}",
            line_class(&c, key)
        );
    }
    let sm = c.save_model_spec().expect("parse ok").expect("Some");
    assert_eq!(sm.filename, "bare_he_core.mod");
    assert!(sm.when_terminate);
    assert_eq!(sm.model_number, Some(50));

    let s_off = Scratch::new(
        "save_model_off",
        &[(
            "head",
            "&star_job\n  save_model_when_terminate = .false.\n  \
             save_model_filename = 'unused.mod'\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.01\n/\n&controls\n/\n",
        )],
    );
    let c_off = CaseConfig::read(&s_off.path("head"), &inputs()).unwrap();
    assert!(matches!(
        line_class(&c_off, "save_model_when_terminate"),
        Class::Inert(_)
    ));
    assert!(c_off.save_model_spec().expect("ok").is_none());

    let s_bad = Scratch::new(
        "save_model_undef",
        &[(
            "head",
            "&star_job\n  save_model_when_terminate = .true.\n/\n\
             &eos\n/\n&kap\n  Zbase = 0.01\n/\n&controls\n/\n",
        )],
    );
    let c_bad = CaseConfig::read(&s_bad.path("head"), &inputs()).unwrap();
    assert!(c_bad
        .report
        .refused_keys()
        .contains("save_model_when_terminate"));
    assert!(c_bad.save_model_spec().is_err());
}

/// The make_env controls: the nuclear and neutrino factors set the run
/// (`net.f90:59`, `:180`, `:365-379`, `neu.f90:67`, `:106`), and with
/// `max_abar_for_burning` is taken by the network (and the split burn,
/// #2384);
/// `max_number_retries` and `merge_if_dlnR_too_small` are taken; an
/// accreted composition other than the surface's guards the run against
/// adding mass, and with `accrete_same_as_surface` the rest are inert.
#[test]
fn make_env_factors_retries_merge_and_accretion_are_classified() {
    use spyres_next_lab::intake::Class;
    let read = |tag: &str, ctrl: &str| {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                     &controls\n{ctrl}/\n"
                ),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .unwrap_or_else(|| panic!("missing &controls {name}"))
            .class
            .clone()
    };
    let c = read(
        "menv_on",
        "  eps_nuc_factor = 0\n  dxdt_nuc_factor = 0\n  \
         non_nuc_neu_factor = 0\n  max_abar_for_burning = 55\n  \
         max_number_retries = 20\n  merge_if_dlnR_too_small = .true.\n  \
         accrete_same_as_surface = .false.\n  accretion_zfracs = 0\n  \
         z_fraction_fe = 1d0\n",
    );
    // The scratch case has no extras file, which the gate refuses.
    let refused = c.report.refused_keys();
    assert!(
        refused.iter().all(|k| k == "run_star_extras"),
        "{refused:?}"
    );
    let cfg = &c.config;
    assert_eq!(
        [
            cfg.eps_nuc_factor,
            cfg.dxdt_nuc_factor,
            cfg.non_nuc_neu_factor
        ],
        [0.0; 3]
    );
    assert_eq!(cfg.max_number_retries, Some(20));
    assert!(cfg.mesh_merge_if_dlnr_too_small);
    assert!(cfg
        .not_reached
        .iter()
        .all(|g| g.control != "max_abar_for_burning"));
    assert!(matches!(
        class(&c, "max_abar_for_burning"),
        Class::Honoured(_)
    ));
    // `accretion_zfracs = 0` with `z_fraction_fe = 1`: iron alone.
    let acc = cfg.accretion.as_ref().expect("accreted composition");
    assert_eq!((acc.given.as_ref(), acc.zfracs), (None, 0));
    assert_eq!(acc.z_fractions[25], 1.0);
    assert_eq!(acc.z_fractions.iter().sum::<f64>(), 1.0);
    for n in [
        "accrete_same_as_surface",
        "accretion_zfracs",
        "z_fraction_fe",
    ] {
        assert!(matches!(class(&c, n), Class::Honoured(_)), "{n}");
    }

    assert_eq!(cfg.max_abar_for_burning, 55.0);

    // Burning on: max_abar_for_burning is taken as well; the default
    // accretion takes the surface composition.
    let c = read("menv_burn", "  max_abar_for_burning = 55\n");
    assert!(c
        .config
        .not_reached
        .iter()
        .all(|g| g.control != "max_abar_for_burning"));
    assert!(matches!(
        class(&c, "max_abar_for_burning"),
        Class::Honoured(_)
    ));
    assert_eq!(c.config.max_abar_for_burning, 55.0);
    assert_eq!(c.config.max_number_retries, None);
    assert_eq!(c.config.accretion, None);
    assert!(matches!(class(&c, "z_fraction_fe"), Class::Inert(_)));

    // Given mass fractions, as ns_he writes them.
    let c = read(
        "menv_given",
        "  accrete_same_as_surface = .false.\n  \
         accrete_given_mass_fractions = .true.\n  \
         num_accretion_species = 1\n  accretion_species_xa(1) = 1\n  \
         accretion_species_id(1) = 'he4'\n",
    );
    let acc = c.config.accretion.as_ref().expect("accreted composition");
    assert_eq!(acc.given, Some(vec![("he4".to_owned(), 1.0)]));
    for n in [
        "accrete_given_mass_fractions",
        "num_accretion_species",
        "accretion_species_xa(1)",
        "accretion_species_id(1)",
    ] {
        assert!(matches!(class(&c, n), Class::Honoured(_)), "{n}");
    }
}

#[test]
fn partials_checks_that_never_run_and_schwarzschild_mixing_terms_are_inert() {
    use spyres_next_lab::intake::Class;
    let read = |tag: &str, ctrl: &str| {
        let s = scratch_case(tag, ctrl);
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .unwrap_or_else(|| panic!("missing &controls {name}"))
            .class
            .clone()
    };
    // ns_he's partials controls, with the call number at its default -1.
    let partials = "  solver_test_partials_k = 81\n  \
                    solver_test_partials_iter_number = 9\n  \
                    solver_test_partials_dx_0 = 1d-2\n  \
                    solver_test_partials_var_name = 'all'\n  \
                    solver_test_partials_equ_name = 'all'\n  \
                    solver_test_partials_sink_name = 'si28'\n  \
                    solver_test_partials_k_low = 80\n  \
                    solver_test_partials_k_high = 83\n";
    let names = [
        "solver_test_partials_k",
        "solver_test_partials_iter_number",
        "solver_test_partials_dx_0",
        "solver_test_partials_var_name",
        "solver_test_partials_equ_name",
        "solver_test_partials_sink_name",
        "solver_test_partials_k_low",
        "solver_test_partials_k_high",
    ];
    let c = read("partials_off", partials);
    for n in names {
        assert!(matches!(class(&c, n), Class::Inert(_)), "{n}");
    }
    // With a call number the check runs in MESA: refused.
    let c = read(
        "partials_on",
        &format!("{partials}  solver_test_partials_call_number = 24\n"),
    );
    let refused = c.report.refused_keys();
    for n in names {
        assert!(refused.iter().any(|k| k == n), "{n}: {refused:?}");
    }
    // Thermohaline under the Schwarzschild criterion (ns_c).
    let c = read(
        "th_schwarzschild",
        "  use_Ledoux_criterion = .false.\n  thermohaline_coeff = 2\n  \
         thermohaline_option = 'Kippenhahn'\n",
    );
    for n in ["thermohaline_coeff", "thermohaline_option"] {
        assert!(matches!(class(&c, n), Class::Inert(_)), "{n}");
    }
    // Semiconvection under the Schwarzschild criterion (ns_h's second
    // stage).
    let c = read(
        "sc_schwarzschild",
        "  use_Ledoux_criterion = .false.\n  alpha_semiconvection = 0.1\n",
    );
    for n in ["alpha_semiconvection", "semiconvection_option"] {
        assert!(matches!(class(&c, n), Class::Inert(_)), "{n}");
    }
}

/// `eps_mdot_factor` (MESA default 1) is taken whenever the star's mass
/// can change, a non-zero `mass_change` without a wind scheme included
/// (`evolve.f90:590-597`, `eps_mdot.f90:666`), with the three-region mass
/// rule; with no mass change it is inert.
#[test]
fn eps_mdot_is_taken_whenever_the_mass_can_change() {
    use spyres_next_lab::intake::Class;
    use spyres_next_star::wind_mesh::WindMassRule;
    let read = |tag: &str, ctrl: &str| {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n\
                     &controls\n{ctrl}/\n"
                ),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    let class = |c: &CaseConfig| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == "eps_mdot_factor")
            .unwrap()
            .class
            .clone()
    };
    for (tag, ctrl) in [
        ("mdot_acc", "  mass_change = 1d-9\n"),
        ("mdot_loss", "  mass_change = -1d-10\n"),
    ] {
        let c = read(tag, ctrl);
        assert!(matches!(class(&c), Class::Honoured(_)), "{tag}");
        assert_eq!(c.config.eps_mdot_factor, 1.0, "{tag}");
        assert_eq!(
            c.config.wind_mass_rule,
            WindMassRule::MesaThreeRegion,
            "{tag}"
        );
    }
    let c = read("mdot_none", "");
    assert!(matches!(class(&c), Class::Inert(_)));
    assert_eq!(c.config.eps_mdot_factor, 0.0);
    // MESA's three-region rule is the default with or without eps_mdot
    // (`#2382`).
    assert_eq!(c.config.wind_mass_rule, WindMassRule::MesaThreeRegion);
}

#[test]
fn set_uniform_initial_composition_controls_and_four_case_headers() {
    use spyres_next_lab::intake::Class;
    let line_class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.group == "star_job" && l.name == name)
            .unwrap_or_else(|| panic!("missing &star_job {name}"))
            .class
            .clone()
    };

    // Real test-suite headers for all 4 target cases.
    for (case, header, expects_zfracs_honoured) in [
        ("make_metals", "inlist_make_metals_header", false),
        ("make_he_wd", "inlist_to_he_core_header", false),
        ("starspots", "inlist_starspots_header", true),
        (
            "1.4M_ms_op_mono",
            "inlist_1.4M_ms_initial_model_header",
            true,
        ),
    ] {
        let p = inputs().join("star/test_suite").join(case).join(header);
        let c = CaseConfig::read(&p, &inputs()).unwrap();
        let refused = c.report.refused_keys();
        for key in [
            "set_uniform_initial_composition",
            "initial_h1",
            "initial_h2",
            "initial_he3",
            "initial_he4",
        ] {
            assert!(
                !refused.contains(key),
                "{case}: {key} refused: {refused:?}"
            );
            assert!(
                matches!(line_class(&c, key), Class::Honoured(_)),
                "{case} {key}: {:?}",
                line_class(&c, key)
            );
        }
        assert!(
            !refused.contains("initial_zfracs"),
            "{case}: initial_zfracs refused: {refused:?}"
        );
        assert!(
            !refused.contains("dump_missing_metals_into_heaviest"),
            "{case}: dump_missing_metals_into_heaviest refused: {refused:?}"
        );
        if expects_zfracs_honoured {
            assert!(
                matches!(line_class(&c, "initial_zfracs"), Class::Honoured(_)),
                "{case} initial_zfracs: {:?}",
                line_class(&c, "initial_zfracs")
            );
        }
        let req = c
            .pre_ms_start()
            .expect("pre_ms_start ok")
            .expect("Some(req)");
        let uc = req.spec.overrides.uniform_comp.expect("uniform_comp set");
        assert!(
            uc.dump_missing_metals_into_heaviest,
            "{case}: default dump_missing_metals_into_heaviest must be true"
        );
    }

    // Synthetic checks: explicit dump_missing = .false., off switch, refusals.
    let read = |tag: &str, job: &str| {
        let s = Scratch::new(
            tag,
            &[(
                "head",
                &format!(
                    "&star_job\n{job}/\n&eos\n/\n&kap\n  Zbase = 0.01\n/\n\
                     &controls\n/\n"
                ),
            )],
        );
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };

    let c_dump = read(
        "uc_dump_false",
        "  set_uniform_initial_composition = .true.\n  \
         initial_h1 = 0.72\n  initial_h2 = 0\n  initial_he3 = 0\n  \
         initial_he4 = 0.27\n  dump_missing_metals_into_heaviest = .false.\n",
    );
    assert!(matches!(
        line_class(&c_dump, "dump_missing_metals_into_heaviest"),
        Class::Honoured(_)
    ));

    let c_off = read(
        "uc_off",
        "  set_uniform_initial_composition = .false.\n  initial_h1 = 0.72\n",
    );
    assert!(matches!(
        line_class(&c_off, "set_uniform_initial_composition"),
        Class::Inert(_)
    ));
    assert!(matches!(line_class(&c_off, "initial_h1"), Class::Inert(_)));

    let c_sum = read(
        "uc_bad_sum",
        "  set_uniform_initial_composition = .true.\n  \
         initial_h1 = 0.9\n  initial_h2 = 0\n  initial_he3 = 0\n  \
         initial_he4 = 0.2\n",
    );
    assert!(c_sum
        .report
        .refused_keys()
        .contains("set_uniform_initial_composition"));

    let c_z0 = read(
        "uc_z0",
        "  set_uniform_initial_composition = .true.\n  \
         initial_h1 = 0.72\n  initial_h2 = 0\n  initial_he3 = 0\n  \
         initial_he4 = 0.27\n  initial_zfracs = 0\n",
    );
    assert!(c_z0
        .report
        .refused_keys()
        .contains("set_uniform_initial_composition"));
    assert!(c_z0.report.refused_keys().contains("initial_zfracs"));

    let c_z99 = read(
        "uc_z99",
        "  set_uniform_initial_composition = .true.\n  \
         initial_h1 = 0.72\n  initial_h2 = 0\n  initial_he3 = 0\n  \
         initial_he4 = 0.27\n  initial_zfracs = 99\n",
    );
    assert!(c_z99
        .report
        .refused_keys()
        .contains("set_uniform_initial_composition"));
    assert!(c_z99.report.refused_keys().contains("initial_zfracs"));
}

#[test]
fn the_local_mlt_options_and_none_are_taken_and_others_refused() {
    use spyres_next_star::mlt::MltOption;
    let head = |controls: &str| {
        format!("&star_job\n/\n&controls\n{controls}/\n&kap\n  Zbase = 0.02\n/\n&eos\n/\n")
    };
    let read = |controls: &str| {
        let s = Scratch::new("mltopt", &[("head", &head(controls))]);
        CaseConfig::read(&s.path("head"), &inputs()).unwrap()
    };
    for (name, option) in [
        ("ML1", MltOption::Ml1),
        ("ML2", MltOption::Ml2),
        ("Mihalas", MltOption::Mihalas),
        ("none", MltOption::Radiative),
    ] {
        let c = read(&format!("  MLT_option = '{name}'\n"));
        assert_eq!(c.config.conv.option, option, "{name}");
        assert!(
            !c.report.refused_keys().contains("mlt_option"),
            "{name}: {:?}",
            c.report.refused_keys()
        );
    }
    // MESA compares the strings exactly (`turb/private/mlt.f90:85-106`).
    let c = read("  MLT_option = 'ml2'\n");
    assert!(c.report.refused_keys().contains("mlt_option"));
}

#[test]
fn the_run_record_names_the_predictive_controls_the_core_edge_replaces() {
    use spyres_next_lab::intake::Class;
    let mut c = CaseConfig::read(
        &header("1.5M_with_diffusion", "inlist_1.5M_with_diffusion_header"),
        &inputs(),
    )
    .unwrap();
    // The case has two sets: the core, and the surface zone.
    assert_eq!(c.config.predictive.sets.len(), 2);
    let before = c.report.clone();
    assert!(c
        .report
        .core_edge_replaces(&c.config.predictive_sets_replaced())
        .is_none());
    assert_eq!(c.report, before, "the edge is off: nothing changes");
    c.config.enable_core_edge();
    let replaced = c.config.predictive_sets_replaced();
    assert_eq!(replaced, [0]);
    let note = c.report.core_edge_replaces(&replaced).expect("a line");
    assert!(!note.contains('\n'));
    for n in ["predictive_mix(1)", "predictive_bdy_loc(1)"] {
        assert!(note.contains(n), "{note}");
        let l = c.report.lines.iter().find(|l| l.name == n).unwrap();
        assert!(matches!(l.class, Class::Replaced(_)), "{l:?}");
        assert_eq!(l.label(), "replaced");
    }
    assert!(!note.contains("(2)"), "{note}");
    // The edge reads the threshold: honoured, not replaced.
    assert!(!note.contains("superad_thresh"), "{note}");
    assert_eq!(c.config.core_edge_superad(), Ok(0.005));
    let l = c
        .report
        .lines
        .iter()
        .find(|l| l.name == "predictive_superad_thresh(1)");
    assert!(matches!(l.unwrap().class, Class::Honoured(_)));
    assert_eq!(l.unwrap().label(), "honoured");
    let l = c
        .report
        .lines
        .iter()
        .find(|l| l.name == "predictive_mix(2)");
    assert!(matches!(l.unwrap().class, Class::Honoured(_)));
    assert_eq!(l.unwrap().label(), "honoured");
}

#[test]
fn core_edge_replaces_handles_fortran_logical_variants_and_last_value_wins() {
    use spyres_next_lab::intake::{Class, Line, Report};
    let line = |name: &str, value: &str| Line {
        group: "controls",
        name: name.to_owned(),
        value: value.to_owned(),
        source: "test".to_owned(),
        class: Class::Honoured("test".to_owned()),
    };
    let mut r = Report {
        header: std::path::PathBuf::from("test"),
        lines: vec![
            line("predictive_mix(1)", ".true."),
            line("predictive_mix(1)", ".false."),
            line("predictive_mix(2)", ".TRUE."),
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let note = r.core_edge_replaces(&[0]).expect("slot 2 replaced");
    assert!(!note.contains("(1)"), "{note}");
    assert!(note.contains("predictive_mix(2)"), "{note}");
    assert!(matches!(r.lines[2].class, Class::Replaced(_)));
    assert_eq!(r.lines[2].label(), "replaced");
    assert!(matches!(r.lines[1].class, Class::Honoured(_)));
}

#[test]
fn eos_pc_and_skye_blend_controls_reach_eos_config() {
    let dir = std::env::temp_dir()
        .join(format!("spyres-intake-eos-blends-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let header = dir.join("inlist");
    std::fs::write(
        &header,
        "&star_job\n/\n&controls\n/\n&eos\n  logRho1_PC_limit = 3.1d0\n  logRho2_PC_limit = 2.7d0\n  use_simple_Skye_blends = .true.\n  logRho_min_for_any_Skye = 4.9d0\n  logRho_min_for_all_skye = 5.0d0\n/\n",
    )
    .expect("write inlist");
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let case = spyres_next_lab::intake::CaseConfig::read(&header, &mesa)
        .expect("read inlist");
    let eos = case.config.eos_config();
    assert!((eos.pc.log_rho1_pc_limit - 3.1).abs() <= 1e-15);
    assert!((eos.pc.log_rho2_pc_limit - 2.7).abs() <= 1e-15);
    assert!(eos.skye.use_simple_skye_blends);
    assert!((eos.skye.log_rho_min_for_any_skye - 4.9).abs() <= 1e-15);
    assert!((eos.skye.log_rho_min_for_all_skye - 5.0).abs() <= 1e-15);
    for key in [
        "logrho1_pc_limit",
        "logrho2_pc_limit",
        "use_simple_skye_blends",
        "logrho_min_for_any_skye",
        "logrho_min_for_all_skye",
    ] {
        let line = case
            .report
            .lines
            .iter()
            .find(|l| l.group == "eos" && l.name == key)
            .unwrap_or_else(|| panic!("missing eos line for {key}"));
        assert!(
            matches!(line.class, spyres_next_lab::intake::Class::Honoured(_)),
            "{key}: {:?}",
            line.class
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn unset_eos_blend_controls_leave_the_default_eos_config_bit_for_bit() {
    let dir = std::env::temp_dir()
        .join(format!("spyres-intake-eos-default-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let header = dir.join("inlist");
    std::fs::write(&header, "&star_job\n/\n&controls\n/\n&eos\n/\n")
        .expect("write inlist");
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let case = spyres_next_lab::intake::CaseConfig::read(&header, &mesa)
        .expect("read inlist");
    // The fast equation of state serves the default controls only, so one
    // differing bit here turns it off for every star. MESA's defaults are
    // the single-precision literals 2.3 and 2.4.
    assert_eq!(
        case.config.eos_blends,
        spyres_next_star::recipe::EosBlendOverrides::default()
    );
    let skye = case.config.eos_config().skye;
    assert_eq!(
        skye.log_rho_min_for_any_skye.to_bits(),
        f64::from(2.3_f32).to_bits()
    );
    assert_eq!(
        skye.log_rho_min_for_all_skye.to_bits(),
        f64::from(2.4_f32).to_bits()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn default_eos_blends_keep_eos_config_at_default() {
    let dir = std::env::temp_dir().join(format!(
        "spyres-intake-eos-blends-default-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let header = dir.join("inlist");
    std::fs::write(&header, "&star_job\n/\n&controls\n/\n&eos\n/\n")
        .expect("write inlist");
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let case = spyres_next_lab::intake::CaseConfig::read(&header, &mesa)
        .expect("read inlist");
    assert_eq!(case.config.eos_blends, Default::default());
    assert_eq!(
        case.config.eos_config(),
        spyres_next_star::recipe::StarConfig::new("basic.net", 0.02, 1.8)
            .eos_config()
    );
    let fast =
        spyres_next_eos::FastEos::with_config(vec![], case.config.eos_config())
            .expect("FastEos::with_config");
    assert!(
        fast.shortcuts_active(),
        "default case must keep fast EOS tables active"
    );
    assert!(!fast.smooth_blur_bypassed());
    assert_eq!(fast.fast_eos_off_reason(), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn explicit_f64_skye_default_explains_single_precision_fast_eos_bypass() {
    let mut cfg =
        spyres_next_star::recipe::StarConfig::new("basic.net", 0.02, 1.8)
            .eos_config();
    cfg.pc.log_rho2_pc_limit = f64::from(2.8_f32);
    let reason = spyres_next_eos::fast::fast_eos_off_reason(&cfg)
        .expect("f64::from(2.8_f32) differs from 2.8_f64");
    assert!(reason.contains("logRho2_PC_limit"), "{reason}");
    assert!(reason.contains("single-precision"), "{reason}");
    assert!(reason.contains("~1e-8 difference"), "{reason}");
}

#[test]
fn no_unlisted_struct_field_discards_in_spyres_next_src() {
    fn collect_rs(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn strip_comments_and_strings(src: &str) -> String {
        let head = src.split("#[cfg(test)]").next().unwrap_or(src);
        let bytes = head.as_bytes();
        let n = bytes.len();
        let mut out = String::with_capacity(n);
        let mut i = 0;
        while i < n {
            let b = bytes[i];
            if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
                i += 2;
                while i < n && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                let mut depth = 1usize;
                i += 2;
                while i < n && depth > 0 {
                    if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if bytes[i] == b'*'
                        && i + 1 < n
                        && bytes[i + 1] == b'/'
                    {
                        depth -= 1;
                        i += 2;
                    } else {
                        if bytes[i] == b'\n' {
                            out.push('\n');
                        }
                        i += 1;
                    }
                }
                continue;
            }
            if b == b'r'
                && i + 1 < n
                && (bytes[i + 1] == b'#' || bytes[i + 1] == b'"')
            {
                let prev_ident = i > 0
                    && (bytes[i - 1].is_ascii_alphanumeric()
                        || bytes[i - 1] == b'_');
                if !prev_ident {
                    let mut j = i + 1;
                    while j < n && bytes[j] == b'#' {
                        j += 1;
                    }
                    if j < n && bytes[j] == b'"' {
                        let hashes = j - (i + 1);
                        i = j + 1;
                        while i < n {
                            if bytes[i] == b'\n' {
                                out.push('\n');
                            }
                            if bytes[i] == b'"'
                                && i + hashes < n
                                && bytes[i + 1..=i + hashes]
                                    .iter()
                                    .all(|&x| x == b'#')
                            {
                                i += 1 + hashes;
                                break;
                            }
                            i += 1;
                        }
                        continue;
                    }
                }
            }
            if b == b'"' {
                i += 1;
                while i < n {
                    if bytes[i] == b'\\' {
                        if i + 1 < n && bytes[i + 1] == b'\n' {
                            out.push('\n');
                        }
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if b == b'\'' && i + 2 < n {
                if bytes[i + 1] == b'\\' {
                    if let Some(rel) = bytes[i + 2..n.min(i + 10)]
                        .iter()
                        .position(|&x| x == b'\'')
                    {
                        i += 2 + rel + 1;
                        continue;
                    }
                } else if bytes[i + 2] == b'\'' {
                    i += 3;
                    continue;
                }
            }
            out.push(b as char);
            i += 1;
        }
        out
    }

    fn find_field_discards(clean: &str) -> Vec<(usize, String)> {
        let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_';
        let mut hits = Vec::new();
        for (idx, line) in clean.lines().enumerate() {
            let bytes = line.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if is_ident_start(bytes[i])
                    && (i == 0
                        || (!is_ident(bytes[i - 1]) && bytes[i - 1] != b':'))
                {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && is_ident(bytes[i]) {
                        i += 1;
                    }
                    let ident = &line[start..i];
                    let mut j = i;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b':' {
                        j += 1;
                        while j < bytes.len() && bytes[j].is_ascii_whitespace()
                        {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b'_' {
                            let mut k = j + 1;
                            while k < bytes.len()
                                && bytes[k].is_ascii_whitespace()
                            {
                                k += 1;
                            }
                            if k < bytes.len()
                                && (bytes[k] == b',' || bytes[k] == b'}')
                            {
                                hits.push((idx + 1, ident.to_owned()));
                                i = k + 1;
                                continue;
                            }
                        }
                    }
                } else {
                    i += 1;
                }
            }
        }
        hits
    }

    fn fn_line_range(src: &str, sig: &str) -> (usize, usize) {
        let mut start = None;
        for (idx, line) in src.lines().enumerate() {
            let ln = idx + 1;
            if start.is_none() && line.contains(sig) {
                start = Some(ln);
            } else if let Some(s) = start {
                if line == "}" {
                    return (s, ln);
                }
            }
        }
        panic!("could not find function range for {sig}");
    }

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let crates_dir = repo_root.join("crates");
    let start_rs = std::fs::read_to_string(
        crates_dir.join("spyres-next-lab/src/intake/start.rs"),
    )
    .expect("read start.rs");
    let rsp_exhaustive =
        fn_line_range(&start_rs, "pub fn assert_rsp_param_sources_exhaustive");

    let mut files = Vec::new();
    for entry in std::fs::read_dir(&crates_dir).expect("read crates/") {
        let path = entry.expect("entry").path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("spyres-next-") && path.is_dir() {
            collect_rs(&path.join("src"), &mut files);
        }
    }
    files.sort();
    assert!(!files.is_empty(), "expected spyres-next-*/src/*.rs files");

    let mut unexpected = Vec::new();
    let mut allowed_count = 0usize;
    for path in files {
        let rel = path
            .strip_prefix(repo_root)
            .expect("relative path")
            .to_string_lossy()
            .replace('\\', "/");
        let raw = std::fs::read_to_string(&path).expect("read source");
        let clean = strip_comments_and_strings(&raw);
        for (line, field) in find_field_discards(&clean) {
            let allowed = match (rel.as_str(), field.as_str()) {
                ("crates/spyres-next-lab/src/intake/start.rs", _) => {
                    line >= rsp_exhaustive.0 && line <= rsp_exhaustive.1
                }
                (
                    "crates/spyres-next-engine/src/newton.rs",
                    "second_attempt" | "second_attempts",
                ) => true,
                ("crates/spyres-next-star/src/recipe.rs", "safeguards") => true,
                ("crates/spyres-next-star/src/run.rs", "startup") => true,
                _ => false,
            };
            if allowed {
                allowed_count += 1;
            } else {
                unexpected.push(format!("{rel}:{line}: {field}: _"));
            }
        }
    }
    assert!(
        allowed_count >= 4,
        "expected allowlisted sites to be found, got {allowed_count}"
    );
    assert!(
        unexpected.is_empty(),
        "unexpected struct field discards found:\n{}",
        unexpected.join("\n")
    );
}

#[test]
fn step_floor_defaults_apply_when_unset_and_inlist_values_override_back_to_mesa(
) {
    let s = scratch_case("step_floor_default", "");
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let mc = &c.config.mesa_controls;
    assert_eq!(mc.min_timestep_factor, 0.5);
    assert_eq!(mc.delta_lg_xh_cntr_min, -6.0);
    assert_eq!(mc.dx_div_x_limit_min_x[0], 1e-3);
    assert_eq!(mc.dx_div_x_limit_min_x[1], 1e-3);
    assert_eq!(mc.dx_div_x_limit_min_x[2], 1e99);
    for key in ["min_timestep_factor", "dx_div_x_limit_min_x"] {
        assert!(!c.report.refused_keys().contains(key), "{key}");
    }

    let s = scratch_case(
        "step_floor_mesa",
        "  min_timestep_factor = 0.8d0\n  dX_div_X_limit_min_X(1) = 3d-3\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    let mc = &c.config.mesa_controls;
    assert_eq!(mc.min_timestep_factor, 0.8);
    assert_eq!(mc.delta_lg_xh_cntr_min, -6.0);
    assert_eq!(mc.dx_div_x_limit_min_x[0], 3e-3);
    assert_eq!(mc.dx_div_x_limit_min_x[1], 1e-3);
    for key in ["min_timestep_factor", "dx_div_x_limit_min_x"] {
        assert!(!c.report.refused_keys().contains(key), "{key}");
    }
    let notes = mc.default_departures_note();
    assert_eq!(notes.len(), 1);
    assert!(notes[0].contains("min_timestep_factor = 0.8"), "{notes:?}");
    assert!(
        !notes.iter().any(|n| n.contains("dX_div_X_limit_min_X")),
        "{notes:?}"
    );
}

#[test]
fn implicit_mdot_redo_controls_honoured_when_enabled_and_validated() {
    use spyres_next_lab::intake::Class;
    let class = |c: &CaseConfig, name: &str| {
        c.report
            .lines
            .iter()
            .find(|l| l.name == name)
            .unwrap_or_else(|| panic!("{name} listed"))
            .class
            .clone()
    };
    let s = Scratch::new(
        "mdot_redo_on",
        &[(
            "head",
            "&star_job\n\
               change_rotation_flag = .true.\n\
               new_rotation_flag = .true.\n\
             /\n\
             &eos\n/\n\
             &kap\n  Zbase = 0.02\n/\n\
             &controls\n\
               max_mdot_redo_cnt = 200\n\
               min_years_dt_for_redo_mdot = 1d-5\n\
               surf_omega_div_omega_crit_limit = 0.999d0\n\
               surf_omega_div_omega_crit_tol = 0.055d0\n\
               mdot_revise_factor = 1.1d0\n\
               implicit_mdot_boost = 0.1d0\n\
               max_tries_for_implicit_wind = 5\n\
               iwind_tolerance = 1d-3\n\
               iwind_lambda = 0.5d0\n\
             /\n",
        )],
    );
    let src_dir = s.path("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    let extras_file = src_dir.join("run_star_extras.f90");
    std::fs::write(&extras_file, "").unwrap();
    let c = CaseConfig::read(&s.path("head"), &inputs());
    let _ = std::fs::remove_file(&extras_file);
    let _ = std::fs::remove_dir(&src_dir);
    let c = c.unwrap();
    for name in [
        "max_mdot_redo_cnt",
        "min_years_dt_for_redo_mdot",
        "surf_omega_div_omega_crit_limit",
        "surf_omega_div_omega_crit_tol",
        "mdot_revise_factor",
        "implicit_mdot_boost",
        "max_tries_for_implicit_wind",
        "iwind_tolerance",
        "iwind_lambda",
    ] {
        assert!(
            matches!(class(&c, name), Class::Honoured(_)),
            "{name}: {:?}",
            class(&c, name)
        );
    }
    let m = &c.config.implicit_mdot;
    assert_eq!(m.max_mdot_redo_cnt, 200);
    assert_eq!(m.min_years_dt_for_redo_mdot, 1.0e-5);
    assert_eq!(m.surf_omega_div_omega_crit_limit, 0.999);
    assert_eq!(m.surf_omega_div_omega_crit_tol, 0.055);
    assert_eq!(m.mdot_revise_factor, 1.1);
    assert_eq!(m.implicit_mdot_boost, 0.1);
    assert_eq!(m.max_tries_for_implicit_wind, 5);
    assert_eq!(m.iwind_tolerance, 1.0e-3);
    assert_eq!(m.iwind_lambda, 0.5);

    let bad = scratch_case(
        "mdot_redo_bad_revise",
        "  max_mdot_redo_cnt = 10\n  mdot_revise_factor = 1.0d0\n",
    );
    let cb = CaseConfig::read(&bad.path("head"), &inputs()).unwrap();
    assert!(matches!(
        class(&cb, "mdot_revise_factor"),
        Class::Refused { .. }
    ));
}

#[test]
fn surf_avg_tau_and_window_validation_are_honoured() {
    use spyres_next_lab::intake::Class;
    let s = scratch_case(
        "surf_avg_tau_custom",
        "  surf_avg_tau_min = 0\n  surf_avg_tau = 10\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert_eq!(c.config.surf_avg_tau_min, 0.0);
    assert_eq!(c.config.surf_avg_tau, 10.0);
    let w = c.config.surf_avg_window();
    assert_eq!((w.tau_min, w.tau_max), (0.0, 10.0));
    for name in ["surf_avg_tau_min", "surf_avg_tau"] {
        let l = c
            .report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .expect("surf_avg line");
        assert!(matches!(l.class, Class::Honoured(_)), "{l:?}");
        assert_eq!(l.label(), "honoured");
    }

    let bad = scratch_case(
        "surf_avg_tau_inverted",
        "  surf_avg_tau_min = 20\n  surf_avg_tau = 10\n",
    );
    let cb = CaseConfig::read(&bad.path("head"), &inputs()).unwrap();
    let l = cb
        .report
        .lines
        .iter()
        .find(|l| l.group == "controls" && l.name == "surf_avg_tau_min")
        .expect("surf_avg_tau_min line");
    assert!(matches!(l.class, Class::Refused { .. }), "{l:?}");
}

#[test]
fn screening_mode_accepts_chugunov_and_extended_and_refuses_unknown() {
    use spyres_next_lab::intake::Class;
    fn class<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
        &c.report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .expect("control line")
            .class
    }
    let chug = scratch_case("scr_chug", "  screening_mode = 'chugunov'\n");
    let c = CaseConfig::read(&chug.path("head"), &inputs()).unwrap();
    assert!(matches!(class(&c, "screening_mode"), Class::Honoured(_)));
    assert_eq!(
        c.config.screening_mode,
        spyres_next_net::ScreeningMode::Chugunov
    );

    let ext = scratch_case("scr_ext", "  screening_mode = 'extended'\n");
    let c = CaseConfig::read(&ext.path("head"), &inputs()).unwrap();
    assert!(matches!(class(&c, "screening_mode"), Class::Honoured(_)));
    assert_eq!(
        c.config.screening_mode,
        spyres_next_net::ScreeningMode::Extended
    );

    let bad = scratch_case("scr_bad", "  screening_mode = 'salpeter'\n");
    let c = CaseConfig::read(&bad.path("head"), &inputs()).unwrap();
    assert!(matches!(class(&c, "screening_mode"), Class::Refused { .. }));
}

#[test]
fn velocity_logt_lower_bound_controls_are_taken_and_refuse_invalid() {
    use spyres_next_lab::intake::Class;
    fn class<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
        &c.report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .expect("control line")
            .class
    }
    let both = scratch_case(
        "vel_bounds",
        "  velocity_logT_lower_bound = 4.2d0\n  max_dt_yrs_for_velocity_logT_lower_bound = 0.1d0\n",
    );
    let c = CaseConfig::read(&both.path("head"), &inputs()).unwrap();
    assert!(matches!(
        class(&c, "velocity_logt_lower_bound"),
        Class::Honoured(_)
    ));
    assert!(matches!(
        class(&c, "max_dt_yrs_for_velocity_logt_lower_bound"),
        Class::Honoured(_)
    ));
    assert_eq!(c.config.velocity_bounds.logt_lower_bound, 4.2);
    assert_eq!(
        c.config.velocity_bounds.max_dt_yrs_for_logt_lower_bound,
        0.1
    );

    let dt_only = scratch_case(
        "vel_dt_only",
        "  max_dt_yrs_for_velocity_logT_lower_bound = 0.2d0\n",
    );
    let c = CaseConfig::read(&dt_only.path("head"), &inputs()).unwrap();
    assert!(matches!(
        class(&c, "max_dt_yrs_for_velocity_logt_lower_bound"),
        Class::Inert(_)
    ));
    assert_eq!(
        c.config.velocity_bounds.max_dt_yrs_for_logt_lower_bound,
        0.2
    );

    let q_bound =
        scratch_case("vel_q_bad", "  velocity_q_upper_bound = 0.9d0\n");
    let c = CaseConfig::read(&q_bound.path("head"), &inputs()).unwrap();
    assert!(matches!(
        class(&c, "velocity_q_upper_bound"),
        Class::Refused { .. }
    ));
}

#[test]
fn three_region_adjust_mass_bounds_are_honoured_and_stored() {
    use spyres_next_lab::intake::Class;
    fn class<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
        &c.report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == name)
            .unwrap_or_else(|| panic!("missing controls.{name}"))
            .class
    }
    let s = scratch_case(
        "adjust_mass_bounds",
        "  min_q_for_k_below_const_q = 0.995d0\n\
         \x20 max_logT_for_k_below_const_q = 100.0d0\n\
         \x20 min_q_for_k_const_mass = 0.99d0\n\
         \x20 max_q_for_k_const_mass = 0.99d0\n\
         \x20 max_logT_for_k_const_mass = 100.0d0\n",
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for name in [
        "min_q_for_k_below_const_q",
        "max_logt_for_k_below_const_q",
        "min_q_for_k_const_mass",
        "max_q_for_k_const_mass",
        "max_logt_for_k_const_mass",
    ] {
        assert!(
            matches!(class(&c, name), Class::Honoured(_)),
            "{name}: {:?}",
            class(&c, name)
        );
    }
    let am = c.config.adjust_mass;
    assert_eq!(am.min_q_for_k_below_const_q, 0.995);
    assert_eq!(am.max_logt_for_k_below_const_q, 100.0);
    assert_eq!(am.min_q_for_k_const_mass, 0.99);
    assert_eq!(am.max_q_for_k_const_mass, 0.99);
    assert_eq!(am.max_logt_for_k_const_mass, 100.0);

    let bad = scratch_case(
        "adjust_mass_bounds_bad",
        "  min_q_for_k_const_mass = 'nope'\n",
    );
    let err = CaseConfig::read(&bad.path("head"), &inputs())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("min_q_for_k_const_mass")
            && err.contains("wrong type, the control is Real"),
        "unexpected error: {err}"
    );
}

#[test]
fn relax_to_star_cut_and_relax_max_number_retries_are_honoured() {
    use spyres_next_lab::intake::Class;
    fn line_class<'a>(c: &'a CaseConfig, group: &str, name: &str) -> &'a Class {
        &c.report
            .lines
            .iter()
            .find(|l| l.group == group && l.name == name)
            .unwrap_or_else(|| panic!("missing {group}.{name}"))
            .class
    }
    fn class<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
        line_class(c, "controls", name)
    }
    let s = Scratch::new(
        "star_cut_p4",
        &[(
            "head",
            "&star_job\n\
             \x20 remove_surface_by_relax_to_star_cut = .true.\n\
             \x20 remove_surface_do_jrot = .false.\n\
             \x20 remove_surface_do_entropy = .true.\n\
             \x20 remove_surface_turn_off_energy_sources_and_sinks = .true.\n\
             \x20 timescale_for_relax_composition = 1d12\n\
             \x20 timescale_for_relax_entropy = 1d-5\n\
             \x20 max_dt_for_relax_entropy = 1d-6\n\
             \x20 num_timescales_for_relax_entropy = 50\n\
             \x20 max_steps_to_relax_entropy = 10000\n\
             /\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n\
             \x20 relax_max_number_retries = 3000\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    for key in [
        "remove_surface_by_relax_to_star_cut",
        "remove_surface_do_jrot",
        "remove_surface_do_entropy",
        "remove_surface_turn_off_energy_sources_and_sinks",
        "timescale_for_relax_composition",
        "timescale_for_relax_entropy",
        "max_dt_for_relax_entropy",
        "num_timescales_for_relax_entropy",
        "max_steps_to_relax_entropy",
    ] {
        assert!(
            matches!(line_class(&c, "star_job", key), Class::Honoured(_)),
            "{key}: {:?}",
            line_class(&c, "star_job", key)
        );
    }
    assert!(matches!(
        class(&c, "relax_max_number_retries"),
        Class::Honoured(_)
    ));
    assert_eq!(c.config.relax_max_number_retries, Some(3000));
    let cut = c.config.star_cut.as_ref().expect("star_cut");
    assert!(cut.enabled);
    assert!(!cut.do_jrot);
    assert!(cut.do_entropy);
    assert!(cut.turn_off_energy_sources_and_sinks);
    assert_eq!(cut.timescale_for_relax_composition, 1.0e12);
    assert_eq!(cut.timescale_for_relax_entropy, 1.0e-5);
    assert_eq!(cut.max_dt_for_relax_entropy, 1.0e-6);
    assert_eq!(cut.num_timescales_for_relax_entropy, 50.0);
    assert_eq!(cut.max_steps_to_relax_entropy, 10_000);

    let bad = Scratch::new(
        "star_cut_p4_bad",
        &[(
            "head",
            "&star_job\n\
             \x20 timescale_for_relax_entropy = -1d0\n\
             /\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n\
             \x20 relax_max_number_retries = -5\n/\n",
        )],
    );
    let cb = CaseConfig::read(&bad.path("head"), &inputs()).unwrap();
    assert!(matches!(
        line_class(&cb, "star_job", "timescale_for_relax_entropy"),
        Class::Refused { .. }
    ));
    assert!(matches!(
        class(&cb, "relax_max_number_retries"),
        Class::Honoured(_)
    ));
    assert_eq!(cb.config.relax_max_number_retries, None);
}

#[test]
#[allow(clippy::float_cmp)]
fn min_dq_for_xa_is_honoured_by_default_smooth_planner_and_attaches_mesa_faces()
{
    use spyres_next_lab::intake::Class;
    use spyres_next_star::run::Micro;

    fn class<'a>(c: &'a CaseConfig, name: &str) -> &'a Class {
        &c.report
            .lines
            .iter()
            .find(|l| l.name == name)
            .unwrap_or_else(|| panic!("missing intake line for {name}"))
            .class
    }

    let s = Scratch::new(
        "min_dq_for_xa_smooth",
        &[(
            "head",
            "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n\
             \x20 min_dq_for_xa = 1d-4\n/\n",
        )],
    );
    let c = CaseConfig::read(&s.path("head"), &inputs()).unwrap();
    assert!(
        matches!(class(&c, "min_dq_for_xa"), Class::Honoured(_)),
        "expected Honoured, got {:?}",
        class(&c, "min_dq_for_xa")
    );
    assert_eq!(c.config.mesh_mesa_min_dq_for_xa, 1.0e-4);
    assert!(c.config.mesh_mesa_min_dq_for_xa_active);
    let micro = Micro::new(&c.config).expect("Micro::new");
    let comps = c.config.components(micro.eos, micro.kap, micro.net);
    assert!(
        comps.mesh.controls.uses_non_convective_xa_floor(),
        "smooth planner must enable non-convective min_dq_for_xa floor"
    );
    assert!(
        comps.mesh.mesa_faces.is_some(),
        "smooth planner must attach mesa_faces to distinguish gradr > grada"
    );

    // At MESA's 1e-14 default (both unset and when explicitly naming 1e-14),
    // smooth-planner activation stays off so the smooth planner keeps our 1e-6
    // floor (bit-identical on all cases at MESA's default).
    let s_def = Scratch::new(
        "min_dq_for_xa_default",
        &[(
            "head",
            "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n/\n",
        )],
    );
    let c_def = CaseConfig::read(&s_def.path("head"), &inputs()).unwrap();
    assert!(!c_def.config.mesh_mesa_min_dq_for_xa_active);
    let m_def = Micro::new(&c_def.config).expect("Micro::new default");
    let comps_def = c_def.config.components(m_def.eos, m_def.kap, m_def.net);
    assert!(!comps_def.mesh.controls.uses_non_convective_xa_floor());
    assert!(comps_def.mesh.mesa_faces.is_none());

    let s_at_def = Scratch::new(
        "min_dq_for_xa_named_default",
        &[(
            "head",
            "&star_job\n/\n&eos\n/\n&kap\n  Zbase = 0.02\n/\n&controls\n\
             \x20 min_dq_for_xa = 1d-14\n/\n",
        )],
    );
    let c_at_def = CaseConfig::read(&s_at_def.path("head"), &inputs()).unwrap();
    match class(&c_at_def, "min_dq_for_xa") {
        Class::Shortcut(msg) => {
            assert!(
                msg.contains("1e-14") && msg.contains("1e-6"),
                "shortcut note must state 1e-14 keeps 1e-6: {msg}"
            );
        }
        other => {
            panic!("expected Shortcut at MESA default 1e-14, got {other:?}")
        }
    }
    assert!(!c_at_def.config.mesh_mesa_min_dq_for_xa_active);
    let m_at_def = Micro::new(&c_at_def.config).expect("Micro::new at default");
    let comps_at_def =
        c_at_def
            .config
            .components(m_at_def.eos, m_at_def.kap, m_at_def.net);
    assert!(!comps_at_def.mesh.controls.uses_non_convective_xa_floor());
    assert!(comps_at_def.mesh.mesa_faces.is_none());
}
