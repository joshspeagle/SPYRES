// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for `#171` ADIPLS Package A3 (`AsteroAdipls` in
//! `spyres-astero::adipls_support`, `"adipls"` wiring in `sample_eval`, `#479`
//! uninitialized AMDL row preservation, `#480` `astero_def` flag shadowing,
//! loud failure checks, and optional `SPYRES_ADIPLS_CAPTURES` parity).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp, clippy::field_reassign_with_default)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_adipls::AdiplsError;
use spyres_const::{MSUN, RSUN, STANDARD_CGRAV};
use spyres_star::controls::error_layout::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation,
};
use spyres_star::io::model_io::read_mod_str_with_dir;
use spyres_star::{
    eval_photosphere_info, load_zams_model, set_hydro_vars, InlistBundle,
    InlistLoadOptions, StarControls, StarError, StarJobControls, StarModel,
};

use spyres_astero::eval::sample::{
    eval_model_astero_sample, eval_model_astero_sample_with_output_root,
};
use spyres_astero::inlist::controls::{AsteroParamSet, AsteroSearchControls};
use spyres_astero::inlist::parser::parse_astero_search_controls_with_options;
use spyres_astero::pulse::adipls_support::AsteroAdipls;

const ADIPLS_PRUNED_IN: &str = "\
2  'amdl.mesa'
9  'ttt.adipls.prt'
11 'agsm.mesa'
15 'ttt.adipls.ssm'
16 'ttt.adipls.fsm'
-1 ''
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.99,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
";

const REDISTRB_PRUNED_IN: &str = "\
2001,,,
24,,,,,,,,,,,,,,,,,
,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,
30,,,,,,,,,
,,,,,,,,,,,
";

static TEST_DIR_SEQ: AtomicUsize = AtomicUsize::new(1);

struct TempCaseDir {
    path: PathBuf,
}

impl TempCaseDir {
    fn new(tag: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spyres_adipls_a3_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp case dir");
        Self { path }
    }

    fn write_file(&self, rel: &str, body: &str) {
        fs::write(self.path.join(rel), body).expect("write fixture file");
    }
}

impl Drop for TempCaseDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn hydrated_solar_zams() -> StarModel {
    let controls = StarControls {
        zbase: 0.02,
        calculate_brunt_n2: true,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let mut model =
        load_zams_model(controls, StarJobControls::default()).expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    spyres_star::io::report::set_phot_info(&mut model);
    model
}

#[test]
fn test_adipls_init_validation_and_redistrb_startup_parsing() {
    let dir = TempCaseDir::new("init");

    // Missing adipls.c.pruned.in fails loudly.
    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    let err_missing = AsteroAdipls::init(&dir.path, &ctrl)
        .expect_err("missing adipls.c.pruned.in must fail");
    assert!(matches!(err_missing, StarError::IoError(_)));

    // Wrong oscillation_code fails loudly even when file exists.
    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    let mut bad_code = ctrl.clone();
    bad_code.oscillation_code = String::from("gyre");
    assert!(matches!(
        AsteroAdipls::init(&dir.path, &bad_code),
        Err(StarError::InvalidInput(_))
    ));

    // Standard init succeeds and parses adipls.c.pruned.in without redistrb.
    let driver = AsteroAdipls::init(&dir.path, &ctrl).expect("init adipls");
    assert_eq!(driver.input().cst.cgrav.to_bits(), 6.67430e-8_f64.to_bits());
    assert!(driver.redistrb_input().is_none());

    // One solver per case directory for a run (upstream's `setup_adipls`
    // runs once, `astero_run_support.f90:120`): the next model's driver gets
    // the same solver and so its `save`d state.
    let again = AsteroAdipls::init(&dir.path, &ctrl).expect("init again");
    assert!(std::ptr::eq(driver.solver(), again.solver()));
    // A changed file inside the run is not read: the second parameter read is
    // skipped upstream (`adipls.c.d.f:489`), so input and state stay.
    dir.write_file(
        "adipls.c.pruned.in",
        &ADIPLS_PRUNED_IN.replace("6.67430e-8", "6.67430e-9"),
    );
    let reread = AsteroAdipls::init(&dir.path, &ctrl).expect("init reread");
    assert!(std::ptr::eq(driver.solver(), reread.solver()));
    assert_eq!(reread.input().cst.cgrav.to_bits(), 6.67430e-8_f64.to_bits());
    assert_eq!(
        reread.controls().cadr_param.to_array(),
        driver.controls().cadr_param.to_array()
    );
    // A new run (a new process upstream) reads the file and starts fresh.
    AsteroAdipls::begin_run(&dir.path);
    let next_run = AsteroAdipls::init(&dir.path, &ctrl).expect("init next run");
    assert!(!std::ptr::eq(driver.solver(), next_run.solver()));
    assert_eq!(
        next_run.input().cst.cgrav.to_bits(),
        6.67430e-9_f64.to_bits()
    );
    // Within the new run the solver is shared again, and a second run of
    // the same file starts from fresh state (not the first run's).
    let same_run = AsteroAdipls::init(&dir.path, &ctrl).expect("init same run");
    assert!(std::ptr::eq(next_run.solver(), same_run.solver()));
    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    AsteroAdipls::begin_run(&dir.path);

    // Startup with do_redistribute_mesh = true requires redistrb.c.pruned.in.
    assert!(matches!(
        AsteroAdipls::init_with_redistribute(&dir.path, &ctrl, true),
        Err(StarError::IoError(_))
    ));
    dir.write_file("redistrb.c.pruned.in", REDISTRB_PRUNED_IN);
    let driver_redist =
        AsteroAdipls::init_with_redistribute(&dir.path, &ctrl, true)
            .expect("init with redistrb.c.pruned.in");
    assert!(driver_redist.redistrb_input().is_some());

    // AsteroSearchControls defaults `do_redistribute_mesh = true`.
    ctrl = AsteroSearchControls::default();
    assert!(ctrl.do_redistribute_mesh);
}

#[test]
fn test_adipls_store_model_479_unset_rows_480_shadowing_and_redist_fail() {
    let dir = TempCaseDir::new("store");
    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);

    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    ctrl.add_center_point = true;
    ctrl.keep_surface_point = false;

    let mut driver = AsteroAdipls::init(&dir.path, &ctrl).expect("init");
    let model = hydrated_solar_zams();

    // Runtime redist_mesh = true fails explicitly.
    let redist_err = driver
        .store_model(&model, false, true)
        .expect_err("runtime redist_mesh = true must fail");
    assert!(matches!(redist_err, StarError::InvalidInput(_)));

    // Store model honoring #479 (rows 6..=9 unset).
    let st_default = driver
        .store_model(&model, false, false)
        .expect("store_model")
        .clone();
    assert_eq!(st_default.nn, model.nz);
    for row in [1usize, 2, 3, 4, 5, 10] {
        assert!(
            st_default.aa.row(row).is_ok(),
            "expected AMDL row {row} to be populated"
        );
    }
    for row in 6usize..=9 {
        assert_eq!(
            st_default.aa.row(row),
            Err(AdiplsError::UnsetAmdlRow { row }),
            "expected #479 unset error on row {row}"
        );
    }

    // Store with contradictory caller flags -> #480 shadows with ctrl defaults.
    let st_shadow = driver
        .store_model_with_caller_flags(&model, false, true, false, false)
        .expect("store_model_with_caller_flags")
        .clone();
    assert_eq!(st_shadow.nn, st_default.nn);
    assert_eq!(st_shadow.data, st_default.data);
    assert_eq!(st_shadow.x, st_default.x);
    for row in [1usize, 2, 3, 4, 5, 10] {
        assert_eq!(
            st_shadow.aa.row(row).unwrap(),
            st_default.aa.row(row).unwrap()
        );
    }
}

#[test]
fn test_adipls_get_one_el_info_reuses_store_and_sorts_modes() {
    let dir = TempCaseDir::new("one_el");
    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);

    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    ctrl.add_atmosphere = false;
    ctrl.add_center_point = true;
    ctrl.keep_surface_point = false;

    let mut driver = AsteroAdipls::init(&dir.path, &ctrl).expect("init");
    let model = hydrated_solar_zams();

    // store_for_adipls = false before first store must fail loudly.
    let err_no_store = driver
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, false)
        .expect_err("must require stored model");
    assert!(matches!(err_no_store, StarError::InvalidInput(_)));

    // Scan l=0 with store_for_adipls = true.
    let modes_l0 = driver
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, true)
        .expect("get_one_el_info l=0");
    assert!(
        modes_l0.len() >= 10,
        "expected >= 10 radial modes, got {}",
        modes_l0.len()
    );
    for (idx, m) in modes_l0.iter().enumerate() {
        assert_eq!(m.el, 0);
        assert_eq!(m.em, 0);
        assert_eq!(m.growth_rate, 0.0);
        assert!(m.inertia > 0.0 && m.inertia.is_finite());
        assert!(m.cyclic_freq >= 990.0 && m.cyclic_freq <= 3510.0);
        if idx > 0 {
            assert!(
                m.cyclic_freq >= modes_l0[idx - 1].cyclic_freq,
                "modes not sorted ascending"
            );
        }
    }

    // Scan l=1 reusing cached store (store_for_adipls = false).
    let modes_l1 = driver
        .get_one_el_info(&model, 1, 1000.0, 3500.0, 120, 135.0, false)
        .expect("get_one_el_info l=1");
    assert_ne!(modes_l1.len(), 0);
    assert!(modes_l1.iter().all(|m| m.el == 1));

    // Direct adipls_support path (`sig_fac_adipls_support`) with atmosphere.
    let phot = eval_photosphere_info(&model);
    let r_cm = RSUN * phot.r_rsun;
    let g_cgs = STANDARD_CGRAV;
    let m_g = model.m_grav[0];
    let modes_l0_atm = driver
        .do_adipls_get_one_el_info(
            &model, 0, 1000.0, 3500.0, 120, r_cm, g_cgs, m_g, 135.0, true,
            false, true, 0, 1.0,
        )
        .expect("do_adipls_get_one_el_info with atm");
    assert!(modes_l0_atm.len() >= 10);

    // With `store_for_adipls = false` no model is stored, so
    // `do_redistribute_mesh` has no effect (`adipls_support.f90:383-388`).
    driver
        .do_adipls_get_one_el_info(
            &model, 0, 1000.0, 3500.0, 120, r_cm, g_cgs, m_g, 135.0, false,
            true, false, 0, 1.0,
        )
        .expect("reuse of the stored model ignores do_redistribute_mesh");

    // `get_one_el_info` honors `default_do_redistribute_mesh`
    // (`astero_support.f90:134`).
    dir.write_file("redistrb.c.pruned.in", REDISTRB_PRUNED_IN);
    let mut ctrl_redist = ctrl;
    ctrl_redist.do_redistribute_mesh = true;
    let mut driver_redist =
        AsteroAdipls::init_with_redistribute(&dir.path, &ctrl_redist, true)
            .expect("init with redistrb");
    // `redist_amdl` allocates `x_new(nn_new)`, `aa_new(iaa, nn_new)` with
    // `nn_new = nn_redist = 2001` (`astero/private/adipls_support.f90:
    // 310-312`), but `srdist` writes `xn(n)`, `an(1,n)` for every point
    // `n <= nh` of the stored model (`adipls/adipack.c/adiajobs/sr/
    // srdist.c.d.f:839, 911`), here more than 2001: outside the
    // allocation, which is undefined and an explicit error (#169).
    let err_oob = driver_redist
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, true)
        .expect_err("srdist writes past x_new when nh > nn_redist");
    assert!(
        matches!(err_oob, StarError::InvalidInput(ref msg) if msg.contains("#169")),
        "{err_oob:?}"
    );

    // With `nn_redist` at least the stored model's point count, the stored
    // model is redistributed by `srdist` (`redist_amdl`,
    // `adipls_support.f90:302-324`) before ADIPLS runs on it.
    dir.write_file(
        "redistrb.c.pruned.in",
        &REDISTRB_PRUNED_IN.replacen("2001,", "8001,", 1),
    );
    let mut driver_redist =
        AsteroAdipls::init_with_redistribute(&dir.path, &ctrl_redist, true)
            .expect("init with redistrb, nn = 8001");
    let modes_redist = driver_redist
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, true)
        .expect("get_one_el_info on the redistributed mesh");
    assert_ne!(modes_redist.len(), 0);
    let stored = driver_redist.stored_model().expect("stored model");
    assert!(stored.x.windows(2).all(|w| w[1] > w[0]));
}

#[test]
fn test_sample_eval_adipls_branch_without_fake_fallback() {
    let dir = TempCaseDir::new("sample_eval");
    let model = hydrated_solar_zams();

    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    ctrl.add_atmosphere = false;
    ctrl.add_center_point = true;
    ctrl.keep_surface_point = false;
    ctrl.do_redistribute_mesh = false;
    ctrl.nu_lower_factor = 0.8;
    ctrl.nu_upper_factor = 1.2;
    ctrl.weights.chi2_seismo_fraction = 1.0;

    let mut driver = AsteroAdipls::init(&dir.path, &ctrl).expect("init");
    let raw_l0 = driver
        .get_one_el_info(&model, 0, 1500.0, 3500.0, 120, 135.0, true)
        .expect("discover l=0");
    let raw_l1 = driver
        .get_one_el_info(&model, 1, 1500.0, 3500.0, 120, 135.0, false)
        .expect("discover l=1");
    assert!(raw_l0.len() >= 3 && raw_l1.len() >= 2);

    ctrl.nl = [3, 2, 0, 0];
    ctrl.freq_target[0] =
        raw_l0[..3].iter().map(|m| m.cyclic_freq + 0.5).collect();
    ctrl.freq_sigma[0] = vec![1.0; 3];
    ctrl.freq_target[1] =
        raw_l1[..2].iter().map(|m| m.cyclic_freq - 0.4).collect();
    ctrl.freq_sigma[1] = vec![1.0; 2];

    let params = AsteroParamSet {
        initial_mass: model.m_grav[0] / MSUN,
        initial_y: model.controls.initial_y,
        initial_feh: 0.0,
        alpha: model.controls.mixing_length_alpha,
        f_ov: 0.0,
        my_param1: 0.0,
        my_param2: 0.0,
        my_param3: 0.0,
    };
    let sample = eval_model_astero_sample(
        &model, &ctrl, &[0.0; 10], params, 1, &dir.path,
    )
    .expect("eval_model_astero_sample with adipls");
    assert_eq!(sample.model_freqs[0].len(), 3);
    assert_eq!(sample.model_freqs[1].len(), 2);
    assert!(sample.chi2_seismo > 0.0 && sample.chi2_seismo.is_finite());

    // Missing adipls.c.pruned.in MUST error rather than falling back to BVP.
    let missing_dir = TempCaseDir::new("sample_missing");
    let err = eval_model_astero_sample(
        &model,
        &ctrl,
        &[0.0; 10],
        params,
        1,
        &missing_dir.path,
    )
    .expect_err("missing adipls.c.pruned.in must fail loudly");
    assert!(matches!(err, StarError::IoError(_)));
}

#[derive(Debug)]
struct ModeRow {
    el: i32,
    order: i32,
    cyclic_freq_uhz: f64,
    inertia: f64,
}

fn parse_hex_f64(hex: &str) -> f64 {
    let bits = u64::from_str_radix(hex.trim(), 16)
        .unwrap_or_else(|e| panic!("bad hex f64 `{hex}`: {e}"));
    f64::from_bits(bits)
}

fn load_captured_modes_by_call(path: &Path) -> BTreeMap<usize, Vec<ModeRow>> {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut by_call: BTreeMap<usize, Vec<ModeRow>> = BTreeMap::new();
    for (idx, line) in text.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let call_id: usize = cols[0].parse().expect("call_id");
        let el: i32 = cols[3].parse().expect("el");
        let order: i32 = cols[4].parse().expect("order");
        let cyclic_freq_uhz = parse_hex_f64(cols[6]);
        let inertia = parse_hex_f64(cols[7]);
        by_call.entry(call_id).or_default().push(ModeRow {
            el,
            order,
            cyclic_freq_uhz,
            inertia,
        });
    }
    by_call
}

struct CaptureCasePaths {
    case_dir: PathBuf,
    inlist_name: &'static str,
    mod_path: PathBuf,
    modes_tsv: PathBuf,
}

fn resolve_capture_case(
    case_name: &str,
    mod_filename: &str,
    fallback_inlist: &'static str,
) -> Option<CaptureCasePaths> {
    if let Some(raw) = std::env::var_os("SPYRES_ADIPLS_CAPTURES") {
        let trimmed = raw.to_string_lossy();
        let trimmed = trimmed.trim();
        if !trimmed.is_empty() {
            let root = PathBuf::from(trimmed);
            assert!(
                root.is_dir(),
                "SPYRES_ADIPLS_CAPTURES path `{}` is not a directory",
                root.display()
            );
            let case_dir = root.join(case_name);
            let inlist_name = if case_dir.join("inlist").is_file() {
                "inlist"
            } else {
                fallback_inlist
            };
            let mod_path = case_dir.join("pulse_tap/models").join(mod_filename);
            let modes_tsv = case_dir.join("a0tap/modes.tsv");
            for path in [
                case_dir.join(inlist_name),
                mod_path.clone(),
                modes_tsv.clone(),
            ] {
                assert!(
                    path.is_file(),
                    "missing required capture input `{}` under SPYRES_ADIPLS_CAPTURES",
                    path.display()
                );
            }
            return Some(CaptureCasePaths {
                case_dir,
                inlist_name,
                mod_path,
                modes_tsv,
            });
        }
    }

    let data_dir = spyres_utils::resolve_spyres_data_dir();
    let captures_root = data_dir.join("mesa_adipls_captures");
    let histories_root = std::env::var_os("SPYRES_HISTORIES_DIR")
        .filter(|v| !v.is_empty())
        .map_or_else(
            || {
                data_dir.parent().map_or_else(
                    || PathBuf::from("mesa_histories"),
                    |p| p.join("mesa_histories"),
                )
            },
            PathBuf::from,
        );
    let inputs_root = spyres_utils::resolve_mesa_test_inputs_dir();
    let case_dir = inputs_root.join("astero/test_suite").join(case_name);
    let inlist_name = if case_dir.join("inlist").is_file() {
        "inlist"
    } else {
        fallback_inlist
    };
    let inlist_path = case_dir.join(inlist_name);
    let mod_path = histories_root
        .join("runs/astero")
        .join(case_name)
        .join("pulse_tap/models")
        .join(mod_filename);
    let modes_tsv = captures_root.join(case_name).join("a0tap/modes.tsv");
    if inlist_path.is_file() && mod_path.is_file() && modes_tsv.is_file() {
        return Some(CaptureCasePaths {
            case_dir,
            inlist_name,
            mod_path,
            modes_tsv,
        });
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "missing mesa_adipls_captures / mesa_histories / mesa_test_inputs \
         inputs for {case_name} (run `spyres data fetch \
         --include-test-inputs`, set SPYRES_ADIPLS_CAPTURES, or set \
         SPYRES_REQUIRE_ZERO_SKIPS=0 locally): inlist={}, mod={}, modes={}",
        inlist_path.display(),
        mod_path.display(),
        modes_tsv.display()
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): missing inputs for \
         {case_name} (inlist={}, mod={}, modes={})",
        inlist_path.display(),
        mod_path.display(),
        modes_tsv.display()
    );
    None
}

fn load_and_hydrate_mod(
    case_dir: &Path,
    inlist_name: &str,
    mod_path: &Path,
) -> StarModel {
    let bundle = InlistBundle::from_file_in_case_dir_with_options(
        case_dir,
        inlist_name,
        InlistLoadOptions {
            allow_unsupported_controls: true,
            resolution_factor: None,
        },
    )
    .expect("load star inlist");
    let text = fs::read_to_string(mod_path).expect("read captured .mod");
    let mut controls = bundle.controls;
    controls.calculate_brunt_n2 = true;
    if controls.initial_y < 0.0 {
        controls.initial_y = (0.24 + 2.0 * controls.initial_z).clamp(0.0, 1.0);
    }
    let mut model =
        read_mod_str_with_dir(&text, controls, bundle.job, Some(case_dir))
            .expect("read_mod_str_with_dir");
    model.restore_controls_snapshot(
        "stage_1",
        "test_setup",
        None,
        None,
        Some(bundle.eos_config),
        None,
    );
    model.restore_controls_snapshot(
        "stage_1",
        "test_setup",
        None,
        None,
        None,
        Some(bundle.kap_config),
    );
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    spyres_star::io::report::set_phot_info(&mut model);
    model
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn verify_surface_effects_captures(paths: &CaptureCasePaths) {
    let case_dir = &paths.case_dir;
    let model =
        load_and_hydrate_mod(case_dir, paths.inlist_name, &paths.mod_path);
    let mut ctrl = parse_astero_search_controls_with_options(
        case_dir,
        InlistLoadOptions {
            allow_unsupported_controls: true,
            resolution_factor: None,
        },
    )
    .expect("parse astero");
    ctrl.weights.chi2_seismo_fraction = 1.0;

    let cap_modes = load_captured_modes_by_call(&paths.modes_tsv);
    // The capture tree is an input: ADIPLS and the sample write elsewhere.
    let out = TempCaseDir::new("captures_surface_effects_out");
    let mut driver = AsteroAdipls::init(case_dir, &ctrl).expect("init");
    driver.set_output_root(&out.path, &ctrl.astero_results_directory);
    for (l, call_id) in [(0usize, 1usize), (1, 2), (2, 3), (3, 4)] {
        let f_min =
            *ctrl.freq_target[l].first().unwrap() * ctrl.nu_lower_factor;
        let f_max = *ctrl.freq_target[l].last().unwrap() * ctrl.nu_upper_factor;
        let iscan = (ctrl.iscan_factor[l] * (ctrl.nl[l] as f64)) as i32;
        let dnu_arg = if l == 0 { 0.0 } else { 136.543_143_940_618_73 };
        let got = driver
            .get_one_el_info(&model, l, f_min, f_max, iscan, dnu_arg, l == 0)
            .expect("surface_effects get_one_el_info");
        let cap = &cap_modes[&call_id];
        assert_eq!(
            got.len(),
            cap.len(),
            "surface_effects l={l} mode count mismatch"
        );
        for (g, c) in got.iter().zip(cap.iter()) {
            assert_eq!(g.el, c.el);
            assert_eq!(g.order, c.order);
            let rel_nu =
                (g.cyclic_freq - c.cyclic_freq_uhz).abs() / c.cyclic_freq_uhz;
            assert!(
                rel_nu <= 1.0e-3,
                "surface_effects l={l} n={}: got={} cap={} rel={rel_nu:.3e}",
                g.order,
                g.cyclic_freq,
                c.cyclic_freq_uhz
            );
            let rel_e = (g.inertia - c.inertia).abs() / c.inertia;
            assert!(
                rel_e <= 2.0e-2,
                "surface_effects l={l} inertia n={}: got={} cap={} rel={rel_e:.3e}",
                g.order,
                g.inertia,
                c.inertia
            );
        }
    }

    let initial_y = if model.controls.initial_y < 0.0 {
        0.28
    } else {
        model.controls.initial_y
    };
    let sample = eval_model_astero_sample_with_output_root(
        &model,
        &ctrl,
        &[0.0; 10],
        AsteroParamSet {
            initial_mass: model.m_grav[0] / MSUN,
            initial_y,
            initial_feh: 0.0,
            alpha: model.controls.mixing_length_alpha,
            f_ov: 0.0,
            my_param1: 0.0,
            my_param2: 0.0,
            my_param3: 0.0,
        },
        1,
        case_dir,
        &out.path,
    )
    .expect("surface_effects eval_model_astero_sample");
    assert!(sample.chi2.is_finite());
    for l in 0..4 {
        assert_eq!(sample.model_freqs[l].len(), ctrl.nl[l]);
    }
}

fn verify_astero_adipls_captures(paths: &CaptureCasePaths) {
    let case_dir = &paths.case_dir;
    let model =
        load_and_hydrate_mod(case_dir, paths.inlist_name, &paths.mod_path);
    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    ctrl.add_center_point = true;
    ctrl.keep_surface_point = false;
    ctrl.add_atmosphere = true;
    let mut driver =
        AsteroAdipls::init_with_redistribute(case_dir, &ctrl, true)
            .expect("astero_adipls init_with_redistribute");
    let out = TempCaseDir::new("captures_astero_adipls_out");
    driver.set_output_root(&out.path, &ctrl.astero_results_directory);
    assert!(driver.redistrb_input().is_some());

    let r_cm = RSUN * eval_photosphere_info(&model).r_rsun;
    let g_cgs = model.cgrav[0];
    let m_g = model.m_grav[0];
    let got = driver
        .do_adipls_get_one_el_info(
            &model, 0, 50.0, 1000.0, 200, r_cm, g_cgs, m_g, 0.0, true, false,
            true, 0, 1.0,
        )
        .expect("astero_adipls do_adipls_get_one_el_info");
    let cap_modes = load_captured_modes_by_call(&paths.modes_tsv);
    let cap = &cap_modes[&1];
    assert_ne!(got.len(), 0);
    assert_eq!(got.len(), cap.len(), "astero_adipls call 1 mode count");
    for (g, c) in got.iter().zip(cap.iter()) {
        assert_eq!(g.el, c.el);
        assert_eq!(g.order, c.order);
        let rel = (g.cyclic_freq - c.cyclic_freq_uhz).abs() / c.cyclic_freq_uhz;
        assert!(
            rel <= 2.0e-3,
            "astero_adipls n={}: got={} cap={} rel={rel:.3e}",
            g.order,
            g.cyclic_freq,
            c.cyclic_freq_uhz
        );
    }
}

#[test]
fn test_adipls_a3_captures_parity_pipeline() {
    let Some(surface_paths) = resolve_capture_case(
        "surface_effects",
        "adipls_eval_000001_step_0000954.mod",
        "inlist_surface_effects_header",
    ) else {
        return;
    };
    let Some(astero_paths) = resolve_capture_case(
        "astero_adipls",
        "adipls_eval_000001_step_0000050.mod",
        "inlist",
    ) else {
        return;
    };

    verify_surface_effects_captures(&surface_paths);
    verify_astero_adipls_captures(&astero_paths);
}

#[test]
fn test_adipls_get_one_el_info_requires_cache_and_reads_cached_r_rsun() {
    let dir = TempCaseDir::new("one_el_phot_cache");
    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    ctrl.add_atmosphere = false;
    ctrl.add_center_point = true;
    ctrl.keep_surface_point = false;

    let mut driver = AsteroAdipls::init(&dir.path, &ctrl).expect("init");
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            calculate_brunt_n2: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");

    let err = driver
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, true)
        .expect_err("empty photosphere cache must fail");
    assert!(matches!(err, StarError::InvalidInput(_)));

    // `astero/private/astero_support.f90:109`: reads cached `photosphere_r`.
    spyres_star::io::report::set_phot_info(&mut model);
    let cached = spyres_star::io::report::cached_photosphere_info(&model)
        .expect("cached");
    let modes_before = driver
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, true)
        .expect("cached get_one_el_info");

    model
        .override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.tau_factor = 0.5;
        })
        .unwrap();
    model.tau_base = 1.0e99;
    model.l_center = 16.0 * spyres_const::L_SUN;
    let live = eval_photosphere_info(&model);
    assert_ne!(live.r_rsun.to_bits(), cached.r_rsun.to_bits());

    let modes_after = driver
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, false)
        .expect("get_one_el_info reads cached r_rsun");
    assert_eq!(modes_after.len(), modes_before.len());
    for (a, b) in modes_after.iter().zip(modes_before.iter()) {
        assert_eq!(a.cyclic_freq.to_bits(), b.cyclic_freq.to_bits());
    }
}

#[test]
fn test_run_adipls_set_controls_unconditional_save_targets_and_mode_hook() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    static HOOK_COUNT: AtomicUsize = AtomicUsize::new(0);
    static HOOK_FAIL: AtomicBool = AtomicBool::new(false);

    #[allow(clippy::too_many_arguments)]
    fn mode_info_cb(
        _el: i32,
        _order: i32,
        _em: i32,
        _freq: f64,
        _inertia: f64,
        _x: &[f64],
        _y: &[f64],
        _nn: usize,
        _iy: usize,
    ) -> Result<(), StarError> {
        HOOK_COUNT.fetch_add(1, Ordering::Relaxed);
        if HOOK_FAIL.load(Ordering::Relaxed) {
            Err(StarError::InvalidInput(String::from("mode info abort")))
        } else {
            Ok(())
        }
    }

    let dir = TempCaseDir::new("run_adipls_hooks");
    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    ctrl.add_atmosphere = false;
    ctrl.add_center_point = true;
    ctrl.keep_surface_point = false;

    let mut driver = AsteroAdipls::init(&dir.path, &ctrl).expect("init");
    let mut model = load_zams_model(
        StarControls {
            zbase: 0.02,
            calculate_brunt_n2: true,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("zams");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    spyres_star::io::report::set_phot_info(&mut model);
    model.model_number = 3;

    // 1. `run_adipls(first_time=true)` resets cached model and returns empty.
    driver
        .store_model(&model, false, false)
        .expect("store_model");
    assert!(driver.stored_model().is_some());
    let first = driver
        .run_adipls(&model, true, false, true, false, false, false)
        .expect("first_time run_adipls");
    assert_eq!(first.len(), 0);
    assert!(driver.stored_model().is_none());

    // 2. `set_adipls_controls` + `run_adipls(first_time=false)` drives ADIPLS.
    let r_cm = RSUN * eval_photosphere_info(&model).r_rsun;
    let m_g = model.m_grav[0];
    let sig_fac =
        spyres_adipls::sig_fac_adipls_support(r_cm, STANDARD_CGRAV, m_g);
    let sig1 = spyres_adipls::sig_from_nu_uhz(sig_fac, 1000.0);
    let sig2 = spyres_adipls::sig_from_nu_uhz(sig_fac, 3500.0);
    driver.set_adipls_controls(
        0, 0, 0.0, 1.0, 1, 80, sig1, sig2, 0.01, 2, 0, 0, 0, 0,
    );
    assert_eq!(driver.controls().cadi_param.iscan, 80);

    HOOK_COUNT.store(0, Ordering::Relaxed);
    HOOK_FAIL.store(false, Ordering::Relaxed);
    driver.set_other_adipls_mode_info(true, Some(mode_info_cb));
    let sol_modes = driver
        .run_adipls(&model, false, true, true, false, false, false)
        .expect("run_adipls solver");
    assert_ne!(sol_modes.len(), 0);
    assert!(HOOK_COUNT.load(Ordering::Relaxed) >= sol_modes.len());

    // 3. Hook error propagates cleanly.
    HOOK_FAIL.store(true, Ordering::Relaxed);
    let hook_err = driver
        .run_adipls(&model, false, false, true, false, false, false)
        .expect_err("hook error must propagate");
    assert!(hook_err.to_string().contains("mode info abort"));
    driver.set_other_adipls_mode_info(false, None);

    // 4. `do_adipls_get_one_el_info_full` unconditionally overwrites save targets
    // even with `save_mode_info = false`.
    let target_order = sol_modes[0].order;
    ctrl.save_mode_model_number = 3;
    let mut driver2 = AsteroAdipls::init(&dir.path, &ctrl).expect("init 2");
    let _ = driver2
        .do_adipls_get_one_el_info_with_save(
            &model,
            0,
            1000.0,
            3500.0,
            80,
            r_cm,
            STANDARD_CGRAV,
            m_g,
            135.0,
            false,
            false,
            true,
            false,
            target_order,
            "outputs/uncond_save.data",
            0,
            1.0,
        )
        .expect("unconditional save target overwrite");
    assert!(dir.path.join("outputs/uncond_save.data").is_file());
}

/// The `handler:` section of a solver's debug text: the `save`d state of the
/// post-processing routines (`varfrq`, `setssm`, `lir`, `varcon`).
fn handler_saved_text(solver: &spyres_adipls::AdiplsSolver) -> String {
    let text = format!("{solver:?}");
    let start = text.find("handler: HandlerSaved").expect("handler section");
    text[start..].to_string()
}

#[test]
fn test_adipls_post_processing_state_is_carried_between_calls_and_reset_per_run(
) {
    let dir = TempCaseDir::new("carry");
    dir.write_file("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    let mut ctrl = AsteroSearchControls::default();
    ctrl.oscillation_code = String::from("adipls");
    ctrl.add_atmosphere = false;
    ctrl.add_center_point = true;
    ctrl.keep_surface_point = false;
    let model = hydrated_solar_zams();

    AsteroAdipls::begin_run(&dir.path);
    let mut first = AsteroAdipls::init(&dir.path, &ctrl).expect("init");
    let fresh = handler_saved_text(first.solver());
    assert!(fresh.contains("varcon: None"), "{fresh}");
    first
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, true)
        .expect("l=0 call");
    // The production handler (`AdiplsModeSaveSigoutHandler`) hands the
    // `varfrq` cache, `setssm` state and `varcon` back to the solver.
    let after_first = handler_saved_text(first.solver());
    assert_ne!(after_first, fresh);
    assert!(after_first.contains("varcon: Some"), "{after_first}");

    // The driver of the next model shares the solver and its state.
    let mut second = AsteroAdipls::init(&dir.path, &ctrl).expect("init 2");
    assert!(std::ptr::eq(first.solver(), second.solver()));
    second
        .get_one_el_info(&model, 0, 1000.0, 3500.0, 120, 135.0, true)
        .expect("second call");
    assert!(handler_saved_text(second.solver()).contains("varcon: Some"));

    // A new run starts from fresh state, not from this run's.
    AsteroAdipls::begin_run(&dir.path);
    let third = AsteroAdipls::init(&dir.path, &ctrl).expect("init 3");
    assert!(!std::ptr::eq(first.solver(), third.solver()));
    assert_eq!(handler_saved_text(third.solver()), fresh);
    AsteroAdipls::begin_run(&dir.path);
}
