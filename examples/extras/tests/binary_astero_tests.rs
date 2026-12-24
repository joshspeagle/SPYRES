// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit, CLI, dispatch, and stock-digest tests for the five custom binary and
//! eight astero handlers in `examples/extras/` (`#1834`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_astero::{AsteroExtras, AsteroSearchControls};
use spyres_binary::{
    BinaryExtras, BinaryExtrasAction, BinaryInlistControls, BinarySystem,
    BinaryXtra,
};
use spyres_const::{
    MixingType, CLIGHT, L_SUN, M_SUN, PI, RSUN, SECDAY, SECYER, STANDARD_CGRAV,
};
use spyres_examples_extras::astero_extras::{
    parse_targets_inc, AsteroAdiplsExtras, AsteroGyreExtras,
    ExampleAsteroExtras, FastFromFileAsteroExtras, SampleFilesAsteroExtras,
    SearchAsteroExtras, SurfaceEffectsExtras,
};
use spyres_examples_extras::binary_extras::{
    double_bh_brott_wind_msun_yr, DoubleBhBinaryExtras,
    JdotGrCheckBinaryExtras, JdotLsCheckBinaryExtras, JdotMlCheckBinaryExtras,
    WindFedBhHmxbBinaryExtras,
};
use spyres_examples_extras::{
    dispatch_astero_handler, dispatch_astero_handler_with_case_dir,
    dispatch_astero_star_extras, dispatch_binary_handler,
    ExtrasDispatchRequest, LINKED_ASTERO_HANDLERS, LINKED_BINARY_HANDLERS,
    LINKED_STAR_HANDLERS,
};
use spyres_math::{log, pow};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::{StarControls, StarExtras, StarJobControls, StarModel};

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path =
            std::env::temp_dir().join(format!("spyres_x6h_{label}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const STOCK_STAR_CASES: [&str; 22] = [
    "1.3M_ms_high_Z",
    "1.5M_with_diffusion",
    "16M_conv_premix",
    "16M_predictive_mix",
    "7M_prems_to_AGB",
    "custom_colors",
    "custom_rates",
    "high_mass",
    "high_z",
    "irradiated_planet",
    "make_brown_dwarf",
    "make_he_wd",
    "make_metals",
    "make_planets",
    "make_zams",
    "make_zams_low_mass",
    "make_zams_ultra_high_mass",
    "starspots",
    "timing",
    "wd_c_core_ignition",
    "wd_he_shell_ignition",
    "wd_stable_h_burn",
];

const STOCK_BINARY_CASES: [&str; 3] = [
    "evolve_both_stars",
    "star_plus_point_mass",
    "star_plus_point_mass_explicit_mdot",
];

fn dispatch_req(handler: &str) -> ExtrasDispatchRequest<'_> {
    ExtrasDispatchRequest {
        config_path: "spyres.toml",
        table_name: "[extras]",
        language: "rust",
        handler: Some(handler),
        status: Some("active"),
        fortran_source: None,
        detected_hooks: &[],
        stub_path: None,
    }
}

#[allow(clippy::cast_precision_loss)]
fn synthetic_star(nz: usize, h1: f64, he4: f64, he3: f64) -> StarModel {
    let controls = StarControls {
        x_ctrl: vec![0.0; 10],
        x_integer_ctrl: vec![0; 10],
        x_logical_ctrl: vec![false; 10],
        x_character_ctrl: vec![String::new(); 10],
        zbase: 0.017,
        ..StarControls::default()
    };
    let net = spyres_star::global_basic_net();
    let species = net.chem_id.len();
    let mut model = StarModel::new(
        nz,
        net.chem_id.clone(),
        StarJobControls::default(),
        controls,
    );
    model.mstar = 20.0 * M_SUN;
    model.dq = vec![1.0 / (nz as f64); nz];
    model.dm = vec![model.mstar / (nz as f64); nz];
    model.m = (0..nz)
        .map(|k| model.mstar * (1.0 - (k as f64) * 0.5 / (nz as f64)))
        .collect();
    model.r = (0..nz)
        .map(|k| (10.0 - (k as f64) * 5.0 / (nz as f64)) * RSUN)
        .collect();
    model.rho = vec![1.0; nz];
    model.lnd = vec![0.0; nz];
    model.t = vec![1.0e7; nz];
    model.ln_t = vec![log(1.0e7); nz];
    model.lum = vec![1.0e5 * L_SUN; nz];
    model.teff = 3.5e4;
    model.star_age = 1.0e3;
    model.tau = vec![2.0 / 3.0; nz];
    model.opacity = vec![0.4; nz];
    model.eps_nuc = vec![model.lum[0] / model.dm[0]; nz];
    model.eps_nuc_neu_total = vec![0.0; nz];
    model.non_nuc_neu = vec![0.0; nz];
    model.aux.eps_nuc_categories = vec![[0.0; 24]; nz];
    model.aux.surf_avg_rot.omega = 2.0 * PI / (2.0 * SECDAY);
    model.xa = vec![0.0; nz * species];
    let h1_idx = model.iso_names.iter().position(|n| n == "h1").expect("h1");
    let he3_idx = model
        .iso_names
        .iter()
        .position(|n| n == "he3")
        .expect("he3");
    let he4_idx = model
        .iso_names
        .iter()
        .position(|n| n == "he4")
        .expect("he4");
    for k in 0..nz {
        model.xa[k * species + h1_idx] = h1;
        model.xa[k * species + he3_idx] = he3;
        model.xa[k * species + he4_idx] = he4;
    }
    model.mixing_type = vec![
        MixingType::ConvectiveMixing,
        MixingType::ConvectiveMixing,
        MixingType::NoMixing,
        MixingType::NoMixing,
    ][..nz.min(4)]
        .to_vec();
    model.mixing_type.resize(nz, MixingType::NoMixing);
    let _ = spyres_star::io::report::scalars::set_phot_info(&mut model);
    model
}

fn synthetic_binary_two_stars(
    s1: StarModel,
    s2: StarModel,
    sep_rsun: f64,
) -> BinarySystem {
    let ctrl = BinaryInlistControls {
        m1_msun: 20.0,
        m2_msun: 15.0,
        initial_period_in_days: 0.0,
        initial_separation_in_rsuns: sep_rsun,
        ..BinaryInlistControls::default()
    };
    BinarySystem::from_controls_two_stars(s1, s2, ctrl)
        .expect("build two-star binary")
}

#[test]
fn dispatch_and_cli_list_handlers_json_report_all_binary_and_astero_keys() {
    let bin_keys = [
        "examples_extras::binary::double_bh",
        "examples_extras::binary::jdot_gr_check",
        "examples_extras::binary::jdot_ls_check",
        "examples_extras::binary::jdot_ml_check",
        "examples_extras::binary::wind_fed_bhhmxb",
    ];
    let ast_keys = [
        "examples_extras::astero::astero_adipls",
        "examples_extras::astero::astero_gyre",
        "examples_extras::astero::example_astero",
        "examples_extras::astero::fast_from_file",
        "examples_extras::astero::fast_newuoa",
        "examples_extras::astero::fast_scan_grid",
        "examples_extras::astero::fast_simplex",
        "examples_extras::astero::surface_effects",
    ];

    assert_eq!(LINKED_BINARY_HANDLERS.len(), 5);
    assert_eq!(LINKED_ASTERO_HANDLERS.len(), 8);
    for key in bin_keys {
        assert!(LINKED_BINARY_HANDLERS.contains(&key));
        assert!(dispatch_binary_handler(&dispatch_req(key)).is_ok());
    }
    for key in ast_keys {
        assert!(LINKED_ASTERO_HANDLERS.contains(&key));
        assert!(matches!(
            dispatch_astero_handler(&dispatch_req(key)),
            Ok(Some(_))
        ));
        assert!(matches!(
            dispatch_astero_handler_with_case_dir(
                &dispatch_req(key),
                std::path::Path::new("."),
            ),
            Ok(Some(_))
        ));
    }

    for star_key in [
        "examples_extras::astero::astero_adipls",
        "examples_extras::astero::astero_gyre",
        "examples_extras::astero::surface_effects",
    ] {
        assert!(matches!(dispatch_astero_star_extras(star_key), Ok(Some(_))));
    }
    for search_key in [
        "examples_extras::astero::example_astero",
        "examples_extras::astero::fast_from_file",
        "examples_extras::astero::fast_newuoa",
        "examples_extras::astero::fast_scan_grid",
        "examples_extras::astero::fast_simplex",
    ] {
        assert!(matches!(dispatch_astero_star_extras(search_key), Ok(None)));
    }
    assert!(
        dispatch_astero_star_extras("examples_extras::astero::missing")
            .is_err()
    );

    let bin_exe = env!("CARGO_BIN_EXE_spyres-examples-extras");
    let output = Command::new(bin_exe)
        .arg("--list-handlers-json")
        .output()
        .expect("run --list-handlers-json");
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    for key in bin_keys {
        assert!(stdout.contains(key), "missing {key} in {stdout}");
    }
    for key in ast_keys {
        assert!(stdout.contains(key), "missing {key} in {stdout}");
    }
}

#[test]
fn stock_twenty_five_cases_require_no_custom_handler() {
    assert_eq!(STOCK_STAR_CASES.len() + STOCK_BINARY_CASES.len(), 25);
    for name in STOCK_STAR_CASES {
        let key = format!("examples_extras::star::{name}");
        assert!(
            !LINKED_STAR_HANDLERS.contains(&key.as_str()),
            "stock case should not be linked: {key}"
        );
    }
    for name in STOCK_BINARY_CASES {
        let key = format!("examples_extras::binary::{name}");
        assert!(
            !LINKED_BINARY_HANDLERS.contains(&key.as_str()),
            "stock case should not be linked: {key}"
        );
    }

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let init_text = fs::read_to_string(
        repo_root
            .join("tests")
            .join("case_extras")
            .join("__init__.py"),
    )
    .expect("read tests/case_extras/__init__.py");
    assert!(init_text.contains("STOCK_EXTRAS_DIGESTS"));

    if let Ok(mesa_dir) = std::env::var("MESA_DIR") {
        let mesa_path = PathBuf::from(mesa_dir);
        if mesa_path.join("star").join("test_suite").is_dir() {
            // Use stdlib-only Python so this test works in the Rust CI job
            // where `install-python-pkg` is false and `spyres` / `jax` are absent.
            let py_script = r#"
import ast, hashlib, pathlib, re, sys
repo = pathlib.Path(sys.argv[1])
mesa = pathlib.Path(sys.argv[2])
init_path = repo / "tests" / "case_extras" / "__init__.py"
tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
stock = None
for node in tree.body:
    target = None
    value = None
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        target, value = node.target.id, node.value
    elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        target, value = node.targets[0].id, node.value
    if target == "STOCK_EXTRAS_DIGESTS" and isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "frozenset" and len(value.args) == 1:
        stock = frozenset(ast.literal_eval(value.args[0]))
        break
assert stock is not None and len(stock) == 8, stock
inc_re = re.compile(r'include\s+[\'"]([^\'"]+)[\'"]', re.IGNORECASE)
def digest(case_dir):
    src_dir = case_dir / "src"
    texts = []
    for rel in ("run_star_extras.f90", "run_binary_extras.f90"):
        target = src_dir / rel
        if not target.is_file():
            texts.append("")
            continue
        raw = target.read_text(encoding="utf-8", errors="replace")
        parts = [raw]
        for inc_name in inc_re.findall(raw):
            inc_path = src_dir / inc_name
            if inc_path.is_file():
                parts.append(inc_path.read_text(encoding="utf-8", errors="replace"))
        joined = "\n".join(parts)
        lines = [line.split("!", 1)[0].strip().lower() for line in joined.splitlines()]
        norm = re.sub(r"\s+", " ", " ".join(line for line in lines if line))
        texts.append(norm)
    return hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
hits = sorted(
    f"{s}/{c.name}"
    for s in ("star", "binary", "astero")
    for c in (mesa / s / "test_suite").iterdir()
    if c.is_dir() and (c / "src").is_dir() and digest(c) in stock
)
assert len(hits) == 25, (len(hits), hits)
print(len(hits))
"#;
            let py_out = Command::new("python3")
                .arg("-c")
                .arg(py_script)
                .arg(&repo_root)
                .arg(&mesa_path)
                .output()
                .expect("run python stock digest check");
            assert!(
                py_out.status.success(),
                "stock digest check failed: {}",
                String::from_utf8_lossy(&py_out.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&py_out.stdout).trim(), "25");
        }
    }
}

#[test]
fn double_bh_covers_wind_audited_writes_and_termination_branches() {
    let s1 = synthetic_star(4, 0.7, 0.28, 0.0);
    let s2 = synthetic_star(4, 0.7, 0.28, 0.0);
    assert_eq!(
        double_bh_brott_wind_msun_yr(
            &s1,
            true,
            1.0e5 * L_SUN,
            20.0 * M_SUN,
            10.0 * RSUN,
            4.0e4
        )
        .expect("wind with ignore_rlof"),
        0.0
    );
    let w_hot = double_bh_brott_wind_msun_yr(
        &s1,
        false,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .expect("hot wind");
    assert!(w_hot < 0.0 && w_hot.is_finite());

    let mut bin = synthetic_binary_two_stars(s1, s2, 50.0);
    let mut extras = DoubleBhBinaryExtras::new();
    bin.set_ignore_rlof_flag(true);
    bin.rl_relative_gap = [0.1, -0.2];
    bin.donor.eps_nuc = vec![bin.donor.lum[0] / (bin.donor.dm[0] * 4.0); 4];
    bin.donor.apply_extras_controls_diff("test:double_bh", |c| {
        c.mix_wind.delta_mdot_hard_limit = 0.5;
    });
    let before_bin_writes = bin.controls.write_log().events().len();
    let before_s1_writes = bin.donor.controls.write_log().events().len();
    assert_eq!(extras.finish_step(&mut bin), BinaryExtrasAction::KeepGoing);
    assert!(!bin.ignore_rlof_flag);
    assert!(bin.controls.terminate_if_l2_overflow);
    assert!((bin.controls.max_implicit_abs_mdot - 1.0e-3).abs() < 1.0e-15);
    assert!(
        (bin.donor.controls.mix_wind.delta_mdot_hard_limit - (-1.0)).abs()
            < 1.0e-15
    );
    assert!(bin.controls.write_log().events().len() > before_bin_writes);
    assert!(bin.donor.controls.write_log().events().len() > before_s1_writes);

    // L2 overflow at ZAMS terminates.
    bin.set_ignore_rlof_flag(true);
    bin.rl_relative_gap = [0.5, -0.2];
    assert_eq!(
        extras.finish_step(&mut bin),
        BinaryExtrasAction::Terminate(String::from(
            "extras_binary_finish_step"
        ))
    );

    // Both stars depleted in He4 transitions point_mass_i and terminates.
    let mut s1_dep = synthetic_star(4, 0.0, 0.0, 0.0);
    let mut s2_dep = synthetic_star(4, 0.0, 0.0, 0.0);
    let c12_idx = s1_dep
        .iso_names
        .iter()
        .position(|n| n == "c12")
        .expect("c12");
    let sp = s1_dep.species;
    for k in 0..4 {
        s1_dep.xa[k * sp + c12_idx] = 1.0;
        s2_dep.xa[k * sp + c12_idx] = 1.0;
    }
    let mut bin_dep = synthetic_binary_two_stars(s1_dep, s2_dep, 50.0);
    assert_eq!(
        extras.finish_step(&mut bin_dep),
        BinaryExtrasAction::Terminate(String::from(
            "extras_binary_finish_step"
        ))
    );
    assert_eq!(bin_dep.point_mass_i, 1);
}

#[test]
fn double_bh_xs_boundary_uses_hamann_and_overflow_updates_both_stars() {
    let s1 = synthetic_star(4, 0.7, 0.28, 0.0);
    let s2 = synthetic_star(4, 0.7, 0.28, 0.0);
    // At exact Xs == 0.7 above Teff_jump, upstream leaves alfa = 0 (Hamann).
    let w_edge = double_bh_brott_wind_msun_yr(
        &s1,
        false,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .expect("edge wind");
    let expected_hamann =
        -spyres_math::exp10(-11.95 + 1.5 * 5.0 - 2.85 * 0.7) / 10.0;
    assert!(
        (w_edge - expected_hamann).abs() < 1.0e-15 * expected_hamann.abs(),
        "expected Hamann wind {expected_hamann} at xs=0.7, got {w_edge}"
    );
    let s1_high_x = synthetic_star(4, 0.71, 0.27, 0.0);
    let w_vink = double_bh_brott_wind_msun_yr(
        &s1_high_x,
        false,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .expect("vink wind");
    assert!((w_vink - w_edge).abs() > 1.0e-8);

    let mut bin = synthetic_binary_two_stars(s1, s2, 50.0);
    let mut extras = DoubleBhBinaryExtras::new();
    bin.set_ignore_rlof_flag(true);
    bin.rl_relative_gap = [0.1, -0.2];
    bin.donor.eps_nuc = vec![bin.donor.lum[0] / (bin.donor.dm[0] * 4.0); 4];
    for idx in [1, 2] {
        bin.star_mut(idx)
            .expect("star present")
            .apply_extras_controls_diff("test:double_bh", |c| {
                c.mix_wind.delta_mdot_hard_limit = 0.5;
            });
    }
    let before_s1 = bin.donor.controls.write_log().events().len();
    let before_s2 = bin
        .star_slot_ref(2)
        .expect("s2 present")
        .controls
        .write_log()
        .events()
        .len();
    assert_eq!(extras.finish_step(&mut bin), BinaryExtrasAction::KeepGoing);
    assert!(
        (bin.donor.controls.mix_wind.delta_mdot_hard_limit - (-1.0)).abs()
            < 1.0e-15
    );
    let s2_after = bin.star_slot_ref(2).expect("s2 present");
    assert!(
        (s2_after.controls.mix_wind.delta_mdot_hard_limit - (-1.0)).abs()
            < 1.0e-15
    );
    assert!(bin.donor.controls.write_log().events().len() > before_s1);
    assert!(s2_after.controls.write_log().events().len() > before_s2);

    // `double_bh` reads `s% xa(h1, 1)` (cell 0), not `surface_avg_x`.
    let mut s1_grad = synthetic_star(4, 0.5, 0.48, 0.0);
    let h1_idx = s1_grad
        .iso_names
        .iter()
        .position(|n| n == "h1")
        .expect("h1");
    s1_grad.xa[h1_idx] = 0.7;
    s1_grad.apply_extras_controls_diff("test:double_bh", |c| {
        c.output.surface_avg_abundance_dq = 1.0;
    });
    let w_grad = double_bh_brott_wind_msun_yr(
        &s1_grad,
        false,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .expect("grad wind");
    assert!(
        (w_grad - expected_hamann).abs() < 1.0e-15 * expected_hamann.abs(),
        "expected cell-0 xs=0.7 wind {expected_hamann}, got {w_grad}"
    );
}

#[test]
fn double_bh_brott_wind_fails_closed_on_empty_mesh_or_missing_isotope() {
    let mut empty = synthetic_star(4, 0.7, 0.28, 0.0);
    empty.nz = 0;
    assert!(double_bh_brott_wind_msun_yr(
        &empty,
        false,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .is_err());

    let mut no_h1 = synthetic_star(4, 0.7, 0.28, 0.0);
    no_h1.iso_names.iter_mut().for_each(|n| {
        if n == "h1" {
            *n = String::from("x_missing");
        }
    });
    assert!(double_bh_brott_wind_msun_yr(
        &no_h1,
        false,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .is_err());

    let mut no_he4 = synthetic_star(4, 0.7, 0.28, 0.0);
    no_he4.iso_names.iter_mut().for_each(|n| {
        if n == "he4" {
            *n = String::from("y_missing");
        }
    });
    assert!(double_bh_brott_wind_msun_yr(
        &no_he4,
        true,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .is_err());

    let mut short_xa = synthetic_star(4, 0.7, 0.28, 0.0);
    short_xa.xa.clear();
    assert!(double_bh_brott_wind_msun_yr(
        &short_xa,
        false,
        1.0e5 * L_SUN,
        30.0 * M_SUN,
        10.0 * RSUN,
        4.0e4,
    )
    .is_err());
}

#[test]
fn jdot_checks_update_xtra_on_history_write_not_check_model() {
    let s1 = synthetic_star(4, 0.7, 0.28, 0.0);
    let s2 = synthetic_star(4, 0.7, 0.28, 0.0);
    let mut bin = synthetic_binary_two_stars(s1, s2, 10.0);

    // With stored xtra == 0, check_model keeps going even if separation moved.
    let mut gr = JdotGrCheckBinaryExtras::new();
    bin.separation = 20.0 * RSUN;
    assert_eq!(gr.check_model(&mut bin), BinaryExtrasAction::KeepGoing);
    assert_eq!(gr.binary_xtra().xtra[0], 0.0);
    // History write populates xtra(1); subsequent check_model sees it.
    let cols_gr = gr.extra_binary_history_columns(&bin);
    let exp_gr = cols_gr[0].1;
    let err_gr = (exp_gr - 20.0) / exp_gr;
    assert!((gr.binary_xtra().xtra[0] - err_gr).abs() < 1.0e-15);
    assert_eq!(
        gr.check_model(&mut bin),
        BinaryExtrasAction::Terminate(String::from(
            "extras_binary_check_model"
        ))
    );

    let mut ml = JdotMlCheckBinaryExtras::new();
    bin.mass_transfer_alpha = 0.1;
    bin.mass_transfer_beta = 0.2;
    bin.mass_transfer_delta = 0.1;
    bin.mass_transfer_gamma = 1.0;
    bin.separation = 20.0 * RSUN;
    assert_eq!(ml.check_model(&mut bin), BinaryExtrasAction::KeepGoing);
    assert_eq!(ml.binary_xtra().xtra[0], 0.0);
    let cols_ml = ml.extra_binary_history_columns(&bin);
    let exp_ml = cols_ml[0].1;
    let err_ml = (exp_ml - 20.0) / exp_ml;
    assert!((ml.binary_xtra().xtra[0] - err_ml).abs() < 1.0e-15);
    assert_eq!(
        ml.check_model(&mut bin),
        BinaryExtrasAction::Terminate(String::from(
            "extras_binary_check_model"
        ))
    );
}

#[test]
fn jdot_and_wind_fed_binary_handlers_match_formulas_and_xtra() {
    let s1 = synthetic_star(4, 0.7, 0.28, 0.0);
    let s2 = synthetic_star(4, 0.7, 0.28, 0.0);
    let mut bin = synthetic_binary_two_stars(s1, s2, 10.0);

    // jdot_gr_check
    let mut gr = JdotGrCheckBinaryExtras::new();
    let exp_gr = gr.update_expected_separation(&bin);
    let cols_gr = gr.extra_binary_history_columns(&bin);
    assert_eq!(cols_gr[0].0, "expected_separation");
    assert!((cols_gr[0].1 - exp_gr).abs() < 1.0e-12);
    assert!(gr.supports_set_binary_xtra());
    let mut xtra_gr = BinaryXtra::default();
    xtra_gr.xtra[0] = 0.05;
    gr.set_binary_xtra(&xtra_gr);
    assert!((gr.binary_xtra().xtra[0] - 0.05).abs() < 1.0e-15);
    bin.separation = 10.0 * RSUN;
    let _ = gr.extra_binary_history_columns(&bin);
    assert_eq!(gr.check_model(&mut bin), BinaryExtrasAction::KeepGoing);
    bin.donor.mstar_dot = -1.0;
    assert_eq!(
        gr.check_model(&mut bin),
        BinaryExtrasAction::Terminate(String::from(
            "extras_binary_check_model"
        ))
    );

    // jdot_ml_check
    let mut ml = JdotMlCheckBinaryExtras::new();
    bin.donor.mstar_dot = 0.0;
    bin.mass_transfer_alpha = 0.1;
    bin.mass_transfer_beta = 0.2;
    bin.mass_transfer_delta = 0.1;
    bin.mass_transfer_gamma = 1.0;
    let cols_ml = ml.extra_binary_history_columns(&bin);
    assert_eq!(cols_ml[0].0, "expected_separation");
    assert!(cols_ml[0].1.is_finite());
    assert_eq!(
        ml.check_model(&mut bin),
        BinaryExtrasAction::Terminate(String::from(
            "extras_binary_check_model"
        ))
    );

    // jdot_ls_check (exact upstream typo `spin_orital_period_ratio`)
    let ls = JdotLsCheckBinaryExtras::new();
    let cols_ls = ls.extra_star_history_columns(&bin, 1);
    assert_eq!(cols_ls.len(), 4);
    assert_eq!(cols_ls[3].0, "spin_orital_period_ratio");
    assert!((cols_ls[0].1 - 2.0).abs() < 1.0e-12);

    // wind_fed_bhhmxb
    let s_d = synthetic_star(4, 0.7, 0.28, 0.0);
    let ctrl_wf = BinaryInlistControls {
        m1_msun: 20.0,
        m2_msun: 10.0,
        initial_period_in_days: 0.0,
        initial_separation_in_rsuns: 40.0,
        ..BinaryInlistControls::default()
    };
    let mut bin_wf =
        BinarySystem::from_controls_point_mass(s_d, ctrl_wf).expect("wf bin");
    let mut wf = WindFedBhHmxbBinaryExtras::new();
    assert_eq!(
        wf.startup(&mut bin_wf, false),
        BinaryExtrasAction::KeepGoing
    );
    let mdot_edd = 1.0e18;
    let eta = 0.1;
    let acc_lum = 1.0e38;
    let donor_wind = -2.0e18;
    let xfer_frac = 0.6;
    let mdot_xfer = donor_wind * xfer_frac;
    let c2 = CLIGHT * CLIGHT;
    bin_wf.model_number = 2;
    bin_wf.donor.mstar_dot = donor_wind;
    bin_wf.mtransfer_rate = 0.0;
    bin_wf.step_mtransfer_rate = 0.0;
    bin_wf.last_mdot.mdot_edd = mdot_edd;
    bin_wf.last_mdot.mdot_edd_eta = eta;
    bin_wf.last_mdot.accretion_luminosity = acc_lum;
    bin_wf.last_mdot.wind_xfer_fraction = [xfer_frac, 0.0];
    bin_wf.last_mdot.mdot_wind_transfer = [mdot_xfer, 0.0];
    bin_wf.last_mdot.mdot_system_wind = [donor_wind * (1.0 - xfer_frac), 0.0];
    bin_wf.last_mdot.component_mdot = [donor_wind, mdot_edd * (1.0 - eta)];
    bin_wf.last_mdot.mdot_system_transfer =
        [0.0, mdot_xfer + mdot_edd - acc_lum / c2];
    assert_eq!(wf.finish_step(&mut bin_wf), BinaryExtrasAction::KeepGoing);
    assert!(wf.lx_tested_super_edd);
    assert!(!wf.lx_tested_sub_edd);

    // Sub-Eddington pass sets both phases.
    let sub_wind = -1.0e17;
    let sub_xfer = sub_wind * xfer_frac;
    bin_wf.donor.mstar_dot = sub_wind;
    bin_wf.last_mdot.mdot_wind_transfer = [sub_xfer, 0.0];
    bin_wf.last_mdot.mdot_system_wind = [sub_wind * (1.0 - xfer_frac), 0.0];
    bin_wf.last_mdot.component_mdot = [sub_wind, -sub_xfer * (1.0 - eta)];
    bin_wf.last_mdot.mdot_system_transfer = [0.0, -acc_lum / c2];
    assert_eq!(wf.finish_step(&mut bin_wf), BinaryExtrasAction::KeepGoing);
    assert!(wf.lx_tested_sub_edd);
    wf.after_evolve(&mut bin_wf).expect("after_evolve");
    assert_eq!(wf.both_phases_tested, Some(true));

    // Verify constants referenced cleanly.
    let _ = (STANDARD_CGRAV, SECYER);
}

#[test]
#[allow(clippy::too_many_lines)]
fn astero_handlers_cover_search_example_files_and_surface_checks() {
    let mut ctrl = AsteroSearchControls::default();
    ctrl.y_frac_he3 = 1.0e-4;
    ctrl.z_div_x_solar = 0.02;
    ctrl.y_depends_on_z = true;
    ctrl.y0 = 0.25;
    ctrl.dydz = 1.5;
    ctrl.f0_ov_div_f_ov = 0.1;
    ctrl.num_digits = 4;
    ctrl.sample_results_prefix = String::from("sample_");
    ctrl.best_model_fgong_filename = String::from("best.fgong");
    ctrl.best_model_gyre_filename = String::from("best.gyre");
    ctrl.best_model_profile_filename = String::from("best.profile");
    ctrl.best_model_save_model_filename = String::from("best.mod");

    let model = synthetic_star(4, 0.7, 0.27, 0.01);
    let mut bundle = InlistBundle {
        case_dir: PathBuf::from("."),
        entry_inlist: String::from("inlist"),
        job: StarJobControls::default(),
        controls: StarControls::default(),
        eos_config: *model.eos_config.get(),
        kap_config: model.kap_config.get().clone(),
        validation_report:
            spyres_schema::validation::ControlValidationReport::default(),
        sections: std::collections::HashMap::new(),
        allow_unsupported_controls: false,
        resolution_factor: None,
    };

    let mut search = SearchAsteroExtras::new();
    search
        .set_param(&mut bundle, &ctrl, "initial_mass", 1.15)
        .expect("mass");
    assert!((bundle.job.new_mass - 1.15).abs() < 1.0e-15);
    search
        .set_param(&mut bundle, &ctrl, "initial_Y", 0.28)
        .expect("Y");
    assert!(bundle.job.set_uniform_initial_composition);
    search
        .set_param(&mut bundle, &ctrl, "initial_FeH", 0.1)
        .expect("FeH");
    search
        .set_param(&mut bundle, &ctrl, "alpha", 1.9)
        .expect("alpha");
    search
        .set_param(&mut bundle, &ctrl, "f_ov", 0.02)
        .expect("f_ov");
    assert_eq!(
        bundle.controls.mix_wind.overshoot_sets[0].scheme,
        "exponential"
    );
    assert!(search.set_param(&mut bundle, &ctrl, "bogus", 1.0).is_err());

    let mh = search
        .set_constraint_value(&model, &ctrl, "M_H")
        .expect("M_H");
    assert!(mh.is_finite());
    assert!(search.set_constraint_value(&model, &ctrl, "Rcz").is_err());

    let mut ex = ExampleAsteroExtras::new();
    assert_eq!(
        ex.extras_after_evolve(&model, 5.0).expect("good chi2"),
        Some(String::from("good chi^2"))
    );
    assert_eq!(ex.termination_code_str.as_deref(), Some("good chi^2"));
    assert_eq!(
        ex.extras_after_evolve(&model, 20.0).expect("high chi2"),
        None
    );

    let tmp = TempDirGuard::new("astero_move");
    fs::write(tmp.path.join("best.fgong"), "f").expect("w");
    fs::write(tmp.path.join("best.gyre"), "g").expect("w");
    let mut ff = FastFromFileAsteroExtras::new();
    ff.set_param(&mut bundle, &ctrl, "semiconv", 0.05)
        .expect("semiconv");
    ff.set_param(&mut bundle, &ctrl, "thermohal", 1.2)
        .expect("thermohal");
    ff.set_param(&mut bundle, &ctrl, "diffusion", 0.8)
        .expect("diffusion");
    assert!((bundle.controls.alpha_semiconvection - 0.05).abs() < 1.0e-15);
    assert!((bundle.controls.thermohaline_coeff - 1.2).abs() < 1.0e-15);
    ff.extras_after_evolve_for_sample(&model, 2.0, &ctrl, &tmp.path, 7)
        .expect("move files");
    assert!(tmp.path.join("sample_0007.fgong").is_file());
    assert!(tmp.path.join("sample_0007.gyre").is_file());

    let mut sf = SampleFilesAsteroExtras::new();
    fs::write(tmp.path.join("best.mod"), "m").expect("w");
    sf.extras_after_evolve_for_sample(&model, 2.0, &ctrl, &tmp.path, 8)
        .expect("sample move");
    assert!(tmp.path.join("sample_0008.mod").is_file());

    // Gyre / Adipls / SurfaceEffects require set_case_dir / set_staged_case_dir.
    let mut m_mut = model;
    let mut gyre_ex = AsteroGyreExtras::new().with_mesa_dir("mesa");
    assert!(
        AsteroExtras::extras_startup(&mut gyre_ex, &mut m_mut, false).is_err()
    );
    let mut adipls_ex = AsteroAdiplsExtras::new();
    assert!(
        StarExtras::extras_startup(&mut adipls_ex, &mut m_mut, false).is_err()
    );

    let tgt_file = tmp.path.join("targets.inc");
    fs::write(
        &tgt_file,
        "target_a3 = -1.0d-10\ntarget_b1 = 1.0d-10\ntarget_b3 = -1.0d-10\n\
         target_p0 = -1.0d-1\ntarget_p1 = 4.5d0\ntarget_s0 = -1.0d-2\n\
         target_s1 = 4.0d0\ntarget_a_div_r = -1.0d0\n",
    )
    .expect("write targets");
    let targets = parse_targets_inc(&tgt_file).expect("parse targets");
    assert_eq!(targets.len(), 8);

    // Exercise SurfaceEffectsExtras::evaluate_checks on synthetic modes.
    let mut se = SurfaceEffectsExtras::new();
    assert!(StarExtras::extras_startup(&mut se, &mut m_mut, false).is_err());
    let nu_max = 3000.0;
    let dnu = 135.0;
    let f0 = vec![2000.0, 2135.0, 2270.0, 2405.0];
    let i0 = vec![1.0e-7, 9.0e-8, 8.0e-8, 7.0e-8];
    let l0_orders = vec![15.0, 16.0, 17.0, 18.0];
    let mut s_ctrl = AsteroSearchControls::default();
    s_ctrl.nl = [4, 2, 2, 2];
    s_ctrl.nu_max = nu_max;
    s_ctrl.delta_nu = dnu;
    s_ctrl.correction_b = 4.9;
    s_ctrl.correction_factor = 1.0;
    let matched_freqs = [
        f0.clone(),
        vec![2065.0, 2200.0],
        vec![2125.0, 2260.0],
        vec![2190.0, 2325.0],
    ];
    let matched_inertias = [
        i0.clone(),
        vec![1.1e-7, 1.0e-7],
        vec![1.2e-7, 1.1e-7],
        vec![1.3e-7, 1.2e-7],
    ];
    for el in 0..4 {
        s_ctrl.freq_target[el] = matched_freqs[el]
            .iter()
            .map(|&f| f - 2.0 * pow(f / nu_max, 4.9))
            .collect();
        s_ctrl.freq_sigma[el] = vec![0.1; s_ctrl.nl[el]];
    }
    let _ = se
        .evaluate_checks(
            &s_ctrl,
            &targets,
            &matched_freqs,
            &matched_inertias,
            &l0_orders,
        )
        .expect("evaluate surface checks");
    assert_eq!(se.perfect_results.len(), 7);
    assert_eq!(se.solar_results.len(), 8);
    assert!((se.perfect_results["a3"] - targets["target_a3"]).abs() < 1.0e-20);
}

#[test]
fn cli_astero_search_writes_tracks_only_when_save_search_tracks_set() {
    let mesa_root = std::env::var_os("MESA_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| {
                PathBuf::from(home).join(".cache/spyres/mesa_test_inputs")
            })
        })
        .expect("MESA_DIR or HOME must be set to locate astero/example_astero");
    let case_dir = mesa_root
        .join("astero")
        .join("test_suite")
        .join("example_astero");
    assert!(
        case_dir.is_dir(),
        "missing astero/example_astero test input at {}",
        case_dir.display()
    );

    let bin_exe = env!("CARGO_BIN_EXE_spyres-examples-extras");
    let tmp = TempDirGuard::new("astero_tracks_cli");
    let check_script = r#"
import json, sys
rec = json.load(open(sys.argv[1], encoding="utf-8"))
want = sys.argv[2] == "1"
expected = {
    "stage": "harness",
    "kind": "instrument",
    "path": "save_search_tracks=true",
}
found = any(
    isinstance(item, dict)
    and item.get("stage") == expected["stage"]
    and item.get("kind") == expected["kind"]
    and item.get("path") == expected["path"]
    for item in rec.get("inputs", [])
)
assert found is want, f"expected save_search_tracks={want}, inputs={rec.get('inputs')}"
"#;

    for (label, save_tracks) in [("without_flag", false), ("with_flag", true)] {
        let out_dir = tmp.path.join(label);
        let rep_path = tmp.path.join(format!("{label}_report.json"));
        let rr_path = tmp.path.join(format!("{label}_run_record.json"));
        let mut cmd = Command::new(bin_exe);
        cmd.args([
            "--suite",
            "astero",
            "--language",
            "rust",
            "--handler",
            "examples_extras::astero::example_astero",
            "--case-dir",
        ])
        .arg(&case_dir)
        .args(["--max-steps", "2", "--skip-optional", "--output-dir"])
        .arg(&out_dir)
        .arg("--report-json")
        .arg(&rep_path)
        .arg("--run-record-path")
        .arg(&rr_path);
        if save_tracks {
            cmd.arg("--save-search-tracks");
        }
        let output = cmd.output().expect("run spyres-examples-extras");
        assert!(
            output.status.success(),
            "{label} failed ({:?}):\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );

        let track_path =
            out_dir.join("tracks").join("sample_0001_history.data");
        if save_tracks {
            let meta = fs::metadata(&track_path).unwrap_or_else(|e| {
                panic!("missing track {}: {e}", track_path.display())
            });
            assert!(meta.len() > 0, "empty track {}", track_path.display());
        } else {
            assert!(
                !out_dir.join("tracks").exists(),
                "unexpected tracks dir without --save-search-tracks"
            );
        }

        let py_out = Command::new("python3")
            .args([
                "-c",
                check_script,
                &rr_path.to_string_lossy(),
                if save_tracks { "1" } else { "0" },
            ])
            .output()
            .expect("run python3 run_record assertion");
        assert!(
            py_out.status.success(),
            "run_record check failed for {label}: {}",
            String::from_utf8_lossy(&py_out.stderr)
        );
    }
}
