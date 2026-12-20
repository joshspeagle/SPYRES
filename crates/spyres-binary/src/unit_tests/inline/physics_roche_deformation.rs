// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `physics/roche_deformation.rs`.

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir()
            .join(format!("spyres_roche_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp roche dir");
        Self { root }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn constant_table_text(val: f64) -> String {
    format!("2\n-1.0 1.0\n2\n0.0 1.0\n{val} {val}\n{val} {val}\n")
}

fn write_minimal_roche_tables(roche_dir: &Path, fp_val: f64) {
    fs::create_dir_all(roche_dir).expect("mkdir roche_data");
    let files = [
        ("fp_data.txt", fp_val),
        ("ft_data.txt", 0.8),
        ("irot_data.txt", 1.25),
        ("psi_data.txt", -1.5),
    ];
    for (name, val) in files {
        fs::write(roche_dir.join(name), constant_table_text(val))
            .expect("write minimal roche table");
    }
}

#[test]
fn test_resolve_roche_data_dir_from_rejects_missing_or_file() {
    let tmp = TempDirGuard::new("root");
    let missing_root = tmp.root.join("missing_mesa");
    fs::create_dir_all(&missing_root).expect("mkdir missing_mesa");
    let expected_missing = missing_root.join("data").join("roche_data");
    let err = resolve_roche_data_dir_from(&missing_root)
        .expect_err("missing data/roche_data must fail");
    assert!(matches!(err, StarError::IoError(_)));
    let msg = err.to_string();
    assert!(
        msg.contains(&expected_missing.display().to_string()),
        "expected missing path in error: {msg}"
    );

    let file_root = tmp.root.join("file_mesa");
    fs::create_dir_all(file_root.join("data")).expect("mkdir data");
    let file_roche = file_root.join("data").join("roche_data");
    fs::write(&file_roche, b"not a dir").expect("write marker file");
    let err_file = resolve_roche_data_dir_from(&file_root)
        .expect_err("non-directory roche_data must fail");
    assert!(
        err_file
            .to_string()
            .contains(&file_roche.display().to_string()),
        "expected non-dir path in error: {err_file}"
    );

    let valid_root = tmp.root.join("valid_mesa");
    let valid_roche = valid_root.join("data").join("roche_data");
    fs::create_dir_all(&valid_roche).expect("mkdir valid roche_data");
    let resolved = resolve_roche_data_dir_from(&valid_root)
        .expect("valid roche_data directory should resolve");
    assert_eq!(resolved, valid_roche);
}

#[test]
fn test_roche_tables_from_dir_requires_dir_and_all_four_files() {
    let tmp = TempDirGuard::new("tables");
    let absent = tmp.root.join("absent_roche_data");
    let err_dir = RocheDeformationTables::from_dir(&absent)
        .expect_err("absent roche_data dir must fail");
    assert!(
        err_dir.to_string().contains(&absent.display().to_string()),
        "expected missing dir in error: {err_dir}"
    );

    let roche_dir = tmp.root.join("roche_data");
    write_minimal_roche_tables(&roche_dir, 0.65);
    let tables = RocheDeformationTables::from_dir(&roche_dir)
        .expect("all four tables present should load");
    assert!((tables.eval_fp(0.0, 0.5) - 0.65).abs() < 1.0e-14);
    assert!((tables.eval_ft(0.0, 0.5) - 0.8).abs() < 1.0e-14);
    assert!((tables.eval_irot(0.0, 0.5) - 1.25).abs() < 1.0e-14);
    assert!((tables.eval_psi(0.0, 0.5) + 1.5).abs() < 1.0e-14);

    for missing_name in [
        "fp_data.txt",
        "ft_data.txt",
        "irot_data.txt",
        "psi_data.txt",
    ] {
        let case_dir = tmp.root.join(format!("missing_{missing_name}"));
        write_minimal_roche_tables(&case_dir, 0.65);
        let missing_file = case_dir.join(missing_name);
        fs::remove_file(&missing_file).expect("remove table file");
        let err = RocheDeformationTables::from_dir(&case_dir)
            .expect_err("incomplete roche_data directory must fail");
        let msg = err.to_string();
        assert!(
            msg.contains(&missing_file.display().to_string()),
            "expected missing file '{missing_name}' in error: {msg}"
        );
    }
}

fn spawn_env_probe(
    mode: &str,
    mesa_dir: Option<&Path>,
    xdg_cache_home: Option<&Path>,
    home: Option<&Path>,
    expected_substr: &str,
) {
    let exe = std::env::current_exe().expect("current test executable");
    let mut cmd = Command::new(exe);
    cmd.args([
        "--exact",
        "roche_deformation::tests::roche_env_probe_worker",
        "--nocapture",
    ])
    .env("SPYRES_ROCHE_ENV_PROBE", mode)
    .env("SPYRES_ROCHE_EXPECTED", expected_substr);
    match mesa_dir {
        Some(p) => {
            cmd.env("MESA_DIR", p);
        }
        None => {
            cmd.env_remove("MESA_DIR");
        }
    }
    match xdg_cache_home {
        Some(p) => {
            cmd.env("XDG_CACHE_HOME", p);
        }
        None => {
            cmd.env_remove("XDG_CACHE_HOME");
        }
    }
    match home {
        Some(p) => {
            cmd.env("HOME", p);
        }
        None => {
            cmd.env_remove("HOME");
        }
    }
    let output = cmd.output().expect("spawn roche env probe process");
    assert!(
        output.status.success(),
        "probe mode '{mode}' failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn roche_env_probe_worker() {
    let Ok(mode) = std::env::var("SPYRES_ROCHE_ENV_PROBE") else {
        return;
    };
    let expected = std::env::var("SPYRES_ROCHE_EXPECTED").unwrap_or_default();
    match mode.as_str() {
        "expect_dir_error" => {
            let dir_err = resolve_roche_data_dir()
                .expect_err("resolve_roche_data_dir must fail loudly");
            assert!(
                dir_err.to_string().contains(&expected),
                "missing expected path '{expected}' in dir error: {dir_err}"
            );
            let global_err = RocheDeformationTables::global()
                .expect_err("global() must fail loudly");
            assert!(
                global_err.to_string().contains(&expected),
                "missing expected path '{expected}' in global error: \
                 {global_err}"
            );
        }
        "expect_global_error" => {
            let global_err = RocheDeformationTables::global()
                .expect_err("partial roche_data must fail loudly");
            assert!(
                global_err.to_string().contains(&expected),
                "missing expected path '{expected}' in global error: \
                 {global_err}"
            );
        }
        "expect_fp_val" => {
            let want: f64 = expected.parse().expect("expected fp float");
            let tables = RocheDeformationTables::global()
                .expect("expected valid roche tables");
            let got = tables.eval_fp(0.0, 0.5);
            assert!(
                (got - want).abs() < 1.0e-14,
                "loaded wrong roche root: got fp={got}, want fp={want}"
            );
        }
        other => {
            panic!("unexpected SPYRES_ROCHE_ENV_PROBE mode: {other}")
        }
    }
}

#[test]
fn test_resolve_roche_data_dir_uses_single_root_without_fallback() {
    let tmp = TempDirGuard::new("env_probe");
    let mesa_empty = tmp.root.join("mesa_empty");
    let mesa_partial = tmp.root.join("mesa_partial");
    let mesa_valid = tmp.root.join("mesa_valid");
    let xdg_empty = tmp.root.join("xdg_empty");
    let xdg_valid = tmp.root.join("xdg_valid");
    let home_valid = tmp.root.join("home_valid");

    fs::create_dir_all(&mesa_empty).expect("mkdir mesa_empty");
    fs::create_dir_all(&xdg_empty).expect("mkdir xdg_empty");

    write_minimal_roche_tables(
        &mesa_partial.join("data").join("roche_data"),
        0.31,
    );
    fs::remove_file(
        mesa_partial
            .join("data")
            .join("roche_data")
            .join("psi_data.txt"),
    )
    .expect("remove psi_data.txt");

    write_minimal_roche_tables(
        &mesa_valid.join("data").join("roche_data"),
        0.42,
    );
    write_minimal_roche_tables(
        &xdg_valid
            .join("spyres")
            .join("mesa_test_inputs")
            .join("data")
            .join("roche_data"),
        0.61,
    );
    write_minimal_roche_tables(
        &home_valid
            .join(".cache")
            .join("spyres")
            .join("mesa_test_inputs")
            .join("data")
            .join("roche_data"),
        0.77,
    );

    // 1. MESA_DIR set without data/roche_data must NOT fall back to XDG or HOME.
    let missing_mesa_roche = mesa_empty.join("data").join("roche_data");
    spawn_env_probe(
        "expect_dir_error",
        Some(&mesa_empty),
        Some(&xdg_valid),
        Some(&home_valid),
        &missing_mesa_roche.display().to_string(),
    );

    // 2. XDG_CACHE_HOME set without mesa_test_inputs/data/roche_data must NOT fall back to HOME.
    let missing_xdg_roche = xdg_empty
        .join("spyres")
        .join("mesa_test_inputs")
        .join("data")
        .join("roche_data");
    spawn_env_probe(
        "expect_dir_error",
        None,
        Some(&xdg_empty),
        Some(&home_valid),
        &missing_xdg_roche.display().to_string(),
    );

    // 3. Partial MESA_DIR/data/roche_data must fail naming the missing file without fallback.
    let missing_psi = mesa_partial
        .join("data")
        .join("roche_data")
        .join("psi_data.txt");
    spawn_env_probe(
        "expect_global_error",
        Some(&mesa_partial),
        Some(&xdg_valid),
        Some(&home_valid),
        &missing_psi.display().to_string(),
    );

    // 4. Valid MESA_DIR takes precedence over XDG_CACHE_HOME and HOME.
    spawn_env_probe(
        "expect_fp_val",
        Some(&mesa_valid),
        Some(&xdg_valid),
        Some(&home_valid),
        "0.42",
    );

    // 5. Valid XDG_CACHE_HOME takes precedence over HOME when MESA_DIR is unset.
    spawn_env_probe(
        "expect_fp_val",
        None,
        Some(&xdg_valid),
        Some(&home_valid),
        "0.61",
    );

    // 6. Valid HOME fallback resolves when MESA_DIR and XDG_CACHE_HOME are unset.
    spawn_env_probe("expect_fp_val", None, None, Some(&home_valid), "0.77");
}

#[test]
fn test_roche_synchronicity_assign_stars_psi_and_radii_match_788() {
    use crate::physics::orbit::eval_rlobe;
    use crate::physics::roche_deformation::{
        assign_stars, eval_synchronicity_switch, roche_psi, synchronicity,
        BinaryTidalDeformationHook, RocheDeformationTables,
    };
    use crate::{BinaryInlistControls, BinarySystem};
    use spyres_const::{MSUN, PI, RSUN, SECDAY, SECYER, STANDARD_CGRAV};
    use spyres_star::{
        load_zams_model, StarControls, StarError, StarJobControls,
    };

    // `-0.0` `omega_in` follows `omega_in < 0` = false -> `f_sync = -0.0`,
    // `f_min_mesa(-0.0, -inf) = -inf` -> sigmoid gives `0.0`.
    let p_sec = 5.0 * SECDAY;
    assert_eq!(
        eval_synchronicity_switch(-0.0, p_sec, 0.8, 10.0, 0.01).to_bits(),
        0.0_f64.to_bits()
    );
    // `ieee_is_nan(omega_in)` maps `omega = 0.0` (`binary_roche_deformation.f90:392`),
    // returning `0.0` for `lim = 0.01`, whereas `NaN` width propagates `NaN`.
    assert_eq!(
        eval_synchronicity_switch(f64::NAN, p_sec, 0.8, 10.0, 0.01).to_bits(),
        0.0_f64.to_bits()
    );
    let nan_w =
        eval_synchronicity_switch(2.0 * PI / p_sec, p_sec, 0.8, f64::NAN, 0.01);
    assert_eq!(nan_w.to_bits(), 0xFFF8_0000_0000_0000);

    // `f_sync_switch_lim = 0.0` disables both hard cutoffs (`no clamp(0, 1)`).
    let unclipped =
        eval_synchronicity_switch(2.0 * PI / p_sec, p_sec, 0.8, 10.0, 0.0);
    let want_unclipped = 1.0 / (1.0 + spyres_math::exp(-10.0 * (1.0 - 0.8)));
    assert_eq!(unclipped.to_bits(), want_unclipped.to_bits());

    // `roche_fp_ft_with_radii` sets `(r_polar, r_equatorial) = (r, r)` (`Refs #788`).
    if let Ok(tables) = RocheDeformationTables::global() {
        let r_cm = 1.75 * RSUN;
        let (fp, _dfp, ft, _dft, r_p, r_eq) =
            tables.roche_fp_ft_with_radii(0.0, 0.5, r_cm);
        assert!(fp.is_finite() && ft.is_finite());
        assert_eq!(r_p.to_bits(), r_cm.to_bits());
        assert_eq!(r_eq.to_bits(), r_cm.to_bits());
    }

    let mut donor = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS");
    spyres_star::io::report::set_phot_info(&mut donor);
    let bctrl = BinaryInlistControls {
        m1_msun: 1.0,
        m2_msun: 0.8,
        initial_period_in_days: 5.0,
        terminate_if_initial_overflow: false,
        f_sync_switch_from_rot_defor: 0.8,
        f_sync_switch_width: 10.0,
        f_sync_switch_lim: 0.01,
        ..BinaryInlistControls::default()
    };
    let mut sys =
        BinarySystem::from_controls_point_mass(donor, bctrl).expect("PM bin");
    assert_eq!(assign_stars(&sys, 1).expect("star 1 active"), (1, 2));
    assert!(matches!(
        assign_stars(&sys, 2),
        Err(StarError::InvalidInput(_))
    ));
    assert!(matches!(
        roche_psi(&sys, 1, RSUN),
        Err(StarError::InvalidInput(_))
    ));

    // Period `<= 0` falls back to `initial_period_in_days * secyer` (exact bit match).
    sys.period = 0.0;
    let p_init_sec = sys.controls.initial_period_in_days * SECDAY;
    let omega = 0.8 * (2.0 * PI / p_init_sec);
    let got_fallback =
        synchronicity(&sys, 1, 1, omega, None).expect("fallback period");
    let want_fallback =
        eval_synchronicity_switch(omega, p_init_sec, 0.8, 10.0, 0.01);
    assert_eq!(got_fallback.to_bits(), want_fallback.to_bits());

    // `k == 1` rejects `NaN` `f_switch`; `k == 2` returns `Ok(NaN)`.
    sys.controls.f_sync_switch_width = f64::NAN;
    assert!(matches!(
        synchronicity(&sys, 1, 1, omega, None),
        Err(StarError::InvalidInput(_))
    ));
    let k2_nan = synchronicity(&sys, 1, 2, omega, None).expect("k=2 Ok(NaN)");
    assert_eq!(k2_nan.to_bits(), 0xFFF8_0000_0000_0000);

    // `use_other_tidal_deformation_switch_function` calls custom hook or errors on null.
    sys.controls.use_other_tidal_deformation_switch_function = true;
    assert!(matches!(
        synchronicity(&sys, 1, 1, omega, None),
        Err(StarError::InvalidInput(_))
    ));
    let mut custom = |_id: usize, _k: usize, _w: f64| Ok(0.42_f64);
    assert_eq!(
        synchronicity(&sys, 1, 1, omega, Some(&mut custom))
            .expect("custom switch")
            .to_bits(),
        0.42_f64.to_bits()
    );

    // `new_handle_with_fallbacks` honors unset-value fallbacks and drops `1e20`/`1e5` clamps.
    if RocheDeformationTables::global().is_ok() {
        let h = BinaryTidalDeformationHook::new_handle_with_fallbacks(
            0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 3.0, 0.8, 10.0, 0.01,
        )
        .expect("handle with fallbacks");
        let m1 = 2.0 * MSUN;
        let m2 = 1.0 * MSUN;
        let p_init = 3.0 * 86400.0;
        let a_exp = spyres_math::pow(
            STANDARD_CGRAV * (m1 + m2) * spyres_math::pow(p_init, 2.0)
                / (4.0 * (PI * PI)),
            spyres_const::ONE_THIRD,
        );
        let rl_exp = eval_rlobe(m1, m2, a_exp);
        let small_r = 100.0_f64;
        let def = h.0.eval_shell(1, small_r, 1.0e-3);
        let tables = RocheDeformationTables::global().unwrap();
        let (fp_want, _, ft_want, _) =
            tables.roche_fp_ft(spyres_math::log10(m2 / m1), small_r / rl_exp);
        assert_eq!(def.fp.to_bits(), fp_want.to_bits());
        assert_eq!(def.ft.to_bits(), ft_want.to_bits());
        let _ = SECYER;
    }
}

#[test]
fn resolve_roche_data_dir_with_prefers_explicit_dir_and_handles_missing() {
    let tmp = TempDirGuard::new("explicit_dir");
    let explicit_dir = tmp.root.join("explicit_roche");
    write_minimal_roche_tables(&explicit_dir, 0.55);
    let got = resolve_roche_data_dir_with(Some(&explicit_dir), None)
        .expect("explicit dir resolves");
    assert_eq!(got, explicit_dir);
    let h = BinaryTidalDeformationHook::new_handle_with_fallbacks_and_dir(
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        2.0,
        1.0,
        3.0,
        0.8,
        10.0,
        0.01,
        Some(&explicit_dir),
    )
    .expect("explicit handle loads");
    let def = h.0.eval_shell(1, 100.0, 1.0e-3);
    assert!(def.fp.is_finite() && def.ft.is_finite());

    let missing = tmp.root.join("missing_roche");
    assert!(resolve_roche_data_dir_with(Some(&missing), None).is_err());
}
