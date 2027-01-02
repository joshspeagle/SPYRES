// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration and byte-identity tests for streaming `LOGS/history.data`
//! flushing and graceful `SIGTERM` termination (`lab/flush-history-and-sigterm`).

use spyres_next_lab::star_run::HistoryStream;
use spyres_next_star::run::{render_history, HistoryRow};

fn sample_row(model_number: u64, star_age: f64) -> HistoryRow {
    HistoryRow {
        model_number,
        star_age,
        log_dt: 0.0,
        dt: 1.0,
        num_zones: 10,
        star_mass: 1.0,
        log_l: 0.0,
        log_teff: 3.76,
        log_r: 0.0,
        log_lnuc: 0.0,
        log_lnuc_end_of_step: 0.0,
        log_lneu: -3.0,
        center_h1: 0.7,
        center_he4: 0.28,
        center_ye: 0.85,
        he_core_mass: 0.0,
        log_center_t: 7.1,
        log_center_rho: 2.0,
        mass_conv_core: 0.0,
        mass_conv_core_end: None,
        mass_conv_env: 0.02,
        mass_conv_env_end: None,
        conv_mx: None,
        surf_avg_omega_div_omega_crit: None,
        m_below_vesc: None,
        num_iters: 3,
        num_retries: 0,
        pp: 0.0,
        cno: -2.0,
        tri_alpha: -99.0,
        fe_core_mass: 0.0,
        fe_core_infall: 0.0,
        ..HistoryRow::default()
    }
}

#[test]
fn history_stream_matches_render_history_byte_for_byte() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_hist_stream_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("history.data");

    let header = vec![
        ("version_number".to_owned(), "26.4.1".to_owned()),
        ("initial_mass".to_owned(), "1.0".to_owned()),
        ("initial_z".to_owned(), "0.02".to_owned()),
    ];
    let rows = vec![
        sample_row(0, 0.0),
        sample_row(1, 1.0e-4),
        sample_row(2, 2.0e-4),
    ];

    let mut stream = HistoryStream::new(
        path.clone(),
        header.clone(),
        std::time::Duration::from_secs(10),
    );
    for r in &rows {
        stream.write_row(r).expect("write_row");
    }
    stream.finish().expect("flush ok");

    let streamed = std::fs::read(&path).expect("read streamed history");
    let _ = std::fs::remove_dir_all(&dir);

    let header_refs: Vec<(&str, String)> = header
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let expected = render_history(&header_refs, &rows).into_bytes();
    assert_eq!(streamed, expected);
}

#[test]
fn history_stream_aligns_columns_when_later_row_adds_optional_fields() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_hist_schema_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("history.data");

    let header = vec![("version_number".to_owned(), "26.4.1".to_owned())];
    let row0 = sample_row(0, 0.0);
    let mut row1 = sample_row(1, 1.0e-4);
    row1.conv_mx = Some([0.5, 0.1, 0.9, 0.7]);
    let mut row2 = sample_row(2, 2.0e-4);
    row2.mass_conv_core_end = Some(0.42);

    let mut stream = HistoryStream::new(
        path.clone(),
        header,
        std::time::Duration::from_secs(10),
    );
    stream.write_row(&row0).expect("row0");
    stream.write_row(&row1).expect("row1");
    stream.write_row(&row2).expect("row2");
    stream.finish().expect("flush ok");

    let text = std::fs::read_to_string(&path).expect("read history.data");
    let _ = std::fs::remove_dir_all(&dir);

    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 9);
    let idx_cols = lines[4].split_whitespace().count();
    let hdr_cols: Vec<&str> = lines[5].split_whitespace().collect();
    let r0_cols: Vec<&str> = lines[6].split_whitespace().collect();
    let r1_cols: Vec<&str> = lines[7].split_whitespace().collect();
    let r2_cols: Vec<&str> = lines[8].split_whitespace().collect();

    let base = spyres_next_star::run::COLUMNS.len();
    assert_eq!(idx_cols, base + 5);
    assert_eq!(hdr_cols.len(), base + 5);
    assert_eq!(r0_cols.len(), base + 5);
    assert_eq!(r1_cols.len(), base + 5);
    assert_eq!(r2_cols.len(), base + 5);
    assert_eq!(hdr_cols[base], "mass_conv_core_end");
    assert_eq!(hdr_cols[base + 1], "conv_mx1_top");
    assert_eq!(r0_cols[base], "NaN");
    assert_eq!(r0_cols[base + 1], "NaN");
    assert_eq!(r1_cols[base], "NaN");
    assert_eq!(r2_cols[base], format!("{:.16E}", 0.42_f64));
    assert_eq!(r2_cols[base + 1], "NaN");
}

#[cfg(unix)]
#[test]
fn star_run_flushes_history_and_stops_cleanly_on_sigterm() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let zams = mesa.join("data/star_data/zams_models/zams_z2m2_y28.data");
    assert!(zams.is_file(), "missing {}", zams.display());
    let dir = std::env::temp_dir()
        .join(format!("spyres_sigterm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("mkdir out");
    std::fs::create_dir_all(dir.join("src")).expect("mkdir src");
    std::fs::copy(
        mesa.join("star/test_suite/1.3M_ms_high_Z/src/run_star_extras.f90"),
        dir.join("src/run_star_extras.f90"),
    )
    .expect("copy template run_star_extras.f90");
    let inlist = dir.join("inlist_sigterm");
    std::fs::write(
        &inlist,
        "&star_job\n\
           create_pre_main_sequence_model = .false.\n\
           load_saved_model = .false.\n\
           set_initial_dt = .true.\n\
           years_for_initial_dt = 1d-4\n\
         /\n\
         &kap\n\
           Zbase = 0.02d0\n\
         /\n\
         &controls\n\
           initial_mass = 1.0\n\
           initial_z = 0.02d0\n\
           initial_y = 0.28d0\n\
         /\n",
    )
    .expect("write inlist");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let mut child = cmd
        .env("STAR_INLISTS", &inlist)
        .env("MESA_DIR", &mesa)
        .args(["-", out.to_str().expect("utf8 out"), "control", "5000"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn star_run");

    let hist_path = out.join("LOGS/history.data");
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut saw_step_row = false;
    while Instant::now() < deadline {
        if let Ok(txt) = std::fs::read_to_string(&hist_path) {
            if txt.lines().count() >= 8 {
                saw_step_row = true;
                break;
            }
        }
        if child.try_wait().expect("try_wait").is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(
        saw_step_row,
        "LOGS/history.data never flushed >= 1 stepped row before deadline"
    );

    let kill_status = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .expect("send SIGTERM");
    assert!(kill_status.success(), "kill -TERM failed: {kill_status}");

    let output = child.wait_with_output().expect("wait for star_run");
    let hist = std::fs::read_to_string(&hist_path).expect("read history.data");
    let run_txt =
        std::fs::read_to_string(out.join("run.txt")).expect("read run.txt");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        !output.status.success(),
        "SIGTERM-stopped star_run must exit non-zero: {stderr}"
    );
    assert!(
        hist.lines().count() >= 8,
        "expected 6-line header + row 0 + >= 1 step row, got:\n{hist}"
    );
    assert!(
        run_txt.contains("stopped from outside at model "),
        "missing external-stop line in run.txt:\n{run_txt}"
    );
    assert!(
        run_txt.contains("after_evolve: not judged: stopped from outside"),
        "expected external stop to skip after_evolve verdict:\n{run_txt}"
    );
}

#[test]
fn history_stream_rewrites_late_optional_and_hook_columns_with_nan() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_hist_late_cols_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = dir.join("history.data");
    let mut stream = HistoryStream::new(
        path.clone(),
        vec![("version_number".to_owned(), "26.04.1".to_owned())],
        std::time::Duration::from_secs(10),
    );
    stream.set_extra_columns(vec!["col_static".to_owned()]);
    let r0 = sample_row(0, 0.0);
    stream
        .write_row_with_extras(&r0, &[1.5], &[])
        .expect("row 0");
    let mut r1 = sample_row(1, 10.0);
    r1.star_age_sec = Some(3.15576e8);
    r1.grav_dark = Some([1.0, 2.0, 3.0, 4.0]);
    stream
        .write_row_with_extras(
            &r1,
            &[2.5],
            &[("ign_mass", 0.8), ("log(ign_den)", 7.0)],
        )
        .expect("row 1");
    stream.finish().expect("finish");
    let text = std::fs::read_to_string(&path).expect("read");
    let _ = std::fs::remove_dir_all(&dir);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 8);
    let names: Vec<&str> = lines[5].split_whitespace().collect();
    assert!(names.contains(&"star_age_sec"));
    assert!(names.contains(&"grav_dark_L_equatorial"));
    assert!(names.contains(&"col_static"));
    assert!(names.contains(&"ign_mass"));
    assert!(names.contains(&"log(ign_den)"));
    let row0: Vec<&str> = lines[6].split_whitespace().collect();
    let row1: Vec<&str> = lines[7].split_whitespace().collect();
    assert_eq!(row0.len(), names.len());
    assert_eq!(row1.len(), names.len());
    let idx = |n: &str| names.iter().position(|&c| c == n).expect(n);
    assert_eq!(row0[idx("star_age_sec")], "NaN");
    assert_eq!(row0[idx("grav_dark_L_polar")], "NaN");
    assert_eq!(row0[idx("ign_mass")], "NaN");
    assert_eq!(row0[idx("log(ign_den)")], "NaN");
    assert_eq!(
        stream.all_extra_column_names(),
        vec!["col_static", "ign_mass", "log(ign_den)"]
    );
}
