// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `search/sample_io.rs`.

#[test]
fn write_and_read_search_results_table_preserves_step_type_and_ratios() {
    use crate::eval::sample::AsteroSampleResult;
    use crate::inlist::controls::{
        AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
    };
    use crate::search::sample_io::{
        read_samples_from_file, write_search_results_table,
    };
    use spyres_num::SimplexOp;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SEQ: AtomicUsize = AtomicUsize::new(1);
    let dir = std::env::temp_dir().join(format!(
        "spyres_astero_860_tbl_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("simplex_results.data");

    let mut ctrl = AsteroSearchControls {
        search_type: String::from("simplex"),
        delta_nu: 157.0,
        nl: [6, 7, 6, 0],
        ..AsteroSearchControls::default()
    };
    ctrl.param_names[0] = String::from("initial_mass");
    ctrl.indexed_params[0].vary = true;
    ctrl.weights.chi2_seismo_fraction = 0.667;
    ctrl.weights.chi2_seismo_r_02_fraction = 0.5;
    ctrl.freq_target[0] = vec![
        3223.0092, 3373.5686, 3524.4001, 3675.2321, 3826.1363, 3977.6098,
    ];
    ctrl.freq_sigma[0] = vec![0.2; 6];
    ctrl.freq_target[1] = vec![
        3142.8886, 3293.3513, 3444.3341, 3595.1199, 3746.1932, 3897.3967,
        4049.0662,
    ];
    ctrl.freq_sigma[1] = vec![0.2; 7];
    ctrl.freq_target[2] = vec![3210.0, 3360.0, 3510.0, 3660.0, 3810.0, 3960.0];
    ctrl.freq_sigma[2] = vec![0.2; 6];

    // Sample 1 intentionally leaves per-sample ratio metadata empty/zero
    // (as when a track fails before ratio evaluation) to verify the results
    // table uses global observed `ratios_n`, `ratios_l0_first`,
    // `ratios_l1_first`, `r01_obs_*`, and `r02_obs_*` (`astero_def.f90:1192-1236`).
    let s1 = AsteroSampleResult {
        sample_number: 1,
        params: AsteroParamSet {
            initial_mass: 1.0,
            initial_y: 0.27,
            initial_feh: 0.0,
            alpha: 1.8,
            f_ov: 0.0,
            my_param1: 0.0,
            my_param2: 0.0,
            my_param3: 0.0,
        },
        model_number: 100,
        age_yr: 1.0e8,
        teff: 5700.0,
        logg: 4.4,
        log_l: 0.0,
        log_r: 0.0,
        constraint_values: [0.0; MAX_CONSTRAINTS],
        delta_nu_uhz: 150.0,
        nu_max_uhz: 3500.0,
        a_div_r: -1.0,
        correction_r: -1.0,
        chi2: 2.0,
        chi2_seismo: 2.0,
        chi2_spectro: 0.0,
        chi2_radial: 2.0,
        chi2_r010: 0.0,
        chi2_r02: 0.0,
        model_freqs: [
            vec![3223.1; 6],
            vec![3142.9; 7],
            vec![3210.1; 6],
            vec![],
        ],
        model_freqs_corr: [
            vec![3223.1; 6],
            vec![3142.9; 7],
            vec![3210.1; 6],
            vec![],
        ],
        model_inertias: [
            vec![1.0e-8; 6],
            vec![1.0e-8; 7],
            vec![1.0e-8; 6],
            vec![],
        ],
        model_orders: [vec![20; 6], vec![19; 7], vec![19; 6], vec![]],
        surf_coef1: 0.0,
        surf_coef2: 0.0,
        ratios_n: 0,
        ratios_l0_first: 0,
        ratios_l1_first: 0,
        obs_r01: Vec::new(),
        obs_r01_sigmas: Vec::new(),
        model_r01: Vec::new(),
        obs_r10: Vec::new(),
        obs_r10_sigmas: Vec::new(),
        model_r10: Vec::new(),
        obs_r02: Vec::new(),
        obs_r02_sigmas: Vec::new(),
        model_r02: Vec::new(),
        model_freqs_alt_up: Default::default(),
        model_freqs_corr_alt_up: Default::default(),
        model_inertias_alt_up: Default::default(),
        model_orders_alt_up: Default::default(),
        model_freqs_alt_down: Default::default(),
        model_freqs_corr_alt_down: Default::default(),
        model_inertias_alt_down: Default::default(),
        model_orders_alt_down: Default::default(),
        op_code: Some(SimplexOp::Initial),
        freq_corr_applied: false,
    };
    let mut s2 = s1.clone();
    s2.sample_number = 2;
    s2.chi2 = 1.0;
    s2.ratios_n = 4;
    s2.ratios_l0_first = 0;
    s2.ratios_l1_first = 1;
    s2.model_r01 = vec![f64::NAN; 4];
    s2.model_r10 = vec![f64::NAN; 4];
    s2.model_r02 = vec![0.092; 6];
    s2.op_code = Some(SimplexOp::Reflect);

    write_search_results_table(&path, &ctrl, &[s1.clone(), s2.clone()], None)
        .expect("write table");
    let txt = std::fs::read_to_string(&path).expect("read table");
    assert!(txt.contains("reflect"));
    assert!(txt.contains("initial"));
    let hdr_line = txt.lines().nth(5).expect("header row");
    let row1: Vec<&str> = txt
        .lines()
        .nth(6)
        .expect("row 1 (s2)")
        .split_whitespace()
        .collect();
    let row2: Vec<&str> = txt
        .lines()
        .nth(7)
        .expect("row 2 (failed s1)")
        .split_whitespace()
        .collect();
    let hdrs: Vec<&str> = hdr_line.split_whitespace().collect();
    let i_rn = hdrs.iter().position(|&h| h == "ratios_n").expect("rn");
    let i_l0 = hdrs
        .iter()
        .position(|&h| h == "ratios_l0_first")
        .expect("l0");
    let i_l1 = hdrs
        .iter()
        .position(|&h| h == "ratios_l1_first")
        .expect("l1");
    let i_r01_obs = hdrs
        .iter()
        .position(|&h| h == "r01_obs_1")
        .expect("r01_obs_1");
    let i_r01 = hdrs.iter().position(|&h| h == "r01_1").expect("r01_1");
    for row in [&row1, &row2] {
        assert_eq!(row[i_rn], "4");
        assert_eq!(row[i_l0], "1");
        assert_eq!(row[i_l1], "2");
        assert!(row[i_r01_obs].starts_with("3.15261904"));
    }
    assert_eq!(row1[i_r01], "NaN");
    // Failed sample `s1` (`model_r01` empty) prints `0.0`, matching
    // `zero_best_info` (`astero/private/astero_run_support.f90:243,517,
    // 1036-1038,1121-1123`) before `save_best_for_sample`.
    assert_eq!(row2[i_r01], "0.0000000000000000E+00");

    // Upstream #1389 (`astero/public/astero_def.f90:1596-1606`):
    // `read1_sample_from_file` omits `sample_chi2(i)`, so self-written tables
    // fail integer parsing at `model_number` (matching gfortran `iostat=5010`).
    assert!(read_samples_from_file(&path, &ctrl).is_err());

    // A `chi2`-omitted table matching upstream's read layout parses cleanly
    // with `chi2 == None` (`#1389`, `#169`).
    let no_chi2_path = dir.join("simplex_results_no_chi2.data");
    let stripped: String = txt
        .lines()
        .enumerate()
        .map(|(idx, line)| {
            if idx >= 6 && line.len() >= 52 {
                format!("{}{}\n", &line[..26], &line[52..])
            } else {
                format!("{line}\n")
            }
        })
        .collect();
    std::fs::write(&no_chi2_path, stripped).expect("write chi2-omitted table");
    let parsed =
        read_samples_from_file(&no_chi2_path, &ctrl).expect("chi2-omitted");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].chi2, None);
    assert_eq!(parsed[1].chi2, None);
    assert_eq!(parsed[0].ratios_n, 4);
    assert_eq!(parsed[0].ratios_l0_first, 0);
    assert_eq!(parsed[0].ratios_l1_first, 1);
    assert_eq!(parsed[1].ratios_n, 4);
    assert_eq!(parsed[0].op_code, Some(SimplexOp::Reflect));
    assert_eq!(parsed[1].op_code, Some(SimplexOp::Initial));

    // Partial non-empty `model_r01` length < `obs_ratios_n` errors explicitly.
    let mut bad = s2.clone();
    bad.model_r01 = vec![0.03; 2];
    assert!(write_search_results_table(&path, &ctrl, &[bad], None).is_err());

    // `nl(1) == 0` with `chi2_seismo_r_02_fraction > 0` matches `init_obs_data`
    // (`astero_support.f90:605-622`), emitting `ratios_n = 0` and `NaN` r02_obs.
    let mut ctrl_nol1 = ctrl.clone();
    ctrl_nol1.nl[1] = 0;
    ctrl_nol1.freq_target[1].clear();
    ctrl_nol1.freq_sigma[1].clear();
    let nol1_path = dir.join("nol1_results.data");
    write_search_results_table(
        &nol1_path,
        &ctrl_nol1,
        std::slice::from_ref(&s1),
        None,
    )
    .expect("nl1 == 0 table");
    let nol1_txt = std::fs::read_to_string(&nol1_path).expect("read nol1");
    assert!(nol1_txt.contains("NaN"));

    let saved_path = dir.join("saved_results.data");
    crate::save_sample_results_to_file(
        &saved_path,
        &ctrl_nol1,
        std::slice::from_ref(&s1),
        4,
    )
    .expect("save_sample_results_to_file");
    let saved_txt = std::fs::read_to_string(&saved_path).expect("read saved");
    assert!(!nol1_txt.contains("   total"));
    assert!(saved_txt.contains("   total"));

    // Verify `show_all_sample_results(..., stdout_only = true)` omits seismo cols
    // (`if (iounit == 6) return`, `astero_def.f90:1209`), and invalid int errors.
    let stdout_tbl = crate::search::sample_io::show_all_sample_results(
        &ctrl_nol1,
        &[s1],
        Some(0),
        true,
    )
    .expect("stdout_only");
    assert!(!stdout_tbl.contains("   total"));
    let full_row = nol1_txt.lines().last().expect("full row");
    let stdout_row = stdout_tbl.lines().last().expect("stdout row");
    assert!(full_row.contains("initial"));
    assert!(!stdout_row.contains("initial"));
    assert!(
        stdout_row.split_whitespace().count()
            < full_row.split_whitespace().count()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
