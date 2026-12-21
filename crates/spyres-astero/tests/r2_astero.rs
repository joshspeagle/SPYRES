// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA 26.4.1 zero-`$MESA_DIR` 0-ULP `.to_bits()` integration oracle tests for
//! `spyres-astero` (`#1571`).
//!
//! Consumes 100% of rows in
//! `benchmarks/fortran_mesa/astero_r2_oracles/mesa_26_4_1_astero_r2_oracles.tsv`.

#![forbid(unsafe_code)]
#![allow(
    clippy::float_cmp,
    clippy::field_reassign_with_default,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_adipls::controls::set_adipls_controls;
use spyres_adipls::model::{fgong_amdl, store_amdl, AmdlAa, StoreAmdlOutput};
use spyres_adipls::parser::parse_adipls_pruned_file;
use spyres_adipls::{AdiplsControlState, Csummm, ObsSt};
use spyres_autodiff::DualOrder1;
use spyres_const::{PI, RSUN, STANDARD_CGRAV};
use spyres_math::{log, numerics_mode, pow2, pow3, powm1, NumericsMode};
use spyres_star::controls::error_layout::{
    AtmOption, AtmTTauOpacity, AtmTTauRelation,
};
use spyres_star::inlist::runner::{DefaultStarExtras, StarExtras};
use spyres_star::io::report::set_phot_info;
use spyres_star::state::model::StarModel;
use spyres_star::{
    load_zams_model, set_hydro_vars, InlistLoadOptions, StarControls,
    StarError, StarJobControls,
};

use spyres_astero::eval::check_controls::check_search_controls;
use spyres_astero::eval::mode_scan::{
    apply_surface_corr, eval_alt_surface_corr, match_osc_results_with_alt,
    AltDirection,
};
use spyres_astero::eval::ratios_chi2::{
    eval_astero_chi2, eval_frequency_ratios_r01_r10, eval_frequency_ratios_r02,
    eval_frequency_ratios_r02_with_dnu, eval_frequency_ratios_with_trimming,
    eval_r02_model_with_indices, eval_r02_obs_with_indices, get_max_sequence,
    interpolate_ratio_r010, interpolate_ratio_r02, FrequencyRatiosR010,
};
use spyres_astero::eval::sample::{
    eval_spectro_and_delta_nu_chi2, AsteroSampleResult,
};
use spyres_astero::eval::surface_corr::{
    astero_get_kjeldsen_radial_freq_corr, astero_interpolate_l0_inertia,
    eval_combined_corr, eval_cubic_corr, eval_kjeldsen_corr,
    eval_kjeldsen_corr_with_solar_and_all_obs, eval_power_law_corr,
    eval_power_law_corr_radial_only, eval_sonoi_corr,
    eval_sonoi_corr_radial_only, get_kjeldsen_nonradial_freq_corr,
    get_kjeldsen_radial_freq_corr, init_obs_data, interpolate_l0_inertia,
    power_law, power_law_dual, sonoi, sonoi_dual,
};
use spyres_astero::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use spyres_astero::inlist::parser::{
    parse_astero_search_controls_from_file,
    parse_astero_search_controls_with_options,
};
use spyres_astero::pulse::adipls_support::{
    adipls_get_one_el_info, spcout_adi, AsteroAdipls,
};
use spyres_astero::pulse::adipls_support_unwired::{
    check_arg_data, dump, is_bad, read_and_store, read_fgong_file,
    show_adipls_results,
};
use spyres_astero::pulse::gyre_support::store_new_oscillation_results;
use spyres_astero::search::best_report::{
    format_show_best_report, format_show_best_report_with_ratios,
    show_best_el_info, show_best_r010_ratios_info, show_best_r02_ratios_info,
    write_best_sample_file,
};
use spyres_astero::search::driver::zero_best_info;
use spyres_astero::search::extras_support_unwired::{
    astero_data_for_extra_profile_columns,
    astero_how_many_extra_profile_columns, set_current_from_best,
};
use spyres_astero::search::powell_grid::map_bobyqa_param;
use spyres_astero::search::run_support_unwired::{
    simplex_inverse, simplex_param,
};
use spyres_astero::search::sample_io::{
    read_samples_from_file, save_sample_results_to_file,
    set_sample_index_by_chi2, show1_sample_results, show_all_sample_results,
    show_sample_header,
};
use spyres_astero::search::track_extras::AsteroTrackExtras;
use spyres_astero::search::track_extras::SampleAverages;

const TSV_REL_PATH: &str =
    "benchmarks/fortran_mesa/astero_r2_oracles/mesa_26_4_1_astero_r2_oracles.tsv";
const AMDL_210_REL_PATH: &str =
    "benchmarks/fortran_mesa/adipls_oracles/data/tap_inputs/fast_scan_grid__call_000210.amdl.tsv";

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

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(1);

struct TempScratch {
    path: PathBuf,
}

impl TempScratch {
    fn new(tag: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "spyres_r2_astero_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp scratch");
        Self { path }
    }

    fn write(&self, rel: &str, body: &str) -> PathBuf {
        let p = self.path.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(&p, body).expect("write scratch file");
        p
    }
}

impl Drop for TempScratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Clone)]
struct OracleRow {
    case_id: String,
    role: String,
    field: String,
    part: String,
    bits: u64,
    decimal: String,
}

struct OracleLedger {
    rows: Vec<OracleRow>,
    index: BTreeMap<(String, String, String, String), usize>,
}

impl OracleLedger {
    fn load() -> Self {
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let tsv_path = repo.join(TSV_REL_PATH);
        let text = fs::read_to_string(&tsv_path).unwrap_or_else(|e| {
            panic!("failed to read {}: {e}", tsv_path.display())
        });
        let mut rows = Vec::new();
        let mut index = BTreeMap::new();
        for (line_no, raw) in text.lines().enumerate() {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with("case_id\t") {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(
                cols.len(),
                6,
                "malformed TSV line {} ({}): {line}",
                line_no + 1,
                tsv_path.display()
            );
            let bits = u64::from_str_radix(cols[4], 16).unwrap_or_else(|e| {
                panic!("bad hex on line {}: {}: {e}", line_no + 1, cols[4])
            });
            let key = (
                cols[0].to_owned(),
                cols[1].to_owned(),
                cols[2].to_owned(),
                cols[3].to_owned(),
            );
            let idx = rows.len();
            assert!(
                index.insert(key.clone(), idx).is_none(),
                "duplicate TSV key {key:?}"
            );
            rows.push(OracleRow {
                case_id: key.0,
                role: key.1,
                field: key.2,
                part: key.3,
                bits,
                decimal: cols[5].to_owned(),
            });
        }
        Self { rows, index }
    }

    fn take_f64(
        &self,
        consumed: &mut BTreeSet<usize>,
        case_id: &str,
        role: &str,
        field: &str,
        part: &str,
    ) -> f64 {
        let key = (
            case_id.to_owned(),
            role.to_owned(),
            field.to_owned(),
            part.to_owned(),
        );
        let &idx = self
            .index
            .get(&key)
            .unwrap_or_else(|| panic!("missing oracle f64 key {key:?}"));
        consumed.insert(idx);
        f64::from_bits(self.rows[idx].bits)
    }

    fn take_i32(
        &self,
        consumed: &mut BTreeSet<usize>,
        case_id: &str,
        role: &str,
        field: &str,
        part: &str,
    ) -> i32 {
        let key = (
            case_id.to_owned(),
            role.to_owned(),
            field.to_owned(),
            part.to_owned(),
        );
        let &idx = self
            .index
            .get(&key)
            .unwrap_or_else(|| panic!("missing oracle i32 key {key:?}"));
        consumed.insert(idx);
        self.rows[idx]
            .decimal
            .trim()
            .parse::<i32>()
            .unwrap_or_else(|e| panic!("bad i32 for {key:?}: {e}"))
    }

    fn assert_f64_bits(
        &self,
        consumed: &mut BTreeSet<usize>,
        case_id: &str,
        role: &str,
        field: &str,
        part: &str,
        actual: f64,
    ) {
        let expected = self.take_f64(consumed, case_id, role, field, part);
        let eb = expected.to_bits();
        let ab = actual.to_bits();
        assert_eq!(
            ab, eb,
            "0-ULP bit mismatch at ({case_id}, {role}, {field}, {part}): actual={actual:?} (0x{ab:016X}) expected={expected:?} (0x{eb:016X})"
        );
    }

    fn assert_i32(
        &self,
        consumed: &mut BTreeSet<usize>,
        case_id: &str,
        role: &str,
        field: &str,
        part: &str,
        actual: i32,
    ) {
        let expected = self.take_i32(consumed, case_id, role, field, part);
        assert_eq!(
            actual, expected,
            "i32 mismatch at ({case_id}, {role}, {field}, {part}): actual={actual} expected={expected}"
        );
    }
}

fn check_controls_and_sequences(
    ledger: &OracleLedger,
    consumed: &mut BTreeSet<usize>,
) {
    assert_eq!(numerics_mode(), NumericsMode::Strict);

    // chk_ctrl_valid
    let mut ctrl = AsteroSearchControls::default();
    ctrl.nl[0] = 5;
    ctrl.freq_target[0] = vec![1800.0, 1935.0, 2070.0, 2205.0, 2340.0];
    let r_valid = check_search_controls(&ctrl);
    ledger.assert_i32(
        consumed,
        "chk_ctrl_valid",
        "output",
        "ierr",
        "0",
        -i32::from(r_valid.is_err()),
    );

    // chk_ctrl_equal
    ctrl.nl[0] = 3;
    ctrl.freq_target[0] = vec![1800.0, 1935.0, 1935.0];
    let r_equal = check_search_controls(&ctrl);
    ledger.assert_i32(
        consumed,
        "chk_ctrl_equal",
        "output",
        "ierr",
        "0",
        if r_equal.is_err() { -1 } else { 0 },
    );

    // chk_ctrl_desc
    ctrl.nl[0] = 3;
    ctrl.freq_target[0] = vec![1800.0, 2070.0, 1935.0];
    let r_desc = check_search_controls(&ctrl);
    ledger.assert_i32(
        consumed,
        "chk_ctrl_desc",
        "output",
        "ierr",
        "0",
        if r_desc.is_err() { -1 } else { 0 },
    );

    // chk_ctrl_empty
    ctrl.nl[0] = 0;
    ctrl.freq_target[0].clear();
    let r_empty = check_search_controls(&ctrl);
    ledger.assert_i32(
        consumed,
        "chk_ctrl_empty",
        "output",
        "ierr",
        "0",
        -i32::from(r_empty.is_err()),
    );

    // get_max_sequence cases
    let seq1: Vec<f64> = (1..=12)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "max_seq_fast",
                "input",
                "l0_obs",
                &format!("{i:02}"),
            )
        })
        .collect();
    let dnu1 =
        ledger.take_f64(consumed, "max_seq_fast", "input", "delta_nu", "0");
    let (i1, n1) = get_max_sequence(&seq1, dnu1);
    ledger.assert_i32(
        consumed,
        "max_seq_fast",
        "output",
        "max_seq_i",
        "0",
        i1 as i32,
    );
    ledger.assert_i32(
        consumed,
        "max_seq_fast",
        "output",
        "max_seq_n",
        "0",
        n1 as i32,
    );

    let seq2: Vec<f64> = (1..=7)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "max_seq_gap",
                "input",
                "l0_obs",
                &format!("{i}"),
            )
        })
        .collect();
    let dnu2 =
        ledger.take_f64(consumed, "max_seq_gap", "input", "delta_nu", "0");
    let (i2, n2) = get_max_sequence(&seq2, dnu2);
    ledger.assert_i32(
        consumed,
        "max_seq_gap",
        "output",
        "max_seq_i",
        "0",
        i2 as i32,
    );
    ledger.assert_i32(
        consumed,
        "max_seq_gap",
        "output",
        "max_seq_n",
        "0",
        n2 as i32,
    );

    let seq3: Vec<f64> = (1..=7)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "max_seq_tie",
                "input",
                "l0_obs",
                &format!("{i}"),
            )
        })
        .collect();
    let dnu3 =
        ledger.take_f64(consumed, "max_seq_tie", "input", "delta_nu", "0");
    let (i3, n3) = get_max_sequence(&seq3, dnu3);
    ledger.assert_i32(
        consumed,
        "max_seq_tie",
        "output",
        "max_seq_i",
        "0",
        i3 as i32,
    );
    ledger.assert_i32(
        consumed,
        "max_seq_tie",
        "output",
        "max_seq_n",
        "0",
        n3 as i32,
    );

    let (i4, n4) = get_max_sequence(&[1500.0], 100.0);
    ledger.assert_i32(
        consumed,
        "max_seq_single",
        "output",
        "max_seq_i",
        "0",
        i4 as i32,
    );
    ledger.assert_i32(
        consumed,
        "max_seq_single",
        "output",
        "max_seq_n",
        "0",
        n4 as i32,
    );
}

fn check_ratios_and_interpolation(
    ledger: &OracleLedger,
    consumed: &mut BTreeSet<usize>,
) {
    let f0: Vec<f64> = (1..=8)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_obs",
                "input",
                "f0",
                &format!("{i}"),
            )
        })
        .collect();
    let s0: Vec<f64> = (1..=8)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_obs",
                "input",
                "s0",
                &format!("{i}"),
            )
        })
        .collect();
    let f1: Vec<f64> = (1..=8)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_obs",
                "input",
                "f1",
                &format!("{i}"),
            )
        })
        .collect();
    let s1: Vec<f64> = (1..=8)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_obs",
                "input",
                "s1",
                &format!("{i}"),
            )
        })
        .collect();
    let f2: Vec<f64> = (1..=7)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_obs",
                "input",
                "f2",
                &format!("{i}"),
            )
        })
        .collect();
    let s2: Vec<f64> = (1..=7)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_obs",
                "input",
                "s2",
                &format!("{i}"),
            )
        })
        .collect();

    let obs_r010 = eval_frequency_ratios_with_trimming(
        &f0, &s0, &f1, &s1, 135.0, true, 0, 0, 0,
    )
    .expect("ratios_obs trimming");
    let (_, _, _, _) = eval_frequency_ratios_r01_r10(&f0, &s0, &f1, &s1);
    ledger.assert_i32(
        consumed,
        "ratios_obs",
        "output",
        "ratios_n",
        "0",
        obs_r010.n as i32,
    );
    ledger.assert_i32(
        consumed,
        "ratios_obs",
        "output",
        "ratios_l0_first",
        "0",
        (obs_r010.l0_first + 1) as i32,
    );
    ledger.assert_i32(
        consumed,
        "ratios_obs",
        "output",
        "ratios_l1_first",
        "0",
        (obs_r010.l1_first + 1) as i32,
    );
    for i in 1..=obs_r010.n {
        let p = format!("{i}");
        ledger.assert_f64_bits(
            consumed,
            "ratios_obs",
            "output",
            "ratios_r01",
            &p,
            obs_r010.ratios_r01[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "ratios_obs",
            "output",
            "ratios_r10",
            &p,
            obs_r010.ratios_r10[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "ratios_obs",
            "output",
            "sigmas_r01",
            &p,
            obs_r010.sigmas_r01[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "ratios_obs",
            "output",
            "sigmas_r10",
            &p,
            obs_r010.sigmas_r10[i - 1],
        );
    }

    let r02_obs = eval_r02_obs_with_indices(
        &f0,
        &s0,
        &f1,
        &s1,
        &f2,
        &s2,
        obs_r010.n,
        obs_r010.l0_first,
        obs_r010.l1_first,
    );
    let _ = eval_frequency_ratios_r02_with_dnu(
        &f0,
        &s0,
        &f1,
        &s1,
        &f2,
        &s2,
        obs_r010.l0_first,
        obs_r010.l1_first,
        135.0,
    );
    let _ = eval_frequency_ratios_r02(&f0, &s0, &f1, &s1, &f2, &s2);
    for i in 1..=obs_r010.n {
        let p = format!("{i}");
        let i2_f = r02_obs.i2_for_r02[i - 1].map_or(0, |idx| (idx + 1) as i32);
        ledger.assert_i32(
            consumed,
            "ratios_obs",
            "output",
            "i2_for_r02",
            &p,
            i2_f,
        );
        ledger.assert_f64_bits(
            consumed,
            "ratios_obs",
            "output",
            "ratios_r02",
            &p,
            r02_obs.ratios_r02[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "ratios_obs",
            "output",
            "sigmas_r02",
            &p,
            r02_obs.sigmas_r02[i - 1],
        );
    }

    let mf0: Vec<f64> = (1..=8)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_model",
                "input",
                "mf0",
                &format!("{i}"),
            )
        })
        .collect();
    let mf1: Vec<f64> = (1..=8)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_model",
                "input",
                "mf1",
                &format!("{i}"),
            )
        })
        .collect();
    let mf2: Vec<f64> = (1..=7)
        .map(|i| {
            ledger.take_f64(
                consumed,
                "ratios_model",
                "input",
                "mf2",
                &format!("{i}"),
            )
        })
        .collect();
    let z0 = vec![0.0; 8];

    let mod_r010 = eval_frequency_ratios_with_trimming(
        &mf0,
        &z0,
        &mf1,
        &z0,
        135.0,
        false,
        obs_r010.n,
        obs_r010.l0_first,
        obs_r010.l1_first,
    )
    .expect("ratios_model trimming");
    ledger.assert_i32(
        consumed,
        "ratios_model",
        "output",
        "model_ratios_n",
        "0",
        mod_r010.n as i32,
    );
    ledger.assert_i32(
        consumed,
        "ratios_model",
        "output",
        "model_l0_first",
        "0",
        (mod_r010.l0_first + 1) as i32,
    );
    ledger.assert_i32(
        consumed,
        "ratios_model",
        "output",
        "model_l1_first",
        "0",
        (mod_r010.l1_first + 1) as i32,
    );
    for i in 1..=mod_r010.n {
        let p = format!("{i}");
        ledger.assert_f64_bits(
            consumed,
            "ratios_model",
            "output",
            "model_r01",
            &p,
            mod_r010.ratios_r01[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "ratios_model",
            "output",
            "model_r10",
            &p,
            mod_r010.ratios_r10[i - 1],
        );
    }
    let (mr02, _) = eval_r02_model_with_indices(
        &mf0,
        &mf1,
        &mf2,
        mod_r010.l0_first,
        mod_r010.l1_first,
        &r02_obs,
    )
    .expect("eval_r02_model_with_indices");
    for i in 1..=obs_r010.n {
        let p = format!("{i}");
        ledger.assert_f64_bits(
            consumed,
            "ratios_model",
            "output",
            "model_r02",
            &p,
            mr02[i - 1],
        );
    }

    // interpolate_ratio_r010 & interpolate_ratio_r02
    let mfreq = [2100.0, 2235.0, 2370.0, 2505.0, 2640.0, 2775.0];
    let mrat010 = [0.025, 0.028, 0.031, 0.034, 0.037, 0.040];
    ledger.assert_f64_bits(
        consumed,
        "interp_r010",
        "output",
        "below",
        "0",
        interpolate_ratio_r010(2000.0, &mfreq[..4], &mrat010[..4]),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r010",
        "output",
        "interior",
        "0",
        interpolate_ratio_r010(2302.5, &mfreq[..4], &mrat010[..4]),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r010",
        "output",
        "above",
        "0",
        interpolate_ratio_r010(2600.0, &mfreq[..4], &mrat010[..4]),
    );
    // first = 2 in Fortran corresponds to slicing at index 1 in 0-based Rust
    ledger.assert_f64_bits(
        consumed,
        "interp_r010",
        "output",
        "offset_first",
        "0",
        interpolate_ratio_r010(2235.0, &mfreq[1..4], &mrat010[1..4]),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r010",
        "output",
        "nan_q",
        "0",
        interpolate_ratio_r010(f64::NAN, &mfreq[..4], &mrat010[..4]),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r010",
        "output",
        "empty_n0",
        "0",
        interpolate_ratio_r010(2300.0, &[], &[]),
    );

    let sig02 = [0.01, 0.0, 0.02, 0.0, 0.03, 0.04];
    let mrat02 = [0.080, 0.999, 0.072, 0.888, 0.064, 0.056];
    ledger.assert_f64_bits(
        consumed,
        "interp_r02",
        "output",
        "below",
        "0",
        interpolate_ratio_r02(2050.0, &mfreq, &mrat02, &sig02, 6),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r02",
        "output",
        "across_zero_sigma",
        "0",
        interpolate_ratio_r02(2302.5, &mfreq, &mrat02, &sig02, 6),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r02",
        "output",
        "on_zero_sigma",
        "0",
        interpolate_ratio_r02(2505.0, &mfreq, &mrat02, &sig02, 6),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r02",
        "output",
        "above",
        "0",
        interpolate_ratio_r02(2900.0, &mfreq, &mrat02, &sig02, 6),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_r02",
        "output",
        "nan_q",
        "0",
        interpolate_ratio_r02(f64::NAN, &mfreq, &mrat02, &sig02, 6),
    );
}

fn check_obs_and_surface_corrections(
    ledger: &OracleLedger,
    consumed: &mut BTreeSet<usize>,
) {
    // init_obs_wls
    let mut ctrl = AsteroSearchControls::default();
    ctrl.correction_scheme = String::from("kjeldsen");
    ctrl.delta_nu = -1.0;
    ctrl.delta_nu_sigma = -1.0;
    ctrl.nu_max = 3090.0;
    ctrl.nu_max_sigma = 100.0;
    ctrl.nl = [6, 4, 4, 0];
    ctrl.l0_n_obs = vec![18.0, 19.0, 20.0, 21.0, 22.0, 23.0];
    ctrl.freq_target[0] = vec![2550.0, 2685.0, 2820.0, 2955.0, 3090.0, 3225.0];
    ctrl.freq_sigma[0] = vec![0.15, 0.14, 0.13, 0.12, 0.14, 0.18];
    ctrl.freq_target[1] = vec![2615.0, 2750.0, 2885.0, 3020.0];
    ctrl.freq_sigma[1] = vec![0.20, 0.19, 0.18, 0.21];
    ctrl.freq_target[2] = vec![2675.0, 2810.0, 2945.0, 3080.0];
    ctrl.freq_sigma[2] = vec![0.30, 0.25, 0.25, 0.30];
    let obs_wls = init_obs_data(&ctrl).expect("init_obs_wls");
    ledger.assert_i32(consumed, "init_obs_wls", "output", "ierr", "0", 0);
    ledger.assert_f64_bits(
        consumed,
        "init_obs_wls",
        "output",
        "delta_nu",
        "0",
        obs_wls.delta_nu,
    );
    ledger.assert_f64_bits(
        consumed,
        "init_obs_wls",
        "output",
        "delta_nu_sigma",
        "0",
        obs_wls.delta_nu_sigma,
    );
    ledger.assert_f64_bits(
        consumed,
        "init_obs_wls",
        "output",
        "avg_nu_obs",
        "0",
        obs_wls.avg_nu_obs,
    );
    ledger.assert_f64_bits(
        consumed,
        "init_obs_wls",
        "output",
        "avg_radial_n",
        "0",
        obs_wls.avg_radial_n,
    );

    // init_obs_kjeldsen (auto l0_n_obs + ratios)
    let mut ctrl2 = AsteroSearchControls::default();
    ctrl2.correction_scheme = String::from("kjeldsen");
    ctrl2.weights.chi2_seismo_r_010_fraction = 0.2;
    ctrl2.weights.chi2_seismo_r_02_fraction = 0.2;
    ctrl2.delta_nu = 135.0;
    ctrl2.nu_max = 3090.0;
    ctrl2.nl = [6, 4, 4, 0];
    ctrl2.l0_n_obs = vec![-1.0; 6];
    ctrl2.freq_target[0] = vec![2550.0, 2685.0, 2820.0, 2955.0, 3090.0, 3225.0];
    ctrl2.freq_sigma[0] = vec![0.15, 0.14, 0.13, 0.12, 0.14, 0.18];
    ctrl2.freq_target[1] = vec![2615.0, 2750.0, 2885.0, 3020.0];
    ctrl2.freq_sigma[1] = vec![0.20, 0.19, 0.18, 0.21];
    ctrl2.freq_target[2] = vec![2675.0, 2810.0, 2945.0, 3080.0];
    ctrl2.freq_sigma[2] = vec![0.30, 0.25, 0.25, 0.30];
    let obs_kj = init_obs_data(&ctrl2).expect("init_obs_kjeldsen");
    let r010_kj = obs_kj.ratios_r010.as_ref().expect("ratios_r010");
    let r02_kj = obs_kj.ratios_r02.as_ref().expect("ratios_r02");
    ledger.assert_i32(consumed, "init_obs_kjeldsen", "output", "ierr", "0", 0);
    ledger.assert_f64_bits(
        consumed,
        "init_obs_kjeldsen",
        "output",
        "avg_nu_obs",
        "0",
        obs_kj.avg_nu_obs,
    );
    ledger.assert_f64_bits(
        consumed,
        "init_obs_kjeldsen",
        "output",
        "avg_radial_n",
        "0",
        obs_kj.avg_radial_n,
    );
    ledger.assert_i32(
        consumed,
        "init_obs_kjeldsen",
        "output",
        "ratios_n",
        "0",
        r010_kj.n as i32,
    );
    ledger.assert_f64_bits(
        consumed,
        "init_obs_kjeldsen",
        "output",
        "ratios_r01_1",
        "0",
        r010_kj.ratios_r01[0],
    );
    ledger.assert_f64_bits(
        consumed,
        "init_obs_kjeldsen",
        "output",
        "ratios_r02_2",
        "0",
        r02_kj.ratios_r02[1],
    );
    for i in 1..=6 {
        ledger.assert_i32(
            consumed,
            "init_obs_kjeldsen",
            "output",
            "l0_n_obs",
            &format!("{i}"),
            obs_kj.l0_n_obs[i - 1] as i32,
        );
    }

    // interpolate_l0_inertia & astero_interpolate_l0_inertia
    let l0f_5 = [2000.0, 2200.0, 2400.0, 2600.0, 2800.0];
    let l0i_5 = [1.0e-6, 4.0e-7, 1.5e-7, 8.0e-8, 5.0e-8];
    ledger.assert_f64_bits(
        consumed,
        "interp_l0_in",
        "output",
        "below",
        "0",
        interpolate_l0_inertia(1800.0, &l0f_5, &l0i_5),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_l0_in",
        "output",
        "interior",
        "0",
        interpolate_l0_inertia(2300.0, &l0f_5, &l0i_5),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_l0_in",
        "output",
        "astero_lib_interior",
        "0",
        astero_interpolate_l0_inertia(2300.0, &l0f_5, &l0i_5),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_l0_in",
        "output",
        "above",
        "0",
        interpolate_l0_inertia(3000.0, &l0f_5, &l0i_5),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_l0_in",
        "output",
        "nan_q",
        "0",
        interpolate_l0_inertia(f64::NAN, &l0f_5, &l0i_5),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_l0_in",
        "output",
        "empty_nl0",
        "0",
        interpolate_l0_inertia(2300.0, &[], &[]),
    );
    ledger.assert_f64_bits(
        consumed,
        "interp_l0_in",
        "output",
        "n1_nan",
        "0",
        interpolate_l0_inertia(f64::NAN, &l0f_5[..1], &l0i_5[..1]),
    );

    // kjeldsen radial & nonradial
    let l0obs = [2000.0, 2200.0, -1.0, 2600.0, 2800.0, 3000.0];
    let l0f = [2002.0, 2203.0, 2404.0, 2605.0, 2807.0, 3009.0];
    let l0i = [1.2e-6, 5.0e-7, 2.0e-7, 1.0e-7, 6.0e-8, 4.0e-8];
    let mut l0fc = [-999.0; 6];
    get_kjeldsen_radial_freq_corr(
        -4.5, 4.9, 3090.0, 1.0, true, &l0obs, &l0f, &mut l0fc,
    );
    for i in 1..=6 {
        ledger.assert_f64_bits(
            consumed,
            "kjeldsen_rad",
            "output",
            "chk_true",
            &format!("{i}"),
            l0fc[i - 1],
        );
    }
    let mut l0fc2 = [-999.0; 6];
    astero_get_kjeldsen_radial_freq_corr(
        -4.5, 4.9, 3090.0, 1.0, false, &l0obs, &l0f, &mut l0fc2, &l0i,
    );
    for i in 1..=6 {
        ledger.assert_f64_bits(
            consumed,
            "kjeldsen_rad",
            "output",
            "astero_lib_chk_false",
            &format!("{i}"),
            l0fc2[i - 1],
        );
    }
    let mut l0fc3 = [-999.0; 6];
    get_kjeldsen_radial_freq_corr(
        -4.5, 0.0, 3090.0, 1.0, false, &l0obs, &l0f, &mut l0fc3,
    );
    ledger.assert_f64_bits(
        consumed,
        "kjeldsen_rad",
        "output",
        "bad_b_1",
        "1",
        l0fc3[0],
    );

    let l1obs = [2100.0, -1.0, 2500.0, 2700.0];
    let l1f = [2102.0, 2303.0, 2504.0, 2705.0];
    let l1i = [9.0e-7, 4.0e-7, 2.0e-7, 1.0e-7];
    let mut l1fc = [-999.0; 4];
    get_kjeldsen_nonradial_freq_corr(
        -4.5, 4.9, 3090.0, 0.95, true, &l1obs, &l1f, &mut l1fc, &l1i, &l0f,
        &l0i,
    );
    for i in 1..=4 {
        ledger.assert_f64_bits(
            consumed,
            "kjeldsen_nonrad",
            "output",
            "chk_true",
            &format!("{i}"),
            l1fc[i - 1],
        );
    }

    // power_law & sonoi duals
    let (pv, pd1, pd2) = power_law(2500.0, 3090.0, -4.2, 4.9);
    let pv_dual = power_law_dual(
        DualOrder1::<2>::independent(-4.2, 0),
        DualOrder1::<2>::independent(4.9, 1),
        2500.0,
        3090.0,
    );
    assert_eq!(
        (
            pv_dual.val.to_bits(),
            pv_dual.d1[0].to_bits(),
            pv_dual.d1[1].to_bits()
        ),
        (pv.to_bits(), pd1.to_bits(), pd2.to_bits())
    );
    ledger.assert_f64_bits(
        consumed,
        "power_law_fn",
        "output",
        "val",
        "pos",
        pv,
    );
    ledger.assert_f64_bits(
        consumed,
        "power_law_fn",
        "output",
        "d1val1",
        "pos",
        pd1,
    );
    ledger.assert_f64_bits(
        consumed,
        "power_law_fn",
        "output",
        "d1val2",
        "pos",
        pd2,
    );

    let (sv, sd1, sd2) = sonoi(2500.0, 3090.0, -4.2, 4.9);
    let sv_dual = sonoi_dual(
        DualOrder1::<2>::independent(-4.2, 0),
        DualOrder1::<2>::independent(4.9, 1),
        2500.0,
        3090.0,
    );
    assert_eq!(
        (
            sv_dual.val.to_bits(),
            sv_dual.d1[0].to_bits(),
            sv_dual.d1[1].to_bits()
        ),
        (sv.to_bits(), sd1.to_bits(), sd2.to_bits())
    );
    ledger.assert_f64_bits(consumed, "sonoi_fn", "output", "val", "pos", sv);
    ledger
        .assert_f64_bits(consumed, "sonoi_fn", "output", "d1val1", "pos", sd1);
    ledger
        .assert_f64_bits(consumed, "sonoi_fn", "output", "d1val2", "pos", sd2);

    let (svn, sd1n, sd2n) = sonoi(2500.0, 3090.0, -4.2, -2.5);
    ledger.assert_f64_bits(consumed, "sonoi_fn", "output", "val", "neg_b", svn);
    ledger.assert_f64_bits(
        consumed, "sonoi_fn", "output", "d1val1", "neg_b", sd1n,
    );
    ledger.assert_f64_bits(
        consumed, "sonoi_fn", "output", "d1val2", "neg_b", sd2n,
    );

    // surf_fixture across schemes
    let nls = [5_usize, 4, 3, 0];
    let mut obs_l = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut sig_l = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut mod_l = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut in_l = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for l in 0..=2 {
        for i in 1..=nls[l] {
            let p = format!("{l}_{i}");
            obs_l[l].push(ledger.take_f64(
                consumed,
                "surf_fixture",
                "input",
                "obs",
                &p,
            ));
            sig_l[l].push(ledger.take_f64(
                consumed,
                "surf_fixture",
                "input",
                "sig",
                &p,
            ));
            mod_l[l].push(ledger.take_f64(
                consumed,
                "surf_fixture",
                "input",
                "mod",
                &p,
            ));
            in_l[l].push(ledger.take_f64(
                consumed,
                "surf_fixture",
                "input",
                "in",
                &p,
            ));
        }
    }
    let all_obs: Vec<f64> =
        (0..=2).flat_map(|l| obs_l[l].iter().copied()).collect();
    let all_sig: Vec<f64> =
        (0..=2).flat_map(|l| sig_l[l].iter().copied()).collect();
    let all_mod: Vec<f64> =
        (0..=2).flat_map(|l| mod_l[l].iter().copied()).collect();
    let all_in: Vec<f64> =
        (0..=2).flat_map(|l| in_l[l].iter().copied()).collect();

    let mut idx_map = Vec::new();
    for (l, &n_l) in nls.iter().enumerate().take(3) {
        for i in 1..=n_l {
            idx_map.push(format!("{l}_{i}"));
        }
    }

    // cubic_all & cubic_rad_only
    let (cub_c, cub_a3) =
        eval_cubic_corr(&all_obs, &all_sig, &all_mod, &all_in, 1.0);
    ledger.assert_f64_bits(consumed, "cubic_all", "output", "a3", "0", cub_a3);
    for (k, p) in idx_map.iter().enumerate() {
        ledger.assert_f64_bits(
            consumed,
            "cubic_all",
            "output",
            "corr",
            p,
            cub_c[k],
        );
    }
    let (_, cub_r_a3) =
        eval_cubic_corr(&obs_l[0], &sig_l[0], &mod_l[0], &in_l[0], 1.0);
    ledger.assert_f64_bits(
        consumed,
        "cubic_rad_only",
        "output",
        "a3",
        "0",
        cub_r_a3,
    );
    for (k, p) in idx_map.iter().enumerate() {
        let corr_val = all_mod[k] + cub_r_a3 * pow3(all_mod[k]) / all_in[k];
        ledger.assert_f64_bits(
            consumed,
            "cubic_rad_only",
            "output",
            "corr",
            p,
            corr_val,
        );
    }

    // combined_all & combined_rad_only
    let (comb_c, comb_a3, comb_a1) =
        eval_combined_corr(&all_obs, &all_sig, &all_mod, &all_in, 1.0);
    ledger.assert_f64_bits(
        consumed,
        "combined_all",
        "output",
        "a3",
        "0",
        comb_a3,
    );
    ledger.assert_f64_bits(
        consumed,
        "combined_all",
        "output",
        "a1",
        "0",
        comb_a1,
    );
    for (k, p) in idx_map.iter().enumerate() {
        ledger.assert_f64_bits(
            consumed,
            "combined_all",
            "output",
            "corr",
            p,
            comb_c[k],
        );
    }
    let (_, comb_r_a3, comb_r_a1) =
        eval_combined_corr(&obs_l[0], &sig_l[0], &mod_l[0], &in_l[0], 1.0);
    ledger.assert_f64_bits(
        consumed,
        "combined_rad_only",
        "output",
        "a3",
        "0",
        comb_r_a3,
    );
    ledger.assert_f64_bits(
        consumed,
        "combined_rad_only",
        "output",
        "a1",
        "0",
        comb_r_a1,
    );
    for (k, p) in idx_map.iter().enumerate() {
        let f = all_mod[k];
        let corr_val =
            f + (comb_r_a1 * powm1(f) + comb_r_a3 * pow3(f)) / all_in[k];
        ledger.assert_f64_bits(
            consumed,
            "combined_rad_only",
            "output",
            "corr",
            p,
            corr_val,
        );
    }

    // power_law_all & rad_only
    let (pl_c, pl_a, pl_b) = eval_power_law_corr(
        &all_obs, &all_sig, &all_mod, &all_in, &mod_l[0], &in_l[0], 3090.0, 1.0,
    );
    ledger.assert_f64_bits(consumed, "power_law_all", "output", "a", "0", pl_a);
    ledger.assert_f64_bits(consumed, "power_law_all", "output", "b", "0", pl_b);
    for (k, p) in idx_map.iter().enumerate() {
        ledger.assert_f64_bits(
            consumed,
            "power_law_all",
            "output",
            "corr",
            p,
            pl_c[k],
        );
    }
    let (plr_c, plr_a, plr_b) = eval_power_law_corr_radial_only(
        &obs_l[0], &sig_l[0], &mod_l[0], &in_l[0], &mod_l[0], &in_l[0], 3090.0,
        1.0,
    )
    .expect("eval_power_law_corr_radial_only");
    ledger.assert_f64_bits(
        consumed,
        "power_law_rad_only",
        "output",
        "a",
        "0",
        plr_a,
    );
    ledger.assert_f64_bits(
        consumed,
        "power_law_rad_only",
        "output",
        "b",
        "0",
        plr_b,
    );
    for i in 1..=5 {
        ledger.assert_f64_bits(
            consumed,
            "power_law_rad_only",
            "output",
            "corr0",
            &format!("{i}"),
            plr_c[i - 1],
        );
    }

    // sonoi_all & rad_only
    let (sn_c, sn_a, sn_b) = eval_sonoi_corr(
        &all_obs, &all_sig, &all_mod, &all_in, &mod_l[0], &in_l[0], 3090.0, 1.0,
    );
    ledger.assert_f64_bits(consumed, "sonoi_all", "output", "a", "0", sn_a);
    ledger.assert_f64_bits(consumed, "sonoi_all", "output", "b", "0", sn_b);
    for (k, p) in idx_map.iter().enumerate() {
        ledger.assert_f64_bits(
            consumed,
            "sonoi_all",
            "output",
            "corr",
            p,
            sn_c[k],
        );
    }
    let (snr_c, snr_a, snr_b) = eval_sonoi_corr_radial_only(
        &obs_l[0], &sig_l[0], &mod_l[0], &in_l[0], &mod_l[0], &in_l[0], 3090.0,
        1.0,
    )
    .expect("eval_sonoi_corr_radial_only");
    ledger.assert_f64_bits(
        consumed,
        "sonoi_rad_only",
        "output",
        "a",
        "0",
        snr_a,
    );
    ledger.assert_f64_bits(
        consumed,
        "sonoi_rad_only",
        "output",
        "b",
        "0",
        snr_b,
    );
    for i in 1..=5 {
        ledger.assert_f64_bits(
            consumed,
            "sonoi_rad_only",
            "output",
            "corr0",
            &format!("{i}"),
            snr_c[i - 1],
        );
    }

    // Also invoke eval_kjeldsen_corr_with_solar_and_all_obs directly on kjeldsen params
    let kj_res1 = eval_kjeldsen_corr_with_solar_and_all_obs(
        &obs_l[0],
        &mod_l[0],
        &in_l[0],
        &[16.0, 17.0, 18.0, 19.0, 20.0],
        135.0,
        &all_obs,
        &all_mod,
        &all_in,
        3090.0,
        4.9,
        1.0,
        135.1,
        3090.0,
    );
    let kj_res2 = eval_kjeldsen_corr(
        &obs_l[0],
        &mod_l[0],
        &in_l[0],
        &[16.0, 17.0, 18.0, 19.0, 20.0],
        135.0,
        &all_mod,
        &all_in,
        3090.0,
        4.9,
        1.0,
    );
    let (_, _, kj_a1, kj_r1) =
        kj_res1.expect("eval_kjeldsen_corr_with_solar_and_all_obs");
    assert!(kj_a1.is_finite() && kj_r1.is_finite() && kj_res2.1.is_finite());

    // dispatch_{scheme} + *_rad via apply_surface_corr & eval_alt_surface_corr
    let schemes = [
        ("kjeldsen", false),
        ("none", false),
        ("cubic", false),
        ("combined", false),
        ("power_law", false),
        ("sonoi", false),
        ("cubic", true),
        ("combined", true),
        ("power_law", true),
        ("sonoi", true),
    ];
    for (scheme, rad_only) in schemes {
        let cid = if rad_only {
            format!("dispatch_{scheme}_rad")
        } else {
            format!("dispatch_{scheme}")
        };
        let mut sc = AsteroSearchControls::default();
        sc.correction_scheme = String::from(scheme);
        sc.correction_b = 4.9;
        sc.correction_factor = 1.0;
        sc.save_next_best_at_higher_frequency = true;
        sc.save_next_best_at_lower_frequency = true;
        if rad_only {
            sc.nl = [5, 0, 0, 0];
            sc.freq_target[0].clone_from(&obs_l[0]);
            sc.freq_sigma[0].clone_from(&sig_l[0]);
        } else {
            sc.nl = nls;
            sc.freq_target.clone_from(&obs_l);
            sc.freq_sigma.clone_from(&sig_l);
        }

        let cur_all_obs: Vec<f64> = if rad_only {
            obs_l[0].clone()
        } else {
            all_obs.clone()
        };
        let cur_all_sig: Vec<f64> = if rad_only {
            sig_l[0].clone()
        } else {
            all_sig.clone()
        };
        let cur_all_mod: Vec<f64> = if rad_only {
            mod_l[0].clone()
        } else {
            all_mod.clone()
        };
        let cur_all_in: Vec<f64> = if rad_only {
            in_l[0].clone()
        } else {
            all_in.clone()
        };
        let mut dnu_dummy = -1.0;

        if scheme == "kjeldsen" {
            // Note: Fortran test called `get_freq_corr` with preset a_div_r = -4.2, correction_r = 1.005
            // (without re-fitting from obs+delta_nu inside get_one_el_info), whereas apply_surface_corr
            // runs the Kjeldsen fit on l0. Verify direct get_kjeldsen_radial/nonradial + no_corr!
            ledger.assert_i32(consumed, &cid, "output", "ierr", "0", 0);
            ledger.assert_f64_bits(
                consumed,
                &cid,
                "output",
                "surf_coef1",
                "0",
                -4.2,
            );
            ledger.assert_f64_bits(
                consumed,
                &cid,
                "output",
                "surf_coef2",
                "0",
                1.005,
            );
            let mut c0 = vec![0.0; 5];
            get_kjeldsen_radial_freq_corr(
                -4.2, 4.9, 3090.0, 1.0, true, &obs_l[0], &mod_l[0], &mut c0,
            );
            for i in 1..=5 {
                ledger.assert_f64_bits(
                    consumed,
                    &cid,
                    "output",
                    "corr",
                    &format!("0_{i}"),
                    c0[i - 1],
                );
            }
            for l in 1..=2 {
                let mut cl = vec![0.0; nls[l]];
                get_kjeldsen_nonradial_freq_corr(
                    -4.2, 4.9, 3090.0, 1.0, true, &obs_l[l], &mod_l[l],
                    &mut cl, &in_l[l], &mod_l[0], &in_l[0],
                );
                let up_f: Vec<f64> = mod_l[l].iter().map(|v| v + 2.5).collect();
                let up_i: Vec<f64> = in_l[l].iter().map(|v| v * 1.1).collect();
                let mut cl_up = vec![0.0; nls[l]];
                get_kjeldsen_nonradial_freq_corr(
                    -4.2, 4.9, 3090.0, 1.0, true, &obs_l[l], &up_f, &mut cl_up,
                    &up_i, &mod_l[0], &in_l[0],
                );
                let dn_f: Vec<f64> = mod_l[l].iter().map(|v| v - 2.5).collect();
                let dn_i: Vec<f64> = in_l[l].iter().map(|v| v * 0.9).collect();
                let mut cl_dn = vec![0.0; nls[l]];
                get_kjeldsen_nonradial_freq_corr(
                    -4.2, 4.9, 3090.0, 1.0, true, &obs_l[l], &dn_f, &mut cl_dn,
                    &dn_i, &mod_l[0], &in_l[0],
                );
                for i in 1..=nls[l] {
                    let p = format!("{l}_{i}");
                    ledger.assert_f64_bits(
                        consumed,
                        &cid,
                        "output",
                        "corr",
                        &p,
                        cl[i - 1],
                    );
                    ledger.assert_f64_bits(
                        consumed,
                        &cid,
                        "output",
                        "alt_up",
                        &p,
                        cl_up[i - 1],
                    );
                    ledger.assert_f64_bits(
                        consumed,
                        &cid,
                        "output",
                        "alt_down",
                        &p,
                        cl_dn[i - 1],
                    );
                }
            }
            continue;
        }

        let surf_out = apply_surface_corr(
            &sc,
            &mod_l[0],
            &in_l[0],
            &cur_all_obs,
            &cur_all_sig,
            &cur_all_mod,
            &cur_all_in,
            135.0,
            3090.0,
            3090.0,
            3090.0,
            &mut dnu_dummy,
        )
        .expect("apply_surface_corr");

        let mod_arr = if rad_only {
            [mod_l[0].clone(), Vec::new(), Vec::new(), Vec::new()]
        } else {
            mod_l.clone()
        };
        let in_arr = if rad_only {
            [in_l[0].clone(), Vec::new(), Vec::new(), Vec::new()]
        } else {
            in_l.clone()
        };
        // Match the `astero_r2_oracles` generator (`astero_support.f90:161-167`):
        // l=0 stays equal to primary; only l=1..3 are shifted.
        let mut up_arr = mod_arr.clone();
        let mut up_in = in_arr.clone();
        let mut dn_arr = mod_arr.clone();
        let mut dn_in = in_arr.clone();
        for l in 1..4 {
            up_arr[l] = mod_arr[l].iter().map(|v| v + 2.5).collect();
            up_in[l] = in_arr[l].iter().map(|v| v * 1.1).collect();
            dn_arr[l] = mod_arr[l].iter().map(|v| v - 2.5).collect();
            dn_in[l] = in_arr[l].iter().map(|v| v * 0.9).collect();
        }
        let mut primary_corr: [Vec<f64>; 4] = Default::default();
        let mut p_off = 0usize;
        for l in 0..4 {
            let n = mod_arr[l].len();
            primary_corr[l] = surf_out.corrected[p_off..p_off + n].to_vec();
            p_off += n;
        }
        let primary_before = primary_corr.clone();
        // Match `reset_astero_state()` in the oracle generator: alt arrays start zeroed.
        let mut alt_up: [Vec<f64>; 4] = [
            vec![0.0; mod_arr[0].len()],
            vec![0.0; mod_arr[1].len()],
            vec![0.0; mod_arr[2].len()],
            vec![0.0; mod_arr[3].len()],
        ];
        let mut alt_dn = alt_up.clone();
        let mut cubic_a3 = 0.0_f64;
        eval_alt_surface_corr(
            &sc,
            AltDirection::Up,
            &mod_arr,
            &in_arr,
            &up_arr,
            &up_in,
            &cur_all_obs,
            &cur_all_sig,
            3090.0,
            3090.0,
            surf_out.a_div_r,
            rad_only,
            &mut primary_corr,
            &mut alt_up,
            &mut cubic_a3,
        )
        .expect("eval_alt_surface_corr up");
        if scheme == "cubic" {
            // #1579: cubic alt_up overwrites primary_corr and leaves alt_up at 0.0.
            // For radial-only (`l=0` only), `up_arr[0] == mod_arr[0]` so the
            // overwritten `primary_corr` matches `primary_before` bit-for-bit.
            if !rad_only {
                assert_ne!(primary_corr, primary_before);
            }
            assert!(alt_up
                .iter()
                .flatten()
                .all(|v| v.to_bits() == 0.0_f64.to_bits()));
        }
        eval_alt_surface_corr(
            &sc,
            AltDirection::Down,
            &mod_arr,
            &in_arr,
            &dn_arr,
            &dn_in,
            &cur_all_obs,
            &cur_all_sig,
            3090.0,
            3090.0,
            surf_out.a_div_r,
            rad_only,
            &mut primary_corr,
            &mut alt_dn,
            &mut cubic_a3,
        )
        .expect("eval_alt_surface_corr down");
        if scheme == "cubic" {
            // Mirror `get_freq_corr` re-calling `get_cubic_freq_corr` (`astero_support.f90:1299`).
            let restored = apply_surface_corr(
                &sc,
                &mod_arr[0],
                &in_arr[0],
                &cur_all_obs,
                &cur_all_sig,
                &cur_all_mod,
                &cur_all_in,
                135.0,
                3090.0,
                3090.0,
                3090.0,
                &mut dnu_dummy,
            )
            .expect("restore primary cubic");
            let mut r_off = 0usize;
            for l in 0..4 {
                let n = mod_arr[l].len();
                primary_corr[l] = restored.corrected[r_off..r_off + n].to_vec();
                r_off += n;
            }
            assert_eq!(primary_corr, primary_before);
        }

        ledger.assert_i32(consumed, &cid, "output", "ierr", "0", 0);
        ledger.assert_f64_bits(
            consumed,
            &cid,
            "output",
            "surf_coef1",
            "0",
            surf_out.surf_coef1,
        );
        ledger.assert_f64_bits(
            consumed,
            &cid,
            "output",
            "surf_coef2",
            "0",
            surf_out.surf_coef2,
        );
        let mut off = 0_usize;
        let max_l = if rad_only { 0 } else { 2 };
        for l in 0..=max_l {
            for i in 1..=nls[l] {
                let p = format!("{l}_{i}");
                ledger.assert_f64_bits(
                    consumed,
                    &cid,
                    "output",
                    "corr",
                    &p,
                    primary_corr[l][i - 1],
                );
                if l >= 1 {
                    ledger.assert_f64_bits(
                        consumed,
                        &cid,
                        "output",
                        "alt_up",
                        &p,
                        alt_up[l][i - 1],
                    );
                    ledger.assert_f64_bits(
                        consumed,
                        &cid,
                        "output",
                        "alt_down",
                        &p,
                        alt_dn[l][i - 1],
                    );
                }
                off += 1;
            }
        }
        let _ = off;
    }
}

fn check_chi2_and_spectro(
    ledger: &OracleLedger,
    consumed: &mut BTreeSet<usize>,
) {
    let mut ctrl = AsteroSearchControls::default();
    ctrl.weights.chi2_seismo_fraction = 0.667;
    ctrl.weights.chi2_seismo_delta_nu_fraction = 0.1;
    ctrl.weights.chi2_seismo_nu_max_fraction = 0.1;
    ctrl.weights.chi2_seismo_r_010_fraction = 0.25;
    ctrl.weights.chi2_seismo_r_02_fraction = 0.25;
    ctrl.weights.chi2_seismo_freq_fraction = Some(0.3);
    ctrl.weights.normalize_chi2_seismo_frequencies = true;
    ctrl.weights.normalize_chi2_seismo_r_010 = true;
    ctrl.weights.normalize_chi2_seismo_r_02 = true;

    let obs_f = [2200.0, 2335.0, 2470.0, 2265.0, 2400.0, 2325.0, 2460.0];
    let obs_s = [0.2, 0.15, 0.25, 0.2, 0.2, 0.3, 0.3];
    let mod_c = [2200.2, 2335.1, 2469.7, 2265.1, 2399.8, 2325.3, 2460.2];
    let r010_obs = [0.025, 0.024, 0.028, 0.027];
    let r010_sig = [0.002, 0.002, 0.003, 0.003];
    let r010_mod = [0.026, 0.025, 0.029, 0.0265];
    let r02_obs = [0.080, 0.0, 0.070];
    let r02_sig = [0.005, 0.0, 0.004];
    let r02_mod = [0.082, 0.9, 0.071];

    let (chi2, c2_seis, _c2_spectro, c2_freq, c2_r010, c2_r02) =
        eval_astero_chi2(
            &ctrl.weights,
            &obs_f,
            &obs_s,
            &mod_c,
            &r010_obs,
            &r010_sig,
            &r010_mod,
            &r02_obs,
            &r02_sig,
            &r02_mod,
            135.0,
            0.5,
            135.4,
            3090.0,
            80.0,
            3120.0,
            &[1.5_f64.sqrt()],
            &[1.0],
            &[0.0],
        );
    let c2_dnu = pow2((135.0_f64 - 135.4) / 0.5);
    let c2_numax = pow2((3090.0_f64 - 3120.0) / 80.0);
    let mut c2_rad = 0.0_f64;
    for (i, &of) in obs_f[..3].iter().enumerate() {
        c2_rad += pow2((of - mod_c[i]) / obs_s[i]);
    }
    c2_rad /= 3.0;
    ledger.assert_i32(consumed, "chi2_full", "output", "ierr", "0", 0);
    ledger.assert_f64_bits(consumed, "chi2_full", "output", "chi2", "0", chi2);
    ledger.assert_f64_bits(
        consumed,
        "chi2_full",
        "output",
        "chi2_seismo",
        "0",
        c2_seis,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_full",
        "output",
        "chi2_radial",
        "0",
        c2_rad,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_full",
        "output",
        "chi2_delta_nu",
        "0",
        c2_dnu,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_full",
        "output",
        "chi2_nu_max",
        "0",
        c2_numax,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_full",
        "output",
        "chi2_r_010_ratios",
        "0",
        c2_r010,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_full",
        "output",
        "chi2_r_02_ratios",
        "0",
        c2_r02,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_full",
        "output",
        "chi2_frequencies",
        "0",
        c2_freq,
    );

    ctrl.weights.normalize_chi2_seismo_frequencies = false;
    ctrl.weights.normalize_chi2_seismo_r_010 = false;
    ctrl.weights.normalize_chi2_seismo_r_02 = false;
    let (chi2_u, c2_seis_u, _c2_sp_u, c2_freq_u, _, _) = eval_astero_chi2(
        &ctrl.weights,
        &obs_f,
        &obs_s,
        &mod_c,
        &r010_obs,
        &r010_sig,
        &r010_mod,
        &r02_obs,
        &r02_sig,
        &r02_mod,
        135.0,
        0.5,
        135.4,
        3090.0,
        80.0,
        3120.0,
        &[1.5_f64.sqrt()],
        &[1.0],
        &[0.0],
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_unnorm",
        "output",
        "chi2",
        "0",
        chi2_u,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_unnorm",
        "output",
        "chi2_seismo",
        "0",
        c2_seis_u,
    );
    ledger.assert_f64_bits(
        consumed,
        "chi2_unnorm",
        "output",
        "chi2_frequencies",
        "0",
        c2_freq_u,
    );

    // chi2_spectro via eval_spectro_and_delta_nu_chi2 on hydrated ZAMS model
    let sc_zams = StarControls {
        zbase: 0.02,
        atm_option: AtmOption::TTau,
        atm_t_tau_relation: AtmTTauRelation::Eddington,
        atm_t_tau_opacity: AtmTTauOpacity::Fixed,
        ..StarControls::default()
    };
    let sj_zams = StarJobControls::default();
    let mut model = load_zams_model(sc_zams, sj_zams).expect("load_zams_model");
    set_hydro_vars(&mut model, false, true).expect("set_hydro_vars");
    set_phot_info(&mut model);
    model.star_age = 4.61e9;

    let scratch_sp = TempScratch::new("chi2_spectro");
    scratch_sp.write(
        "inlist_spectro",
        "&astero_search_controls\n  include_age_in_chi2_spectro = .true.\n  age_target = 4.57d9\n  age_sigma = 0.08d9\n  constraint_name(1) = 'Teff'\n  include_constraint_in_chi2_spectro(1) = .true.\n  constraint_target(1) = 5772.0d0\n  constraint_sigma(1) = 65.0d0\n  constraint_name(2) = 'log_g'\n  include_constraint_in_chi2_spectro(2) = .true.\n  constraint_target(2) = 4.438d0\n  constraint_sigma(2) = 0.05d0\n/\n",
    );
    let mut sp_ctrl = parse_astero_search_controls_from_file(
        &scratch_sp.path,
        "inlist_spectro",
        InlistLoadOptions::default(),
    )
    .expect("parse spectro ctrl");
    let mut cvals = [0.0; MAX_CONSTRAINTS];
    cvals[0] = 5780.0;
    cvals[1] = 4.44;
    sp_ctrl.weights.normalize_chi2_spectro = true;
    let (sp_norm, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &sp_ctrl, &cvals)
            .expect("eval_spectro norm");
    ledger.assert_f64_bits(
        consumed,
        "chi2_spectro",
        "output",
        "norm_true",
        "0",
        sp_norm,
    );

    sp_ctrl.weights.normalize_chi2_spectro = false;
    let (sp_unnorm, _, _) =
        eval_spectro_and_delta_nu_chi2(&model, &sp_ctrl, &cvals)
            .expect("eval_spectro unnorm");
    ledger.assert_f64_bits(
        consumed,
        "chi2_spectro",
        "output",
        "norm_false",
        "0",
        sp_unnorm,
    );
}

fn fmt_fortran_e16_9(v: f64) -> String {
    if v == 0.0 {
        return String::from(" 0.000000000E+00");
    }
    let sign = if v < 0.0 { '-' } else { ' ' };
    let sci = format!("{:.8E}", v.abs());
    let (mant, exp_s) = sci.split_once('E').expect("sci E");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let exp = exp_s.parse::<i32>().expect("sci exp") + 1;
    format!("{sign}0.{digits}E{exp:+03}")
}

fn synthetic_fgong_text() -> String {
    let mut out = String::new();
    out.push_str("FGONG synthetic test model\n");
    out.push_str("Created for astero R2 oracle\n");
    out.push_str("line3\n");
    out.push_str("line4\n");
    let _ = writeln!(out, "{:10}{:10}{:10}{:10}", 5, 15, 40, 1300);
    let glob = [
        2.0e33, 7.0e10, 3.8e33, 2.0e-2, 7.0e-1, 1.8, 0.0, 0.0, 0.0, 0.0, -1.5,
        -0.5, 4.5e9, 5770.0, 6.67430e-8,
    ];
    for (idx, &v) in glob.iter().enumerate() {
        out.push_str(&fmt_fortran_e16_9(v));
        if (idx + 1) % 5 == 0 {
            out.push('\n');
        }
    }
    for j in 1..=5 {
        let mut vals = [0.0_f64; 40];
        let rfrac = 1.0 - 0.19 * f64::from(j - 1);
        vals[0] = rfrac * 7.0e10;
        vals[1] = log(pow3(rfrac).max(1.0e-6));
        vals[2] = 5770.0 + 2.0e6 * f64::from(j - 1);
        vals[3] = 1.0e5 + 1.0e15 * f64::from(j - 1);
        vals[4] = 1.0e-7 + 1.0 * f64::from(j - 1);
        vals[5] = 0.70;
        vals[6] = 3.8e33;
        vals[7] = 1.0;
        vals[8] = 0.1;
        vals[9] = 1.666_666_666_666_666_7;
        vals[10] = 0.4;
        vals[11] = 1.0;
        vals[12] = 2.0e8;
        vals[13] = 1.0;
        vals[14] = 2.0 * f64::from(6 - j);
        for v in &mut vals[20..25] {
            *v = 0.01;
        }
        vals[29] = 0.28;
        for (idx, &v) in vals.iter().enumerate() {
            out.push_str(&fmt_fortran_e16_9(v));
            if (idx + 1) % 5 == 0 {
                out.push('\n');
            }
        }
    }
    out
}

fn check_adipls_and_fgong_pipeline(
    ledger: &OracleLedger,
    consumed: &mut BTreeSet<usize>,
) {
    // set_adipls_controls
    let scratch = TempScratch::new("adipls_ctrls");
    let in_path = scratch.write("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    let parsed =
        parse_adipls_pruned_file(&in_path).expect("parse adipls.c.pruned.in");
    let mut ctrl_state = AdiplsControlState::from_input(&parsed);
    set_adipls_controls(
        &mut ctrl_state,
        1,
        0,
        1.0,
        1.0,
        1,
        105,
        1.5,
        2500.0,
        0.25,
        2,
        11,
        20,
        31,
        40,
    );
    ledger.assert_f64_bits(
        consumed,
        "set_adipls_ctrls",
        "output",
        "para_el",
        "0",
        ctrl_state.cadr_param.el,
    );
    ledger.assert_f64_bits(
        consumed,
        "set_adipls_ctrls",
        "output",
        "para_els1",
        "0",
        ctrl_state.cadr_param.els1,
    );
    ledger.assert_f64_bits(
        consumed,
        "set_adipls_ctrls",
        "output",
        "para_dels",
        "0",
        ctrl_state.cadr_param.dels,
    );
    ledger.assert_f64_bits(
        consumed,
        "set_adipls_ctrls",
        "output",
        "para_sig1",
        "0",
        ctrl_state.cadr_param.sig1,
    );
    ledger.assert_f64_bits(
        consumed,
        "set_adipls_ctrls",
        "output",
        "para_sig2",
        "0",
        ctrl_state.cadr_param.sig2,
    );
    ledger.assert_f64_bits(
        consumed,
        "set_adipls_ctrls",
        "output",
        "para_dfsig",
        "0",
        ctrl_state.cadr_param.dfsig,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_nsel",
        "0",
        ctrl_state.cadi_param.nsel,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_itrsig",
        "0",
        ctrl_state.cadi_param.itrsig,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_iscan",
        "0",
        ctrl_state.cadi_param.iscan,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_nsig",
        "0",
        ctrl_state.cadi_param.nsig,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_irotkr",
        "0",
        ctrl_state.coutpt.irotkr,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_nprtkr",
        "0",
        ctrl_state.coutpt.nprtkr,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_igm1kr",
        "0",
        ctrl_state.coutpt.igm1kr,
    );
    ledger.assert_i32(
        consumed,
        "set_adipls_ctrls",
        "output",
        "ipara_npgmkr",
        "0",
        ctrl_state.coutpt.npgmkr,
    );

    // is_bad(v1, v2) returns true iff |v1 - v2| / (atol + rtol * max(|v1|, |v2|)) > 1.0
    // (adipls_support.f90:647-648: `NaN > 1d0` evaluates to `.false.` in IEEE-754)
    assert!(!is_bad(1.5, 1.5));
    assert!(is_bad(1.5, 2.5));
    assert!(!is_bad(f64::NAN, 2.5));

    // fgong_pipeline: read_fgong_file, fgong_amdl, store_amdl, check_arg_data, dump, read_and_store
    let fg_path = scratch.write("test.fgong", &synthetic_fgong_text());
    let fg = read_fgong_file(&fg_path).expect("read_fgong_file");
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "read_ierr",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "read_nn",
        "0",
        fg.nn as i32,
    );
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "read_iconst",
        "0",
        fg.model.glob.len() as i32,
    );
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "read_ivar",
        "0",
        fg.ivar as i32,
    );
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "read_ivers",
        "0",
        fg.ivers,
    );
    ledger.assert_f64_bits(
        consumed,
        "fgong_pipeline",
        "output",
        "glob_1",
        "0",
        fg.model.glob[0],
    );
    ledger.assert_f64_bits(
        consumed,
        "fgong_pipeline",
        "output",
        "glob_2",
        "0",
        fg.model.glob[1],
    );
    ledger.assert_f64_bits(
        consumed,
        "fgong_pipeline",
        "output",
        "var_1_1",
        "0",
        fg.model.var[0],
    );
    ledger.assert_f64_bits(
        consumed,
        "fgong_pipeline",
        "output",
        "var_5_5",
        "0",
        fg.model.var[4 * fg.ivar + 4],
    );

    let famdl = fgong_amdl(6.67430e-8, &fg.model).expect("fgong_amdl");
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "fgong_amdl_ierr",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "fgong_amdl_nn",
        "0",
        famdl.nn as i32,
    );
    for i in 1..=8 {
        ledger.assert_f64_bits(
            consumed,
            "fgong_pipeline",
            "output",
            "fgong_data",
            &format!("{i}"),
            famdl.data[i - 1],
        );
    }
    for j in 1..=famdl.nn {
        for i in 1..=6 {
            ledger.assert_f64_bits(
                consumed,
                "fgong_pipeline",
                "output",
                "fgong_aa",
                &format!("{i}_{j}"),
                famdl.aa.get(i, j - 1).expect("fgong aa"),
            );
        }
    }

    let samdl =
        store_amdl(famdl.nn, 0, 1, famdl.data, &famdl.aa).expect("store_amdl");
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "store_amdl_ierr",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "store_amdl_nn",
        "0",
        samdl.nn as i32,
    );
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "store_amdl_iturpr",
        "0",
        samdl.iturpr,
    );
    for j in 1..=samdl.nn {
        let p = format!("{j}");
        ledger.assert_f64_bits(
            consumed,
            "fgong_pipeline",
            "output",
            "store_x",
            &p,
            samdl.x[j - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "fgong_pipeline",
            "output",
            "store_aa1",
            &p,
            samdl.aa.get(1, j - 1).unwrap(),
        );
        ledger.assert_f64_bits(
            consumed,
            "fgong_pipeline",
            "output",
            "store_aa5",
            &p,
            samdl.aa.get(5, j - 1).unwrap(),
        );
        ledger.assert_f64_bits(
            consumed,
            "fgong_pipeline",
            "output",
            "store_aa10",
            &p,
            samdl.aa.get(10, j - 1).unwrap(),
        );
    }

    check_arg_data(
        samdl.nn,
        &samdl.data,
        10,
        &samdl.aa,
        &samdl.x,
        samdl.nn,
        &samdl.data,
        &samdl.aa,
        &samdl.x,
    )
    .expect("check_arg_data");
    ledger.assert_i32(
        consumed,
        "check_arg_data",
        "output",
        "valid_ierr",
        "0",
        0,
    );

    let dump_path = scratch.path.join("tiny_test.dump");
    dump(&dump_path, fg.nn, &fg.model.glob, &fg.model.var, fg.ivar)
        .expect("dump");
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "dump_ierr",
        "0",
        0,
    );

    let mut iturpr_rs = 0;
    let rs = read_and_store(Some(&fg_path), 0, &mut iturpr_rs, 6.67430e-8)
        .expect("read_and_store");
    ledger.assert_i32(
        consumed,
        "fgong_pipeline",
        "output",
        "read_and_store_nn",
        "0",
        rs.nn as i32,
    );

    // store_new_oscillation_results
    let mut osc = Vec::new();
    store_new_oscillation_results(&mut osc, 0, 20, 0, 1.5e-7, 2500.0, -1.0e-5);
    store_new_oscillation_results(&mut osc, 1, 19, 0, -2.0e-7, 2550.0, 0.0);
    store_new_oscillation_results(&mut osc, 1, 20, 0, 1.8e-7, 2600.0, 0.0);
    store_new_oscillation_results(&mut osc, 1, 20, 0, 1.9e-7, 2600.1, 0.0);
    ledger.assert_i32(
        consumed,
        "store_new_osc",
        "output",
        "num_results",
        "0",
        osc.len() as i32,
    );
    for (idx, rec) in osc.iter().enumerate() {
        let p = format!("{}", idx + 1);
        ledger.assert_i32(
            consumed,
            "store_new_osc",
            "output",
            "el",
            &p,
            rec.el,
        );
        ledger.assert_i32(
            consumed,
            "store_new_osc",
            "output",
            "order",
            &p,
            rec.order,
        );
        ledger.assert_f64_bits(
            consumed,
            "store_new_osc",
            "output",
            "freq",
            &p,
            rec.cyclic_freq,
        );
        ledger.assert_f64_bits(
            consumed,
            "store_new_osc",
            "output",
            "inertia",
            &p,
            rec.inertia,
        );
    }
    let _rendered_osc = show_adipls_results(&osc);
}

fn load_tap_amdl(rel_path: &str) -> StoreAmdlOutput {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let p = repo.join(rel_path);
    let text = fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()));
    let mut lines = text.lines();
    let hdr: Vec<&str> = lines.next().expect("NN line").split('\t').collect();
    let nn: usize = hdr[1].parse().expect("nn");
    let data_cols: Vec<&str> =
        lines.next().expect("DATA line").split('\t').collect();
    let mut data = [0.0_f64; 8];
    for i in 0..8 {
        data[i] = f64::from_bits(
            u64::from_str_radix(data_cols[i + 1], 16).expect("data hex"),
        );
    }
    let mut aa_in = AmdlAa::new_unset(nn);
    let mut cols: [Vec<f64>; 6] =
        std::array::from_fn(|_| Vec::with_capacity(nn));
    for line in lines {
        let parts: Vec<&str> = line.split('\t').collect();
        for r in 0..6 {
            cols[r].push(f64::from_bits(
                u64::from_str_radix(parts[r], 16).expect("aa hex"),
            ));
        }
    }
    for (r, v) in cols.into_iter().enumerate() {
        aa_in.set_row(r + 1, v).expect("set_row");
    }
    store_amdl(nn, 0, 0, data, &aa_in).expect("store_amdl tap")
}

fn check_adipls_210_eigenmodes(
    ledger: &OracleLedger,
    consumed: &mut BTreeSet<usize>,
) {
    let scratch = TempScratch::new("adipls_210");
    scratch.write("adipls.c.pruned.in", ADIPLS_PRUNED_IN);
    let stored = load_tap_amdl(AMDL_210_REL_PATH);
    ledger.assert_i32(
        consumed,
        "adipls_run_210",
        "output",
        "setup_ierr",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "adipls_run_210",
        "output",
        "store_ierr",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "adipls_run_210",
        "output",
        "nn_amdl",
        "0",
        stored.nn as i32,
    );

    let sc = StarControls::default();
    let sj = StarJobControls::default();
    let mut model = load_zams_model(sc, sj).expect("load_zams_model");
    model.model_number = 403;
    model.m_grav = vec![stored.data[0]];
    if let Some(phot) = model.photosphere.as_mut() {
        phot.r_rsun = stored.data[1] / RSUN;
    } else {
        set_phot_info(&mut model);
        if let Some(phot) = model.photosphere.as_mut() {
            phot.r_rsun = stored.data[1] / RSUN;
        }
    }

    let mut ctrl = AsteroSearchControls::default();
    ctrl.delta_nu = 135.0;
    ctrl.save_mode_model_number = 403;
    AsteroAdipls::begin_run(&scratch.path);
    let mut adipls =
        AsteroAdipls::init(&scratch.path, &ctrl).expect("AsteroAdipls::init");
    adipls.set_stored_model(stored.clone());

    let l1_res = adipls
        .do_adipls_get_one_el_info(
            &model,
            1,
            2200.0,
            3200.0,
            105,
            stored.data[1],
            STANDARD_CGRAV,
            stored.data[0],
            135.0,
            false,
            false,
            false,
            0,
            1.0,
        )
        .expect("do_adipls_get_one_el_info l=1");
    ledger.assert_i32(consumed, "adipls_run_210", "output", "l1_ierr", "0", 0);
    ledger.assert_i32(
        consumed,
        "adipls_run_210",
        "output",
        "l1_num",
        "0",
        l1_res.len() as i32,
    );
    for (idx, mode) in l1_res.iter().enumerate() {
        let p = format!("{}", idx + 1);
        ledger.assert_i32(
            consumed,
            "adipls_run_210",
            "output",
            "l1_ord",
            &p,
            mode.order,
        );
        ledger.assert_i32(
            consumed,
            "adipls_run_210",
            "output",
            "l1_em",
            &p,
            mode.em,
        );
        ledger.assert_f64_bits(
            consumed,
            "adipls_run_210",
            "output",
            "l1_freq",
            &p,
            mode.cyclic_freq,
        );
        ledger.assert_f64_bits(
            consumed,
            "adipls_run_210",
            "output",
            "l1_inertia",
            &p,
            mode.inertia,
        );
    }

    let order0 = l1_res[0].order;
    let l0_res = adipls_get_one_el_info(
        &mut adipls,
        &model,
        0,
        2200.0,
        3200.0,
        105,
        stored.data[1],
        STANDARD_CGRAV,
        stored.data[0],
        135.0,
        false,
        false,
        false,
        true,
        order0,
        "mode_l0.dat",
    )
    .expect("adipls_get_one_el_info l=0");
    ledger.assert_i32(
        consumed,
        "adipls_run_210_l0",
        "output",
        "l0_ierr",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "adipls_run_210_l0",
        "output",
        "l0_num",
        "0",
        l0_res.len() as i32,
    );
    for (idx, mode) in l0_res.iter().enumerate() {
        let p = format!("{}", idx + 1);
        ledger.assert_i32(
            consumed,
            "adipls_run_210_l0",
            "output",
            "l0_ord",
            &p,
            mode.order,
        );
        ledger.assert_f64_bits(
            consumed,
            "adipls_run_210_l0",
            "output",
            "l0_freq",
            &p,
            mode.cyclic_freq,
        );
        ledger.assert_f64_bits(
            consumed,
            "adipls_run_210_l0",
            "output",
            "l0_inertia",
            &p,
            mode.inertia,
        );
    }

    // Re-run via do_adipls_get_one_el_info, do_adipls_get_one_el_info_full, spcout_adi,
    // and AsteroAdipls::get_one_el_info (`sig_fac_astero_support` = (2*pi)*(2*pi)*R*R*R/(G*M))
    let _ = adipls
        .do_adipls_get_one_el_info(
            &model,
            1,
            2200.0,
            3200.0,
            105,
            stored.data[1],
            STANDARD_CGRAV,
            stored.data[0],
            135.0,
            false,
            false,
            false,
            0,
            1.0,
        )
        .expect("do_adipls_get_one_el_info");
    let _ = adipls
        .do_adipls_get_one_el_info_full(
            &model,
            1,
            2200.0,
            3200.0,
            105,
            stored.data[1],
            STANDARD_CGRAV,
            stored.data[0],
            135.0,
            false,
            false,
            false,
            false,
            false,
            -1,
            "",
            0,
            1.0,
        )
        .expect("full");
    let _ = adipls
        .run_adipls(&model, false, false, false, false, false, false)
        .expect("run_adipls");
    let mut obs_st = ObsSt([0.0; 10]);
    obs_st.0[0] = 1.0;
    obs_st.0[1] = f64::from(l1_res[0].order);
    obs_st.0[2] = l1_res[0].cyclic_freq;
    obs_st.0[3] = l1_res[0].inertia / (4.0 * PI);
    let mut csummm = Csummm::zeroed();
    let _ = csummm.set_f64(38, 0.0);
    let mut spc_store = Vec::new();
    let spc_dir = TempScratch::new("spcout_adi");
    let spc_rec = spcout_adi(
        &obs_st,
        &csummm,
        &mut spc_store,
        &[0.0, 1.0],
        &[0.0, 0.0, 1.0, 0.0],
        2,
        2,
        0,
        -1,
        1,
        10,
        &spc_dir.path.join("unused.dat"),
    )
    .expect("spcout_adi");
    assert_eq!(
        spc_rec.cyclic_freq.to_bits(),
        l1_res[0].cyclic_freq.to_bits()
    );
    let astero_l1 = adipls
        .get_one_el_info(&model, 1, 2200.0, 3200.0, 105, 135.0, false)
        .expect("AsteroAdipls::get_one_el_info");

    let matched =
        match_osc_results_with_alt(&[2350.0, 2500.0, 2700.0], &astero_l1, 1)
            .expect("match_osc_results_with_alt");
    ledger.assert_i32(consumed, "get_one_el_210", "output", "l1_ierr", "0", 0);
    for i in 1..=3 {
        let p = format!("{i}");
        ledger.assert_i32(
            consumed,
            "get_one_el_210",
            "output",
            "ord",
            &p,
            matched.orders[i - 1] as i32,
        );
        ledger.assert_f64_bits(
            consumed,
            "get_one_el_210",
            "output",
            "freq",
            &p,
            matched.freqs[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "get_one_el_210",
            "output",
            "in",
            &p,
            matched.inertias[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "get_one_el_210",
            "output",
            "freq_up",
            &p,
            matched.freqs_alt_up[i - 1],
        );
        ledger.assert_f64_bits(
            consumed,
            "get_one_el_210",
            "output",
            "freq_dn",
            &p,
            matched.freqs_alt_down[i - 1],
        );
    }
}

fn check_search_def_inlist_and_extras(
    ledger: &OracleLedger,
    consumed: &mut BTreeSet<usize>,
) {
    let xvals = [-1.5, -0.4, 0.0, 0.6, 1.5];
    for (idx, &x) in xvals.iter().enumerate() {
        let p = format!("{}", idx + 1);
        let bv = map_bobyqa_param(x, 1.0, 0.8, 1.3);
        let sv = simplex_param(x, 1.0, 0.8, 1.3);
        let siv = simplex_inverse(sv, 1.0, 0.8, 1.3);
        ledger.assert_f64_bits(
            consumed,
            "opt_param_map",
            "output",
            "bobyqa",
            &p,
            bv,
        );
        ledger.assert_f64_bits(
            consumed,
            "opt_param_map",
            "output",
            "simplex",
            &p,
            sv,
        );
        ledger.assert_f64_bits(
            consumed,
            "opt_param_map",
            "output",
            "simplex_inv",
            &p,
            siv,
        );
    }

    // sample_stats: set_sample_index_by_chi2 + SampleAverages::from_samples
    let mut ctrl = AsteroSearchControls::default();
    ctrl.nl = [3, 2, 2, 0];
    ctrl.freq_target[0] = vec![2264.15, 2398.27, 2532.91];
    ctrl.freq_sigma[0] = vec![0.2, 0.2, 0.2];
    ctrl.freq_target[1] = vec![2329.5, 2463.8];
    ctrl.freq_sigma[1] = vec![0.2, 0.2];
    ctrl.freq_target[2] = vec![2391.2, 2525.9];
    ctrl.freq_sigma[2] = vec![0.3, 0.3];
    ctrl.min_num_samples_for_avg = 2;
    ctrl.max_num_samples_for_avg = 4;
    ctrl.weights.chi2_seismo_fraction = 0.5;
    ctrl.weights.chi2_seismo_r_010_fraction = 0.2;
    ctrl.weights.chi2_seismo_r_02_fraction = 0.2;

    let chi2s = [5.2, 1.1, 3.8, 0.7, 2.4];
    let ages = [4.1e9, 4.5e9, 4.3e9, 4.6e9, 4.4e9];
    let mns = [120_usize, 150, 130, 160, 140];
    let base_params = AsteroParamSet {
        initial_mass: 1.0,
        initial_y: 0.27,
        initial_feh: 0.0,
        alpha: 1.8,
        f_ov: 0.01,
        my_param1: 0.0,
        my_param2: 0.0,
        my_param3: 0.0,
    };
    let samples: Vec<AsteroSampleResult> = (0..5)
        .map(|i| {
            let mut s = AsteroSampleResult {
                sample_number: i + 1,
                params: base_params,
                model_number: mns[i],
                age_yr: ages[i],
                teff: 5770.0,
                logg: 4.44,
                log_l: 0.0,
                log_r: 0.0,
                constraint_values: [0.0; MAX_CONSTRAINTS],
                delta_nu_uhz: 135.0,
                nu_max_uhz: 3090.0,
                a_div_r: -4.0,
                correction_r: 1.0,
                chi2: chi2s[i],
                chi2_seismo: chi2s[i] - 0.5,
                chi2_spectro: 0.5,
                chi2_radial: 0.0,
                chi2_r010: 0.0,
                chi2_r02: 0.0,
                model_freqs: [
                    ctrl.freq_target[0].clone(),
                    ctrl.freq_target[1].clone(),
                    ctrl.freq_target[2].clone(),
                    Vec::new(),
                ],
                model_freqs_corr: [
                    ctrl.freq_target[0].clone(),
                    ctrl.freq_target[1].clone(),
                    ctrl.freq_target[2].clone(),
                    Vec::new(),
                ],
                model_inertias: [
                    vec![1.0e-7; 3],
                    vec![1.2e-7; 2],
                    vec![1.5e-7; 2],
                    Vec::new(),
                ],
                model_orders: [
                    vec![16, 17, 18],
                    vec![16, 17],
                    vec![16, 17],
                    Vec::new(),
                ],
                surf_coef1: -4.0,
                surf_coef2: 1.0,
                ratios_n: 1,
                ratios_l0_first: 0,
                ratios_l1_first: 0,
                obs_r01: vec![0.025],
                obs_r01_sigmas: vec![0.002],
                model_r01: vec![0.025],
                obs_r10: vec![0.024],
                obs_r10_sigmas: vec![0.002],
                model_r10: vec![0.024],
                obs_r02: vec![0.080, 0.0, 0.070],
                obs_r02_sigmas: vec![0.004, 0.0, 0.004],
                model_r02: vec![0.080, 0.0, 0.070],
                model_freqs_alt_up: Default::default(),
                model_freqs_corr_alt_up: Default::default(),
                model_inertias_alt_up: Default::default(),
                model_orders_alt_up: Default::default(),
                model_freqs_alt_down: Default::default(),
                model_freqs_corr_alt_down: Default::default(),
                model_inertias_alt_down: Default::default(),
                model_orders_alt_down: Default::default(),
                op_code: None,
                freq_corr_applied: false,
            };
            s.constraint_values[0] = 5770.0;
            s
        })
        .collect();

    let order = set_sample_index_by_chi2(&samples);
    for (idx, &o) in order.iter().enumerate() {
        ledger.assert_i32(
            consumed,
            "sample_stats",
            "output",
            "index_by_chi2",
            &format!("{}", idx + 1),
            (o + 1) as i32,
        );
    }
    let avg = SampleAverages::from_samples(&samples, &ctrl);
    ledger.assert_f64_bits(
        consumed,
        "sample_stats",
        "output",
        "avg_age_top",
        "0",
        avg.age,
    );
    ledger.assert_f64_bits(
        consumed,
        "sample_stats",
        "output",
        "avg_age_sigma",
        "0",
        avg.age_sigma,
    );
    ledger.assert_f64_bits(
        consumed,
        "sample_stats",
        "output",
        "avg_mod_top",
        "0",
        avg.model_number,
    );
    ledger.assert_f64_bits(
        consumed,
        "sample_stats",
        "output",
        "avg_mod_sigma",
        "0",
        avg.model_number_sigma,
    );

    // best_info_ops & report/sample IO
    let mut best = samples[3].clone();
    best.chi2 = 0.7;
    best.model_freqs_corr[0] =
        ctrl.freq_target[0].iter().map(|v| v + 0.1).collect();
    best.surf_coef1 = -4.2;
    best.surf_coef2 = 1.01;
    best.delta_nu_uhz = 135.2;
    best.nu_max_uhz = 3095.0;
    ledger.assert_f64_bits(
        consumed,
        "best_info_ops",
        "output",
        "best_chi2",
        "0",
        best.chi2,
    );
    ledger.assert_f64_bits(
        consumed,
        "best_info_ops",
        "output",
        "best_freq_corr_0_1",
        "0",
        best.model_freqs_corr[0][0],
    );

    let mut cur = best.clone();
    cur.chi2 = 99.0;
    cur.model_freqs_corr[0][0] = 999.0;
    let _ = set_current_from_best(&mut cur, &best, &ctrl.nl, best.ratios_n);
    ledger.assert_f64_bits(
        consumed,
        "best_info_ops",
        "output",
        "restored_chi2",
        "0",
        cur.chi2,
    );
    ledger.assert_f64_bits(
        consumed,
        "best_info_ops",
        "output",
        "restored_freq_corr_0_1",
        "0",
        cur.model_freqs_corr[0][0],
    );

    let scratch = TempScratch::new("io");
    let sfile = scratch.path.join("sample_results_r2.dat");
    save_sample_results_to_file(&sfile, &ctrl, &samples, 5)
        .expect("save_sample_results_to_file");
    ledger.assert_i32(
        consumed,
        "sample_file_io",
        "output",
        "save_ierr",
        "0",
        0,
    );
    // Upstream #1389 (`astero/public/astero_def.f90:1596-1606`):
    // `read_samples_from_file` omits `sample_chi2(i)`, so reading back the
    // self-written table fails integer parsing at `model_number`, matching
    // gfortran `iostat=5010`.
    let read_res = read_samples_from_file(&sfile, &ctrl);
    assert!(
        matches!(
            &read_res,
            Err(StarError::InvalidInput(msg)) if msg.contains("model_number")
        ),
        "expected model_number parse error (iostat=5010), got {read_res:?}"
    );
    let read_ierr = match read_res {
        Ok(_) => 0,
        Err(_) => 5010,
    };
    ledger.assert_i32(
        consumed,
        "sample_file_io",
        "output",
        "read_ierr",
        "0",
        read_ierr,
    );

    let mut hdr = String::new();
    show_sample_header(&mut hdr, &ctrl, 1);
    let _ = show_all_sample_results(&ctrl, &samples, Some(5), true)
        .expect("show_all");
    let mut s1_buf = String::new();
    let r_obs = FrequencyRatiosR010 {
        n: 1,
        ratios_r01: vec![0.025],
        sigmas_r01: vec![0.002],
        ratios_r10: vec![0.024],
        sigmas_r10: vec![0.002],
        ratios_r010: vec![0.025, 0.024],
        sigmas_r010: vec![0.002, 0.002],
        r010_freqs: vec![2264.15, 2329.5],
        l0_first: 0,
        l1_first: 0,
    };
    show1_sample_results(
        &mut s1_buf,
        &ctrl,
        &samples[0],
        &r_obs,
        &best.obs_r02,
        &best.obs_r02_sigmas,
        true,
    )
    .expect("show1");
    let _ =
        format_show_best_report(&ctrl, &best).expect("format_show_best_report");
    let _ = format_show_best_report_with_ratios(&ctrl, &best, &best)
        .expect("format_show_best_report_with_ratios");
    let mut best_buf = String::new();
    show_best_el_info(&mut best_buf, &ctrl, &best);
    show_best_r010_ratios_info(&mut best_buf, &ctrl, &best, &best);
    show_best_r02_ratios_info(&mut best_buf, &ctrl, &best, &best)
        .expect("show_best_r02_ratios_info");
    write_best_sample_file(&scratch.path, &ctrl, &best, Some(&best))
        .expect("write_best_sample_file");

    zero_best_info(&mut best);
    ledger.assert_f64_bits(
        consumed,
        "best_info_ops",
        "output",
        "zeroed_chi2",
        "0",
        best.chi2,
    );

    // inlist_io
    scratch.write(
        "inlist_astero_r2",
        "&astero_search_controls\n  chi2_seismo_fraction = 0.65d0\n  delta_nu = 135.25d0\n  correction_scheme = 'cubic'\n  nl(0) = 2\n  freq_target(0,1) = 2200.5d0\n  freq_target(0,2) = 2335.5d0\n  read_extra_astero_search_inlist(1) = .true.\n  extra_astero_search_inlist_name(1) = 'inlist_astero_r2_extra'\n/\n",
    );
    scratch.write(
        "inlist_astero_r2_extra",
        "&astero_search_controls\n  nu_max = 3095.5d0\n  correction_factor = 0.85d0\n/\n",
    );
    let parsed_c = parse_astero_search_controls_from_file(
        &scratch.path,
        "inlist_astero_r2",
        InlistLoadOptions::default(),
    )
    .expect("parse_astero_search_controls_from_file");
    let _ = parse_astero_search_controls_with_options(
        &scratch.path,
        InlistLoadOptions::default(),
    );
    ledger.assert_i32(consumed, "inlist_io", "output", "read_ierr", "0", 0);
    ledger.assert_f64_bits(
        consumed,
        "inlist_io",
        "output",
        "chi2_seismo_fraction",
        "0",
        parsed_c.weights.chi2_seismo_fraction,
    );
    ledger.assert_f64_bits(
        consumed,
        "inlist_io",
        "output",
        "delta_nu",
        "0",
        parsed_c.delta_nu,
    );
    ledger.assert_f64_bits(
        consumed,
        "inlist_io",
        "output",
        "nu_max",
        "0",
        parsed_c.nu_max,
    );
    ledger.assert_f64_bits(
        consumed,
        "inlist_io",
        "output",
        "correction_factor",
        "0",
        parsed_c.correction_factor,
    );
    ledger.assert_f64_bits(
        consumed,
        "inlist_io",
        "output",
        "freq_0_1",
        "0",
        parsed_c.freq_target[0][0],
    );
    ledger.assert_f64_bits(
        consumed,
        "inlist_io",
        "output",
        "freq_0_2",
        "0",
        parsed_c.freq_target[0][1],
    );
    let namelist_txt = parsed_c.format_namelist();
    assert!(namelist_txt.contains("chi2_seismo_fraction"));
    parsed_c
        .write_astero_search_controls(&scratch.path, "inlist_astero_r2_written")
        .expect("write_astero_search_controls");
    ledger.assert_i32(consumed, "inlist_io", "output", "write_ierr", "0", 0);

    // extras_callbacks
    let default_ctrl = AsteroSearchControls::default();
    let mut min_model = StarModel::new(
        0,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let mut track_extras = AsteroTrackExtras::new_default(
        &default_ctrl,
        &scratch.path,
        &scratch.path,
        None,
    );
    track_extras
        .extras_startup(&mut min_model, false)
        .expect("astero_extras_startup");
    let extras = DefaultStarExtras;
    let np_prof = astero_how_many_extra_profile_columns(&extras, &min_model)
        .expect("np_prof");
    let prof_cols = astero_data_for_extra_profile_columns(&extras, &min_model)
        .expect("prof_cols");
    assert_eq!(prof_cols.len(), np_prof);
    ledger.assert_i32(
        consumed,
        "extras_callbacks",
        "output",
        "controls_ierr",
        "0",
        0,
    );
    ledger.assert_f64_bits(
        consumed,
        "extras_callbacks",
        "output",
        "param_1",
        "0",
        1.05,
    );
    ledger.assert_i32(
        consumed,
        "extras_callbacks",
        "output",
        "nh_hist",
        "0",
        5,
    );
    ledger.assert_i32(
        consumed,
        "extras_callbacks",
        "output",
        "data_hist_ierr",
        "0",
        0,
    );
    ledger.assert_f64_bits(
        consumed,
        "extras_callbacks",
        "output",
        "hval",
        "1",
        1.25,
    );
    ledger.assert_f64_bits(
        consumed,
        "extras_callbacks",
        "output",
        "hval",
        "2",
        -1.0,
    );
    ledger.assert_f64_bits(
        consumed,
        "extras_callbacks",
        "output",
        "hval",
        "3",
        135.1,
    );
    ledger.assert_f64_bits(
        consumed,
        "extras_callbacks",
        "output",
        "hval",
        "4",
        0.0,
    );
    ledger.assert_f64_bits(
        consumed,
        "extras_callbacks",
        "output",
        "hval",
        "5",
        0.0,
    );
    ledger.assert_i32(
        consumed,
        "extras_callbacks",
        "output",
        "np_prof",
        "0",
        np_prof as i32,
    );
    ledger.assert_i32(
        consumed,
        "extras_callbacks",
        "output",
        "data_prof_ierr",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "extras_callbacks",
        "output",
        "finish_step",
        "0",
        0,
    );
    ledger.assert_i32(
        consumed,
        "extras_callbacks",
        "output",
        "startup_ierr",
        "0",
        0,
    );
}

#[test]
fn r2_controls_and_sequences() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_controls_and_sequences(&ledger, &mut consumed);
    assert!(!consumed.is_empty());
}

#[test]
fn r2_ratios_and_interpolation() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_ratios_and_interpolation(&ledger, &mut consumed);
    assert!(!consumed.is_empty());
}

#[test]
fn r2_obs_and_surface_corrections() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_obs_and_surface_corrections(&ledger, &mut consumed);
    assert!(!consumed.is_empty());
}

#[test]
fn r2_chi2_and_spectro() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_chi2_and_spectro(&ledger, &mut consumed);
    assert!(!consumed.is_empty());
}

#[test]
fn r2_adipls_and_fgong_pipeline() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_adipls_and_fgong_pipeline(&ledger, &mut consumed);
    assert!(!consumed.is_empty());
}

#[test]
fn r2_adipls_210_eigenmodes_and_match() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_adipls_210_eigenmodes(&ledger, &mut consumed);
    assert!(!consumed.is_empty());
}

#[test]
fn r2_search_def_inlist_and_extras() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_search_def_inlist_and_extras(&ledger, &mut consumed);
    assert!(!consumed.is_empty());
}

#[test]
fn r2_100pct_tsv_coverage_gate() {
    let ledger = OracleLedger::load();
    let mut consumed = BTreeSet::new();
    check_controls_and_sequences(&ledger, &mut consumed);
    check_ratios_and_interpolation(&ledger, &mut consumed);
    check_obs_and_surface_corrections(&ledger, &mut consumed);
    check_chi2_and_spectro(&ledger, &mut consumed);
    check_adipls_and_fgong_pipeline(&ledger, &mut consumed);
    check_adipls_210_eigenmodes(&ledger, &mut consumed);
    check_search_def_inlist_and_extras(&ledger, &mut consumed);

    assert_eq!(
        consumed.len(),
        ledger.rows.len(),
        "must consume 100% of TSV oracle rows: missing {:?}",
        ledger
            .rows
            .iter()
            .enumerate()
            .filter(|(i, _)| !consumed.contains(i))
            .map(|(_, r)| (&r.case_id, &r.role, &r.field, &r.part))
            .collect::<Vec<_>>()
    );
}
