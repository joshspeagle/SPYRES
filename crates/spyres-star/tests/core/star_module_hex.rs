// SPDX-License-Identifier: GPL-3.0-or-later
//! Level-2 exact-hex parity harness for MESA `star/test`
//! (`#1887`; Refs `#140`).

#![allow(clippy::similar_names)]

use std::path::{Path, PathBuf};

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{DAYYER, SECYER};
use spyres_math::{math_init, with_numerics_mode, NumericsMode};
use spyres_star::io::history::{
    evaluate_star_history_row_with_ctx, parse_star_history_columns,
    MesaCellValue, DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
};
use spyres_star::io::log_reader::MesaLogTable;
use spyres_star::io::report::{
    center_avg_x_by_name, resolve_iso_slot, safe_log10, surface_avg_x_by_name,
    StepReportContext,
};
use spyres_star::state::case_staging::TempCaseStaging;
use spyres_star::{
    read_mesa_log_file, run_test_suite_case_with_extras, ExtrasDirective,
    InlistLoadOptions, StarError, StarExtras, StarLogsOptions, StarModel,
};

const SUMMARY_COLUMNS: [&str; 28] = [
    "log_max_T",
    "Teff",
    "log_LH",
    "lg_Lnuc_tot",
    "star_mass",
    "H_rich",
    "N_cntr",
    "eta_cntr",
    "time_step",
    "log_center_T",
    "log_R",
    "log_LHe",
    "lg_Lneu",
    "lg_Mdot",
    "He_core",
    "He_cntr",
    "O_cntr",
    "gam_cntr",
    "star_age",
    "log_center_Rho",
    "log_L",
    "log_LZ",
    "lg_Lphoto",
    "lg_Dsurf",
    "CO_core",
    "C_cntr",
    "Ne_cntr",
    "Si_cntr",
];

fn resolve_module_hex_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("SPYRES_MODULE_HEX_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let data = spyres_utils::resolve_spyres_data_dir();
    if let Some(parent) = data.parent() {
        let candidate = parent.join("mesa_module_hex");
        if candidate.is_dir() {
            return candidate;
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            let candidate = PathBuf::from(xdg).join("spyres/mesa_module_hex");
            if candidate.is_dir() {
                return candidate;
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/spyres/mesa_module_hex");
    }
    PathBuf::from(".cache/spyres/mesa_module_hex")
}

fn require_file(path: PathBuf, what: &str) -> Option<PathBuf> {
    if path.exists() {
        return Some(path);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "missing {what} `{}` \
         (run `spyres data fetch --include-test-inputs` \
         or set SPYRES_REQUIRE_ZERO_SKIPS=0)",
        path.display()
    );
    eprintln!(
        "SKIPPED star_module_hex: missing {what} `{}`",
        path.display()
    );
    None
}

fn parse_expected_hex_values(tsv: &str) -> Vec<(String, u64)> {
    let mut rows = Vec::new();
    for line in tsv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols[0] == "record_idx" {
            continue;
        }
        assert!(
            cols.len() >= 8,
            "unexpected TSV column count {} in `{line}`",
            cols.len()
        );
        let label = format!("{}[{}]:{}", cols[0], cols[1], cols[4]);
        let bits = u64::from_str_radix(cols[7].trim_start_matches("0x"), 16)
            .unwrap_or_else(|e| panic!("bad hex `{}`: {e}", cols[7]));
        rows.push((label, bits));
    }
    rows
}

struct HistoryHexCell {
    row_idx: usize,
    col_idx: usize,
    column: String,
    bits: u64,
}

fn parse_history_exact_hex(tsv: &str) -> Vec<HistoryHexCell> {
    let mut rows = Vec::new();
    for line in tsv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols[0] == "row_idx" {
            continue;
        }
        assert!(
            cols.len() >= 6,
            "unexpected TSV column count {} in `{line}`",
            cols.len()
        );
        let row_idx: usize = cols[0]
            .parse()
            .unwrap_or_else(|e| panic!("bad row_idx `{}`: {e}", cols[0]));
        let col_idx: usize = cols[1]
            .parse()
            .unwrap_or_else(|e| panic!("bad col_idx `{}`: {e}", cols[1]));
        let bits = u64::from_str_radix(cols[5].trim_start_matches("0x"), 16)
            .unwrap_or_else(|e| panic!("bad hex `{}`: {e}", cols[5]));
        rows.push(HistoryHexCell {
            row_idx,
            col_idx,
            column: String::from(cols[2]),
            bits,
        });
    }
    rows
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    const ABS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
    const INF_BITS: u64 = 0x7FF0_0000_0000_0000;
    let ba = a.to_bits();
    let bb = b.to_bits();
    if ba == bb {
        return 0;
    }
    if (ba & ABS_MASK) > INF_BITS || (bb & ABS_MASK) > INF_BITS {
        return u64::MAX;
    }
    let ordered = |bits: u64| -> u64 {
        if (bits >> 63) != 0 {
            !bits
        } else {
            bits | (1_u64 << 63)
        }
    };
    ordered(ba).abs_diff(ordered(bb))
}

fn eval_scaled_time_and_age(
    model: &StarModel,
    raw_age: f64,
    raw_dt: f64,
) -> (f64, f64) {
    let o = &model.controls.output;
    let mut age = raw_age;
    match o.terminal_show_age_units.trim_end() {
        "seconds" | "secs" => age *= SECYER,
        "days" => age *= DAYYER,
        _ => {}
    }
    let mut time_step = raw_dt;
    match o.terminal_show_timestep_units.trim_end() {
        "seconds" | "secs" => time_step *= SECYER,
        "days" => time_step *= DAYYER,
        _ => {}
    }
    if o.terminal_show_log_age {
        age = safe_log10(age);
    }
    if o.terminal_show_log_dt {
        time_step = safe_log10(time_step);
    }
    (age, time_step)
}

fn append_terminal_summary_values(
    model: &StarModel,
    out: &mut Vec<f64>,
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Err(StarError::InvalidInput(String::from(
            "star_module_hex: model has no zones",
        )));
    }
    let ctx = StepReportContext::compute_checked(model)?;
    let list = SUMMARY_COLUMNS.join("\n");
    let specs = parse_star_history_columns(&list, None, model)?;
    let cells = evaluate_star_history_row_with_ctx(model, &specs, &ctx)?;
    let f = |name: &str| -> f64 {
        let idx = SUMMARY_COLUMNS.iter().position(|n| *n == name).unwrap_or(0);
        cells[idx].1.as_f64()
    };

    let (age, time_step) =
        eval_scaled_time_and_age(model, f("star_age"), f("time_step"));
    let v = if model.controls.u_flag {
        model.u[0]
    } else if model.controls.v_flag {
        model.v[0]
    } else {
        0.0
    };
    let vsurf_div_csound = v / model.csound[0];
    let surface_he3 = surface_avg_x_by_name(model, "he3");
    let surface_he4 = surface_avg_x_by_name(model, "he4");
    let center_h1 = center_avg_x_by_name(model, "h1")?;
    let surface_h1 = surface_avg_x_by_name(model, "h1");

    out.extend_from_slice(&[
        f("log_max_T"),
        model.teff,
        f("log_LH"),
        f("lg_Lnuc_tot"),
        f("star_mass"),
        f("H_rich"),
        center_h1,
        f("N_cntr"),
        surface_he3 + surface_he4,
        model.eta[nz - 1],
    ]);

    let mut tmp2 = f_max_mesa(
        0.0,
        f_min_mesa(1.0, 1.0 - (surface_h1 + surface_he3 + surface_he4)),
    );
    if model.controls.initial_z < 1.0e-5 {
        tmp2 = safe_log10(tmp2);
    }
    out.extend_from_slice(&[
        time_step,
        f("log_center_T"),
        f("log_R"),
        f("log_LHe"),
        f("lg_Lneu"),
        f("lg_Mdot"),
        f("He_core"),
        f("He_cntr"),
        f("O_cntr"),
        tmp2,
        model.gam[nz - 1],
    ]);

    let has_si28 =
        resolve_iso_slot(model, "si28").is_ok_and(|(_, slot)| slot.is_some());
    let tmp3 = if has_si28 {
        f("Si_cntr")
    } else {
        let center_he3 = center_avg_x_by_name(model, "he3")?;
        let center_he4 = center_avg_x_by_name(model, "he4")?;
        1.0 - (center_h1 + center_he3 + center_he4)
    };
    out.extend_from_slice(&[
        age,
        f("log_center_Rho"),
        f("log_L"),
        f("log_LZ"),
        f("lg_Lphoto"),
        f("lg_Dsurf"),
        f("CO_core"),
        f("C_cntr"),
        f("Ne_cntr"),
        tmp3,
        vsurf_div_csound,
    ]);
    Ok(())
}

struct TerminalHexRecorder {
    values: Vec<f64>,
    final_model: Option<StarModel>,
}

impl TerminalHexRecorder {
    fn new() -> Self {
        Self {
            values: Vec::with_capacity(386),
            final_model: None,
        }
    }
}

impl StarExtras for TerminalHexRecorder {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if model.aux.step_hist.termination_code.as_deref() == Some("max_age")
            && model.controls.max_age > 0.0
            && model.star_age >= model.controls.max_age
        {
            self.values
                .extend_from_slice(&[model.star_age, model.controls.max_age]);
        }
        let ti = model.controls.output.terminal_interval;
        if usize::try_from(ti)
            .is_ok_and(|n| n > 0 && model.model_number.is_multiple_of(n))
        {
            if let Err(err) =
                append_terminal_summary_values(model, &mut self.values)
            {
                return ExtrasDirective::Error(err.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.final_model = Some(model.clone());
        Ok(())
    }
}

struct HistoryModelRecorder {
    models: Vec<StarModel>,
}

impl StarExtras for HistoryModelRecorder {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if model.aux.step_hist.need_to_update_history_now
            || model.aux.step_hist.termination_code.is_some()
        {
            self.models.push(model.clone());
        }
        ExtrasDirective::KeepGoing
    }
}

fn collect_star_test_console_values(
    inputs_dir: &Path,
) -> Result<Vec<f64>, StarError> {
    let case_dir = inputs_dir.join("star/test");
    with_numerics_mode(NumericsMode::Strict, || {
        math_init();
        let staging = TempCaseStaging::new_temp_copy(&case_dir)?;
        let hist_path = staging.staged_dir.join("_probe_history.data");
        let logs_opts =
            StarLogsOptions::from_target(&hist_path, false, true, false);
        let mut recorder = TerminalHexRecorder::new();
        run_test_suite_case_with_extras(
            &staging.staged_dir,
            true,
            None,
            false,
            logs_opts,
            InlistLoadOptions::default(),
            &mut recorder,
        )?;
        let final_model = recorder.final_model.take().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "star/test did not invoke extras_after_evolve",
            ))
        })?;
        append_terminal_summary_values(&final_model, &mut recorder.values)?;
        Ok(recorder.values)
    })
}

type HistoryRawRows = Vec<Vec<(String, MesaCellValue)>>;

fn collect_star_test_history_outputs(
    inputs_dir: &Path,
) -> Result<(MesaLogTable, HistoryRawRows), StarError> {
    let case_dir = inputs_dir.join("star/test");
    with_numerics_mode(NumericsMode::Strict, || {
        math_init();
        let staging = TempCaseStaging::new_temp_copy(&case_dir)?;
        let hist_path = staging.staged_dir.join("history.data");
        let logs_opts =
            StarLogsOptions::from_target(&hist_path, false, true, false);
        let mut recorder = HistoryModelRecorder {
            models: Vec::with_capacity(4),
        };
        run_test_suite_case_with_extras(
            &staging.staged_dir,
            true,
            None,
            false,
            logs_opts,
            InlistLoadOptions::default(),
            &mut recorder,
        )?;
        let table = read_mesa_log_file(&hist_path)?;
        let mut raw_rows = Vec::with_capacity(recorder.models.len());
        for model in &recorder.models {
            let ctx = StepReportContext::compute_checked(model)?;
            let specs = parse_star_history_columns(
                DEFAULT_STAR_HISTORY_COLUMNS_TEXT,
                None,
                model,
            )?;
            raw_rows.push(evaluate_star_history_row_with_ctx(
                model, &specs, &ctx,
            )?);
        }
        Ok((table, raw_rows))
    })
}

#[test]
fn star_test_console_outputs_match_mesa_hex_bit_for_bit() {
    let inputs_dir = spyres_utils::resolve_mesa_test_inputs_dir();
    let hex_dir = resolve_module_hex_dir();

    let Some(_inlist_path) =
        require_file(inputs_dir.join("star/test/inlist"), "star/test/inlist")
    else {
        return;
    };
    let Some(tsv_path) = require_file(
        hex_dir.join("star/exact_tested_values.tsv"),
        "star/exact_tested_values.tsv",
    ) else {
        return;
    };

    let tsv = std::fs::read_to_string(&tsv_path)
        .expect("read star/exact_tested_values.tsv");
    let expected = parse_expected_hex_values(&tsv);
    let actual = collect_star_test_console_values(&inputs_dir)
        .expect("star/test console module_hex execution");

    let mut mismatches = Vec::new();
    if expected.len() != 386 {
        mismatches.push(format!(
            "expected 386 rows in star/exact_tested_values.tsv, got {}",
            expected.len()
        ));
    }
    if actual.len() != expected.len() {
        mismatches.push(format!(
            "value count mismatch: got {}, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (idx, (&got, (label, want_bits))) in
        actual.iter().zip(expected.iter()).enumerate()
    {
        if got.to_bits() != *want_bits {
            let want = f64::from_bits(*want_bits);
            let ulp = ulp_distance(got, want);
            mismatches.push(format!(
                "idx={idx} ({label}): got {got:.17e} ({:016x}) \
                 vs want {want:.17e} ({want_bits:016x}), ulp={ulp}",
                got.to_bits()
            ));
        }
    }

    assert_eq!(
        mismatches.len(),
        0,
        "star console module_hex had {} non-0-ULP mismatches (first 10):\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn check_history_cell(
    source: &str,
    cell: &HistoryHexCell,
    got: f64,
    mismatches: &mut Vec<String>,
) {
    if got.to_bits() != cell.bits {
        let want = f64::from_bits(cell.bits);
        let ulp = ulp_distance(got, want);
        mismatches.push(format!(
            "{source} row={} col={} ({}): got {got:.17e} ({:016x}) \
             vs want {want:.17e} ({:016x}), ulp={ulp}",
            cell.row_idx,
            cell.col_idx,
            cell.column,
            got.to_bits(),
            cell.bits
        ));
    }
}

#[test]
fn star_test_history_cells_match_mesa_hex_bit_for_bit() {
    let inputs_dir = spyres_utils::resolve_mesa_test_inputs_dir();
    let hex_dir = resolve_module_hex_dir();

    let Some(_inlist_path) =
        require_file(inputs_dir.join("star/test/inlist"), "star/test/inlist")
    else {
        return;
    };
    let Some(tsv_path) = require_file(
        hex_dir.join("star/history_exact_hex.tsv"),
        "star/history_exact_hex.tsv",
    ) else {
        return;
    };

    let tsv = std::fs::read_to_string(&tsv_path)
        .expect("read star/history_exact_hex.tsv");
    let expected = parse_history_exact_hex(&tsv);
    let (table, raw_rows) = collect_star_test_history_outputs(&inputs_dir)
        .expect("star/test history module_hex execution");

    let mut mismatches = Vec::new();
    if expected.len() != 240 {
        mismatches.push(format!(
            "expected 240 cells in star/history_exact_hex.tsv, got {}",
            expected.len()
        ));
    }
    if raw_rows.len() != table.num_rows {
        mismatches.push(format!(
            "raw history rows ({}) != history.data num_rows ({})",
            raw_rows.len(),
            table.num_rows
        ));
    }
    for cell in &expected {
        let r = cell.row_idx - 1;
        let c = cell.col_idx - 1;
        let col_name = table.column_names.get(c).map(String::as_str);
        if col_name != Some(cell.column.as_str()) {
            let expected_col = &cell.column;
            mismatches.push(format!(
                "row={} col={}: header {col_name:?} != {expected_col:?}",
                cell.row_idx, cell.col_idx
            ));
            continue;
        }
        let got_file = table
            .column_values
            .get(c)
            .and_then(|v| v.get(r))
            .copied()
            .unwrap_or(f64::NAN);
        check_history_cell("history.data", cell, got_file, &mut mismatches);
        let got_raw = raw_rows
            .get(r)
            .and_then(|row| row.get(c))
            .map_or(f64::NAN, |(_, v)| v.as_f64());
        check_history_cell("raw eval", cell, got_raw, &mut mismatches);
    }

    assert_eq!(
        mismatches.len(),
        0,
        "star history module_hex had {} non-0-ULP mismatches (first 10):\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
