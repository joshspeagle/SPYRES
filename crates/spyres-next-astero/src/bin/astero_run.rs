// SPDX-License-Identifier: GPL-3.0-or-later
//! CLI runner for clean-slate `from_file` asteroseismic cases (`#1472`).
//!
//! Usage:
//! `astero_run --case-dir DIR --header FILE --mesa-dir DIR --out-dir DIR [--max-steps N]`
//! (when `--max-steps` is omitted, uses the star case's `max_model_number` or no cap)

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use spyres_next_astero::driver::{
    run_astero_case, AsteroRunOptions, FreqCheckSpec,
};

fn parse_args(args: &[String]) -> Result<AsteroRunOptions, String> {
    let mut case_dir = None;
    let mut header = None;
    let mut mesa_dir = None;
    let mut out_dir = None;
    let mut max_steps = 0_u64;
    let mut check_el: Option<i32> = None;
    let mut check_order: Option<i32> = None;
    let mut check_uhz: Option<f64> = None;
    let mut check_rtol = 0.03_f64;
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args
            .get(i + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--case-dir" => case_dir = Some(PathBuf::from(val)),
            "--header" => header = Some(PathBuf::from(val)),
            "--mesa-dir" => mesa_dir = Some(PathBuf::from(val)),
            "--out-dir" => out_dir = Some(PathBuf::from(val)),
            "--max-steps" => {
                max_steps = val
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --max-steps '{val}': {e}"))?;
            }
            "--check-freq-el" => {
                check_el = Some(val.parse::<i32>().map_err(|e| {
                    format!("invalid --check-freq-el '{val}': {e}")
                })?);
            }
            "--check-freq-order" => {
                check_order = Some(val.parse::<i32>().map_err(|e| {
                    format!("invalid --check-freq-order '{val}': {e}")
                })?);
            }
            "--check-freq-uhz" => {
                check_uhz = Some(val.parse::<f64>().map_err(|e| {
                    format!("invalid --check-freq-uhz '{val}': {e}")
                })?);
            }
            "--check-freq-rtol" => {
                check_rtol = val.parse::<f64>().map_err(|e| {
                    format!("invalid --check-freq-rtol '{val}': {e}")
                })?;
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 2;
    }
    let freq_check = match (check_el, check_order, check_uhz) {
        (Some(el), Some(order), Some(expected_freq_uhz)) => {
            Some(FreqCheckSpec {
                el,
                order,
                expected_freq_uhz,
                rel_tol: check_rtol,
            })
        }
        (None, None, None) => None,
        _ => {
            return Err(
                "--check-freq-el, --check-freq-order, and --check-freq-uhz \
                 must all be supplied together"
                    .to_owned(),
            );
        }
    };
    Ok(AsteroRunOptions {
        case_dir: case_dir.ok_or("missing --case-dir")?,
        header_inlist: header.ok_or("missing --header")?,
        mesa_dir: mesa_dir.ok_or("missing --mesa-dir")?,
        out_dir: out_dir.ok_or("missing --out-dir")?,
        max_steps_per_trial: max_steps,
        mesa_ref: None,
        min_magnitude_brunt_b: 0.0,
        brunt_n2_coefficient: 1.0,
        tau: (1.0, 2.0 / 3.0),
        freq_check,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("astero_run: {e}");
            return ExitCode::from(2);
        }
    };
    match run_astero_case(&opts) {
        Ok(rep) => {
            println!("{}", rep.comparison.summary_line());
            println!(
                "trials={} total_steps={} total_retries={} output={}",
                rep.samples.len(),
                rep.total_steps,
                rep.total_retries,
                rep.output_path.display()
            );
            if let Some(fc) = rep.freq_check_result {
                println!(
                    "freq_check ok={} actual={:?} expected={:.4} rel_err={:?}",
                    fc.ok, fc.actual_freq_uhz, fc.expected_freq_uhz, fc.rel_err
                );
            }
            let fc_ok = rep.freq_check_result.is_none_or(|fc| fc.ok);
            if rep.comparison.case_stop_ok && fc_ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => {
            eprintln!("astero_run error: {e}");
            ExitCode::from(1)
        }
    }
}
