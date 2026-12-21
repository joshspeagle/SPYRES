// SPDX-License-Identifier: GPL-3.0-or-later
//! Search sample table formatting and parsing (`show_all_sample_results`,
//! `save_sample_results_to_file`, `read_samples_from_file`,
//! `astero/public/astero_def.f90:1040-1708`).

use std::fs;
use std::path::Path;

use spyres_num::SimplexOp;
use spyres_star::pulse::write::{fortran_0pe, fortran_1pe};
use spyres_star::StarError;

use crate::eval::ratios_chi2::{
    eval_frequency_ratios_with_trimming, eval_r02_obs_with_indices,
    FrequencyRatiosR010,
};
use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use crate::search::best_report::param_slot_value;
use crate::search::methods::set_param_slot;

fn parse_width_and_prec(
    fmt: &str,
    default_w: usize,
    default_d: usize,
) -> (char, bool, usize, usize) {
    let inner = fmt
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim()
        .to_ascii_lowercase();
    let (has_1p, stripped) = if let Some(s) = inner.strip_prefix("1p") {
        (true, s)
    } else if let Some(s) = inner.strip_prefix("0p") {
        (false, s)
    } else {
        (false, inner.as_str())
    };
    let (kind, rest, sci_1p) = if let Some(r) = stripped.strip_prefix("es") {
        ('e', r, true)
    } else if let Some(r) = stripped.strip_prefix("en") {
        ('e', r, true)
    } else if let Some(first) = stripped.chars().next() {
        (first, &stripped[first.len_utf8()..], has_1p)
    } else {
        ('e', "", has_1p)
    };
    let (w, d) = match rest.split_once('.') {
        Some((ws, ds)) => (
            ws.parse::<usize>().unwrap_or(default_w),
            ds.parse::<usize>().unwrap_or(default_d),
        ),
        None => (rest.parse::<usize>().unwrap_or(default_w), default_d),
    };
    (kind, sci_1p, w.max(1), d)
}

fn fmt_int_field(v: usize, fmt: &str) -> String {
    let (_, _, w, _) = parse_width_and_prec(fmt, 26, 0);
    format!("{v:>w$}")
}

fn fmt_isize_field(v: isize, fmt: &str) -> String {
    let (_, _, w, _) = parse_width_and_prec(fmt, 26, 0);
    format!("{v:>w$}")
}

fn fmt_txt_field(v: &str, fmt: &str) -> String {
    let (_, _, w, _) = parse_width_and_prec(fmt, 26, 0);
    format!("{v:>w$}")
}

fn fmt_dbl_field(v: f64, fmt: &str) -> String {
    let (kind, sci_1p, w, d) = parse_width_and_prec(fmt, 26, 16);
    match kind {
        'f' => format!("{v:>w$.d$}"),
        'g' => format!("{v:>w$.d$e}"),
        _ if sci_1p => fortran_1pe(v, w, d, None),
        _ => fortran_0pe(v, w, d, None),
    }
}

/// Indices sorting `samples` by ascending `chi2`
/// (`set_sample_index_by_chi2`, `astero/public/astero_def.f90:1029-1037`).
#[doc(hidden)]
pub fn set_sample_index_by_chi2(samples: &[AsteroSampleResult]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|&a, &b| samples[a].chi2.total_cmp(&samples[b].chi2));
    order
}

/// Writes MESA-format `show_all_sample_results` search table
/// (`astero/public/astero_def.f90:1040-1335`).
fn checked_sample_ratio_slice<'a>(
    values: &'a [f64],
    expected_len: usize,
    field: &str,
    sample_number: usize,
) -> Result<Option<&'a [f64]>, StarError> {
    // Upstream `zero_best_info` (`astero/private/astero_run_support.f90:243,
    // 517, 1036-1038, 1121-1123`) sets `best_ratios_r01/r10/r02 = 0d0` for
    // failed samples before `save_best_for_sample`, leaving empty slices as 0.0.
    if values.is_empty() {
        return Ok(None);
    }
    if values.len() < expected_len {
        return Err(StarError::InvalidInput(format!(
            "sample {sample_number} {field} length {} < expected {expected_len}",
            values.len()
        )));
    }
    Ok(Some(&values[..expected_len]))
}

/// Saves sample table to `out_path`
/// (`save_sample_results_to_file`, `astero/public/astero_def.f90:1012-1026`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if sample dimensions or formatting
/// fail, or [`StarError::IoError`] if creating or writing `out_path` fails.
pub fn save_sample_results_to_file(
    out_path: &Path,
    ctrl: &AsteroSearchControls,
    samples: &[AsteroSampleResult],
    i_total: isize,
) -> Result<(), StarError> {
    let tot = (i_total > 0).then_some(i_total as usize);
    write_search_results_table(out_path, ctrl, samples, tot)
}

pub(crate) fn write_search_results_table(
    out_path: &Path,
    ctrl: &AsteroSearchControls,
    samples: &[AsteroSampleResult],
    total_grid_points: Option<usize>,
) -> Result<(), StarError> {
    let buf = show_all_sample_results(
        ctrl,
        samples,
        total_grid_points.filter(|&t| t > 0),
        false,
    )?;

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            StarError::IoError(format!(
                "failed creating output directory '{}': {e}",
                parent.display()
            ))
        })?;
    }
    fs::write(out_path, buf).map_err(|e| {
        StarError::IoError(format!(
            "failed writing search results '{}': {e}",
            out_path.display()
        ))
    })
}

/// Formats `show_sample_header` (`astero/public/astero_def.f90:1040-1158`).
#[doc(hidden)]
pub fn show_sample_header(
    buf: &mut String,
    ctrl: &AsteroSearchControls,
    obs_ratios_n: usize,
) {
    let ifmt = &ctrl.astero_results_int_format;
    let tfmt = &ctrl.astero_results_txt_format;
    let include_seismo_cols = ctrl.weights.chi2_seismo_fraction > 0.0;
    let mut headers: Vec<String> = Vec::new();
    headers.push(String::from("sample"));
    headers.push(String::from("chi2"));
    for raw in &ctrl.param_names {
        let p = raw.trim();
        if !p.is_empty() {
            headers.push(String::from(p));
        }
    }
    headers.push(String::from("age"));
    headers.push(String::from("model_number"));
    for raw in &ctrl.constraint_names {
        let c = raw.trim();
        if !c.is_empty() {
            headers.push(String::from(c));
        }
    }
    headers.push(String::from("delta_nu"));
    headers.push(String::from("nu_max"));
    headers.push(String::from(ctrl.surf_coef1_name.trim()));
    headers.push(String::from(ctrl.surf_coef2_name.trim()));
    headers.push(String::from("chi2_seismo"));
    headers.push(String::from("chi2_spectro"));
    headers.push(String::from("nl0"));
    headers.push(String::from("nl1"));
    headers.push(String::from("nl2"));
    headers.push(String::from("nl3"));
    headers.push(String::from("ratios_n"));
    headers.push(String::from("ratios_l0_first"));
    headers.push(String::from("ratios_l1_first"));
    if include_seismo_cols {
        for l in 0..4 {
            for j in 1..=ctrl.nl[l] {
                headers.push(format!("l{l}_order_{j}"));
                headers.push(format!("l{l}_obs_{j}"));
                headers.push(format!("l{l}_obs_sigma_{j}"));
                headers.push(format!("l{l}_freq_{j}"));
                headers.push(format!("l{l}_freq_corr_{j}"));
                headers.push(format!("l{l}_inertia_{j}"));
            }
        }
        for j in 1..=obs_ratios_n {
            headers.push(format!("r01_obs_{j}"));
            headers.push(format!("r01_obs_sigmas_{j}"));
            headers.push(format!("r01_{j}"));
            headers.push(format!("r10_obs_{j}"));
            headers.push(format!("r10_obs_sigmas_{j}"));
            headers.push(format!("r10_{j}"));
        }
        if ctrl.weights.chi2_seismo_r_02_fraction > 0.0 {
            for j in 1..=ctrl.nl[0] {
                headers.push(format!("r02_obs_{j}"));
                headers.push(format!("r02_obs_sigmas_{j}"));
                headers.push(format!("r02_{j}"));
            }
        }
    }
    if ctrl.search_type.trim().eq_ignore_ascii_case("simplex") {
        headers.push(String::from("step_type"));
    }
    for i in 1..=headers.len() {
        buf.push_str(&fmt_int_field(i, ifmt));
    }
    buf.push('\n');
    for h in &headers {
        buf.push_str(&fmt_txt_field(h, tfmt));
    }
    buf.push('\n');
}

/// Formats one row matching `show1_sample_results`
/// (`astero/public/astero_def.f90:1161-1261`).
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn show1_sample_results(
    buf: &mut String,
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
    obs_r: &FrequencyRatiosR010,
    obs_r02: &[f64],
    obs_r02_sigmas: &[f64],
    stdout_only: bool,
) -> Result<(), StarError> {
    let dfmt = &ctrl.astero_results_dbl_format;
    let ifmt = &ctrl.astero_results_int_format;
    let tfmt = &ctrl.astero_results_txt_format;
    let obs_ratios_n = obs_r.n;
    let (obs_l0_first_1b, obs_l1_first_1b) = if obs_ratios_n > 0 {
        (obs_r.l0_first + 1, obs_r.l1_first + 1)
    } else {
        (0, 0)
    };
    buf.push_str(&fmt_int_field(s.sample_number, ifmt));
    buf.push_str(&fmt_dbl_field(s.chi2, dfmt));
    for raw in &ctrl.param_names {
        let pname = raw.trim();
        if !pname.is_empty() {
            let v = param_slot_value(&s.params, pname).unwrap_or(0.0);
            buf.push_str(&fmt_dbl_field(v, dfmt));
        }
    }
    buf.push_str(&fmt_dbl_field(s.age_yr, dfmt));
    buf.push_str(&fmt_int_field(s.model_number, ifmt));
    for (c_idx, raw) in ctrl.constraint_names.iter().enumerate() {
        if !raw.trim().is_empty() {
            buf.push_str(&fmt_dbl_field(s.constraint_values[c_idx], dfmt));
        }
    }
    buf.push_str(&fmt_dbl_field(s.delta_nu_uhz, dfmt));
    buf.push_str(&fmt_dbl_field(s.nu_max_uhz, dfmt));
    buf.push_str(&fmt_dbl_field(s.surf_coef1, dfmt));
    buf.push_str(&fmt_dbl_field(s.surf_coef2, dfmt));
    buf.push_str(&fmt_dbl_field(s.chi2_seismo, dfmt));
    buf.push_str(&fmt_dbl_field(s.chi2_spectro, dfmt));
    for &n in &ctrl.nl {
        buf.push_str(&fmt_int_field(n, ifmt));
    }
    buf.push_str(&fmt_int_field(obs_ratios_n, ifmt));
    buf.push_str(&fmt_int_field(obs_l0_first_1b, ifmt));
    buf.push_str(&fmt_int_field(obs_l1_first_1b, ifmt));
    if stdout_only {
        return Ok(());
    }
    if ctrl.weights.chi2_seismo_fraction > 0.0 {
        for l in 0..4 {
            for j in 0..ctrl.nl[l] {
                let ord = s.model_orders[l].get(j).copied().unwrap_or(0);
                let f_o = ctrl.freq_target[l].get(j).copied().unwrap_or(0.0);
                let f_s = ctrl.freq_sigma[l].get(j).copied().unwrap_or(0.0);
                let f_m = s.model_freqs[l].get(j).copied().unwrap_or(0.0);
                let f_c = s.model_freqs_corr[l].get(j).copied().unwrap_or(0.0);
                let ine = s.model_inertias[l].get(j).copied().unwrap_or(0.0);
                buf.push_str(&fmt_isize_field(ord, ifmt));
                buf.push_str(&fmt_dbl_field(f_o, dfmt));
                buf.push_str(&fmt_dbl_field(f_s, dfmt));
                buf.push_str(&fmt_dbl_field(f_m, dfmt));
                buf.push_str(&fmt_dbl_field(f_c, dfmt));
                buf.push_str(&fmt_dbl_field(ine, dfmt));
            }
        }
        let mod_r01 = checked_sample_ratio_slice(
            &s.model_r01,
            obs_ratios_n,
            "model_r01",
            s.sample_number,
        )?;
        let mod_r10 = checked_sample_ratio_slice(
            &s.model_r10,
            obs_ratios_n,
            "model_r10",
            s.sample_number,
        )?;
        for j in 0..obs_ratios_n {
            buf.push_str(&fmt_dbl_field(obs_r.ratios_r01[j], dfmt));
            buf.push_str(&fmt_dbl_field(obs_r.sigmas_r01[j], dfmt));
            buf.push_str(&fmt_dbl_field(mod_r01.map_or(0.0, |v| v[j]), dfmt));
            buf.push_str(&fmt_dbl_field(obs_r.ratios_r10[j], dfmt));
            buf.push_str(&fmt_dbl_field(obs_r.sigmas_r10[j], dfmt));
            buf.push_str(&fmt_dbl_field(mod_r10.map_or(0.0, |v| v[j]), dfmt));
        }
        if ctrl.weights.chi2_seismo_r_02_fraction > 0.0 {
            let mod_r02 = checked_sample_ratio_slice(
                &s.model_r02,
                ctrl.nl[0],
                "model_r02",
                s.sample_number,
            )?;
            for j in 0..ctrl.nl[0] {
                buf.push_str(&fmt_dbl_field(obs_r02[j], dfmt));
                buf.push_str(&fmt_dbl_field(obs_r02_sigmas[j], dfmt));
                buf.push_str(&fmt_dbl_field(
                    mod_r02.map_or(0.0, |v| v[j]),
                    dfmt,
                ));
            }
        }
    }
    if ctrl.search_type.trim().eq_ignore_ascii_case("simplex") {
        let label = s.op_code.map_or("", SimplexOp::info_str);
        buf.push_str(&fmt_txt_field(label, tfmt));
    }
    buf.push('\n');
    Ok(())
}

/// Formats `show_all_sample_results`
/// (`astero/public/astero_def.f90:1264-1335`).
#[doc(hidden)]
pub fn show_all_sample_results(
    ctrl: &AsteroSearchControls,
    samples: &[AsteroSampleResult],
    total_grid_points: Option<usize>,
    stdout_only: bool,
) -> Result<String, StarError> {
    let order = set_sample_index_by_chi2(samples);
    let ifmt = &ctrl.astero_results_int_format;
    let tfmt = &ctrl.astero_results_txt_format;

    let mut meta: Vec<(&str, String)> = Vec::new();
    meta.push(("samples", fmt_int_field(samples.len(), ifmt)));
    if let Some(tot) = total_grid_points {
        if tot > 0 {
            meta.push(("total", fmt_int_field(tot, ifmt)));
        }
    }
    // `version_number`, `compiler_name`, `compiler_version_name`,
    // `mesasdk_version_name`, `math_backend` and `date`
    // (`astero_def.f90:1281-1286`): the values every SPYRES log header
    // carries (`spyres_star::header_provenance`), with the MESA release as
    // `version_number`.
    let q = |v: &str| fmt_txt_field(&format!("\"{v}\""), tfmt);
    meta.push(("version_number", q(spyres_star::MESA_REF_VERSION_NUMBER)));
    for (name, value) in spyres_star::header_provenance() {
        meta.push((name, q(value)));
    }
    meta.push((
        "search_type",
        fmt_txt_field(&format!("\"{}\"", ctrl.search_type.trim()), tfmt),
    ));

    let mut buf = String::new();
    for line_idx in 0..3 {
        for (col_idx, (name, val)) in meta.iter().enumerate() {
            match line_idx {
                0 => buf.push_str(&fmt_int_field(col_idx + 1, ifmt)),
                1 => buf.push_str(&fmt_txt_field(name, tfmt)),
                _ => buf.push_str(val),
            }
        }
        buf.push('\n');
    }
    buf.push('\n');

    let obs_r = if ctrl.nl[0] > 0
        && (ctrl.weights.chi2_seismo_r_010_fraction > 0.0
            || ctrl.weights.chi2_seismo_r_02_fraction > 0.0)
    {
        eval_frequency_ratios_with_trimming(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            ctrl.delta_nu,
            true,
            0,
            0,
            0,
        )?
    } else {
        FrequencyRatiosR010::default()
    };
    let mut obs_r02 = vec![f64::NAN; ctrl.nl[0]];
    let mut obs_r02_sigmas = vec![0.0_f64; ctrl.nl[0]];
    if ctrl.nl[0] > 0 && ctrl.weights.chi2_seismo_r_02_fraction > 0.0 {
        let obs_r2 = eval_r02_obs_with_indices(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            &ctrl.freq_target[2],
            &ctrl.freq_sigma[2],
            obs_r.n,
            obs_r.l0_first,
            obs_r.l1_first,
        );
        for (k, (&r, &s)) in
            obs_r2.ratios_r02.iter().zip(&obs_r2.sigmas_r02).enumerate()
        {
            if k < ctrl.nl[0] {
                obs_r02[k] = r;
                obs_r02_sigmas[k] = s;
            }
        }
    }

    show_sample_header(&mut buf, ctrl, obs_r.n);
    for &idx in &order {
        show1_sample_results(
            &mut buf,
            ctrl,
            &samples[idx],
            &obs_r,
            &obs_r02,
            &obs_r02_sigmas,
            stdout_only,
        )?;
    }
    Ok(buf)
}

/// Row parsed by [`read_samples_from_file`]
/// (`astero/public/astero_def.f90:1585-1707`).
///
/// Upstream `read1_sample_from_file` (`:1596-1606`) omits reading
/// `sample_chi2(i)`, leaving the pointer allocated by `realloc_double`
/// (`astero_def.f90:750`, `utils/public/utils_lib.f90:142-158`) uninitialized
/// (`#1389`, `#169`). Accordingly, [`Self::chi2`] is always `None` when
/// returned by [`read_samples_from_file`], never a synthesized `f64`.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct AsteroSampleFileRow {
    /// 1-based sample number read from column 1.
    pub sample_number: usize,
    /// Total chi-squared; always `None` from [`read_samples_from_file`] (`#1389`).
    pub chi2: Option<f64>,
    /// Active parameter values overlaid onto `ctrl.first_params()`.
    pub params: AsteroParamSet,
    /// Stellar model number.
    pub model_number: usize,
    /// Stellar age (years).
    pub age_yr: f64,
    /// Active spectroscopic constraint values.
    pub constraint_values: [f64; MAX_CONSTRAINTS],
    /// Large frequency separation (microHz).
    pub delta_nu_uhz: f64,
    /// Frequency of maximum oscillation power (microHz).
    pub nu_max_uhz: f64,
    /// Kjeldsen surface-correction coefficient `a_div_r` (or `-1.0`).
    pub a_div_r: f64,
    /// Kjeldsen surface-correction exponent `r` (or `-1.0`).
    pub correction_r: f64,
    /// Seismic chi-squared component.
    pub chi2_seismo: f64,
    /// Spectroscopic chi-squared component.
    pub chi2_spectro: f64,
    /// Uncorrected model frequencies by degree `l = 0..=3` (microHz).
    pub model_freqs: [Vec<f64>; 4],
    /// Surface-corrected model frequencies by degree `l = 0..=3` (microHz).
    pub model_freqs_corr: [Vec<f64>; 4],
    /// Mode inertias by degree `l = 0..=3`.
    pub model_inertias: [Vec<f64>; 4],
    /// Radial orders by degree `l = 0..=3`.
    pub model_orders: [Vec<isize>; 4],
    /// First surface-correction coefficient.
    pub surf_coef1: f64,
    /// Second surface-correction coefficient.
    pub surf_coef2: f64,
    /// Number of separation-ratio points.
    pub ratios_n: usize,
    /// 0-based start index of `l = 0` modes in `r010`.
    pub ratios_l0_first: usize,
    /// 0-based start index of `l = 1` modes in `r010`.
    pub ratios_l1_first: usize,
    /// Observed `r01` ratios.
    pub obs_r01: Vec<f64>,
    /// Observed `r01` uncertainties.
    pub obs_r01_sigmas: Vec<f64>,
    /// Model `r01` ratios.
    pub model_r01: Vec<f64>,
    /// Observed `r10` ratios.
    pub obs_r10: Vec<f64>,
    /// Observed `r10` uncertainties.
    pub obs_r10_sigmas: Vec<f64>,
    /// Model `r10` ratios.
    pub model_r10: Vec<f64>,
    /// Observed `r02` ratios.
    pub obs_r02: Vec<f64>,
    /// Observed `r02` uncertainties.
    pub obs_r02_sigmas: Vec<f64>,
    /// Model `r02` ratios.
    pub model_r02: Vec<f64>,
    /// Simplex operation label, if present.
    pub op_code: Option<SimplexOp>,
}

/// Reads MESA-format sample results from file for `restart_scan_grid_from_file`
/// and `restart_simplex_from_file` (`astero/public/astero_def.f90:1506-1708`).
///
/// Mirrors upstream `read1_sample_from_file` (`:1596-1628`), which omits
/// `sample_chi2(i)` between `sample_number` and `sample_param(k, i)`
/// (`#1389`, `#169`). Self-written tables from `show1_sample_results` shift
/// left by one column and fail integer parsing at `model_number`
/// (matching gfortran `iostat = 5010` in
/// `benchmarks/fortran_mesa/astero_r2_oracles/mesa_26_4_1_astero_r2_oracles.tsv:804`);
/// `chi2`-omitted tables parse cleanly with `chi2: None`.
#[doc(hidden)]
pub fn read_samples_from_file(
    path: &Path,
    ctrl: &AsteroSearchControls,
) -> Result<Vec<AsteroSampleFileRow>, StarError> {
    let text = fs::read_to_string(path).map_err(|e| {
        StarError::IoError(format!(
            "failed reading samples file '{}': {e}",
            path.display()
        ))
    })?;
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 6 {
        return Err(StarError::InvalidInput(format!(
            "samples file '{}' has fewer than 6 header lines",
            path.display()
        )));
    }
    let num_samples: usize = lines[2]
        .split_whitespace()
        .next()
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "missing sample count on line 3 of '{}'",
                path.display()
            ))
        })?
        .parse()
        .map_err(|e| {
            StarError::InvalidInput(format!(
                "invalid sample count on line 3 of '{}': {e}",
                path.display()
            ))
        })?;

    let (_, _, iw, _) =
        parse_width_and_prec(&ctrl.astero_results_int_format, 26, 0);
    let (_, _, dw, _) =
        parse_width_and_prec(&ctrl.astero_results_dbl_format, 26, 16);

    let active_param_names: Vec<&str> = ctrl
        .param_names
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let active_constraint_indices: Vec<usize> = ctrl
        .constraint_names
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (!s.trim().is_empty()).then_some(i))
        .collect();

    let parse_f64_tok = |s: &str, col_name: &str| -> Result<f64, StarError> {
        let norm = s.trim().replace(['D', 'd'], "E");
        norm.parse::<f64>().map_err(|e| {
            StarError::InvalidInput(format!(
                "failed parsing float '{s}' for {col_name} in '{}': {e}",
                path.display()
            ))
        })
    };

    let mut samples = Vec::with_capacity(num_samples);
    for (row_idx, raw_line) in
        lines.iter().skip(6).take(num_samples).enumerate()
    {
        let toks = split_sample_row_tokens(
            raw_line,
            iw,
            dw,
            active_param_names.len(),
            active_constraint_indices.len(),
        )?;
        let mut cursor = 0usize;
        let next_tok = |c: &mut usize| -> Result<&str, StarError> {
            let t = toks.get(*c).ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "truncated sample row {} in '{}'",
                    row_idx + 1,
                    path.display()
                ))
            })?;
            *c += 1;
            Ok(t.as_str())
        };
        let sample_number: usize =
            next_tok(&mut cursor)?.parse().map_err(|e| {
                StarError::InvalidInput(format!(
                    "invalid sample_number in '{}': {e}",
                    path.display()
                ))
            })?;
        let parse_usize_tok = |tok: &str,
                               col_name: &str|
         -> Result<usize, StarError> {
            tok.parse::<usize>().map_err(|e| {
                    StarError::InvalidInput(format!(
                        "failed parsing integer '{tok}' for {col_name} in '{}': {e}",
                        path.display()
                    ))
                })
        };
        let parse_isize_tok = |tok: &str,
                               col_name: &str|
         -> Result<isize, StarError> {
            tok.parse::<isize>().map_err(|e| {
                    StarError::InvalidInput(format!(
                        "failed parsing signed integer '{tok}' for {col_name} in '{}': {e}",
                        path.display()
                    ))
                })
        };
        // Upstream `read1_sample_from_file` (`astero/public/astero_def.f90:1596-1606`,
        // #1389, #169) omits reading `sample_chi2(i)` before `sample_param(k, i)`.
        // Self-written `show1_sample_results` files therefore shift subsequent
        // columns left by one and fail integer parsing on `model_number`
        // (matching gfortran `iostat = 5010`). On `chi2`-omitted rows,
        // `sample_chi2(i)` stays uninitialized in `realloc_double`
        // (`astero_def.f90:750`, `utils/public/utils_lib.f90:142-158`), so we
        // represent it as `chi2: None`.
        let mut params = ctrl.first_params();
        for pname in &active_param_names {
            let val = parse_f64_tok(next_tok(&mut cursor)?, pname)?;
            set_param_slot(&mut params, pname, val);
        }
        let age_yr = parse_f64_tok(next_tok(&mut cursor)?, "age")?;
        let model_number: usize =
            next_tok(&mut cursor)?.parse().map_err(|e| {
                StarError::InvalidInput(format!(
                    "invalid model_number in '{}': {e}",
                    path.display()
                ))
            })?;
        let mut constraint_values = [0.0_f64; MAX_CONSTRAINTS];
        for &ci in &active_constraint_indices {
            constraint_values[ci] =
                parse_f64_tok(next_tok(&mut cursor)?, "constraint")?;
        }
        let delta_nu_uhz = parse_f64_tok(next_tok(&mut cursor)?, "delta_nu")?;
        let nu_max_uhz = parse_f64_tok(next_tok(&mut cursor)?, "nu_max")?;
        let surf_coef1 = parse_f64_tok(next_tok(&mut cursor)?, "surf_coef1")?;
        let surf_coef2 = parse_f64_tok(next_tok(&mut cursor)?, "surf_coef2")?;
        let chi2_seismo = parse_f64_tok(next_tok(&mut cursor)?, "chi2_seismo")?;
        let chi2_spectro =
            parse_f64_tok(next_tok(&mut cursor)?, "chi2_spectro")?;
        let mut nl_row = [0usize; 4];
        for (l, slot) in nl_row.iter_mut().enumerate() {
            let tok = next_tok(&mut cursor)?;
            *slot = parse_usize_tok(tok, &format!("nl{l}"))?;
        }
        let ratios_n = parse_usize_tok(next_tok(&mut cursor)?, "ratios_n")?;
        let ratios_l0_first_raw =
            parse_usize_tok(next_tok(&mut cursor)?, "ratios_l0_first")?;
        let ratios_l1_first_raw =
            parse_usize_tok(next_tok(&mut cursor)?, "ratios_l1_first")?;
        let (ratios_l0_first, ratios_l1_first) = if ratios_n > 0 {
            (
                ratios_l0_first_raw.saturating_sub(1),
                ratios_l1_first_raw.saturating_sub(1),
            )
        } else {
            (ratios_l0_first_raw, ratios_l1_first_raw)
        };

        let mut model_freqs: [Vec<f64>; 4] = Default::default();
        let mut model_freqs_corr: [Vec<f64>; 4] = Default::default();
        let mut model_inertias: [Vec<f64>; 4] = Default::default();
        let mut model_orders: [Vec<isize>; 4] = Default::default();
        let mut obs_r01 = Vec::new();
        let mut obs_r01_sigmas = Vec::new();
        let mut model_r01 = Vec::new();
        let mut obs_r10 = Vec::new();
        let mut obs_r10_sigmas = Vec::new();
        let mut model_r10 = Vec::new();
        let mut obs_r02 = Vec::new();
        let mut obs_r02_sigmas = Vec::new();
        let mut model_r02 = Vec::new();
        if ctrl.weights.chi2_seismo_fraction > 0.0
            && cursor + 6 * nl_row.iter().sum::<usize>() <= toks.len()
        {
            for l in 0..4 {
                for _ in 0..nl_row[l] {
                    let ord = parse_isize_tok(next_tok(&mut cursor)?, "order")?;
                    let _f_obs = parse_f64_tok(next_tok(&mut cursor)?, "obs")?;
                    let _f_sig = parse_f64_tok(next_tok(&mut cursor)?, "sig")?;
                    let f_m = parse_f64_tok(next_tok(&mut cursor)?, "freq")?;
                    let f_c =
                        parse_f64_tok(next_tok(&mut cursor)?, "freq_corr")?;
                    let ine = parse_f64_tok(next_tok(&mut cursor)?, "inertia")?;
                    model_orders[l].push(ord);
                    model_freqs[l].push(f_m);
                    model_freqs_corr[l].push(f_c);
                    model_inertias[l].push(ine);
                }
            }
            if cursor + 6 * ratios_n <= toks.len() {
                for _ in 0..ratios_n {
                    obs_r01.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r01_obs",
                    )?);
                    obs_r01_sigmas.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r01_obs_sigmas",
                    )?);
                    model_r01
                        .push(parse_f64_tok(next_tok(&mut cursor)?, "r01")?);
                    obs_r10.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r10_obs",
                    )?);
                    obs_r10_sigmas.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r10_obs_sigmas",
                    )?);
                    model_r10
                        .push(parse_f64_tok(next_tok(&mut cursor)?, "r10")?);
                }
            }
            if ctrl.weights.chi2_seismo_r_02_fraction > 0.0
                && cursor + 3 * nl_row[0] <= toks.len()
            {
                for _ in 0..nl_row[0] {
                    obs_r02.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r02_obs",
                    )?);
                    obs_r02_sigmas.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r02_obs_sigmas",
                    )?);
                    model_r02
                        .push(parse_f64_tok(next_tok(&mut cursor)?, "r02")?);
                }
            }
        }
        let op_code = if ctrl.search_type.trim().eq_ignore_ascii_case("simplex")
        {
            next_tok(&mut cursor)
                .ok()
                .and_then(SimplexOp::from_info_str)
        } else {
            None
        };
        samples.push(AsteroSampleFileRow {
            sample_number,
            chi2: None,
            params,
            model_number,
            age_yr,
            constraint_values,
            delta_nu_uhz,
            nu_max_uhz,
            a_div_r: if ctrl.correction_scheme.eq_ignore_ascii_case("kjeldsen")
            {
                surf_coef1
            } else {
                -1.0
            },
            correction_r: if ctrl
                .correction_scheme
                .eq_ignore_ascii_case("kjeldsen")
            {
                surf_coef2
            } else {
                -1.0
            },
            chi2_seismo,
            chi2_spectro,
            model_freqs,
            model_freqs_corr,
            model_inertias,
            model_orders,
            surf_coef1,
            surf_coef2,
            ratios_n,
            ratios_l0_first,
            ratios_l1_first,
            obs_r01,
            obs_r01_sigmas,
            model_r01,
            obs_r10,
            obs_r10_sigmas,
            model_r10,
            obs_r02,
            obs_r02_sigmas,
            model_r02,
            op_code,
        });
    }
    if samples.len() != num_samples {
        return Err(StarError::InvalidInput(format!(
            "expected {num_samples} samples in '{}', parsed {}",
            path.display(),
            samples.len()
        )));
    }
    Ok(samples)
}

fn split_sample_row_tokens(
    line: &str,
    iw: usize,
    dw: usize,
    n_params: usize,
    n_constraints: usize,
) -> Result<Vec<String>, StarError> {
    let ws: Vec<String> = line.split_whitespace().map(str::to_string).collect();
    let min_cols = 16 + n_params + n_constraints;
    if ws.len() >= min_cols {
        return Ok(ws);
    }
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0usize;
    let take = |pos: &mut usize, w: usize, out: &mut Vec<String>| -> bool {
        if *pos + w > bytes.len() {
            return false;
        }
        let s = String::from_utf8_lossy(&bytes[*pos..*pos + w])
            .trim()
            .to_string();
        *pos += w;
        out.push(s);
        true
    };
    // Upstream `read1_sample_from_file` omits `sample_chi2(i)` after
    // `sample_number` (`astero/public/astero_def.f90:1596-1606`, #1389).
    if !take(&mut pos, iw, &mut out) {
        return Err(StarError::InvalidInput(String::from(
            "unable to parse sample results row",
        )));
    }
    for _ in 0..n_params {
        let _ = take(&mut pos, dw, &mut out);
    }
    let _ = take(&mut pos, dw, &mut out);
    let _ = take(&mut pos, iw, &mut out);
    for _ in 0..n_constraints {
        let _ = take(&mut pos, dw, &mut out);
    }
    for _ in 0..6 {
        let _ = take(&mut pos, dw, &mut out);
    }
    for _ in 0..7 {
        let _ = take(&mut pos, iw, &mut out);
    }
    Ok(out)
}
