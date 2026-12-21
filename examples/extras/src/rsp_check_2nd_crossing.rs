// SPDX-License-Identifier: GPL-3.0-or-later
//! `rsp_check_2nd_crossing` extras handler ported from
//! `tests/case_extras/rsp_extras.py::RspCheck2ndCrossingExtras` and
//! `star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::SECDAY;
use spyres_interp1d::interpolate_vector_pm;
use spyres_math::{exp10, log10};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::rsp::build::do1_rsp_build;
use spyres_star::{
    ExtrasDirective, RspBuildOutcome, StarError, StarExtras, StarModel,
};

use crate::rsp_format::{fmt_d, fmt_list_real, fortran_e, list_directed_real};
use crate::rsp_period_limit::RspPeriodLimitExtras;

const MAX_TRACK_ROWS: usize = 9000;
const MAX_SAMPLED_POINTS: usize = 200;

/// One evolutionary-track row parsed from `x_character_ctrl(1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackRow {
    /// Model number column.
    pub model_number: i64,
    /// Stellar age column.
    pub age: f64,
    /// Effective temperature $T_{\mathrm{eff}}$ ($\mathrm{K}$).
    pub teff: f64,
    /// Luminosity $L$ ($L_\odot$).
    pub lum: f64,
}

/// Parameters controlling the 2nd-crossing instability-strip scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossingScanParams {
    /// Minimum $T_{\mathrm{eff}}$ spacing (`x_ctrl(1)`).
    pub delta_teff: f64,
    /// Red-edge anchor point 3 $\log_{10}(T_{\mathrm{eff}})$ (`x_ctrl(6)`).
    pub log_t3: f64,
    /// Red-edge anchor point 3 $\log_{10}(L / L_\odot)$ (`x_ctrl(7)`).
    pub log_l3: f64,
    /// Red-edge anchor point 4 $\log_{10}(T_{\mathrm{eff}})$ (`x_ctrl(8)`).
    pub log_t4: f64,
    /// Red-edge anchor point 4 $\log_{10}(L / L_\odot)$ (`x_ctrl(9)`).
    pub log_l4: f64,
}

impl CrossingScanParams {
    /// Extracts scan parameters from `x_ctrl` (1-based indices 1, 6, 7, 8, 9).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `x_ctrl` has fewer than 9 entries.
    pub fn from_x_ctrl(x_ctrl: &[f64]) -> Result<Self, StarError> {
        if x_ctrl.len() < 9 {
            return Err(StarError::InvalidInput(format!(
                "rsp_check_2nd_crossing: x_ctrl len {} < 9",
                x_ctrl.len()
            )));
        }
        Ok(Self {
            delta_teff: x_ctrl[0],
            log_t3: x_ctrl[5],
            log_l3: x_ctrl[6],
            log_t4: x_ctrl[7],
            log_l4: x_ctrl[8],
        })
    }

    fn red_log_t(self, log_l: f64) -> f64 {
        self.log_t4
            + (log_l - self.log_l4) * (self.log_t3 - self.log_t4)
                / (self.log_l3 - self.log_l4)
    }
}

/// `rsp_check_2nd_crossing` extras handler
/// (`star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:58-453`).
#[derive(Debug, Clone)]
pub struct RspCheck2ndCrossingExtras {
    base: RspPeriodLimitExtras,
    output_dir: Option<PathBuf>,
}

impl Default for RspCheck2ndCrossingExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl RspCheck2ndCrossingExtras {
    /// Constructs a `rsp_check_2nd_crossing` extras handler matching upstream
    /// flags (no 8 extra history columns, no `LINA` file write, no `sign_Lc`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: RspPeriodLimitExtras::new(false, false, false),
            output_dir: None,
        }
    }
}

impl StarExtras for RspCheck2ndCrossingExtras {
    fn set_output_dir(&mut self, output_dir: Option<&Path>) {
        self.output_dir = output_dir.map(Path::to_path_buf);
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        self.base.extras_finish_step(model)
    }

    fn other_rsp_build_model(
        &mut self,
        model: &mut StarModel,
        bundle: &InlistBundle,
    ) -> Result<Option<RspBuildOutcome>, StarError> {
        println!(" rsp_check_2nd_crossing");
        let work_dir = self
            .output_dir
            .as_deref()
            .unwrap_or(bundle.case_dir.as_path());
        let x_int = &model.controls.x_integer_ctrl;
        let x_char = &model.controls.x_character_ctrl;
        if x_int.len() < 5 {
            return Err(StarError::InvalidInput(format!(
                "rsp_check_2nd_crossing: x_integer_ctrl len {} < 5",
                x_int.len()
            )));
        }
        let in_name = x_char.first().map_or("", |s| s.trim());
        let in_path = bundle.case_dir.join(in_name);
        let text = fs::read_to_string(&in_path).map_err(|e| {
            StarError::IoError(format!(
                "rsp_check_2nd_crossing: failed reading '{}': {e}",
                in_path.display()
            ))
        })?;
        let rows = parse_track_rows(&text, x_int)?;
        let params = CrossingScanParams::from_x_ctrl(&model.controls.x_ctrl)?;
        let out_name = x_char.get(1).map_or("", |s| s.trim()).to_owned();
        let mut out_lines = format_report_header(model);

        let log_dir = bundle
            .case_dir
            .join(bundle.controls.output.log_directory.trim());
        let scan_result =
            scan_crossing_rows(&rows, params, &mut out_lines, |t, l, n| {
                model.apply_extras_controls_diff(
                    "extras:other_rsp_build_model",
                    |c| {
                        c.rsp_teff = t;
                        c.rsp_l = l;
                        c.rsp.nmodes = n;
                    },
                );
                do1_rsp_build(model, Some(&log_dir))?;
                let lina = model
                    .aux
                    .rsp
                    .build
                    .as_ref()
                    .and_then(|b| b.lina.as_ref())
                    .ok_or_else(|| {
                        StarError::InvalidInput(String::from(
                            "do_LINA returned no linear mode output",
                        ))
                    })?;
                let periods_days =
                    lina.periods_sec.iter().map(|&p| p / SECDAY).collect();
                Ok((periods_days, lina.growth_rates.clone()))
            });

        // Upstream writes as it scans, so flush `out_lines` even on error
        // (matching `try ... finally` in `rsp_extras.py:534-544`).
        if !out_name.is_empty() {
            let out_path = work_dir.join(&out_name);
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        StarError::IoError(format!(
                            "rsp_check_2nd_crossing: create_dir_all '{}': {e}",
                            parent.display()
                        ))
                    })?;
                }
            }
            let mut body = out_lines.join("\n");
            body.push('\n');
            fs::write(&out_path, body).map_err(|e| {
                StarError::IoError(format!(
                    "rsp_check_2nd_crossing: failed writing '{}': {e}",
                    out_path.display()
                ))
            })?;
        }

        if scan_result? {
            println!(" done rsp_check_2nd_crossing");
            if !out_name.is_empty() {
                println!(" {out_name}");
            }
            Ok(Some(RspBuildOutcome::Terminate(String::from(
                "other_rsp_build_model",
            ))))
        } else {
            // Mirrors upstream `ierr = 0` without a built model when the blue
            // edge is not found; `RspBuildOutcome` has no dedicated variant
            // for that state yet (tracked in #1833).
            Ok(None)
        }
    }
}

/// Parses evolutionary-track rows using Fortran list-directed read semantics.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if column indices are invalid, a token
/// uses unsupported list-directed syntax, or row count exceeds 9000.
pub fn parse_track_rows(
    text: &str,
    x_int: &[i64],
) -> Result<Vec<TrackRow>, StarError> {
    let skip_cols = usize::try_from(x_int[0]).map_err(|_| {
        StarError::InvalidInput(format!(
            "rsp_check_2nd_crossing: negative skip_cols {}",
            x_int[0]
        ))
    })?;
    let col = |raw: i64, name: &str| -> Result<usize, StarError> {
        let one_based = usize::try_from(raw).map_err(|_| {
            StarError::InvalidInput(format!(
                "rsp_check_2nd_crossing: invalid column {name}={raw}"
            ))
        })?;
        one_based.checked_sub(1).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "rsp_check_2nd_crossing: column {name} must be >= 1"
            ))
        })
    };
    let col_mod = col(x_int[1], "model_number")?;
    let col_age = col(x_int[2], "age")?;
    let col_log_t = col(x_int[3], "log_T")?;
    let col_log_l = col(x_int[4], "log_L")?;
    let n_cols = col_mod.max(col_age).max(col_log_t).max(col_log_l) + 1;

    let mut rows = Vec::new();
    let mut lines = text.lines().skip(skip_cols);
    let mut reading = true;
    while reading {
        let mut vals = Vec::with_capacity(n_cols);
        while reading && vals.len() < n_cols {
            let Some(raw_line) = lines.next() else {
                reading = false;
                break;
            };
            for tok in raw_line.split_whitespace() {
                if vals.len() == n_cols {
                    break;
                }
                if let Some(val) =
                    list_directed_real(tok).map_err(StarError::InvalidInput)?
                {
                    vals.push(val);
                } else {
                    reading = false;
                    break;
                }
            }
        }
        if !reading {
            break;
        }
        if rows.len() >= MAX_TRACK_ROWS {
            return Err(StarError::InvalidInput(String::from(
                "need to increase max_cnt",
            )));
        }
        #[allow(clippy::cast_possible_truncation)]
        let model_number = vals[col_mod] as i64;
        rows.push(TrackRow {
            model_number,
            age: vals[col_age],
            teff: exp10(vals[col_log_t]),
            lum: exp10(vals[col_log_l]),
        });
    }
    Ok(rows)
}

/// Formats the 9-line header written before the scan loop.
#[must_use]
pub fn format_report_header(model: &StarModel) -> Vec<String> {
    let mut cols = String::new();
    for col in [
        "model_number",
        "period(d)",
        "growth",
        "Teff",
        "L",
        "star_age",
    ] {
        let _ = write!(cols, "{col:>20}");
    }
    vec![
        format!(
            "{:>55}{}",
            "RSP_mass",
            fmt_d(model.controls.rsp_mass, 26, 16)
        ),
        format!("{:>55}{}", "RSP_X", fmt_d(model.controls.rsp_x, 26, 16)),
        format!("{:>55}{}", "RSP_Z", fmt_d(model.controls.rsp_z, 26, 16)),
        format!(
            "{:>55}{}",
            "RSP_alfam",
            fmt_d(model.controls.rsp.alfam, 26, 16)
        ),
        format!(
            "{:>55}{}",
            "RSP_alfap",
            fmt_d(model.controls.rsp.alfap, 26, 16)
        ),
        format!(
            "{:>55}{}",
            "RSP_alfat",
            fmt_d(model.controls.rsp.alfat, 26, 16)
        ),
        format!(
            "{:>55}{}",
            "RSP_gammar",
            fmt_d(model.controls.rsp.gammar, 26, 16)
        ),
        String::new(),
        cols,
    ]
}

/// Scans `rows` for the 2nd instability-strip crossing and appends report
/// lines to `out_lines`.
///
/// Returns `Ok(true)` when both red and blue edges and the offset table are
/// written (`terminate`), or `Ok(false)` when no blue edge is located.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on insufficient strip coverage, missing
/// red edge, or interpolation failure.
pub fn scan_crossing_rows(
    rows: &[TrackRow],
    params: CrossingScanParams,
    out_lines: &mut Vec<String>,
    mut eval_lina: impl FnMut(
        f64,
        f64,
        usize,
    ) -> Result<(Vec<f64>, Vec<f64>), StarError>,
) -> Result<bool, StarError> {
    let mut finished_1st = false;
    let mut in_2nd = false;
    let mut have_first = false;
    let mut just_failed = false;
    let mut num_beyond_blue = 0_usize;
    let mut prev_teff = 1.0e99_f64;
    let mut sampled: Vec<(i64, f64, f64, f64, f64, f64)> = Vec::new();

    for row in rows {
        let log_l = log10(row.lum);
        if !finished_1st {
            finished_1st = row.teff < exp10(params.red_log_t(log_l));
            prev_teff = row.teff;
            continue;
        }
        if row.teff < prev_teff {
            prev_teff = row.teff;
            continue;
        }
        let min_t = exp10(params.red_log_t(log_l));
        if row.teff < min_t - 4.0 * params.delta_teff {
            prev_teff = row.teff;
            continue;
        }
        if have_first && row.teff - params.delta_teff < prev_teff {
            continue;
        }
        println!(
            " call star_do1_rsp_build model Teff L{:12}{}{}",
            row.model_number,
            fmt_list_real(row.teff),
            fmt_list_real(row.lum),
        );
        let Ok((periods_days, growths)) = eval_lina(row.teff, row.lum, 1)
        else {
            println!(" failed in star_do1_rsp_build");
            if num_beyond_blue > 0 || just_failed {
                break;
            }
            just_failed = true;
            continue;
        };
        just_failed = false;
        let p_days = periods_days[0];
        let eta = growths[0];
        println!("            P(days)         growth");
        println!("  0  {}{}", fortran_e(p_days, 16, 5), fortran_e(eta, 16, 5));
        if !have_first && eta > 0.0 {
            println!(" failed to find red edge");
            return Err(StarError::InvalidInput(String::from(
                "failed to find red edge",
            )));
        }
        have_first = true;
        if eta > 0.0 {
            in_2nd = true;
        }
        if eta <= 0.0 && in_2nd {
            num_beyond_blue += 1;
        }
        sampled.push((
            row.model_number,
            p_days,
            eta,
            row.teff,
            row.lum,
            row.age,
        ));
        let mut line = format!("{:20}", row.model_number);
        for val in [p_days, eta, row.teff, row.lum, row.age] {
            line.push_str(&fmt_d(val, 20, 10));
        }
        out_lines.push(line);
        if num_beyond_blue == 2 || sampled.len() == MAX_SAMPLED_POINTS {
            break;
        }
        prev_teff = row.teff;
    }

    let n_pts = sampled.len();
    if n_pts == 0 || sampled[0].2 >= 0.0 || num_beyond_blue < 1 {
        let g0 = sampled.first().map_or(0.0, |r| r.2);
        println!(" {:>54}{n_pts:12}", "n");
        println!(" {:>54}{num_beyond_blue:12}", "num_beyond_blue_edge");
        println!(" {:>54}{}", "growth(1)", fmt_d(g0, 26, 16));
        return Err(StarError::InvalidInput(format!(
            "insufficient strip coverage (n={n_pts}, \
             beyond_blue={num_beyond_blue})"
        )));
    }

    let growth: Vec<f64> = sampled.iter().map(|r| r.2).collect();
    let temp: Vec<f64> = sampled.iter().map(|r| r.3).collect();
    let lum_arr: Vec<f64> = sampled.iter().map(|r| r.4).collect();

    let teff_red = find_red_edge(&growth, &temp, out_lines)?;
    let teff_blue = find_blue_edge(&growth, &temp, num_beyond_blue, out_lines)?;
    emit_both(out_lines, "");
    if teff_blue < 0.0 {
        println!(" failed to find blue edge");
        return Ok(false);
    }

    emit_offset_table(&temp, &lum_arr, teff_red, teff_blue, out_lines)?;
    Ok(true)
}

fn emit_offset_table(
    temp: &[f64],
    lum_arr: &[f64],
    teff_red: f64,
    teff_blue: f64,
    out_lines: &mut Vec<String>,
) -> Result<(), StarError> {
    emit_both(
        out_lines,
        &format!("{:>10}{:>20}{:>20}", "offset", "Teff", "L"),
    );
    let mut offset = 0.0_f64;
    loop {
        let reached_red = teff_blue - offset <= teff_red;
        let x_val = if reached_red {
            teff_red
        } else {
            teff_blue - offset
        };
        let y_val = interp_one(temp, lum_arr, x_val)?;
        #[allow(clippy::cast_possible_truncation)]
        let int_off = (teff_blue - x_val) as i64;
        emit_both(
            out_lines,
            &format!("{int_off:10}{x_val:20.10}{y_val:20.10}"),
        );
        if reached_red {
            break;
        }
        offset += 100.0;
    }
    emit_both(out_lines, "");
    Ok(())
}

fn find_red_edge(
    growth: &[f64],
    temp: &[f64],
    out_lines: &mut Vec<String>,
) -> Result<f64, StarError> {
    let mut teff_red = -1.0_f64;
    if growth[1] < 0.0 {
        for i in 3..growth.len() {
            if growth[i] > 0.0
                && growth[i - 1] > 0.0
                && growth[i - 2] < 0.0
                && growth[i - 3] < 0.0
            {
                teff_red =
                    interp_one(&growth[i - 3..=i], &temp[i - 3..=i], 0.0)?;
                emit_both(out_lines, "");
                emit_both(
                    out_lines,
                    &format!("{:>20}{teff_red:20.10}", "Teff_red_edge"),
                );
                break;
            }
        }
    } else if growth.len() > 2 && growth[2] > 0.0 {
        teff_red = interp_one(&growth[..3], &temp[..3], 0.0)?;
        emit_both(out_lines, "");
        emit_both(
            out_lines,
            &format!("{:>20}{teff_red:20.10}", "Teff_red_edge"),
        );
    }
    if teff_red < 0.0 {
        return Err(StarError::InvalidInput(String::from(
            "failed to find red edge",
        )));
    }
    Ok(teff_red)
}

fn find_blue_edge(
    growth: &[f64],
    temp: &[f64],
    num_beyond_blue: usize,
    out_lines: &mut Vec<String>,
) -> Result<f64, StarError> {
    let n_pts = growth.len();
    let mut teff_blue = -1.0_f64;
    if num_beyond_blue == 2 && n_pts >= 4 {
        for i in (0..=n_pts - 4).rev() {
            if growth[i] > 0.0
                && growth[i + 1] > 0.0
                && growth[i + 2] < 0.0
                && growth[i + 3] < 0.0
            {
                teff_blue =
                    interp_one(&growth[i..i + 4], &temp[i..i + 4], 0.0)?;
                emit_both(
                    out_lines,
                    &format!("{:>20}{teff_blue:20.10}", "Teff_blue_edge"),
                );
                break;
            }
        }
    } else if num_beyond_blue == 1
        && n_pts > 3
        && growth[n_pts - 1] < 0.0
        && growth[n_pts - 2] > 0.0
        && growth[n_pts - 3] > 0.0
    {
        teff_blue = interp_one(
            &growth[n_pts - 3..n_pts],
            &temp[n_pts - 3..n_pts],
            0.0,
        )?;
        emit_both(
            out_lines,
            &format!("{:>20}{teff_blue:20.10}", "Teff_blue_edge"),
        );
    }
    Ok(teff_blue)
}

fn interp_one(
    x_old: &[f64],
    y_old: &[f64],
    x_new: f64,
) -> Result<f64, StarError> {
    interpolate_vector_pm(x_old, y_old, &[x_new])
        .map(|v| v[0])
        .map_err(|e| {
            StarError::InvalidInput(format!(
                "rsp_check_2nd_crossing: interpolate_vector_pm failed: {e}"
            ))
        })
}

fn emit_both(out_lines: &mut Vec<String>, line: &str) {
    out_lines.push(line.to_owned());
    println!("{line}");
}
