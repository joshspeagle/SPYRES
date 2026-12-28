// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hook for `rsp_check_2nd_crossing` (`use_other_rsp_build_model`,
//! `src/run_star_extras.f90:57-336` at MESA `26.4.1`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, OtherDecl, OtherUse, StarHooks,
};

use crate::CaseValues;

const SEC_PER_DAY: f64 = 86_400.0;
const MAX_SCAN_POINTS: usize = 200;

const RSP_CHECK_2ND_CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:87, 401",
    },
    ControlDecl {
        name: "x_ctrl(2)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:89",
    },
    ControlDecl {
        name: "x_ctrl(3)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:90",
    },
    ControlDecl {
        name: "x_ctrl(4)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:91",
    },
    ControlDecl {
        name: "x_ctrl(5)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:92",
    },
    ControlDecl {
        name: "x_ctrl(6)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:93",
    },
    ControlDecl {
        name: "x_ctrl(7)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:94",
    },
    ControlDecl {
        name: "x_ctrl(8)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:95",
    },
    ControlDecl {
        name: "x_ctrl(9)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:96",
    },
    ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:98, 396, 397",
    },
    ControlDecl {
        name: "x_integer_ctrl(2)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:99",
    },
    ControlDecl {
        name: "x_integer_ctrl(3)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:100",
    },
    ControlDecl {
        name: "x_integer_ctrl(4)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:101",
    },
    ControlDecl {
        name: "x_integer_ctrl(5)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:102",
    },
    ControlDecl {
        name: "x_character_ctrl(1)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:111, 113",
    },
    ControlDecl {
        name: "x_character_ctrl(2)",
        usage: ControlUse::Hook("rsp_build_model"),
        reads: "src/run_star_extras.f90:135, 137, 353",
    },
];

const RSP_CHECK_2ND_OTHER: &[OtherDecl] = &[OtherDecl {
    name: "use_other_rsp_build_model",
    usage: OtherUse::Hook("rsp_build_model"),
    reads: "src/run_star_extras.f90:53, 57-336",
}];

/// Declaration for `star/test_suite/rsp_check_2nd_crossing`.
pub const RSP_CHECK_2ND_DECL: Declaration = Declaration {
    extras_sha256:
        "3e38a870bbdc5a942c8b84fd323c6a788cc3fe7052e61401c8d32cda896cdd45",
    controls: RSP_CHECK_2ND_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: RSP_CHECK_2ND_OTHER,
    not_written: &[],
};

fn parse_fortran_f64(raw: &str, name: &str) -> Result<f64, String> {
    let norm = raw.trim().replace(['d', 'D'], "e");
    norm.parse::<f64>()
        .map_err(|e| format!("rsp_check_2nd_crossing: bad {name}={raw:?}: {e}"))
}

fn parse_usize(raw: &str, name: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|e| format!("rsp_check_2nd_crossing: bad {name}={raw:?}: {e}"))
}

fn unquote(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c| c == '\'' || c == '"')
        .to_owned()
}

fn opt_f64(
    values: &dyn CaseValues,
    name: &str,
    default: f64,
) -> Result<f64, String> {
    match values.value(name) {
        Some(raw) => parse_fortran_f64(&raw, name),
        None => Ok(default),
    }
}

fn opt_usize(
    values: &dyn CaseValues,
    name: &str,
    default: usize,
) -> Result<usize, String> {
    match values.value(name) {
        Some(raw) => parse_usize(&raw, name),
        None => Ok(default),
    }
}

/// Hook implementation for `rsp_check_2nd_crossing`.
#[derive(Debug, Clone)]
pub struct RspCheck2ndCrossing {
    delta_teff: f64,
    #[allow(dead_code)]
    log_t1: f64,
    #[allow(dead_code)]
    log_l1: f64,
    #[allow(dead_code)]
    log_t2: f64,
    #[allow(dead_code)]
    log_l2: f64,
    log_t3: f64,
    log_l3: f64,
    log_t4: f64,
    log_l4: f64,
    skip_lines: usize,
    col_model_number: usize,
    col_star_age: usize,
    col_log_teff: usize,
    col_log_l: usize,
    history_path: String,
    output_path: String,
}

impl RspCheck2ndCrossing {
    /// Parses `x_ctrl(1..=9)`, `x_integer_ctrl(1..=5)`, and
    /// `x_character_ctrl(1..=2)` from intake `values`.
    ///
    /// # Errors
    /// Returns an error if a supplied entry cannot be parsed.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        Ok(Self {
            delta_teff: opt_f64(values, "x_ctrl(1)", 100.0)?,
            log_t1: opt_f64(values, "x_ctrl(2)", 3.76)?,
            log_l1: opt_f64(values, "x_ctrl(3)", 4.5)?,
            log_t2: opt_f64(values, "x_ctrl(4)", 3.83)?,
            log_l2: opt_f64(values, "x_ctrl(5)", 2.4)?,
            log_t3: opt_f64(values, "x_ctrl(6)", 3.65)?,
            log_l3: opt_f64(values, "x_ctrl(7)", 4.5)?,
            log_t4: opt_f64(values, "x_ctrl(8)", 3.77)?,
            log_l4: opt_f64(values, "x_ctrl(9)", 2.4)?,
            skip_lines: opt_usize(values, "x_integer_ctrl(1)", 6)?,
            col_model_number: opt_usize(values, "x_integer_ctrl(2)", 1)?,
            col_star_age: opt_usize(values, "x_integer_ctrl(3)", 2)?,
            col_log_teff: opt_usize(values, "x_integer_ctrl(4)", 4)?,
            col_log_l: opt_usize(values, "x_integer_ctrl(5)", 5)?,
            history_path: values.value("x_character_ctrl(1)").map_or_else(
                || "history_logs/history_7M.data".to_owned(),
                |s| unquote(&s),
            ),
            output_path: values.value("x_character_ctrl(2)").map_or_else(
                || "7B_2nd_crossing.data".to_owned(),
                |s| unquote(&s),
            ),
        })
    }

    fn red_log_t(&self, log_l: f64) -> f64 {
        self.log_t4
            + (log_l - self.log_l4) * (self.log_t3 - self.log_t4)
                / (self.log_l3 - self.log_l4)
    }

    #[allow(clippy::disallowed_methods)]
    fn read_history(
        &self,
        path: &Path,
    ) -> Result<Vec<(i64, f64, f64, f64)>, String> {
        let text = fs::read_to_string(path).map_err(|e| {
            format!(
                "failed to open history data file '{}': {e}",
                path.display()
            )
        })?;
        let max_col = self
            .col_model_number
            .max(self.col_star_age)
            .max(self.col_log_teff)
            .max(self.col_log_l);
        if max_col == 0
            || self.col_model_number == 0
            || self.col_star_age == 0
            || self.col_log_teff == 0
            || self.col_log_l == 0
        {
            return Err("history column indices must be >= 1".to_owned());
        }
        let mut rows = Vec::new();
        for line in text.lines().skip(self.skip_lines) {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() < max_col {
                break;
            }
            let Ok(m_raw) = parse_fortran_f64(
                toks[self.col_model_number - 1],
                "model_number",
            ) else {
                break;
            };
            let Ok(age) =
                parse_fortran_f64(toks[self.col_star_age - 1], "star_age")
            else {
                break;
            };
            let Ok(log_t) =
                parse_fortran_f64(toks[self.col_log_teff - 1], "log_Teff")
            else {
                break;
            };
            let Ok(log_l) =
                parse_fortran_f64(toks[self.col_log_l - 1], "log_L")
            else {
                break;
            };
            #[allow(clippy::cast_possible_truncation)]
            rows.push((
                m_raw as i64,
                age,
                10.0_f64.powf(log_t),
                10.0_f64.powf(log_l),
            ));
        }
        Ok(rows)
    }
}

/// Evaluates Steffen (1990) piecewise monotone cubic Hermite interpolation
/// at `xq` over strictly monotone `xs` (ascending or descending), matching
/// MESA's `interp_1d_pm` (`interpolate_vector_pm` and `interp_pm`).
///
/// # Errors
/// Returns an error if `xs.len() != ys.len()`, `xs.len() < 2`, or `xs` is not
/// strictly monotone.
pub fn pchip_eval(xs: &[f64], ys: &[f64], xq: f64) -> Result<f64, String> {
    let n = xs.len();
    if n != ys.len() || n < 2 {
        return Err(format!(
            "pchip_eval: need matching slices of len >= 2, got {} and {}",
            xs.len(),
            ys.len()
        ));
    }
    let ascending = xs[n - 1] > xs[0];
    let (x, y): (Vec<f64>, Vec<f64>) = if ascending {
        (xs.to_vec(), ys.to_vec())
    } else {
        (
            xs.iter().copied().rev().collect(),
            ys.iter().copied().rev().collect(),
        )
    };
    let mut h = Vec::with_capacity(n - 1);
    let mut s = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let hi = x[i + 1] - x[i];
        if !(hi > 0.0 && hi.is_finite()) {
            return Err(format!(
                "pchip_eval: x is not strictly monotone at index {i} ({} -> {})",
                x[i],
                x[i + 1]
            ));
        }
        h.push(hi);
        s.push((y[i + 1] - y[i]) / hi);
    }
    let mut d = vec![0.0_f64; n];
    if n == 2 {
        d[0] = s[0];
        d[1] = s[0];
    } else {
        d[0] = end_slope(h[0], h[1], s[0], s[1]);
        d[n - 1] = end_slope(h[n - 2], h[n - 3], s[n - 2], s[n - 3]);
        for i in 1..(n - 1) {
            if s[i - 1] * s[i] > 0.0 {
                let p = (s[i - 1] * h[i] + s[i] * h[i - 1]) / (h[i - 1] + h[i]);
                let lim = (2.0 * s[i - 1].abs()).min(2.0 * s[i].abs());
                d[i] = s[i].signum() * p.abs().min(lim);
            }
        }
    }
    let idx = if xq <= x[0] {
        0
    } else if xq >= x[n - 1] {
        n - 2
    } else {
        let mut lo = 0_usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if x[mid] <= xq {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let dx = xq - x[idx];
    let hi = h[idx];
    let c2 = (3.0 * s[idx] - 2.0 * d[idx] - d[idx + 1]) / hi;
    let c3 = (d[idx] + d[idx + 1] - 2.0 * s[idx]) / (hi * hi);
    Ok(y[idx] + dx * (d[idx] + dx * (c2 + dx * c3)))
}

fn end_slope(h0: f64, h1: f64, s0: f64, s1: f64) -> f64 {
    let mut d0 = ((2.0 * h0 + h1) * s0 - h0 * s1) / (h0 + h1);
    if d0 * s0 <= 0.0 {
        d0 = 0.0;
    } else if s0 * s1 < 0.0 && d0.abs() > 2.0 * s0.abs() {
        d0 = 2.0 * s0;
    }
    d0
}

fn find_red_edge(growth: &[f64], temp: &[f64]) -> Result<f64, String> {
    let n = growth.len();
    if n >= 2 && growth[1] < 0.0 {
        for i in 3..n {
            if growth[i] > 0.0
                && growth[i - 1] > 0.0
                && growth[i - 2] < 0.0
                && growth[i - 3] < 0.0
            {
                return pchip_eval(
                    &growth[(i - 3)..=i],
                    &temp[(i - 3)..=i],
                    0.0,
                );
            }
        }
    } else if n >= 3 && growth[2] > 0.0 {
        return pchip_eval(&growth[0..3], &temp[0..3], 0.0);
    }
    Err("failed to find red edge".to_owned())
}

fn find_blue_edge(
    growth: &[f64],
    temp: &[f64],
    num_beyond_blue_edge: usize,
) -> Result<f64, String> {
    let n = growth.len();
    if num_beyond_blue_edge == 2 && n >= 4 {
        for i in (0..=(n - 4)).rev() {
            if growth[i] > 0.0
                && growth[i + 1] > 0.0
                && growth[i + 2] < 0.0
                && growth[i + 3] < 0.0
            {
                return pchip_eval(
                    &growth[i..=(i + 3)],
                    &temp[i..=(i + 3)],
                    0.0,
                );
            }
        }
    } else if num_beyond_blue_edge == 1
        && n > 3
        && growth[n - 1] < 0.0
        && growth[n - 2] > 0.0
        && growth[n - 3] > 0.0
    {
        return pchip_eval(&growth[(n - 3)..n], &temp[(n - 3)..n], 0.0);
    }
    Err("failed to find blue edge".to_owned())
}

fn fmt_d20_10(val: f64) -> String {
    let raw = format!("{val:.10e}");
    let Some((mant, exp_part)) = raw.split_once('e') else {
        return format!("{val:>20}");
    };
    let exp_val: i32 = exp_part.parse().unwrap_or(0);
    format!("{mant:>15}D{exp_val:+03}")
}

fn resolve_input(case_dir: Option<&Path>, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else if let Some(dir) = case_dir {
        dir.join(p)
    } else {
        p
    }
}

impl StarHooks for RspCheck2ndCrossing {
    fn declaration(&self) -> &Declaration {
        &RSP_CHECK_2ND_DECL
    }

    #[allow(clippy::too_many_lines, clippy::disallowed_methods)]
    fn rsp_build_model(
        &mut self,
        case_dir: Option<&Path>,
        out_dir: &Path,
        build_one: &mut dyn FnMut(f64, f64) -> Result<(f64, f64), String>,
    ) -> Result<Option<Vec<String>>, String> {
        let hist_file = resolve_input(case_dir, &self.history_path);
        let rows = self.read_history(&hist_file)?;

        let mut lines = vec!["rsp_check_2nd_crossing".to_owned()];
        let mut out_buf = String::new();
        let _ = writeln!(
            out_buf,
            "{:>20}{:>20}{:>20}{:>20}{:>20}{:>20}",
            "model_number", "period(d)", "growth", "Teff", "L", "star_age"
        );

        let mut growth = Vec::new();
        let mut temp = Vec::new();
        let mut lum = Vec::new();
        let mut finished_1st_crossing = false;
        let mut in_2nd_crossing = false;
        let mut have_first = false;
        let mut just_failed = false;
        let mut num_beyond_blue_edge = 0_usize;
        let mut prev_teff = 1.0e99_f64;

        for (modnum, age, teff, l_lsun) in rows {
            let log_l = l_lsun.log10();
            if !finished_1st_crossing {
                let min_t = 10.0_f64.powf(self.red_log_t(log_l));
                finished_1st_crossing = teff < min_t;
                prev_teff = teff;
                continue;
            }
            if teff < prev_teff {
                prev_teff = teff;
                continue;
            }
            let min_t = 10.0_f64.powf(self.red_log_t(log_l));
            if teff < min_t - 4.0 * self.delta_teff {
                prev_teff = teff;
                continue;
            }
            if have_first && teff - self.delta_teff < prev_teff {
                continue;
            }
            lines.push(format!(
                "call star_do1_rsp_build model Teff L {modnum:>11} \
                 {teff:>20.13} {l_lsun:>20.13}"
            ));
            let (period_sec, growth_rate) = match build_one(teff, l_lsun) {
                Ok(res) => res,
                Err(msg) => {
                    lines.push(format!("failed in star_do1_rsp_build: {msg}"));
                    if num_beyond_blue_edge > 0 || just_failed {
                        break;
                    }
                    just_failed = true;
                    continue;
                }
            };
            just_failed = false;
            let period_d = period_sec / SEC_PER_DAY;
            lines.push(format!(
                "  0       {period_d:>12.5e}    {growth_rate:>12.5e}"
            ));
            if !have_first && growth_rate > 0.0 {
                return Err("failed to find red edge".to_owned());
            }
            have_first = true;
            if growth_rate > 0.0 {
                in_2nd_crossing = true;
            }
            if growth_rate <= 0.0 && in_2nd_crossing {
                num_beyond_blue_edge += 1;
            }
            growth.push(growth_rate);
            temp.push(teff);
            lum.push(l_lsun);
            let _ = writeln!(
                out_buf,
                "{modnum:>20}{}{}{}{}{}",
                fmt_d20_10(period_d),
                fmt_d20_10(growth_rate),
                fmt_d20_10(teff),
                fmt_d20_10(l_lsun),
                fmt_d20_10(age),
            );
            if num_beyond_blue_edge == 2 || growth.len() == MAX_SCAN_POINTS {
                break;
            }
            prev_teff = teff;
        }

        if growth.is_empty() || growth[0] >= 0.0 || num_beyond_blue_edge < 1 {
            return Err(format!(
                "failed to bracket 2nd crossing (n={}, beyond_blue={num_beyond_blue_edge})",
                growth.len()
            ));
        }
        let teff_red_edge = find_red_edge(&growth, &temp)?;
        let teff_blue_edge =
            find_blue_edge(&growth, &temp, num_beyond_blue_edge)?;

        lines.push(String::new());
        lines.push(format!("{:>20}{teff_red_edge:>20.10}", "Teff_red_edge"));
        lines.push(format!("{:>20}{teff_blue_edge:>20.10}", "Teff_blue_edge"));
        lines.push(String::new());
        lines.push(format!("{:>10}{:>20}{:>20}", "offset", "Teff", "L"));

        let _ = writeln!(out_buf);
        let _ =
            writeln!(out_buf, "{:>20}{teff_red_edge:>20.10}", "Teff_red_edge");
        let _ = writeln!(
            out_buf,
            "{:>20}{teff_blue_edge:>20.10}",
            "Teff_blue_edge"
        );
        let _ = writeln!(out_buf);
        let _ = writeln!(out_buf, "{:>10}{:>20}{:>20}", "offset", "Teff", "L");

        let mut offset = 0.0_f64;
        loop {
            let xq = (teff_blue_edge - offset).max(teff_red_edge);
            let l_interp = pchip_eval(&temp, &lum, xq)?;
            #[allow(clippy::cast_possible_truncation)]
            let off_i = (teff_blue_edge - xq) as i64;
            lines.push(format!("{off_i:>10}{xq:>20.10}{l_interp:>20.10}"));
            let _ =
                writeln!(out_buf, "{off_i:>10}{xq:>20.10}{l_interp:>20.10}");
            if xq <= teff_red_edge {
                break;
            }
            offset += 100.0;
        }
        let _ = writeln!(out_buf);

        let out_file = if Path::new(&self.output_path).is_absolute() {
            PathBuf::from(&self.output_path)
        } else {
            out_dir.join(&self.output_path)
        };
        if let Some(parent) = out_file.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&out_file, &out_buf).map_err(|e| {
            format!(
                "failed to open output data file '{}': {e}",
                out_file.display()
            )
        })?;

        lines.push(String::new());
        lines.push("done rsp_check_2nd_crossing".to_owned());
        lines.push(self.output_path.clone());
        Ok(Some(lines))
    }
}
