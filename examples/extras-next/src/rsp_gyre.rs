// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hook for `rsp_gyre` (`star/test_suite/rsp_gyre/src/run_star_extras.f90`
//! and `src/run_star_extras.inc`, `#2407`): runs `spyres-next-gyre` via
//! [`StarHooks::rsp_linear_analysis`], writes `gyre.data` and
//! `eigfunc.<n_pg>.dat`, and evaluates the period/energy verdict.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_const::{CLIGHT, CRAD, LSUN, MSUN, RSUN, STANDARD_CGRAV};
use spyres_next_gyre::mesa::GyreMesa;
use spyres_next_gyre::mode::Mode;
use spyres_next_gyre::GyreError;
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, OtherDecl, OtherUse,
    RspLinearAnalysisRequest, StarHooks,
};

use crate::rsp::RspVerdict;
use crate::CaseValues;

const MAX_MODES: usize = 3;
const MAX_REL_RUN_E_ERR: f64 = 1.0e-5;
const MAX_PERIOD_ERR_DAYS: f64 = 1.0e-2;
const SEC_PER_DAY: f64 = 86_400.0;

const RSP_GYRE_CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("rsp_period_stop"),
        reads: "src/run_star_extras.inc:25, 26",
    },
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("rsp_verdict"),
        reads: "src/run_star_extras.inc:30",
    },
    ControlDecl {
        name: "x_ctrl(4)",
        usage: ControlUse::Hook("rsp_gyre_amix1"),
        reads: "src/run_star_extras.f90:140",
    },
    ControlDecl {
        name: "x_ctrl(5)",
        usage: ControlUse::Hook("rsp_gyre_amix2"),
        reads: "src/run_star_extras.f90:141",
    },
    ControlDecl {
        name: "x_ctrl(6)",
        usage: ControlUse::Hook("rsp_gyre_velkm"),
        reads: "src/run_star_extras.f90:146",
    },
];

const RSP_GYRE_OTHER_HOOKS: &[OtherDecl] = &[OtherDecl {
    name: "use_other_rsp_linear_analysis",
    usage: OtherUse::Hook("rsp_linear_analysis"),
    reads: "src/run_star_extras.f90:59, 64-264",
}];

const RSP_GYRE_NOT_WRITTEN: &[&str] = &[
    "synthetic photometry/SED output from &colors use_colors = .true. \
       (inlist_rsp_gyre:49-63)",
];

/// Declaration for `rsp_gyre` at MESA `26.4.1`.
pub const RSP_GYRE_DECL: Declaration = Declaration {
    extras_sha256:
        "623e14c795445b9d9b9a65afdbdbb95cf8b8a1f8c664227e27f8317cd7b4b75a",
    controls: RSP_GYRE_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: RSP_GYRE_OTHER_HOOKS,
    not_written: RSP_GYRE_NOT_WRITTEN,
};

/// Mode eigenfunction payload extracted from `GYRE` for `rsp_gyre`.
#[derive(Debug, Clone, PartialEq)]
pub struct GyreModeData {
    /// Radial mode order `n_pg`.
    pub n_pg: i32,
    /// Real part of mode frequency (`Hz`).
    pub freq_re: f64,
    /// Imaginary part of mode frequency (`Hz`; positive = unstable/growing).
    pub freq_im: f64,
    /// Dimensionless radial coordinate `x = r / R`.
    pub x: Vec<f64>,
    /// Complex radial displacement `(re, im)` (`xi_r / R`).
    pub xi_r: Vec<(f64, f64)>,
    /// Complex horizontal displacement `(re, im)` (`xi_h / R`).
    pub xi_h: Vec<(f64, f64)>,
    /// Differential work `dW / dx`.
    pub dw_dx: Vec<f64>,
}

/// Dimensionless linear growth rate per cycle (`4 * pi * freq_im / freq_re`),
/// matching `star/test_suite/rsp_gyre/src/run_star_extras.f90:226` and LINA's
/// `ETO` sign convention (positive = linearly unstable/growing).
#[must_use]
pub fn gyre_mode_growth_rate(freq_re: f64, freq_im: f64) -> f64 {
    if freq_re.is_finite() && freq_re != 0.0 && freq_im.is_finite() {
        4.0 * std::f64::consts::PI * freq_im / freq_re
    } else {
        f64::NAN
    }
}

/// Formats solved `rsp_gyre` radial modes (up to `MAX_MODES`) as a
/// deterministic TSV table (`gyre_modes.tsv`).
#[must_use]
pub fn format_rsp_gyre_modes_tsv(modes: &[GyreModeData]) -> String {
    let mut out = String::from(
        "n_pg\tfreq_hz\tfreq_im_hz\tperiod_s\tperiod_d\tgrowth_days\t\
         growth_rate\n",
    );
    for md in modes.iter().take(MAX_MODES) {
        let period_s = if md.freq_re.is_finite() && md.freq_re != 0.0 {
            1.0 / md.freq_re
        } else {
            f64::NAN
        };
        let period_d = period_s / SEC_PER_DAY;
        let growth_rate = gyre_mode_growth_rate(md.freq_re, md.freq_im);
        let _ = write!(
            out,
            "{}\t{:.17e}\t{:.17e}\t{period_s:.17e}\t{period_d:.17e}\t",
            md.n_pg, md.freq_re, md.freq_im,
        );
        if md.freq_im.is_finite() && md.freq_im > 0.0 {
            let growth_days =
                1.0 / (std::f64::consts::TAU * SEC_PER_DAY * md.freq_im);
            let _ = writeln!(out, "{growth_days:.17e}\t{growth_rate:.17e}");
        } else {
            let _ = writeln!(out, "nan\t{growth_rate:.17e}");
        }
    }
    out
}

/// Hook implementation for `rsp_gyre`.
#[derive(Debug, Clone, Copy)]
pub struct RspGyre {
    /// Target pulsation period in days (`x_ctrl(1)`).
    pub target_period_days: f64,
    /// First-overtone mixing fraction (`x_ctrl(4)`).
    pub amix1: f64,
    /// Second-overtone mixing fraction (`x_ctrl(5)`).
    pub amix2: f64,
    /// Surface velocity kick in `km s^-1` (`x_ctrl(6)`).
    pub velkm: f64,
}

impl RspGyre {
    /// Constructs [`RspGyre`] from intake `values`.
    ///
    /// # Errors
    /// Returns an error if any declared `x_*ctrl` value fails to parse.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let parse_f64 = |name: &str| -> Result<f64, String> {
            match values.value(name) {
                Some(raw) => {
                    raw.trim().replace(['d', 'D'], "e").parse::<f64>().map_err(
                        |e| format!("rsp_gyre: bad {name}={raw:?}: {e}"),
                    )
                }
                None => Ok(0.0),
            }
        };
        if let Some(raw) = values.value("x_integer_ctrl(1)") {
            let _: i64 = raw.trim().parse().map_err(|e| {
                format!("rsp_gyre: bad x_integer_ctrl(1)={raw:?}: {e}")
            })?;
        }
        Ok(Self {
            target_period_days: parse_f64("x_ctrl(1)")?,
            amix1: parse_f64("x_ctrl(4)")?,
            amix2: parse_f64("x_ctrl(5)")?,
            velkm: parse_f64("x_ctrl(6)")?,
        })
    }
}

impl StarHooks for RspGyre {
    fn declaration(&self) -> &Declaration {
        &RSP_GYRE_DECL
    }

    fn uses_rsp_linear_analysis(&self) -> bool {
        true
    }

    fn rsp_linear_analysis(
        &mut self,
        req: &RspLinearAnalysisRequest<'_>,
    ) -> Result<Option<(Vec<f64>, f64)>, String> {
        let case_dir = req.case_dir.ok_or_else(|| {
            String::from("rsp_gyre: case directory is required to read gyre.in")
        })?;
        let gyre_in_path = case_dir.join("gyre.in");
        let gyre_in = fs::read_to_string(&gyre_in_path).map_err(|e| {
            format!(
                "rsp_gyre: failed reading '{}': {e}",
                gyre_in_path.display()
            )
        })?;
        let mut gyre =
            GyreMesa::init(&gyre_in).map_err(|e| format!("rsp_gyre: {e}"))?;
        let mesa_dir = resolve_mesa_dir();
        set_mesa_constants(&mut gyre, &mesa_dir)
            .map_err(|e| format!("rsp_gyre: {e}"))?;

        let gyre_text =
            format_gyre_data(req.global_data, req.point_data, req.schema)?;
        let gyre_data_path = req.out_dir.join("gyre.data");
        fs::write(&gyre_data_path, gyre_text).map_err(|e| {
            format!(
                "rsp_gyre: failed writing '{}': {e}",
                gyre_data_path.display()
            )
        })?;

        gyre.set_model(req.global_data, req.point_data, req.schema)
            .map_err(|e| format!("rsp_gyre: {e}"))?;
        let mut modes = Vec::new();
        let mut cb = |md: &Mode<'_>| -> Result<i32, GyreError> {
            modes.push(extract_mode(md)?);
            Ok(0)
        };
        gyre.get_modes(0, &mut cb)
            .map_err(|e| format!("rsp_gyre: {e}"))?;

        let applied = apply_gyre_modes(
            req.nz,
            req.mode_for_setting_periodlin,
            self.amix1,
            self.amix2,
            self.velkm,
            &modes,
            req.out_dir,
        )?;
        for md in modes.iter().take(MAX_MODES) {
            let period_d = if md.freq_re.is_finite() && md.freq_re != 0.0 {
                1.0 / (md.freq_re * SEC_PER_DAY)
            } else {
                f64::NAN
            };
            let growth_rate = gyre_mode_growth_rate(md.freq_re, md.freq_im);
            println!(
                "rsp_gyre_mode: n_pg={} freq_hz={:.16e} freq_im_hz={:.16e} \
                 period_d={period_d:.16e} growth_rate={growth_rate:.16e}",
                md.n_pg, md.freq_re, md.freq_im,
            );
        }
        Ok(Some(applied))
    }

    fn rsp_verdict(
        &self,
        period_days: f64,
        target_period_days: Option<f64>,
        rel_run_e_err: f64,
    ) -> Option<String> {
        let target = target_period_days
            .or((self.target_period_days > 0.0)
                .then_some(self.target_period_days))?;
        let verdict = if rel_run_e_err.abs() > MAX_REL_RUN_E_ERR {
            RspVerdict::BadEnergy {
                rel_run_e_err,
                max_rel_run_e_err: MAX_REL_RUN_E_ERR,
            }
        } else {
            let diff_days = period_days - target;
            if diff_days.abs() > MAX_PERIOD_ERR_DAYS {
                RspVerdict::BadPeriod {
                    diff_days,
                    period_days,
                    target_period_days: target,
                    max_period_err_days: MAX_PERIOD_ERR_DAYS,
                    rel_run_e_err,
                    max_rel_run_e_err: MAX_REL_RUN_E_ERR,
                }
            } else {
                RspVerdict::GoodMatch {
                    period_days,
                    target_period_days: target,
                    max_period_err_days: MAX_PERIOD_ERR_DAYS,
                    rel_run_e_err,
                    max_rel_run_e_err: MAX_REL_RUN_E_ERR,
                }
            }
        };
        Some(verdict.to_string())
    }
}

struct CollectedModes {
    periods: [f64; MAX_MODES],
    npts: [usize; MAX_MODES],
    v_modes: [Vec<f64>; MAX_MODES],
}

fn collect_modes(
    modes: &[GyreModeData],
    out_dir: &Path,
) -> Result<CollectedModes, String> {
    let mut periods = [0.0_f64; MAX_MODES];
    let mut npts = [0_usize; MAX_MODES];
    let mut v_modes: [Vec<f64>; MAX_MODES] =
        [Vec::new(), Vec::new(), Vec::new()];
    let mut num_written = 0_usize;
    for md in modes {
        if num_written >= MAX_MODES {
            continue;
        }
        num_written += 1;
        let Ok(n_pg) = usize::try_from(md.n_pg) else {
            return Err(format!(
                "rsp_gyre: mode order n_pg={} < 1 would index period(n_pg) \
                 out of bounds (src/run_star_extras.f90:233)",
                md.n_pg
            ));
        };
        if n_pg < 1 {
            return Err(format!(
                "rsp_gyre: mode order n_pg={} < 1 would index period(n_pg) \
                 out of bounds (src/run_star_extras.f90:233)",
                md.n_pg
            ));
        }
        if n_pg > MAX_MODES {
            continue;
        }
        let idx = n_pg - 1;
        periods[idx] = 1.0 / md.freq_re;
        npts[idx] = md.x.len();
        v_modes[idx] = md.xi_r.iter().map(|&(xr, _)| xr).collect();
        write_eigfunc(out_dir, md)?;
    }
    Ok(CollectedModes {
        periods,
        npts,
        v_modes,
    })
}

/// Applies extracted `GYRE` modes, writes `eigfunc.<n_pg>.dat`, and returns
/// `(v_surface_first, period_sec)`.
///
/// Mirrors `rsp_set_gyre_linear_analysis`
/// (`star/test_suite/rsp_gyre/src/run_star_extras.f90:140-262`), fixing the
/// upstream typo at `:169` by checking `npts[2]` for the 2nd overtone.
///
/// # Errors
/// Returns an error for `n_pg < 1`, invalid mixing fractions, grid mismatch,
/// zero surface displacement, missing target mode period, or I/O failure.
pub fn apply_gyre_modes(
    nz: usize,
    mode_for_setting_periodlin: usize,
    amix1: f64,
    amix2: f64,
    velkm: f64,
    modes: &[GyreModeData],
    out_dir: &Path,
) -> Result<(Vec<f64>, f64), String> {
    let collected = collect_modes(modes, out_dir)?;
    let modes_path = out_dir.join("gyre_modes.tsv");
    fs::write(&modes_path, format_rsp_gyre_modes_tsv(modes)).map_err(|e| {
        format!("rsp_gyre: failed writing '{}': {e}", modes_path.display())
    })?;
    if amix1 + amix2 > 1.0 {
        return Err(String::from(
            "rsp_gyre: x_ctrl(4) + x_ctrl(5) exceeds 1.0 in \
             rsp_set_gyre_linear_analysis",
        ));
    }
    let amix_f = 1.0 - (amix1 + amix2);
    let expected_n = nz.saturating_sub(1);
    for (frac, count, label) in [
        (amix_f, collected.npts[0], "fundamental"),
        (amix1, collected.npts[1], "1st overtone"),
        (amix2, collected.npts[2], "2nd overtone"),
    ] {
        if frac > 0.0 && count != expected_n {
            return Err(format!(
                "rsp_gyre: {label} npts={count} != nz-1={expected_n}; \
                 interpolation from GYRE grid to model is unimplemented"
            ));
        }
    }

    let mut v_star = vec![0.0_f64; nz];
    if velkm != 0.0 && expected_n > 0 {
        let mode_val = |m_idx: usize, pt_idx: usize| -> f64 {
            collected.v_modes[m_idx].get(pt_idx).copied().unwrap_or(0.0)
        };
        let surf_idx = expected_n - 1;
        let v_surf = amix_f * mode_val(0, surf_idx)
            + amix1 * mode_val(1, surf_idx)
            + amix2 * mode_val(2, surf_idx);
        if v_surf == 0.0 {
            return Err(String::from(
                "rsp_gyre: zero surface radial displacement at outer point",
            ));
        }
        let scale = 1.0e5 * velkm / v_surf;
        for i in 0..expected_n {
            let k = nz - 1 - i;
            v_star[k] = scale
                * (amix_f * mode_val(0, i)
                    + amix1 * mode_val(1, i)
                    + amix2 * mode_val(2, i));
        }
        if nz >= 2 {
            v_star[0] = v_star[1];
        }
    }

    if mode_for_setting_periodlin >= MAX_MODES
        || collected.periods[mode_for_setting_periodlin] <= 0.0
    {
        return Err(format!(
            "rsp_gyre: missing solved period for \
             mode_for_setting_periodlin={mode_for_setting_periodlin}"
        ));
    }
    Ok((v_star, collected.periods[mode_for_setting_periodlin]))
}

fn resolve_mesa_dir() -> String {
    match std::env::var("MESA_DIR") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => String::from("mesa"),
    }
}

fn set_mesa_constants(
    gyre: &mut GyreMesa,
    mesa_dir: &str,
) -> Result<(), GyreError> {
    for (name, value) in [
        ("G_GRAVITY", STANDARD_CGRAV),
        ("C_LIGHT", CLIGHT),
        ("A_RADIATION", CRAD),
        ("M_SUN", MSUN),
        ("R_SUN", RSUN),
        ("L_SUN", LSUN),
    ] {
        gyre.set_constant(name, value)?;
    }
    gyre.set_constant_str(
        "GYRE_DIR",
        &format!("{}/gyre/gyre", mesa_dir.trim_end()),
    )
}

fn extract_mode(md: &Mode<'_>) -> Result<GyreModeData, GyreError> {
    let freq = md.freq("HZ")?;
    let n = md.wave.n;
    let mut x = Vec::with_capacity(n);
    let mut xi_r = Vec::with_capacity(n);
    let mut xi_h = Vec::with_capacity(n);
    let mut dw_dx = Vec::with_capacity(n);
    for j in 1..=n {
        x.push(md.wave.x(j));
        let xr = md.wave.xi_r(j)?;
        let xh = md.wave.xi_h(j)?;
        xi_r.push((xr.re, xr.im));
        xi_h.push((xh.re, xh.im));
        dw_dx.push(md.wave.dw_dx(j)?);
    }
    Ok(GyreModeData {
        n_pg: md.n_pg,
        freq_re: freq.re,
        freq_im: freq.im,
        x,
        xi_r,
        xi_h,
        dw_dx,
    })
}

fn format_fortran_exp(
    v: f64,
    width: usize,
    digits: usize,
    shift_0p: bool,
) -> String {
    if v.is_nan() {
        return format!("{:>width$}", "NaN");
    }
    if v.is_infinite() {
        let tok = if v < 0.0 { "-Infinity" } else { "Infinity" };
        return if tok.len() <= width {
            format!("{tok:>width$}")
        } else {
            "*".repeat(width)
        };
    }
    let v = if v == 0.0 { 0.0 } else { v };
    let (mant, exp): (String, i64) = if shift_0p {
        let prefix = if v.is_sign_negative() { "-0." } else { "0." };
        if v == 0.0 {
            (format!("{prefix}{}", "0".repeat(digits)), 0)
        } else {
            let s =
                format!("{:.prec$e}", v.abs(), prec = digits.saturating_sub(1));
            let (m, ep) = s.split_once('e').unwrap_or((s.as_str(), "0"));
            let exp_raw: i64 = ep.parse().unwrap_or(0);
            (format!("{prefix}{}", m.replace('.', "")), exp_raw + 1)
        }
    } else {
        let s = format!("{v:.digits$e}");
        let (m, ep) = s.split_once('e').unwrap_or((s.as_str(), "0"));
        (m.to_owned(), ep.parse().unwrap_or(0))
    };
    let mag = exp.unsigned_abs();
    let sign = if exp < 0 { '-' } else { '+' };
    let exp_field = if mag <= 99 {
        format!("E{sign}{mag:02}")
    } else if mag <= 999 {
        format!("{sign}{mag:03}")
    } else {
        return "*".repeat(width);
    };
    let body = format!("{mant}{exp_field}");
    if body.len() <= width {
        format!("{body:>width$}")
    } else {
        "*".repeat(width)
    }
}

fn format_gyre_data(
    global_data: &[f64],
    point_data: &[Vec<f64>],
    schema: i32,
) -> Result<String, String> {
    if !matches!(schema, 101 | 120) {
        return Err(format!("rsp_gyre: invalid gyre_data_schema={schema}"));
    }
    let nn = point_data.len();
    let mut out = String::with_capacity(64 + nn * 27 * 19);
    let _ = write!(out, "{nn:6}");
    for &v in global_data.iter().take(3) {
        out.push(' ');
        out.push_str(&format_fortran_exp(v, 26, 16, false));
    }
    let _ = writeln!(out, " {schema:6}");
    for (j, row) in point_data.iter().enumerate() {
        let _ = write!(out, "{:6}", j + 1);
        for &v in row {
            out.push(' ');
            out.push_str(&format_fortran_exp(v, 26, 16, false));
        }
        out.push('\n');
    }
    Ok(out)
}

fn write_eigfunc(out_dir: &Path, md: &GyreModeData) -> Result<(), String> {
    let header = [
        "x=r/R",
        "Real(xi_r/R)",
        "Imag(xi_r/R)",
        "Real(xi_h/R)",
        "Imag(xi_h/R)",
        "dW/dx",
    ];
    let mut out = String::new();
    for label in header {
        out.push(' ');
        let _ = write!(out, "{label:>24}");
    }
    out.push('\n');
    for k in 0..md.x.len() {
        for v in [
            md.x[k],
            md.xi_r[k].0,
            md.xi_r[k].1,
            md.xi_h[k].0,
            md.xi_h[k].1,
            md.dw_dx[k],
        ] {
            out.push(' ');
            out.push_str(&format_fortran_exp(v, 24, 16, true));
        }
        out.push('\n');
    }
    let path = out_dir.join(format!("eigfunc.{}.dat", md.n_pg));
    fs::write(&path, out).map_err(|e| {
        format!("rsp_gyre: failed writing '{}': {e}", path.display())
    })
}
