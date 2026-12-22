// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the eight `astero/test_suite/*` extras handlers
//! (`#1834`), ported from `tests/case_extras/astero_extras.py`:
//! - `astero/astero_adipls`
//! - `astero/astero_gyre`
//! - `astero/example_astero`
//! - `astero/fast_from_file`
//! - `astero/fast_newuoa`
//! - `astero/fast_scan_grid`
//! - `astero/fast_simplex`
//! - `astero/surface_effects`

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_astero::pulse::gyre_support::OscResult;
use spyres_astero::{
    eval_combined_corr, eval_cubic_corr, eval_power_law_corr, eval_sonoi_corr,
    interpolate_l0_inertia, match_modes_by_degree,
    parse_astero_search_controls, try_eval_kjeldsen_corr, AsteroAdipls,
    AsteroExtras, AsteroGyre, AsteroSearchControls,
};
use spyres_const::{MixingType, M_SUN, RSUN};
use spyres_math::{exp10, log10, pow};
use spyres_star::inlist::parser::InlistBundle;
use spyres_star::{
    cached_photosphere_info, star_get_history_output, surface_avg_x_by_name,
    ExtrasDirective, StarError, StarExtras, StarModel,
};

const PERFECT_TOL: f64 = 1.0e-12;
const SOLAR_TOL: f64 = 10.0;
const REQUIRED_TARGETS: [&str; 8] = [
    "target_a3",
    "target_b1",
    "target_b3",
    "target_p0",
    "target_p1",
    "target_s0",
    "target_s1",
    "target_a_div_r",
];

fn search_set_param(
    bundle: &mut InlistBundle,
    ctrl: &AsteroSearchControls,
    name: &str,
    val: f64,
) -> Result<(), StarError> {
    let j = &mut bundle.job;
    let c = &mut bundle.controls;
    match name {
        "initial_mass" => {
            j.new_mass = val;
            j.relax_initial_mass = true;
            c.initial_mass = val;
        }
        "initial_Y" => {
            let he3 = ctrl.y_frac_he3 * val;
            j.initial_he3 = he3;
            j.initial_he4 = val - he3;
            j.set_uniform_initial_composition = true;
        }
        "initial_FeH" => {
            let z_div_x = ctrl.z_div_x_solar * exp10(val);
            let x = if ctrl.y_depends_on_z {
                let dydz = ctrl.dydz;
                let y0 = ctrl.y0;
                let denom = 1.0 + z_div_x * (1.0 + dydz);
                let x_val = (1.0 - y0) / denom;
                let y_val = (y0 + z_div_x * (dydz + y0)) / denom;
                let he3 = ctrl.y_frac_he3 * y_val;
                j.initial_he3 = he3;
                j.initial_he4 = y_val - he3;
                x_val
            } else {
                let y_val = j.initial_he3 / ctrl.y_frac_he3;
                (1.0 - y_val) / (1.0 + z_div_x)
            };
            j.initial_h1 = x;
            j.initial_h2 = 0.0;
            j.set_uniform_initial_composition = true;
        }
        "alpha" => {
            c.mixing_length_alpha = val;
        }
        "f_ov" => {
            let ov = &mut c.mix_wind.overshoot_sets[0];
            if val > 0.0 {
                ov.scheme = String::from("exponential");
                ov.zone_type = String::from("any");
                ov.zone_loc = String::from("any");
                ov.bdy_loc = String::from("any");
                ov.f = val;
                ov.f0 = ctrl.f0_ov_div_f_ov * val;
            } else {
                ov.scheme.clear();
                ov.zone_type.clear();
                ov.zone_loc.clear();
                ov.bdy_loc.clear();
                ov.f = 0.0;
                ov.f0 = 0.0;
            }
        }
        other => {
            return Err(StarError::InvalidInput(format!(
                "invalid name in set_param {other}"
            )));
        }
    }
    Ok(())
}

fn search_set_constraint_value(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    name: &str,
) -> Result<f64, StarError> {
    let x = surface_avg_x_by_name(model, "h1").max(1.0e-10);
    let y = surface_avg_x_by_name(model, "he3")
        + surface_avg_x_by_name(model, "he4");
    let z = (1.0 - x - y).clamp(1.0e-99, 1.0);
    match name {
        "M_H" => Ok(log10(z / x / ctrl.z_div_x_solar)),
        "surface_Z_div_X" => Ok(z / x),
        "surface_He" => Ok(y),
        "Rcz" => {
            let n = model.r.len().min(model.mixing_type.len());
            for i in 0..n.saturating_sub(1) {
                if model.mixing_type[i + 1] != MixingType::ConvectiveMixing
                    && model.mixing_type[i] == MixingType::ConvectiveMixing
                    && model.r[i + 1] > 0.25 * RSUN
                    && model.r[i] < 0.9 * RSUN
                {
                    return Ok(model.r[i] / RSUN);
                }
            }
            Err(StarError::InvalidInput(String::from(
                "set_constraint_value('Rcz'): no convective-zone base between \
                 0.25 and 0.9 Rsun, so upstream leaves val unset \
                 (astero/test_suite/fast_newuoa/src/run_star_extras.f90:96-105)",
            )))
        }
        other => star_get_history_output(model, other),
    }
}

fn fortran_i_n_n(value: usize, width: usize) -> String {
    let text = value.to_string();
    if text.len() > width {
        "*".repeat(width)
    } else {
        format!("{text:0>width$}")
    }
}

fn move_best_model_files(
    ctrl: &AsteroSearchControls,
    results_dir: &Path,
    next_sample_number: usize,
) {
    let num_string = fortran_i_n_n(next_sample_number, ctrl.num_digits);
    let basename =
        format!("{}{num_string}", ctrl.sample_results_prefix.trim_end());
    for (src_name, ext) in [
        (ctrl.best_model_fgong_filename.trim_end(), ".fgong"),
        (ctrl.best_model_gyre_filename.trim_end(), ".gyre"),
        (ctrl.best_model_profile_filename.trim_end(), ".profile"),
        (ctrl.best_model_save_model_filename.trim_end(), ".mod"),
    ] {
        let src = results_dir.join(src_name);
        let tgt = results_dir.join(format!("{basename}{ext}"));
        let _ = fs::rename(&src, &tgt);
    }
}

/// Shared search handler (`set_param` + `set_constraint_value`) for
/// `astero/fast_newuoa`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SearchAsteroExtras;

impl SearchAsteroExtras {
    /// Constructs a new [`SearchAsteroExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AsteroExtras for SearchAsteroExtras {
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError> {
        search_set_param(bundle, ctrl, name, val)
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        search_set_constraint_value(model, ctrl, name)
    }
}

/// Handler for `astero/example_astero` checking `1.0 < best_chi2 < 15.0`
/// and returning `"good chi^2"` on success.
#[derive(Debug, Default, Clone)]
pub struct ExampleAsteroExtras {
    /// Last recorded `best_chi2`.
    pub best_chi2: Option<f64>,
    /// Termination message set when `1.0 < best_chi2 < 15.0`.
    pub termination_code_str: Option<String>,
    /// Recorded `testhub_extras` payload.
    pub testhub_extras: Vec<(String, f64)>,
}

impl ExampleAsteroExtras {
    /// Constructs a new [`ExampleAsteroExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            best_chi2: None,
            termination_code_str: None,
            testhub_extras: Vec::new(),
        }
    }
}

impl AsteroExtras for ExampleAsteroExtras {
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError> {
        search_set_param(bundle, ctrl, name, val)
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        search_set_constraint_value(model, ctrl, name)
    }

    fn extras_after_evolve(
        &mut self,
        _model: &StarModel,
        best_chi2: f64,
    ) -> Result<Option<String>, StarError> {
        self.best_chi2 = Some(best_chi2);
        self.testhub_extras = vec![(String::from("chi2"), best_chi2)];
        self.termination_code_str = None;
        if best_chi2 > 1.0 && best_chi2 < 15.0 {
            // `astero/test_suite/example_astero/src/run_star_extras.f90:211-214`.
            self.termination_code_str = Some(String::from("good chi^2"));
            return Ok(Some(String::from("good chi^2")));
        }
        Ok(None)
    }
}

/// Handler for `astero/fast_scan_grid` and `astero/fast_simplex` moving
/// `best_model_*` files to `<sample_results_prefix><next_sample_number>`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SampleFilesAsteroExtras;

impl SampleFilesAsteroExtras {
    /// Constructs a new [`SampleFilesAsteroExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AsteroExtras for SampleFilesAsteroExtras {
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError> {
        search_set_param(bundle, ctrl, name, val)
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        search_set_constraint_value(model, ctrl, name)
    }

    fn extras_after_evolve_for_sample(
        &mut self,
        _model: &StarModel,
        _best_chi2: f64,
        ctrl: &AsteroSearchControls,
        results_dir: &Path,
        next_sample_number: usize,
    ) -> Result<Option<String>, StarError> {
        move_best_model_files(ctrl, results_dir, next_sample_number);
        Ok(None)
    }
}

/// Handler for `astero/fast_from_file`, adding `semiconv`, `thermohal`, and
/// `diffusion` to `set_param` and moving `best_model_*` sample files.
#[derive(Debug, Default, Clone, Copy)]
pub struct FastFromFileAsteroExtras;

impl FastFromFileAsteroExtras {
    /// Constructs a new [`FastFromFileAsteroExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AsteroExtras for FastFromFileAsteroExtras {
    fn set_param(
        &mut self,
        bundle: &mut InlistBundle,
        ctrl: &AsteroSearchControls,
        name: &str,
        val: f64,
    ) -> Result<(), StarError> {
        match name {
            "semiconv" => {
                bundle.controls.alpha_semiconvection = val;
                Ok(())
            }
            "thermohal" => {
                bundle.controls.thermohaline_coeff = val;
                Ok(())
            }
            "diffusion" => {
                bundle.controls.diffusion.diffusion_class_factor.fill(val);
                Ok(())
            }
            other => search_set_param(bundle, ctrl, other, val),
        }
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        search_set_constraint_value(model, ctrl, name)
    }

    fn extras_after_evolve_for_sample(
        &mut self,
        _model: &StarModel,
        _best_chi2: f64,
        ctrl: &AsteroSearchControls,
        results_dir: &Path,
        next_sample_number: usize,
    ) -> Result<Option<String>, StarError> {
        move_best_model_files(ctrl, results_dir, next_sample_number);
        Ok(None)
    }
}

fn check_mode_match(
    results: &[OscResult],
    order_to_match: i32,
    expected_freq: f64,
    stop_on_okay: bool,
) -> (f64, bool) {
    let mut actual = 0.0;
    let mut okay = expected_freq <= 0.0;
    for mode in results {
        if expected_freq > 0.0
            && mode.order == order_to_match
            && (!stop_on_okay || !okay)
        {
            actual = mode.cyclic_freq;
            okay = (actual - expected_freq).abs() < expected_freq * 3.0e-2;
        }
    }
    (actual, okay)
}

/// Handler for `astero/astero_gyre`, evaluating radial GYRE modes every 50
/// models and after evolution against `x_ctrl(1)` within 3%.
#[derive(Debug, Default, Clone)]
pub struct AsteroGyreExtras {
    gyre: Option<AsteroGyre>,
    case_dir: Option<PathBuf>,
    mesa_dir: Option<String>,
    /// Target `n_pg = 4` frequency in $\mu\mathrm{Hz}$.
    pub expected_freq: f64,
    /// Matched `n_pg = 4` frequency in $\mu\mathrm{Hz}$.
    pub actual_freq: f64,
    /// Whether the final match fell within 3% of `expected_freq`.
    pub okay: bool,
    /// Results from the latest GYRE invocation.
    pub last_results: Vec<OscResult>,
    /// History of `(model_number, results)` calls.
    pub calls: Vec<(usize, Vec<OscResult>)>,
}

impl AsteroGyreExtras {
    /// Constructs a new [`AsteroGyreExtras`] handler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Supplies an explicit `MESA_DIR` path used by [`AsteroGyre::init`].
    #[must_use]
    pub fn with_mesa_dir(mut self, mesa_dir: impl Into<String>) -> Self {
        self.mesa_dir = Some(mesa_dir.into());
        self
    }

    /// Sets the active case directory for `inlist_astero_search_controls`.
    pub fn set_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn init_solver(&mut self) -> Result<(), StarError> {
        let case_dir = self.case_dir.as_deref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "astero_gyre: set_staged_case_dir or set_case_dir must be \
                 called before extras_startup",
            ))
        })?;
        let ctrl = parse_astero_search_controls(case_dir)?;
        let mesa_dir = self
            .mesa_dir
            .clone()
            .or_else(|| std::env::var("MESA_DIR").ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| String::from("mesa"));
        self.gyre = Some(AsteroGyre::init(case_dir, &ctrl, &mesa_dir)?);
        Ok(())
    }

    fn get_gyre_frequency_info(
        &mut self,
        model: &StarModel,
        check_match: bool,
    ) -> Result<bool, StarError> {
        let gyre = self.gyre.as_mut().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "astero_gyre: extras_startup must initialize GYRE first",
            ))
        })?;
        self.expected_freq =
            model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        let results = gyre.get_modes(model, 0, true)?;
        let (actual, ok) = if check_match {
            check_mode_match(&results, 4, self.expected_freq, true)
        } else {
            (self.actual_freq, false)
        };
        if check_match {
            self.actual_freq = actual;
            self.okay = ok;
        }
        self.calls.push((model.model_number, results.clone()));
        self.last_results = results;
        Ok(ok)
    }
}

impl AsteroExtras for AsteroGyreExtras {
    fn set_param(
        &mut self,
        _bundle: &mut InlistBundle,
        _ctrl: &AsteroSearchControls,
        _name: &str,
        _val: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        _ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        star_get_history_output(model, name)
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.init_solver()
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let expected = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        if expected > 0.0 && model.model_number.is_multiple_of(50) {
            if let Err(err) = self.get_gyre_frequency_info(model, false) {
                return ExtrasDirective::Error(err.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &StarModel,
        _best_chi2: f64,
    ) -> Result<Option<String>, StarError> {
        let expected = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        if expected > 0.0 {
            let _ = self.get_gyre_frequency_info(model, true)?;
        }
        Ok(None)
    }
}

impl StarExtras for AsteroGyreExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.set_case_dir(case_dir);
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.init_solver()
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        AsteroExtras::extras_check_model(self, model)
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let _ = AsteroExtras::extras_after_evolve(self, model, -1.0)?;
        Ok(())
    }
}

/// Handler for `astero/astero_adipls`, evaluating radial ADIPLS modes every 50
/// models and after evolution against `x_ctrl(1)` within 3%.
#[derive(Debug, Default, Clone)]
pub struct AsteroAdiplsExtras {
    adipls: Option<AsteroAdipls>,
    case_dir: Option<PathBuf>,
    /// Target `n_pg = 4` frequency in $\mu\mathrm{Hz}$.
    pub expected_freq: f64,
    /// Matched `n_pg = 4` frequency in $\mu\mathrm{Hz}$.
    pub actual_freq: f64,
    /// Whether the final match fell within 3% of `expected_freq`.
    pub okay: bool,
    /// Results from the latest ADIPLS invocation.
    pub last_results: Vec<OscResult>,
    /// History of `(model_number, results)` calls.
    pub calls: Vec<(usize, Vec<OscResult>)>,
}

impl AsteroAdiplsExtras {
    /// Constructs a new [`AsteroAdiplsExtras`] handler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the active case directory for ADIPLS input files.
    pub fn set_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn init_solver(&mut self) -> Result<(), StarError> {
        let case_dir = self.case_dir.as_deref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "astero_adipls: set_staged_case_dir or set_case_dir must be \
                 called before extras_startup",
            ))
        })?;
        let ctrl = parse_astero_search_controls(case_dir)?;
        AsteroAdipls::begin_run(case_dir);
        self.adipls = Some(AsteroAdipls::init_with_redistribute(
            case_dir,
            &ctrl,
            ctrl.do_redistribute_mesh,
        )?);
        Ok(())
    }

    fn get_adipls_frequency_info(
        &mut self,
        model: &StarModel,
        order_to_match: i32,
        expected_freq: f64,
    ) -> Result<(f64, bool), StarError> {
        let adipls = self.adipls.as_mut().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "astero_adipls: extras_startup must initialize ADIPLS first",
            ))
        })?;
        let r_cm = RSUN * cached_photosphere_info(model)?.r_rsun;
        let g_cgs = model.cgrav.first().copied().unwrap_or(0.0);
        let m_g = model.mstar;
        let results = adipls.do_adipls_get_one_el_info(
            model, 0, 50.0, 1000.0, 200, r_cm, g_cgs, m_g, 0.0, true, false,
            true, 0, 1.0,
        )?;
        let (freq, ok) =
            check_mode_match(&results, order_to_match, expected_freq, false);
        self.calls.push((model.model_number, results.clone()));
        self.last_results = results;
        Ok((freq, ok))
    }
}

impl AsteroExtras for AsteroAdiplsExtras {
    fn set_param(
        &mut self,
        _bundle: &mut InlistBundle,
        _ctrl: &AsteroSearchControls,
        _name: &str,
        _val: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        _ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        star_get_history_output(model, name)
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.init_solver()
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let expected = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        if expected > 0.0 && model.model_number.is_multiple_of(50) {
            if let Err(err) = self.get_adipls_frequency_info(model, 5, -1.0) {
                return ExtrasDirective::Error(err.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &StarModel,
        _best_chi2: f64,
    ) -> Result<Option<String>, StarError> {
        let expected = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        if expected > 0.0 {
            self.expected_freq = expected;
            let (freq, ok) =
                self.get_adipls_frequency_info(model, 4, expected)?;
            self.actual_freq = freq;
            self.okay = ok;
        }
        Ok(None)
    }
}

impl StarExtras for AsteroAdiplsExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.set_case_dir(case_dir);
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.init_solver()
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        AsteroExtras::extras_check_model(self, model)
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let _ = AsteroExtras::extras_after_evolve(self, model, -1.0)?;
        Ok(())
    }
}

fn parse_fortran_f64(
    raw: &str,
    key: &str,
    path: &Path,
) -> Result<f64, StarError> {
    let norm = raw.trim().replace(['D', 'd'], "e");
    let val = norm.parse::<f64>().map_err(|e| {
        StarError::InvalidInput(format!(
            "invalid target value for '{key}' in {}: '{raw}' ({e})",
            path.display()
        ))
    })?;
    if !val.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "non-finite target value for '{key}' in {}: {raw}",
            path.display()
        )));
    }
    Ok(val)
}

/// Parses `astero/test_suite/surface_effects/src/targets.inc`.
///
/// # Errors
/// Returns [`StarError::IoError`] or [`StarError::InvalidInput`] on missing
/// file, malformed lines, unexpected/duplicate keys, missing targets, or
/// non-finite values.
pub fn parse_targets_inc(
    path: &Path,
) -> Result<BTreeMap<String, f64>, StarError> {
    let text = fs::read_to_string(path).map_err(|e| {
        StarError::IoError(format!(
            "missing targets file {}: {e}",
            path.display()
        ))
    })?;
    let mut targets = BTreeMap::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let code = raw_line.split('!').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let Some((raw_key, raw_val)) = code.split_once('=') else {
            return Err(StarError::InvalidInput(format!(
                "malformed line {} in {}: '{raw_line}'",
                idx + 1,
                path.display()
            )));
        };
        let key = raw_key.trim().to_ascii_lowercase();
        if !REQUIRED_TARGETS.contains(&key.as_str()) {
            return Err(StarError::InvalidInput(format!(
                "unexpected target key '{key}' in {}",
                path.display()
            )));
        }
        if targets.contains_key(&key) {
            return Err(StarError::InvalidInput(format!(
                "duplicate target key '{key}' in {}",
                path.display()
            )));
        }
        targets.insert(key.clone(), parse_fortran_f64(raw_val, &key, path)?);
    }
    for req in REQUIRED_TARGETS {
        if !targets.contains_key(req) {
            return Err(StarError::InvalidInput(format!(
                "missing required target '{req}' in {}",
                path.display()
            )));
        }
    }
    Ok(targets)
}

#[derive(Debug, Clone, Default)]
struct MatchedModes {
    freqs: Vec<f64>,
    inertias: Vec<f64>,
}

/// Evaluates whether `val` matches `tgt` within relative tolerance `tol`.
#[must_use]
pub fn check_okay(val: f64, tgt: f64, tol: f64) -> bool {
    let rel_err = val / tgt - 1.0;
    rel_err.is_finite() && rel_err.abs() < tol
}

fn update_radial_delta_nu_model(
    ctrl: &AsteroSearchControls,
    obs_f: &[f64],
    mf: &[f64],
    l0_orders: &[f64],
    current: f64,
) -> Result<f64, StarError> {
    if ctrl.correction_factor <= 0.0
        || ctrl.nl[0] == 0
        || ctrl.delta_nu <= 0.0
        || ctrl.nu_max <= 0.0
    {
        return Ok(current);
    }
    let mut cnt = 0_usize;
    let mut sum_obs = 0.0;
    let mut sum_n = 0.0;
    let mut sum_mod = 0.0;
    for ((&fo, &fm), &n_val) in
        obs_f.iter().zip(mf.iter()).zip(l0_orders.iter())
    {
        if fo >= 0.0 {
            cnt += 1;
            sum_obs += fo;
            sum_n += n_val;
            sum_mod += fm;
        }
    }
    if cnt == 0 {
        return Ok(current);
    }
    #[allow(clippy::cast_precision_loss)]
    let cnt_f = cnt as f64;
    if sum_obs / cnt_f <= 0.0 {
        return Ok(current);
    }
    let avg_n = sum_n / cnt_f;
    let avg_mod = sum_mod / cnt_f;
    let mut sum_1 = 0.0;
    let mut sum_2 = 0.0;
    let mut sum_3 = 0.0;
    for ((&fo, &fm), &n_val) in
        obs_f.iter().zip(mf.iter()).zip(l0_orders.iter())
    {
        if fo >= 0.0 {
            let dn = n_val - avg_n;
            sum_1 += (fm - avg_mod) * dn;
            sum_2 += dn * dn;
            sum_3 += pow(fo / ctrl.nu_max, ctrl.correction_b);
        }
    }
    if sum_2 == 0.0 || sum_3 == 0.0 {
        return Ok(current);
    }
    let dnu_mod = sum_1 / sum_2;
    if !dnu_mod.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "invalid radial delta_nu_model={dnu_mod}"
        )));
    }
    Ok(dnu_mod)
}

/// Handler for `astero/surface_effects`, running `l = 0..3` ADIPLS modes,
/// writing `freqs.dat`, and evaluating perfect-data and solar-data surface
/// correction checks against `src/targets.inc`.
#[derive(Debug, Default, Clone)]
pub struct SurfaceEffectsExtras {
    adipls: Option<AsteroAdipls>,
    ctrl: Option<AsteroSearchControls>,
    targets: BTreeMap<String, f64>,
    case_dir: Option<PathBuf>,
    /// Path to the written `freqs.dat` file after evolution.
    pub freqs_dat_path: Option<PathBuf>,
    /// Raw ADIPLS mode lists indexed by degree `l = 0..3`.
    pub raw_modes: [Vec<OscResult>; 4],
    matched_modes: [MatchedModes; 4],
    /// OLS radial large separation computed from `l = 0` modes.
    pub delta_nu_model: f64,
    /// Fitted surface-correction parameters on synthetic exact targets.
    pub perfect_results: BTreeMap<String, f64>,
    /// Fitted surface-correction parameters on solar observations.
    pub solar_results: BTreeMap<String, f64>,
    /// Whether every surface-effect tolerance and sign check passed.
    pub okay: bool,
}

fn format_es26_16(val: f64) -> String {
    let raw = format!("{val:.16E}");
    let Some((mantissa, exp_str)) = raw.split_once('E') else {
        return format!("{raw:>26}");
    };
    let (sign, digits) = if let Some(rest) = exp_str.strip_prefix('-') {
        ('-', rest)
    } else {
        ('+', exp_str.strip_prefix('+').unwrap_or(exp_str))
    };
    let formatted = if digits.len() < 2 {
        format!("{mantissa}E{sign}0{digits}")
    } else {
        format!("{mantissa}E{sign}{digits}")
    };
    format!("{formatted:>26}")
}

impl SurfaceEffectsExtras {
    /// Constructs a new [`SurfaceEffectsExtras`] handler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the active case directory for `inlist_astero_search_controls`,
    /// `adipls.c.pruned.in`, `src/targets.inc`, and `freqs.dat`.
    pub fn set_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn init_case(&mut self) -> Result<(), StarError> {
        let case_dir = self.case_dir.as_deref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "surface_effects: set_staged_case_dir or set_case_dir must be \
                 called before extras_startup",
            ))
        })?;
        let ctrl = parse_astero_search_controls(case_dir)?;
        AsteroAdipls::begin_run(case_dir);
        let adipls = AsteroAdipls::init_with_redistribute(
            case_dir,
            &ctrl,
            ctrl.do_redistribute_mesh,
        )?;
        let targets =
            parse_targets_inc(&case_dir.join("src").join("targets.inc"))?;
        self.ctrl = Some(ctrl);
        self.adipls = Some(adipls);
        self.targets = targets;
        self.freqs_dat_path = None;
        self.raw_modes = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        self.matched_modes = [
            MatchedModes::default(),
            MatchedModes::default(),
            MatchedModes::default(),
            MatchedModes::default(),
        ];
        self.delta_nu_model = 0.0;
        self.perfect_results.clear();
        self.solar_results.clear();
        self.okay = false;
        Ok(())
    }

    fn extract_and_match(
        &mut self,
        model: &StarModel,
        l0_orders: &[f64],
    ) -> Result<(), StarError> {
        let ctrl = self.ctrl.as_ref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "surface_effects: extras_startup must run first",
            ))
        })?;
        let adipls = self.adipls.as_mut().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "surface_effects: ADIPLS not initialized",
            ))
        })?;
        for el in 0..4 {
            let nl_el = ctrl.nl[el];
            if nl_el == 0 {
                return Err(StarError::InvalidInput(format!(
                    "expected nl[{el}] > 0"
                )));
            }
            if ctrl.freq_target[el].len() < nl_el
                || ctrl.freq_sigma[el].len() < nl_el
            {
                return Err(StarError::InvalidInput(format!(
                    "freq_target/freq_sigma too short for nl[{el}]={nl_el}"
                )));
            }
            let obs_f = &ctrl.freq_target[el][..nl_el];
            let nu1 = ctrl.nu_lower_factor * obs_f[0];
            let nu2 = ctrl.nu_upper_factor * obs_f[nl_el - 1];
            #[allow(clippy::cast_possible_truncation)]
            let iscan_fac = ctrl.iscan_factor[el].round() as i32;
            let nl_i32 = i32::try_from(nl_el).map_err(|_| {
                StarError::InvalidInput(format!("nl[{el}] overflows i32"))
            })?;
            let iscan = iscan_fac * nl_i32;
            if iscan < 1 {
                return Err(StarError::InvalidInput(format!(
                    "invalid iscan={iscan} for el={el}"
                )));
            }
            let dnu_arg = if el == 0 { 0.0 } else { self.delta_nu_model };
            let raw = adipls
                .get_one_el_info(model, el, nu1, nu2, iscan, dnu_arg, true)?;
            if raw.is_empty() {
                return Err(StarError::InvalidInput(format!(
                    "failed to find l={el} modes"
                )));
            }
            let cand_orders: Vec<i32> = raw.iter().map(|r| r.order).collect();
            let cand_inertias: Vec<f64> =
                raw.iter().map(|r| r.inertia).collect();
            let cand_freqs: Vec<f64> =
                raw.iter().map(|r| r.cyclic_freq).collect();
            let (mf, mi, mo) = match_modes_by_degree(
                obs_f,
                &cand_freqs,
                &cand_inertias,
                &cand_orders,
            );
            if mf.len() != nl_el || mi.len() != nl_el || mo.len() != nl_el {
                return Err(StarError::InvalidInput(format!(
                    "failed to match frequencies for l={el}: matched {} of \
                     {nl_el}",
                    mf.len()
                )));
            }
            self.raw_modes[el] = raw;
            if el == 0 {
                self.delta_nu_model = update_radial_delta_nu_model(
                    ctrl,
                    obs_f,
                    &mf,
                    l0_orders,
                    self.delta_nu_model,
                )?;
            }
            self.matched_modes[el] = MatchedModes {
                freqs: mf,
                inertias: mi,
            };
        }
        Ok(())
    }

    fn write_freqs_dat(&self, case_dir: &Path) -> Result<PathBuf, StarError> {
        use std::fmt::Write as _;
        let ctrl = self.ctrl.as_ref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "surface_effects: missing ctrl",
            ))
        })?;
        let out_path = case_dir.join("freqs.dat");
        let mut out = format!(
            "{:>5}{:>26}{:>26}{:>26}{:>26}\n",
            "l", "obs", "obs_sigma", "freq", "inertia"
        );
        for el in 0..4 {
            let mm = &self.matched_modes[el];
            for i in 0..ctrl.nl[el] {
                let _ = writeln!(
                    out,
                    "{el:5}{}{}{}{}",
                    format_es26_16(ctrl.freq_target[el][i]),
                    format_es26_16(ctrl.freq_sigma[el][i]),
                    format_es26_16(mm.freqs[i]),
                    format_es26_16(mm.inertias[i]),
                );
            }
        }
        fs::write(&out_path, out).map_err(|e| {
            StarError::IoError(format!(
                "failed to write {}: {e}",
                out_path.display()
            ))
        })?;
        Ok(out_path)
    }

    /// Evaluates synthetic perfect-data and solar-data checks for pre-matched
    /// mode arrays and populates `self.perfect_results`, `self.solar_results`,
    /// and `self.okay`.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if Kjeldsen evaluation fails.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn evaluate_checks(
        &mut self,
        ctrl: &AsteroSearchControls,
        targets: &BTreeMap<String, f64>,
        matched_freqs: &[Vec<f64>; 4],
        matched_inertias: &[Vec<f64>; 4],
        l0_orders: &[f64],
    ) -> Result<bool, StarError> {
        let mut all_obs_f = Vec::new();
        let mut all_obs_s = Vec::new();
        let mut all_mod_f = Vec::new();
        let mut all_mod_i = Vec::new();
        for el in 0..4 {
            all_obs_f.extend_from_slice(&ctrl.freq_target[el][..ctrl.nl[el]]);
            all_obs_s.extend_from_slice(&ctrl.freq_sigma[el][..ctrl.nl[el]]);
            all_mod_f.extend_from_slice(&matched_freqs[el]);
            all_mod_i.extend_from_slice(&matched_inertias[el]);
        }
        let l0_of = &ctrl.freq_target[0][..ctrl.nl[0]];
        let l0_os = &ctrl.freq_sigma[0][..ctrl.nl[0]];
        let l0_mf = &matched_freqs[0];
        let l0_mi = &matched_inertias[0];
        let dnu = ctrl.delta_nu;
        let nu_max = ctrl.nu_max;
        let b_pow = ctrl.correction_b;
        let cfac = ctrl.correction_factor;

        let tgt_a3 = targets["target_a3"];
        let tgt_b3 = targets["target_b3"];
        let tgt_b1 = targets["target_b1"];
        let tgt_p0 = targets["target_p0"];
        let tgt_p1 = targets["target_p1"];
        let tgt_s0 = targets["target_s0"];
        let tgt_s1 = targets["target_s1"];

        let test_cubic: Vec<f64> = all_mod_f
            .iter()
            .zip(all_mod_i.iter())
            .map(|(&f, &i)| f + tgt_a3 * (f * f * f) / i)
            .collect();
        let (_, a3) = eval_cubic_corr(
            &test_cubic,
            &all_obs_s,
            &all_mod_f,
            &all_mod_i,
            cfac,
        );

        let test_comb: Vec<f64> = all_mod_f
            .iter()
            .zip(all_mod_i.iter())
            .map(|(&f, &i)| f + (tgt_b1 / f + tgt_b3 * (f * f * f)) / i)
            .collect();
        let (_, b3, b1) = eval_combined_corr(
            &test_comb, &all_obs_s, &all_mod_f, &all_mod_i, cfac,
        );

        let mut test_pl = Vec::with_capacity(all_mod_f.len());
        let mut test_sonoi = Vec::with_capacity(all_mod_f.len());
        for el in 0..4 {
            for (&fm, &im) in
                matched_freqs[el].iter().zip(matched_inertias[el].iter())
            {
                let scale = if el > 0 {
                    interpolate_l0_inertia(fm, l0_mf, l0_mi) / im
                } else {
                    1.0
                };
                test_pl.push(fm + tgt_p0 * pow(fm / nu_max, tgt_p1) * scale);
                test_sonoi.push(
                    fm + tgt_s0
                        * nu_max
                        * (1.0 - 1.0 / (1.0 + pow(fm / nu_max, tgt_s1)))
                        * scale,
                );
            }
        }
        let (_, p0, p1) = eval_power_law_corr(
            &test_pl, &all_obs_s, &all_mod_f, &all_mod_i, l0_mf, l0_mi, nu_max,
            cfac,
        );
        let (_, s0, s1) = eval_sonoi_corr(
            &test_sonoi,
            &all_obs_s,
            &all_mod_f,
            &all_mod_i,
            l0_mf,
            l0_mi,
            nu_max,
            cfac,
        );

        let mut okay = check_okay(a3, tgt_a3, PERFECT_TOL)
            && check_okay(b3, tgt_b3, PERFECT_TOL)
            && check_okay(b1, tgt_b1, PERFECT_TOL)
            && check_okay(p0, tgt_p0, PERFECT_TOL)
            && check_okay(p1, tgt_p1, PERFECT_TOL)
            && check_okay(s0, tgt_s0, PERFECT_TOL)
            && check_okay(s1, tgt_s1, PERFECT_TOL);

        self.perfect_results = BTreeMap::from([
            (String::from("a3"), a3),
            (String::from("b3"), b3),
            (String::from("b1"), b1),
            (String::from("p0"), p0),
            (String::from("p1"), p1),
            (String::from("s0"), s0),
            (String::from("s1"), s1),
        ]);

        let (_, a_div_r, _) = try_eval_kjeldsen_corr(
            l0_of, l0_mf, l0_mi, l0_orders, dnu, l0_mf, l0_mi, nu_max, b_pow,
            cfac,
        )?;
        let (_, a3_sol) = eval_cubic_corr(
            &all_obs_f, &all_obs_s, &all_mod_f, &all_mod_i, cfac,
        );
        let (_, b3_sol, b1_sol) = eval_combined_corr(
            &all_obs_f, &all_obs_s, &all_mod_f, &all_mod_i, cfac,
        );
        let (_, p0_sol, p1_sol) = eval_power_law_corr(
            &all_obs_f, &all_obs_s, &all_mod_f, &all_mod_i, l0_mf, l0_mi,
            nu_max, cfac,
        );
        let (_, s0_sol, s1_sol) = eval_sonoi_corr(
            &all_obs_f, &all_obs_s, &all_mod_f, &all_mod_i, l0_mf, l0_mi,
            nu_max, cfac,
        );
        let _ = l0_os;
        okay = check_okay(a_div_r, targets["target_a_div_r"], SOLAR_TOL)
            && a3_sol.is_finite()
            && a3_sol <= 0.0
            && b3_sol.is_finite()
            && b3_sol <= 0.0
            && p0_sol.is_finite()
            && p0_sol <= 0.0
            && s0_sol.is_finite()
            && s0_sol <= 0.0
            && s1_sol.is_finite()
            && s1_sol >= 0.0
            && okay;

        self.solar_results = BTreeMap::from([
            (String::from("a_div_r"), a_div_r),
            (String::from("a3"), a3_sol),
            (String::from("b3"), b3_sol),
            (String::from("b1"), b1_sol),
            (String::from("p0"), p0_sol),
            (String::from("p1"), p1_sol),
            (String::from("s0"), s0_sol),
            (String::from("s1"), s1_sol),
        ]);
        self.okay = okay;
        Ok(okay)
    }

    fn run_after_evolve(&mut self, model: &StarModel) -> Result<(), StarError> {
        let ctrl = self.ctrl.clone().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "surface_effects: extras_startup must run before \
                 extras_after_evolve",
            ))
        })?;
        let case_dir = self.case_dir.clone().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "surface_effects: missing case_dir",
            ))
        })?;
        if !ctrl.oscillation_code.trim().eq_ignore_ascii_case("adipls") {
            return Err(StarError::InvalidInput(format!(
                "surface_effects requires oscillation_code='adipls', got '{}'",
                ctrl.oscillation_code
            )));
        }
        if ctrl.l0_n_obs.len() < ctrl.nl[0] {
            return Err(StarError::InvalidInput(format!(
                "l0_n_obs length ({}) < nl[0] ({})",
                ctrl.l0_n_obs.len(),
                ctrl.nl[0]
            )));
        }
        let l0_orders = &ctrl.l0_n_obs[..ctrl.nl[0]];
        if l0_orders.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(StarError::InvalidInput(String::from(
                "l0_n_obs must contain positive finite orders",
            )));
        }
        self.raw_modes = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        self.matched_modes = [
            MatchedModes::default(),
            MatchedModes::default(),
            MatchedModes::default(),
            MatchedModes::default(),
        ];
        self.delta_nu_model = 0.0;
        self.extract_and_match(model, l0_orders)?;
        self.freqs_dat_path = Some(self.write_freqs_dat(&case_dir)?);
        let matched_freqs = [
            self.matched_modes[0].freqs.clone(),
            self.matched_modes[1].freqs.clone(),
            self.matched_modes[2].freqs.clone(),
            self.matched_modes[3].freqs.clone(),
        ];
        let matched_inertias = [
            self.matched_modes[0].inertias.clone(),
            self.matched_modes[1].inertias.clone(),
            self.matched_modes[2].inertias.clone(),
            self.matched_modes[3].inertias.clone(),
        ];
        let targets = self.targets.clone();
        let _ = self.evaluate_checks(
            &ctrl,
            &targets,
            &matched_freqs,
            &matched_inertias,
            l0_orders,
        )?;
        Ok(())
    }
}

impl AsteroExtras for SurfaceEffectsExtras {
    fn set_param(
        &mut self,
        _bundle: &mut InlistBundle,
        _ctrl: &AsteroSearchControls,
        _name: &str,
        _val: f64,
    ) -> Result<(), StarError> {
        Ok(())
    }

    fn set_constraint_value(
        &mut self,
        model: &StarModel,
        _ctrl: &AsteroSearchControls,
        name: &str,
    ) -> Result<f64, StarError> {
        star_get_history_output(model, name)
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.init_case()
    }

    fn extras_after_evolve(
        &mut self,
        model: &StarModel,
        _best_chi2: f64,
    ) -> Result<Option<String>, StarError> {
        let _ = M_SUN;
        self.run_after_evolve(model)?;
        Ok(None)
    }
}

impl StarExtras for SurfaceEffectsExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.set_case_dir(case_dir);
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.init_case()
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.run_after_evolve(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(order: i32, cyclic_freq: f64) -> OscResult {
        OscResult {
            el: 0,
            order,
            em: 0,
            inertia: 1.0e-7,
            cyclic_freq,
            growth_rate: 0.0,
        }
    }

    #[test]
    fn check_mode_match_respects_gyre_first_ok_vs_adipls_last_match() {
        let modes = [mode(4, 100.0), mode(4, 120.0)];
        // `astero_gyre` stops updating once `okay` becomes true.
        let (gyre_freq, gyre_ok) = check_mode_match(&modes, 4, 100.0, true);
        assert_eq!((gyre_freq, gyre_ok), (100.0, true));
        // `astero_adipls` updates on every matching mode so the last one wins.
        let (adipls_freq, adipls_ok) =
            check_mode_match(&modes, 4, 100.0, false);
        assert_eq!((adipls_freq, adipls_ok), (120.0, false));
        // When expected_freq <= 0, no mode is inspected and okay stays true.
        assert_eq!(check_mode_match(&modes, 4, -1.0, false), (0.0, true));
    }

    #[test]
    fn format_es26_16_matches_gfortran_signed_two_digit_exponent() {
        assert_eq!(format_es26_16(972.615), "    9.7261500000000001E+02");
        assert_eq!(format_es26_16(2.0e-3), "    2.0000000000000000E-03");
        assert_eq!(format_es26_16(0.0), "    0.0000000000000000E+00");
        assert_eq!(format_es26_16(-1.25e-12), "   -1.2499999999999999E-12");
        assert_eq!(format_es26_16(1.0e100), "   1.0000000000000000E+100");
    }
}
