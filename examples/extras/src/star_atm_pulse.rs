// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the eight remaining `tests/case_extras/star_atm_pulse.py`
//! handlers (`#1834`):
//!
//! - `star/gyre_in_mesa_bcep`
//! - `star/gyre_in_mesa_envelope`
//! - `star/gyre_in_mesa_ms`
//! - `star/gyre_in_mesa_rsg`
//! - `star/gyre_in_mesa_spb`
//! - `star/gyre_in_mesa_wd`
//! - `star/check_pulse_atm`
//! - `star/1.4M_ms_op_mono`
//!
//! `star/T_tau_gradr` lives in [`crate::t_tau_gradr`].

use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::{CLIGHT, CRAD, LSUN, MSUN, PI, RSUN, STANDARD_CGRAV};
use spyres_gyre::mesa::GyreMesa;
use spyres_gyre::mode::Mode;
use spyres_gyre::GyreError;
use spyres_math::pow;
use spyres_star::pulse::gyre_data::star_get_pulse_data_gyre;
use spyres_star::{
    export_fgong, AtmTTauOpacity, AtmTTauRelation, ExtrasDirective, StarError,
    StarExtras, StarModel,
};

use crate::rsp_format::fortran_e;
use crate::t_tau_gradr::{cycle_atm_t_tau_relation, eval_t_tau_q};

const SECONDS_PER_DAY: f64 = 24.0 * 3600.0;
const FGONG_ICONST: usize = 15;
const FGONG_IVAR: usize = 40;
const FGONG_IVERS: usize = 1300;
const DEFAULT_ATM_BUILD_TAU_OUTER: f64 = 1.0e-3;

/// Advances `atm_T_tau_opacity` through the upstream 3-way cycle
/// (`star/test_suite/check_pulse_atm/src/run_star_extras.f90:213-223`).
#[must_use]
pub const fn cycle_atm_t_tau_opacity(
    opacity: AtmTTauOpacity,
) -> AtmTTauOpacity {
    match opacity {
        AtmTTauOpacity::Fixed => AtmTTauOpacity::Iterated,
        AtmTTauOpacity::Iterated => AtmTTauOpacity::Varying,
        AtmTTauOpacity::Varying => AtmTTauOpacity::Fixed,
    }
}

/// Returns the canonical upstream MESA string for [`AtmTTauRelation`].
#[must_use]
pub const fn atm_t_tau_relation_name(
    relation: AtmTTauRelation,
) -> &'static str {
    match relation {
        AtmTTauRelation::Eddington => "Eddington",
        AtmTTauRelation::SolarHopf => "solar_Hopf",
        AtmTTauRelation::KrishnaSwamy => "Krishna_Swamy",
        AtmTTauRelation::TrampedachSolar => "Trampedach_solar",
    }
}

/// Parses `count` real numbers from a whitespace-delimited or fixed-width
/// 16-character FGONG body (`D`/`d`/`E`/`e` exponents).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if fewer than `count` floats can be
/// parsed or any token fails floating-point parsing.
pub fn parse_fgong_tokens(
    body: &str,
    count: usize,
) -> Result<Vec<f64>, StarError> {
    let raw = body.replace(['D', 'd'], "E");
    let parts: Vec<&str> = raw.split_whitespace().collect();
    if parts.len() >= count {
        let mut vals = Vec::with_capacity(count);
        for tok in parts.into_iter().take(count) {
            let v = tok.parse::<f64>().map_err(|e| {
                StarError::InvalidInput(format!(
                    "format of check.fgong not as expected (bad token '{tok}': {e})"
                ))
            })?;
            vals.push(v);
        }
        return Ok(vals);
    }
    let compact: String =
        raw.chars().filter(|&ch| ch != '\r' && ch != '\n').collect();
    let mut vals = Vec::with_capacity(count);
    let mut pos = 0_usize;
    while pos < compact.len() && vals.len() < count {
        let end = (pos + 16).min(compact.len());
        let chunk = compact[pos..end].trim();
        if !chunk.is_empty() {
            let v = chunk.parse::<f64>().map_err(|e| {
                StarError::InvalidInput(format!(
                    "format of check.fgong not as expected (bad field '{chunk}': {e})"
                ))
            })?;
            vals.push(v);
        }
        pos += 16;
    }
    if vals.len() < count {
        return Err(StarError::InvalidInput(String::from(
            "format of check.fgong not as expected",
        )));
    }
    Ok(vals)
}

/// Evaluates `need_to_save_profiles_now` matching upstream `do_one_check_model`
/// (`star/private/do_one_utils.f90:1524-1535`).
#[allow(clippy::cast_possible_wrap)]
fn eval_need_to_save_profiles_now(
    model: &StarModel,
    in_post_solve_checks: bool,
) -> bool {
    if !in_post_solve_checks || !model.controls.output.write_profiles_flag {
        return false;
    }
    let o = &model.controls.output;
    let mnum = model.model_number;
    let is_terminating = model.aux.step_hist.termination_code.is_some();
    let is_first_step = model.doing_first_model_of_run;
    let match_prof_model =
        o.profile_model >= 0 && (mnum as isize) == o.profile_model;
    is_terminating
        || match_prof_model
        || (o.profile_interval > 0
            && (is_first_step || mnum.is_multiple_of(o.profile_interval)))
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

fn t_check_profile_column(model: &StarModel) -> Vec<(String, Vec<f64>)> {
    let rel = model.controls.atm_t_tau_relation;
    let teff = model.teff;
    let mut vals = Vec::with_capacity(model.nz);
    for &tau_k in model.tau.iter().take(model.nz) {
        vals.push(teff * pow(0.75 * (tau_k + eval_t_tau_q(rel, tau_k)), 0.25));
    }
    vec![(String::from("T_check"), vals)]
}

/// One GYRE mode entry: `(n_pg, (re_freq_hz, im_freq_hz))`.
pub type GyreModeEntry = (i32, (f64, f64));

/// One GYRE step record: `(model_number, modes)`.
pub type GyreCallRecord = (usize, Vec<GyreModeEntry>);

/// Shared `GYRE`-in-MESA [`StarExtras`] handler used by the six
/// `star/gyre_in_mesa_*` cases (`bcep`, `envelope`, `ms`, `rsg`, `spb`, `wd`).
///
/// Mirrors `star/test_suite/gyre_in_mesa_ms/src/run_star_extras.f90:65-143`
/// and `star/job/gyre_in_mesa_extras_finish_step.inc:14-178`.
#[derive(Debug, Default, Clone)]
pub struct GyreInMesaStarExtras {
    gyre: Option<GyreMesa>,
    case_dir: Option<PathBuf>,
    mesa_dir: Option<PathBuf>,
    /// Number of modes recorded by the latest GYRE call (`s% ixtra3_array(1)`).
    pub num_results: usize,
    /// Radial mode orders `n_pg` from the latest GYRE call.
    pub ixtra1: Vec<i32>,
    /// Imaginary part of `md%freq('HZ')` (growth rate in Hz) from latest call.
    pub xtra1: Vec<f64>,
    /// Real part of `md%freq('HZ')` (frequency in Hz) from latest call.
    pub xtra2: Vec<f64>,
    /// Cycles to double (`freq / (2 * pi * growth)`) or `-1.0` when stable.
    pub xtra3: Vec<f64>,
    /// `(model_number, [(n_pg, (re_freq_hz, im_freq_hz))])` per GYRE call.
    pub calls: Vec<GyreCallRecord>,
}

impl GyreInMesaStarExtras {
    /// Constructs a new [`GyreInMesaStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            gyre: None,
            case_dir: None,
            mesa_dir: None,
            num_results: 0,
            ixtra1: Vec::new(),
            xtra1: Vec::new(),
            xtra2: Vec::new(),
            xtra3: Vec::new(),
            calls: Vec::new(),
        }
    }

    /// Sets an explicit `MESA_DIR` root used to construct `GYRE_DIR`.
    ///
    /// When unset, [`StarExtras::extras_startup`] checks `MESA_DIR` in the
    /// environment and falls back to `"mesa"`.
    #[must_use]
    pub fn with_mesa_dir(mut self, mesa_dir: PathBuf) -> Self {
        self.mesa_dir = Some(mesa_dir);
        self
    }

    fn resolve_mesa_dir(&self) -> String {
        if let Some(dir) = &self.mesa_dir {
            return dir.to_string_lossy().into_owned();
        }
        match std::env::var("MESA_DIR") {
            Ok(val) if !val.trim().is_empty() => val,
            _ => String::from("mesa"),
        }
    }

    fn process_mode(
        &mut self,
        model: &StarModel,
        model_number: usize,
        n_pg: i32,
        freq: f64,
        growth: f64,
    ) -> Result<(), StarError> {
        let freq_target = model.controls.x_ctrl[0];
        let growth_lim = model.controls.x_ctrl[1];
        let write_flag = model.controls.x_logical_ctrl[1];
        let freq_okay = (freq - freq_target).abs() < freq_target * 3.0e-2;
        let mut period = 0.0_f64;
        if growth_lim > 0.0 {
            if growth > 0.0 {
                period = 1.0 / freq;
                println!(
                    "{model_number:>8}{n_pg:>8}{}{:>20.4}{:>20.4}{:>20.4}\
                     {:>20.4}{:>20.4}",
                    fortran_e(freq, 20, 4),
                    period,
                    period / SECONDS_PER_DAY,
                    1.0 / (2.0 * PI * SECONDS_PER_DAY * growth),
                    (2.0 * PI * growth) / freq,
                    freq / (2.0 * PI * growth),
                );
                if freq_okay && growth < growth_lim {
                    println!(" matched target frequency");
                }
            } else {
                println!(
                    "{model_number:>8}{n_pg:>8}{}{:>20.4}{:>20.4}{:>20}",
                    fortran_e(freq, 20, 4),
                    period,
                    period / SECONDS_PER_DAY,
                    "stable",
                );
            }
        } else {
            println!(
                "{model_number:>8}{n_pg:>8}{}{:>20.4}{:>20.4}",
                fortran_e(freq, 20, 4),
                period,
                period / SECONDS_PER_DAY,
            );
            if freq_okay {
                println!(" matched target frequency");
            }
        }
        self.ixtra1.push(n_pg);
        self.xtra1.push(growth);
        self.xtra2.push(freq);
        self.xtra3.push(if growth > 0.0 {
            freq / (2.0 * PI * growth)
        } else {
            -1.0
        });
        if write_flag {
            return Err(StarError::InvalidInput(String::from(
                "gyre_in_mesa: x_logical_ctrl(2) writes eigenfunction files \
                 from md%grid(), md%xi_r, md%xi_h and md%dW_dx \
                 (star/job/gyre_in_mesa_extras_finish_step.inc:148-172), \
                 which is not yet enabled on the GyreInMesa runner (#170)",
            )));
        }
        Ok(())
    }

    fn run_gyre_step(&mut self, model: &StarModel) -> Result<(), StarError> {
        let x_int = &model.controls.x_integer_ctrl;
        let x_ctrl = &model.controls.x_ctrl;
        let x_log = &model.controls.x_logical_ctrl;
        if x_int.len() < 3 || x_ctrl.len() < 2 || x_log.len() < 2 {
            return Err(StarError::InvalidInput(format!(
                "gyre_in_mesa: expected len(x_integer_ctrl)>=3, \
                 len(x_ctrl)>=2, len(x_logical_ctrl)>=2; got {}, {}, {}",
                x_int.len(),
                x_ctrl.len(),
                x_log.len(),
            )));
        }
        let step_interval = x_int[0];
        let max_modes = usize::try_from(x_int[1].max(0)).unwrap_or(0);
        let degree_l = i32::try_from(x_int[2]).map_err(|_| {
            StarError::InvalidInput(format!(
                "gyre_in_mesa: x_integer_ctrl(3)={} overflows i32",
                x_int[2]
            ))
        })?;
        let growth_lim = x_ctrl[1];
        let model_number = model.model_number;

        let call_gyre =
            if eval_need_to_save_profiles_now(model, true) && x_log[0] {
                true
            } else if step_interval > 0 {
                let interval_u = usize::try_from(step_interval).unwrap_or(0);
                interval_u > 0 && model_number.is_multiple_of(interval_u)
            } else {
                false
            };
        self.num_results = 0;
        if !call_gyre {
            return Ok(());
        }

        let Some(gyre) = self.gyre.as_mut() else {
            return Err(StarError::InvalidInput(String::from(
                "gyre_in_mesa: extras_finish_step called before \
                 extras_startup initialized GyreMesa",
            )));
        };

        let (global_data, point_data) =
            star_get_pulse_data_gyre(model, false, false, false)
                .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        gyre.set_model(
            &global_data,
            &point_data,
            model.controls.gyre_data_schema,
        )
        .map_err(|e| StarError::InvalidInput(format!("gyre_in_mesa: {e}")))?;

        if growth_lim > 0.0 {
            println!(
                "{:>8}{:>8}{:>20}{:>20}{:>20}{:>20}{:>20}{:>20}",
                "model",
                "order",
                "freq (Hz)",
                "P (sec)",
                "P (day)",
                "growth (day)",
                "growth",
                "cycles to double",
            );
        } else {
            println!(
                "{:>8}{:>8}{:>20}{:>20}{:>20}",
                "model", "order", "freq (Hz)", "P (sec)", "P (day)",
            );
        }

        let mut found_modes: Vec<GyreModeEntry> = Vec::new();
        let mut cb = |md: &Mode<'_>| -> Result<i32, GyreError> {
            let freq = md.freq("HZ")?;
            found_modes.push((md.n_pg, (freq.re, freq.im)));
            Ok(0)
        };
        gyre.get_modes(degree_l, &mut cb).map_err(|e| {
            StarError::InvalidInput(format!("gyre_in_mesa: {e}"))
        })?;

        self.calls.push((model_number, found_modes.clone()));
        self.ixtra1.clear();
        self.xtra1.clear();
        self.xtra2.clear();
        self.xtra3.clear();
        let mut num_written = 0_usize;
        for (n_pg, (freq, growth)) in found_modes {
            if num_written >= max_modes {
                continue;
            }
            num_written += 1;
            self.process_mode(model, model_number, n_pg, freq, growth)?;
        }
        self.num_results = num_written;
        Ok(())
    }
}

impl StarExtras for GyreInMesaStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        if model.job.create_pre_ms_model {
            return Ok(());
        }
        let Some(case_dir) = self.case_dir.as_ref() else {
            return Err(StarError::InvalidInput(String::from(
                "gyre_in_mesa: set_staged_case_dir was not called before \
                 extras_startup (trait/runner gap tracked in #1833)",
            )));
        };
        let gyre_in_path = case_dir.join("gyre.in");
        let gyre_in = fs::read_to_string(&gyre_in_path).map_err(|e| {
            StarError::IoError(format!(
                "gyre_in_mesa: failed reading '{}': {e}",
                gyre_in_path.display()
            ))
        })?;
        let mut gyre = GyreMesa::init(&gyre_in).map_err(|e| {
            StarError::InvalidInput(format!("gyre_in_mesa: {e}"))
        })?;
        let mesa_dir = self.resolve_mesa_dir();
        set_mesa_constants(&mut gyre, &mesa_dir).map_err(|e| {
            StarError::InvalidInput(format!("gyre_in_mesa: {e}"))
        })?;
        self.gyre = Some(gyre);
        Ok(())
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if model.job.create_pre_ms_model {
            return ExtrasDirective::KeepGoing;
        }
        match self.run_gyre_step(model) {
            Ok(()) => ExtrasDirective::KeepGoing,
            Err(err) => ExtrasDirective::Error(err.to_string()),
        }
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if model.job.create_pre_ms_model {
            return Ok(());
        }
        self.gyre = None;
        Ok(())
    }
}

/// FGONG exported atmosphere $T(\tau)$ RMS check and control cycler for
/// `star/test_suite/check_pulse_atm`.
///
/// Mirrors `star/test_suite/check_pulse_atm/src/run_star_extras.f90:39-324`.
#[derive(Debug, Default, Clone)]
pub struct CheckPulseAtmStarExtras {
    case_dir: Option<PathBuf>,
    /// Set to `true` if any checked FGONG model exceeds `controls.x_ctrl[0]`.
    pub failed: bool,
    /// Most recent FGONG outer-zone RMS temperature difference in K.
    pub last_t_rms: Option<f64>,
}

impl CheckPulseAtmStarExtras {
    /// Constructs a new [`CheckPulseAtmStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            case_dir: None,
            failed: false,
            last_t_rms: None,
        }
    }

    /// Parses an FGONG v1300 payload, evaluates $T_{\mathrm{rms}}$ in K over
    /// $\tau \le 0.1$, and sets `self.failed` when the RMS exceeds `x_ctrl_1`.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if the header or numeric body does
    /// not match FGONG v1300 (`iconst = 15`, `ivar = 40`, `ivers = 1300`).
    #[allow(clippy::cast_precision_loss)]
    pub fn compute_fgong_t_rms(
        &mut self,
        fgong_text: &str,
        atm_build_tau_outer: f64,
        relation: AtmTTauRelation,
        x_ctrl_1: f64,
    ) -> Result<f64, StarError> {
        let lines: Vec<&str> = fgong_text.lines().collect();
        if lines.len() < 5 {
            return Err(StarError::InvalidInput(String::from(
                "format of check.fgong not as expected",
            )));
        }
        let hdr: Result<Vec<usize>, _> = lines[4]
            .split_whitespace()
            .map(str::parse::<usize>)
            .collect();
        let hdr = hdr.map_err(|_| {
            StarError::InvalidInput(String::from(
                "format of check.fgong not as expected",
            ))
        })?;
        if hdr.len() < 4 {
            return Err(StarError::InvalidInput(String::from(
                "format of check.fgong not as expected",
            )));
        }
        let (nz, iconst, ivar, ivers) = (hdr[0], hdr[1], hdr[2], hdr[3]);
        if iconst != FGONG_ICONST || ivar != FGONG_IVAR || ivers != FGONG_IVERS
        {
            return Err(StarError::InvalidInput(String::from(
                "format of check.fgong not as expected",
            )));
        }
        let body = lines[5..].join(" ");
        let needed = FGONG_ICONST
            .checked_add(nz.checked_mul(ivar).ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "format of check.fgong not as expected",
                ))
            })?)
            .ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "format of check.fgong not as expected",
                ))
            })?;
        let tokens = parse_fgong_tokens(&body, needed)?;
        let teff = tokens[13];
        let mut t_rms = 0.0_f64;
        let mut tau = atm_build_tau_outer;
        let mut n = 0_usize;
        let offset = FGONG_ICONST;
        if nz > 1 {
            for k in 0..(nz - 1) {
                let base_k = offset + k * ivar;
                let base_kp1 = base_k + ivar;
                let t_check = teff
                    * pow(0.75 * (tau + eval_t_tau_q(relation, tau)), 0.25);
                let t_face = tokens[base_k + 2];
                let diff = t_face - t_check;
                t_rms += diff * diff;
                n += 1;
                tau += (0.25 * (tokens[base_k + 4] + tokens[base_kp1 + 4]))
                    * (tokens[base_k + 7] + tokens[base_kp1 + 7])
                    * (tokens[base_k] - tokens[base_kp1]);
                if tau > 0.1 {
                    break;
                }
            }
        }
        let res = (t_rms / (n as f64)).sqrt();
        self.last_t_rms = Some(res);
        if res > x_ctrl_1 {
            self.failed = true;
        }
        Ok(res)
    }

    fn run_check_model(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let model_number = model.model_number;
        let mut next_rel: Option<AtmTTauRelation> = None;
        let mut next_opacity: Option<AtmTTauOpacity> = None;

        if model_number.is_multiple_of(5) {
            let Some(case_dir) = self.case_dir.clone() else {
                return Err(StarError::InvalidInput(String::from(
                    "check_pulse_atm: set_staged_case_dir was not called \
                     before extras_check_model",
                )));
            };
            let rel = model.controls.atm_t_tau_relation;
            let fgong_text = export_fgong(
                model,
                model.controls.add_center_point_to_pulse_data,
                false,
                model.controls.add_atmosphere_to_pulse_data,
            )
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
            let fgong_path = case_dir.join("check.fgong");
            fs::write(&fgong_path, &fgong_text).map_err(|e| {
                StarError::IoError(format!(
                    "check_pulse_atm: failed writing '{}': {e}",
                    fgong_path.display()
                ))
            })?;
            let target = model.controls.x_ctrl.first().copied().unwrap_or(1.0);
            let t_rms = self.compute_fgong_t_rms(
                &fgong_text,
                DEFAULT_ATM_BUILD_TAU_OUTER,
                rel,
                target,
            )?;
            if t_rms > target {
                println!(
                    "T_rms larger than target:  {} {t_rms} {target}",
                    atm_t_tau_relation_name(rel)
                );
            }
            next_rel = Some(cycle_atm_t_tau_relation(rel));
        }

        if model_number.is_multiple_of(20) {
            next_opacity =
                Some(cycle_atm_t_tau_opacity(model.controls.atm_t_tau_opacity));
        }

        if next_rel.is_some() || next_opacity.is_some() {
            model.apply_extras_controls_diff("extras:check_pulse_atm", |c| {
                if let Some(rel) = next_rel {
                    c.atm_t_tau_relation = rel;
                }
                if let Some(op) = next_opacity {
                    c.atm_t_tau_opacity = op;
                }
            });
        }
        Ok(())
    }
}

impl StarExtras for CheckPulseAtmStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        self.failed = false;
        self.last_t_rms = None;
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        match self.run_check_model(model) {
            Ok(()) => ExtrasDirective::KeepGoing,
            Err(err) => ExtrasDirective::Error(err.to_string()),
        }
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        Ok(t_check_profile_column(model))
    }

    fn extras_after_evolve(
        &mut self,
        _model: &mut StarModel,
    ) -> Result<(), StarError> {
        if !self.failed {
            println!("all values are within tolerance");
        }
        Ok(())
    }
}

/// OP monochromatic opacity data-path check and partial-derivative profile
/// columns for `star/test_suite/1.4M_ms_op_mono`.
///
/// Mirrors `star/test_suite/1.4M_ms_op_mono/src/run_star_extras.f90:38-202`.
#[derive(Debug, Default, Clone, Copy)]
pub struct MsOpMonoStarExtras;

impl MsOpMonoStarExtras {
    /// Constructs a new [`MsOpMonoStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl StarExtras for MsOpMonoStarExtras {
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let op_path = model.controls.op_mono.op_mono_data_path.trim();
        if op_path.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "1.4M_ms_op_mono: op_mono_data_path is empty",
            )));
        }
        let a06_file = Path::new(op_path).join("a06.140");
        if !a06_file.is_file() {
            return Err(StarError::IoError(format!(
                "control op_mono_data_path = \"{op_path}\": the file \
                 \"{}\" does not exist",
                a06_file.display()
            )));
        }
        Ok(())
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let nz = model.nz;
        let mut col_d = Vec::with_capacity(nz);
        let mut col_t = Vec::with_capacity(nz);
        for k in 0..nz {
            let op = model.opacity[k];
            col_d.push(model.d_opacity_dlnd[k] / op);
            col_t.push(model.d_opacity_dlnt[k] / op);
        }
        Ok(vec![
            (String::from("dlnkap_dlnd"), col_d),
            (String::from("dlnkap_dlnT"), col_t),
        ])
    }
}

/// Constructs the `star/1.4M_ms_op_mono` [`StarExtras`] handler.
#[must_use]
pub const fn ms_op_mono_extras() -> MsOpMonoStarExtras {
    MsOpMonoStarExtras::new()
}

/// Constructs the `star/check_pulse_atm` [`StarExtras`] handler.
#[must_use]
pub const fn check_pulse_atm_extras() -> CheckPulseAtmStarExtras {
    CheckPulseAtmStarExtras::new()
}

/// Constructs a `star/gyre_in_mesa_*` [`StarExtras`] handler.
#[must_use]
pub const fn gyre_in_mesa_extras() -> GyreInMesaStarExtras {
    GyreInMesaStarExtras::new()
}
