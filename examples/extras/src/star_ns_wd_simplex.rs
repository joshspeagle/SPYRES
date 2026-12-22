// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream neutron-star TOV gravity, white-dwarf cooling/nova-burst,
//! overshoot mesh-refinement, and solar simplex calibration `StarExtras` ports
//! (`#1834`, ported from `tests/case_extras/star_ns_wd_simplex.py`).
//!
//! Covers:
//! - `star/test_suite/ns_c/src/run_star_extras.f90:37-151`
//! - `star/test_suite/ns_c/src/other_cgrav.inc:5-48`
//! - `star/test_suite/ns_h/src/run_star_extras.f90:37-151`
//! - `star/test_suite/ns_he/src/run_star_extras.f90:37-151`
//! - `star/test_suite/wd_cool_0.6M/src/run_star_extras.f90:39-172`
//! - `star/test_suite/wd_nova_burst/src/run_star_extras.f90:32-194`
//! - `star/test_suite/1M_pre_ms_to_wd/src/run_star_extras.f90:42-158`
//! - `star/test_suite/1M_pre_ms_to_wd/src/xtra_coeff_os/xtra_coeff_os_controls.inc:4`
//! - `star/test_suite/1M_pre_ms_to_wd/src/xtra_coeff_os/xtra_coeff_os.inc:2-256`
//! - `star/test_suite/simplex_solar_calibration/src/run_star_extras.f90:41-251`
//! - `star/test_suite/simplex_solar_calibration/src/simplex_search_run_support.f90`
//!   lines `600-633` and `1671-1800`

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use spyres_const::{MixingType, RSUN, SECYER};
use spyres_interp1d::{interp_pm, interp_value};
use spyres_math::{exp10, log10, tanh};
use spyres_star::inlist::runner::install_star_aux_hooks;
use spyres_star::io::report::{cached_photosphere_info, surface_avg_x_slot};
use spyres_star::mesh::functions::{
    OtherMeshFunctionColumn, OtherMeshFunctionsHandle, OtherMeshFunctionsHook,
};
use spyres_star::mesh::support::{
    OtherMeshDeltaCoeffFactorHandle, OtherMeshDeltaCoeffFactorHook,
};
use spyres_star::state::aux_hooks::StarModelHookHandle;
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

use crate::rsp_format::fortran_e;
use crate::star_mixing_init::TovCgravHook;

/// 0-based indices into `model.aux.eps_nuc_categories` matching
/// `spyres_chem::CATEGORY_NAME` (`ipp`, `cno`, `tri_alpha`).
const CATEGORY_PP: usize = 0;
const CATEGORY_CNO: usize = 1;
const CATEGORY_3ALF: usize = 2;

const SOLAR_CSOUND_HEADER_LINES: usize = 11;
const SOLAR_CSOUND_NPTS: usize = 79;
const SOLAR_CSOUND_MIN_R: f64 = 0.094;
const SOLAR_CSOUND_MAX_R: f64 = 0.94;

fn parse_fortran_float(raw: &str) -> Result<f64, StarError> {
    let cleaned = raw.trim().replace(['D', 'd'], "e");
    cleaned.parse::<f64>().map_err(|e| {
        StarError::InvalidInput(format!("invalid Fortran real '{raw}': {e}"))
    })
}

fn zbar_div_abar_column(model: &StarModel) -> Vec<f64> {
    let nz = model.nz;
    let mut out = Vec::with_capacity(nz);
    for k in 0..nz {
        out.push(model.zbar[k] / model.abar[k]);
    }
    out
}

/// Tolman-Oppenheimer-Volkoff `other_cgrav` hook shared by `ns_c`, `ns_h`, and
/// `ns_he` (`star/test_suite/ns_c/src/other_cgrav.inc:5-48`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NeutronStarEnvStarExtras;

impl NeutronStarEnvStarExtras {
    /// Constructs a new neutron-star envelope handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl StarExtras for NeutronStarEnvStarExtras {
    fn other_cgrav_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(TovCgravHook))
    }
}

/// Computes `zbar_div_abar` and `eosPC_fraction` profile columns and returns
/// `(columns, max_frac, kmax_1based)`
/// (`star/test_suite/wd_cool_0.6M/src/run_star_extras.f90:118-160`).
#[must_use]
pub fn compute_wd_cool_columns(
    model: &StarModel,
) -> (Vec<(String, Vec<f64>)>, f64, usize) {
    let nz = model.nz;
    let z_div_a = zbar_div_abar_column(model);
    let mut pc_col = Vec::with_capacity(nz);
    let mut max_frac = 0.0_f64;
    let mut kmax = 0_usize;
    for (k, &frac) in model.aux.eos_frac_pc.iter().enumerate().take(nz) {
        pc_col.push(frac);
        if frac > max_frac {
            max_frac = frac;
            kmax = k + 1;
        }
    }
    (
        vec![
            (String::from("zbar_div_abar"), z_div_a),
            (String::from("eosPC_fraction"), pc_col),
        ],
        max_frac,
        kmax,
    )
}

/// `zbar_div_abar` and `eosPC_fraction` profile columns from
/// `star/test_suite/wd_cool_0.6M/src/run_star_extras.f90:39-172`.
#[derive(Debug, Default)]
pub struct WdCool06MStarExtras {
    stats: Mutex<(f64, usize)>,
}

impl WdCool06MStarExtras {
    /// Constructs a new `wd_cool_0.6M` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stats: Mutex::new((0.0, 0)),
        }
    }

    /// Returns the peak `eosPC_fraction` seen in the last profile evaluation.
    #[must_use]
    pub fn max_frac(&self) -> f64 {
        self.stats.lock().map_or(0.0, |g| g.0)
    }

    /// Returns the 1-based cell index of the peak `eosPC_fraction`.
    #[must_use]
    pub fn kmax_1based(&self) -> usize {
        self.stats.lock().map_or(0, |g| g.1)
    }
}

impl StarExtras for WdCool06MStarExtras {
    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let (cols, max_frac, kmax) = compute_wd_cool_columns(model);
        let mut guard = self.stats.lock().map_err(|_| {
            StarError::InvalidInput(String::from("wd_cool_0.6M mutex poisoned"))
        })?;
        *guard = (max_frac, kmax);
        Ok(cols)
    }
}

/// Classical-nova $L_{\mathrm{phot}}$ burst counter and termination hook from
/// `star/test_suite/wd_nova_burst/src/run_star_extras.f90:32-194`.
#[derive(Debug, Clone)]
pub struct WdNovaBurstStarExtras {
    /// Number of bursts observed so far.
    pub num_bursts: i32,
    /// Whether the hook is waiting for the next luminosity peak.
    pub waiting_for_burst: bool,
    /// Burst luminosity threshold in $L_\odot$.
    pub l_burst: f64,
    /// Post-burst quiescence luminosity threshold in $L_\odot$.
    pub l_between: f64,
}

impl Default for WdNovaBurstStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl WdNovaBurstStarExtras {
    /// Constructs a new `wd_nova_burst` handler with upstream thresholds.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_bursts: 0,
            waiting_for_burst: true,
            l_burst: 1.0e4,
            l_between: 1.0e3,
        }
    }
}

impl StarExtras for WdNovaBurstStarExtras {
    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !restart {
            self.num_bursts = 0;
            self.waiting_for_burst = true;
        }
        Ok(())
    }

    fn other_photo_read(
        &mut self,
        _model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        if records.len() != 1 {
            return Err(StarError::InvalidInput(format!(
                "wd_nova_burst: expected 1 photo record, got {}",
                records.len()
            )));
        }
        let rec = &records[0];
        if rec.len() != 8 {
            return Err(StarError::InvalidInput(format!(
                "wd_nova_burst: expected 8-byte photo record, got {} bytes",
                rec.len()
            )));
        }
        let num_bytes: [u8; 4] = [rec[0], rec[1], rec[2], rec[3]];
        let wait_bytes: [u8; 4] = [rec[4], rec[5], rec[6], rec[7]];
        self.num_bursts = i32::from_le_bytes(num_bytes);
        self.waiting_for_burst = i32::from_le_bytes(wait_bytes) != 0;
        Ok(())
    }

    fn other_photo_write(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        let mut buf = Vec::with_capacity(8);
        buf.extend_from_slice(&self.num_bursts.to_le_bytes());
        buf.extend_from_slice(&i32::from(self.waiting_for_burst).to_le_bytes());
        Ok(vec![buf])
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let l_phot = match cached_photosphere_info(model) {
            Ok(info) => info.l_lsun,
            Err(err) => return ExtrasDirective::Error(err.to_string()),
        };
        if l_phot > self.l_burst {
            if self.waiting_for_burst {
                self.num_bursts += 1;
                self.waiting_for_burst = false;
            }
        } else if l_phot < self.l_between {
            let done = self.num_bursts >= 1;
            self.waiting_for_burst = true;
            if done {
                // `star/test_suite/wd_nova_burst/src/run_star_extras.f90:121-125`
                // sets `s% termination_code = t_extras_check_model`.
                eprintln!("extras_check_model: have finished burst");
                return ExtrasDirective::Terminate(String::from(
                    "extras_check_model",
                ));
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        Ok(vec![(
            String::from("zbar_div_abar"),
            zbar_div_abar_column(model),
        )])
    }
}

/// Parsed `&xtra_coeff_os` namelist controls for `1M_pre_ms_to_wd`.
#[derive(Debug, Clone, PartialEq)]
pub struct XtraCoeffOsParams {
    /// Central He-4 fraction below which overshoot refinement is full strength.
    pub full_on: f64,
    /// Central He-4 fraction above which overshoot refinement turns off.
    pub full_off: f64,
    /// Coefficient above non-burning convective zones.
    pub above_nonburn: f64,
    /// Coefficient below non-burning convective zones.
    pub below_nonburn: f64,
    /// Coefficient above H-burning convective zones.
    pub above_burn_h: f64,
    /// Coefficient below H-burning convective zones.
    pub below_burn_h: f64,
    /// Coefficient above He-burning convective zones.
    pub above_burn_he: f64,
    /// Coefficient below He-burning convective zones.
    pub below_burn_he: f64,
    /// Coefficient above metal-burning convective zones.
    pub above_burn_z: f64,
    /// Coefficient below metal-burning convective zones.
    pub below_burn_z: f64,
    /// Extra distance (in `H_P`) above non-burning convective zones.
    pub dist_above_nonburn: f64,
    /// Extra distance (in `H_P`) below non-burning convective zones.
    pub dist_below_nonburn: f64,
    /// Extra distance (in `H_P`) above H-burning convective zones.
    pub dist_above_burn_h: f64,
    /// Extra distance (in `H_P`) below H-burning convective zones.
    pub dist_below_burn_h: f64,
    /// Extra distance (in `H_P`) above He-burning convective zones.
    pub dist_above_burn_he: f64,
    /// Extra distance (in `H_P`) below He-burning convective zones.
    pub dist_below_burn_he: f64,
    /// Extra distance (in `H_P`) above metal-burning convective zones.
    pub dist_above_burn_z: f64,
    /// Extra distance (in `H_P`) below metal-burning convective zones.
    pub dist_below_burn_z: f64,
}

impl Default for XtraCoeffOsParams {
    fn default() -> Self {
        Self {
            full_on: 1.0e-4,
            full_off: 0.1,
            above_nonburn: 1.0,
            below_nonburn: 1.0,
            above_burn_h: 1.0,
            below_burn_h: 1.0,
            above_burn_he: 1.0,
            below_burn_he: 1.0,
            above_burn_z: 1.0,
            below_burn_z: 1.0,
            dist_above_nonburn: 0.2,
            dist_below_nonburn: 0.2,
            dist_above_burn_h: 0.2,
            dist_below_burn_h: 0.2,
            dist_above_burn_he: 0.2,
            dist_below_burn_he: 0.2,
            dist_above_burn_z: 0.2,
            dist_below_burn_z: 0.2,
        }
    }
}

impl XtraCoeffOsParams {
    fn set_by_key(&mut self, key_low: &str, val: f64) -> Result<(), StarError> {
        let slot = match key_low {
            "xtra_coef_os_full_on" => &mut self.full_on,
            "xtra_coef_os_full_off" => &mut self.full_off,
            "xtra_coef_os_above_nonburn" => &mut self.above_nonburn,
            "xtra_coef_os_below_nonburn" => &mut self.below_nonburn,
            "xtra_coef_os_above_burn_h" => &mut self.above_burn_h,
            "xtra_coef_os_below_burn_h" => &mut self.below_burn_h,
            "xtra_coef_os_above_burn_he" => &mut self.above_burn_he,
            "xtra_coef_os_below_burn_he" => &mut self.below_burn_he,
            "xtra_coef_os_above_burn_z" => &mut self.above_burn_z,
            "xtra_coef_os_below_burn_z" => &mut self.below_burn_z,
            "xtra_dist_os_above_nonburn" => &mut self.dist_above_nonburn,
            "xtra_dist_os_below_nonburn" => &mut self.dist_below_nonburn,
            "xtra_dist_os_above_burn_h" => &mut self.dist_above_burn_h,
            "xtra_dist_os_below_burn_h" => &mut self.dist_below_burn_h,
            "xtra_dist_os_above_burn_he" => &mut self.dist_above_burn_he,
            "xtra_dist_os_below_burn_he" => &mut self.dist_below_burn_he,
            "xtra_dist_os_above_burn_z" => &mut self.dist_above_burn_z,
            "xtra_dist_os_below_burn_z" => &mut self.dist_below_burn_z,
            other => {
                return Err(StarError::InvalidInput(format!(
                    "Unknown &xtra_coeff_os control: '{other}'"
                )));
            }
        };
        *slot = val;
        Ok(())
    }

    fn all_coeffs_unity(&self) -> bool {
        [
            self.above_nonburn,
            self.below_nonburn,
            self.above_burn_h,
            self.below_burn_h,
            self.above_burn_he,
            self.below_burn_he,
            self.above_burn_z,
            self.below_burn_z,
        ]
        .into_iter()
        .all(|v| (v - 1.0).abs() == 0.0)
    }

    fn select_pair(
        &self,
        below: bool,
        max_eps: f64,
        eps_h: f64,
        eps_he: f64,
    ) -> (f64, f64) {
        if max_eps < 1.0 {
            if below {
                (self.below_nonburn, self.dist_below_nonburn)
            } else {
                (self.above_nonburn, self.dist_above_nonburn)
            }
        } else if eps_h > 0.5 * max_eps {
            if below {
                (self.below_burn_h, self.dist_below_burn_h)
            } else {
                (self.above_burn_h, self.dist_above_burn_h)
            }
        } else if eps_he > 0.5 * max_eps {
            if below {
                (self.below_burn_he, self.dist_below_burn_he)
            } else {
                (self.above_burn_he, self.dist_above_burn_he)
            }
        } else if below {
            (self.below_burn_z, self.dist_below_burn_z)
        } else {
            (self.above_burn_z, self.dist_above_burn_z)
        }
    }
}

/// Reads `inlist_xtra_coeff_os` namelist controls from `case_dir`
/// (`star/test_suite/1M_pre_ms_to_wd/src/xtra_coeff_os/xtra_coeff_os.inc:2-49`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on I/O failure, missing namelist,
/// malformed lines, or unknown control keys.
pub fn read_inlist_xtra_coeff_os(
    case_dir: &Path,
) -> Result<XtraCoeffOsParams, StarError> {
    let nml_path = case_dir.join("inlist_xtra_coeff_os");
    let raw = fs::read_to_string(&nml_path).map_err(|e| {
        StarError::InvalidInput(format!(
            "failed reading {}: {e}",
            nml_path.display()
        ))
    })?;
    let mut params = XtraCoeffOsParams::default();
    let mut in_nml = false;
    let mut found = false;
    for raw_line in raw.lines() {
        let code = raw_line.split('!').next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        let low = code.to_ascii_lowercase();
        if !in_nml {
            if low.starts_with("&xtra_coeff_os") {
                in_nml = true;
                found = true;
            }
            continue;
        }
        if low.starts_with('/') {
            break;
        }
        let Some((key, val_str)) = code.split_once('=') else {
            return Err(StarError::InvalidInput(format!(
                "Malformed &xtra_coeff_os line: '{code}'"
            )));
        };
        let key_low = key.trim().to_ascii_lowercase();
        let val = parse_fortran_float(val_str.trim().trim_end_matches(','))?;
        params.set_by_key(&key_low, val)?;
    }
    if !found {
        return Err(StarError::InvalidInput(format!(
            "Missing &xtra_coeff_os namelist in {}",
            nml_path.display()
        )));
    }
    Ok(params)
}

#[derive(Debug, Default)]
struct PreMsSharedState {
    params: XtraCoeffOsParams,
    loaded: bool,
    case_dir: Option<PathBuf>,
}

struct PreMsMeshDeltaHook {
    shared: Arc<Mutex<PreMsSharedState>>,
}

impl OtherMeshDeltaCoeffFactorHook for PreMsMeshDeltaHook {
    fn eval_mesh_delta_coeff_factor(
        &self,
        model: &StarModel,
        factors: &mut [f64],
    ) -> Result<(), StarError> {
        let params = {
            let mut guard = self.shared.lock().map_err(|_| {
                StarError::InvalidInput(String::from(
                    "1M_pre_ms_to_wd mutex poisoned",
                ))
            })?;
            if !guard.loaded {
                if let Some(dir) = guard.case_dir.as_deref() {
                    if dir.join("inlist_xtra_coeff_os").is_file() {
                        guard.params = read_inlist_xtra_coeff_os(dir)?;
                        guard.loaded = true;
                    }
                }
            }
            guard.params.clone()
        };
        eval_xtra_coeff_os_factors(model, &params, factors)
    }
}

/// Evaluates `mesh_delta_coeff_factor(1:nz)` in place using both
/// surface-to-center and center-to-surface passes from `xtra_coeff_os.inc`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `he4` is missing from
/// `model.iso_names` or `factors` is shorter than `model.nz`.
#[allow(clippy::too_many_lines)]
pub fn eval_xtra_coeff_os_factors(
    model: &StarModel,
    params: &XtraCoeffOsParams,
    factors: &mut [f64],
) -> Result<(), StarError> {
    let nz = model.nz;
    if nz == 0 || params.all_coeffs_unity() {
        return Ok(());
    }
    if factors.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "1M_pre_ms_to_wd: factors len {} < nz {nz}",
            factors.len()
        )));
    }
    let he4_slot = model
        .iso_names
        .iter()
        .position(|name| name.eq_ignore_ascii_case("he4"))
        .ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "1M_pre_ms_to_wd: isotope 'he4' missing from net",
            ))
        })?;
    let he_cntr = model.cell_xa(nz - 1)[he4_slot];
    let alfa_os = if he_cntr >= params.full_off {
        0.0
    } else if he_cntr <= params.full_on {
        1.0
    } else {
        (params.full_off - he_cntr) / (params.full_off - params.full_on)
    };
    if alfa_os == 0.0 {
        return Ok(());
    }

    // Pass 1: surface to center (`:97-174`).
    let mut in_conv = model.mixing_type[0] == MixingType::ConvectiveMixing;
    let mut k = 1_usize;
    let mut max_eps = -1.0e99_f64;
    let mut eps_h = max_eps;
    let mut eps_he = max_eps;
    while k < nz {
        let eps = model.eps_nuc[k];
        if in_conv {
            if model.mixing_type[k] == MixingType::ConvectiveMixing {
                if eps > max_eps {
                    max_eps = eps;
                    let cats = model.aux.eps_nuc_categories[k];
                    eps_h = cats[CATEGORY_PP] + cats[CATEGORY_CNO];
                    eps_he = cats[CATEGORY_3ALF];
                }
            } else {
                in_conv = false;
                let (c_raw, xtra_dist) =
                    params.select_pair(true, max_eps, eps_h, eps_he);
                let coef = c_raw * alfa_os + (1.0 - alfa_os);
                if coef > 0.0 && (coef - 1.0).abs() > 0.0 {
                    loop {
                        if model.mixing_type[k] != MixingType::OvershootMixing {
                            break;
                        }
                        if coef < factors[k] {
                            factors[k] = coef;
                        }
                        if k == nz - 1 {
                            break;
                        }
                        k += 1;
                    }
                    if xtra_dist > 0.0 {
                        let hp = model.peos[k] / (model.rho[k] * model.grav[k]);
                        let r_extra = (model.r[k] - xtra_dist * hp).max(0.0);
                        loop {
                            if model.r[k] < r_extra {
                                break;
                            }
                            if coef < factors[k] {
                                factors[k] = coef;
                            }
                            if k == nz - 1 {
                                break;
                            }
                            k += 1;
                        }
                    }
                }
            }
        } else if model.mixing_type[k] == MixingType::ConvectiveMixing {
            in_conv = true;
            max_eps = eps;
        }
        k += 1;
    }

    // Pass 2: center to surface (`:177-255`).
    if nz < 2 {
        return Ok(());
    }
    in_conv = model.mixing_type[nz - 1] == MixingType::ConvectiveMixing;
    let mut k_i = isize::try_from(nz - 2).map_err(|_| {
        StarError::InvalidInput(format!("1M_pre_ms_to_wd: nz overflow ({nz})"))
    })?;
    max_eps = -1.0e99_f64;
    eps_h = max_eps;
    eps_he = max_eps;
    while k_i >= 0 {
        let Ok(mut idx) = usize::try_from(k_i) else {
            break;
        };
        let eps = model.eps_nuc[idx];
        if in_conv {
            if model.mixing_type[idx] == MixingType::ConvectiveMixing {
                if eps > max_eps {
                    max_eps = eps;
                    let cats = model.aux.eps_nuc_categories[idx];
                    eps_h = cats[CATEGORY_PP] + cats[CATEGORY_CNO];
                    eps_he = cats[CATEGORY_3ALF];
                }
            } else {
                in_conv = false;
                let (c_raw, xtra_dist) =
                    params.select_pair(false, max_eps, eps_h, eps_he);
                let coef = c_raw * alfa_os + (1.0 - alfa_os);
                if coef > 0.0 && (coef - 1.0).abs() > 0.0 {
                    loop {
                        if model.mixing_type[idx] != MixingType::OvershootMixing
                        {
                            break;
                        }
                        if coef < factors[idx] {
                            factors[idx] = coef;
                        }
                        if idx == 0 {
                            break;
                        }
                        idx -= 1;
                    }
                    if xtra_dist > 0.0 {
                        let hp = model.peos[idx]
                            / (model.rho[idx] * model.grav[idx]);
                        let r_extra =
                            (model.r[idx] + xtra_dist * hp).min(model.r[0]);
                        loop {
                            if model.r[idx] > r_extra {
                                break;
                            }
                            if coef < factors[idx] {
                                factors[idx] = coef;
                            }
                            if idx == 0 {
                                break;
                            }
                            idx -= 1;
                        }
                    }
                }
            }
        } else if model.mixing_type[idx] == MixingType::ConvectiveMixing {
            in_conv = true;
            max_eps = eps;
        }
        k_i = isize::try_from(idx).unwrap_or(0) - 1;
    }
    Ok(())
}

/// Overshoot `other_mesh_delta_coeff_factor` hook and `&xtra_coeff_os` reader
/// for `star/test_suite/1M_pre_ms_to_wd`.
#[derive(Debug, Clone)]
pub struct PreMs1MToWdStarExtras {
    shared: Arc<Mutex<PreMsSharedState>>,
}

impl Default for PreMs1MToWdStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl PreMs1MToWdStarExtras {
    /// Constructs a new `1M_pre_ms_to_wd` handler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Mutex::new(PreMsSharedState::default())),
        }
    }

    /// Loads `inlist_xtra_coeff_os` from `case_dir` into this handler.
    ///
    /// # Errors
    /// Propagates parsing and I/O errors from [`read_inlist_xtra_coeff_os`].
    pub fn load_xtra_coeff_os(&self, case_dir: &Path) -> Result<(), StarError> {
        let params = read_inlist_xtra_coeff_os(case_dir)?;
        let mut guard = self.shared.lock().map_err(|_| {
            StarError::InvalidInput(String::from(
                "1M_pre_ms_to_wd mutex poisoned",
            ))
        })?;
        guard.params = params;
        guard.loaded = true;
        guard.case_dir = Some(case_dir.to_path_buf());
        Ok(())
    }

    /// Returns a clone of the currently loaded `&xtra_coeff_os` parameters.
    #[must_use]
    pub fn params(&self) -> XtraCoeffOsParams {
        self.shared
            .lock()
            .map_or_else(|_| XtraCoeffOsParams::default(), |g| g.params.clone())
    }
}

impl StarExtras for PreMs1MToWdStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.case_dir = Some(case_dir.to_path_buf());
        }
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        if !model.controls.mix_wind.use_other_mesh_delta_coeff_factor {
            return Ok(());
        }
        let dir = self
            .shared
            .lock()
            .map_err(|_| {
                StarError::InvalidInput(String::from(
                    "1M_pre_ms_to_wd mutex poisoned",
                ))
            })?
            .case_dir
            .clone()
            .ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "1M_pre_ms_to_wd: staged case directory was not set",
                ))
            })?;
        self.load_xtra_coeff_os(&dir)
    }

    fn other_mesh_delta_coeff_factor_handle(
        &self,
    ) -> Option<OtherMeshDeltaCoeffFactorHandle> {
        Some(OtherMeshDeltaCoeffFactorHandle(Arc::new(
            PreMsMeshDeltaHook {
                shared: Arc::clone(&self.shared),
            },
        )))
    }
}

/// Evaluates `my_var1 = s% Teff` when `include_my_var1_in_chi2` is true
/// (`star/test_suite/simplex_solar_calibration/src/run_star_extras.f90:66-81`).
#[must_use]
pub fn set_simplex_my_vars(
    teff: f64,
    include_my_var1_in_chi2: bool,
) -> Option<f64> {
    include_my_var1_in_chi2.then_some(teff)
}

/// Returns updated `mixing_length_alpha` when `i_param == 1` and
/// `vary_my_param1` is true
/// (`star/test_suite/simplex_solar_calibration/src/run_star_extras.f90:84-101`).
#[must_use]
pub fn will_set_simplex_my_param(
    i_param: usize,
    new_value: f64,
    vary_my_param1: bool,
) -> Option<f64> {
    (i_param == 1 && vary_my_param1).then_some(new_value)
}

/// Evaluates `gradr_grada_mesh_fcn_data` (`nz`)
/// (`star/test_suite/simplex_solar_calibration/src/run_star_extras.f90:211-251`).
#[must_use]
pub fn eval_gradr_grada_mesh_fcn(model: &StarModel) -> OtherMeshFunctionColumn {
    let weight = model.controls.x_ctrl[0];
    let width = model.controls.x_ctrl[1];
    let center = model.controls.x_ctrl[2];
    let maxval = 700.0_f64;
    let mut vals = Vec::with_capacity(model.nz);
    for k in 0..model.nz {
        let arg =
            ((model.gradr[k] - model.grada[k] - center) / width).min(maxval);
        vals.push(weight * tanh(arg) * width);
    }
    OtherMeshFunctionColumn {
        name: String::from("gradr_grada_function"),
        is_xa_function: false,
        vals,
    }
}

struct GradrGradaMeshFcnHook;

impl OtherMeshFunctionsHook for GradrGradaMeshFcnHook {
    fn eval_other_mesh_functions(
        &self,
        model: &StarModel,
    ) -> Result<Vec<OtherMeshFunctionColumn>, StarError> {
        Ok(vec![eval_gradr_grada_mesh_fcn(model)])
    }
}

/// Maps normalized simplex coordinate `x` to parameter space
/// (`simplex_search_run_support.f90:600-611`).
#[must_use]
pub fn simplex_param(
    x: f64,
    first: f64,
    p_min: f64,
    p_max: f64,
    scale_simplex_params: bool,
) -> f64 {
    if !scale_simplex_params {
        return x;
    }
    if x > 0.0 {
        first + x * (p_max - first)
    } else {
        first + x * (first - p_min)
    }
}

/// Maps physical parameter `param` to normalized simplex coordinate
/// (`simplex_search_run_support.f90:614-633`).
#[must_use]
pub fn simplex_inverse(
    param: f64,
    first: f64,
    p_min: f64,
    p_max: f64,
    scale_simplex_params: bool,
) -> f64 {
    if !scale_simplex_params {
        return param;
    }
    if param > first {
        if (p_max - first).abs() == 0.0 {
            1.0
        } else {
            (param - first) / (p_max - first)
        }
    } else if (first - p_min).abs() == 0.0 {
        -1.0
    } else {
        (param - first) / (first - p_min)
    }
}

/// Evaluates evenly weighted Brandao et al. (2011) `get_chi2`
/// (`simplex_search_run_support.f90:1671-1800`).
///
/// Each term is `(include_flag, value, target, sigma)`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn eval_simplex_chi2(terms: &[(bool, f64, f64, f64)]) -> (f64, usize) {
    let mut chi2_sum = 0.0_f64;
    let mut chi2_n = 0_usize;
    for &(include_flag, value, target, sigma) in terms {
        if sigma > 0.0 && include_flag {
            let diff = (value - target) / sigma;
            chi2_sum += diff * diff;
            chi2_n += 1;
        }
    }
    (chi2_sum / (chi2_n.max(1) as f64), chi2_n)
}

/// Typed value stored in [`SimplexSearchControls`].
#[derive(Debug, Clone, PartialEq)]
pub enum SimplexVal {
    /// Boolean namelist control.
    Bool(bool),
    /// Integer namelist control.
    Int(i64),
    /// Floating-point namelist control.
    Float(f64),
    /// Character namelist control.
    Str(String),
}

/// Parsed `&simplex_search_controls` map keyed by canonical upstream spelling.
pub type SimplexSearchControls = BTreeMap<String, SimplexVal>;

#[allow(clippy::too_many_lines)]
fn simplex_defaults() -> SimplexSearchControls {
    use SimplexVal::{Bool as B, Float as F, Int as I, Str as S};
    let mut m = SimplexSearchControls::new();
    let entries: Vec<(&str, SimplexVal)> = vec![
        ("just_do_first_values", B(false)),
        ("vary_FeH", B(false)),
        ("vary_Y", B(false)),
        ("vary_mass", B(false)),
        ("vary_alpha", B(false)),
        ("vary_f_ov", B(false)),
        ("first_FeH", F(0.0)),
        ("first_Y", F(0.0)),
        ("first_mass", F(0.0)),
        ("first_alpha", F(0.0)),
        ("first_f_ov", F(0.0)),
        ("min_FeH", F(0.0)),
        ("min_Y", F(0.0)),
        ("min_mass", F(0.0)),
        ("min_alpha", F(0.0)),
        ("min_f_ov", F(0.0)),
        ("max_FeH", F(0.0)),
        ("max_Y", F(0.0)),
        ("max_mass", F(0.0)),
        ("max_alpha", F(0.0)),
        ("max_f_ov", F(0.0)),
        ("vary_my_param1", B(false)),
        ("vary_my_param2", B(false)),
        ("vary_my_param3", B(false)),
        ("first_my_param1", F(0.0)),
        ("first_my_param2", F(0.0)),
        ("first_my_param3", F(0.0)),
        ("min_my_param1", F(0.0)),
        ("min_my_param2", F(0.0)),
        ("min_my_param3", F(0.0)),
        ("max_my_param1", F(0.0)),
        ("max_my_param2", F(0.0)),
        ("max_my_param3", F(0.0)),
        ("my_param1_name", S(String::from("my_param1"))),
        ("my_param2_name", S(String::from("my_param2"))),
        ("my_param3_name", S(String::from("my_param3"))),
        ("Y_depends_on_Z", B(false)),
        ("Y0", F(0.248)),
        ("dYdZ", F(1.4)),
        ("f0_ov_div_f_ov", F(-1.0)),
        ("include_Teff_in_chi2", B(false)),
        ("Teff_target", F(-1.0)),
        ("Teff_sigma", F(-1.0)),
        ("include_logL_in_chi2", B(false)),
        ("logL_target", F(-1.0)),
        ("logL_sigma", F(-1.0)),
        ("include_logg_in_chi2", B(false)),
        ("logg_target", F(-1.0)),
        ("logg_sigma", F(-1.0)),
        ("include_FeH_in_chi2", B(true)),
        ("FeH_target", F(-1.0)),
        ("FeH_sigma", F(-1.0)),
        ("Z_div_X_solar", F(0.02293)),
        ("include_logR_in_chi2", B(false)),
        ("logR_target", F(-1.0)),
        ("logR_sigma", F(-1.0)),
        ("include_surface_Z_div_X_in_chi2", B(false)),
        ("surface_Z_div_X_target", F(-1.0)),
        ("surface_Z_div_X_sigma", F(-1.0)),
        ("include_surface_He_in_chi2", B(false)),
        ("surface_He_target", F(-1.0)),
        ("surface_He_sigma", F(-1.0)),
        ("include_Rcz_in_chi2", B(false)),
        ("Rcz_target", F(-1.0)),
        ("Rcz_sigma", F(-1.0)),
        ("include_solar_cs_rms_in_chi2", B(false)),
        ("solar_cs_rms_target", F(-1.0)),
        ("solar_cs_rms_sigma", F(-1.0)),
        ("report_solar_cs_rms", B(false)),
        ("include_age_in_chi2", B(false)),
        ("age_target", F(-1.0)),
        ("age_sigma", F(-1.0)),
        ("num_smaller_steps_before_age_target", I(50)),
        ("dt_for_smaller_steps_before_age_target", F(0.0065e8)),
        ("include_my_var1_in_chi2", B(false)),
        ("my_var1_target", F(0.0)),
        ("my_var1_sigma", F(0.0)),
        ("my_var1_name", S(String::from("my_var1"))),
        ("include_my_var2_in_chi2", B(false)),
        ("my_var2_target", F(0.0)),
        ("my_var2_sigma", F(0.0)),
        ("my_var2_name", S(String::from("my_var2"))),
        ("include_my_var3_in_chi2", B(false)),
        ("my_var3_target", F(0.0)),
        ("my_var3_sigma", F(0.0)),
        ("my_var3_name", S(String::from("my_var3"))),
        ("trace_chi2_info", B(false)),
        ("min_age_limit", F(1.0e6)),
        ("Lnuc_div_L_limit", F(0.95)),
        ("chi2_limit", F(1000.0)),
        ("eval_chi2_at_target_age_only", B(false)),
        ("min_age_for_chi2", F(-1.0)),
        ("max_age_for_chi2", F(-1.0)),
        ("simplex_itermax", I(1000)),
        ("simplex_fcn_calls_max", I(10000)),
        ("simplex_x_atol", F(1.0e-10)),
        ("simplex_x_rtol", F(1.0e-10)),
        ("simplex_chi2_tol", F(1.0e-10)),
        ("chi2_limit_for_small_timesteps", F(50.0)),
        ("max_yrs_dt_chi2_small_limit", F(3.0e5)),
        ("chi2_limit_for_smaller_timesteps", F(20.0)),
        ("max_yrs_dt_chi2_smaller_limit", F(1.0e5)),
        ("chi2_limit_for_smallest_timesteps", F(10.0)),
        ("max_yrs_dt_chi2_smallest_limit", F(5.0e4)),
        ("sigmas_coeff_for_logg_limit", F(-5.0)),
        ("sigmas_coeff_for_logL_limit", F(5.0)),
        ("sigmas_coeff_for_Teff_limit", F(-5.0)),
        ("sigmas_coeff_for_logR_limit", F(0.0)),
        ("sigmas_coeff_for_surface_Z_div_X_limit", F(0.0)),
        ("sigmas_coeff_for_surface_He_limit", F(0.0)),
        ("sigmas_coeff_for_solar_Rcz_limit", F(0.0)),
        ("sigmas_coeff_for_solar_cs_rms_limit", F(0.0)),
        ("sigmas_coeff_for_my_var1_limit", F(0.0)),
        ("sigmas_coeff_for_my_var2_limit", F(0.0)),
        ("sigmas_coeff_for_my_var3_limit", F(0.0)),
        ("chi2_relative_increase_limit", F(2.0)),
        ("limit_num_chi2_too_big", I(20)),
        ("chi2_search_limit1", F(3.0)),
        ("chi2_search_limit2", F(4.0)),
        ("min_num_samples_for_avg", I(2)),
        ("max_num_samples_for_avg", I(10)),
        ("avg_age_sigma_limit", F(10.0)),
        ("avg_model_number_sigma_limit", F(10.0)),
        ("simplex_centroid_weight_power", F(0.0)),
        ("simplex_enforce_bounds", B(false)),
        ("simplex_adaptive_random_search", B(false)),
        (
            "simplex_output_filename",
            S(String::from("simplex_results.data")),
        ),
        ("restart_simplex_from_file", B(false)),
        ("simplex_seed", I(1_074_698_122)),
        ("simplex_alpha", F(1.0)),
        ("simplex_beta", F(2.0)),
        ("simplex_gamma", F(0.5)),
        ("simplex_delta", F(0.5)),
        ("write_best_model_data_for_each_sample", B(true)),
        ("num_digits", I(4)),
        ("sample_results_dir", S(String::from("outputs"))),
        ("sample_results_prefix", S(String::from("sample_"))),
        ("sample_results_postfix", S(String::from(".data"))),
        ("model_num_digits", I(4)),
        ("write_profile_for_best_model", B(false)),
        ("best_model_profile_filename", S(String::new())),
        ("save_model_for_best_model", B(false)),
        ("best_model_save_model_filename", S(String::new())),
        ("save_info_for_last_model", B(false)),
        ("last_model_save_info_filename", S(String::new())),
        ("shell_script_for_each_sample", S(String::new())),
        ("shell_script_num_string_char", S(String::from("#"))),
        ("simplex_just_call_my_extras_check_model", B(false)),
        ("trace_limits", B(false)),
        ("save_controls", B(false)),
        ("save_controls_filename", S(String::new())),
        ("Y_frac_he3", F(1.0e-4)),
        ("read_extra_simplex_search_inlist1", B(false)),
        (
            "extra_simplex_search_inlist1_name",
            S(String::from("undefined")),
        ),
        ("read_extra_simplex_search_inlist2", B(false)),
        (
            "extra_simplex_search_inlist2_name",
            S(String::from("undefined")),
        ),
        ("read_extra_simplex_search_inlist3", B(false)),
        (
            "extra_simplex_search_inlist3_name",
            S(String::from("undefined")),
        ),
        ("read_extra_simplex_search_inlist4", B(false)),
        (
            "extra_simplex_search_inlist4_name",
            S(String::from("undefined")),
        ),
        ("read_extra_simplex_search_inlist5", B(false)),
        (
            "extra_simplex_search_inlist5_name",
            S(String::from("undefined")),
        ),
    ];
    for (k, v) in entries {
        m.insert(String::from(k), v);
    }
    m
}

fn cfg_bool(cfg: &SimplexSearchControls, key: &str) -> bool {
    matches!(cfg.get(key), Some(SimplexVal::Bool(true)))
}

fn cfg_int(cfg: &SimplexSearchControls, key: &str) -> i64 {
    match cfg.get(key) {
        Some(SimplexVal::Int(v)) => *v,
        _ => 0,
    }
}

fn cfg_float(cfg: &SimplexSearchControls, key: &str) -> f64 {
    match cfg.get(key) {
        Some(SimplexVal::Float(v)) => *v,
        _ => 0.0,
    }
}

fn cfg_str<'a>(cfg: &'a SimplexSearchControls, key: &str) -> &'a str {
    match cfg.get(key) {
        Some(SimplexVal::Str(v)) => v.as_str(),
        _ => "",
    }
}

fn strip_fortran_comment(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut quote_char: Option<char> = None;
    let mut out = String::with_capacity(line.len());
    let mut idx = 0_usize;
    while idx < chars.len() {
        let ch = chars[idx];
        if let Some(q) = quote_char {
            out.push(ch);
            if ch == q {
                if idx + 1 < chars.len() && chars[idx + 1] == q {
                    out.push(chars[idx + 1]);
                    idx += 2;
                    continue;
                }
                quote_char = None;
            }
        } else if ch == '\'' || ch == '"' {
            quote_char = Some(ch);
            out.push(ch);
        } else if ch == '!' {
            break;
        } else {
            out.push(ch);
        }
        idx += 1;
    }
    out
}

fn extract_simplex_namelist_body(
    text: &str,
    path: &Path,
) -> Result<String, StarError> {
    let cleaned = text
        .lines()
        .map(strip_fortran_comment)
        .collect::<Vec<_>>()
        .join("\n");
    let marker = "&simplex_search_controls";
    let lowered = cleaned.to_ascii_lowercase();
    let mut search_from = 0_usize;
    let start = loop {
        let Some(rel) = lowered[search_from..].find(marker) else {
            return Err(StarError::InvalidInput(format!(
                "missing &simplex_search_controls namelist in {}",
                path.display()
            )));
        };
        let pos = search_from + rel;
        let end_hdr = pos + marker.len();
        if end_hdr == cleaned.len()
            || cleaned[end_hdr..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        {
            break pos;
        }
        search_from = end_hdr;
    };

    let rest = &cleaned[start + marker.len()..];
    let chars: Vec<char> = rest.chars().collect();
    let mut quote_char: Option<char> = None;
    let mut idx = 0_usize;
    while idx < chars.len() {
        let ch = chars[idx];
        if let Some(q) = quote_char {
            if ch == q {
                if idx + 1 < chars.len() && chars[idx + 1] == q {
                    idx += 2;
                    continue;
                }
                quote_char = None;
            }
        } else if ch == '\'' || ch == '"' {
            quote_char = Some(ch);
        } else if ch == '/' {
            return Ok(chars[..idx].iter().collect());
        }
        idx += 1;
    }
    Err(StarError::InvalidInput(format!(
        "unterminated &simplex_search_controls namelist in {}",
        path.display()
    )))
}

fn split_namelist_assignments(
    body: &str,
) -> Result<Vec<(String, String)>, StarError> {
    let chars: Vec<char> = body.chars().collect();
    let mut statements = Vec::new();
    let mut buf = String::new();
    let mut quote_char: Option<char> = None;
    let mut idx = 0_usize;
    while idx < chars.len() {
        let ch = chars[idx];
        if let Some(q) = quote_char {
            buf.push(ch);
            if ch == q {
                if idx + 1 < chars.len() && chars[idx + 1] == q {
                    buf.push(chars[idx + 1]);
                    idx += 2;
                    continue;
                }
                quote_char = None;
            }
        } else if ch == '\'' || ch == '"' {
            quote_char = Some(ch);
            buf.push(ch);
        } else if ch == '\n' || ch == '\r' || ch == ',' {
            let piece = buf.trim();
            if !piece.is_empty() {
                statements.push(piece.to_owned());
            }
            buf.clear();
        } else {
            buf.push(ch);
        }
        idx += 1;
    }
    let tail = buf.trim();
    if !tail.is_empty() {
        statements.push(tail.to_owned());
    }

    let mut pairs = Vec::with_capacity(statements.len());
    for stmt in statements {
        let Some((raw_k, raw_v)) = stmt.split_once('=') else {
            return Err(StarError::InvalidInput(format!(
                "malformed namelist entry '{stmt}'"
            )));
        };
        pairs.push((raw_k.trim().to_owned(), raw_v.trim().to_owned()));
    }
    Ok(pairs)
}

fn parse_namelist_value(
    key: &str,
    raw_val: &str,
    template: &SimplexVal,
) -> Result<SimplexVal, StarError> {
    match template {
        SimplexVal::Bool(_) => match raw_val.to_ascii_lowercase().as_str() {
            ".true." | "true" | "t" => Ok(SimplexVal::Bool(true)),
            ".false." | "false" | "f" => Ok(SimplexVal::Bool(false)),
            _ => Err(StarError::InvalidInput(format!(
                "invalid boolean for '{key}': '{raw_val}'"
            ))),
        },
        SimplexVal::Int(_) => {
            raw_val.parse::<i64>().map(SimplexVal::Int).map_err(|e| {
                StarError::InvalidInput(format!(
                    "invalid integer for '{key}': '{raw_val}' ({e})"
                ))
            })
        }
        SimplexVal::Float(_) => {
            parse_fortran_float(raw_val).map(SimplexVal::Float)
        }
        SimplexVal::Str(_) => {
            let mut chars = raw_val.chars();
            let first = chars.next();
            let last = raw_val.chars().last();
            if raw_val.len() >= 2
                && matches!(first, Some('\'' | '"'))
                && first == last
            {
                let q = first.unwrap_or('\'');
                let inner = &raw_val[1..raw_val.len() - 1];
                let unescaped =
                    inner.replace(&format!("{q}{q}"), &q.to_string());
                Ok(SimplexVal::Str(unescaped))
            } else {
                Err(StarError::InvalidInput(format!(
                    "invalid quoted string for '{key}': '{raw_val}'"
                )))
            }
        }
    }
}

fn read1_simplex_search_inlist(
    base_dir: &Path,
    filename: &str,
    cfg: &mut SimplexSearchControls,
    canonical: &BTreeMap<String, String>,
    defaults: &SimplexSearchControls,
    level: usize,
) -> Result<(), StarError> {
    if level >= 10 {
        return Err(StarError::InvalidInput(String::from(
            "too many levels of nested extra simplex_search inlist files",
        )));
    }
    let path_obj = Path::new(filename);
    let inlist_path = if path_obj.is_absolute() {
        path_obj.to_path_buf()
    } else {
        base_dir.join(path_obj)
    };
    let text = fs::read_to_string(&inlist_path).map_err(|e| {
        StarError::InvalidInput(format!(
            "failed reading {}: {e}",
            inlist_path.display()
        ))
    })?;
    let body = extract_simplex_namelist_body(&text, &inlist_path)?;
    for (raw_k, raw_v) in split_namelist_assignments(&body)? {
        let Some(canon_key) = canonical.get(&raw_k.to_ascii_lowercase()) else {
            return Err(StarError::InvalidInput(format!(
                "unknown simplex_search_controls key '{raw_k}' in {}",
                inlist_path.display()
            )));
        };
        let tmpl = &defaults[canon_key];
        let parsed = parse_namelist_value(canon_key, &raw_v, tmpl)?;
        cfg.insert(canon_key.clone(), parsed);
    }

    let mut pending = Vec::new();
    for slot in 1..=5 {
        let flag_key = format!("read_extra_simplex_search_inlist{slot}");
        let name_key = format!("extra_simplex_search_inlist{slot}_name");
        let do_read = cfg_bool(cfg, &flag_key);
        let extra_name = cfg_str(cfg, &name_key).to_owned();
        cfg.insert(flag_key, SimplexVal::Bool(false));
        cfg.insert(name_key, SimplexVal::Str(String::from("undefined")));
        if do_read {
            pending.push(extra_name);
        }
    }
    for extra_name in pending {
        read1_simplex_search_inlist(
            base_dir,
            &extra_name,
            cfg,
            canonical,
            defaults,
            level + 1,
        )?;
    }
    Ok(())
}

/// Parses `&simplex_search_controls` and recursive extra include files
/// (`simplex_search_run_support.f90:1916-2035`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on missing/unterminated namelist,
/// unknown keys, invalid values, or include depth `>= 10`.
pub fn read_simplex_search_controls(
    case_dir: &Path,
    filename: &str,
) -> Result<SimplexSearchControls, StarError> {
    let defaults = simplex_defaults();
    let canonical: BTreeMap<String, String> = defaults
        .keys()
        .map(|k| (k.to_ascii_lowercase(), k.clone()))
        .collect();
    let mut cfg = defaults.clone();
    read1_simplex_search_inlist(
        case_dir, filename, &mut cfg, &canonical, &defaults, 1,
    )?;
    Ok(cfg)
}

type SolarCsoundData = (Vec<f64>, Vec<f64>, Vec<f64>);

fn load_solar_csound_data(
    mesa_dir: &Path,
) -> Result<SolarCsoundData, StarError> {
    let data_path = mesa_dir.join("data/star_data/solar_csound.data");
    if !data_path.is_file() {
        return Err(StarError::InvalidInput(format!(
            "missing solar_csound.data at {}",
            data_path.display()
        )));
    }
    let text = fs::read_to_string(&data_path).map_err(|e| {
        StarError::InvalidInput(format!(
            "failed reading {}: {e}",
            data_path.display()
        ))
    })?;
    let mut data_r = Vec::with_capacity(SOLAR_CSOUND_NPTS);
    let mut data_csound = Vec::with_capacity(SOLAR_CSOUND_NPTS);
    let mut data_width = Vec::with_capacity(SOLAR_CSOUND_NPTS);
    for line in text.lines().skip(SOLAR_CSOUND_HEADER_LINES) {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        let parts: Vec<&str> = stripped.split_whitespace().collect();
        if parts.len() < 7 {
            return Err(StarError::InvalidInput(format!(
                "short row in {}: '{stripped}'",
                data_path.display()
            )));
        }
        data_r.push(parse_fortran_float(parts[0])?);
        data_csound.push(parse_fortran_float(parts[2])?);
        data_width.push(parse_fortran_float(parts[6])?);
        if data_r.len() == SOLAR_CSOUND_NPTS {
            break;
        }
    }
    if data_r.len() != SOLAR_CSOUND_NPTS {
        return Err(StarError::InvalidInput(format!(
            "expected {SOLAR_CSOUND_NPTS} rows in {}, got {}",
            data_path.display(),
            data_r.len()
        )));
    }
    Ok((data_r, data_csound, data_width))
}

fn check_one_sigma_limit(
    value: f64,
    target: f64,
    sigma: f64,
    sigmas_coeff: f64,
) -> bool {
    if sigmas_coeff == 0.0 || sigma <= 0.0 {
        return false;
    }
    let limit = target + sigma * sigmas_coeff;
    (sigmas_coeff > 0.0 && value > limit)
        || (sigmas_coeff < 0.0 && value < limit)
}

fn a40(text: &str) -> String {
    let trimmed = text.trim_end();
    if trimmed.len() >= 40 {
        trimmed.chars().take(40).collect()
    } else {
        format!("{trimmed:>40}")
    }
}

fn fortran_1pd(raw_val: f64, width: usize, digits: usize) -> String {
    let val = if raw_val == 0.0 { 0.0 } else { raw_val };
    let formatted = format!("{val:.digits$E}");
    let (mant, exp_str) = formatted.split_once('E').unwrap_or(("0", "0"));
    let exp_i = exp_str.parse::<i32>().unwrap_or(0);
    let exp_text = if exp_i.abs() <= 99 {
        format!("D{exp_i:+03}")
    } else {
        format!("{exp_i:+04}")
    };
    let body = format!("{mant}{exp_text}");
    if body.len() <= width {
        format!("{body:>width$}")
    } else {
        "*".repeat(width)
    }
}

fn write1(name: &str, raw_val: f64) -> String {
    if raw_val.abs() < 1.0e6 {
        let val = if raw_val == 0.0 { 0.0 } else { raw_val };
        format!("{}{val:20.10}", a40(name))
    } else {
        format!("{}{}", a40(name), fortran_e(raw_val, 20, 10))
    }
}

fn best_get(map: &BTreeMap<String, f64>, key: &str) -> f64 {
    map.get(key).copied().unwrap_or(0.0)
}

/// Formats the `show_best` lines written for a simplex sample
/// (`simplex_search_run_support.f90:2220-2390`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn show_best_lines(
    cfg: &SimplexSearchControls,
    best: &BTreeMap<String, f64>,
    best_model_number: usize,
    current: &BTreeMap<String, f64>,
) -> Vec<String> {
    let mut out = Vec::new();
    let term = |key: &str, value: f64| -> f64 {
        let target = cfg_float(cfg, &format!("{key}_target"));
        let sigma = cfg_float(cfg, &format!("{key}_sigma"));
        let diff = (value - target) / sigma;
        diff * diff
    };

    for key in ["Teff", "logL", "logg", "FeH", "logR"] {
        let sigma = cfg_float(cfg, &format!("{key}_sigma"));
        if sigma > 0.0 && cfg_bool(cfg, &format!("include_{key}_in_chi2")) {
            let val = best_get(best, key);
            let target = cfg_float(cfg, &format!("{key}_target"));
            out.push(String::new());
            out.push(write1(&format!("{key} chi2term"), term(key, val)));
            out.push(write1(key, val));
            out.push(write1(&format!("{key}_obs"), target));
            out.push(write1(&format!("{key}_sigma"), sigma));
        }
    }
    if cfg_float(cfg, "age_sigma") > 0.0 && cfg_bool(cfg, "include_age_in_chi2")
    {
        let age_val = best_get(best, "age");
        out.push(String::new());
        out.push(format!(
            "{}{}",
            a40("age chi2term"),
            fortran_e(term("age", age_val), 20, 10)
        ));
        out.push(format!("{}{}", a40("age"), fortran_1pd(age_val, 20, 10)));
        out.push(format!(
            "{}{}",
            a40("age_target"),
            fortran_1pd(cfg_float(cfg, "age_target"), 20, 10)
        ));
        out.push(format!(
            "{}{}",
            a40("age_sigma"),
            fortran_1pd(cfg_float(cfg, "age_sigma"), 20, 10)
        ));
    }
    if cfg_float(cfg, "surface_Z_div_X_sigma") > 0.0
        && cfg_bool(cfg, "include_surface_Z_div_X_in_chi2")
    {
        let val = best_get(best, "surface_Z_div_X");
        out.push(String::new());
        out.push(format!(
            "{}{}",
            a40("surface_Z_div_X chi2term"),
            fortran_e(term("surface_Z_div_X", val), 20, 10)
        ));
        out.push(write1("surface_Z_div_X", val));
        out.push(write1(
            "surface_Z_div_X_obs",
            cfg_float(cfg, "surface_Z_div_X_target"),
        ));
        out.push(write1(
            "surface_Z_div_X_sigma",
            cfg_float(cfg, "surface_Z_div_X_sigma"),
        ));
    }
    for key in ["surface_He", "Rcz", "solar_cs_rms"] {
        let sigma = cfg_float(cfg, &format!("{key}_sigma"));
        if sigma > 0.0 && cfg_bool(cfg, &format!("include_{key}_in_chi2")) {
            let val = best_get(best, key);
            let target = cfg_float(cfg, &format!("{key}_target"));
            out.push(String::new());
            out.push(write1(&format!("{key} chi2term"), term(key, val)));
            out.push(write1(key, val));
            out.push(write1(&format!("{key}_obs"), target));
            out.push(write1(&format!("{key}_sigma"), sigma));
        }
    }
    for key in ["my_var1", "my_var2", "my_var3"] {
        let sigma = cfg_float(cfg, &format!("{key}_sigma"));
        if sigma > 0.0 && cfg_bool(cfg, &format!("include_{key}_in_chi2")) {
            let name = cfg_str(cfg, &format!("{key}_name")).trim_end();
            let val = best_get(best, key);
            let target = cfg_float(cfg, &format!("{key}_target"));
            out.push(String::new());
            out.push(write1(&format!("{name} chi2term"), term(key, val)));
            out.push(write1(name, val));
            out.push(write1(&format!("{name}_obs"), target));
            out.push(write1(&format!("{name}_sigma"), sigma));
        }
    }
    out.push(String::new());
    for (label, key) in [
        ("R/Rsun", "radius"),
        ("logL/Lsun", "logL"),
        ("Teff", "Teff"),
        ("logg", "logg"),
        ("FeH", "FeH"),
        ("logR", "logR"),
        ("surface_Z_div_X", "surface_Z_div_X"),
        ("surface_He", "surface_He"),
        ("Rcz", "Rcz"),
        ("solar_cs_rms", "solar_cs_rms"),
    ] {
        out.push(write1(label, best_get(best, key)));
    }
    out.push(String::new());
    for (label, key) in [
        ("initial h1", "h1"),
        ("initial he3", "he3"),
        ("initial he4", "he4"),
        ("initial Y", "Y"),
        ("initial Z", "Z"),
        ("initial FeH", "FeH"),
    ] {
        out.push(write1(label, best_get(current, key)));
    }
    out.push(String::new());
    out.push(write1("mass/Msun", best_get(current, "mass")));
    out.push(write1("alpha", best_get(current, "alpha")));
    out.push(write1("f_ov", best_get(current, "f_ov")));
    out.push(format!(
        "{}{}",
        a40("age"),
        fortran_1pd(best_get(best, "age"), 26, 16)
    ));
    out.push(String::new());
    out.push(write1("chi^2", best_get(best, "chi2")));
    out.push(String::new());
    out.push(format!("{}{best_model_number:16}", a40("model number")));
    out.push(String::new());
    out.push(String::new());
    out
}

#[derive(Default)]
struct CheckModelUpdates {
    max_years_for_timestep: Option<f64>,
    dt: Option<f64>,
    timestep_hold: Option<i64>,
}

/// Simplex solar-calibration callbacks and `gradr_grada_function` mesh weight
/// (`star/test_suite/simplex_solar_calibration/src/run_star_extras.f90:41-251`,
/// `simplex_search_run_support.f90:855-1800`).
///
/// Supports single-sample (`just_do_first_values = .true.`) runs; multi-sample
/// simplex optimization and `save_info_for_last_model` fail loudly (`#162`).
#[derive(Debug, Clone)]
pub struct SimplexSolarCalibrationStarExtras {
    active: bool,
    cfg: SimplexSearchControls,
    simplex_using_revised_max_yr_dt: bool,
    simplex_revised_max_yr_dt: f64,
    simplex_max_dt_next: f64,
    best_chi2: f64,
    num_chi2_too_big: i64,
    avg_age_top_samples: f64,
    avg_age_sigma: f64,
    avg_model_number_top_samples: f64,
    avg_model_number_sigma: f64,
    rcz: f64,
    feh: f64,
    logg: f64,
    logr: f64,
    surface_he: f64,
    surface_z_div_x: f64,
    solar_cs_rms: f64,
    chi2: f64,
    my_var1: f64,
    my_var2: f64,
    my_var3: f64,
    solar_data: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    case_dir: Option<PathBuf>,
    mesa_dir: Option<PathBuf>,
    sample_number: usize,
    best: BTreeMap<String, f64>,
    best_model_number: usize,
    current: BTreeMap<String, f64>,
}

impl Default for SimplexSolarCalibrationStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl SimplexSolarCalibrationStarExtras {
    /// Constructs a new `simplex_solar_calibration` handler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            active: false,
            cfg: SimplexSearchControls::new(),
            simplex_using_revised_max_yr_dt: false,
            simplex_revised_max_yr_dt: 0.0,
            simplex_max_dt_next: 1.0e99,
            best_chi2: -1.0,
            num_chi2_too_big: 0,
            avg_age_top_samples: 1.0e99,
            avg_age_sigma: 0.0,
            avg_model_number_top_samples: 1.0e99,
            avg_model_number_sigma: 0.0,
            rcz: 0.0,
            feh: -1.0,
            logg: 0.0,
            logr: 0.0,
            surface_he: 0.0,
            surface_z_div_x: 0.0,
            solar_cs_rms: 0.0,
            chi2: -1.0,
            my_var1: 0.0,
            my_var2: 0.0,
            my_var3: 0.0,
            solar_data: None,
            case_dir: None,
            mesa_dir: None,
            sample_number: 0,
            best: BTreeMap::new(),
            best_model_number: 0,
            current: BTreeMap::new(),
        }
    }

    /// Sets an explicit `MESA_DIR` root used to load
    /// `data/star_data/solar_csound.data`.
    #[must_use]
    pub fn with_mesa_dir(mut self, mesa_dir: PathBuf) -> Self {
        self.mesa_dir = Some(mesa_dir);
        self
    }

    fn reset_run_state(&mut self, cfg: SimplexSearchControls) {
        self.active = true;
        self.cfg = cfg;
        self.simplex_using_revised_max_yr_dt = false;
        self.simplex_revised_max_yr_dt = 0.0;
        self.simplex_max_dt_next = 1.0e99;
        self.best_chi2 = -1.0;
        self.num_chi2_too_big = 0;
        self.sample_number = 0;
        self.rcz = 0.0;
        self.chi2 = -1.0;
        self.feh = -1.0;
        self.my_var1 = 0.0;
        self.my_var2 = 0.0;
        self.my_var3 = 0.0;
    }

    fn resolve_mesa_dir(&self) -> Result<PathBuf, StarError> {
        if let Some(dir) = &self.mesa_dir {
            return Ok(dir.clone());
        }
        std::env::var_os("MESA_DIR")
            .map(PathBuf::from)
            .ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "simplex_solar_calibration: MESA_DIR is not set for \
                     solar_csound.data",
                ))
            })
    }

    /// Computes unweighted RMS sound-speed residual against
    /// `data/star_data/solar_csound.data`
    /// (`simplex_search_run_support.f90:1591-1666`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `solar_csound.data` cannot be
    /// loaded or interpolation fails.
    pub fn calc_current_rms(
        &mut self,
        model: &StarModel,
    ) -> Result<f64, StarError> {
        if self.solar_data.is_none() {
            let dir = self.resolve_mesa_dir()?;
            self.solar_data = Some(load_solar_csound_data(&dir)?);
        }
        let (data_r, data_csound, _) =
            self.solar_data.as_ref().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "solar_csound.data cache missing",
                ))
            })?;
        let nz = model.nz;
        let r_slice = &model.r[..nz];
        let mut f1 = Vec::with_capacity(nz);
        f1.push(model.csound[0]);
        for k in 1..nz {
            f1.push(
                (model.csound[k] * model.dq[k - 1]
                    + model.csound[k - 1] * model.dq[k])
                    / (model.dq[k - 1] + model.dq[k]),
            );
        }
        let coeffs = interp_pm(r_slice, &f1)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let mut sum_y2 = 0.0_f64;
        let mut sum_dr = 0.0_f64;
        for (&r_pt, &cs_obs) in data_r.iter().zip(data_csound.iter()) {
            if !(SOLAR_CSOUND_MIN_R..=SOLAR_CSOUND_MAX_R).contains(&r_pt) {
                continue;
            }
            let cs = interp_value(r_slice, &coeffs, RSUN * r_pt)
                .map_err(|e| StarError::InvalidInput(e.to_string()))?;
            sum_dr += 1.0;
            let rel = (cs - cs_obs) / cs_obs;
            sum_y2 += rel * rel;
        }
        Ok((sum_y2 / sum_dr).sqrt())
    }

    fn update_observables(
        &mut self,
        model: &StarModel,
        phot_r_rsun: f64,
    ) -> Result<(), StarError> {
        let iso_slot = |name: &str| {
            model
                .iso_names
                .iter()
                .position(|n| n.eq_ignore_ascii_case(name))
        };
        let surface_x = surface_avg_x_slot(model, iso_slot("h1")).max(1.0e-10);
        let surface_he = surface_avg_x_slot(model, iso_slot("he3"))
            + surface_avg_x_slot(model, iso_slot("he4"));
        let surface_z = (1.0 - (surface_x + surface_he)).clamp(1.0e-99, 1.0);
        let surface_z_div_x = surface_z / surface_x;

        self.surface_he = surface_he;
        self.surface_z_div_x = surface_z_div_x;
        self.feh =
            log10(surface_z_div_x / cfg_float(&self.cfg, "Z_div_X_solar"));
        self.logg = log10(model.grav[0]);
        self.logr = log10(phot_r_rsun);

        if cfg_bool(&self.cfg, "include_Rcz_in_chi2") {
            for i in 0..model.nz.saturating_sub(1) {
                if model.mixing_type[i + 1] != MixingType::ConvectiveMixing
                    && model.mixing_type[i] == MixingType::ConvectiveMixing
                    && model.r[i + 1] > 0.25 * RSUN
                    && model.r[i] < 0.9 * RSUN
                {
                    self.rcz = model.r[i] / RSUN;
                    break;
                }
            }
        } else {
            self.rcz = 0.0;
        }

        if cfg_bool(&self.cfg, "include_solar_cs_rms_in_chi2")
            || cfg_bool(&self.cfg, "report_solar_cs_rms")
        {
            self.solar_cs_rms = self.calc_current_rms(model)?;
        } else {
            self.solar_cs_rms = 0.0;
        }
        if let Some(my1) = set_simplex_my_vars(
            model.teff,
            cfg_bool(&self.cfg, "include_my_var1_in_chi2"),
        ) {
            self.my_var1 = my1;
        }
        Ok(())
    }

    fn limits_tripped(&self, model: &StarModel, log_surf_l: f64) -> bool {
        let cfg = &self.cfg;
        if model.star_age >= cfg_float(cfg, "max_age_for_chi2") {
            return true;
        }
        let checks = [
            (
                model.teff,
                "Teff_target",
                "Teff_sigma",
                "sigmas_coeff_for_Teff_limit",
            ),
            (
                self.logg,
                "logg_target",
                "logg_sigma",
                "sigmas_coeff_for_logg_limit",
            ),
            (
                log_surf_l,
                "logL_target",
                "logL_sigma",
                "sigmas_coeff_for_logL_limit",
            ),
            (
                self.logr,
                "logR_target",
                "logR_sigma",
                "sigmas_coeff_for_logR_limit",
            ),
            (
                self.surface_z_div_x,
                "surface_Z_div_X_target",
                "surface_Z_div_X_sigma",
                "sigmas_coeff_for_surface_Z_div_X_limit",
            ),
            (
                self.surface_he,
                "surface_He_target",
                "surface_He_sigma",
                "sigmas_coeff_for_surface_He_limit",
            ),
            (
                self.rcz,
                "Rcz_target",
                "Rcz_sigma",
                "sigmas_coeff_for_solar_Rcz_limit",
            ),
            (
                self.solar_cs_rms,
                "solar_cs_rms_target",
                "solar_cs_rms_sigma",
                "sigmas_coeff_for_solar_cs_rms_limit",
            ),
            (
                self.my_var1,
                "my_var1_target",
                "my_var1_sigma",
                "sigmas_coeff_for_my_var1_limit",
            ),
            (
                self.my_var2,
                "my_var2_target",
                "my_var2_sigma",
                "sigmas_coeff_for_my_var2_limit",
            ),
            (
                self.my_var3,
                "my_var3_target",
                "my_var3_sigma",
                "sigmas_coeff_for_my_var3_limit",
            ),
        ];
        checks.into_iter().any(|(val, t_k, s_k, c_k)| {
            check_one_sigma_limit(
                val,
                cfg_float(cfg, t_k),
                cfg_float(cfg, s_k),
                cfg_float(cfg, c_k),
            )
        })
    }

    fn compute_chi2(&mut self, model: &StarModel, log_surf_l: f64) -> f64 {
        let cfg = &self.cfg;
        if let Some(my1) = set_simplex_my_vars(
            model.teff,
            cfg_bool(cfg, "include_my_var1_in_chi2"),
        ) {
            self.my_var1 = my1;
        }
        let terms = [
            (
                cfg_bool(cfg, "include_Teff_in_chi2"),
                model.teff,
                cfg_float(cfg, "Teff_target"),
                cfg_float(cfg, "Teff_sigma"),
            ),
            (
                cfg_bool(cfg, "include_logL_in_chi2"),
                log_surf_l,
                cfg_float(cfg, "logL_target"),
                cfg_float(cfg, "logL_sigma"),
            ),
            (
                cfg_bool(cfg, "include_logg_in_chi2"),
                self.logg,
                cfg_float(cfg, "logg_target"),
                cfg_float(cfg, "logg_sigma"),
            ),
            (
                cfg_bool(cfg, "include_FeH_in_chi2"),
                self.feh,
                cfg_float(cfg, "FeH_target"),
                cfg_float(cfg, "FeH_sigma"),
            ),
            (
                cfg_bool(cfg, "include_logR_in_chi2"),
                self.logr,
                cfg_float(cfg, "logR_target"),
                cfg_float(cfg, "logR_sigma"),
            ),
            (
                cfg_bool(cfg, "include_age_in_chi2"),
                model.star_age,
                cfg_float(cfg, "age_target"),
                cfg_float(cfg, "age_sigma"),
            ),
            (
                cfg_bool(cfg, "include_surface_Z_div_X_in_chi2"),
                self.surface_z_div_x,
                cfg_float(cfg, "surface_Z_div_X_target"),
                cfg_float(cfg, "surface_Z_div_X_sigma"),
            ),
            (
                cfg_bool(cfg, "include_surface_He_in_chi2"),
                self.surface_he,
                cfg_float(cfg, "surface_He_target"),
                cfg_float(cfg, "surface_He_sigma"),
            ),
            (
                cfg_bool(cfg, "include_Rcz_in_chi2"),
                self.rcz,
                cfg_float(cfg, "Rcz_target"),
                cfg_float(cfg, "Rcz_sigma"),
            ),
            (
                cfg_bool(cfg, "include_solar_cs_rms_in_chi2"),
                self.solar_cs_rms,
                cfg_float(cfg, "solar_cs_rms_target"),
                cfg_float(cfg, "solar_cs_rms_sigma"),
            ),
            (
                cfg_bool(cfg, "include_my_var1_in_chi2"),
                self.my_var1,
                cfg_float(cfg, "my_var1_target"),
                cfg_float(cfg, "my_var1_sigma"),
            ),
            (
                cfg_bool(cfg, "include_my_var2_in_chi2"),
                self.my_var2,
                cfg_float(cfg, "my_var2_target"),
                cfg_float(cfg, "my_var2_sigma"),
            ),
            (
                cfg_bool(cfg, "include_my_var3_in_chi2"),
                self.my_var3,
                cfg_float(cfg, "my_var3_target"),
                cfg_float(cfg, "my_var3_sigma"),
            ),
        ];
        let (chi2, _) = eval_simplex_chi2(&terms);
        self.chi2 = chi2;
        chi2
    }

    fn check_too_many_bad(&mut self) -> ExtrasDirective {
        if self.best_chi2 > 0.0 {
            self.num_chi2_too_big += 1;
            if self.num_chi2_too_big
                > cfg_int(&self.cfg, "limit_num_chi2_too_big")
            {
                return ExtrasDirective::Terminate(String::new());
            }
            return ExtrasDirective::KeepGoing;
        }
        self.num_chi2_too_big = 0;
        ExtrasDirective::KeepGoing
    }

    #[allow(clippy::cast_precision_loss)]
    fn adjust_age_target_timestep(
        &mut self,
        model: &StarModel,
        updates: &mut CheckModelUpdates,
    ) -> Result<(), StarError> {
        let n_small = cfg_int(&self.cfg, "num_smaller_steps_before_age_target");
        let dt_small =
            cfg_float(&self.cfg, "dt_for_smaller_steps_before_age_target");
        if n_small <= 0 || dt_small <= 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "must set positive num_smaller_steps_before_age_target and \
                 dt_for_smaller_steps_before_age_target",
            )));
        }
        let star_age = model.star_age;
        let age_target = cfg_float(&self.cfg, "age_target");
        let mut max_years = model.controls.max_years_for_timestep;
        if age_target > star_age {
            let remaining_years = age_target - star_age;
            if self.simplex_using_revised_max_yr_dt {
                max_years = self.simplex_revised_max_yr_dt;
                updates.max_years_for_timestep = Some(max_years);
            }
            let n = (remaining_years / max_years + 1.0e-6).floor();
            if remaining_years <= max_years {
                max_years = remaining_years;
                updates.max_years_for_timestep = Some(max_years);
                self.simplex_using_revised_max_yr_dt = true;
                self.simplex_revised_max_yr_dt = max_years;
                self.simplex_max_dt_next = max_years * SECYER;
            } else if n <= n_small as f64 {
                let prev_max_years = max_years;
                let i_steps = (remaining_years / dt_small + 1.0e-6).floor();
                max_years = if (i_steps + 1.0e-9) * dt_small < remaining_years {
                    remaining_years / (i_steps + 1.0)
                } else {
                    remaining_years / i_steps
                };
                let min_max = prev_max_years
                    * model.controls.ts_stop.reduction_factor_for_max_timestep;
                if max_years < min_max {
                    max_years = min_max;
                }
                self.simplex_using_revised_max_yr_dt = true;
                updates.max_years_for_timestep = Some(max_years);
                self.simplex_revised_max_yr_dt = max_years;
                if model.dt_next / SECYER > max_years {
                    self.simplex_max_dt_next = max_years * SECYER;
                }
            }
        } else if cfg_bool(&self.cfg, "include_age_in_chi2")
            && (max_years - dt_small).abs() > dt_small * 1.0e-2
        {
            return Err(StarError::InvalidInput(String::from(
                "bad max_years_for_timestep",
            )));
        }
        Ok(())
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn run_check_model_body(
        &mut self,
        model: &StarModel,
    ) -> Result<(ExtrasDirective, CheckModelUpdates), StarError> {
        self.simplex_max_dt_next = 1.0e99;
        self.chi2 = -1.0;
        self.feh = -1.0;
        let mut updates = CheckModelUpdates::default();

        let star_age = model.star_age;
        let checking_age = cfg_bool(&self.cfg, "eval_chi2_at_target_age_only")
            || cfg_bool(&self.cfg, "include_age_in_chi2");
        if checking_age {
            self.adjust_age_target_timestep(model, &mut updates)?;
        } else if star_age < cfg_float(&self.cfg, "min_age_for_chi2") {
            return Ok((ExtrasDirective::KeepGoing, updates));
        }
        if cfg_bool(&self.cfg, "include_age_in_chi2")
            && star_age < cfg_float(&self.cfg, "min_age_for_chi2")
        {
            return Ok((ExtrasDirective::KeepGoing, updates));
        }
        if cfg_bool(&self.cfg, "eval_chi2_at_target_age_only")
            && star_age < cfg_float(&self.cfg, "age_target")
        {
            return Ok((ExtrasDirective::KeepGoing, updates));
        }

        let powers =
            spyres_star::state::core_boundaries::compute_power_categories(
                model,
            )?;
        let phot = cached_photosphere_info(model)?;
        if powers.power_nuc_burn
            < phot.l_lsun * cfg_float(&self.cfg, "Lnuc_div_L_limit")
            || star_age < cfg_float(&self.cfg, "min_age_limit")
        {
            return Ok((ExtrasDirective::KeepGoing, updates));
        }

        if !checking_age {
            let age_limit = self.avg_age_top_samples
                + cfg_float(&self.cfg, "avg_age_sigma_limit")
                    * self.avg_age_sigma;
            if star_age > age_limit {
                return Ok((
                    ExtrasDirective::Terminate(String::new()),
                    updates,
                ));
            }
            let model_limit = self.avg_model_number_top_samples
                + cfg_float(&self.cfg, "avg_model_number_sigma_limit")
                    * self.avg_model_number_sigma;
            if (model.model_number as f64) > model_limit {
                return Ok((
                    ExtrasDirective::Terminate(String::new()),
                    updates,
                ));
            }
        }

        let log_surf_l = log10(model.surface_l_lsun());
        self.update_observables(model, phot.r_rsun)?;
        if self.limits_tripped(model, log_surf_l) {
            return Ok((ExtrasDirective::Terminate(String::new()), updates));
        }

        let chi2 = self.compute_chi2(model, log_surf_l);
        if !chi2.is_finite() {
            self.chi2 = 1.0e99;
            return Ok((ExtrasDirective::Terminate(String::new()), updates));
        }
        if chi2 > cfg_float(&self.cfg, "chi2_limit") {
            return Ok((self.check_too_many_bad(), updates));
        }

        if !checking_age {
            for (chi2_key, dt_key) in [
                (
                    "chi2_limit_for_smallest_timesteps",
                    "max_yrs_dt_chi2_smallest_limit",
                ),
                (
                    "chi2_limit_for_smaller_timesteps",
                    "max_yrs_dt_chi2_smaller_limit",
                ),
                (
                    "chi2_limit_for_small_timesteps",
                    "max_yrs_dt_chi2_small_limit",
                ),
            ] {
                if chi2 <= cfg_float(&self.cfg, chi2_key) {
                    let dt_lim = cfg_float(&self.cfg, dt_key);
                    updates.max_years_for_timestep = Some(dt_lim);
                    if model.dt > dt_lim * SECYER {
                        updates.dt = Some(dt_lim * SECYER);
                        let mn = i64::try_from(model.model_number).unwrap_or(0);
                        updates.timestep_hold = Some(mn + 10);
                        return Ok((ExtrasDirective::Redo, updates));
                    }
                    break;
                }
            }
        }

        if self.best_chi2 <= 0.0 || chi2 < self.best_chi2 {
            self.best_chi2 = chi2;
            self.best = BTreeMap::from([
                (String::from("chi2"), chi2),
                (String::from("age"), star_age),
                (String::from("radius"), phot.r_rsun),
                (String::from("logL"), log_surf_l),
                (String::from("Teff"), model.teff),
                (String::from("logg"), self.logg),
                (String::from("FeH"), self.feh),
                (String::from("logR"), self.logr),
                (String::from("surface_Z_div_X"), self.surface_z_div_x),
                (String::from("surface_He"), self.surface_he),
                (String::from("Rcz"), self.rcz),
                (String::from("solar_cs_rms"), self.solar_cs_rms),
                (String::from("my_var1"), self.my_var1),
                (String::from("my_var2"), self.my_var2),
                (String::from("my_var3"), self.my_var3),
            ]);
            self.best_model_number = model.model_number;
        }

        let mut directive = ExtrasDirective::KeepGoing;
        if cfg_bool(&self.cfg, "include_age_in_chi2")
            && star_age >= cfg_float(&self.cfg, "max_age_for_chi2")
        {
            directive = ExtrasDirective::Terminate(String::new());
        }
        if cfg_bool(&self.cfg, "eval_chi2_at_target_age_only")
            && star_age >= cfg_float(&self.cfg, "age_target")
        {
            directive = ExtrasDirective::Terminate(String::new());
        }
        if self.best_chi2 > 0.0 {
            if self.best_chi2 <= cfg_float(&self.cfg, "chi2_search_limit1")
                && chi2 >= cfg_float(&self.cfg, "chi2_search_limit2")
            {
                return Ok((
                    ExtrasDirective::Terminate(String::new()),
                    updates,
                ));
            }
            if chi2
                >= cfg_float(&self.cfg, "chi2_relative_increase_limit")
                    * self.best_chi2
            {
                self.num_chi2_too_big += 1;
                if self.num_chi2_too_big
                    > cfg_int(&self.cfg, "limit_num_chi2_too_big")
                {
                    return Ok((
                        ExtrasDirective::Terminate(String::new()),
                        updates,
                    ));
                }
                return Ok((directive, updates));
            }
            self.num_chi2_too_big = 0;
        }
        Ok((directive, updates))
    }

    fn write_best_after_run(&mut self) -> Result<(), StarError> {
        if self.best_chi2 < 0.0 {
            return Ok(());
        }
        self.sample_number += 1;
        if !cfg_bool(&self.cfg, "write_best_model_data_for_each_sample") {
            return Ok(());
        }
        let case_dir = self.case_dir.as_deref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "simplex write_best: no case directory",
            ))
        })?;
        let digits = usize::try_from(cfg_int(&self.cfg, "num_digits").max(0))
            .unwrap_or(4);
        let name = format!(
            "{}{:0digits$}{}",
            cfg_str(&self.cfg, "sample_results_prefix").trim_end(),
            self.sample_number,
            cfg_str(&self.cfg, "sample_results_postfix").trim_end(),
        );
        let out_dir =
            case_dir.join(cfg_str(&self.cfg, "sample_results_dir").trim_end());
        fs::create_dir_all(&out_dir).map_err(|e| {
            StarError::InvalidInput(format!(
                "simplex write_best: failed creating {}: {e}",
                out_dir.display()
            ))
        })?;
        let lines = show_best_lines(
            &self.cfg,
            &self.best,
            self.best_model_number,
            &self.current,
        );
        let mut content = String::new();
        for line in lines {
            content.push_str(&line);
            content.push('\n');
        }
        let target = out_dir.join(name);
        fs::write(&target, content).map_err(|e| {
            StarError::InvalidInput(format!(
                "simplex write_best: failed writing {}: {e}",
                target.display()
            ))
        })
    }
}

impl StarExtras for SimplexSolarCalibrationStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn other_mesh_functions_handle(&self) -> Option<OtherMeshFunctionsHandle> {
        Some(OtherMeshFunctionsHandle(Arc::new(GradrGradaMeshFcnHook)))
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        let Some(case_dir) = self.case_dir.clone() else {
            self.active = false;
            return Ok(());
        };
        if !case_dir.join("inlist_simplex_search_controls").is_file() {
            self.active = false;
            return Ok(());
        }
        let cfg = read_simplex_search_controls(
            &case_dir,
            "inlist_simplex_search_controls",
        )?;
        if !cfg_bool(&cfg, "just_do_first_values") {
            return Err(StarError::InvalidInput(String::from(
                "multi-sample simplex search optimization is not ported (#162)",
            )));
        }
        self.reset_run_state(cfg);
        if cfg_bool(&self.cfg, "simplex_just_call_my_extras_check_model") {
            return Ok(());
        }

        let alpha = cfg_float(&self.cfg, "first_alpha");
        let f_ov = cfg_float(&self.cfg, "first_f_ov");
        let feh = cfg_float(&self.cfg, "first_FeH");
        let initial_z_div_x =
            cfg_float(&self.cfg, "Z_div_X_solar") * exp10(feh);
        let (x_val, y_val) = if cfg_bool(&self.cfg, "Y_depends_on_Z") {
            let a_val = initial_z_div_x;
            let b_val = cfg_float(&self.cfg, "dYdZ");
            let y0_val = cfg_float(&self.cfg, "Y0");
            let c_val = 1.0 + a_val * (1.0 + b_val);
            (
                (1.0 - y0_val) / c_val,
                (y0_val + a_val * (b_val + y0_val)) / c_val,
            )
        } else {
            let y_val = cfg_float(&self.cfg, "first_Y");
            ((1.0 - y_val) / (1.0 + initial_z_div_x), y_val)
        };
        let new_mass = cfg_float(&self.cfg, "first_mass");
        let he3_val = cfg_float(&self.cfg, "Y_frac_he3") * y_val;
        let he4_val = y_val - he3_val;
        let z_val = if cfg_bool(&self.cfg, "Y_depends_on_Z") {
            1.0 - (x_val + y_val)
        } else {
            x_val * initial_z_div_x
        };
        self.current = BTreeMap::from([
            (String::from("Y"), y_val),
            (String::from("FeH"), feh),
            (String::from("mass"), new_mass),
            (String::from("alpha"), alpha),
            (String::from("f_ov"), f_ov),
            (String::from("h1"), x_val),
            (String::from("he3"), he3_val),
            (String::from("he4"), he4_val),
            (String::from("Z"), z_val),
        ]);

        let ov_inner = cfg_float(&self.cfg, "f0_ov_div_f_ov") * f_ov;
        model.apply_extras_controls_diff(
            "extras:simplex_solar_calibration",
            |c| {
                c.mixing_length_alpha = alpha;
                c.initial_mass = new_mass;
                if f_ov != 0.0 {
                    let slot = &mut c.mix_wind.overshoot_sets[0];
                    slot.scheme = String::from("exponential");
                    slot.zone_type = String::from("any");
                    slot.zone_loc = String::from("any");
                    slot.bdy_loc = String::from("any");
                    slot.f = f_ov;
                    slot.f0 = ov_inner;
                }
            },
        );
        model.apply_extras_job_diff("extras:simplex_solar_calibration", |j| {
            j.new_mass = new_mass;
            j.relax_initial_mass = true;
            j.initial_h1 = x_val;
            j.initial_h2 = 0.0;
            j.initial_he3 = he3_val;
            j.initial_he4 = he4_val;
            j.set_uniform_initial_composition = true;
        });
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if !self.active
            || cfg_bool(&self.cfg, "simplex_just_call_my_extras_check_model")
        {
            return ExtrasDirective::KeepGoing;
        }
        let (action, updates) = match self.run_check_model_body(model) {
            Ok(pair) => pair,
            Err(err) => return ExtrasDirective::Error(err.to_string()),
        };
        if let Some(max_yrs) = updates.max_years_for_timestep {
            model.apply_extras_controls_diff(
                "extras:simplex_solar_calibration",
                |c| {
                    c.max_years_for_timestep = max_yrs;
                },
            );
        }
        if let Some(dt) = updates.dt {
            model.dt = dt;
        }
        if let Some(hold) = updates.timestep_hold {
            model.aux.step_hist.timestep_hold = hold;
        }
        action
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if self.active && self.simplex_max_dt_next < model.dt_next {
            model.dt_next = self.simplex_max_dt_next;
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if !self.active
            || cfg_bool(&self.cfg, "simplex_just_call_my_extras_check_model")
        {
            return Ok(());
        }
        let star_age = model.star_age;
        let at_target = (cfg_bool(&self.cfg, "eval_chi2_at_target_age_only")
            && star_age >= cfg_float(&self.cfg, "age_target"))
            || (cfg_bool(&self.cfg, "include_age_in_chi2")
                && star_age >= cfg_float(&self.cfg, "max_age_for_chi2"));
        if at_target || cfg_bool(&self.cfg, "save_info_for_last_model") {
            let _ = self.run_check_model_body(model)?;
        }
        if cfg_bool(&self.cfg, "save_info_for_last_model") {
            return Err(StarError::InvalidInput(String::from(
                "simplex save_info_for_last_model (:1020-1038) is not ported \
                 (#162)",
            )));
        }
        self.write_best_after_run()
    }
}
