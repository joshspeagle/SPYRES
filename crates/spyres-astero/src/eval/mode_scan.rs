// SPDX-License-Identifier: GPL-3.0-or-later
//! Pulsation degree scanning, mode-to-target matching, and surface-effect
//! scheme dispatch (`astero/private/astero_support.f90:108-292,690-775`,
//! `astero/private/extras_support.f90:910-912`).

use std::path::Path;

use spyres_star::controls::StarError;
use spyres_star::state::model::StarModel;

/// Computes `[nu_lower_factor * freq_target(l,1), nu_upper_factor * freq_target(l,nl(l))]` scan bounds in $\mu\mathrm{Hz}$
/// (`astero/private/extras_support.f90:46-47, 350-351, 543-544`).
#[must_use]
pub fn scan_bounds_from_targets(
    freq_target_uhz: &[f64],
    nu_lower_factor: f64,
    nu_upper_factor: f64,
    dnu_uhz: f64,
) -> (f64, f64) {
    let valid: Vec<f64> = freq_target_uhz
        .iter()
        .copied()
        .filter(|&f| f.is_finite() && f > 0.0)
        .collect();
    if let (Some(&f_first), Some(&f_last)) = (valid.first(), valid.last()) {
        let lo = (nu_lower_factor.max(0.1) * f_first.min(f_last)).max(1.0);
        (
            lo,
            (nu_upper_factor.max(1.0) * f_first.max(f_last)).max(lo + 10.0),
        )
    } else {
        let dnu = dnu_uhz.max(10.0);
        (0.5 * dnu, 35.0 * dnu)
    }
}

use crate::eval::sample::eval_model_delta_nu_and_nu_max;
use crate::eval::surface_corr::{
    eval_combined_corr, eval_combined_corr_fit_apply, eval_cubic_corr,
    eval_cubic_corr_fit_apply, eval_kjeldsen_corr_with_solar_and_all_obs,
    eval_power_law_corr, eval_power_law_corr_fit_apply, eval_sonoi_corr,
    eval_sonoi_corr_fit_apply, eval_surf_coefs,
    get_kjeldsen_nonradial_freq_corr,
};
use crate::inlist::controls::AsteroSearchControls;
use crate::pulse::adipls_support::AsteroAdipls;
use crate::pulse::gyre_support::{AsteroGyre, OscResult};

/// Evaluates alternate (`+1` or `-1` radial order) surface-corrected
/// frequencies matching upstream `get_*_freq_corr_alt_{up,down}`
/// (`astero/private/astero_support.f90:806-1269`).
///
/// Passes `alt_freqs` and `alt_inertias` directly with no fallback to primary
/// `model_freqs` or `model_inertias` when an alternate entry is `0.0`:
/// - `"kjeldsen"` reuses `a_div_r` from the primary fit without refitting and
///   loops only `l = 1..3` (`astero_support.f90:806-829`).
/// - `""` and `"none"` copy `alt_freqs` directly (`astero_support.f90:843-862`).
/// - `"cubic"`, `"combined"`, `"power_law"`, and `"sonoi"` fit on `l = 0` when
///   `radial_only` is `true` or on `l = 0..3` otherwise, then apply to
///   `l = 0..3` using `alt_freqs` and `alt_inertias` (with
///   `interpolate_l0_inertia` reading primary `model_freqs[0]` and
///   `model_inertias[0]`, matching `astero_support.f90:702-724`). Upstream
///   `get_cubic_freq_corr_alt_up` writes `model_freq_corr` instead of
///   `model_freq_corr_alt_up` (`astero_support.f90:918`, `#1579`); this helper
///   returns the computed alternate array. For `radial_only = true` in
///   `"power_law"` and `"sonoi"`, `Q(1:3,:)` is evaluated cleanly rather than
///   reading uninitialized stack storage (`#1414`).
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn eval_alt_surface_corr(
    ctrl: &AsteroSearchControls,
    model_freqs: &[Vec<f64>; 4],
    model_inertias: &[Vec<f64>; 4],
    alt_freqs: &[Vec<f64>; 4],
    alt_inertias: &[Vec<f64>; 4],
    all_obs: &[f64],
    all_sig: &[f64],
    numax_obs: f64,
    nu_max_uhz: f64,
    a_div_r: f64,
    radial_only: bool,
) -> Result<[Vec<f64>; 4], StarError> {
    let scheme = ctrl.correction_scheme.trim().to_ascii_lowercase();
    if scheme == "kjeldsen" {
        let mut out: [Vec<f64>; 4] = Default::default();
        out[0] = vec![0.0; model_freqs[0].len()];
        for l in 1..4 {
            let mut cl = vec![0.0; model_freqs[l].len()];
            get_kjeldsen_nonradial_freq_corr(
                a_div_r,
                ctrl.correction_b,
                numax_obs,
                ctrl.correction_factor,
                true,
                &ctrl.freq_target[l],
                &alt_freqs[l],
                &mut cl,
                &alt_inertias[l],
                &model_freqs[0],
                &model_inertias[0],
            );
            out[l] = cl;
        }
        return Ok(out);
    }

    if scheme.is_empty() || scheme == "none" {
        let mut out: [Vec<f64>; 4] = Default::default();
        for l in 0..4 {
            out[l] = (0..model_freqs[l].len())
                .map(|i| alt_freqs[l].get(i).copied().unwrap_or(0.0))
                .collect();
        }
        return Ok(out);
    }

    let mut alt_mod = Vec::new();
    let mut alt_in = Vec::new();
    for l in 0..4 {
        for i in 0..model_freqs[l].len() {
            alt_mod.push(alt_freqs[l].get(i).copied().unwrap_or(0.0));
            alt_in.push(alt_inertias[l].get(i).copied().unwrap_or(0.0));
        }
    }
    let n0 = model_freqs[0].len();
    let (fit_obs, fit_sig, fit_mod, fit_in) = if radial_only {
        (
            &all_obs[..n0.min(all_obs.len())],
            &all_sig[..n0.min(all_sig.len())],
            &alt_mod[..n0],
            &alt_in[..n0],
        )
    } else {
        (all_obs, all_sig, alt_mod.as_slice(), alt_in.as_slice())
    };

    let corrected = match scheme.as_str() {
        "cubic" => {
            eval_cubic_corr_fit_apply(
                fit_obs,
                fit_sig,
                fit_mod,
                fit_in,
                &alt_mod,
                &alt_in,
                ctrl.correction_factor,
            )
            .0
        }
        "combined" => {
            eval_combined_corr_fit_apply(
                fit_obs,
                fit_sig,
                fit_mod,
                fit_in,
                &alt_mod,
                &alt_in,
                ctrl.correction_factor,
            )
            .0
        }
        "power_law" => {
            eval_power_law_corr_fit_apply(
                fit_obs,
                fit_sig,
                fit_mod,
                fit_in,
                &alt_mod,
                &alt_in,
                &model_freqs[0],
                &model_inertias[0],
                nu_max_uhz,
                ctrl.correction_factor,
            )
            .0
        }
        "sonoi" => {
            eval_sonoi_corr_fit_apply(
                fit_obs,
                fit_sig,
                fit_mod,
                fit_in,
                &alt_mod,
                &alt_in,
                &model_freqs[0],
                &model_inertias[0],
                nu_max_uhz,
                ctrl.correction_factor,
            )
            .0
        }
        other => {
            return Err(StarError::InvalidInput(format!(
                "unrecognized astero correction_scheme '{other}'"
            )));
        }
    };

    let mut out: [Vec<f64>; 4] = Default::default();
    let mut offset = 0usize;
    for l in 0..4 {
        let n = model_freqs[l].len();
        out[l] = corrected[offset..offset + n].to_vec();
        offset += n;
    }
    Ok(out)
}

/// Triggers oscillation mode scanning at `save_mode_model_number` when
/// `chi2_seismo_fraction <= 0.0` skipped normal frequency evaluation
/// (`astero/private/extras_support.f90:910-912`).
pub(crate) fn scan_and_save_mode_at_number(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    case_dir: &Path,
    output_root: &Path,
) -> Result<(), StarError> {
    if model.model_number.cast_signed() != ctrl.save_mode_model_number
        || ctrl.nl.iter().all(|&n| n == 0)
    {
        return Ok(());
    }
    let (delta_nu_uhz, _) = eval_model_delta_nu_and_nu_max(model)?;
    let dnu_obs = if ctrl.delta_nu > 0.0 {
        ctrl.delta_nu
    } else {
        delta_nu_uhz
    };
    let mut scanner = DegreeScanner::init(model, ctrl, case_dir, output_root)?;
    for l in 0..4 {
        if ctrl.nl[l] == 0 {
            continue;
        }
        let _ = scanner.scan_degree(model, ctrl, l, dnu_obs, delta_nu_uhz)?;
    }
    Ok(())
}

/// Matched radial/non-radial mode frequencies, inertias, and radial orders
/// returned by `get_one_el_info` / `astero_get_one_el_info`, including +/-1
/// radial order bracket alternates (`astero/private/astero_support.f90:55-180`).
pub struct MatchedDegreeWithAlt {
    /// Matched model frequencies in $\mu\mathrm{Hz}$.
    pub freqs: Vec<f64>,
    /// Matched dimensionless mode inertias.
    pub inertias: Vec<f64>,
    /// Matched radial orders $n$.
    pub orders: Vec<isize>,
    /// Frequencies shifted upward by one radial order ($\mu\mathrm{Hz}$).
    pub freqs_alt_up: Vec<f64>,
    /// Mode inertias for the $+1$ shifted radial orders.
    pub inertias_alt_up: Vec<f64>,
    /// Shifted radial orders ($+1$).
    pub orders_alt_up: Vec<isize>,
    /// Frequencies shifted downward by one radial order ($\mu\mathrm{Hz}$).
    pub freqs_alt_down: Vec<f64>,
    /// Mode inertias for the $-1$ shifted radial orders.
    pub inertias_alt_down: Vec<f64>,
    /// Shifted radial orders ($-1$).
    pub orders_alt_down: Vec<isize>,
}

pub(crate) enum DegreeScanner {
    Adipls(Box<AsteroAdipls>),
    Gyre(Box<AsteroGyre>),
}

impl DegreeScanner {
    pub(crate) fn init(
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        case_dir: &Path,
        output_root: &Path,
    ) -> Result<Self, StarError> {
        let osc_trimmed = ctrl.oscillation_code.trim();
        if osc_trimmed.eq_ignore_ascii_case("adipls") {
            let mut drv = AsteroAdipls::init_with_redistribute(
                case_dir,
                ctrl,
                ctrl.do_redistribute_mesh,
            )?;
            drv.set_output_root(output_root, &ctrl.astero_results_directory);
            Ok(Self::Adipls(Box::new(drv)))
        } else if osc_trimmed.eq_ignore_ascii_case("gyre") {
            // Upstream declares `gyre_non_ad` (`astero_def.f90:256,394`,
            // `astero_search.defaults:1342`) without reading it in
            // `astero_support.f90` or `gyre_support.f90`, so accept and ignore
            // it here rather than inventing a rejection.
            if ctrl.gyre_input_file.trim().is_empty() {
                return Err(StarError::InvalidInput(String::from(
                    "oscillation_code = 'gyre' requires a non-empty \
                     gyre_input_file",
                )));
            }
            let mesa_dir = resolve_mesa_dir(ctrl.mesa_dir.as_deref())?;
            let mut drv = AsteroGyre::init(case_dir, ctrl, &mesa_dir)?;
            drv.set_output_root(output_root, &ctrl.astero_results_directory);
            drv.store_model(model)?;
            Ok(Self::Gyre(Box::new(drv)))
        } else {
            Err(StarError::InvalidInput(format!(
                "unrecognized oscillation_code '{}'",
                ctrl.oscillation_code
            )))
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub(crate) fn scan_degree(
        &mut self,
        model: &StarModel,
        ctrl: &AsteroSearchControls,
        l: usize,
        dnu_obs: f64,
        delta_nu_model: f64,
    ) -> Result<Option<MatchedDegreeWithAlt>, StarError> {
        match self {
            Self::Adipls(driver) => {
                let (nu_lo, nu_hi) = scan_bounds_from_targets(
                    &ctrl.freq_target[l],
                    ctrl.nu_lower_factor,
                    ctrl.nu_upper_factor,
                    dnu_obs,
                );
                let iscan = (ctrl.iscan_factor[l] * (ctrl.nl[l] as f64)) as i32;
                let store_now = driver.stored_model().is_none();
                let raw_modes = driver.get_one_el_info(
                    model,
                    l,
                    nu_lo,
                    nu_hi,
                    iscan,
                    delta_nu_model,
                    store_now,
                )?;
                if ctrl.trace_time_in_oscillation_code {
                    if let Some(dt) = driver.last_oscillation_elapsed_sec() {
                        println!(
                            "adipls time_in_oscillation_code l={l} elapsed_s={dt:.6}"
                        );
                    }
                }
                Ok(match_osc_results_with_alt(
                    &ctrl.freq_target[l],
                    &raw_modes,
                    l,
                ))
            }
            Self::Gyre(driver) => {
                let el = i32::try_from(l).map_err(|_| {
                    StarError::InvalidInput(format!(
                        "degree l={l} overflows i32"
                    ))
                })?;
                let store_now = driver.gyre.model().is_none();
                let raw_modes = driver.get_modes(model, el, store_now)?;
                if ctrl.trace_time_in_oscillation_code {
                    if let Some(dt) = driver.last_oscillation_elapsed_sec() {
                        println!(
                            "gyre time_in_oscillation_code l={l} elapsed_s={dt:.6}"
                        );
                    }
                }
                Ok(match_osc_results_with_alt(
                    &ctrl.freq_target[l],
                    &raw_modes,
                    l,
                ))
            }
        }
    }
}

/// Direct public wrapper matching `astero_get_one_el_info`
/// (`astero/public/astero_lib.f90:107-119`,
/// `astero/private/astero_support.f90:55-180`), evaluating one degree `l`
/// with explicit frequency scan range `[nu1, nu2]`, scan count `iscan`,
/// 1-based target range `i1..=i2`, `store_model`, and `code` (`"adipls"` or
/// `"gyre"`).
///
/// # Errors
/// Propagates `DegreeScanner` initialization, pulsation solver, or invalid
/// target slice errors.
#[allow(clippy::too_many_arguments)]
pub fn astero_get_one_el_info(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    case_dir: &Path,
    output_root: &Path,
    l: usize,
    nu1: f64,
    nu2: f64,
    iscan: i32,
    i1: usize,
    i2: usize,
    store_model: bool,
    code: &str,
) -> Result<Option<MatchedDegreeWithAlt>, StarError> {
    astero_get_one_el_info_with_mesa_dir(
        model,
        ctrl,
        case_dir,
        output_root,
        l,
        nu1,
        nu2,
        iscan,
        i1,
        i2,
        store_model,
        code,
        ctrl.mesa_dir.as_deref(),
    )
}

/// Resolves the effective `MESA_DIR` from an explicit path, matching
/// `const/public/const_def.f90:185-197` (explicit path, else error; callers
/// such as `spyres-runner` supply `MESA_DIR` from the process environment).
pub(crate) fn resolve_mesa_dir(
    explicit: Option<&Path>,
) -> Result<String, StarError> {
    if let Some(p) = explicit {
        let s = p.to_string_lossy();
        if !s.trim().is_empty() {
            return Ok(s.into_owned());
        }
    }
    Err(StarError::InvalidInput(String::from(
        "you must provide the path to your mesa directory, either in your \
         inlist or by setting the MESA_DIR environment variable \
         (const/public/const_def.f90:186-197)",
    )))
}

/// Variant of [`astero_get_one_el_info`] accepting an explicit `mesa_dir`
/// without reading process environment variables (`#1841`).
#[allow(clippy::too_many_arguments)]
pub fn astero_get_one_el_info_with_mesa_dir(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    case_dir: &Path,
    output_root: &Path,
    l: usize,
    nu1: f64,
    nu2: f64,
    iscan: i32,
    i1: usize,
    i2: usize,
    store_model: bool,
    code: &str,
    mesa_dir: Option<&Path>,
) -> Result<Option<MatchedDegreeWithAlt>, StarError> {
    if l > 3 {
        return Err(StarError::InvalidInput(format!(
            "bad value for l={l} in astero_get_one_el_info \
             (astero/private/astero_support.f90:174)"
        )));
    }
    let code_low = code.trim().to_ascii_lowercase();
    let mut local_ctrl = ctrl.clone();
    local_ctrl.oscillation_code.clone_from(&code_low);
    let (_, delta_nu_model) = eval_model_delta_nu_and_nu_max(model)?;
    let raw_modes = match code_low.as_str() {
        "gyre" => {
            let mesa_dir_str = resolve_mesa_dir(mesa_dir)?;
            let mut drv =
                AsteroGyre::init(case_dir, &local_ctrl, &mesa_dir_str)?;
            drv.set_output_root(output_root, &ctrl.astero_results_directory);
            let el = i32::try_from(l).map_err(|_| {
                StarError::InvalidInput(format!("degree l={l} overflows i32"))
            })?;
            drv.get_modes(model, el, store_model)?
        }
        "adipls" => {
            let mut drv = AsteroAdipls::init_with_redistribute(
                case_dir,
                &local_ctrl,
                ctrl.do_redistribute_mesh,
            )?;
            drv.set_output_root(output_root, &ctrl.astero_results_directory);
            drv.get_one_el_info(
                model,
                l,
                nu1,
                nu2,
                iscan,
                delta_nu_model,
                store_model,
            )?
        }
        other => {
            return Err(StarError::InvalidInput(format!(
                "invalid oscillation_code: '{other}' \
                 (astero/private/astero_support.f90:142-143)"
            )));
        }
    };
    if i1 == 0 || i1 > i2 || i2 > ctrl.freq_target[l].len() {
        return Err(StarError::InvalidInput(format!(
            "invalid target slice {i1}..={i2} for l={l} (len={})",
            ctrl.freq_target[l].len()
        )));
    }
    Ok(match_osc_results_with_alt(
        &ctrl.freq_target[l][(i1 - 1)..i2],
        &raw_modes,
        l,
    ))
}

#[doc(hidden)]
pub fn match_osc_results_with_alt(
    targets: &[f64],
    modes: &[OscResult],
    l: usize,
) -> Option<MatchedDegreeWithAlt> {
    let mut out = MatchedDegreeWithAlt {
        freqs: Vec::with_capacity(targets.len()),
        inertias: Vec::with_capacity(targets.len()),
        orders: Vec::with_capacity(targets.len()),
        freqs_alt_up: vec![0.0; targets.len()],
        inertias_alt_up: vec![0.0; targets.len()],
        orders_alt_up: vec![0; targets.len()],
        freqs_alt_down: vec![0.0; targets.len()],
        inertias_alt_down: vec![0.0; targets.len()],
        orders_alt_down: vec![0; targets.len()],
    };
    let mut jprev: Option<usize> = None;

    for (idx, &target_nu) in targets.iter().enumerate() {
        let start = jprev.map_or(0, |jp| jp + 1);
        if start >= modes.len() {
            return None;
        }
        let mut best_j = start;
        let mut best_d = (modes[start].cyclic_freq - target_nu).abs();
        for (j, m) in modes.iter().enumerate().skip(start) {
            let d = (m.cyclic_freq - target_nu).abs();
            if d < best_d {
                best_d = d;
                best_j = j;
            }
            if m.cyclic_freq > target_nu {
                break;
            }
        }
        out.freqs.push(modes[best_j].cyclic_freq);
        out.inertias.push(modes[best_j].inertia);
        out.orders
            .push(isize::try_from(modes[best_j].order).unwrap_or(0));
        if l > 0 {
            if best_j > 0 {
                let md = &modes[best_j - 1];
                out.freqs_alt_down[idx] = md.cyclic_freq;
                out.inertias_alt_down[idx] = md.inertia;
                out.orders_alt_down[idx] =
                    isize::try_from(md.order).unwrap_or(0);
            }
            if best_j + 1 < modes.len() {
                let mu = &modes[best_j + 1];
                out.freqs_alt_up[idx] = mu.cyclic_freq;
                out.inertias_alt_up[idx] = mu.inertia;
                out.orders_alt_up[idx] = isize::try_from(mu.order).unwrap_or(0);
            }
        } else {
            // `astero_support.f90:161-167`, `astero_def.f90:482-483`:
            // l=0 has no alt modes, so alt_up/alt_down mirror primary.
            let m = &modes[best_j];
            out.freqs_alt_up[idx] = m.cyclic_freq;
            out.inertias_alt_up[idx] = m.inertia;
            out.orders_alt_up[idx] = out.orders[idx];
            out.freqs_alt_down[idx] = m.cyclic_freq;
            out.inertias_alt_down[idx] = m.inertia;
            out.orders_alt_down[idx] = out.orders[idx];
        }
        jprev = Some(best_j);
    }
    Some(out)
}

pub(crate) fn eval_radial_chi2(
    ctrl: &AsteroSearchControls,
    corr_l0: &[f64],
) -> f64 {
    let mut sum = 0.0_f64;
    let mut n = 0usize;
    for ((&obs, &sig), &mc) in ctrl.freq_target[0]
        .iter()
        .zip(ctrl.freq_sigma[0].iter())
        .zip(corr_l0.iter())
    {
        if obs > 0.0 && sig > 0.0 {
            let d = (mc - obs) / sig;
            sum += d * d;
            n += 1;
        }
    }
    if ctrl.weights.normalize_chi2_seismo_frequencies && n > 0 {
        sum / (n as f64)
    } else {
        sum
    }
}

#[doc(hidden)]
pub struct SurfaceCorrOutput {
    pub corrected: Vec<f64>,
    pub a_div_r: f64,
    pub correction_r: f64,
    pub surf_coef1: f64,
    pub surf_coef2: f64,
}

#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn apply_surface_corr(
    ctrl: &AsteroSearchControls,
    mod_l0: &[f64],
    in_l0: &[f64],
    all_obs: &[f64],
    all_sig: &[f64],
    all_mod: &[f64],
    all_in: &[f64],
    dnu_obs: f64,
    numax_obs: f64,
    nu_max_model: f64,
    nu_max_sun: f64,
    delta_nu_uhz: &mut f64,
) -> Result<SurfaceCorrOutput, StarError> {
    let scheme = ctrl.correction_scheme.trim().to_ascii_lowercase();
    match scheme.as_str() {
        "" | "none" => Ok(SurfaceCorrOutput {
            corrected: all_mod.to_vec(),
            a_div_r: -1.0,
            correction_r: -1.0,
            surf_coef1: 0.0,
            surf_coef2: 0.0,
        }),
        "kjeldsen" => {
            let (c, dnu_mod, adr, cr) =
                eval_kjeldsen_corr_with_solar_and_all_obs(
                    &ctrl.freq_target[0],
                    mod_l0,
                    in_l0,
                    &ctrl.l0_n_obs,
                    dnu_obs,
                    all_obs,
                    all_mod,
                    all_in,
                    numax_obs,
                    ctrl.correction_b,
                    ctrl.correction_factor,
                    ctrl.solar_delta_nu,
                    ctrl.solar_nu_max,
                )?;
            if let Some(dnu_m) = dnu_mod {
                *delta_nu_uhz = dnu_m;
            }
            let (sc1, sc2) =
                eval_surf_coefs(&scheme, adr, cr, nu_max_model, nu_max_sun);
            Ok(SurfaceCorrOutput {
                corrected: c,
                a_div_r: adr,
                correction_r: cr,
                surf_coef1: sc1,
                surf_coef2: sc2,
            })
        }
        "cubic" => {
            let (c, a3) = eval_cubic_corr(
                all_obs,
                all_sig,
                all_mod,
                all_in,
                ctrl.correction_factor,
            );
            let (sc1, sc2) =
                eval_surf_coefs(&scheme, a3, 0.0, nu_max_model, nu_max_sun);
            Ok(SurfaceCorrOutput {
                corrected: c,
                a_div_r: -1.0,
                correction_r: -1.0,
                surf_coef1: sc1,
                surf_coef2: sc2,
            })
        }
        "combined" => {
            let (c, a3, a_neg1) = eval_combined_corr(
                all_obs,
                all_sig,
                all_mod,
                all_in,
                ctrl.correction_factor,
            );
            let (sc1, sc2) =
                eval_surf_coefs(&scheme, a3, a_neg1, nu_max_model, nu_max_sun);
            Ok(SurfaceCorrOutput {
                corrected: c,
                a_div_r: -1.0,
                correction_r: -1.0,
                surf_coef1: sc1,
                surf_coef2: sc2,
            })
        }
        "power_law" => {
            let (c, a, b) = eval_power_law_corr(
                all_obs,
                all_sig,
                all_mod,
                all_in,
                mod_l0,
                in_l0,
                nu_max_model,
                ctrl.correction_factor,
            );
            let (sc1, sc2) =
                eval_surf_coefs(&scheme, a, b, nu_max_model, nu_max_sun);
            Ok(SurfaceCorrOutput {
                corrected: c,
                a_div_r: -1.0,
                correction_r: -1.0,
                surf_coef1: sc1,
                surf_coef2: sc2,
            })
        }
        "sonoi" => {
            let (c, a, b) = eval_sonoi_corr(
                all_obs,
                all_sig,
                all_mod,
                all_in,
                mod_l0,
                in_l0,
                nu_max_model,
                ctrl.correction_factor,
            );
            let (sc1, sc2) =
                eval_surf_coefs(&scheme, a, b, nu_max_model, nu_max_sun);
            Ok(SurfaceCorrOutput {
                corrected: c,
                a_div_r: -1.0,
                correction_r: -1.0,
                surf_coef1: sc1,
                surf_coef2: sc2,
            })
        }
        other => Err(StarError::InvalidInput(format!(
            "unrecognized astero correction_scheme '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        eval_alt_surface_corr, match_osc_results_with_alt, resolve_mesa_dir,
    };
    use crate::eval::surface_corr::{
        eval_combined_corr_fit_apply, eval_cubic_corr_fit_apply,
        eval_power_law_corr_fit_apply, eval_sonoi_corr_fit_apply,
        get_kjeldsen_nonradial_freq_corr,
    };
    use crate::inlist::controls::AsteroSearchControls;
    use crate::pulse::gyre_support::OscResult;
    use std::path::Path;

    fn sample_fixture() -> (
        AsteroSearchControls,
        [Vec<f64>; 4],
        [Vec<f64>; 4],
        Vec<f64>,
        Vec<f64>,
    ) {
        let ctrl = AsteroSearchControls {
            correction_b: 4.9,
            correction_factor: 1.0,
            nl: [4, 3, 0, 0],
            freq_target: [
                vec![2260.0, 2395.0, 2530.0, 2665.0],
                vec![2328.0, 2463.0, 2598.0],
                Vec::new(),
                Vec::new(),
            ],
            freq_sigma: [
                vec![0.5, 0.5, 0.5, 0.5],
                vec![0.6, 0.6, 0.6],
                Vec::new(),
                Vec::new(),
            ],
            ..AsteroSearchControls::default()
        };
        let mod_f = [
            vec![2265.0, 2400.0, 2535.0, 2670.0],
            vec![2333.0, 2468.0, 2603.0],
            Vec::new(),
            Vec::new(),
        ];
        let mod_i = [
            vec![1.0e-5, 0.8e-5, 0.6e-5, 0.5e-5],
            vec![1.2e-5, 0.9e-5, 0.7e-5],
            Vec::new(),
            Vec::new(),
        ];
        let mut all_obs = Vec::new();
        let mut all_sig = Vec::new();
        for l in 0..4 {
            all_obs.extend_from_slice(&ctrl.freq_target[l]);
            all_sig.extend_from_slice(&ctrl.freq_sigma[l]);
        }
        (ctrl, mod_f, mod_i, all_obs, all_sig)
    }

    #[test]
    fn resolve_mesa_dir_requires_explicit_non_blank_path() {
        let exp = Path::new("/custom/mesa");
        assert_eq!(resolve_mesa_dir(Some(exp)).unwrap(), "/custom/mesa");
        for blank in [Some(Path::new("   ")), None] {
            let err = resolve_mesa_dir(blank)
                .expect_err("missing or blank mesa_dir must error");
            let msg = err.to_string();
            assert!(
                msg.contains("MESA_DIR")
                    && msg.contains("const_def.f90:186-197"),
                "{msg}"
            );
        }
    }

    #[test]
    fn match_osc_results_with_alt_mirrors_l0_and_zeroes_missing_l1_edges() {
        let modes = [
            OscResult {
                el: 1,
                order: 10,
                em: 0,
                cyclic_freq: 2333.0,
                inertia: 1.2e-5,
                growth_rate: 0.0,
            },
            OscResult {
                el: 1,
                order: 11,
                em: 0,
                cyclic_freq: 2468.0,
                inertia: 0.9e-5,
                growth_rate: 0.0,
            },
        ];
        let m0 = match_osc_results_with_alt(&[2332.0, 2467.0], &modes, 0)
            .expect("l=0 match");
        assert_eq!(m0.freqs_alt_up, m0.freqs);
        assert_eq!(m0.inertias_alt_up, m0.inertias);
        assert_eq!(m0.orders_alt_up, m0.orders);
        assert_eq!(m0.freqs_alt_down, m0.freqs);
        assert_eq!(m0.inertias_alt_down, m0.inertias);
        assert_eq!(m0.orders_alt_down, m0.orders);

        let m1 = match_osc_results_with_alt(&[2332.0, 2467.0], &modes, 1)
            .expect("l=1 match");
        // best_j == 0 has no lower neighbor; best_j + 1 == modes.len() has no upper neighbor.
        assert_eq!(m1.freqs_alt_down[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(m1.inertias_alt_down[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(m1.freqs_alt_up[0].to_bits(), 2468.0_f64.to_bits());
        assert_eq!(m1.freqs_alt_down[1].to_bits(), 2333.0_f64.to_bits());
        assert_eq!(m1.freqs_alt_up[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(m1.inertias_alt_up[1].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn eval_alt_surface_corr_none_and_empty_preserve_zero_entries() {
        let (mut ctrl, mod_f, mod_i, all_obs, all_sig) = sample_fixture();
        let alt_f = [
            mod_f[0].clone(),
            vec![0.0, 2470.5, 0.0],
            Vec::new(),
            Vec::new(),
        ];
        let alt_i = [
            mod_i[0].clone(),
            vec![0.0, 0.95e-5, 0.0],
            Vec::new(),
            Vec::new(),
        ];
        for scheme in ["", "none"] {
            ctrl.correction_scheme = String::from(scheme);
            let out = eval_alt_surface_corr(
                &ctrl, &mod_f, &mod_i, &alt_f, &alt_i, &all_obs, &all_sig,
                3090.0, 3090.0, -1.0, false,
            )
            .expect("none/empty");
            assert_eq!(out[0], mod_f[0]);
            assert_eq!(out[1][0].to_bits(), 0.0_f64.to_bits());
            assert_eq!(out[1][1].to_bits(), 2470.5_f64.to_bits());
            assert_eq!(out[1][2].to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn eval_alt_surface_corr_kjeldsen_reuses_a_div_r_and_guards_zeros() {
        let (mut ctrl, mod_f, mod_i, all_obs, all_sig) = sample_fixture();
        ctrl.correction_scheme = String::from("kjeldsen");
        ctrl.freq_target[1][1] = -1.0;
        let alt_f = [
            mod_f[0].clone(),
            vec![0.0, 2470.5, 2605.5],
            Vec::new(),
            Vec::new(),
        ];
        let alt_i = [
            mod_i[0].clone(),
            vec![0.0, 0.95e-5, 0.75e-5],
            Vec::new(),
            Vec::new(),
        ];
        let preset_adr = -4.2;
        let out = eval_alt_surface_corr(
            &ctrl, &mod_f, &mod_i, &alt_f, &alt_i, &all_obs, &all_sig, 3090.0,
            3090.0, preset_adr, false,
        )
        .expect("kjeldsen");
        // l=0 is untouched (zeroed) in get_kjeldsen_freq_corr_alt_{up,down}.
        assert_eq!(out[0], vec![0.0; mod_f[0].len()]);
        // Zero alt entry stays 0.0; negative freq_target is skipped (stays 0.0).
        assert_eq!(out[1][0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(out[1][1].to_bits(), 0.0_f64.to_bits());
        let mut expected = vec![0.0; 3];
        get_kjeldsen_nonradial_freq_corr(
            preset_adr,
            ctrl.correction_b,
            3090.0,
            ctrl.correction_factor,
            true,
            &ctrl.freq_target[1],
            &alt_f[1],
            &mut expected,
            &alt_i[1],
            &mod_f[0],
            &mod_i[0],
        );
        assert_eq!(out[1][2].to_bits(), expected[2].to_bits());
        // Different a_div_r changes the output directly (no refitting).
        let out_alt = eval_alt_surface_corr(
            &ctrl, &mod_f, &mod_i, &alt_f, &alt_i, &all_obs, &all_sig, 3090.0,
            3090.0, -8.4, false,
        )
        .expect("kjeldsen second a_div_r");
        assert_ne!(out_alt[1][2].to_bits(), out[1][2].to_bits());

        // Guards: b <= 0, correction_factor <= 0, and empty l=0 return raw alt_f.
        let mut ctrl_b0 = ctrl.clone();
        ctrl_b0.correction_b = 0.0;
        let out_b0 = eval_alt_surface_corr(
            &ctrl_b0, &mod_f, &mod_i, &alt_f, &alt_i, &all_obs, &all_sig,
            3090.0, 3090.0, preset_adr, false,
        )
        .expect("kjeldsen b=0");
        assert_eq!(out_b0[1][2].to_bits(), 2605.5_f64.to_bits());

        let mut ctrl_cf0 = ctrl.clone();
        ctrl_cf0.correction_factor = 0.0;
        let out_cf0 = eval_alt_surface_corr(
            &ctrl_cf0, &mod_f, &mod_i, &alt_f, &alt_i, &all_obs, &all_sig,
            3090.0, 3090.0, preset_adr, false,
        )
        .expect("kjeldsen cf=0");
        assert_eq!(out_cf0[1][2].to_bits(), 2605.5_f64.to_bits());

        let empty_l0_f = [Vec::new(), mod_f[1].clone(), Vec::new(), Vec::new()];
        let empty_l0_i = [Vec::new(), mod_i[1].clone(), Vec::new(), Vec::new()];
        let out_nl0 = eval_alt_surface_corr(
            &ctrl,
            &empty_l0_f,
            &empty_l0_i,
            &alt_f,
            &alt_i,
            &all_obs,
            &all_sig,
            3090.0,
            3090.0,
            preset_adr,
            false,
        )
        .expect("kjeldsen nl(0)=0");
        assert_eq!(out_nl0[1][2].to_bits(), 2605.5_f64.to_bits());
    }

    #[test]
    fn eval_alt_surface_corr_fit_schemes_no_fallback_and_radial_only() {
        let (mut ctrl, mod_f, mod_i, all_obs, all_sig) = sample_fixture();
        let alt_down_f = [
            mod_f[0].clone(),
            vec![0.0, 2465.5, 2600.5],
            Vec::new(),
            Vec::new(),
        ];
        let alt_down_i = [
            mod_i[0].clone(),
            vec![0.0, 0.85e-5, 0.65e-5],
            Vec::new(),
            Vec::new(),
        ];
        let alt_up_f = [
            mod_f[0].clone(),
            vec![2335.5, 2470.5, 0.0],
            Vec::new(),
            Vec::new(),
        ];
        let alt_up_i = [
            mod_i[0].clone(),
            vec![1.25e-5, 0.95e-5, 0.0],
            Vec::new(),
            Vec::new(),
        ];
        let n0 = mod_f[0].len();
        for scheme in ["cubic", "combined", "power_law", "sonoi"] {
            ctrl.correction_scheme = String::from(scheme);
            for (alt_f, alt_i, zero_idx, valid_idx) in [
                (&alt_down_f, &alt_down_i, 0usize, 1usize),
                (&alt_up_f, &alt_up_i, 2usize, 0usize),
            ] {
                let out_full = eval_alt_surface_corr(
                    &ctrl, &mod_f, &mod_i, alt_f, alt_i, &all_obs, &all_sig,
                    3090.0, 3090.0, -1.0, false,
                )
                .expect("full fit");
                // No fallback to primary: 0.0/0.0 propagates as NaN.
                assert!(
                    !out_full[1][zero_idx].is_finite(),
                    "{scheme} full zero_idx={zero_idx} should be non-finite"
                );
                let out_rad = eval_alt_surface_corr(
                    &ctrl, &mod_f, &mod_i, alt_f, alt_i, &all_obs, &all_sig,
                    3090.0, 3090.0, -1.0, true,
                )
                .expect("radial_only fit");
                // cubic/combined propagate NaN into l=0; power_law/sonoi exit
                // on da/db NaN at iter 1 (`astero_support.f90:1090,1219`),
                // leaving initial-guess (a, b) which differs from radial_only.
                if matches!(scheme, "cubic" | "combined") {
                    assert!(
                        out_full[0][0].is_nan(),
                        "{scheme} full fit should see zero alt entry"
                    );
                } else {
                    assert_ne!(
                        out_full[0][0].to_bits(),
                        out_rad[0][0].to_bits(),
                        "{scheme} full fit should exit at initial guess on zero alt entry"
                    );
                }
                let mut flat_f = alt_f[0].clone();
                flat_f.extend_from_slice(&alt_f[1]);
                let mut flat_i = alt_i[0].clone();
                flat_i.extend_from_slice(&alt_i[1]);
                let expected = match scheme {
                    "cubic" => {
                        eval_cubic_corr_fit_apply(
                            &all_obs[..n0],
                            &all_sig[..n0],
                            &alt_f[0],
                            &alt_i[0],
                            &flat_f,
                            &flat_i,
                            ctrl.correction_factor,
                        )
                        .0
                    }
                    "combined" => {
                        eval_combined_corr_fit_apply(
                            &all_obs[..n0],
                            &all_sig[..n0],
                            &alt_f[0],
                            &alt_i[0],
                            &flat_f,
                            &flat_i,
                            ctrl.correction_factor,
                        )
                        .0
                    }
                    "power_law" => {
                        eval_power_law_corr_fit_apply(
                            &all_obs[..n0],
                            &all_sig[..n0],
                            &alt_f[0],
                            &alt_i[0],
                            &flat_f,
                            &flat_i,
                            &mod_f[0],
                            &mod_i[0],
                            3090.0,
                            ctrl.correction_factor,
                        )
                        .0
                    }
                    "sonoi" => {
                        eval_sonoi_corr_fit_apply(
                            &all_obs[..n0],
                            &all_sig[..n0],
                            &alt_f[0],
                            &alt_i[0],
                            &flat_f,
                            &flat_i,
                            &mod_f[0],
                            &mod_i[0],
                            3090.0,
                            ctrl.correction_factor,
                        )
                        .0
                    }
                    _ => unreachable!(),
                };
                for i in 0..n0 {
                    assert!(out_rad[0][i].is_finite());
                    assert_eq!(out_rad[0][i].to_bits(), expected[i].to_bits());
                }
                assert!(
                    !out_rad[1][zero_idx].is_finite(),
                    "{scheme} radial_only zero_idx={zero_idx} should be non-finite"
                );
                assert_eq!(
                    out_rad[1][zero_idx].to_bits(),
                    expected[n0 + zero_idx].to_bits()
                );
                assert!(out_rad[1][valid_idx].is_finite());
                assert_eq!(
                    out_rad[1][valid_idx].to_bits(),
                    expected[n0 + valid_idx].to_bits()
                );
            }
        }

        // #1579: cubic alt_up with all positive entries returns valid finite values.
        ctrl.correction_scheme = String::from("cubic");
        let alt_pos_f = [
            mod_f[0].clone(),
            vec![2335.5, 2470.5, 2605.5],
            Vec::new(),
            Vec::new(),
        ];
        let alt_pos_i = [
            mod_i[0].clone(),
            vec![1.25e-5, 0.95e-5, 0.75e-5],
            Vec::new(),
            Vec::new(),
        ];
        let cubic_up = eval_alt_surface_corr(
            &ctrl, &mod_f, &mod_i, &alt_pos_f, &alt_pos_i, &all_obs, &all_sig,
            3090.0, 3090.0, -1.0, false,
        )
        .expect("cubic alt_up");
        assert!(cubic_up[1].iter().all(|v| v.is_finite() && *v > 0.0));

        ctrl.correction_scheme = String::from("bogus");
        assert!(eval_alt_surface_corr(
            &ctrl, &mod_f, &mod_i, &alt_pos_f, &alt_pos_i, &all_obs, &all_sig,
            3090.0, 3090.0, -1.0, false,
        )
        .is_err());
    }
}
