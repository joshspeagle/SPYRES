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
    eval_combined_corr, eval_cubic_corr,
    eval_kjeldsen_corr_with_solar_and_all_obs, eval_power_law_corr,
    eval_sonoi_corr, eval_surf_coefs,
};
use crate::inlist::controls::AsteroSearchControls;
use crate::pulse::adipls_support::AsteroAdipls;
use crate::pulse::gyre_support::{AsteroGyre, OscResult};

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
    dnu_obs: f64,
    numax_obs: f64,
    nu_max_uhz: f64,
    model_nu_max_sun: f64,
) -> Result<[Vec<f64>; 4], StarError> {
    let mut alt_mod = Vec::new();
    let mut alt_in = Vec::new();
    for l in 0..4 {
        for i in 0..model_freqs[l].len() {
            let af = alt_freqs[l].get(i).copied().unwrap_or(0.0);
            let ai = alt_inertias[l].get(i).copied().unwrap_or(0.0);
            if l > 0 && af > 0.0 && ai > 0.0 {
                alt_mod.push(af);
                alt_in.push(ai);
            } else {
                alt_mod.push(model_freqs[l][i]);
                alt_in.push(model_inertias[l][i]);
            }
        }
    }
    let mut dnu_scratch = 0.0;
    let sc: SurfaceCorrOutput = apply_surface_corr(
        ctrl,
        &model_freqs[0],
        &model_inertias[0],
        all_obs,
        all_sig,
        &alt_mod,
        &alt_in,
        dnu_obs,
        numax_obs,
        nu_max_uhz,
        model_nu_max_sun,
        &mut dnu_scratch,
    )?;
    let mut out: [Vec<f64>; 4] = Default::default();
    let mut offset = 0usize;
    for l in 0..4 {
        let n = model_freqs[l].len();
        out[l] = sc.corrected[offset..offset + n].to_vec();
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

/// Resolves `MESA_DIR` from the process environment, treating empty or
/// whitespace-only values as unset (`#1841`).
pub(crate) fn resolve_mesa_dir_from_env() -> Option<std::path::PathBuf> {
    std::env::var("MESA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from)
}

/// Resolves the effective `MESA_DIR` following upstream `do_const_init`
/// (`const/public/const_def.f90:185-197`): explicit `mesa_dir`, else
/// `env_mesa_dir`, else an explicit error (no `"."` fallback).
fn resolve_mesa_dir_with_env(
    explicit: Option<&Path>,
    env_mesa_dir: Option<&Path>,
) -> Result<String, StarError> {
    if let Some(p) = explicit {
        let s = p.to_string_lossy();
        if !s.trim().is_empty() {
            return Ok(s.into_owned());
        }
    }
    if let Some(p) = env_mesa_dir {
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

/// Resolves the effective `MESA_DIR` from an explicit path or the `MESA_DIR`
/// environment variable, matching `const/public/const_def.f90:185-197`.
pub(crate) fn resolve_mesa_dir(
    explicit: Option<&Path>,
) -> Result<String, StarError> {
    let env_mesa_dir = resolve_mesa_dir_from_env();
    resolve_mesa_dir_with_env(explicit, env_mesa_dir.as_deref())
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
    use super::resolve_mesa_dir_with_env;
    use std::path::Path;

    #[test]
    fn resolve_mesa_dir_prefers_explicit_then_env_else_errors() {
        let exp = Path::new("/custom/mesa");
        let env_p = Path::new("/env/mesa");
        assert_eq!(
            resolve_mesa_dir_with_env(Some(exp), Some(env_p)).unwrap(),
            "/custom/mesa"
        );
        assert_eq!(
            resolve_mesa_dir_with_env(Some(Path::new("   ")), Some(env_p))
                .unwrap(),
            "/env/mesa"
        );
        assert_eq!(
            resolve_mesa_dir_with_env(None, Some(env_p)).unwrap(),
            "/env/mesa"
        );
        let err = resolve_mesa_dir_with_env(None, None)
            .expect_err("missing mesa_dir and MESA_DIR must error");
        let msg = err.to_string();
        assert!(
            msg.contains("MESA_DIR") && msg.contains("const_def.f90:186-197"),
            "{msg}"
        );
    }
}
