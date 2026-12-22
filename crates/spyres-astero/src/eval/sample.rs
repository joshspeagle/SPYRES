// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-sample spectroscopic and asteroseismic observable evaluation and
//! composite $\chi^2$ scoring (`astero/private/extras_support.f90:155-485,671-695`).

use std::path::Path;

use spyres_num::SimplexOp;
use spyres_star::cached_photosphere_info;
use spyres_star::controls::StarError;
use spyres_star::io::history_cols_legacy::extract_history_row;
use spyres_star::io::report::eval_astero_report_scalars;
use spyres_star::pulse::write::fortran_1pe;
use spyres_star::state::model::StarModel;

use crate::eval::mode_scan::{
    apply_surface_corr, eval_alt_surface_corr, eval_radial_chi2, AltDirection,
    DegreeScanner,
};
use crate::eval::ratios_chi2::{
    eval_astero_chi2, eval_frequency_ratios_with_trimming,
    eval_r02_model_with_indices, eval_r02_obs_with_indices,
    interpolate_ratio_r010, interpolate_ratio_r02,
};
use crate::eval::surface_corr::eval_kjeldsen_params_with_solar;
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};

/// Best-fitting stellar model summary for a single evolutionary track sample.
#[derive(Debug, Clone)]
pub struct AsteroSampleResult {
    /// 1-based sample index in the optimization run.
    pub sample_number: usize,
    /// Evaluated stellar track parameter vector.
    pub params: AsteroParamSet,
    /// Evolutionary step model number at the best-fitting model.
    pub model_number: usize,
    /// Stellar age in years (`yr`).
    pub age_yr: f64,
    /// Effective temperature $T_{\mathrm{eff}}$ (`K`).
    pub teff: f64,
    /// Surface gravity $\log g$ (cgs).
    pub logg: f64,
    /// Log photospheric luminosity $\log(L/L_\odot)$.
    pub log_l: f64,
    /// Log photospheric radius $\log(R/R_\odot)$.
    pub log_r: f64,
    /// `constraint_value(i)` from the case's `set_constraint_value`, in
    /// `constraint_name` index order (`NaN` for unnamed slots;
    /// `sample_constraint_value`, `astero/private/astero_run_support.f90:999`).
    pub constraint_values: [f64; MAX_CONSTRAINTS],
    /// Model large frequency separation $\Delta\nu_{\mathrm{model}}$ ($\mu\mathrm{Hz}$).
    pub delta_nu_uhz: f64,
    /// Model frequency of maximum power $\nu_{\max,\mathrm{model}}$ ($\mu\mathrm{Hz}$).
    pub nu_max_uhz: f64,
    /// Surface-effect amplitude parameter (`a_div_r`, `a3`, `b3`, `p0`, or `s0`).
    pub a_div_r: f64,
    /// Secondary surface-effect parameter (`r`, `b1`, `p1`, or `s1`).
    pub correction_r: f64,
    /// Total weighted $\chi^2$.
    pub chi2: f64,
    /// Seismic component $\chi^2_{\mathrm{seismo}}$.
    pub chi2_seismo: f64,
    /// Spectroscopic component $\chi^2_{\mathrm{spectro}}$.
    pub chi2_spectro: f64,
    /// Radial-only frequency component $\chi^2_{\mathrm{radial}}$.
    pub chi2_radial: f64,
    /// Five-point separation ratio component $\chi^2_{r_{010}}$.
    pub chi2_r010: f64,
    /// Quadrupole-to-radial separation ratio component $\chi^2_{r_{02}}$.
    pub chi2_r02: f64,
    /// Uncorrected matched model frequencies ($\mu\mathrm{Hz}$) for $l = 0..3$.
    pub model_freqs: [Vec<f64>; 4],
    /// Surface-corrected matched model frequencies ($\mu\mathrm{Hz}$) for $l = 0..3$.
    pub model_freqs_corr: [Vec<f64>; 4],
    /// Normalized mode inertias $E_{\mathrm{norm}}$ for matched modes ($l = 0..3$).
    pub model_inertias: [Vec<f64>; 4],
    /// Radial orders $n_{pg}$ for matched modes ($l = 0..3$).
    pub model_orders: [Vec<isize>; 4],
    /// Primary surface-correction coefficient (`surf_coef1`, `astero_support.f90:1280-1333`).
    pub surf_coef1: f64,
    /// Secondary surface-correction coefficient (`surf_coef2`, `astero_support.f90:1280-1333`).
    pub surf_coef2: f64,
    /// Number of trimmed ratio pairs (`ratios_n`).
    pub ratios_n: usize,
    /// Zero-based starting $l=0$ index for frequency ratios (`ratios_l0_first`).
    pub ratios_l0_first: usize,
    /// Zero-based starting $l=1$ index for frequency ratios (`ratios_l1_first`).
    pub ratios_l1_first: usize,
    /// Observed $r_{01}$ ratios (`len = ratios_n`).
    pub obs_r01: Vec<f64>,
    /// Uncertainties $\sigma_{r_{01}}$ (`len = ratios_n`).
    pub obs_r01_sigmas: Vec<f64>,
    /// Model $r_{01}$ ratios interpolated at observed frequencies (`len = ratios_n`).
    pub model_r01: Vec<f64>,
    /// Observed $r_{10}$ ratios (`len = ratios_n`).
    pub obs_r10: Vec<f64>,
    /// Uncertainties $\sigma_{r_{10}}$ (`len = ratios_n`).
    pub obs_r10_sigmas: Vec<f64>,
    /// Model $r_{10}$ ratios interpolated at observed frequencies (`len = ratios_n`).
    pub model_r10: Vec<f64>,
    /// Observed $r_{02}$ ratios padded to `nl[0]`.
    pub obs_r02: Vec<f64>,
    /// Uncertainties $\sigma_{r_{02}}$ padded to `nl[0]` (`0.0` when unpaired).
    pub obs_r02_sigmas: Vec<f64>,
    /// Model $r_{02}$ ratios padded to `nl[0]`.
    pub model_r02: Vec<f64>,
    /// Next-best higher-frequency uncorrected matches (`save_next_best_at_higher_frequency`).
    pub model_freqs_alt_up: [Vec<f64>; 4],
    /// Surface-corrected next-best higher-frequency matches (`save_next_best_at_higher_frequency`).
    pub model_freqs_corr_alt_up: [Vec<f64>; 4],
    /// Normalized mode inertias for next-best higher-frequency matches.
    pub model_inertias_alt_up: [Vec<f64>; 4],
    /// Radial orders for next-best higher-frequency matches.
    pub model_orders_alt_up: [Vec<isize>; 4],
    /// Next-best lower-frequency uncorrected matches (`save_next_best_at_lower_frequency`).
    pub model_freqs_alt_down: [Vec<f64>; 4],
    /// Surface-corrected next-best lower-frequency matches (`save_next_best_at_lower_frequency`).
    pub model_freqs_corr_alt_down: [Vec<f64>; 4],
    /// Normalized mode inertias for next-best lower-frequency matches.
    pub model_inertias_alt_down: [Vec<f64>; 4],
    /// Radial orders for next-best lower-frequency matches.
    pub model_orders_alt_down: [Vec<isize>; 4],
    /// Simplex operation code that evaluated this sample (`sample_op_code`,
    /// `astero/private/astero_run_support.f90:755,1001`).
    pub op_code: Option<SimplexOp>,
    /// Whether `get_freq_corr` ran during this evaluation and set `surf_coef1/2`
    /// (`extras_support.f90:377,558`).
    pub freq_corr_applied: bool,
}

impl AsteroSampleResult {
    /// Returns the surface-corrected `alt_up` frequencies, failing loudly
    /// under `correction_scheme = "cubic"` when `#1579` left the array empty.
    ///
    /// # Errors
    ///
    /// Returns `StarError::InvalidInput` citing `#1579` when `scheme` is
    /// `"cubic"` and `model_freqs_corr_alt_up` was never populated because
    /// upstream `get_cubic_freq_corr_alt_up` writes `model_freq_corr` instead
    /// of `model_freq_corr_alt_up` (`astero/private/astero_support.f90:915-919`).
    pub fn alt_up_freqs_corr(
        &self,
        scheme: &str,
    ) -> Result<&[Vec<f64>; 4], StarError> {
        if scheme.trim().eq_ignore_ascii_case("cubic")
            && self.model_freqs_corr_alt_up.iter().all(Vec::is_empty)
        {
            return Err(StarError::InvalidInput(String::from(
                "cubic model_freq_corr_alt_up is left uninitialized because \
                 get_cubic_freq_corr_alt_up writes model_freq_corr instead \
                 (astero/private/astero_support.f90:915-919; #1579)",
            )));
        }
        Ok(&self.model_freqs_corr_alt_up)
    }
}

/// Spectroscopic terms of $\chi^2$ in `constraint_name` index order, with the
/// constraint values from the case's `set_constraint_value`
/// (`get_chi2_spectro`, `astero/private/extras_support.f90:671-695`).
/// Returns `(targets, sigmas, model values, names, Teff, log g, log L, log R)`.
fn eval_spectro_obs(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    constraint_values: &[f64; MAX_CONSTRAINTS],
) -> Result<
    (
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<String>,
        f64,
        f64,
        f64,
        f64,
    ),
    StarError,
> {
    let hr = extract_history_row(model)?;
    let teff = model.teff;
    let (mut obs, mut sig, mut mval, mut names) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if ctrl.include_age_in_chi2_spectro {
        obs.push(ctrl.age_target);
        sig.push(ctrl.age_sigma);
        mval.push(model.star_age);
        names.push(String::from("age"));
    }
    for (i, c) in ctrl.indexed_constraints.iter().enumerate() {
        if c.include {
            obs.push(c.target);
            sig.push(c.sigma);
            mval.push(constraint_values[i]);
            let cname = ctrl.constraint_names[i].trim();
            names.push(if cname.is_empty() {
                format!("constraint_{}", i + 1)
            } else {
                String::from(cname)
            });
        }
    }
    Ok((obs, sig, mval, names, teff, hr.log_g, hr.log_l, hr.log_r))
}

pub(crate) fn eval_model_delta_nu_and_nu_max(
    model: &StarModel,
) -> Result<(f64, f64), StarError> {
    // Match `star/private/report.f90:329-354` -> `s% delta_nu` / `s% nu_max`
    // (`astero/private/extras_support.f90:155-156`) bit-for-bit, reading
    // cached photosphere scalars populated before `extras_check_model`
    // (`star/private/report.f90:327`).
    let phot = cached_photosphere_info(model)?;
    let (_, delta_nu_uhz, nu_max_uhz, _) =
        eval_astero_report_scalars(model, &phot);
    Ok((delta_nu_uhz, nu_max_uhz))
}

/// Fast pre-screen returning `(chi2_spectro, chi2_delta_nu, delta_nu_uhz)` without mode solving.
///
/// # Errors
/// Returns [`StarError`] if `model.photosphere` has not been populated by
/// `set_phot_info`, or propagates short-array failures from
/// [`extract_history_row`].
pub fn eval_spectro_and_delta_nu_chi2(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    constraint_values: &[f64; MAX_CONSTRAINTS],
) -> Result<(f64, f64, f64), StarError> {
    let (sp_obs, sp_sig, sp_mod, _, _, _, _, _) =
        eval_spectro_obs(model, ctrl, constraint_values)?;
    let mut sum_sp = 0.0_f64;
    let cnt_sp = sp_obs.len();
    for i in 0..cnt_sp {
        let r = spyres_math::f_div_mesa(
            spyres_math::f_sub_mesa(sp_mod[i], sp_obs[i]),
            sp_sig[i],
        );
        sum_sp = spyres_math::f_add_mesa(sum_sp, spyres_math::pow2(r));
    }
    let chi2_spectro = if ctrl.weights.normalize_chi2_spectro {
        spyres_math::f_div_mesa(sum_sp, cnt_sp as f64)
    } else {
        sum_sp
    };
    let (delta_nu_uhz, _) = eval_model_delta_nu_and_nu_max(model)?;
    // `if (delta_nu_sigma > 0) chi2_delta_nu = pow2((delta_nu -
    // delta_nu_model)/delta_nu_sigma)`, else 0
    // (`astero/private/extras_support.f90:236-241`).
    let chi2_delta_nu = if ctrl.delta_nu_sigma > 0.0 {
        spyres_math::pow2((ctrl.delta_nu - delta_nu_uhz) / ctrl.delta_nu_sigma)
    } else {
        0.0
    };
    Ok((chi2_spectro, chi2_delta_nu, delta_nu_uhz))
}

/// `if (s% use_other_astero_freq_corr) then; call s% other_astero_freq_corr
/// (s% id, ierr); return` (`astero/private/astero_support.f90:1276-1279`).
/// The only `other_astero_freq_corr` here is upstream's default, which does
/// nothing (`star/other/other_astero_freq_corr.f90:30-40`), so
/// `get_freq_corr` returns without writing `model_freq_corr` or
/// `surf_coef1/2` (`astero/private/astero_support.f90:1276-1279`). They keep
/// the last values any code wrote: the plotting fallback
/// `model_freq_corr(0,:) = model_freq(0,:)`
/// (`astero/private/extras_support.f90:555`) or the initial module contents.
/// That state is not reproduced here, so the path stops (#169, #1707).
///
/// # Errors
/// [`StarError::InvalidInput`] when `use_other_astero_freq_corr` is set.
fn check_other_astero_freq_corr(
    use_other_astero_freq_corr: bool,
) -> Result<(), StarError> {
    if use_other_astero_freq_corr {
        return Err(StarError::InvalidInput(String::from(
            "use_other_astero_freq_corr: get_freq_corr returns after the \
             default other_astero_freq_corr without setting the corrected \
             frequencies, which keep whatever was last written to them \
             (astero/private/astero_support.f90:1276-1279; #169, #1707)",
        )));
    }
    Ok(())
}

struct L0SurfaceStageOutput {
    delta_nu_uhz: f64,
    a_div_r: f64,
    correction_r: f64,
    surf_coef1: f64,
    surf_coef2: f64,
    freq_corr_applied: bool,
    pre_chi2_radial: f64,
    model_freqs_corr_0: Vec<f64>,
    mode_match_failed: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_l0_surface_stage(
    model: &StarModel,
    use_other_astero_freq_corr: bool,
    ctrl: &AsteroSearchControls,
    model_freqs_0: &[f64],
    model_inertias_0: &[f64],
    dnu_obs: f64,
    numax_obs: f64,
    nu_max_uhz: f64,
    model_nu_max_sun: f64,
    initial_delta_nu_uhz: f64,
) -> Result<L0SurfaceStageOutput, StarError> {
    let mut delta_nu_uhz = initial_delta_nu_uhz;
    let (mut a_div_r, mut correction_r) = (-1.0_f64, -1.0_f64);
    let (mut surf_coef1, mut surf_coef2) = (0.0_f64, 0.0_f64);
    let mut freq_corr_applied = false;
    let mut pre_chi2_radial = 0.0_f64;
    let mut mode_match_failed = false;

    // `get_one_el_info(0)` (`astero_support.f90:182-215`) sets
    // `delta_nu_model`, `correction_r`, and `a_div_r` BEFORE
    // `have_all_l0_freqs` is checked (`extras_support.f90:552-556`).
    // When `correction_scheme /= 'kjeldsen'`, `init_obs_data` returns at
    // `astero_support.f90:646` leaving module scalar `avg_nu_obs`
    // (`astero_def.f90:523`) unset (`0.0` in static storage under MESA 26.4.1);
    // gating on `kjeldsen` emulates `avg_nu_obs == 0.0` failing `avg_nu_obs > 0`
    // at `astero_support.f90:183` (#1058, [Parity] #1058), leaving
    // `a_div_r = -1.0`, `correction_r = -1.0` (`extras_support.f90:78-79`) and
    // `delta_nu_model = s% delta_nu` (`extras_support.f90:155`).
    if ctrl
        .correction_scheme
        .trim()
        .eq_ignore_ascii_case("kjeldsen")
    {
        let (dnu_mod_opt, adr, cr) = eval_kjeldsen_params_with_solar(
            &ctrl.freq_target[0],
            model_freqs_0,
            &ctrl.l0_n_obs,
            dnu_obs,
            numax_obs,
            ctrl.correction_b,
            ctrl.correction_factor,
            ctrl.solar_delta_nu,
            ctrl.solar_nu_max,
        )?;
        if let Some(dnu_m) = dnu_mod_opt {
            delta_nu_uhz = dnu_m;
        }
        (a_div_r, correction_r) = (adr, cr);
    }

    // `have_all_l0_freqs` (`astero/private/extras_support.f90:600-618`) fixes
    // `prev = model_freq(0, 1)` outside the `i = 2..nl(0)` loop and checks
    // `model_freq(0, i) == prev`.
    let has_all_l0 = model_freqs_0.first().is_none_or(|&prev| {
        !(1..ctrl.nl[0].min(model_freqs_0.len())).any(|idx| {
            ctrl.freq_target[0].get(idx).is_some_and(|&t| t >= 0.0)
                && model_freqs_0[idx] == prev
        })
    });
    let model_freqs_corr_0 = if has_all_l0 {
        let (corrected, adr, cr, sc1, sc2, new_dnu) =
            if use_other_astero_freq_corr {
                let Some(hook) = model.aux.other_astero_freq_corr.as_ref()
                else {
                    check_other_astero_freq_corr(true)?;
                    unreachable!("check_other_astero_freq_corr(true) errors");
                };
                let args = spyres_star::OtherAsteroFreqCorrArgs {
                    model,
                    radial_only: true,
                    model_freqs: model_freqs_0,
                    model_inertias: model_inertias_0,
                    freq_target: &ctrl.freq_target[0],
                    freq_sigma: &ctrl.freq_sigma[0],
                    dnu_obs,
                    numax_obs,
                    nu_max_uhz,
                    delta_nu_uhz,
                };
                let out = hook.0.call(&args)?;
                if out.corrected.len() != model_freqs_0.len() {
                    return Err(StarError::InvalidInput(format!(
                        "other_astero_freq_corr returned {} frequencies, \
                         expected {}",
                        out.corrected.len(),
                        model_freqs_0.len()
                    )));
                }
                (
                    out.corrected,
                    out.a_div_r,
                    out.correction_r,
                    out.surf_coef1,
                    out.surf_coef2,
                    out.delta_nu_uhz,
                )
            } else {
                let mut dnu_tmp = delta_nu_uhz;
                let sc0 = apply_surface_corr(
                    ctrl,
                    model_freqs_0,
                    model_inertias_0,
                    &ctrl.freq_target[0],
                    &ctrl.freq_sigma[0],
                    model_freqs_0,
                    model_inertias_0,
                    dnu_obs,
                    numax_obs,
                    nu_max_uhz,
                    model_nu_max_sun,
                    &mut dnu_tmp,
                )?;
                (
                    sc0.corrected,
                    sc0.a_div_r,
                    sc0.correction_r,
                    sc0.surf_coef1,
                    sc0.surf_coef2,
                    dnu_tmp,
                )
            };
        delta_nu_uhz = new_dnu;
        (a_div_r, correction_r) = (adr, cr);
        (surf_coef1, surf_coef2) = (sc1, sc2);
        freq_corr_applied = true;
        pre_chi2_radial = eval_radial_chi2(ctrl, &corrected);
        if pre_chi2_radial > ctrl.chi2_radial_limit
            && ctrl.nl[1] + ctrl.nl[2] + ctrl.nl[3] > 0
        {
            mode_match_failed = true;
        }
        corrected
    } else {
        mode_match_failed = true;
        model_freqs_0.to_vec()
    };

    Ok(L0SurfaceStageOutput {
        delta_nu_uhz,
        a_div_r,
        correction_r,
        surf_coef1,
        surf_coef2,
        freq_corr_applied,
        pre_chi2_radial,
        model_freqs_corr_0,
        mode_match_failed,
    })
}

/// Evaluates spectroscopic and asteroseismic $\chi^2$ on `model` (`extras_support.f90:155-485`).
pub fn eval_model_astero_sample(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    constraint_values: &[f64; MAX_CONSTRAINTS],
    params: AsteroParamSet,
    sample_number: usize,
    case_dir: &Path,
) -> Result<AsteroSampleResult, StarError> {
    eval_model_astero_sample_with_output_root(
        model,
        ctrl,
        constraint_values,
        params,
        sample_number,
        case_dir,
        case_dir,
    )
}

/// Evaluates spectroscopic and asteroseismic $\chi^2$ on `model`, directing
/// per-model FGONG/GYRE/mode outputs and the ADIPLS unit files into
/// `output_root`.
///
/// # Errors
/// Returns [`StarError`] under the same conditions as
/// [`eval_model_astero_sample`].
#[allow(clippy::too_many_lines)]
pub fn eval_model_astero_sample_with_output_root(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    constraint_values: &[f64; MAX_CONSTRAINTS],
    params: AsteroParamSet,
    sample_number: usize,
    case_dir: &Path,
    output_root: &Path,
) -> Result<AsteroSampleResult, StarError> {
    eval_model_astero_sample_with_output_root_and_mode_info(
        model,
        ctrl,
        constraint_values,
        params,
        sample_number,
        case_dir,
        output_root,
        None,
    )
}

/// [`eval_model_astero_sample_with_output_root`] with an optional
/// `other_adipls_mode_info` callback
/// (`astero/private/adipls_support.f90:176-177`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn eval_model_astero_sample_with_output_root_and_mode_info(
    model: &StarModel,
    ctrl: &AsteroSearchControls,
    constraint_values: &[f64; MAX_CONSTRAINTS],
    params: AsteroParamSet,
    sample_number: usize,
    case_dir: &Path,
    output_root: &Path,
    other_adipls_mode_info: Option<
        crate::pulse::adipls_support::AdiplsModeInfoFn,
    >,
) -> Result<AsteroSampleResult, StarError> {
    // `get_chi2` (`astero/private/astero_support.f90:1520-1523`) rejects
    // `chi2_seismo_fraction < 0` or `> 1`.
    if !(0.0..=1.0).contains(&ctrl.weights.chi2_seismo_fraction) {
        return Err(StarError::InvalidInput(format!(
            "bad chi2_seismo_fraction={}",
            ctrl.weights.chi2_seismo_fraction
        )));
    }
    let (sp_obs, sp_sig, sp_mod, sp_names, teff, logg, log_l, log_r) =
        eval_spectro_obs(model, ctrl, constraint_values)?;
    let (mut delta_nu_uhz, nu_max_uhz) = eval_model_delta_nu_and_nu_max(model)?;
    let dnu_obs = if ctrl.delta_nu > 0.0 {
        ctrl.delta_nu
    } else {
        delta_nu_uhz
    };
    let numax_obs = if ctrl.nu_max > 0.0 {
        ctrl.nu_max
    } else {
        nu_max_uhz
    };
    let is_kjeldsen = ctrl
        .correction_scheme
        .trim()
        .eq_ignore_ascii_case("kjeldsen");
    let surf_dnu_obs = if is_kjeldsen { ctrl.delta_nu } else { dnu_obs };
    let surf_numax_obs = if is_kjeldsen { ctrl.nu_max } else { numax_obs };
    let model_nu_max_sun = if model.controls.output.nu_max_sun > 0.0 {
        model.controls.output.nu_max_sun
    } else {
        ctrl.solar_nu_max
    };

    let mut model_freqs: [Vec<f64>; 4] = Default::default();
    let mut model_freqs_corr: [Vec<f64>; 4] = Default::default();
    let mut model_inertias: [Vec<f64>; 4] = Default::default();
    let mut model_orders: [Vec<isize>; 4] = Default::default();
    let mut model_freqs_alt_up: [Vec<f64>; 4] = Default::default();
    let mut model_freqs_corr_alt_up: [Vec<f64>; 4] = Default::default();
    let mut model_inertias_alt_up: [Vec<f64>; 4] = Default::default();
    let mut model_orders_alt_up: [Vec<isize>; 4] = Default::default();
    let mut model_freqs_alt_down: [Vec<f64>; 4] = Default::default();
    let mut model_freqs_corr_alt_down: [Vec<f64>; 4] = Default::default();
    let mut model_inertias_alt_down: [Vec<f64>; 4] = Default::default();
    let mut model_orders_alt_down: [Vec<isize>; 4] = Default::default();
    let (mut a_div_r, mut correction_r) = (-1.0_f64, -1.0_f64);
    let (mut surf_coef1, mut surf_coef2) = (0.0_f64, 0.0_f64);
    let mut freq_corr_applied = false;
    let mut mode_match_failed = false;

    let need_modes = ctrl.nl.iter().sum::<usize>() > 0
        && (ctrl.weights.chi2_seismo_fraction > 0.0 || sp_obs.is_empty());
    let mut pre_chi2_radial = 0.0_f64;
    if need_modes {
        let mut scanner = DegreeScanner::init_with_mode_info(
            model,
            ctrl,
            case_dir,
            output_root,
            other_adipls_mode_info,
        )?;
        if ctrl.nl[0] > 0 {
            if let Some(m0) =
                scanner.scan_degree(model, ctrl, 0, dnu_obs, delta_nu_uhz)?
            {
                (model_freqs[0], model_inertias[0], model_orders[0]) =
                    (m0.freqs, m0.inertias, m0.orders);
                model_freqs_alt_up[0] = m0.freqs_alt_up;
                model_inertias_alt_up[0] = m0.inertias_alt_up;
                model_orders_alt_up[0] = m0.orders_alt_up;
                model_freqs_alt_down[0] = m0.freqs_alt_down;
                model_inertias_alt_down[0] = m0.inertias_alt_down;
                model_orders_alt_down[0] = m0.orders_alt_down;
                let l0_stage = eval_l0_surface_stage(
                    model,
                    model.controls.misc.use_other_astero_freq_corr,
                    ctrl,
                    &model_freqs[0],
                    &model_inertias[0],
                    surf_dnu_obs,
                    surf_numax_obs,
                    nu_max_uhz,
                    model_nu_max_sun,
                    delta_nu_uhz,
                )?;
                delta_nu_uhz = l0_stage.delta_nu_uhz;
                (a_div_r, correction_r) =
                    (l0_stage.a_div_r, l0_stage.correction_r);
                (surf_coef1, surf_coef2) =
                    (l0_stage.surf_coef1, l0_stage.surf_coef2);
                freq_corr_applied = l0_stage.freq_corr_applied;
                pre_chi2_radial = l0_stage.pre_chi2_radial;
                model_freqs_corr[0] = l0_stage.model_freqs_corr_0;
                mode_match_failed = l0_stage.mode_match_failed;
            } else {
                mode_match_failed = true;
            }
        }
        if !mode_match_failed {
            for l in 1..4 {
                if ctrl.nl[l] == 0 {
                    continue;
                }
                if let Some(ml) = scanner.scan_degree(
                    model,
                    ctrl,
                    l,
                    dnu_obs,
                    delta_nu_uhz,
                )? {
                    (model_freqs[l], model_inertias[l], model_orders[l]) =
                        (ml.freqs, ml.inertias, ml.orders);
                    model_freqs_alt_up[l] = ml.freqs_alt_up;
                    model_inertias_alt_up[l] = ml.inertias_alt_up;
                    model_orders_alt_up[l] = ml.orders_alt_up;
                    model_freqs_alt_down[l] = ml.freqs_alt_down;
                    model_inertias_alt_down[l] = ml.inertias_alt_down;
                    model_orders_alt_down[l] = ml.orders_alt_down;
                } else {
                    mode_match_failed = true;
                    break;
                }
            }
        }
        if !mode_match_failed && ctrl.nl[1] + ctrl.nl[2] + ctrl.nl[3] > 0 {
            let (mut all_obs, mut all_sig, mut all_mod, mut all_in) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for l in 0..4 {
                all_obs.extend_from_slice(&ctrl.freq_target[l]);
                all_sig.extend_from_slice(&ctrl.freq_sigma[l]);
                all_mod.extend_from_slice(&model_freqs[l]);
                all_in.extend_from_slice(&model_inertias[l]);
            }
            let (corrected, adr, cr, sc1, sc2, new_dnu) =
                if model.controls.misc.use_other_astero_freq_corr {
                    let Some(hook) = model.aux.other_astero_freq_corr.as_ref()
                    else {
                        check_other_astero_freq_corr(true)?;
                        unreachable!(
                            "check_other_astero_freq_corr(true) errors"
                        );
                    };
                    let args = spyres_star::OtherAsteroFreqCorrArgs {
                        model,
                        radial_only: false,
                        model_freqs: &all_mod,
                        model_inertias: &all_in,
                        freq_target: &all_obs,
                        freq_sigma: &all_sig,
                        dnu_obs: surf_dnu_obs,
                        numax_obs: surf_numax_obs,
                        nu_max_uhz,
                        delta_nu_uhz,
                    };
                    let out = hook.0.call(&args)?;
                    if out.corrected.len() != all_mod.len() {
                        return Err(StarError::InvalidInput(format!(
                            "other_astero_freq_corr returned {} frequencies, \
                             expected {}",
                            out.corrected.len(),
                            all_mod.len()
                        )));
                    }
                    (
                        out.corrected,
                        out.a_div_r,
                        out.correction_r,
                        out.surf_coef1,
                        out.surf_coef2,
                        out.delta_nu_uhz,
                    )
                } else {
                    let mut dnu_tmp = delta_nu_uhz;
                    let sc_all = apply_surface_corr(
                        ctrl,
                        &model_freqs[0],
                        &model_inertias[0],
                        &all_obs,
                        &all_sig,
                        &all_mod,
                        &all_in,
                        surf_dnu_obs,
                        surf_numax_obs,
                        nu_max_uhz,
                        model_nu_max_sun,
                        &mut dnu_tmp,
                    )?;
                    (
                        sc_all.corrected,
                        sc_all.a_div_r,
                        sc_all.correction_r,
                        sc_all.surf_coef1,
                        sc_all.surf_coef2,
                        dnu_tmp,
                    )
                };
            delta_nu_uhz = new_dnu;
            (a_div_r, correction_r) = (adr, cr);
            (surf_coef1, surf_coef2) = (sc1, sc2);
            freq_corr_applied = true;
            let mut offset = 0usize;
            for l in 0..4 {
                let n = model_freqs[l].len();
                model_freqs_corr[l] = corrected[offset..offset + n].to_vec();
                offset += n;
            }
            let mut cubic_a3 = 0.0_f64;
            let is_cubic =
                ctrl.correction_scheme.trim().eq_ignore_ascii_case("cubic");
            if ctrl.save_next_best_at_higher_frequency {
                eval_alt_surface_corr(
                    ctrl,
                    AltDirection::Up,
                    &model_freqs,
                    &model_inertias,
                    &model_freqs_alt_up,
                    &model_inertias_alt_up,
                    &all_obs,
                    &all_sig,
                    surf_numax_obs,
                    nu_max_uhz,
                    a_div_r,
                    false,
                    &mut model_freqs_corr,
                    &mut model_freqs_corr_alt_up,
                    &mut cubic_a3,
                )?;
            }
            if ctrl.save_next_best_at_lower_frequency {
                eval_alt_surface_corr(
                    ctrl,
                    AltDirection::Down,
                    &model_freqs,
                    &model_inertias,
                    &model_freqs_alt_down,
                    &model_inertias_alt_down,
                    &all_obs,
                    &all_sig,
                    surf_numax_obs,
                    nu_max_uhz,
                    a_div_r,
                    false,
                    &mut model_freqs_corr,
                    &mut model_freqs_corr_alt_down,
                    &mut cubic_a3,
                )?;
            }
            if is_cubic && ctrl.save_next_best_at_higher_frequency {
                // Mirror `get_freq_corr` re-calling `get_cubic_freq_corr`
                // (`astero/private/astero_support.f90:1299`) after `alt_up`
                // overwrote `model_freq_corr` (`#1579`).
                let sc_restore = apply_surface_corr(
                    ctrl,
                    &model_freqs[0],
                    &model_inertias[0],
                    &all_obs,
                    &all_sig,
                    &all_mod,
                    &all_in,
                    surf_dnu_obs,
                    surf_numax_obs,
                    nu_max_uhz,
                    model_nu_max_sun,
                    &mut delta_nu_uhz,
                )?;
                (a_div_r, correction_r) =
                    (sc_restore.a_div_r, sc_restore.correction_r);
                (surf_coef1, surf_coef2) =
                    (sc_restore.surf_coef1, sc_restore.surf_coef2);
                let mut offset = 0usize;
                for l in 0..4 {
                    let n = model_freqs[l].len();
                    model_freqs_corr[l] =
                        sc_restore.corrected[offset..offset + n].to_vec();
                    offset += n;
                }
            }
        } else if !mode_match_failed {
            let mut cubic_a3 = 0.0_f64;
            let is_cubic =
                ctrl.correction_scheme.trim().eq_ignore_ascii_case("cubic");
            if ctrl.save_next_best_at_higher_frequency {
                eval_alt_surface_corr(
                    ctrl,
                    AltDirection::Up,
                    &model_freqs,
                    &model_inertias,
                    &model_freqs_alt_up,
                    &model_inertias_alt_up,
                    &ctrl.freq_target[0],
                    &ctrl.freq_sigma[0],
                    surf_numax_obs,
                    nu_max_uhz,
                    a_div_r,
                    true,
                    &mut model_freqs_corr,
                    &mut model_freqs_corr_alt_up,
                    &mut cubic_a3,
                )?;
            }
            if ctrl.save_next_best_at_lower_frequency {
                eval_alt_surface_corr(
                    ctrl,
                    AltDirection::Down,
                    &model_freqs,
                    &model_inertias,
                    &model_freqs_alt_down,
                    &model_inertias_alt_down,
                    &ctrl.freq_target[0],
                    &ctrl.freq_sigma[0],
                    surf_numax_obs,
                    nu_max_uhz,
                    a_div_r,
                    true,
                    &mut model_freqs_corr,
                    &mut model_freqs_corr_alt_down,
                    &mut cubic_a3,
                )?;
            }
            if is_cubic && ctrl.save_next_best_at_higher_frequency {
                // Mirror `get_freq_corr` re-calling `get_cubic_freq_corr`
                // (`astero/private/astero_support.f90:1299`) after `alt_up`
                // overwrote `model_freq_corr` (`#1579`).
                let sc_restore = apply_surface_corr(
                    ctrl,
                    &model_freqs[0],
                    &model_inertias[0],
                    &ctrl.freq_target[0],
                    &ctrl.freq_sigma[0],
                    &model_freqs[0],
                    &model_inertias[0],
                    surf_dnu_obs,
                    surf_numax_obs,
                    nu_max_uhz,
                    model_nu_max_sun,
                    &mut delta_nu_uhz,
                )?;
                (a_div_r, correction_r) =
                    (sc_restore.a_div_r, sc_restore.correction_r);
                (surf_coef1, surf_coef2) =
                    (sc_restore.surf_coef1, sc_restore.surf_coef2);
                model_freqs_corr[0] = sc_restore.corrected;
            }
        }
    }

    if !mode_match_failed
        && ctrl.nl[0] > 0
        && ctrl.nl[1] > 0
        && ctrl.weights.chi2_seismo_r_010_fraction > 0.0
    {
        let obs_r = eval_frequency_ratios_with_trimming(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            dnu_obs,
            true,
            0,
            0,
            0,
        )?;
        let mod_chk = eval_frequency_ratios_with_trimming(
            &model_freqs_corr[0],
            &ctrl.freq_sigma[0],
            &model_freqs_corr[1],
            &ctrl.freq_sigma[1],
            dnu_obs,
            true,
            0,
            0,
            0,
        )?;
        if obs_r.n == 0
            || mod_chk.n != obs_r.n
            || mod_chk.l0_first != obs_r.l0_first
            || mod_chk.l1_first != obs_r.l1_first
        {
            mode_match_failed = true;
        }
    }

    if mode_match_failed {
        let cr_fail = if pre_chi2_radial > 0.0 {
            pre_chi2_radial
        } else {
            1.0e99
        };
        return Ok(AsteroSampleResult {
            sample_number,
            params,
            model_number: model.model_number,
            age_yr: model.star_age,
            teff,
            logg,
            log_l,
            log_r,
            constraint_values: *constraint_values,
            delta_nu_uhz,
            nu_max_uhz,
            a_div_r,
            correction_r,
            chi2: 1.0e99,
            chi2_seismo: 1.0e99,
            chi2_spectro: 1.0e99,
            chi2_radial: cr_fail,
            chi2_r010: 1.0e99,
            chi2_r02: 1.0e99,
            model_freqs,
            model_freqs_corr,
            model_inertias,
            model_orders,
            surf_coef1,
            surf_coef2,
            ratios_n: 0,
            ratios_l0_first: 0,
            ratios_l1_first: 0,
            obs_r01: Vec::new(),
            obs_r01_sigmas: Vec::new(),
            model_r01: Vec::new(),
            obs_r10: Vec::new(),
            obs_r10_sigmas: Vec::new(),
            model_r10: Vec::new(),
            obs_r02: Vec::new(),
            obs_r02_sigmas: Vec::new(),
            model_r02: Vec::new(),
            model_freqs_alt_up,
            model_freqs_corr_alt_up,
            model_inertias_alt_up,
            model_orders_alt_up,
            model_freqs_alt_down,
            model_freqs_corr_alt_down,
            model_inertias_alt_down,
            model_orders_alt_down,
            op_code: None,
            freq_corr_applied,
        });
    }

    let (mut all_obs, mut all_sig, mut all_corr) =
        (Vec::new(), Vec::new(), Vec::new());
    for l in 0..4 {
        for i in 0..model_freqs_corr[l].len() {
            if let (Some(&f_t), Some(&f_s)) =
                (ctrl.freq_target[l].get(i), ctrl.freq_sigma[l].get(i))
            {
                if f_t >= 0.0 && f_s > 0.0 {
                    if ctrl.trace_chi2_seismo_frequencies_info {
                        let chi2term = spyres_math::pow2(
                            (model_freqs_corr[l][i] - f_t) / f_s,
                        );
                        println!(
                            "{:6}{:6}{:6}{:6}{}{}{}{}{}{}",
                            model.model_number,
                            i + 1,
                            l,
                            model_orders[l].get(i).copied().unwrap_or(0),
                            fortran_1pe(chi2term, 20, 10, None),
                            fortran_1pe(model_freqs[l][i], 20, 10, None),
                            fortran_1pe(model_freqs_corr[l][i], 20, 10, None),
                            fortran_1pe(f_t, 20, 10, None),
                            fortran_1pe(f_s, 20, 10, None),
                            fortran_1pe(
                                spyres_math::log10(
                                    spyres_autodiff::f_max_mesa(
                                        model_inertias[l]
                                            .get(i)
                                            .copied()
                                            .unwrap_or(1.0e-30),
                                        1.0e-99,
                                    ),
                                ),
                                20,
                                10,
                                None,
                            ),
                        );
                    }
                    all_obs.push(f_t);
                    all_sig.push(f_s);
                    all_corr.push(model_freqs_corr[l][i]);
                }
            }
        }
    }

    let mut ratios_n = 0usize;
    let mut ratios_l0_first = 0usize;
    let mut ratios_l1_first = 0usize;
    let (mut r010_obs, mut r010_sig, mut r010_mod) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut obs_r01, mut obs_r01_sigmas, mut model_r01) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut obs_r10, mut obs_r10_sigmas, mut model_r10) =
        (Vec::new(), Vec::new(), Vec::new());
    if (ctrl.weights.chi2_seismo_r_010_fraction > 0.0
        || ctrl.weights.chi2_seismo_r_02_fraction > 0.0)
        && ctrl.nl[0] > 0
        && ctrl.nl[1] > 0
    {
        let obs_r = eval_frequency_ratios_with_trimming(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            dnu_obs,
            true,
            0,
            0,
            0,
        )?;
        ratios_n = obs_r.n;
        ratios_l0_first = obs_r.l0_first;
        ratios_l1_first = obs_r.l1_first;
        if obs_r.n > 0 {
            // `astero_support.f90:334-335,610-616`: `init_obs_data` always
            // computes observed `ratios_r01/r10` and `sigmas_r01/r10` whenever
            // either ratio weight > 0, leaving model ratios at `NaN` when only
            // `r_02` is scored.
            obs_r01.extend_from_slice(&obs_r.ratios_r01);
            obs_r01_sigmas.extend_from_slice(&obs_r.sigmas_r01);
            obs_r10.extend_from_slice(&obs_r.ratios_r10);
            obs_r10_sigmas.extend_from_slice(&obs_r.sigmas_r10);
            model_r01.resize(obs_r.n, f64::NAN);
            model_r10.resize(obs_r.n, f64::NAN);
        }
        if obs_r.n > 0 && ctrl.weights.chi2_seismo_r_010_fraction > 0.0 {
            let mod_r = eval_frequency_ratios_with_trimming(
                &model_freqs_corr[0],
                &ctrl.freq_sigma[0],
                &model_freqs_corr[1],
                &ctrl.freq_sigma[1],
                dnu_obs,
                false,
                obs_r.n,
                obs_r.l0_first,
                obs_r.l1_first,
            )?;
            let l0_mod_axis =
                &model_freqs[0][obs_r.l0_first + 1..=obs_r.l0_first + obs_r.n];
            let l1_mod_axis =
                &model_freqs[1][obs_r.l1_first + 1..=obs_r.l1_first + obs_r.n];
            for k in 0..obs_r.n {
                let f0_obs = ctrl.freq_target[0][obs_r.l0_first + 1 + k];
                let f1_obs = ctrl.freq_target[1][obs_r.l1_first + 1 + k];
                let mr01 = interpolate_ratio_r010(
                    f0_obs,
                    l0_mod_axis,
                    &mod_r.ratios_r01,
                );
                let mr10 = interpolate_ratio_r010(
                    f1_obs,
                    l1_mod_axis,
                    &mod_r.ratios_r10,
                );
                if ctrl.trace_chi2_seismo_ratios_info {
                    println!(
                        "r01_obs={:.6} r01_mod={:.6} r10_obs={:.6} r10_mod={:.6}",
                        obs_r.ratios_r01[k], mr01, obs_r.ratios_r10[k], mr10
                    );
                }
                model_r01[k] = mr01;
                model_r10[k] = mr10;
                r010_obs.push(obs_r.ratios_r01[k]);
                r010_obs.push(obs_r.ratios_r10[k]);
                r010_sig.push(obs_r.sigmas_r01[k]);
                r010_sig.push(obs_r.sigmas_r10[k]);
                r010_mod.push(mr01);
                r010_mod.push(mr10);
            }
        }
    }

    let (mut r02_obs_vec, mut r02_sig_vec, mut r02_mod_vec) =
        (Vec::new(), Vec::new(), Vec::new());
    // Results columns `r02_obs_<k>`, `r02_obs_sigmas_<k>`, `r02_<k>` for
    // `k = 1..nl(0)` (`astero_def.f90:1231-1236`): upstream's ratio arrays
    // start as NaN (`fill_with_NaNs`, `astero_support.f90:435`) and the
    // sigmas as 0, and every entry is written whatever its sigma.
    let mut obs_r02 = vec![f64::NAN; ctrl.nl[0]];
    let mut obs_r02_sigmas = vec![0.0_f64; ctrl.nl[0]];
    let mut model_r02 = vec![f64::NAN; ctrl.nl[0]];
    // Upstream's gate (`astero_support.f90:1451`): `max_el >= 2` exactly
    // when `nl(2) > 0` or `nl(3) > 0` (`extras_support.f90:382-390`).
    let r02_gate = ctrl.weights.chi2_seismo_r_02_fraction > 0.0
        && (ctrl.nl[2] > 0 || ctrl.nl[3] > 0);
    if r02_gate
        && ctrl.nl[0] > 0
        && ctrl.nl[1] > 0
        && ctrl.nl[2] > 0
        && ratios_n > 0
    {
        let obs_r2 = eval_r02_obs_with_indices(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            &ctrl.freq_target[2],
            &ctrl.freq_sigma[2],
            ratios_n,
            ratios_l0_first,
            ratios_l1_first,
        );
        for (k, (&r, &s)) in
            obs_r2.ratios_r02.iter().zip(&obs_r2.sigmas_r02).enumerate()
        {
            if k < ctrl.nl[0] {
                obs_r02[k] = r;
                obs_r02_sigmas[k] = s;
            }
        }
        // `max_el_for_chi2 >= 2` (`extras_support.f90:422-425`,
        // `astero_support.f90:1451`): the l = 1, 2 modes were found.
        if !model_freqs_corr[1].is_empty() && !model_freqs_corr[2].is_empty() {
            let (rm, _) = eval_r02_model_with_indices(
                &model_freqs_corr[0],
                &model_freqs_corr[1],
                &model_freqs_corr[2],
                ratios_l0_first,
                ratios_l1_first,
                &obs_r2,
            )?;
            // The `r02_<k>` columns and the best-sample r02 table write the
            // model ratio `model_ratios_r02(k)` itself, not the interpolated
            // value (`astero_def.f90:1235,1414-1416`, through
            // `best_ratios_r02`, `extras_support.f90:740`).
            for (k, &r) in rm.iter().enumerate().take(ctrl.nl[0]) {
                model_r02[k] = r;
            }
            // `astero_support.f90:1451-1476`: `do i=1,nl(0)`, skipping
            // `sigmas_r02(i) == 0`, interpolated on the uncorrected
            // `model_freq(0,:)` (deferred upstream bug #870).
            for i in 1..=ctrl.nl[0] {
                let s = obs_r2.sigmas_r02.get(i - 1).copied().unwrap_or(0.0);
                if s == 0.0 {
                    continue;
                }
                let k = i - 1;
                let val_m = interpolate_ratio_r02(
                    ctrl.freq_target[0][i + ratios_l0_first],
                    &model_freqs[0],
                    &rm,
                    &obs_r2.sigmas_r02,
                    ctrl.nl[0],
                );
                if ctrl.trace_chi2_seismo_ratios_info {
                    println!(
                        "r02_obs={:.6} r02_mod={:.6} sigma={:.6}",
                        obs_r2.ratios_r02[k], val_m, s
                    );
                }
                r02_obs_vec.push(obs_r2.ratios_r02[k]);
                r02_sig_vec.push(s);
                r02_mod_vec.push(val_m);
            }
        }
    }
    // `astero_support.f90:1467-1471`: under upstream's gate, no evaluable
    // r02 term is an error (`ierr = -1`), not a zero chi2. This includes
    // `nl(0) = 0`, `nl(1) = 0` and no ratio overlap, where every
    // `sigmas_r02` is 0 (`:607`).
    if r02_gate && r02_mod_vec.is_empty() {
        return Err(StarError::InvalidInput(
            "chi2_seismo_r_02_fraction > 0 but cannot evaluate r_02 \
             (astero/private/astero_support.f90:1467-1471)"
                .to_string(),
        ));
    }

    let (chi2, chi2_seismo, chi2_spectro, mut chi2_radial, chi2_r010, chi2_r02) =
        eval_astero_chi2(
            &ctrl.weights,
            &all_obs,
            &all_sig,
            &all_corr,
            &r010_obs,
            &r010_sig,
            &r010_mod,
            &r02_obs_vec,
            &r02_sig_vec,
            &r02_mod_vec,
            ctrl.delta_nu,
            ctrl.delta_nu_sigma,
            delta_nu_uhz,
            ctrl.nu_max,
            ctrl.nu_max_sigma,
            nu_max_uhz,
            &sp_obs,
            &sp_sig,
            &sp_mod,
        );
    if !model_freqs_corr[0].is_empty() {
        chi2_radial = eval_radial_chi2(ctrl, &model_freqs_corr[0]);
    }
    if ctrl.trace_chi2_spectro_info {
        for i in 0..sp_obs.len() {
            if sp_sig[i] > 0.0 {
                let d = (sp_mod[i] - sp_obs[i]) / sp_sig[i];
                println!(
                    "chi2_spectro_info {} val={:.6} obs={:.6} sigma={:.6} chi2term={:.6}",
                    sp_names[i], sp_mod[i], sp_obs[i], sp_sig[i], d * d
                );
            }
        }
        println!("chi2_spectro={chi2_spectro:.6}");
    }
    if ctrl.trace_chi2_seismo_delta_nu_info && ctrl.delta_nu_sigma > 0.0 {
        let chi2_dnu = spyres_math::pow2(
            (ctrl.delta_nu - delta_nu_uhz) / ctrl.delta_nu_sigma,
        );
        println!(
            "chi2_delta_nu={chi2_dnu:.6} delta_nu_model={delta_nu_uhz:.6} delta_nu_obs={:.6}",
            ctrl.delta_nu
        );
    }
    if ctrl.trace_chi2_seismo_nu_max_info && ctrl.nu_max_sigma > 0.0 {
        let chi2_numax =
            spyres_math::pow2((ctrl.nu_max - nu_max_uhz) / ctrl.nu_max_sigma);
        println!(
            "chi2_nu_max={chi2_numax:.6} nu_max_model={nu_max_uhz:.6} nu_max_obs={:.6}",
            ctrl.nu_max
        );
    }

    Ok(AsteroSampleResult {
        sample_number,
        params,
        model_number: model.model_number,
        age_yr: model.star_age,
        teff,
        logg,
        log_l,
        log_r,
        constraint_values: *constraint_values,
        delta_nu_uhz,
        nu_max_uhz,
        a_div_r,
        correction_r,
        chi2,
        chi2_seismo,
        chi2_spectro,
        chi2_radial,
        chi2_r010,
        chi2_r02,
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
        model_freqs_alt_up,
        model_freqs_corr_alt_up,
        model_inertias_alt_up,
        model_orders_alt_up,
        model_freqs_alt_down,
        model_freqs_corr_alt_down,
        model_inertias_alt_down,
        model_orders_alt_down,
        op_code: None,
        freq_corr_applied,
    })
}

#[cfg(test)]
#[path = "../unit_tests/inline/eval_sample.rs"]
mod tests;
