// SPDX-License-Identifier: GPL-3.0-or-later
//! Sample evaluation reusing `spyres-astero::eval::{mode_scan, ratios_chi2,
//! surface_corr}` and `spyres-astero::search::sample_io`, plus dual
//! stop-and-best-chi2 reporting against MESA reference rows (`#1457(b)`).

use std::path::Path;

use spyres_astero::eval::mode_scan::{
    apply_surface_corr, match_osc_results_with_alt,
};
use spyres_astero::eval::ratios_chi2::{
    eval_astero_chi2, eval_frequency_ratios_with_trimming,
    eval_r02_model_with_indices, eval_r02_obs_with_indices,
    interpolate_ratio_r010, interpolate_ratio_r02,
};
use spyres_astero::eval::sample::AsteroSampleResult;
use spyres_astero::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
};
use spyres_astero::pulse::gyre_support::OscResult;
use spyres_astero::search::sample_io::save_sample_results_to_file;

use crate::adapter::AsteroObservables;

/// Computes radial-mode `chi2_radial` from surface-corrected `l = 0` modes.
#[must_use]
pub fn eval_radial_chi2(ctrl: &AsteroSearchControls, corr_l0: &[f64]) -> f64 {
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

fn eval_spectro_obs(
    obs: &AsteroObservables,
    ctrl: &AsteroSearchControls,
    constraint_values: &[f64; MAX_CONSTRAINTS],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut sp_obs, mut sp_sig, mut sp_mod) =
        (Vec::new(), Vec::new(), Vec::new());
    if ctrl.include_age_in_chi2_spectro {
        sp_obs.push(ctrl.age_target);
        sp_sig.push(ctrl.age_sigma);
        sp_mod.push(obs.age_yr);
    }
    let (_, indexed_constraints) =
        crate::controls_ext::extract_constraints(ctrl);
    for (i, c) in indexed_constraints.iter().enumerate() {
        if c.include {
            sp_obs.push(c.target);
            sp_sig.push(c.sigma);
            sp_mod.push(constraint_values[i]);
        }
    }
    (sp_obs, sp_sig, sp_mod)
}

/// Evaluates an [`AsteroSampleResult`] from new-engine [`AsteroObservables`]
/// and per-degree oscillation modes (`modes_by_l[0..=3]`), delegating mode
/// matching, surface correction, ratio calculation, and composite `chi2`
/// directly to `spyres-astero`, using the star's own `nu_max_sun` default
/// (`star/defaults/controls.defaults:7875`).
///
/// # Errors
/// Returns an error string for invalid `chi2_seismo_fraction`, missing
/// evaluable `r_02` terms when weighted, or `spyres-astero` errors.
pub fn eval_next_astero_sample(
    obs: &AsteroObservables,
    ctrl: &AsteroSearchControls,
    params: AsteroParamSet,
    sample_number: usize,
    model_number: usize,
    modes_by_l: &[Vec<OscResult>; 4],
) -> Result<AsteroSampleResult, String> {
    eval_next_astero_sample_with_nu_max_sun(
        obs,
        ctrl,
        params,
        sample_number,
        model_number,
        modes_by_l,
        crate::adapter::STAR_NU_MAX_SUN,
    )
}

/// Evaluates an [`AsteroSampleResult`] with an explicit solar reference
/// `nu_max_sun` (`uHz`) for surface correction.
///
/// # Errors
/// Returns an error string for invalid `chi2_seismo_fraction`, missing
/// evaluable `r_02` terms when weighted, or `spyres-astero` errors.
#[allow(clippy::too_many_lines)]
pub fn eval_next_astero_sample_with_nu_max_sun(
    obs: &AsteroObservables,
    ctrl: &AsteroSearchControls,
    params: AsteroParamSet,
    sample_number: usize,
    model_number: usize,
    modes_by_l: &[Vec<OscResult>; 4],
    nu_max_sun: f64,
) -> Result<AsteroSampleResult, String> {
    if !(0.0..=1.0).contains(&ctrl.weights.chi2_seismo_fraction) {
        return Err(format!(
            "bad chi2_seismo_fraction={}",
            ctrl.weights.chi2_seismo_fraction
        ));
    }
    let constraint_values = obs.fill_constraints(ctrl)?;
    let (sp_obs, sp_sig, sp_mod) =
        eval_spectro_obs(obs, ctrl, &constraint_values);
    let mut delta_nu_uhz = obs.delta_nu_uhz;
    let nu_max_uhz = obs.nu_max_uhz;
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

    let mut model_freqs: [Vec<f64>; 4] = Default::default();
    let mut model_freqs_corr: [Vec<f64>; 4] = Default::default();
    let mut model_inertias: [Vec<f64>; 4] = Default::default();
    let mut model_orders: [Vec<isize>; 4] = Default::default();
    let mut model_freqs_alt_up: [Vec<f64>; 4] = Default::default();
    let mut model_inertias_alt_up: [Vec<f64>; 4] = Default::default();
    let mut model_orders_alt_up: [Vec<isize>; 4] = Default::default();
    let mut model_freqs_alt_down: [Vec<f64>; 4] = Default::default();
    let mut model_inertias_alt_down: [Vec<f64>; 4] = Default::default();
    let mut model_orders_alt_down: [Vec<isize>; 4] = Default::default();
    let (mut a_div_r, mut correction_r) = (-1.0_f64, -1.0_f64);
    let (mut surf_coef1, mut surf_coef2) = (0.0_f64, 0.0_f64);
    let mut freq_corr_applied = false;
    let mut mode_match_failed = false;
    let mut pre_chi2_radial = 0.0_f64;

    let need_modes = ctrl.nl.iter().sum::<usize>() > 0
        && (ctrl.weights.chi2_seismo_fraction > 0.0 || sp_obs.is_empty());

    if need_modes {
        for l in 0..4 {
            if ctrl.nl[l] == 0 {
                continue;
            }
            if let Some(m) = match_osc_results_with_alt(
                &ctrl.freq_target[l],
                &modes_by_l[l],
                l,
            ) {
                model_freqs[l] = m.freqs;
                model_inertias[l] = m.inertias;
                model_orders[l] = m.orders;
                model_freqs_alt_up[l] = m.freqs_alt_up;
                model_inertias_alt_up[l] = m.inertias_alt_up;
                model_orders_alt_up[l] = m.orders_alt_up;
                model_freqs_alt_down[l] = m.freqs_alt_down;
                model_inertias_alt_down[l] = m.inertias_alt_down;
                model_orders_alt_down[l] = m.orders_alt_down;
                if l == 0
                    && ctrl.chi2_radial_limit > 0.0
                    && ctrl.nl[1] + ctrl.nl[2] + ctrl.nl[3] > 0
                {
                    let n0 = model_freqs[0].len();
                    let mut dnu_tmp = delta_nu_uhz;
                    let sc0 = apply_surface_corr(
                        ctrl,
                        &model_freqs[0],
                        &model_inertias[0],
                        &ctrl.freq_target[0][..n0],
                        &ctrl.freq_sigma[0][..n0],
                        &model_freqs[0],
                        &model_inertias[0],
                        surf_dnu_obs,
                        surf_numax_obs,
                        nu_max_uhz,
                        nu_max_sun,
                        &mut dnu_tmp,
                    )
                    .map_err(|e| e.to_string())?;
                    pre_chi2_radial = eval_radial_chi2(ctrl, &sc0.corrected);
                    if pre_chi2_radial > ctrl.chi2_radial_limit {
                        mode_match_failed = true;
                        model_freqs_corr[0] = sc0.corrected;
                        break;
                    }
                }
            } else {
                mode_match_failed = true;
                break;
            }
        }
    }

    if need_modes && !mode_match_failed {
        let (mut all_obs, mut all_sig, mut all_mod, mut all_in) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for l in 0..4 {
            all_obs.extend_from_slice(&ctrl.freq_target[l]);
            all_sig.extend_from_slice(&ctrl.freq_sigma[l]);
            all_mod.extend_from_slice(&model_freqs[l]);
            all_in.extend_from_slice(&model_inertias[l]);
        }
        let sc = apply_surface_corr(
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
            nu_max_sun,
            &mut delta_nu_uhz,
        )
        .map_err(|e| e.to_string())?;
        (a_div_r, correction_r) = (sc.a_div_r, sc.correction_r);
        (surf_coef1, surf_coef2) = (sc.surf_coef1, sc.surf_coef2);
        freq_corr_applied = true;
        let mut offset = 0usize;
        for l in 0..4 {
            let n = model_freqs[l].len();
            model_freqs_corr[l] = sc.corrected[offset..offset + n].to_vec();
            offset += n;
        }
        if !model_freqs_corr[0].is_empty() {
            pre_chi2_radial = eval_radial_chi2(ctrl, &model_freqs_corr[0]);
        }
    }

    let (mut ratios_n, mut ratios_l0_first, mut ratios_l1_first) = (0, 0, 0);
    let (mut r010_obs, mut r010_sig, mut r010_mod) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut obs_r01, mut obs_r01_sigmas, mut model_r01) =
        (Vec::new(), Vec::new(), Vec::new());
    let (mut obs_r10, mut obs_r10_sigmas, mut model_r10) =
        (Vec::new(), Vec::new(), Vec::new());

    if !mode_match_failed
        && (ctrl.weights.chi2_seismo_r_010_fraction > 0.0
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
        )
        .map_err(|e| e.to_string())?;
        ratios_n = obs_r.n;
        ratios_l0_first = obs_r.l0_first;
        ratios_l1_first = obs_r.l1_first;
        if obs_r.n > 0 {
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
            )
            .map_err(|e| e.to_string())?;
            let l0_axis =
                &model_freqs[0][obs_r.l0_first + 1..=obs_r.l0_first + obs_r.n];
            let l1_axis =
                &model_freqs[1][obs_r.l1_first + 1..=obs_r.l1_first + obs_r.n];
            for k in 0..obs_r.n {
                let f0_obs = ctrl.freq_target[0][obs_r.l0_first + 1 + k];
                let f1_obs = ctrl.freq_target[1][obs_r.l1_first + 1 + k];
                let mr01 =
                    interpolate_ratio_r010(f0_obs, l0_axis, &mod_r.ratios_r01);
                let mr10 =
                    interpolate_ratio_r010(f1_obs, l1_axis, &mod_r.ratios_r10);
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
    let mut obs_r02 = vec![f64::NAN; ctrl.nl[0]];
    let mut obs_r02_sigmas = vec![0.0_f64; ctrl.nl[0]];
    let mut model_r02 = vec![f64::NAN; ctrl.nl[0]];
    let r02_gate = !mode_match_failed
        && ctrl.weights.chi2_seismo_r_02_fraction > 0.0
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
        if !model_freqs_corr[1].is_empty() && !model_freqs_corr[2].is_empty() {
            let (rm, _) = eval_r02_model_with_indices(
                &model_freqs_corr[0],
                &model_freqs_corr[1],
                &model_freqs_corr[2],
                ratios_l0_first,
                ratios_l1_first,
                &obs_r2,
            )
            .map_err(|e| e.to_string())?;
            for (k, &r) in rm.iter().enumerate().take(ctrl.nl[0]) {
                model_r02[k] = r;
            }
            for i in 1..=ctrl.nl[0] {
                let s = obs_r2.sigmas_r02.get(i - 1).copied().unwrap_or(0.0);
                if s == 0.0 {
                    continue;
                }
                let val_m = interpolate_ratio_r02(
                    ctrl.freq_target[0][i + ratios_l0_first],
                    &model_freqs[0],
                    &rm,
                    &obs_r2.sigmas_r02,
                    ctrl.nl[0],
                );
                r02_obs_vec.push(obs_r2.ratios_r02[i - 1]);
                r02_sig_vec.push(s);
                r02_mod_vec.push(val_m);
            }
        }
    }
    if !mode_match_failed && r02_gate && r02_mod_vec.is_empty() {
        return Err(
            "chi2_seismo_r_02_fraction > 0 but cannot evaluate r_02".to_owned()
        );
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
            model_number,
            age_yr: obs.age_yr,
            teff: obs.teff_k,
            logg: obs.log_g,
            log_l: obs.log_l,
            log_r: obs.log_r,
            constraint_values,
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
            model_freqs_corr_alt_up: Default::default(),
            model_inertias_alt_up,
            model_orders_alt_up,
            model_freqs_alt_down,
            model_freqs_corr_alt_down: Default::default(),
            model_inertias_alt_down,
            model_orders_alt_down,
            op_code: None,
            freq_corr_applied,
        });
    }

    let (mut all_obs, mut all_sig, mut all_corr) =
        (Vec::new(), Vec::new(), Vec::new());
    for l in 0..4 {
        for (i, &freq_c) in model_freqs_corr[l].iter().enumerate() {
            if let (Some(&f_t), Some(&f_s)) =
                (ctrl.freq_target[l].get(i), ctrl.freq_sigma[l].get(i))
            {
                if f_t >= 0.0 && f_s > 0.0 {
                    all_obs.push(f_t);
                    all_sig.push(f_s);
                    all_corr.push(freq_c);
                }
            }
        }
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

    Ok(AsteroSampleResult {
        sample_number,
        params,
        model_number,
        age_yr: obs.age_yr,
        teff: obs.teff_k,
        logg: obs.log_g,
        log_l: obs.log_l,
        log_r: obs.log_r,
        constraint_values,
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
        model_freqs_corr_alt_up: Default::default(),
        model_inertias_alt_up,
        model_orders_alt_up,
        model_freqs_alt_down,
        model_freqs_corr_alt_down: Default::default(),
        model_inertias_alt_down,
        model_orders_alt_down,
        op_code: None,
        freq_corr_applied,
    })
}

/// Reference best-fit row from MESA's own search results (`#1457(b)`).
#[derive(Debug, Clone, Copy)]
pub struct MesaReferenceBest {
    /// Total `chi2` found by MESA.
    pub chi2: f64,
    /// Seismic `chi2_seismo` found by MESA.
    pub chi2_seismo: f64,
    /// Spectroscopic `chi2_spectro` found by MESA.
    pub chi2_spectro: f64,
    /// Best parameter vector found by MESA.
    pub params: AsteroParamSet,
    /// Model age (`yr`).
    pub age_yr: f64,
}

impl PartialEq for MesaReferenceBest {
    fn eq(&self, other: &Self) -> bool {
        self.chi2 == other.chi2
            && self.chi2_seismo == other.chi2_seismo
            && self.chi2_spectro == other.chi2_spectro
            && crate::controls_ext::param_set_eq(&self.params, &other.params)
            && self.age_yr == other.age_yr
    }
}

/// Dual acceptance summary (`#1457(b)`): case stop/check outcome PLUS best
/// `chi2` and parameters compared against MESA's own result.
#[derive(Debug, Clone)]
pub struct SearchComparison {
    /// Whether the search finished its own stop & check cleanly.
    pub case_stop_ok: bool,
    /// Stop/termination label reported by the driver.
    pub stop_reason: String,
    /// Best `chi2` achieved across evaluated samples.
    pub best_chi2: f64,
    /// Best `chi2_seismo`.
    pub best_chi2_seismo: f64,
    /// Best `chi2_spectro`.
    pub best_chi2_spectro: f64,
    /// Best parameter set found.
    pub best_params: AsteroParamSet,
    /// Best model age (`yr`).
    pub best_age_yr: f64,
    /// Optional MESA reference comparison deltas.
    pub mesa_ref: Option<MesaReferenceBest>,
}

impl PartialEq for SearchComparison {
    fn eq(&self, other: &Self) -> bool {
        self.case_stop_ok == other.case_stop_ok
            && self.stop_reason == other.stop_reason
            && self.best_chi2 == other.best_chi2
            && self.best_chi2_seismo == other.best_chi2_seismo
            && self.best_chi2_spectro == other.best_chi2_spectro
            && crate::controls_ext::param_set_eq(
                &self.best_params,
                &other.best_params,
            )
            && self.best_age_yr == other.best_age_yr
            && self.mesa_ref == other.mesa_ref
    }
}

impl SearchComparison {
    /// Formats a human-readable log line reporting both stop/check and
    /// best `chi2`/parameters vs MESA (`#1457(b)`).
    #[must_use]
    pub fn summary_line(&self) -> String {
        let base = format!(
            "stop_ok={} reason={} best_chi2={:.6} (seismo={:.6}, spectro={:.6}) \
             M={:.5} Y={:.5} FeH={:.5} alpha={:.5} f_ov={:.5} age_yr={:.6e}",
            self.case_stop_ok,
            self.stop_reason,
            self.best_chi2,
            self.best_chi2_seismo,
            self.best_chi2_spectro,
            self.best_params.initial_mass,
            self.best_params.initial_y,
            self.best_params.initial_feh,
            self.best_params.alpha,
            self.best_params.f_ov,
            self.best_age_yr,
        );
        if let Some(m) = self.mesa_ref {
            format!(
                "{base} | mesa_chi2={:.6} dchi2={:+.6} dM={:+.5} dY={:+.5} \
                 dFeH={:+.5} dalpha={:+.5} df_ov={:+.5} dage_yr={:+.6e}",
                m.chi2,
                self.best_chi2 - m.chi2,
                self.best_params.initial_mass - m.params.initial_mass,
                self.best_params.initial_y - m.params.initial_y,
                self.best_params.initial_feh - m.params.initial_feh,
                self.best_params.alpha - m.params.alpha,
                self.best_params.f_ov - m.params.f_ov,
                self.best_age_yr - m.age_yr,
            )
        } else {
            base
        }
    }
}

/// Builds a [`SearchComparison`] from evaluated samples and an optional MESA
/// reference row (`#1457(b)`).
///
/// # Errors
/// Returns an error string when `samples` is empty or the best sample has a
/// non-finite `chi2`.
pub fn compare_best_against_mesa(
    samples: &[AsteroSampleResult],
    case_stop_ok: bool,
    stop_reason: impl Into<String>,
    mesa_ref: Option<MesaReferenceBest>,
) -> Result<SearchComparison, String> {
    let best = samples
        .iter()
        .min_by(|a, b| a.chi2.total_cmp(&b.chi2))
        .ok_or_else(|| "cannot summarize empty sample list".to_owned())?;
    if !best.chi2.is_finite() {
        return Err(format!("best sample chi2 is non-finite ({})", best.chi2));
    }
    Ok(SearchComparison {
        case_stop_ok,
        stop_reason: stop_reason.into(),
        best_chi2: best.chi2,
        best_chi2_seismo: best.chi2_seismo,
        best_chi2_spectro: best.chi2_spectro,
        best_params: best.params,
        best_age_yr: best.age_yr,
        mesa_ref,
    })
}

/// Executes a `from_file` batch of samples, honoring `ctrl.max_num_from_file`,
/// calling `eval_one(sample_number, params)` for each clean trial, saving
/// results via `spyres_astero::search::sample_io::save_sample_results_to_file`,
/// and returning both the sample list and the [`SearchComparison`].
///
/// # Errors
/// Propagates parameter-read, evaluation, or output-write errors.
pub fn run_from_file_samples<F>(
    case_dir: &Path,
    out_path: &Path,
    ctrl: &AsteroSearchControls,
    mesa_ref: Option<MesaReferenceBest>,
    mut eval_one: F,
) -> Result<(Vec<AsteroSampleResult>, SearchComparison), String>
where
    F: FnMut(usize, &AsteroParamSet) -> Result<AsteroSampleResult, String>,
{
    let mut params = ctrl
        .read_parameters_from_file(case_dir)
        .map_err(|e| e.to_string())?;
    if ctrl.max_num_from_file > 0 {
        let cap =
            usize::try_from(ctrl.max_num_from_file).unwrap_or(params.len());
        params.truncate(cap);
    }
    let mut samples = Vec::with_capacity(params.len());
    for (idx, p) in params.iter().enumerate() {
        samples.push(eval_one(idx + 1, p)?);
    }
    save_sample_results_to_file(out_path, ctrl, &samples, -1)
        .map_err(|e| e.to_string())?;
    let cmp = compare_best_against_mesa(
        &samples,
        true,
        "from_file_complete",
        mesa_ref,
    )?;
    Ok((samples, cmp))
}
