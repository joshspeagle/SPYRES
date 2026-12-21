// SPDX-License-Identifier: GPL-3.0-or-later
//! Asteroseismic surface-effect frequency correction routines.
//!
//! Implements all five upstream Fortran MESA surface correction schemes:
//! 1. `"kjeldsen"`: Kjeldsen, Bedding & Christensen-Dalsgaard (2008).
//! 2. `"cubic"` / `"bg14_1"`: Ball & Gizon (2014) 1-term $a_3 \nu^3 / \mathcal{I}$.
//! 3. `"combined"` / `"bg14_2"`: Ball & Gizon (2014) 2-term.
//! 4. `"power_law"`: Ball & Gizon (2017) free power-law $a(\nu/\nu_{\max})^b / Q_{nl}$.
//! 5. `"sonoi"`: Sonoi et al. (2015) modified Lorentzian.
//!
//! Corresponds to `astero/private/astero_support.f90:702-1341`.

use spyres_autodiff::{f_min_mesa, DualOrder1};
use spyres_math::{pow, pow3, powm1};
use spyres_star::controls::StarError;

use crate::eval::ratios_chi2::{
    eval_frequency_ratios_with_trimming, eval_r02_obs_with_indices,
    FrequencyRatiosR010, FrequencyRatiosR02Obs,
};
use crate::eval::scaling::{DELTA_NU_SUN, NU_MAX_SUN};
use crate::inlist::controls::AsteroSearchControls;

/// Linearly interpolates radial ($l=0$) mode inertia $\mathcal{I}_0(\nu)$ at
/// arbitrary frequency `freq` ($\mu\mathrm{Hz}$), clamping to endpoint values
/// outside $[\nu_{0,1}, \nu_{0,N_0}]$ and returning `0.0` when $N_0 = 0$.
///
/// Corresponds to `interpolate_l0_inertia` in `astero_support.f90:702-724`.
#[must_use]
pub fn interpolate_l0_inertia(
    freq: f64,
    l0_freqs: &[f64],
    l0_inertias: &[f64],
) -> f64 {
    let n = l0_freqs.len().min(l0_inertias.len());
    if n == 0 {
        // `astero_support.f90:706-707`: `inertia = 0; if (nl(0) == 0) return`.
        return 0.0;
    }
    if freq <= l0_freqs[0] {
        return l0_inertias[0];
    }
    if freq >= l0_freqs[n - 1] {
        return l0_inertias[n - 1];
    }
    for i in 1..n {
        if freq < l0_freqs[i] {
            let alfa =
                (freq - l0_freqs[i - 1]) / (l0_freqs[i] - l0_freqs[i - 1]);
            let beta = 1.0 - alfa;
            return alfa * l0_inertias[i] + beta * l0_inertias[i - 1];
        }
    }
    // `astero_support.f90:706`: `inertia = 0` when `freq` is NaN and misses all comparisons.
    0.0
}

/// Public wrapper matching `astero_interpolate_l0_inertia`
/// (`astero/public/astero_lib.f90:122-126`).
#[must_use]
pub fn astero_interpolate_l0_inertia(
    freq: f64,
    l0_freqs: &[f64],
    l0_inertias: &[f64],
) -> f64 {
    interpolate_l0_inertia(freq, l0_freqs, l0_inertias)
}

/// Computes Kjeldsen radial-mode frequency corrections for a given `a_div_r`
/// and power `b` (`get_kjeldsen_radial_freq_corr`,
/// `astero/private/astero_support.f90:727-748`).
pub fn get_kjeldsen_radial_freq_corr(
    a_div_r: f64,
    b: f64,
    nu_max: f64,
    correction_factor: f64,
    check_obs: bool,
    l0_obs: &[f64],
    l0_freq: &[f64],
    l0_freq_corr: &mut [f64],
) {
    let nl0 = l0_freq.len().min(l0_freq_corr.len());
    for i in 0..nl0 {
        if check_obs && l0_obs[i] < 0.0 {
            continue;
        }
        let q_nl = 1.0_f64;
        l0_freq_corr[i] = l0_freq[i];
        if b > 0.0 && correction_factor > 0.0 && l0_freq_corr[i] > 0.0 {
            l0_freq_corr[i] += correction_factor
                * (a_div_r / q_nl)
                * pow(l0_freq[i] / nu_max, b);
        }
    }
}

/// Applies Kjeldsen non-radial frequency corrections for `l > 0`
/// (`get_kjeldsen_nonradial_freq_corr`,
/// `astero/private/astero_support.f90:751-777`).
#[allow(clippy::too_many_arguments)]
pub fn get_kjeldsen_nonradial_freq_corr(
    a_div_r: f64,
    b: f64,
    nu_max: f64,
    correction_factor: f64,
    check_obs: bool,
    l_obs: &[f64],
    l_freq: &[f64],
    l_freq_corr: &mut [f64],
    l_inertia: &[f64],
    l0_freqs: &[f64],
    l0_inertia: &[f64],
) {
    let n = l_freq.len().min(l_freq_corr.len()).min(l_inertia.len());
    for i in 0..n {
        if check_obs && l_obs.get(i).is_some_and(|&v| v < 0.0) {
            continue;
        }
        l_freq_corr[i] = l_freq[i];
        if !l0_freqs.is_empty()
            && !l0_inertia.is_empty()
            && b > 0.0
            && correction_factor > 0.0
            && l_freq_corr[i] > 0.0
        {
            let q_nl = l_inertia[i]
                / interpolate_l0_inertia(l_freq[i], l0_freqs, l0_inertia);
            l_freq_corr[i] += correction_factor
                * (a_div_r / q_nl)
                * pow(l_freq[i] / nu_max, b);
        }
    }
}

/// Output of [`init_obs_data`] (`astero/private/astero_support.f90:590-699`).
#[derive(Debug, Clone)]
pub struct InitObsDataOutput {
    /// Trimmed $r_{01}/r_{10}$ separation ratios when requested.
    pub ratios_r010: Option<FrequencyRatiosR010>,
    /// Observed $r_{02}$ ratios and fixed $l=2$ pairings when requested.
    pub ratios_r02: Option<FrequencyRatiosR02Obs>,
    /// Mean positive $l=0$ target frequency ($\mu\mathrm{Hz}$), or `0.0`.
    pub avg_nu_obs: f64,
    /// Mean radial order of positive $l=0$ targets, or `0.0`.
    pub avg_radial_n: f64,
    /// Effective $\Delta\nu$ ($\mu\mathrm{Hz}$) after optional WLS inference.
    pub delta_nu: f64,
    /// Effective $\sigma_{\Delta\nu}$ ($\mu\mathrm{Hz}$) after optional WLS inference.
    pub delta_nu_sigma: f64,
    /// Estimated or provided $l=0$ radial orders.
    pub l0_n_obs: Vec<f64>,
}

/// Initializes observed frequency ratios, radial orders `l0_n_obs`, optional
/// weighted linear-regression $\Delta\nu$ / $\sigma_{\Delta\nu}$, and Kjeldsen
/// radial reference moments matching `init_obs_data`
/// (`astero/private/astero_support.f90:590-699`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if ratio computation fails, array
/// inputs are shorter than `nl(0)` (`#169`), `l0_n_obs(1) <= 0` with
/// `delta_nu <= 0`, or `norders < nl(0)` leaves `l0_n_obs` trailing slots
/// unset (`astero/private/astero_support.f90:648-684`, `#169`).
pub fn init_obs_data(
    ctrl: &AsteroSearchControls,
) -> Result<InitObsDataOutput, StarError> {
    let mut ratios_r010 = None;
    let mut ratios_r02 = None;
    let mut delta_nu = ctrl.delta_nu;
    let mut delta_nu_sigma = ctrl.delta_nu_sigma;
    let mut l0_n_obs = ctrl.l0_n_obs.clone();

    let nl0 = ctrl.nl[0];
    if nl0 == 0 {
        return Ok(InitObsDataOutput {
            ratios_r010,
            ratios_r02,
            avg_nu_obs: 0.0,
            avg_radial_n: 0.0,
            delta_nu,
            delta_nu_sigma,
            l0_n_obs,
        });
    }
    if ctrl.freq_target[0].len() < nl0 {
        return Err(StarError::InvalidInput(format!(
            "init_obs_data: freq_target(0) len {} < nl(0)={nl0} \
             (#169; astero/private/astero_support.f90:630-684)",
            ctrl.freq_target[0].len()
        )));
    }

    if ctrl.weights.chi2_seismo_r_010_fraction > 0.0
        || ctrl.weights.chi2_seismo_r_02_fraction > 0.0
    {
        let r010 = eval_frequency_ratios_with_trimming(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            delta_nu,
            true,
            0,
            0,
            0,
        )?;
        if ctrl.weights.chi2_seismo_r_02_fraction > 0.0 {
            ratios_r02 = Some(eval_r02_obs_with_indices(
                &ctrl.freq_target[0],
                &ctrl.freq_sigma[0],
                &ctrl.freq_target[1],
                &ctrl.freq_sigma[1],
                &ctrl.freq_target[2],
                &ctrl.freq_sigma[2],
                r010.n,
                r010.l0_first,
                r010.l1_first,
            ));
        }
        ratios_r010 = Some(r010);
    }

    if delta_nu <= 0.0
        && nl0 > 1
        && l0_n_obs.first().copied().unwrap_or(-1.0) > 0.0
    {
        if l0_n_obs.len() < nl0 || ctrl.freq_sigma[0].len() < nl0 {
            return Err(StarError::InvalidInput(format!(
                "init_obs_data: expected l0_n_obs and freq_sigma(0) len >= \
                 nl(0)={nl0} (#169; astero/private/astero_support.f90:630-633)"
            )));
        }
        let (mut sum_xy, mut sum_x, mut sum_y, mut sum_x2, mut sum_isig2) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..nl0 {
            let isig2 = 1.0 / spyres_math::pow2(ctrl.freq_sigma[0][i]);
            let x = l0_n_obs[i];
            let y = ctrl.freq_target[0][i];
            sum_xy += x * y * isig2;
            sum_x += x * isig2;
            sum_y += y * isig2;
            sum_x2 += x * x * isig2;
            sum_isig2 += isig2;
        }
        let d = sum_isig2 * sum_x2 - sum_x * sum_x;
        delta_nu = (sum_isig2 * sum_xy - sum_x * sum_y) / d;
        if delta_nu_sigma <= 0.0 {
            delta_nu_sigma = (sum_isig2 / d).sqrt();
        }
    }

    if !ctrl
        .correction_scheme
        .trim()
        .eq_ignore_ascii_case("kjeldsen")
    {
        return Ok(InitObsDataOutput {
            ratios_r010,
            ratios_r02,
            avg_nu_obs: 0.0,
            avg_radial_n: 0.0,
            delta_nu,
            delta_nu_sigma,
            l0_n_obs,
        });
    }

    if l0_n_obs.first().copied().unwrap_or(-1.0) <= 0.0 {
        if delta_nu <= 0.0 {
            println!(" must supply value for delta_nu");
            return Err(StarError::InvalidInput(String::from(
                "init_obs_data: must supply value for delta_nu \
                 (astero/private/astero_support.f90:649-652)",
            )));
        }
        let est = estimate_l0_n_obs_with_numax(
            &ctrl.freq_target[0][..nl0],
            delta_nu,
            ctrl.nu_max,
            ctrl.solar_delta_nu,
            ctrl.solar_nu_max,
        );
        if est.len() < nl0 {
            return Err(StarError::InvalidInput(format!(
                "init_obs_data: estimated {} radial orders for nl(0)={nl0} \
                 (#169; astero/private/astero_support.f90:660-663)",
                est.len()
            )));
        }
        l0_n_obs = est;
    }

    if l0_n_obs.len() < nl0 {
        return Err(StarError::InvalidInput(format!(
            "init_obs_data: l0_n_obs len {} < nl(0)={nl0} \
             (#169; astero/private/astero_support.f90:680-684)",
            l0_n_obs.len()
        )));
    }
    let (mut cnt, mut sum_1, mut sum_2) = (0usize, 0.0_f64, 0.0_f64);
    for i in 0..nl0 {
        if ctrl.freq_target[0][i] < 0.0 {
            continue;
        }
        cnt += 1;
        sum_1 += ctrl.freq_target[0][i];
        sum_2 += l0_n_obs[i];
    }
    let avg_nu_obs = sum_1 / (cnt as f64);
    let avg_radial_n = sum_2 / (cnt as f64);

    Ok(InitObsDataOutput {
        ratios_r010,
        ratios_r02,
        avg_nu_obs,
        avg_radial_n,
        delta_nu,
        delta_nu_sigma,
        l0_n_obs,
    })
}

/// Public wrapper matching `astero_get_kjeldsen_radial_freq_corr`
/// (`astero/public/astero_lib.f90:129-142`).
#[allow(clippy::too_many_arguments)]
pub fn astero_get_kjeldsen_radial_freq_corr(
    a_div_r: f64,
    b: f64,
    nu_max: f64,
    correction_factor: f64,
    check_obs: bool,
    l0_obs: &[f64],
    l0_freq: &[f64],
    l0_freq_corr: &mut [f64],
    _l0_inertia: &[f64],
) {
    get_kjeldsen_radial_freq_corr(
        a_div_r,
        b,
        nu_max,
        correction_factor,
        check_obs,
        l0_obs,
        l0_freq,
        l0_freq_corr,
    );
}

/// Estimates radial orders `l0_n_obs` using upstream MESA `init_obs_data`
/// (`astero_support.f90:655-664`), falling back to `floor(nu_0 / delta_nu)` when
/// `nu_max <= 0`.
#[must_use]
pub fn estimate_l0_n_obs_with_numax(
    l0_obs_freqs: &[f64],
    delta_nu: f64,
    nu_max: f64,
    delta_nu_sun: f64,
    nu_max_sun: f64,
) -> Vec<f64> {
    if l0_obs_freqs.is_empty() || delta_nu <= 0.0 {
        return Vec::new();
    }
    if nu_max > 0.0 && delta_nu_sun > 0.0 && nu_max_sun > 0.0 {
        let range = l0_obs_freqs[l0_obs_freqs.len() - 1] - l0_obs_freqs[0];
        let norders =
            ((range / delta_nu + 0.5).trunc() as isize + 1).max(1) as usize;
        let nmax =
            (nu_max / delta_nu) * (delta_nu_sun / nu_max_sun) * 22.6 - 1.6;
        let n1 = (nmax - (((norders - 1) / 2) as f64)).trunc() as isize;
        return l0_obs_freqs
            .iter()
            .take(norders.min(l0_obs_freqs.len()))
            .enumerate()
            .map(|(i, &f)| {
                if i == 0 {
                    n1 as f64
                } else {
                    let offset = ((f - l0_obs_freqs[0]) / delta_nu + 0.5)
                        .trunc() as isize;
                    (n1 + offset) as f64
                }
            })
            .collect();
    }
    let n_first = (l0_obs_freqs[0] / delta_nu).trunc();
    (0..l0_obs_freqs.len())
        .map(|j| n_first + (j as f64))
        .collect()
}

/// Estimates radial orders `l0_n_obs(j)` when omitted (`init_obs_data`,
/// `astero/private/astero_support.f90:648-664`).
#[must_use]
pub fn estimate_l0_n_obs(l0_obs_freqs: &[f64], delta_nu: f64) -> Vec<f64> {
    estimate_l0_n_obs_with_numax(
        l0_obs_freqs,
        delta_nu,
        -1.0,
        DELTA_NU_SUN,
        NU_MAX_SUN,
    )
}

/// Maps internal fitted surface-correction coefficients to upstream exported
/// `(surf_coef1, surf_coef2)` (`astero/private/astero_support.f90:1280-1334`).
#[must_use]
pub fn eval_surf_coefs(
    scheme: &str,
    primary: f64,
    secondary: f64,
    model_nu_max: f64,
    nu_max_sun: f64,
) -> (f64, f64) {
    match scheme.trim().to_ascii_lowercase().as_str() {
        "kjeldsen" | "power_law" | "sonoi" => (primary, secondary),
        "cubic" => {
            let ratio = if nu_max_sun > 0.0 && model_nu_max > 0.0 {
                5000.0 * model_nu_max / nu_max_sun
            } else {
                5000.0
            };
            (primary * spyres_math::pow3(ratio), 0.0)
        }
        "combined" => {
            let ratio = if nu_max_sun > 0.0 && model_nu_max > 0.0 {
                5000.0 * model_nu_max / nu_max_sun
            } else {
                5000.0
            };
            (primary * spyres_math::pow3(ratio), secondary / ratio)
        }
        _ => (0.0, 0.0),
    }
}

/// Computes Kjeldsen surface-correction metadata `(dnu_mod, a_div_r, correction_r)`
/// matching `get_one_el_info(0)` (`astero_support.f90:182-215`) and the `-1`
/// initial sentinels in `do_astero_extras_check_model` (`extras_support.f90:78-79`).
///
/// # Errors
///
/// Returns `StarError::InvalidInput` when `norders < nl(0)` leaves
/// `l0_n_obs(norders+1..nl(0))` unset in `astero_support.f90:660-663`
/// (`#169`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_kjeldsen_params_with_solar(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
    delta_nu_sun: f64,
    nu_max_sun: f64,
) -> Result<(Option<f64>, f64, f64), StarError> {
    let n0 = l0_obs_freqs.len().min(l0_model_freqs.len());
    if n0 == 0
        || correction_factor <= 0.0
        || delta_nu_obs <= 0.0
        || nu_max <= 0.0
    {
        return Ok((None, -1.0, -1.0));
    }
    let est_orders;
    let orders_slice = if l0_orders.len() >= n0 && l0_orders[0] > 0.0 {
        &l0_orders[..n0]
    } else {
        est_orders = estimate_l0_n_obs_with_numax(
            &l0_obs_freqs[..n0],
            delta_nu_obs,
            nu_max,
            delta_nu_sun,
            nu_max_sun,
        );
        &est_orders
    };
    if orders_slice.len() < n0 {
        return Err(StarError::InvalidInput(format!(
            "kjeldsen radial order estimation yielded {} orders for nl(0)={n0} \
             (norders < nl(0) leaves l0_n_obs(norders+1..nl(0)) unset in \
             astero/private/astero_support.f90:660-663; #169)",
            orders_slice.len()
        )));
    }
    let (mut cnt, mut sum_obs, mut sum_mod, mut sum_n) =
        (0usize, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n0 {
        if l0_obs_freqs[i] < 0.0 {
            continue;
        }
        cnt += 1;
        sum_obs += l0_obs_freqs[i];
        sum_mod += l0_model_freqs[i];
        sum_n += orders_slice[i];
    }
    if cnt == 0 {
        return Ok((None, -1.0, -1.0));
    }
    let avg_obs = sum_obs / (cnt as f64);
    if avg_obs <= 0.0 || avg_obs.is_nan() {
        return Ok((None, -1.0, -1.0));
    }
    let avg_mod = sum_mod / (cnt as f64);
    let avg_n = sum_n / (cnt as f64);
    let (mut sum_1, mut sum_2, mut sum_nu_b) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n0 {
        if l0_obs_freqs[i] < 0.0 {
            continue;
        }
        let dn = orders_slice[i] - avg_n;
        sum_1 += (l0_model_freqs[i] - avg_mod) * dn;
        sum_2 += dn * dn;
        sum_nu_b += pow(l0_obs_freqs[i] / nu_max, b_power);
    }
    if sum_2 == 0.0 || sum_nu_b == 0.0 {
        return Ok((None, -1.0, -1.0));
    }
    let dnu_mod = sum_1 / sum_2;
    let denom_r = b_power * avg_mod / avg_obs - dnu_mod / delta_nu_obs;
    let r_scale = (b_power - 1.0) / denom_r;
    if r_scale <= 0.0 {
        return Ok((Some(dnu_mod), -1.0, r_scale));
    }
    let a_val =
        f_min_mesa(avg_obs - r_scale * avg_mod, 0.0) * (n0 as f64) / sum_nu_b;
    let a_div_r = a_val / r_scale;
    Ok((Some(dnu_mod), a_div_r, r_scale))
}

/// Evaluates the Kjeldsen (2008) parameters `(dnu_mod, a_div_r, correction_r)`
/// and shifted frequencies (`astero_support.f90:182-215, 727-777`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_kjeldsen_corr_with_solar(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_inertias: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    all_model_freqs: &[f64],
    all_inertias: &[f64],
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
    delta_nu_sun: f64,
    nu_max_sun: f64,
) -> Result<(Vec<f64>, Option<f64>, f64, f64), StarError> {
    eval_kjeldsen_corr_with_solar_and_all_obs(
        l0_obs_freqs,
        l0_model_freqs,
        l0_inertias,
        l0_orders,
        delta_nu_obs,
        l0_obs_freqs,
        all_model_freqs,
        all_inertias,
        nu_max,
        b_power,
        correction_factor,
        delta_nu_sun,
        nu_max_sun,
    )
}

#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn eval_kjeldsen_corr_with_solar_and_all_obs(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_inertias: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    all_obs_freqs: &[f64],
    all_model_freqs: &[f64],
    all_inertias: &[f64],
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
    delta_nu_sun: f64,
    nu_max_sun: f64,
) -> Result<(Vec<f64>, Option<f64>, f64, f64), StarError> {
    let n0 = l0_obs_freqs.len().min(l0_model_freqs.len());
    let (dnu_mod, a_div_r, r_scale) = eval_kjeldsen_params_with_solar(
        l0_obs_freqs,
        l0_model_freqs,
        l0_orders,
        delta_nu_obs,
        nu_max,
        b_power,
        correction_factor,
        delta_nu_sun,
        nu_max_sun,
    )?;
    let corr = all_model_freqs
        .iter()
        .enumerate()
        .map(|(idx, &f_mod)| {
            // `get_kjeldsen_radial_freq_corr` / `get_kjeldsen_nonradial_freq_corr`
            // (`astero_support.f90:739-747, 764-775`) test only
            // `b > 0 .and. correction_factor > 0 .and. freq > 0` (plus
            // `l_obs(i) < 0` when `check_obs`, and `nl(0) > 0` for non-radial).
            if correction_factor <= 0.0
                || b_power <= 0.0
                || f_mod <= 0.0
                || all_obs_freqs.get(idx).is_some_and(|&v| v < 0.0)
            {
                return f_mod;
            }
            let is_l0 =
                idx < n0 && (f_mod - l0_model_freqs[idx]).abs() <= 1e-12;
            if !is_l0 && n0 == 0 {
                return f_mod;
            }
            let q_nl = if is_l0 {
                1.0
            } else if idx < all_inertias.len() && !l0_model_freqs.is_empty() {
                let e0 =
                    interpolate_l0_inertia(f_mod, l0_model_freqs, l0_inertias);
                all_inertias[idx] / e0
            } else {
                1.0
            };
            f_mod
                + correction_factor
                    * (a_div_r / q_nl)
                    * pow(f_mod / nu_max, b_power)
        })
        .collect();
    Ok((corr, dnu_mod, a_div_r, r_scale))
}

/// Evaluates the Kjeldsen, Bedding & Christensen-Dalsgaard (2008) radial
/// surface-effect parameters `(a_div_r, r_scale)` and corrected frequencies
/// (`astero_support.f90:182-215, 727-777`).
#[allow(clippy::too_many_arguments)]
pub fn try_eval_kjeldsen_corr(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_inertias: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    all_model_freqs: &[f64],
    all_inertias: &[f64],
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
) -> Result<(Vec<f64>, f64, f64), StarError> {
    let (corr, _, a_div_r, r_scale) = eval_kjeldsen_corr_with_solar(
        l0_obs_freqs,
        l0_model_freqs,
        l0_inertias,
        l0_orders,
        delta_nu_obs,
        all_model_freqs,
        all_inertias,
        nu_max,
        b_power,
        correction_factor,
        DELTA_NU_SUN,
        NU_MAX_SUN,
    )?;
    Ok((corr, a_div_r, r_scale))
}

/// Evaluates the Kjeldsen, Bedding & Christensen-Dalsgaard (2008) radial
/// surface-effect parameters `(a_div_r, r_scale)` and corrected frequencies
/// (`astero_support.f90:182-215, 727-777`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_kjeldsen_corr(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_inertias: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    all_model_freqs: &[f64],
    all_inertias: &[f64],
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    try_eval_kjeldsen_corr(
        l0_obs_freqs,
        l0_model_freqs,
        l0_inertias,
        l0_orders,
        delta_nu_obs,
        all_model_freqs,
        all_inertias,
        nu_max,
        b_power,
        correction_factor,
    )
    .expect("eval_kjeldsen_corr: valid radial order inputs")
}

pub(crate) fn eval_cubic_corr_fit_apply(
    fit_obs: &[f64],
    fit_sig: &[f64],
    fit_mod: &[f64],
    fit_in: &[f64],
    apply_mod: &[f64],
    apply_in: &[f64],
    correction_factor: f64,
) -> (Vec<f64>, f64) {
    let n_fit = fit_obs
        .len()
        .min(fit_sig.len())
        .min(fit_mod.len())
        .min(fit_in.len());
    let (mut xtx, mut xty) = (0.0_f64, 0.0_f64);
    for i in 0..n_fit {
        let f_m = fit_mod[i];
        let x_i = pow3(f_m) / fit_in[i] / fit_sig[i];
        let y_i = (fit_obs[i] - f_m) / fit_sig[i];
        xtx += x_i * x_i;
        xty += x_i * y_i;
    }
    let a3 = xty / xtx;
    let n_apply = apply_mod.len().min(apply_in.len());
    let corr = (0..n_apply)
        .map(|i| {
            let f_m = apply_mod[i];
            f_m + correction_factor * a3 * pow3(f_m) / apply_in[i]
        })
        .collect();
    (corr, a3)
}

/// Evaluates the Ball & Gizon (2014) 1-term cubic surface correction
/// (`get_cubic_all_freq_corr`, `astero/private/astero_support.f90:865-926`).
#[must_use]
pub fn eval_cubic_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    correction_factor: f64,
) -> (Vec<f64>, f64) {
    eval_cubic_corr_fit_apply(
        obs_freqs,
        obs_sigmas,
        model_freqs,
        model_inertias,
        model_freqs,
        model_inertias,
        correction_factor,
    )
}

pub(crate) fn eval_combined_corr_fit_apply(
    fit_obs: &[f64],
    fit_sig: &[f64],
    fit_mod: &[f64],
    fit_in: &[f64],
    apply_mod: &[f64],
    apply_in: &[f64],
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    let n_fit = fit_obs
        .len()
        .min(fit_sig.len())
        .min(fit_mod.len())
        .min(fit_in.len());
    let (mut xtx_11, mut xtx_12, mut xtx_22) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut xty_1, mut xty_2) = (0.0_f64, 0.0_f64);
    for i in 0..n_fit {
        let f_m = fit_mod[i];
        let ine = fit_in[i];
        let sig = fit_sig[i];
        let x1 = powm1(f_m) / ine / sig;
        let x2 = pow3(f_m) / ine / sig;
        let y = (fit_obs[i] - f_m) / sig;
        xtx_11 += x1 * x1;
        xtx_12 += x1 * x2;
        xtx_22 += x2 * x2;
        xty_1 += x1 * y;
        xty_2 += x2 * y;
    }
    let xtx_21 = xtx_12;
    let det_xtx = xtx_11 * xtx_22 - xtx_12 * xtx_21;
    let xtxi_11 = xtx_22 / det_xtx;
    let xtxi_22 = xtx_11 / det_xtx;
    let xtxi_12 = -xtx_12 / det_xtx;
    let xtxi_21 = -xtx_21 / det_xtx;
    let a1 = xtxi_11 * xty_1 + xtxi_12 * xty_2;
    let a3 = xtxi_21 * xty_1 + xtxi_22 * xty_2;
    let n_apply = apply_mod.len().min(apply_in.len());
    let corr = (0..n_apply)
        .map(|i| {
            let f_m = apply_mod[i];
            f_m + correction_factor * (a1 * powm1(f_m) + a3 * pow3(f_m))
                / apply_in[i]
        })
        .collect();
    (corr, a3, a1)
}

/// Evaluates the Ball & Gizon (2014) 2-term inverse + cubic surface correction (`astero_support.f90:929-1007`).
/// Fits the two-term combined Ball & Gizon (2014) surface correction
/// ($a_{-1} \nu^{-1} + a_3 \nu^3$) matching `get_combined_all_freq_corr` in
/// `astero/private/astero_support.f90:929-986`.
#[must_use]
pub fn eval_combined_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    eval_combined_corr_fit_apply(
        obs_freqs,
        obs_sigmas,
        model_freqs,
        model_inertias,
        model_freqs,
        model_inertias,
        correction_factor,
    )
}

#[allow(clippy::too_many_arguments)]
fn fit_and_apply_two_param_surface_corr<F>(
    fit_obs: &[f64],
    fit_sig: &[f64],
    fit_mod: &[f64],
    fit_in: &[f64],
    apply_mod: &[f64],
    apply_in: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
    a_init: f64,
    b_init: f64,
    zero_a_when_b_neg: bool,
    eval_term: F,
) -> (Vec<f64>, f64, f64)
where
    F: Fn(DualOrder1<2>, DualOrder1<2>, f64, f64) -> DualOrder1<2>,
{
    let n = fit_obs
        .len()
        .min(fit_sig.len())
        .min(fit_mod.len())
        .min(fit_in.len());
    let (mut a, mut b) = (a_init, b_init);
    let q_arr: Vec<f64> = (0..n)
        .map(|i| {
            let e0 = interpolate_l0_inertia(fit_mod[i], l0_freqs, l0_inertias);
            fit_in[i] / e0
        })
        .collect();

    for _iter in 0..1000 {
        let a_ad = DualOrder1::<2>::independent(a, 0);
        let b_ad = DualOrder1::<2>::independent(b, 1);
        let (mut s11, mut s12, mut s22, mut r1, mut r2) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let f_ad = eval_term(a_ad, b_ad, fit_mod[i], nu_max);
            let sig = fit_sig[i];
            let (x1, x2) = (-f_ad.d1[0] / sig, -f_ad.d1[1] / sig);
            let y = ((fit_obs[i] - fit_mod[i]) * q_arr[i] - f_ad.val) / sig;
            s11 += x1 * x1;
            s12 += x1 * x2;
            s22 += x2 * x2;
            r1 += x1 * y;
            r2 += x2 * y;
        }
        let det = spyres_math::f_sub_mesa(
            spyres_math::f_mul_mesa(s11, s22),
            spyres_math::f_mul_mesa(s12, s12),
        );
        let xtxi_11 = spyres_math::f_div_mesa(s22, det);
        let xtxi_22 = spyres_math::f_div_mesa(s11, det);
        let xtxi_12 = spyres_math::f_div_mesa(-s12, det);
        let xtxi_21 = spyres_math::f_div_mesa(-s12, det);
        let da = spyres_math::f_add_mesa(
            spyres_math::f_mul_mesa(xtxi_11, r1),
            spyres_math::f_mul_mesa(xtxi_12, r2),
        );
        let db = spyres_math::f_add_mesa(
            spyres_math::f_mul_mesa(xtxi_21, r1),
            spyres_math::f_mul_mesa(xtxi_22, r2),
        );
        if da.is_nan() || db.is_nan() {
            break;
        }
        a -= da;
        b -= db;
        if da.abs() < 1.0e-8 && db.abs() < 1.0e-6 {
            break;
        }
    }
    if zero_a_when_b_neg && b < 0.0 {
        a = 0.0;
    }
    let corr = apply_two_param_surface_corr(
        apply_mod,
        apply_in,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        a,
        b,
        eval_term,
    );
    (corr, a, b)
}

#[allow(clippy::too_many_arguments)]
fn fit_two_param_surface_corr<F>(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
    a_init: f64,
    b_init: f64,
    zero_a_when_b_neg: bool,
    eval_term: F,
) -> (Vec<f64>, f64, f64)
where
    F: Fn(DualOrder1<2>, DualOrder1<2>, f64, f64) -> DualOrder1<2>,
{
    fit_and_apply_two_param_surface_corr(
        obs_freqs,
        obs_sigmas,
        model_freqs,
        model_inertias,
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        a_init,
        b_init,
        zero_a_when_b_neg,
        eval_term,
    )
}

/// Dual-number power-law surface correction term
/// `power_law = a * (freq / freq_ref)**b`
/// (`astero/private/astero_support.f90:1010-1021`).
#[must_use]
#[inline]
pub fn power_law_dual(
    a_ad: DualOrder1<2>,
    b_ad: DualOrder1<2>,
    freq: f64,
    numax: f64,
) -> DualOrder1<2> {
    a_ad * b_ad.rpow(freq / numax)
}

/// Evaluates `power_law(freq, freq_ref, a, b)` returning `(val, d/da, d/db)`
/// (`astero/private/astero_support.f90:1010-1021`).
#[must_use]
#[inline]
pub fn power_law(freq: f64, freq_ref: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let out = power_law_dual(
        DualOrder1::<2>::independent(a, 0),
        DualOrder1::<2>::independent(b, 1),
        freq,
        freq_ref,
    );
    (out.val, out.d1[0], out.d1[1])
}

/// Dual-number Sonoi surface correction term
/// `sonoi = a * freq_ref * (1 - 1 / (1 + (freq / freq_ref)**b))`
/// (`astero/private/astero_support.f90:1140-1151`).
#[must_use]
#[inline]
pub fn sonoi_dual(
    a_ad: DualOrder1<2>,
    b_ad: DualOrder1<2>,
    freq: f64,
    numax: f64,
) -> DualOrder1<2> {
    let one = DualOrder1::<2>::constant(1.0);
    a_ad * numax * (one - one / (one + b_ad.rpow(freq / numax)))
}

/// Evaluates `sonoi(freq, freq_ref, a, b)` returning `(val, d/da, d/db)`
/// (`astero/private/astero_support.f90:1140-1151`).
#[must_use]
#[inline]
pub fn sonoi(freq: f64, freq_ref: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let out = sonoi_dual(
        DualOrder1::<2>::independent(a, 0),
        DualOrder1::<2>::independent(b, 1),
        freq,
        freq_ref,
    );
    (out.val, out.d1[0], out.d1[1])
}

#[allow(clippy::too_many_arguments)]
fn apply_two_param_surface_corr<F>(
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
    a: f64,
    b: f64,
    eval_term: F,
) -> Vec<f64>
where
    F: Fn(DualOrder1<2>, DualOrder1<2>, f64, f64) -> DualOrder1<2>,
{
    let n = model_freqs.len().min(model_inertias.len());
    let a_c = DualOrder1::<2>::constant(a);
    let b_c = DualOrder1::<2>::constant(b);
    let mut corr = Vec::with_capacity(n);
    for i in 0..n {
        let e0 = interpolate_l0_inertia(model_freqs[i], l0_freqs, l0_inertias);
        let q = model_inertias[i] / e0;
        let df = eval_term(a_c, b_c, model_freqs[i], nu_max).val / q;
        corr.push(model_freqs[i] + correction_factor * df);
    }
    corr
}

/// Fits and applies the Ball & Gizon (2017) free power-law surface correction.
///
/// # Errors
///
/// Returns `StarError::InvalidInput` when `apply_mod` or `apply_in` exceeds
/// the fitted slice length, which reads uninitialized `Q(1:3,:)` in
/// `astero/private/astero_support.f90:1038,1049-1061,1106-1111` (`#1414`, `#169`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_power_law_corr_fit_apply(
    fit_obs: &[f64],
    fit_sig: &[f64],
    fit_mod: &[f64],
    fit_in: &[f64],
    apply_mod: &[f64],
    apply_in: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> Result<(Vec<f64>, f64, f64), StarError> {
    if apply_mod.len() > fit_mod.len() || apply_in.len() > fit_in.len() {
        return Err(StarError::InvalidInput(String::from(
            "radial-only power_law surface correction leaves Q(1:3,:) \
             uninitialized for non-radial modes in \
             astero/private/astero_support.f90:1038,1049-1061,1106-1111 \
             (#1414, #169)",
        )));
    }
    Ok(fit_and_apply_two_param_surface_corr(
        fit_obs,
        fit_sig,
        fit_mod,
        fit_in,
        apply_mod,
        apply_in,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        -5.25,
        5.37,
        false,
        power_law_dual,
    ))
}

/// Fits and applies the Sonoi et al. (2015) modified Lorentzian surface
/// correction.
///
/// # Errors
///
/// Returns `StarError::InvalidInput` when `apply_mod` or `apply_in` exceeds
/// the fitted slice length, which reads uninitialized `Q(1:3,:)` in
/// `astero/private/astero_support.f90:1168,1178-1190,1237-1242` (`#1414`, `#169`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_sonoi_corr_fit_apply(
    fit_obs: &[f64],
    fit_sig: &[f64],
    fit_mod: &[f64],
    fit_in: &[f64],
    apply_mod: &[f64],
    apply_in: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> Result<(Vec<f64>, f64, f64), StarError> {
    if apply_mod.len() > fit_mod.len() || apply_in.len() > fit_in.len() {
        return Err(StarError::InvalidInput(String::from(
            "radial-only sonoi surface correction leaves Q(1:3,:) \
             uninitialized for non-radial modes in \
             astero/private/astero_support.f90:1168,1178-1190,1237-1242 \
             (#1414, #169)",
        )));
    }
    Ok(fit_and_apply_two_param_surface_corr(
        fit_obs,
        fit_sig,
        fit_mod,
        fit_in,
        apply_mod,
        apply_in,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        -3.59e-3,
        11.26,
        true,
        sonoi_dual,
    ))
}

/// Evaluates the Ball & Gizon (2017) free power-law surface correction (`astero_support.f90:1010-1138`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_power_law_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    fit_two_param_surface_corr(
        obs_freqs,
        obs_sigmas,
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        -5.25,
        5.37,
        false,
        power_law_dual,
    )
}

/// Evaluates the radial-only ($l=0$) Ball & Gizon (2017) power-law surface
/// correction (`get_power_law_freq_corr`,
/// `astero/private/astero_support.f90:1010-1137`).
///
/// # Errors
///
/// Returns `StarError::InvalidInput` if `model_freqs` or `model_inertias`
/// contains non-radial modes (longer than or bit-unequal to `l0_freqs` /
/// `l0_inertias`), which reads uninitialized `Q(1:3,:)` in
/// `astero/private/astero_support.f90:1038,1049-1061,1106-1111` (`#1414`, `#169`).
#[allow(clippy::too_many_arguments)]
pub fn eval_power_law_corr_radial_only(
    l0_obs_freqs: &[f64],
    l0_obs_sigmas: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> Result<(Vec<f64>, f64, f64), StarError> {
    let freqs_match = model_freqs.len() <= l0_freqs.len()
        && model_freqs
            .iter()
            .zip(l0_freqs)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let inertias_match = model_inertias.len() <= l0_inertias.len()
        && model_inertias
            .iter()
            .zip(l0_inertias)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    if !freqs_match || !inertias_match {
        return Err(StarError::InvalidInput(String::from(
            "radial-only power_law surface correction leaves Q(1:3,:) \
             uninitialized for non-radial modes in \
             astero/private/astero_support.f90:1038,1049-1061,1106-1111 \
             (#1414, #169)",
        )));
    }
    let (_, a, b) = eval_power_law_corr(
        l0_obs_freqs,
        l0_obs_sigmas,
        l0_freqs,
        l0_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
    );
    let corr = apply_two_param_surface_corr(
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        a,
        b,
        power_law_dual,
    );
    Ok((corr, a, b))
}

/// Evaluates the Sonoi et al. (2015) modified Lorentzian surface correction (`astero_support.f90:1140-1269`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_sonoi_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    fit_two_param_surface_corr(
        obs_freqs,
        obs_sigmas,
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        -3.59e-3,
        11.26,
        true,
        sonoi_dual,
    )
}

/// Evaluates the radial-only ($l=0$) Sonoi et al. (2015) modified Lorentzian
/// surface correction (`get_sonoi_freq_corr`,
/// `astero/private/astero_support.f90:1140-1268, 1310-1319`).
///
/// # Errors
///
/// Returns `StarError::InvalidInput` if `model_freqs` or `model_inertias`
/// contains non-radial modes (longer than or bit-unequal to `l0_freqs` /
/// `l0_inertias`), which reads uninitialized `Q(1:3,:)` in
/// `astero/private/astero_support.f90:1168,1178-1190,1237-1242` (`#1414`, `#169`).
#[allow(clippy::too_many_arguments)]
pub fn eval_sonoi_corr_radial_only(
    l0_obs_freqs: &[f64],
    l0_obs_sigmas: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> Result<(Vec<f64>, f64, f64), StarError> {
    let freqs_match = model_freqs.len() <= l0_freqs.len()
        && model_freqs
            .iter()
            .zip(l0_freqs)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let inertias_match = model_inertias.len() <= l0_inertias.len()
        && model_inertias
            .iter()
            .zip(l0_inertias)
            .all(|(a, b)| a.to_bits() == b.to_bits());
    if !freqs_match || !inertias_match {
        return Err(StarError::InvalidInput(String::from(
            "radial-only sonoi surface correction leaves Q(1:3,:) \
             uninitialized for non-radial modes in \
             astero/private/astero_support.f90:1168,1178-1190,1237-1242 \
             (#1414, #169)",
        )));
    }
    let (_, a, b) = eval_sonoi_corr(
        l0_obs_freqs,
        l0_obs_sigmas,
        l0_freqs,
        l0_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
    );
    let corr = apply_two_param_surface_corr(
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        a,
        b,
        sonoi_dual,
    );
    Ok((corr, a, b))
}
