// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the physics-hook and dipole magnetic-braking
//! `StarExtras` handlers from `tests/case_extras/star_winds_hooks.py` (`#1834`):
//! - `star/other_physics_hooks`
//! - `star/magnetic_braking`

use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::{LN10, L_SUN, M_SUN, R_SUN, SECYER, STANDARD_CGRAV};
use spyres_math::{cospi, exp, exp10, log10, pow, safe_log};
use spyres_rates::{
    OtherRateGet, OtherScreening, RatesError, ScreenEval, ScreenInfo, TFactors,
};
use spyres_star::inlist::runner::install_star_aux_hooks;
use spyres_star::io::report::{
    cached_photosphere_info, resolve_iso_slot, star_surface_omega_crit,
};
use spyres_star::micro::other_hooks::{
    OtherKapGetArgs, OtherKapGetHook, OtherKapGetResult,
};
use spyres_star::{
    eval_conv_bdy_hp, eval_over_bdy_params, ExtrasDirective, OtherKapGetHandle,
    OtherMeshDeltaCoeffFactorHandle, OtherMeshDeltaCoeffFactorHook,
    OtherOvershootingSchemeHandle, OtherOvershootingSchemeHook,
    OtherRateGetHandle, OtherScreeningHandle, StarError, StarExtras, StarModel,
    NUM_OVERSHOOT_PARAM_SETS,
};

/// Parses a Fortran real token (`1d0`, `1.35d-12`, `-0.5`) into `f64`.
fn parse_fortran_float(raw: &str) -> Result<f64, StarError> {
    let cleaned = raw.trim().trim_end_matches(',').trim();
    let normalized = cleaned.replace(['D', 'd'], "E");
    normalized.parse::<f64>().map_err(|err| {
        StarError::InvalidInput(format!(
            "invalid Fortran real literal {raw:?}: {err}"
        ))
    })
}

/// Parses key, optional 1-based index, and value entries inside
/// `&<block_name>`.
fn read_namelist_entries(
    nml_path: &Path,
    block_name: &str,
) -> Result<Vec<(String, Option<usize>, String)>, StarError> {
    let text = fs::read_to_string(nml_path).map_err(|err| {
        StarError::InvalidInput(format!(
            "other_physics_hooks: failed reading '{}': {err}",
            nml_path.display()
        ))
    })?;
    let target_hdr = format!("&{}", block_name.to_ascii_lowercase());
    let mut in_block = false;
    let mut found_block = false;
    let mut entries = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.split('!').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let low = line.to_ascii_lowercase();
        if low.starts_with(&target_hdr) {
            let next_ch = low.as_bytes().get(target_hdr.len()).copied();
            if next_ch.is_none_or(|b| !b.is_ascii_alphanumeric()) {
                in_block = true;
                found_block = true;
                continue;
            }
        }
        if in_block && low.starts_with('/') {
            break;
        }
        if !in_block {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            return Err(StarError::InvalidInput(format!(
                "Malformed &{block_name} line: {line:?}"
            )));
        };
        let lhs = lhs.trim();
        let (key_raw, idx) = if let Some((k, rest)) = lhs.split_once('(') {
            let Some(idx_str) = rest.strip_suffix(')') else {
                return Err(StarError::InvalidInput(format!(
                    "Malformed &{block_name} line: {line:?}"
                )));
            };
            let parsed = idx_str.trim().parse::<usize>().map_err(|_| {
                StarError::InvalidInput(format!(
                    "Malformed &{block_name} line: {line:?}"
                ))
            })?;
            (k.trim(), Some(parsed))
        } else {
            (lhs, None)
        };
        if key_raw.is_empty()
            || !key_raw.bytes().enumerate().all(|(i, b)| {
                if i == 0 {
                    b.is_ascii_alphabetic() || b == b'_'
                } else {
                    b.is_ascii_alphanumeric() || b == b'_'
                }
            })
        {
            return Err(StarError::InvalidInput(format!(
                "Malformed &{block_name} line: {line:?}"
            )));
        }
        let val_str = rhs.trim().trim_end_matches(',').trim().to_owned();
        entries.push((key_raw.to_ascii_lowercase(), idx, val_str));
    }
    if !found_block {
        return Err(StarError::InvalidInput(format!(
            "Missing &{block_name} namelist in {}",
            nml_path.display()
        )));
    }
    Ok(entries)
}

fn cf(u: f64, alpha: f64, beta: f64) -> f64 {
    let xl = (((beta + 1.0) * u - 1.0) * u) / beta;
    if xl.abs() <= 1.0e-3 {
        return 1.0;
    }
    ((1.0 - pow(1.0 - xl, 1.0 + alpha)) / xl) / (1.0 + alpha)
}

fn phicr(vsquar: f64) -> f64 {
    let vsq = vsquar.sqrt();
    let xl = 0.3 * (0.36 + log10(vsq));
    3.0 * pow(vsq, xl)
}

fn betcr(alpha: f64, delta: f64) -> f64 {
    if alpha <= 0.7 {
        if delta < 0.03 {
            2.0
        } else if delta < 0.055 {
            1.0
        } else if delta < 0.085 {
            0.7
        } else if delta < 0.095 {
            0.5
        } else {
            0.25
        }
    } else if delta >= 0.03 {
        if delta >= 0.095 {
            0.7
        } else if delta <= 0.055 {
            2.0
        } else {
            1.0
        }
    } else {
        2.0
    }
}

fn qq(beta: f64, delta: f64) -> f64 {
    let b = beta.clamp(0.2, 2.5);
    let a = if b >= 1.0 {
        15.0 * (b - 1.0) + 7.5
    } else if b >= 0.7 {
        11.66667 * (b - 0.7) + 4.0
    } else if b >= 0.5 {
        7.5 * (b - 0.5) + 2.5
    } else {
        5.28 * (b - 0.25) + 1.18
    };
    pow(a, delta - 1.0)
}

fn uc(alpha: f64, delta: f64, vsquar: f64) -> f64 {
    let xphi = phicr(vsquar);
    let sigma = (alpha * alpha * (1.0 - alpha) / vsquar) / (xphi * xphi);
    let bbb = betcr(alpha, delta);
    let q = qq(bbb, delta);
    let xc_base = -2.0 * q / (sigma * 3.0);
    let hilf = (1.46 / sigma) * (alpha + 1.0) * pow(alpha, 0.6);
    let mut xc = pow(hilf, 1.0 / 3.0) + xc_base;
    if xc < 1.03 {
        xc = 1.03;
    }
    1.0 / xc
}

fn vaucr(vsound: f64, vesc: f64, alpha: f64) -> f64 {
    let vsq = (vsound * vsound) / (vesc * vesc);
    let phi = phicr(vsq);
    let hilf = (phi / (1.0 - alpha)).sqrt();
    let h = 1.0 - pow(1.0 - alpha, 2.0 / alpha);
    vsound * (hilf / h)
}

#[allow(clippy::similar_names)]
fn xintap(alpha: f64, beta: f64, delta: f64, ucrit: f64) -> f64 {
    let q = qq(beta, delta);
    let hilfex = 1.0 / (1.0 - alpha);
    let alaaf = pow(1.0 / (1.0 + alpha), hilfex);
    let a0 = (1.0 + beta - alaaf) / beta;
    let a1 = a0 - alaaf;
    let b1 = alpha * hilfex / (2.0 * beta);
    let b2 = b1 * (beta + 1.0);
    let bet1 = 1.0 / (1.0 + beta);
    let bet2 = bet1 * bet1;
    let bet3 = bet2 * bet1;
    let bet4 = bet3 * bet1;
    let bet5 = bet4 * bet1;
    let uc1 = ucrit;
    let uc2 = uc1 * uc1;
    let uc3 = uc2 * uc1;
    let uc4 = uc3 * uc1;
    let mut x = a0 * (uc1 - bet1 + hilfex * q * (uc3 - bet3) / 3.0);
    x -= a1 * ((uc2 - bet2) / 2.0 + hilfex * q * (uc4 - bet4) / 4.0);
    x += bet1;
    x += b1 * (bet2 / 2.0 + hilfex * q * bet4 / 4.0);
    x -= b2 * (bet3 / 3.0 + hilfex * q * bet5 / 5.0);
    x += hilfex * q * bet3 / 3.0;
    let g = (1.0 / (a0 - a1 * uc1)) * pow(1.0 / (q * uc2 + 1.0), hilfex);
    let z = (2.0 / alpha) * (1.0 - 1.0 / g);
    g * (1.0 + z.sqrt()) * x
}

fn sigmae(yps: f64, xihe: f64) -> f64 {
    ((1.0 + xihe * yps) / (1.0 + 4.0 * yps)) * 0.3978
}

fn gammma(stlum: f64, stmass: f64, sig: f64) -> f64 {
    7.655e-5 * sig * stlum / stmass
}

fn xmdcak(
    xk: f64,
    alpha: f64,
    stlum: f64,
    stmass: f64,
    sig: f64,
    ga: f64,
    teff: f64,
) -> f64 {
    let hilfex = 1.0 / alpha;
    let mut hilf = pow(1.2762e23 * xk * stlum * 1.0e-10, hilfex);
    let hiover = pow(1.0e10, hilfex);
    hilf *= alpha / (1.2848e4 * teff.sqrt());
    let hi = pow(
        sig * (1.0 - alpha) / (1.6671e27 * stmass * (1.0 - ga)),
        hilfex * (1.0 - alpha),
    );
    hilf * hi * hiover
}

#[allow(clippy::too_many_arguments)]
fn xmdfc(
    alpha: f64,
    beta: f64,
    delta: f64,
    xint: f64,
    ucrit: f64,
    rst: f64,
    vesc: f64,
    yps: f64,
    xmdcak_val: f64,
) -> f64 {
    let d_val = (3.92859e1 * (1.0 + 2.0 * yps) / (1.0 + 4.0 * yps))
        / (rst * rst)
        / vesc
        * 1.0e-11
        * ((1.0 - alpha) / alpha).sqrt();
    let hiexa = 1.0 / (alpha - delta);
    let a_val = pow(d_val / xint.sqrt(), hiexa * delta);
    let b_val = pow(
        cf(ucrit, alpha, beta) * (1.0 + qq(beta, delta) * ucrit * ucrit),
        hiexa,
    );
    let c_val = pow(xmdcak_val, hiexa * alpha) * 1.58661e-26;
    a_val * b_val * c_val
}

/// Evaluates the Kudritzki radiation-driven wind
/// (`other_physics_hooks/src/other_winds/other_winds.inc:220-556`), returning
/// `(mdot_msun_yr, vinf_km_s)`.
#[must_use]
pub fn eval_kuma_wind(
    xlogl: f64,
    xlteff: f64,
    stmass: f64,
    xsurf: f64,
) -> (f64, f64) {
    let teff = exp10(xlteff);
    let stlum = exp10(xlogl);
    let t_ratio = teff / 5780.0;
    let ttt = t_ratio * t_ratio * t_ratio * t_ratio;
    let rst = (stlum / ttt).sqrt();
    let yps = (0.98 - xsurf) / (4.0 * xsurf);
    let sig = sigmae(yps, 2.0);
    let ga = gammma(stlum, stmass, sig);
    let vesckm = 617.0 * (stmass * (1.0 - ga) / rst).sqrt();
    let vesc = vesckm * 1.0e5;
    let vsound =
        9.085e3 * (((2.0 + 3.0 * yps) / (1.0 + 4.0 * yps)) * teff).sqrt();
    let v_ratio = vsound / vesc;
    let vsquar = v_ratio * v_ratio;

    let (xk, alpha, beta, delta) = (0.085, 0.657, 1.0, 0.095);
    let ucrit = uc(alpha, delta, vsquar);
    let mut xx = xintap(alpha, beta, delta, ucrit);
    let vc = vaucr(vsound, vesc, alpha);
    xx += (1.0 - alpha) * vc * vc / (alpha * vesc * vesc);
    let vinfkm = vesckm * xx.sqrt() * (alpha / (1.0 - alpha)).sqrt();
    let xmdca = xmdcak(xk, alpha, stlum, stmass, sig, ga, teff);
    let xmdfic = xmdfc(alpha, beta, delta, xx, ucrit, rst, vesc, yps, xmdca);
    (xmdfic, vinfkm)
}

/// Evaluates the Grafener & Hamann (2008) WR wind in $M_\odot\,\mathrm{yr^{-1}}$
/// (`other_physics_hooks/src/other_winds/other_winds.inc:70-95`).
#[must_use]
pub fn eval_grafener_wind(
    l_cgs: f64,
    m_cgs: f64,
    t_surf: f64,
    x_surf: f64,
    z_surf: f64,
    scaling_factor: f64,
) -> f64 {
    let gamma_edd =
        exp10(-4.813) * (1.0 + x_surf) * (l_cgs / L_SUN) * (M_SUN / m_cgs);
    let lg_z = log10(z_surf / 0.019);
    let beta = 1.727 + 0.250 * lg_z;
    let gammazero = 0.326 - 0.301 * lg_z - 0.045 * lg_z * lg_z;
    if gammazero > gamma_edd {
        return 0.0;
    }
    let log_mdot = 10.046 - 3.5 * log10(t_surf)
        + beta * log10(gamma_edd - gammazero)
        + 0.42 * log10(l_cgs / L_SUN)
        - 0.45 * x_surf;
    exp10(log_mdot) * scaling_factor
}

/// Evaluates the Hamann et al. (1982, 1995) WR wind in
/// $M_\odot\,\mathrm{yr^{-1}}$ (`other_winds.inc:192-217`).
#[must_use]
pub fn wr_hamann(xsl: f64, xhs: f64, znow: f64) -> f64 {
    let xlogl = log10(xsl / L_SUN);
    let logz = log10(znow.max(1.0e-20) / 0.02);
    let xlogmd = if xlogl > 4.5 {
        1.5 * xlogl - 2.85 * xhs - 11.95 + 0.86 * logz
    } else {
        6.8 * xlogl - 2.85 * xhs - 35.8 + 0.86 * logz
    };
    exp10(xlogmd)
}

#[allow(clippy::too_many_arguments)]
fn stern51_h_rich(
    l_cgs: f64,
    m_cgs: f64,
    r_cgs: f64,
    teff: f64,
    x_surf: f64,
    xhs: f64,
    xhc: f64,
    zbase: f64,
    z_fe: f64,
    z_cno: f64,
) -> f64 {
    let znow_scaled = (0.02
        * (0.5 * (z_fe / 1.32e-3) + 0.5 * (z_cno / 0.01868)))
        .clamp(0.0, 1.0);
    let mut dms = if xhc < 1.0e-6 {
        let logmd = 1.24 * log10(l_cgs / L_SUN)
            + 0.16 * log10(m_cgs / M_SUN)
            + 0.81 * log10(r_cgs / R_SUN)
            - 14.016;
        exp10(logmd)
    } else {
        eval_kuma_wind(log10(l_cgs / L_SUN), log10(teff), m_cgs / M_SUN, xhs).0
    };
    dms *= pow(znow_scaled / 0.02, 0.69);
    if x_surf <= 0.45 {
        let znow = zbase.max(1.0e-6);
        let dms1 = dms;
        let dms2 = wr_hamann(l_cgs, xhs, znow) / 10.0;
        let xxx = (xhs - 0.375) * 12.0;
        let fff = 0.25 * (2.0 - 3.0 * xxx + xxx * xxx * xxx);
        dms = dms1.max((1.0 - fff) * dms1 + fff * dms2);
    }
    dms
}

/// Returns `s% xa(slot, 1)` (outermost cell `k = 0`) for `iso_name`, matching
/// `star/private/winds.f90:331-333` and `other_winds.inc:138`.
fn cell_iso_frac(model: &StarModel, k: usize, slot: usize) -> f64 {
    if k >= model.nz {
        return 0.0;
    }
    model.cell_xa(k).get(slot).copied().unwrap_or(0.0)
}

/// Evaluates the Stern51 composite wind in $M_\odot\,\mathrm{yr^{-1}}$
/// (`other_winds.inc:114-189`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.controls.zbase < 0.0`.
pub fn eval_stern51_wind(
    model: &StarModel,
    l_cgs: f64,
    m_cgs: f64,
    r_cgs: f64,
    teff: f64,
    x_surf: f64,
    z_surf: f64,
) -> Result<f64, StarError> {
    let zbase = model.controls.zbase;
    if zbase < 0.0 {
        return Err(StarError::InvalidInput(String::from(
            "must set Zbase to use stern51 wind",
        )));
    }
    let z_fe = zbase * 0.07;
    let z_cno = z_surf - z_fe;
    let h1_slot = resolve_iso_slot(model, "h1").ok().and_then(|(_, s)| s);
    let (xhs, xhc) = if let Some(slot) = h1_slot {
        // `other_winds.inc:137-140`: `xhs = s% xa(h1, 1)`, `xhc = s% xa(h1, nz)`.
        (
            cell_iso_frac(model, 0, slot),
            cell_iso_frac(model, model.nz.saturating_sub(1), slot),
        )
    } else {
        (x_surf, 0.0)
    };
    if x_surf > 0.3 {
        return Ok(stern51_h_rich(
            l_cgs, m_cgs, r_cgs, teff, x_surf, xhs, xhc, zbase, z_fe, z_cno,
        ));
    }
    let znow = zbase.max(1.0e-6);
    let mut dms = wr_hamann(l_cgs, xhs, znow) / 10.0;
    if z_cno >= znow {
        dms *= 1.0 + 19.0 * (z_cno - znow) / (1.0 - znow);
    }
    Ok(dms)
}

fn dominant_species(xa: &[f64], species: usize, k: usize) -> usize {
    let start = k * species;
    let mut best_j = 0_usize;
    let mut best_val = xa[start];
    for j in 1..species {
        if xa[start + j] > best_val {
            best_val = xa[start + j];
            best_j = j;
        }
    }
    best_j
}

#[allow(clippy::float_cmp)]
fn apply_xtrans_pass(
    out: &mut [f64],
    model: &StarModel,
    nz: usize,
    forward: bool,
    xtra_coef: f64,
    xtra_dist: f64,
) {
    if xtra_coef == 1.0 || nz <= 1 || model.species == 0 {
        return;
    }
    let species = model.species;
    let start_k = if forward { 0 } else { nz - 1 };
    let limit_k = if forward { nz - 1 } else { 0 };
    let direction = if forward { -1.0 } else { 1.0 };
    let mut prev_jmax = dominant_species(&model.xa, species, start_k);
    let mut k = if forward { start_k + 1 } else { start_k - 1 };
    loop {
        let jmax = dominant_species(&model.xa, species, k);
        if jmax != prev_jmax {
            prev_jmax = jmax;
            let hp = model.peos[k] / (model.rho[k] * model.grav[k]);
            let r_extra = (model.r[k] + direction * xtra_dist * hp).max(0.0);
            loop {
                let rk = model.r[k];
                if if forward { rk < r_extra } else { rk > r_extra } {
                    break;
                }
                if xtra_coef < out[k] {
                    out[k] = xtra_coef;
                }
                if k == limit_k {
                    break;
                }
                k = if forward { k + 1 } else { k - 1 };
            }
        }
        if k == limit_k {
            break;
        }
        k = if forward { k + 1 } else { k - 1 };
    }
}

fn check_integer_timestep_limit(
    limit: i64,
    hard_limit: i64,
    value: i64,
    skip_hard_limit: bool,
    dt_limit_ratio: f64,
) -> (ExtrasDirective, f64) {
    if hard_limit > 0 && value > hard_limit && !skip_hard_limit {
        return (ExtrasDirective::Retry, dt_limit_ratio);
    }
    if value <= 0 || limit <= 0 {
        return (ExtrasDirective::KeepGoing, dt_limit_ratio);
    }
    #[allow(clippy::cast_precision_loss)]
    let ratio = (value as f64) / (limit as f64) - 0.05;
    (
        ExtrasDirective::KeepGoing,
        if ratio <= 1.0 { 0.0 } else { ratio },
    )
}

fn check_change_timestep_limit(
    delta_value: f64,
    lim_in: f64,
    hard_lim_in: f64,
    time_delta_coeff: f64,
    skip_hard_limit: bool,
    dt_limit_ratio: f64,
) -> (ExtrasDirective, f64) {
    let abs_change = delta_value.abs();
    let lim = lim_in * time_delta_coeff;
    let hard_lim = hard_lim_in * time_delta_coeff;
    if hard_lim > 0.0 && abs_change > hard_lim && !skip_hard_limit {
        return (ExtrasDirective::Retry, dt_limit_ratio);
    }
    if lim <= 0.0 {
        return (ExtrasDirective::KeepGoing, dt_limit_ratio);
    }
    let ratio = abs_change / lim;
    (
        ExtrasDirective::KeepGoing,
        if ratio <= 1.0 { 0.0 } else { ratio },
    )
}

/// `my_kap_get` (`other_physics_hooks/src/run_star_extras.f90:308-352`):
/// delegates directly to `args.kap_get()`.
struct IdentityKapGetHook;

impl OtherKapGetHook for IdentityKapGetHook {
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError> {
        args.kap_get()
    }
}

/// `my_screening` (`run_star_extras.f90:355-373`): returns unscreened `1.0`.
struct NoScreeningHook;

impl OtherScreening for NoScreeningHook {
    fn other_screening(
        &self,
        _sc: &ScreenInfo,
        _z1: f64,
        _z2: f64,
        _a1: f64,
        _a2: f64,
    ) -> Result<ScreenEval, RatesError> {
        Ok(ScreenEval {
            scor: 1.0,
            dscor_dt: 0.0,
            dscor_dd: 0.0,
        })
    }
}

/// `my_rate_get` (`run_star_extras.f90:376-395`): leaves `raw_rate` unchanged.
struct IdentityRateGetHook;

impl OtherRateGet for IdentityRateGetHook {
    fn other_rate_get(
        &self,
        _ir: usize,
        _name: &str,
        _temp: f64,
        _tf: &TFactors,
        _raw_rate: &mut f64,
    ) -> Result<(), RatesError> {
        Ok(())
    }
}

/// Battino+ (2016) double-exponential overshooting hook
/// (`overshoot_dbl_exp.inc:35-207`).
#[derive(Debug, Clone, Copy)]
struct DoubleExpOvershootHook {
    overshoot_f2: [f64; NUM_OVERSHOOT_PARAM_SETS],
    overshoot_d2: [f64; NUM_OVERSHOOT_PARAM_SETS],
}

impl OtherOvershootingSchemeHook for DoubleExpOvershootHook {
    #[allow(clippy::similar_names, clippy::too_many_lines)]
    fn eval_overshooting(
        &self,
        model: &StarModel,
        i: usize,
        j: usize,
        d_out: &mut [f64],
        vc_out: &mut [f64],
    ) -> Result<Option<(usize, usize)>, StarError> {
        let nz = model.nz;
        if d_out.len() < nz || vc_out.len() < nz {
            return Err(StarError::InvalidInput(format!(
                "other_physics_hooks: overshoot output slices shorter than \
                 nz={nz}"
            )));
        }
        let Some(set) = model.controls.mix_wind.overshoot_sets.get(j) else {
            return Err(StarError::InvalidInput(format!(
                "other_physics_hooks: overshoot rule index {j} out of range"
            )));
        };
        let mut f = set.f;
        let mut f0 = set.f0;
        let mut f2 = self.overshoot_f2[j];
        let d0 = set.d0;
        let delta0 = set.delta0;
        let d2 = self.overshoot_d2[j];
        if f <= 0.0 || f0 <= 0.0 || f2 <= 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "for double exponential overshooting, must set f, f0 and \
                 f2 > 0",
            )));
        }
        if d0 <= 0.0 && delta0 <= 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "for double exponential overshooting, must set D0 or \
                 Delta0 > 0",
            )));
        }
        if d2 <= 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "for double exponential overshooting, must set D2 > 0",
            )));
        }
        let star_mass = model.aux.step_hist.report_star_mass;
        let m_on = set.mass_full_on;
        let m_off = set.mass_full_off;
        if star_mass < m_on {
            if star_mass > m_off {
                let w = (star_mass - m_off) / (m_on - m_off);
                let fac = 0.5 * (1.0 - cospi(w));
                f *= fac;
                f0 *= fac;
                f2 *= fac;
            } else {
                f = 0.0;
                f0 = 0.0;
                f2 = 0.0;
            }
        }
        let hp_cb = eval_conv_bdy_hp(model, i)?;
        let (k_ob, r_ob, d_ob, vc_ob) = eval_over_bdy_params(model, i, f0)?;
        let d_start = d0 + delta0 * d_ob;
        let dr2 = if f2 > 0.0 && d2 > 0.0 && d2 < d_start {
            f * hp_cb * safe_log(d_start / d2) / 2.0
        } else {
            f64::INFINITY
        };
        let outward = model.aux.mixing.top_conv_bdy[i];
        let k_a = if outward { k_ob } else { k_ob + 1 };
        let mut k_b = if outward { 0 } else { nz - 1 };
        let d_min = model.controls.mix_wind.overshoot_d_min;
        d_out[..nz].fill(0.0);
        vc_out[..nz].fill(0.0);
        let mut k = k_a;
        loop {
            if outward {
                if k < k_b {
                    break;
                }
            } else if k > k_b {
                break;
            }
            let r_k = model.r[k];
            let dr = if outward { r_k - r_ob } else { r_ob - r_k };
            let factor = if f > 0.0 && f2 > 0.0 {
                let exponent = if dr >= dr2 {
                    -2.0 * (dr2 / (f * hp_cb) + (dr - dr2) / (f2 * hp_cb))
                } else {
                    -2.0 * dr / (f * hp_cb)
                };
                exp(exponent)
            } else {
                0.0
            };
            d_out[k] = d_start * factor;
            vc_out[k] = if d_ob == 0.0 {
                0.0
            } else {
                (d0 / d_ob + delta0) * vc_ob * factor
            };
            if d_out[k] < d_min {
                k_b = k;
                break;
            }
            if outward {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                k += 1;
            }
        }
        Ok(Some((k_a, k_b)))
    }
}

/// Composition-transition mesh-delta multiplier hook
/// (`xtrans_mesh_factor.inc:37-106`).
#[derive(Debug, Clone, Copy)]
struct XtransMeshFactorHook {
    coef_above: f64,
    coef_below: f64,
    dist_above: f64,
    dist_below: f64,
}

impl OtherMeshDeltaCoeffFactorHook for XtransMeshFactorHook {
    fn eval_mesh_delta_coeff_factor(
        &self,
        model: &StarModel,
        mesh_delta_coeff_factor: &mut [f64],
    ) -> Result<(), StarError> {
        let model_number = model.model_number;
        if !(20..=40).contains(&model_number) {
            return Ok(());
        }
        let nz = model.nz;
        if mesh_delta_coeff_factor.len() < nz {
            return Err(StarError::InvalidInput(format!(
                "other_physics_hooks: mesh_delta_coeff_factor len {} < nz={nz}",
                mesh_delta_coeff_factor.len()
            )));
        }
        mesh_delta_coeff_factor[..nz].fill(0.75);
        if self.coef_above >= 1.0 && self.coef_below >= 1.0 {
            return Ok(());
        }
        apply_xtrans_pass(
            mesh_delta_coeff_factor,
            model,
            nz,
            true,
            self.coef_below,
            self.dist_below,
        );
        apply_xtrans_pass(
            mesh_delta_coeff_factor,
            model,
            nz,
            false,
            self.coef_above,
            self.dist_above,
        );
        Ok(())
    }
}

/// Physics-hook harness for
/// `star/test_suite/other_physics_hooks/src/run_star_extras.f90:45-435`.
///
/// The upstream EOS, gap, and zero-pressure hooks are inert for this case's
/// inlists: `my_other_eos_results` adds `0` to `res(i_lnPgas)` with `ierr = 0`
/// observed in practice (`#827`), `my_other_eos_frac` and
/// `my_other_eos_component` run with `use_other_eos_component = .false.`,
/// `my_close_gaps` has a `.false. .and.` guard, and `my_other_pressure` sets
/// `extra_pressure = 0` matching `default_other_pressure`.
#[derive(Debug, Clone)]
pub struct OtherPhysicsHooksStarExtras {
    /// Active wind scheme (`"Stern51"`, `"Grafener"`, or `"Kudritzki"`).
    pub wind_scheme: String,
    /// Scaling factor loaded for `"Kudritzki"` wind.
    pub kudritzki_scaling_factor: f64,
    /// Scaling factor loaded for `"Grafener"` wind.
    pub grafener_scaling_factor: f64,
    /// Scaling factor loaded for `"Stern51"` wind.
    pub stern51_scaling_factor: f64,
    /// Outer overshoot decay scale `f2` per parameter set (`1..=16`).
    pub overshoot_f2: [f64; NUM_OVERSHOOT_PARAM_SETS],
    /// Outer overshoot diffusivity scale `D2` per parameter set (`1..=16`).
    pub overshoot_d2: [f64; NUM_OVERSHOOT_PARAM_SETS],
    /// Soft limit on `delta_lgT` change.
    pub delta_lg_t_limit: f64,
    /// Hard limit on `delta_lgT` change (`<= 0` disables).
    pub delta_lg_t_hard_limit: f64,
    /// Minimum `lgT` eligible for `delta_lgT` checks.
    pub delta_lg_t_limit_min_lg_t: f64,
    /// Soft limit on rotation solver steps.
    pub rotation_steps_limit: i64,
    /// Hard limit on rotation solver steps.
    pub rotation_steps_hard_limit: i64,
    /// Absolute tolerance on `mdot` change in $M_\odot\,\mathrm{yr^{-1}}$.
    pub delta_mdot_atol: f64,
    /// Relative tolerance on `mdot` change.
    pub delta_mdot_rtol: f64,
    /// Soft limit on normalized `mdot` change (`<= 0` disables).
    pub delta_mdot_limit: f64,
    /// Hard limit on normalized `mdot` change (`<= 0` disables).
    pub delta_mdot_hard_limit: f64,
    /// Mesh factor above a composition transition.
    pub xtra_coef_above_xtrans: f64,
    /// Mesh factor below a composition transition.
    pub xtra_coef_below_xtrans: f64,
    /// Extent above a composition transition in pressure scale heights.
    pub xtra_dist_above_xtrans: f64,
    /// Extent below a composition transition in pressure scale heights.
    pub xtra_dist_below_xtrans: f64,
    loaded_inlist: bool,
    loaded_timestep_limit: bool,
    case_dir: Option<PathBuf>,
}

impl Default for OtherPhysicsHooksStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl OtherPhysicsHooksStarExtras {
    /// Constructs a new `star/other_physics_hooks` handler with upstream
    /// default sub-inlist values.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            wind_scheme: String::new(),
            kudritzki_scaling_factor: 0.0,
            grafener_scaling_factor: 0.0,
            stern51_scaling_factor: 0.0,
            overshoot_f2: [0.0; NUM_OVERSHOOT_PARAM_SETS],
            overshoot_d2: [0.0; NUM_OVERSHOOT_PARAM_SETS],
            delta_lg_t_limit: 0.5,
            delta_lg_t_hard_limit: -1.0,
            delta_lg_t_limit_min_lg_t: 1.0e99,
            rotation_steps_limit: 500,
            rotation_steps_hard_limit: 700,
            delta_mdot_atol: 1.0e-3,
            delta_mdot_rtol: 0.5,
            delta_mdot_limit: -1.0,
            delta_mdot_hard_limit: -1.0,
            xtra_coef_above_xtrans: 1.0,
            xtra_coef_below_xtrans: 1.0,
            xtra_dist_above_xtrans: 0.0,
            xtra_dist_below_xtrans: 0.0,
            loaded_inlist: false,
            loaded_timestep_limit: false,
            case_dir: None,
        }
    }

    /// Reads `inlist_other_winds` (`other_winds.inc:2-33`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] on I/O or namelist parse errors.
    pub fn read_inlist_other_winds(
        &mut self,
        case_dir: &Path,
    ) -> Result<(), StarError> {
        self.wind_scheme.clear();
        self.kudritzki_scaling_factor = 0.0;
        self.grafener_scaling_factor = 0.0;
        self.stern51_scaling_factor = 0.0;
        let path = case_dir.join("inlist_other_winds");
        for (key, _idx, val_str) in read_namelist_entries(&path, "other_winds")?
        {
            match key.as_str() {
                "wind_scheme" => {
                    val_str
                        .trim_matches(['\'', '"'])
                        .clone_into(&mut self.wind_scheme);
                }
                "kudritzki_scaling_factor" => {
                    self.kudritzki_scaling_factor =
                        parse_fortran_float(&val_str)?;
                }
                "grafener_scaling_factor" => {
                    self.grafener_scaling_factor =
                        parse_fortran_float(&val_str)?;
                }
                "stern51_scaling_factor" => {
                    self.stern51_scaling_factor =
                        parse_fortran_float(&val_str)?;
                }
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "Unknown &other_winds control: {other:?}"
                    )));
                }
            }
        }
        self.loaded_inlist = true;
        Ok(())
    }

    /// Reads `inlist_overshoot_dbl_exp` (`overshoot_dbl_exp.inc:3-32`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] on I/O, index, or parse errors.
    pub fn read_inlist_overshoot_dbl_exp(
        &mut self,
        case_dir: &Path,
    ) -> Result<(), StarError> {
        self.overshoot_f2 = [0.0; NUM_OVERSHOOT_PARAM_SETS];
        self.overshoot_d2 = [0.0; NUM_OVERSHOOT_PARAM_SETS];
        let path = case_dir.join("inlist_overshoot_dbl_exp");
        for (key, idx, val_str) in
            read_namelist_entries(&path, "overshoot_dbl_exp")?
        {
            let pos = match idx {
                None => 0,
                Some(i) if (1..=NUM_OVERSHOOT_PARAM_SETS).contains(&i) => i - 1,
                Some(i) => {
                    return Err(StarError::InvalidInput(format!(
                        "&overshoot_dbl_exp index {i} out of range 1..16"
                    )));
                }
            };
            let val = parse_fortran_float(&val_str)?;
            match key.as_str() {
                "overshoot_f2" => self.overshoot_f2[pos] = val,
                "overshoot_d2" => self.overshoot_d2[pos] = val,
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "Unknown &overshoot_dbl_exp control: {other:?}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Reads `inlist_other_timestep_limit` (`timestep_limit.inc:3-39`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] on I/O or namelist parse errors.
    pub fn read_inlist_other_timestep_limit(
        &mut self,
        case_dir: &Path,
    ) -> Result<(), StarError> {
        self.delta_lg_t_limit = 0.5;
        self.delta_lg_t_hard_limit = -1.0;
        self.delta_lg_t_limit_min_lg_t = 1.0e99;
        self.rotation_steps_limit = 500;
        self.rotation_steps_hard_limit = 700;
        self.delta_mdot_atol = 1.0e-3;
        self.delta_mdot_rtol = 0.5;
        self.delta_mdot_limit = -1.0;
        self.delta_mdot_hard_limit = -1.0;
        let path = case_dir.join("inlist_other_timestep_limit");
        for (key, _idx, val_str) in
            read_namelist_entries(&path, "other_timestep_limit")?
        {
            match key.as_str() {
                "delta_lgt_limit" => {
                    self.delta_lg_t_limit = parse_fortran_float(&val_str)?;
                }
                "delta_lgt_hard_limit" => {
                    self.delta_lg_t_hard_limit = parse_fortran_float(&val_str)?;
                }
                "delta_lgt_limit_min_lgt" => {
                    self.delta_lg_t_limit_min_lg_t =
                        parse_fortran_float(&val_str)?;
                }
                "delta_mdot_atol" => {
                    self.delta_mdot_atol = parse_fortran_float(&val_str)?;
                }
                "delta_mdot_rtol" => {
                    self.delta_mdot_rtol = parse_fortran_float(&val_str)?;
                }
                "delta_mdot_limit" => {
                    self.delta_mdot_limit = parse_fortran_float(&val_str)?;
                }
                "delta_mdot_hard_limit" => {
                    self.delta_mdot_hard_limit = parse_fortran_float(&val_str)?;
                }
                "rotation_steps_limit" => {
                    self.rotation_steps_limit =
                        val_str.parse::<i64>().map_err(|err| {
                            StarError::InvalidInput(format!(
                                "invalid rotation_steps_limit {val_str:?}: {err}"
                            ))
                        })?;
                }
                "rotation_steps_hard_limit" => {
                    self.rotation_steps_hard_limit =
                        val_str.parse::<i64>().map_err(|err| {
                            StarError::InvalidInput(format!(
                                "invalid rotation_steps_hard_limit \
                                 {val_str:?}: {err}"
                            ))
                        })?;
                }
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "Unknown &other_timestep_limit control: {other:?}"
                    )));
                }
            }
        }
        self.loaded_timestep_limit = true;
        Ok(())
    }

    /// Reads `inlist_xtrans_mesh_factor` (`xtrans_mesh_factor.inc:3-34`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] on I/O or namelist parse errors.
    pub fn read_inlist_xtrans_mesh_factor(
        &mut self,
        case_dir: &Path,
    ) -> Result<(), StarError> {
        self.xtra_coef_above_xtrans = 1.0;
        self.xtra_coef_below_xtrans = 1.0;
        self.xtra_dist_above_xtrans = 0.0;
        self.xtra_dist_below_xtrans = 0.0;
        let path = case_dir.join("inlist_xtrans_mesh_factor");
        for (key, _idx, val_str) in
            read_namelist_entries(&path, "xtrans_mesh_factor")?
        {
            match key.as_str() {
                "xtra_coef_above_xtrans" => {
                    self.xtra_coef_above_xtrans =
                        parse_fortran_float(&val_str)?;
                }
                "xtra_coef_below_xtrans" => {
                    self.xtra_coef_below_xtrans =
                        parse_fortran_float(&val_str)?;
                }
                "xtra_dist_above_xtrans" => {
                    self.xtra_dist_above_xtrans =
                        parse_fortran_float(&val_str)?;
                }
                "xtra_dist_below_xtrans" => {
                    self.xtra_dist_below_xtrans =
                        parse_fortran_float(&val_str)?;
                }
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "Unknown &xtrans_mesh_factor control: {other:?}"
                    )));
                }
            }
        }
        Ok(())
    }
}

impl StarExtras for OtherPhysicsHooksStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if let Some(case_dir) = self.case_dir.clone() {
            self.read_inlist_overshoot_dbl_exp(&case_dir)?;
            self.read_inlist_other_timestep_limit(&case_dir)?;
            self.read_inlist_other_winds(&case_dir)?;
            self.read_inlist_xtrans_mesh_factor(&case_dir)?;
        }
        model.apply_extras_controls_diff("extras:other_physics_hooks", |c| {
            c.ts_stop.use_other_timestep_limit = true;
            c.mix_wind.use_other_mesh_delta_coeff_factor = true;
            c.use_other_kap = true;
            c.use_other_screening = true;
            c.use_other_rate_get = true;
            c.use_other_pressure = true;
        });
        install_star_aux_hooks(self, model);
        Ok(())
    }

    fn other_kap_get_handle(&self) -> Option<OtherKapGetHandle> {
        Some(OtherKapGetHandle::new(IdentityKapGetHook))
    }

    fn other_screening_handle(&self) -> Option<OtherScreeningHandle> {
        Some(OtherScreeningHandle::new(NoScreeningHook))
    }

    fn other_rate_get_handle(&self) -> Option<OtherRateGetHandle> {
        Some(OtherRateGetHandle::new(IdentityRateGetHook))
    }

    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<OtherOvershootingSchemeHandle> {
        Some(OtherOvershootingSchemeHandle::new(DoubleExpOvershootHook {
            overshoot_f2: self.overshoot_f2,
            overshoot_d2: self.overshoot_d2,
        }))
    }

    fn other_mesh_delta_coeff_factor_handle(
        &self,
    ) -> Option<OtherMeshDeltaCoeffFactorHandle> {
        Some(OtherMeshDeltaCoeffFactorHandle(std::sync::Arc::new(
            XtransMeshFactorHook {
                coef_above: self.xtra_coef_above_xtrans,
                coef_below: self.xtra_coef_below_xtrans,
                dist_above: self.xtra_dist_above_xtrans,
                dist_below: self.xtra_dist_below_xtrans,
            },
        )))
    }

    fn other_timestep_limit(
        &mut self,
        model: &mut StarModel,
        skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        if !self.loaded_timestep_limit {
            if let Some(case_dir) = self.case_dir.clone() {
                if let Err(err) =
                    self.read_inlist_other_timestep_limit(&case_dir)
                {
                    return (ExtrasDirective::Error(err.to_string()), 0.0);
                }
            }
        }
        let model_number = model.model_number;
        if !(29..=42).contains(&model_number) {
            return (ExtrasDirective::KeepGoing, 0.0);
        }
        let mut dt_limit_ratio = 0.0_f64;
        if model.num_retries == 0 {
            return (ExtrasDirective::Retry, dt_limit_ratio);
        }
        if model.controls.rotation_flag {
            #[allow(clippy::cast_possible_wrap)]
            let rot_steps =
                model.aux.step_hist.num_rotation_solver_steps as i64;
            let (action, ratio) = check_integer_timestep_limit(
                self.rotation_steps_limit,
                self.rotation_steps_hard_limit,
                rot_steps,
                skip_hard_limit,
                dt_limit_ratio,
            );
            dt_limit_ratio = ratio;
            if action != ExtrasDirective::KeepGoing {
                return (action, dt_limit_ratio);
            }
        }

        let mdot = model.mstar_dot;
        let mdot_old = model.aux.step_hist.mstar_dot_old;
        let denom = self.delta_mdot_atol * M_SUN / SECYER
            + self.delta_mdot_rtol * mdot.abs().max(mdot_old.abs());
        let delta_mdot = (mdot - mdot_old).abs() / denom;
        if delta_mdot != 0.0 {
            if self.delta_mdot_hard_limit > 0.0
                && !skip_hard_limit
                && delta_mdot > self.delta_mdot_hard_limit
            {
                return (ExtrasDirective::Retry, dt_limit_ratio);
            }
            if self.delta_mdot_limit > 0.0 {
                let ratio = delta_mdot / self.delta_mdot_limit;
                dt_limit_ratio = if ratio <= 1.0 { 0.0 } else { ratio };
            }
        }

        let lim_lnt = LN10 * self.delta_lg_t_limit_min_lg_t;
        let mut max_dlnt = 0.0_f64;
        let mut found_cell = false;
        for k in 0..model.nz {
            let lnt_k = model.ln_t[k];
            if lnt_k < lim_lnt {
                continue;
            }
            let diff = (lnt_k - model.ln_t_start[k]).abs();
            if diff > max_dlnt {
                max_dlnt = diff;
                found_cell = true;
            }
        }
        if found_cell {
            let (action, ratio) = check_change_timestep_limit(
                max_dlnt / LN10,
                self.delta_lg_t_limit,
                self.delta_lg_t_hard_limit,
                model.controls.ts_stop.time_delta_coeff,
                skip_hard_limit,
                dt_limit_ratio,
            );
            dt_limit_ratio = ratio;
            if action != ExtrasDirective::KeepGoing {
                return (action, dt_limit_ratio);
            }
        }
        (ExtrasDirective::KeepGoing, dt_limit_ratio)
    }

    fn other_wind(
        &self,
        model: &StarModel,
        l_surf: f64,
        m_surf: f64,
        r_surf: f64,
        t_surf: f64,
    ) -> Result<Option<f64>, StarError> {
        if !self.loaded_inlist {
            return Err(StarError::InvalidInput(String::from(
                "other_physics_hooks: other_wind called before \
                 inlist_other_winds was loaded",
            )));
        }
        // `star/private/winds.f90:331-333` passes cell-1 (`k = 0`) `h1` and
        // `he4`, not mass-weighted `surface_avg_x`.
        let h1_slot = resolve_iso_slot(model, "h1").ok().and_then(|(_, s)| s);
        let he4_slot = resolve_iso_slot(model, "he4").ok().and_then(|(_, s)| s);
        let x_surf = h1_slot.map_or(0.0, |s| cell_iso_frac(model, 0, s));
        let y_surf = he4_slot.map_or(0.0, |s| cell_iso_frac(model, 0, s));
        let zbase = model.controls.zbase;
        // Matches `star/private/winds.f90:336-341` for `Z` passed to `s% other_wind`.
        let z_surf = if zbase >= 0.0 {
            zbase
        } else {
            1.0 - (x_surf + y_surf)
        };
        match self.wind_scheme.as_str() {
            "Stern51" => Ok(Some(eval_stern51_wind(
                model, l_surf, m_surf, r_surf, t_surf, x_surf, z_surf,
            )?)),
            "Grafener" => Ok(Some(eval_grafener_wind(
                l_surf, m_surf, t_surf, x_surf, z_surf, 1.0,
            ))),
            "Kudritzki" => {
                let (xmdfic, _) = eval_kuma_wind(
                    log10(l_surf / L_SUN),
                    log10(t_surf),
                    m_surf / M_SUN,
                    x_surf,
                );
                Ok(Some(xmdfic))
            }
            other => Err(StarError::InvalidInput(format!(
                "other_wind: invalid wind_scheme: <{other}>"
            ))),
        }
    }
}

/// Distributes `j_dot` across shells with the `-j_rot / dt` cap
/// (`magnetic_braking/src/run_star_extras.f90:133-150`).
#[allow(clippy::similar_names)]
fn distribute_dipole_torque(
    nz: usize,
    j_dot: f64,
    dt: f64,
    j_rot: &[f64],
    dm_bar: &[f64],
) -> Vec<f64> {
    let mut extra_jdot = vec![0.0_f64; nz];
    let mut residual_jdot = 0.0_f64;
    let mut j_capped = 0_usize;
    #[allow(clippy::cast_precision_loss)]
    let nz_f64 = nz as f64;
    for k in 0..nz {
        let dm_k = dm_bar[k];
        let cap_k = j_rot[k] / dt;
        let mut ej_k = j_dot / (nz_f64 * dm_k);
        if ej_k.abs() > cap_k.abs() {
            residual_jdot -= (ej_k.abs() - cap_k.abs()) * dm_k;
            ej_k = -cap_k;
            j_capped += 1;
        }
        extra_jdot[k] = ej_k;
    }
    #[allow(clippy::cast_precision_loss)]
    let uncapped_f64 = (nz - j_capped) as f64;
    for k in 0..nz {
        let dm_k = dm_bar[k];
        let cap_k = j_rot[k] / dt;
        if extra_jdot[k].abs() < cap_k.abs() {
            extra_jdot[k] += residual_jdot / (uncapped_f64 * dm_k);
        }
    }
    extra_jdot
}

/// Ud-Doula et al. (2008) dipole magnetic-braking torque and spindown limiter
/// for `star/test_suite/magnetic_braking/src/run_star_extras.f90:38-305`.
///
/// Overrides [`StarExtras::apply_other_torque`] rather than
/// [`StarExtras::other_torque`] so it can call `star_surface_omega_crit`
/// (`run_star_extras.f90:89-90`) and store `j_tot` and `t_spindown` for
/// [`StarExtras::other_timestep_limit`].
#[derive(Debug, Clone, Copy)]
pub struct MagneticBrakingStarExtras {
    t_spindown: f64,
    j_tot: f64,
    /// Outcome of the final surface rotation check (`v_rot_avg_surf < 1e5`).
    pub spindown_ok: Option<bool>,
}

impl Default for MagneticBrakingStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl MagneticBrakingStarExtras {
    /// Constructs a new `star/magnetic_braking` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            t_spindown: 1.0e100,
            j_tot: 0.0,
            spindown_ok: None,
        }
    }
}

impl StarExtras for MagneticBrakingStarExtras {
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        let _ = model.controls.ts_stop.use_other_timestep_limit;
        Ok(())
    }

    #[allow(clippy::similar_names)]
    fn apply_other_torque(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let _ = star_surface_omega_crit(model);
        let nz = model.nz;
        let bfield = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        let v_rot = model.aux.surf_avg_rot.v_rot_cm_s;
        let mut j_tot = 0.0_f64;
        for k in 0..nz {
            j_tot += model.j_rot[k] * model.dm_bar[k];
        }
        self.j_tot = j_tot;
        let mstar_dot = model.mstar_dot;
        let extra_jdot = if mstar_dot != 0.0 && j_tot > 1.0e50 && v_rot > 0.8e5
        {
            let _ = model
                .controls
                .x_logical_ctrl
                .first()
                .copied()
                .unwrap_or(false);
            let r_phot_cm = cached_photosphere_info(model)?.r_rsun * R_SUN;
            let vinf =
                1.92 * (2.0 * STANDARD_CGRAV * model.mstar / r_phot_cm).sqrt();
            let b_r = r_phot_cm * bfield;
            let eta = (b_r * b_r) / (mstar_dot.abs() * vinf);
            let j_dot = (2.0 / 3.0)
                * mstar_dot
                * model.aux.surf_avg_rot.omega
                * (r_phot_cm * r_phot_cm)
                * eta;
            self.t_spindown = (j_tot / j_dot).abs();
            distribute_dipole_torque(
                nz,
                j_dot,
                model.dt,
                &model.j_rot,
                &model.dm_bar,
            )
        } else {
            vec![0.0_f64; nz]
        };
        model.aux.extra_jdot.resize(nz, 0.0);
        model.aux.extra_jdot[..nz].copy_from_slice(&extra_jdot);
        Ok(())
    }

    fn other_timestep_limit(
        &mut self,
        model: &mut StarModel,
        _skip_hard_limit: bool,
        _dt: f64,
    ) -> (ExtrasDirective, f64) {
        let mut dt_limit_ratio = 0.0_f64;
        if self.j_tot > 1.0e50
            && model.aux.surf_avg_rot.v_rot_cm_s > 0.8e5
            && self.t_spindown > 0.0
        {
            let x1 = model.controls.x_ctrl.get(1).copied().unwrap_or(0.0);
            dt_limit_ratio = x1 * model.dt / self.t_spindown;
        }
        (ExtrasDirective::KeepGoing, dt_limit_ratio)
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let nz = model.nz;
        let mut vals = Vec::with_capacity(nz);
        for k in 0..nz {
            vals.push(model.zbar[k] / model.abar[k]);
        }
        Ok(vec![(String::from("zbar_div_abar"), vals)])
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.spindown_ok = Some(model.aux.surf_avg_rot.v_rot_cm_s < 1.0e5);
        Ok(())
    }
}
