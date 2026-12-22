// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream mixing, envelope-builder, and TOV-gravity `StarExtras` ports
//! (`#1834`, ported from `tests/case_extras/star_mixing_init.py`).
//!
//! Covers:
//! - `star/test_suite/extended_convective_penetration/src/run_star_extras.f90:37-452`
//! - `star/test_suite/make_env/src/run_star_extras.f90:36-605`
//! - `star/test_suite/tzo/src/run_star_extras.f90:40-260`

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use spyres_atm::utils::atm_teff;
use spyres_const::{
    MixingType, BOLTZ_SIGMA, CLIGHT, CRAD, LN10, LSUN, MSUN, PI, STANDARD_CGRAV,
};
use spyres_math::{cospi, exp, exp10, log, log10, pow, pow4, safe_log10};
use spyres_num::root::safe_root_with_guess;
use spyres_star::controls::{AtmOption, AtmTTauOpacity, AtmTTauRelation};
use spyres_star::inlist::runner::install_star_aux_hooks;
use spyres_star::mix::overshoot::{eval_conv_bdy_hp, eval_over_bdy_params};
use spyres_star::state::aux_hooks::{
    OtherAdjustMltGradtFractionHandle, OtherAdjustMltGradtFractionHook,
    OtherOvershootingSchemeHandle, OtherOvershootingSchemeHook, StarModelHook,
    StarModelHookHandle,
};
use spyres_star::state::star_ad::I_LNT_00;
use spyres_star::state::star_lib;
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

const LOGRHO_TOL: f64 = 1.0e-11;
const LOGPGAS_TOL: f64 = 1.0e-11;
const ONE_THIRD: f64 = 1.0 / 3.0;
const TWO_THIRDS: f64 = 2.0 / 3.0;
const FOUR_THIRDS: f64 = 4.0 / 3.0;

/// Evaluates local pressure scale height `H_P` in cm
/// (`star/test_suite/extended_convective_penetration/src/run_star_extras.f90:437-450`).
#[must_use]
pub fn evaluate_hp(
    ln_peos: f64,
    lnd: f64,
    cgrav: f64,
    m_center: f64,
    xmstar: f64,
    q: f64,
    r: f64,
) -> f64 {
    let p_val = exp(ln_peos);
    let rho_val = exp(lnd);
    p_val / (rho_val * cgrav * (m_center + xmstar * q) / (r * r))
}

/// Evaluates cell Peclet number (dimensionless) at 0-based index `k`
/// (`star/test_suite/extended_convective_penetration/src/run_star_extras.f90:420-435`).
#[must_use]
pub fn calc_peclet_number(model: &StarModel, k: usize) -> f64 {
    let t_k = model.t[k];
    let rho_k = model.rho[k];
    let conductivity = 16.0 * BOLTZ_SIGMA * (t_k * t_k * t_k)
        / (3.0 * model.opacity[k] * (rho_k * rho_k) * model.cp[k]);
    let hp = evaluate_hp(
        model.ln_peos[k],
        model.lnd[k],
        model.cgrav[k],
        model.m_center,
        model.xmstar,
        model.q[k],
        model.r[k],
    );
    model.conv_vel[k] * hp * model.controls.mixing_length_alpha / conductivity
}

/// Extracts and mass-tapers `(f, f0, f2, d0, delta0)` for overshoot slot
/// `j_param` (`0`-based)
/// (`star/test_suite/extended_convective_penetration/src/run_star_extras.f90:267-295`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if slot bounds fail or `f < 0`,
/// `f0 <= 0`, or `f2 < 0`.
pub fn taper_overshoot_params(
    model: &StarModel,
    j_param: usize,
) -> Result<(f64, f64, f64, f64, f64), StarError> {
    let slot = model
        .controls
        .mix_wind
        .overshoot_sets
        .get(j_param)
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "overshoot slot {j_param} out of range"
            ))
        })?;
    let mut f = slot.f;
    let mut f0 = slot.f0;
    let mut f2 =
        model.controls.x_ctrl.get(j_param).copied().ok_or_else(|| {
            StarError::InvalidInput(format!("x_ctrl[{j_param}] out of range"))
        })?;
    let d0 = slot.d0;
    let delta0 = slot.delta0;
    if f < 0.0 || f0 <= 0.0 || f2 < 0.0 {
        return Err(StarError::InvalidInput(String::from(
            "for extended convective penetration, must set f0 > 0, and f and \
             f2 >= 0",
        )));
    }
    let star_mass = model.mstar / MSUN;
    let m_on = slot.mass_full_on;
    let m_off = slot.mass_full_off;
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
    Ok((f, f0, f2, d0, delta0))
}

fn locate_mass_cells(
    m_arr: &[f64],
    nz: usize,
) -> Result<(usize, usize, usize, usize), StarError> {
    let mut k1: Option<usize> = None;
    let mut k2: Option<usize> = None;
    let mut k3: Option<usize> = None;
    let mut k4: Option<usize> = None;
    for k in (0..nz).rev() {
        let m_k = m_arr[k];
        if m_k > 0.8 * MSUN && k1.is_none() {
            k1 = Some(k);
        }
        if m_k > 0.95 * MSUN && k2.is_none() {
            k2 = Some(k);
        }
        if m_k > 1.1 * MSUN && k3.is_none() {
            k3 = Some(k);
        }
        if m_k > 1.5 * MSUN && k4.is_none() {
            k4 = Some(k);
        }
    }
    match (k1, k2, k3, k4) {
        (Some(a), Some(b), Some(c), Some(d)) => Ok((a, b, c, d)),
        _ => Err(StarError::InvalidInput(String::from(
            "mass profile does not span 0.8..1.5 Msun",
        ))),
    }
}

struct PecletGradtFractionHook {
    pre_ms: Arc<AtomicBool>,
}

impl OtherAdjustMltGradtFractionHook for PecletGradtFractionHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        if self.pre_ms.load(Ordering::Relaxed) || model.nz == 0 {
            return Ok(());
        }
        let d0 = model.d_mix[0];
        if d0.is_nan() || d0.is_infinite() {
            return Ok(());
        }
        if model.aux.mixing.conv_bdy_loc.is_empty() {
            return Ok(());
        }
        let min_d_mix = model.controls.min_d_mix;
        let nz = model.nz;
        for k in (0..nz).rev() {
            if model.d_mix[k] <= min_d_mix {
                break;
            }
            let pe = calc_peclet_number(model, k);
            let frac = if pe >= 100.0 {
                1.0
            } else if pe <= 0.01 {
                0.0
            } else {
                (safe_log10(pe) + 2.0) / 4.0
            };
            model.aux.mixing.adjust_mlt_gradt_fraction[k] = frac;
        }
        Ok(())
    }
}

struct PenetrationOvershootingHook {
    pre_ms: Arc<AtomicBool>,
}

impl OtherOvershootingSchemeHook for PenetrationOvershootingHook {
    fn eval_overshooting(
        &self,
        model: &StarModel,
        i_bdy: usize,
        j_param: usize,
        d_out: &mut [f64],
        vc_out: &mut [f64],
    ) -> Result<Option<(usize, usize)>, StarError> {
        if self.pre_ms.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let (f, f0, f2, d0, delta0) = taper_overshoot_params(model, j_param)?;
        let nz = model.nz;
        if nz == 0 || d_out.len() < nz || vc_out.len() < nz {
            return Err(StarError::InvalidInput(format!(
                "eval_overshooting: invalid buffer lengths (nz={nz}, \
                 d_out={}, vc_out={})",
                d_out.len(),
                vc_out.len()
            )));
        }
        let hp_cb = eval_conv_bdy_hp(model, i_bdy)?;
        let (k_ob, r_ob, d_ob, vc_ob) = eval_over_bdy_params(model, i_bdy, f0)?;
        let outward =
            *model.aux.mixing.top_conv_bdy.get(i_bdy).ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "top_conv_bdy index {i_bdy} out of range"
                ))
            })?;
        let (k_start, mut k_end_idx, dk): (usize, usize, isize) = if outward {
            (k_ob, 0, -1)
        } else {
            (k_ob + 1, nz - 1, 1)
        };
        let r_step = if f > 0.0 { f * hp_cb } else { 0.0 };
        d_out[..nz].fill(0.0);
        vc_out[..nz].fill(0.0);
        let d_min = model.controls.mix_wind.overshoot_d_min;
        let Ok(mut k_idx) = isize::try_from(k_start) else {
            return Err(StarError::InvalidInput(format!(
                "eval_overshooting: k_start overflow ({k_start})"
            )));
        };
        let Ok(k_end) = isize::try_from(k_end_idx) else {
            return Err(StarError::InvalidInput(format!(
                "eval_overshooting: k_end overflow ({k_end_idx})"
            )));
        };
        let Ok(nz_i) = isize::try_from(nz) else {
            return Err(StarError::InvalidInput(format!(
                "eval_overshooting: nz overflow ({nz})"
            )));
        };
        while (dk < 0 && k_idx >= k_end) || (dk > 0 && k_idx <= k_end) {
            if k_idx < 0 || k_idx >= nz_i {
                break;
            }
            let Ok(k) = usize::try_from(k_idx) else {
                break;
            };
            let r_k = model.r[k];
            let dr = if outward { r_k - r_ob } else { r_ob - r_k };
            let factor = if dr < r_step && f > 0.0 {
                1.0
            } else if f2 > 0.0 {
                exp(-2.0 * (dr - r_step) / (f2 * hp_cb))
            } else {
                0.0
            };
            d_out[k] = (d0 + delta0 * d_ob) * factor;
            vc_out[k] = if d_ob == 0.0 {
                0.0
            } else {
                (d0 / d_ob + delta0) * vc_ob * factor
            };
            if d_out[k] < d_min {
                k_end_idx = k;
                break;
            }
            k_idx += dk;
        }
        Ok(Some((k_start, k_end_idx)))
    }
}

/// Michielsen et al. (2019) convective penetration and Peclet `gradT` blend
/// (`star/test_suite/extended_convective_penetration/src/run_star_extras.f90:37-452`).
#[derive(Debug, Clone)]
pub struct ExtendedConvectivePenetrationStarExtras {
    pre_ms: Arc<AtomicBool>,
    /// Result of the 11 post-evolution mixing and `gradT` tolerance checks.
    pub checks_okay: Option<bool>,
}

impl Default for ExtendedConvectivePenetrationStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl ExtendedConvectivePenetrationStarExtras {
    /// Constructs a new extended convective penetration handler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pre_ms: Arc::new(AtomicBool::new(false)),
            checks_okay: None,
        }
    }
}

impl StarExtras for ExtendedConvectivePenetrationStarExtras {
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.pre_ms
            .store(model.job.create_pre_ms_model, Ordering::Relaxed);
        install_star_aux_hooks(self, model);
        Ok(())
    }

    fn other_adjust_mlt_gradt_fraction_handle(
        &self,
    ) -> Option<OtherAdjustMltGradtFractionHandle> {
        Some(OtherAdjustMltGradtFractionHandle::new(
            PecletGradtFractionHook {
                pre_ms: Arc::clone(&self.pre_ms),
            },
        ))
    }

    fn other_overshooting_scheme_handle(
        &self,
    ) -> Option<OtherOvershootingSchemeHandle> {
        Some(OtherOvershootingSchemeHandle::new(
            PenetrationOvershootingHook {
                pre_ms: Arc::clone(&self.pre_ms),
            },
        ))
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if model.job.create_pre_ms_model {
            return Ok(());
        }
        let (k1, k2, k3, k4) = locate_mass_cells(&model.m, model.nz)?;
        let bdy0 = *model.aux.mixing.conv_bdy_loc.first().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "extended_convective_penetration: no convective boundaries",
            ))
        })?;
        let pe = calc_peclet_number(model, k3);
        let fraction = (safe_log10(pe) + 2.0) / 4.0;
        let gradient =
            fraction * model.grada[k3] + (1.0 - fraction) * model.gradr[k3];
        let d_bdy = model.d_mix[bdy0];
        let checks = [
            model.mixing_type[k1] == MixingType::ConvectiveMixing,
            model.mixing_type[k2] == MixingType::OvershootMixing,
            model.mixing_type[k3] == MixingType::OvershootMixing,
            model.mixing_type[k4] == MixingType::MinimumMixing,
            (0.1..=0.9).contains(&fraction),
            (model.gradt[k1] - model.grada[k1]).abs() <= 1.0e-3,
            (model.gradt[k2] - model.grada[k2]).abs() <= 1.0e-3,
            (model.gradt[k3] - gradient).abs() <= 1.0e-3,
            (model.gradt[k4] - model.gradr[k4]).abs() <= 1.0e-3,
            (0.95 * d_bdy..=1.05 * d_bdy).contains(&model.d_mix[k2]),
            (1.0e4..=1.0e-2 * d_bdy).contains(&model.d_mix[k3]),
        ];
        self.checks_okay = Some(checks.into_iter().all(|ok| ok));
        Ok(())
    }
}

/// Evaluates the geometric cell-mass ratio residual and derivative
/// (`star/test_suite/make_env/src/run_star_extras.f90:547-568`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn dq_f(r: f64, n: usize, a1: f64) -> (f64, f64) {
    let sn = 1.0_f64;
    let nf = n as f64;
    let r_to_n = pow(r, nf);
    let f_val = sn * (1.0 - r) - a1 * (1.0 - r_to_n);
    let df_dr = -sn + a1 * nf * r_to_n / r;
    (f_val, df_dr)
}

/// Solves for the geometric cell-mass ratio `dq_factor`
/// (`star/test_suite/make_env/src/run_star_extras.f90:570-603`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if root-finding fails to converge.
pub fn calc_dq_factor(n: usize, dq1: f64) -> Result<f64, StarError> {
    let (root_r, _) = safe_root_with_guess(
        |rv| Ok(dq_f(rv, n, dq1)),
        1.08,
        0.0,
        Some(1.01),
        Some(1.05),
        None,
        None,
        0,
        100,
        1.0e-10,
        1.0e-10,
    )
    .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    Ok(root_r)
}

struct EnvCell {
    nz: usize,
    max_iters: usize,
    t_m1: f64,
    p_m1: f64,
    log_rho_m1: f64,
    t_00: f64,
    p_00: f64,
    log_rho: f64,
}

impl EnvCell {
    fn do1_cell(
        &mut self,
        s: &mut StarModel,
        k: usize,
    ) -> Result<(), StarError> {
        let r_00 = s.r[k];
        s.cgrav[k] = STANDARD_CGRAV;
        let grav = -s.cgrav[k] * s.m[k] / (r_00 * r_00);
        let dm_face = if k > 0 {
            f64::midpoint(s.dm[k], s.dm[k - 1])
        } else {
            0.5 * s.dm[k]
        };
        let area = 4.0 * PI * (r_00 * r_00);
        let p_00 = self.p_m1 - grav * dm_face / area;
        let p_face = f64::midpoint(self.p_m1, p_00);
        let dlnp_face = (self.p_m1 - p_00) / p_face;
        let mut t_00 = self.t_m1;
        let mut log_rho = self.log_rho;
        let mixing_length_alpha = s.controls.mixing_length_alpha;
        let xa = s.cell_xa(k).to_vec();

        for it in 1..=self.max_iters {
            let prad = ONE_THIRD * CRAD * pow4(t_00);
            let pgas = p_00 - prad;
            let log_t = log10(t_00);
            let (next_log_rho, _) = star_lib::star_solve_eos_given_pgas_t(
                s,
                k + 1,
                &xa,
                log_t,
                log10(pgas),
                self.log_rho_m1,
                LOGRHO_TOL,
                LOGPGAS_TOL,
            )?;
            log_rho = next_log_rho;
            s.lnd[k] = log_rho * LN10;
            s.ln_t[k] = log_t * LN10;
            s.rho[k] = exp10(log_rho);
            s.t[k] = t_00;
            // Matches `s% rho_start(k) = s% rho(k)` (`make_env` `:479`), read
            // by `face_dv_and_energy` during `star_set_mlt_vars`.
            s.aux.rho_start[k] = s.rho[k];
            star_lib::star_do_eos_for_cell(s, k)?;
            star_lib::star_do_kap_for_cell(s, k)?;

            s.ln_t_start[k] = s.ln_t[k];
            s.aux.csound_start[k] = s.csound[k];
            s.apply_extras_controls_diff("extras:make_env", |c| {
                c.mix_wind.mlt_gradt_fraction = -1.0;
            });
            s.aux.mixing.adjust_mlt_gradt_fraction[k] = -1.0;
            s.aux.mixing.gradl_composition_term[k] = 0.0;
            s.aux.mixing.alpha_mlt[k] = mixing_length_alpha;
            s.aux.mixing.gradr_factor[k] = 1.0;
            star_lib::star_set_mlt_vars(s, k, k)?;

            let grad_t = s.gradt[k];
            let d_grad_t_dt = s.gradt_ad[k].d1[I_LNT_00] / t_00;
            let t_face = f64::midpoint(self.t_m1, t_00);
            let d_t_face_dt = 0.5;
            let t_expected = self.t_m1 - t_face * grad_t * dlnp_face;
            let d_t_expected_dt =
                -dlnp_face * (d_t_face_dt * grad_t + t_face * d_grad_t_dt);
            let resid = t_expected - t_00;
            let d_resid_dt = d_t_expected_dt - 1.0;
            let d_t = -resid / d_resid_dt;
            if (d_t / t_00).abs() < 1.0e-4 {
                break;
            }
            if it == self.max_iters {
                return Err(StarError::InvalidInput(format!(
                    "make_env do1_cell: failed to find T at {k}"
                )));
            }
            t_00 += d_t;
        }

        let rho_00 = exp10(log_rho);
        let r3 = r_00 * r_00 * r_00;
        let vol = FOUR_THIRDS * PI * r3 - s.dm[k] / rho_00;
        let r_next = pow(0.75 * vol / PI, ONE_THIRD);
        if k == self.nz - 1 {
            s.r_center = r_next;
        } else {
            s.r[k + 1] = r_next;
        }
        s.ln_r[k] = log(r_00);
        s.lnd[k] = log(rho_00);
        s.ln_t[k] = log(t_00);
        self.t_00 = t_00;
        self.p_00 = p_00;
        self.log_rho = log_rho;
        Ok(())
    }
}

/// Builds the static envelope model and writes `start.mod` into `case_dir`
/// (`star/test_suite/make_env/src/run_star_extras.f90:158-337`).
///
/// Returns the `tau_factor` applied to the star.
///
/// # Errors
/// Returns [`StarError`] when controls are out of range, `star_lib` solves
/// fail, or writing `start.mod` fails.
#[allow(clippy::too_many_lines)]
pub fn create_env(
    model: &StarModel,
    case_dir: &Path,
) -> Result<f64, StarError> {
    let x_ctrl = &model.controls.x_ctrl;
    let x_logical_ctrl = &model.controls.x_logical_ctrl;
    let nz_raw = model.controls.x_integer_ctrl[0];
    let nz = usize::try_from(nz_raw).map_err(|_| {
        StarError::InvalidInput(format!(
            "make_env: invalid x_integer_ctrl(1) nz = {nz_raw}"
        ))
    })?;
    let max_iters = 100_usize;
    let net_name = model.controls.x_character_ctrl[0].trim();

    let mut s = star_lib::star_new_model_for_build(
        net_name,
        nz,
        (*model.controls).clone(),
        (*model.job).clone(),
        Some(case_dir),
    )?;
    s.restore_controls_snapshot(
        "stage_1",
        "extras:make_env",
        None,
        None,
        Some(*model.eos_config),
        Some((*model.kap_config).clone()),
    );

    let mstar = x_ctrl[0] * MSUN;
    s.mstar = mstar;
    let xmstar = x_ctrl[1] * mstar;
    s.xmstar = xmstar;
    s.m_center = mstar - xmstar;
    s.m[0] = mstar;
    s.m_grav[0] = mstar;
    s.cgrav[0] = STANDARD_CGRAV;
    let tau_factor = x_ctrl[5];
    s.apply_extras_controls_diff("extras:make_env", |c| {
        c.tau_factor = tau_factor;
    });

    let mut teff_target = 0.0_f64;
    if x_logical_ctrl[1] {
        s.r[0] = x_ctrl[2];
        s.lum[..nz].fill(x_ctrl[3]);
    } else {
        let l_val = x_ctrl[3] * LSUN;
        s.lum[..nz].fill(l_val);
        let tau_base = TWO_THIRDS;
        let tau_surf = tau_factor * tau_base;
        teff_target = x_ctrl[2];
        let t4 = pow4(teff_target) * 0.75 * (tau_surf + tau_base);
        s.r[0] = (s.lum[0] / (4.0 * PI * BOLTZ_SIGMA * t4)).sqrt();
    }
    s.l_center = s.lum[nz - 1];

    let dq1 = exp(x_ctrl[4] * LN10);
    let dq_factor = calc_dq_factor(nz, dq1)?;
    s.q[0] = 1.0;
    s.dq[0] = dq1;
    for k in 1..nz {
        s.q[k] = s.q[k - 1] - s.dq[k - 1];
        s.dq[k] = s.dq[k - 1] * dq_factor;
    }

    star_lib::star_normalize_dqs(&mut s)?;
    star_lib::star_set_qs(&mut s)?;
    star_lib::star_set_m_and_dm(&mut s);
    star_lib::star_set_dm_bar(&mut s)?;
    let hi_1based = i64::try_from(nz).map_err(|_| {
        StarError::InvalidInput(format!("make_env: nz overflow ({nz})"))
    })?;
    star_lib::change_to_xa_for_accretion(&mut s, 1, hi_1based)?;
    for k in 0..nz {
        s.m_grav[k] = s.m[k];
        star_lib::star_basic_composition_info(&mut s, k)?;
    }

    s.tau_base = TWO_THIRDS;
    let tau_surf = tau_factor * TWO_THIRDS;
    let save_atm_option = s.controls.atm_option;
    let save_atm_rel = s.controls.atm_t_tau_relation;
    let save_atm_op = s.controls.atm_t_tau_opacity;
    let save_pextra_factor = s.controls.pextra_factor;
    s.apply_extras_controls_diff("extras:make_env", |c| {
        c.atm_option = AtmOption::TTau;
        c.atm_t_tau_relation = AtmTTauRelation::Eddington;
        c.atm_t_tau_opacity = AtmTTauOpacity::Iterated;
        c.pextra_factor = 2.0;
    });
    s.teff = atm_teff(s.lum[0], s.r[0]);

    // `get_initial_guess_for_atm` (:345-374).
    s.opacity[0] = 1.0e-2;
    let l0 = s.lum[0];
    let r0 = s.r[0];
    let m0 = s.m[0];
    let cg0 = s.cgrav[0];
    let teff0 = s.teff;
    let pt_guess = star_lib::star_get_atm_pt(
        &mut s, tau_surf, l0, r0, m0, cg0, true, teff0,
    )?;
    let t_surf = exp(pt_guess.ln_t);
    let p_surf = exp(pt_guess.ln_p);
    let pgas = p_surf - ONE_THIRD * CRAD * pow4(t_surf);
    let xa0 = s.cell_xa(0).to_vec();
    let (log_rho_guess, _) = star_lib::star_solve_eos_given_pgas_t_auto(
        &s,
        1,
        &xa0,
        log10(t_surf),
        log10(pgas),
        LOGRHO_TOL,
        LOGPGAS_TOL,
    )?;

    if !x_logical_ctrl[1] && (teff_target - s.teff).abs() > 1.0e-5 * teff_target
    {
        let ratio = s.teff / teff_target;
        s.r[0] *= ratio * ratio;
    }

    let mut cell = EnvCell {
        nz,
        max_iters,
        t_m1: t_surf,
        p_m1: p_surf,
        log_rho_m1: log_rho_guess,
        t_00: 0.0,
        p_00: 0.0,
        log_rho: log_rho_guess,
    };
    cell.do1_cell(&mut s, 0)?;

    s.apply_extras_controls_diff("extras:make_env", |c| {
        c.atm_option = save_atm_option;
        c.atm_t_tau_relation = save_atm_rel;
        c.atm_t_tau_opacity = save_atm_op;
        c.pextra_factor = save_pextra_factor;
    });

    // `get_atm` (:403-438).
    let opacity1 = s.opacity[0];
    if opacity1 <= 0.0 || !opacity1.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "make_env get_atm: s% opacity(1) = {opacity1}"
        )));
    }
    // Matches `s% opacity_start(1) = s% opacity(1)` (`make_env` `:414`).
    s.aux.opacity_start_surf = opacity1;
    let final_surf_pt = star_lib::star_get_surf_pt(&mut s, true, true, true)?;
    let t_surf_final = exp(final_surf_pt.ln_t);
    let p_surf_final = exp(final_surf_pt.ln_p);
    let pgas_final = p_surf_final - ONE_THIRD * CRAD * pow4(t_surf_final);
    let (log_rho_final, _) = star_lib::star_solve_eos_given_pgas_t(
        &s,
        1,
        &xa0,
        log10(t_surf_final),
        log10(pgas_final),
        cell.log_rho,
        LOGRHO_TOL,
        LOGPGAS_TOL,
    )?;

    cell.t_m1 = t_surf_final;
    cell.p_m1 = p_surf_final;
    cell.log_rho_m1 = log_rho_final;
    for k in 0..nz {
        cell.do1_cell(&mut s, k)?;
        cell.t_m1 = cell.t_00;
        cell.p_m1 = cell.p_00;
        cell.log_rho_m1 = cell.log_rho;
    }

    s.pack_xh();
    s.model_number = 0;
    s.star_age = 0.0;
    s.aux.crystal_core_boundary_mass = -1.0;
    star_lib::star_write_model(&s, &case_dir.join("start.mod"))?;
    Ok(tau_factor)
}

/// Static envelope constructor `create_env` from
/// `star/test_suite/make_env/src/run_star_extras.f90:36-605`.
#[derive(Debug, Default, Clone)]
pub struct MakeEnvStarExtras {
    case_dir: Option<PathBuf>,
}

impl MakeEnvStarExtras {
    /// Constructs a new `make_env` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self { case_dir: None }
    }
}

impl StarExtras for MakeEnvStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        if !model
            .controls
            .x_logical_ctrl
            .first()
            .copied()
            .unwrap_or(false)
        {
            return Ok(());
        }
        let case_dir = self.case_dir.as_deref().ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "make_env: staged case directory was not set before \
                 extras_controls",
            ))
        })?;
        let tau_factor = create_env(model, case_dir)?;
        model.apply_extras_controls_diff("extras:make_env", |c| {
            c.tau_factor = tau_factor;
        });
        Ok(())
    }
}

/// Evaluates Tolman-Oppenheimer-Volkoff `cgrav(1:nz)` in
/// $\mathrm{cm^3\,g^{-1}\,s^{-2}}$
/// (`star/test_suite/tzo/src/run_star_extras.f90:216-259`,
/// `star/test_suite/ns_c/src/other_cgrav.inc:5-48`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any cell yields a non-finite value.
pub fn compute_tov_cgrav(model: &StarModel) -> Result<Vec<f64>, StarError> {
    let nz = model.nz;
    let c2 = CLIGHT * CLIGHT;
    let mut out = Vec::with_capacity(nz);
    for k in 0..nz {
        let r_k = model.r[k];
        let m_k = model.m[k];
        let (f1, f2) = if k > 0 {
            let rho_f = f64::midpoint(model.rho[k - 1], model.rho[k]);
            let p_f = f64::midpoint(model.peos[k - 1], model.peos[k]);
            (
                1.0 + p_f / (rho_f * c2),
                1.0 + (4.0 * PI * (r_k * r_k * r_k) * p_f) / (m_k * c2),
            )
        } else {
            (1.0, 1.0)
        };
        let f3 = 1.0 - (2.0 * STANDARD_CGRAV * m_k) / (r_k * c2);
        let cgrav_k = (STANDARD_CGRAV * f1 * f2) / f3;
        if !cgrav_k.is_finite() {
            return Err(StarError::InvalidInput(format!(
                "my_other_cgrav: non-finite cell {}: {cgrav_k}",
                k + 1
            )));
        }
        out.push(cgrav_k);
    }
    Ok(out)
}

/// Shared [`StarModelHook`] applying TOV `other_cgrav` to `model.cgrav`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TovCgravHook;

impl StarModelHook for TovCgravHook {
    fn apply(&self, model: &mut StarModel) -> Result<(), StarError> {
        let vals = compute_tov_cgrav(model)?;
        let nz = model.nz;
        model.cgrav[..nz].copy_from_slice(&vals);
        Ok(())
    }
}

/// Thorne-Zytkow object TOV `other_cgrav` and NS core accretion hooks from
/// `star/test_suite/tzo/src/run_star_extras.f90:40-260`.
#[derive(Debug, Default, Clone)]
pub struct TzoStarExtras {
    use_hydro: bool,
    inlist_part: i64,
    eta_ledd: f64,
    eta_medd: f64,
    target_mass: f64,
}

impl TzoStarExtras {
    /// Constructs a new `tzo` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            use_hydro: false,
            inlist_part: 0,
            eta_ledd: 0.0,
            eta_medd: 0.0,
            target_mass: 0.0,
        }
    }

    /// Evaluates part-4 Eddington core accretion quantities (`:108-125`),
    /// returning `(enable_v_flag, m_center, xmstar, l_center)`.
    #[must_use]
    pub fn compute_part4_center_step(
        &self,
        model: &StarModel,
    ) -> (bool, f64, f64, f64) {
        let nz = model.nz;
        let m_center_old = model.m_center;
        let kap_center = model.opacity[nz - 1];
        let l_center_edd =
            (4.0 * PI * STANDARD_CGRAV * m_center_old * CLIGHT) / kap_center;
        let mdot_center = self.eta_medd * l_center_edd / (CLIGHT * CLIGHT);
        let m_center_new = m_center_old + mdot_center * model.dt;
        let enable_hydro =
            model.star_age > 100.0 && !model.controls.v_flag && self.use_hydro;
        (
            enable_hydro,
            m_center_new,
            model.mstar - m_center_new,
            self.eta_ledd * l_center_edd,
        )
    }
}

impl StarExtras for TzoStarExtras {
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        self.use_hydro = model
            .controls
            .x_logical_ctrl
            .first()
            .copied()
            .unwrap_or(false);
        self.inlist_part =
            model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        self.eta_ledd = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        self.eta_medd = model.controls.x_ctrl.get(1).copied().unwrap_or(0.0);
        self.target_mass = model.controls.x_ctrl.get(2).copied().unwrap_or(0.0);
        install_star_aux_hooks(self, model);
        Ok(())
    }

    fn other_cgrav_handle(&self) -> Option<StarModelHookHandle> {
        Some(StarModelHookHandle::new(TovCgravHook))
    }

    fn extras_start_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if self.inlist_part != 4 {
            return ExtrasDirective::KeepGoing;
        }
        let (enable_v_flag, m_center, xmstar, l_center) =
            self.compute_part4_center_step(model);
        model.m_center = m_center;
        model.xmstar = xmstar;
        model.l_center = l_center;
        if enable_v_flag {
            if let Err(err) = model.set_v_flag(true) {
                return ExtrasDirective::Error(err.to_string());
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let m_center_msun = model.m_center / MSUN;
        if m_center_msun > self.target_mass && self.inlist_part == 4 {
            return ExtrasDirective::Terminate(String::from(
                "PASS: Have reached requested NS mass",
            ));
        }
        ExtrasDirective::KeepGoing
    }
}
