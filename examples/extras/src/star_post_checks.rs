// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the five `tests/case_extras/star_post_checks.py`
//! handlers (`#1834`):
//!
//! - `star/hot_cool_wind`
//! - `star/conv_core_cpm`
//! - `star/wd_diffusion`
//! - `star/high_rot_darkening`
//! - `star/semiconvection`

use spyres_const::{MixingType, AMU, LN10, MSUN, QE};
use spyres_math::safe_log10;
use spyres_star::io::report::eval_conv_and_mx_summary;
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

/// Post-evolution luminosity and remnant-mass check for
/// `star/test_suite/hot_cool_wind`
/// (`star/test_suite/hot_cool_wind/src/run_star_extras.f90:38-165`).
#[derive(Debug, Default, Clone)]
pub struct HotCoolWindStarExtras {
    /// Whether `log_L >= log_L_upper_limit` and `6.73 < mass < 6.77` ($M_\odot$).
    pub within_tolerance: Option<bool>,
}

impl HotCoolWindStarExtras {
    /// Constructs a new [`HotCoolWindStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            within_tolerance: None,
        }
    }
}

impl StarExtras for HotCoolWindStarExtras {
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let mass = model.mstar / MSUN;
        let log_l = safe_log10(model.surface_l_lsun());
        let log_l_lim = model.controls.log_l_upper_limit.unwrap_or(1.0e99);
        self.within_tolerance =
            Some(log_l >= log_l_lim && mass > 6.73 && mass < 6.77);
        Ok(())
    }
}

/// Convective-premixing final `mass_conv_core` range check for
/// `star/test_suite/conv_core_cpm`
/// (`star/test_suite/conv_core_cpm/src/run_star_extras.f90:36-197`).
#[derive(Debug, Default, Clone)]
pub struct ConvCoreCpmStarExtras {
    /// Recorded final convective core mass ($M_\odot$).
    pub mass_conv_core: Option<f64>,
    /// Whether `x_ctrl(1) <= mass_conv_core <= x_ctrl(2)`.
    pub within_tolerance: Option<bool>,
}

impl ConvCoreCpmStarExtras {
    /// Constructs a new [`ConvCoreCpmStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mass_conv_core: None,
            within_tolerance: None,
        }
    }
}

impl StarExtras for ConvCoreCpmStarExtras {
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let x_ctrl = &model.controls.x_ctrl;
        if x_ctrl.len() < 2 {
            return Err(StarError::InvalidInput(format!(
                "conv_core_cpm: expected len(x_ctrl)>=2, got {}",
                x_ctrl.len()
            )));
        }
        let min_mcc = x_ctrl[0];
        let max_mcc = x_ctrl[1];
        let mcc = eval_conv_and_mx_summary(model).mass_conv_core;
        self.mass_conv_core = Some(mcc);
        self.within_tolerance = Some(!(mcc < min_mcc || mcc > max_mcc));
        Ok(())
    }
}

/// White-dwarf cooling `Teff` guard and core `eE / (m_u g)` check for
/// `star/test_suite/wd_diffusion`
/// (`star/test_suite/wd_diffusion/src/run_star_extras.f90:38-179`).
#[derive(Debug, Default, Clone)]
pub struct WdDiffusionStarExtras {
    /// Evaluated `eE / (m_u g)` ratio at the outermost zone with `m < 0.5 Msun`.
    pub core_eemg: Option<f64>,
    /// Whether `1.95 < core_eemg < 2.05`.
    pub within_tolerance: Option<bool>,
}

impl WdDiffusionStarExtras {
    /// Constructs a new [`WdDiffusionStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            core_eemg: None,
            within_tolerance: None,
        }
    }
}

impl StarExtras for WdDiffusionStarExtras {
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let teff_lim = model.controls.teff_lower_limit.unwrap_or(-1.0e99);
        if model.teff > teff_lim {
            return Err(StarError::InvalidInput(String::from(
                "failed to reach target for Teff",
            )));
        }
        let mut target_idx: Option<usize> = None;
        for (idx, &mass_g) in model.m.iter().take(model.nz).enumerate() {
            if mass_g / MSUN < 0.5 {
                target_idx = Some(idx);
                break;
            }
        }
        let Some(k0) = target_idx else {
            return Err(StarError::InvalidInput(String::from(
                "mass profile does not fall below 0.5 Msun",
            )));
        };
        let e_val = model.aux.e_field.get(k0).copied().unwrap_or(0.0);
        let g_val = model
            .aux
            .g_field_element_diffusion
            .get(k0)
            .copied()
            .unwrap_or(0.0);
        let eemg = (QE * e_val) / (AMU * g_val);
        self.core_eemg = Some(eemg);
        self.within_tolerance = Some(eemg > 1.95 && eemg < 2.05);
        Ok(())
    }
}

/// Rapid-rotation surface ratio tracker for
/// `star/test_suite/high_rot_darkening`
/// (`star/test_suite/high_rot_darkening/src/run_star_extras.f90:44-170`).
#[derive(Debug, Default, Clone)]
pub struct HighRotDarkeningStarExtras {
    /// Latest `w_div_w_crit_avg_surf` after pre-MS creation.
    pub last_w_div_w_crit_avg_surf: Option<f64>,
    /// Latest surface `w_div_w_crit_roche(1)` after pre-MS creation.
    pub last_w_div_w_crit_roche_surf: Option<f64>,
}

impl HighRotDarkeningStarExtras {
    /// Constructs a new [`HighRotDarkeningStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_w_div_w_crit_avg_surf: None,
            last_w_div_w_crit_roche_surf: None,
        }
    }
}

impl StarExtras for HighRotDarkeningStarExtras {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if model.job.create_pre_ms_model {
            return ExtrasDirective::KeepGoing;
        }
        self.last_w_div_w_crit_avg_surf =
            Some(model.aux.surf_avg_rot.w_div_w_crit);
        if let Some(&roche_surf) = model.aux.w_div_wc.first() {
            self.last_w_div_w_crit_roche_surf = Some(roche_surf);
        }
        ExtrasDirective::KeepGoing
    }
}

/// Evaluates `dot_product(vec(k_lo..=k_hi), dq(k_lo..=k_hi)) / sum(dq)` for
/// inclusive 0-based bounds `k_lo..=k_hi`.
fn dq_avg_slice(vec: &[f64], dq: &[f64], k_lo: usize, k_hi: usize) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for k in k_lo..=k_hi {
        let dq_k = dq[k];
        num += vec[k] * dq_k;
        den += dq_k;
    }
    num / den
}

/// Post-evolution mixing-zone and `dq`-averaged `(logT, logRho)` checks for
/// `star/test_suite/semiconvection`
/// (`star/test_suite/semiconvection/src/run_star_extras.f90:36-205`).
#[derive(Debug, Default, Clone)]
pub struct SemiconvectionStarExtras {
    /// Whether all five mixing-type and `(logT, logRho)` checks passed.
    pub checks_okay: Option<bool>,
}

impl SemiconvectionStarExtras {
    /// Constructs a new [`SemiconvectionStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self { checks_okay: None }
    }
}

impl StarExtras for SemiconvectionStarExtras {
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let nz = model.nz;
        let mut idx_conv: Option<usize> = None;
        let mut idx_semi: Option<usize> = None;
        let mut idx_rad: Option<usize> = None;
        for k in (0..nz).rev() {
            let m_k = model.m[k];
            if m_k > 0.125 * MSUN && idx_conv.is_none() {
                idx_conv = Some(k);
            }
            if m_k > 0.135 * MSUN && idx_semi.is_none() {
                idx_semi = Some(k);
            }
            if m_k > 0.145 * MSUN && idx_rad.is_none() {
                idx_rad = Some(k);
            }
        }
        let (Some(idx_conv), Some(idx_semi), Some(idx_rad)) =
            (idx_conv, idx_semi, idx_rad)
        else {
            return Err(StarError::InvalidInput(String::from(
                "mass profile does not span 0.125..0.145 Msun",
            )));
        };
        let log_t_avg =
            dq_avg_slice(&model.ln_t, &model.dq, idx_rad, idx_semi) / LN10;
        let log_rho_avg =
            dq_avg_slice(&model.lnd, &model.dq, idx_rad, idx_semi) / LN10;
        let ok = model.mixing_type[idx_conv] == MixingType::ConvectiveMixing
            && model.mixing_type[idx_semi] == MixingType::SemiconvectiveMixing
            && model.mixing_type[idx_rad] == MixingType::NoMixing
            && (7.15..=7.31).contains(&log_t_avg)
            && (1.75..=1.80).contains(&log_rho_avg);
        self.checks_okay = Some(ok);
        Ok(())
    }
}

/// Constructs the `star/hot_cool_wind` [`StarExtras`] handler.
#[must_use]
pub const fn hot_cool_wind_extras() -> HotCoolWindStarExtras {
    HotCoolWindStarExtras::new()
}

/// Constructs the `star/conv_core_cpm` [`StarExtras`] handler.
#[must_use]
pub const fn conv_core_cpm_extras() -> ConvCoreCpmStarExtras {
    ConvCoreCpmStarExtras::new()
}

/// Constructs the `star/wd_diffusion` [`StarExtras`] handler.
#[must_use]
pub const fn wd_diffusion_extras() -> WdDiffusionStarExtras {
    WdDiffusionStarExtras::new()
}

/// Constructs the `star/high_rot_darkening` [`StarExtras`] handler.
#[must_use]
pub const fn high_rot_darkening_extras() -> HighRotDarkeningStarExtras {
    HighRotDarkeningStarExtras::new()
}

/// Constructs the `star/semiconvection` [`StarExtras`] handler.
#[must_use]
pub const fn semiconvection_extras() -> SemiconvectionStarExtras {
    SemiconvectionStarExtras::new()
}
