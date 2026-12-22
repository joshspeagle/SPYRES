// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the five `tests/case_extras/star_rot_mix_checks.py`
//! handlers (`#1834`):
//!
//! - `star/15M_dynamo`
//! - `star/1M_thermohaline`
//! - `star/20M_z2m2_high_rotation`
//! - `star/diffusion_smoothness`
//! - `star/radiative_levitation`

use std::path::Path;

use spyres_const::{MixingType, LN10, MSUN};
use spyres_math::safe_log10;
use spyres_star::micro::other_hooks::{
    SetOpMonoFactorsArgs, SetOpMonoFactorsHandle, SetOpMonoFactorsHook,
};
use spyres_star::state::core_boundaries::compute_core_masses;
use spyres_star::{StarError, StarExtras, StarModel};

fn dq_weighted_slice_avg(
    vals: &[f64],
    dq: &[f64],
    k_surf_1: usize,
    k_cntr_1: usize,
) -> Result<f64, StarError> {
    if k_surf_1 < 1 || k_cntr_1 < 1 {
        return Err(StarError::InvalidInput(format!(
            "1-based slice bounds ({k_surf_1}, {k_cntr_1}) out of range"
        )));
    }
    if k_cntr_1 < k_surf_1 {
        return Ok(f64::NAN);
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for idx in (k_surf_1 - 1)..k_cntr_1 {
        let dq_k = dq[idx];
        num += vals[idx] * dq_k;
        den += dq_k;
    }
    Ok(num / den)
}

fn locate_mass_window_1based(
    m_arr: &[f64],
    nz: usize,
    m_cntr_g: f64,
    m_surf_g: f64,
) -> (usize, usize) {
    let mut k_cntr = 0_usize;
    let mut k_surf = 0_usize;
    for k_1 in (1..=nz).rev() {
        let m_k = m_arr[k_1 - 1];
        if m_k > m_cntr_g && k_cntr == 0 {
            k_cntr = k_1;
        }
        if m_k > m_surf_g && k_surf == 0 {
            k_surf = k_1;
        }
    }
    (k_cntr, k_surf)
}

fn total_angular_momentum(model: &StarModel) -> f64 {
    if !model.controls.rotation_flag {
        return 0.0;
    }
    model
        .dm_bar
        .iter()
        .take(model.nz)
        .zip(model.j_rot.iter().take(model.nz))
        .map(|(&dm, &j)| dm * j)
        .sum()
}

fn slice_or_zeros(src: &[f64], nz: usize) -> Vec<f64> {
    if src.len() >= nz {
        src[..nz].to_vec()
    } else {
        vec![0.0_f64; nz]
    }
}

/// Spruit-Tayler dynamo angular-momentum and 3.0..3.4 `Msun` shell checks for
/// `star/test_suite/15M_dynamo`
/// (`star/test_suite/15M_dynamo/src/run_star_extras.f90:38-212`).
#[derive(Debug, Default, Clone)]
pub struct Dynamo15MStarExtras {
    /// Whether all 13 final-stage checks passed.
    pub checks_okay: Option<bool>,
    /// Labels of checks that failed their target intervals.
    pub failed_checks: Vec<String>,
}

impl Dynamo15MStarExtras {
    /// Constructs a new [`Dynamo15MStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            checks_okay: None,
            failed_checks: Vec::new(),
        }
    }
}

fn collect_failed_checks(
    checks: impl IntoIterator<Item = (&'static str, f64, f64, f64)>,
) -> Vec<String> {
    checks
        .into_iter()
        .filter_map(|(label, val, lo, hi)| {
            if (lo..=hi).contains(&val) {
                None
            } else {
                Some(String::from(label))
            }
        })
        .collect()
}

fn eval_center_omega(model: &StarModel) -> Result<f64, StarError> {
    // Matches `star/private/report.f90:192-199` and `io/history/eval.rs`.
    if !model.controls.rotation_flag || model.nz == 0 {
        return Ok(0.0);
    }
    spyres_star::center_value(model, &model.omega)
}

fn eval_dynamo_15m_checks(model: &StarModel) -> Result<Vec<String>, StarError> {
    let nz = model.nz;
    let cores = compute_core_masses(model);
    let total_j = total_angular_momentum(model);
    let center_omega = eval_center_omega(model)?;
    let d_es = slice_or_zeros(&model.aux.rotmix.d_es, nz);
    let d_st = slice_or_zeros(&model.aux.rotmix.d_st, nz);
    let nu_st = slice_or_zeros(&model.aux.rotmix.nu_st, nz);
    let (k_cntr, k_surf) =
        locate_mass_window_1based(&model.m, nz, 3.0 * MSUN, 3.4 * MSUN);
    let avg =
        |arr: &[f64]| dq_weighted_slice_avg(arr, &model.dq, k_surf, k_cntr);

    Ok(collect_failed_checks([
        ("star_mass", model.mstar / MSUN, 12.5, 14.5),
        (
            "log total_angular_momentum",
            safe_log10(total_j),
            50.0,
            53.0,
        ),
        ("log center_omega", safe_log10(center_omega), -6.0, -2.0),
        (
            "log he_core_omega",
            safe_log10(cores.he_bdy.omega),
            -6.0,
            -3.0,
        ),
        ("he_core_mass", cores.he_core_mass, 2.0, 5.0),
        ("surface j_rot", safe_log10(model.j_rot[0]), 17.0, 19.0),
        (
            "surface v_rot",
            model.omega[0] * model.r[0] * 1.0e-5,
            0.01,
            0.6,
        ),
        ("logT", avg(&model.ln_t)? / LN10, 7.2, 8.1),
        ("logRho", avg(&model.lnd)? / LN10, 1.0, 3.0),
        ("log j_rot", safe_log10(avg(&model.j_rot)?), 14.5, 15.5),
        ("D_ES", safe_log10(avg(&d_es)?), 1.0, 5.0),
        ("D_ST", safe_log10(avg(&d_st)?), 0.12, 12.0),
        ("nu_ST", safe_log10(avg(&nu_st)?), 8.0, 12.0),
    ]))
}

impl StarExtras for Dynamo15MStarExtras {
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let enabled =
            model.controls.x_logical_ctrl.first().copied().ok_or_else(
                || {
                    StarError::InvalidInput(String::from(
                        "15M_dynamo: missing x_logical_ctrl(1)",
                    ))
                },
            )?;
        if !enabled {
            return Ok(());
        }
        self.failed_checks = eval_dynamo_15m_checks(model)?;
        self.checks_okay = Some(self.failed_checks.is_empty());
        Ok(())
    }
}

/// Thermohaline and rotational mixing post-checks near 0.245 `Msun` for
/// `star/test_suite/1M_thermohaline`
/// (`star/test_suite/1M_thermohaline/src/run_star_extras.f90:37-212`).
#[derive(Debug, Default, Clone)]
pub struct Thermohaline1MStarExtras {
    /// Whether all global and shell checks passed.
    pub checks_okay: Option<bool>,
    /// Labels of checks that failed their target intervals.
    pub failed_checks: Vec<String>,
}

impl Thermohaline1MStarExtras {
    /// Constructs a new [`Thermohaline1MStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            checks_okay: None,
            failed_checks: Vec::new(),
        }
    }
}

impl StarExtras for Thermohaline1MStarExtras {
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let nz = model.nz;
        let cores = compute_core_masses(model);
        let total_j = total_angular_momentum(model);
        let center_omega = eval_center_omega(model)?;
        let mut checks: Vec<(&'static str, f64, f64, f64)> = vec![
            (
                "log total_angular_momentum",
                safe_log10(total_j),
                45.0,
                55.0,
            ),
            ("log center_omega", safe_log10(center_omega), -4.0, -2.0),
            (
                "log he_core_omega",
                safe_log10(cores.he_bdy.omega),
                -6.0,
                -3.0,
            ),
            ("surface j_rot", safe_log10(model.j_rot[0]), 5.0, 25.0),
            (
                "surface v_rot",
                model.omega[0] * model.r[0] * 1.0e-5,
                0.0,
                1.0,
            ),
        ];

        let (k_cntr, k_surf) =
            locate_mass_window_1based(&model.m, nz, 0.24 * MSUN, 0.25 * MSUN);
        if k_surf >= 1 && k_cntr <= nz {
            let d_st = slice_or_zeros(&model.aux.rotmix.d_st, nz);
            let nu_st = slice_or_zeros(&model.aux.rotmix.nu_st, nz);
            let avg = |arr: &[f64]| -> Result<f64, StarError> {
                if k_cntr == 0 {
                    Ok(f64::NAN)
                } else {
                    dq_weighted_slice_avg(arr, &model.dq, k_surf, k_cntr)
                }
            };
            checks.push(("logT", avg(&model.ln_t)? / LN10, 7.0, 7.5));
            checks.push(("logRho", avg(&model.lnd)? / LN10, 0.5, 2.0));
            checks.push((
                "log j_rot",
                safe_log10(avg(&model.j_rot)?),
                10.0,
                20.0,
            ));
            checks.push(("D_ST", safe_log10(avg(&d_st)?), 1.0, 8.0));
            checks.push(("nu_ST", safe_log10(avg(&nu_st)?), 4.0, 9.0));
        }

        self.failed_checks = checks
            .into_iter()
            .filter_map(|(label, val, lo, hi)| {
                if (lo..=hi).contains(&val) {
                    None
                } else {
                    Some(String::from(label))
                }
            })
            .collect();
        self.checks_okay = Some(self.failed_checks.is_empty());
        Ok(())
    }
}

/// `zbar_div_abar` profile column handler for
/// `star/test_suite/20M_z2m2_high_rotation`
/// (`star/test_suite/20M_z2m2_high_rotation/src/run_star_extras.f90:38-156`).
#[derive(Debug, Default, Clone, Copy)]
pub struct HighRotation20MZ2m2StarExtras;

impl HighRotation20MZ2m2StarExtras {
    /// Constructs a new [`HighRotation20MZ2m2StarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl StarExtras for HighRotation20MZ2m2StarExtras {
    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let mut vals = Vec::with_capacity(model.nz);
        for k in 0..model.nz {
            vals.push(model.zbar[k] / model.abar[k]);
        }
        Ok(vec![(String::from("zbar_div_abar"), vals)])
    }
}

/// Inner-150-zone `brunt_N2_composition_term` smoothness check for
/// `star/test_suite/diffusion_smoothness`
/// (`star/test_suite/diffusion_smoothness/src/run_star_extras.f90:39-175`).
#[derive(Debug, Default, Clone)]
pub struct DiffusionSmoothnessStarExtras {
    /// Mean relative second difference across the inner 150 zones.
    pub avg_d2n2: Option<f64>,
    /// Whether `avg_d2n2 < 5.0e-2`.
    pub smooth_enough: Option<bool>,
}

impl DiffusionSmoothnessStarExtras {
    /// Constructs a new [`DiffusionSmoothnessStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            avg_d2n2: None,
            smooth_enough: None,
        }
    }
}

impl StarExtras for DiffusionSmoothnessStarExtras {
    #[allow(clippy::manual_midpoint)]
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let part = model.controls.x_integer_ctrl.first().copied().ok_or_else(
            || {
                StarError::InvalidInput(String::from(
                    "diffusion_smoothness: missing x_integer_ctrl(1)",
                ))
            },
        )?;
        if part != 1 {
            return Ok(());
        }
        let nz = model.nz;
        let count = 150_usize;
        if nz <= count {
            return Err(StarError::InvalidInput(format!(
                "diffusion_smoothness: nz={nz} <= {count} (:84-89)"
            )));
        }
        let b_comp = &model.aux.brunt_n2_composition_term;
        let mut sum_d2n2 = 0.0_f64;
        let mut prev_n2 = b_comp[nz - 1];
        for k_1 in ((nz - count)..=(nz - 2)).rev() {
            // Reproduces lines 85-86 verbatim (`N200 = N2m1; N2p1 = N200`).
            let curr_n2 = prev_n2;
            let next_n2 = curr_n2;
            prev_n2 = b_comp[k_1 - 1];
            sum_d2n2 += (0.5 * (prev_n2 + next_n2) - curr_n2).abs() / curr_n2;
        }
        let avg = sum_d2n2 / 150.0;
        self.avg_d2n2 = Some(avg);
        self.smooth_enough = Some(avg < 5.0e-2);
        Ok(())
    }
}

/// Evaluates `s% op_mono_factors(1:species)` for `radiative_levitation`
/// (`star/test_suite/radiative_levitation/src/run_star_extras.f90:39-59`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `x_ctrl(1)` is missing or `fe56` is
/// absent from the network when `x_ctrl(1) > 0`.
pub fn compute_op_mono_factors(
    args: &SetOpMonoFactorsArgs<'_>,
) -> Result<Vec<f64>, StarError> {
    let x_ctrl_1 = args.x_ctrl.first().copied().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "radiative_levitation: missing x_ctrl(1)",
        ))
    })?;
    let mut factors = vec![1.0_f64; args.names.len()];
    if x_ctrl_1 <= 0.0 {
        return Ok(factors);
    }
    let Some(pos) = args
        .names
        .iter()
        .position(|n| n.eq_ignore_ascii_case("fe56"))
    else {
        return Err(StarError::InvalidInput(String::from(
            "failed to find fe56 in current net",
        )));
    };
    factors[pos] = x_ctrl_1;
    Ok(factors)
}

struct Fe56OpMonoFactors;

impl SetOpMonoFactorsHook for Fe56OpMonoFactors {
    fn set_op_mono_factors(
        &self,
        args: &SetOpMonoFactorsArgs<'_>,
    ) -> Result<Vec<f64>, StarError> {
        compute_op_mono_factors(args)
    }
}

/// OP monochromatic `56Fe` factor and `56Fe`/`58Ni` accumulation checks for
/// `star/test_suite/radiative_levitation`
/// (`star/test_suite/radiative_levitation/src/run_star_extras.f90:39-243`).
#[derive(Debug, Default, Clone)]
pub struct RadiativeLevitationStarExtras {
    /// Whether radiative levitation post-evolution checks passed.
    pub levitation_ok: Option<bool>,
    /// Upstream diagnostic message explaining the check outcome.
    pub outcome: Option<String>,
}

impl RadiativeLevitationStarExtras {
    /// Constructs a new [`RadiativeLevitationStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            levitation_ok: None,
            outcome: None,
        }
    }
}

impl StarExtras for RadiativeLevitationStarExtras {
    fn set_op_mono_factors_handle(&self) -> Option<SetOpMonoFactorsHandle> {
        Some(SetOpMonoFactorsHandle::new(Fe56OpMonoFactors))
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let x_ctrl_1 =
            model.controls.x_ctrl.first().copied().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "radiative_levitation: missing x_ctrl(1)",
                ))
            })?;
        if x_ctrl_1 <= 0.0 {
            return Ok(());
        }
        let op_path = model.controls.op_mono.op_mono_data_path.trim();
        if op_path.is_empty() {
            return Err(StarError::InvalidInput(String::from(
                "radiative_levitation: op_mono_data_path is blank; this test \
                 was intentionally skipped (:73-74, 83-86)",
            )));
        }
        let fname = Path::new(op_path).join("a06.140");
        if !fname.exists() {
            return Err(StarError::IoError(format!(
                "radiative_levitation: control op_mono_data_path = \
                 \"{op_path}\": the file \"{}\" does not exist, so skip this \
                 test; this test was intentionally skipped (:75-86)",
                fname.display()
            )));
        }
        println!(" extras_controls set pointer to set_op_mono_factors");
        model.aux.set_op_mono_factors = self.set_op_mono_factors_handle();
        Ok(())
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let x_ctrl_1 =
            model.controls.x_ctrl.first().copied().ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "radiative_levitation: missing x_ctrl(1)",
                ))
            })?;
        if x_ctrl_1 <= 0.0 {
            return Ok(());
        }
        if model.star_age < model.controls.max_age {
            self.levitation_ok = Some(false);
            self.outcome = Some(String::from("failed to reach max age"));
            return Ok(());
        }
        let nz = model.nz;
        let mut sum_dq = 0.0_f64;
        let mut k_1 = nz + 1;
        for idx_1 in 1..=nz {
            if sum_dq > 1.0e-10 {
                k_1 = idx_1;
                break;
            }
            sum_dq += model.dq[idx_1 - 1];
        }
        if k_1 > nz {
            return Err(StarError::InvalidInput(String::from(
                "sum_dq never exceeded 1d-10 across 1..nz (:136)",
            )));
        }
        let k0 = k_1 - 1;
        if model.mixing_type[k0] != MixingType::ConvectiveMixing {
            self.levitation_ok = Some(false);
            self.outcome = Some(String::from("bad mixing type"));
            return Ok(());
        }
        let ns = model.species;
        let fe_idx = model
            .iso_names
            .iter()
            .take(ns)
            .position(|n| n.eq_ignore_ascii_case("fe56"));
        let ni_idx = model
            .iso_names
            .iter()
            .take(ns)
            .position(|n| n.eq_ignore_ascii_case("ni58"));
        let (Some(fe_idx), Some(ni_idx)) = (fe_idx, ni_idx) else {
            self.levitation_ok = Some(false);
            self.outcome = Some(String::from("missing fe56 or ni58"));
            return Ok(());
        };
        let fe_k0 = model.xa[k0 * ns + fe_idx];
        let ni_k0 = model.xa[k0 * ns + ni_idx];
        if fe_k0 < 2.0e-2 || ni_k0 < 7.0e-3 {
            self.levitation_ok = Some(false);
            self.outcome = Some(String::from("too little fe56 or ni58"));
            return Ok(());
        }
        for i in 0..nz {
            if model.xa[i * ns + fe_idx] + model.xa[i * ns + ni_idx] > 0.8 {
                self.levitation_ok = Some(false);
                self.outcome = Some(String::from(
                    "a region dominated by fe56/ni58 has formed",
                ));
                return Ok(());
            }
        }
        self.levitation_ok = Some(true);
        self.outcome = Some(String::from(
            "found expected effects of radiative levitation",
        ));
        Ok(())
    }
}

/// Constructs the `star/15M_dynamo` [`StarExtras`] handler.
#[must_use]
pub const fn dynamo_15m_extras() -> Dynamo15MStarExtras {
    Dynamo15MStarExtras::new()
}

/// Constructs the `star/1M_thermohaline` [`StarExtras`] handler.
#[must_use]
pub const fn thermohaline_1m_extras() -> Thermohaline1MStarExtras {
    Thermohaline1MStarExtras::new()
}

/// Constructs the `star/20M_z2m2_high_rotation` [`StarExtras`] handler.
#[must_use]
pub const fn high_rotation_20m_z2m2_extras() -> HighRotation20MZ2m2StarExtras {
    HighRotation20MZ2m2StarExtras::new()
}

/// Constructs the `star/diffusion_smoothness` [`StarExtras`] handler.
#[must_use]
pub const fn diffusion_smoothness_extras() -> DiffusionSmoothnessStarExtras {
    DiffusionSmoothnessStarExtras::new()
}

/// Constructs the `star/radiative_levitation` [`StarExtras`] handler.
#[must_use]
pub const fn radiative_levitation_extras() -> RadiativeLevitationStarExtras {
    RadiativeLevitationStarExtras::new()
}
